#!/usr/bin/env python3
"""Item 399, forward-only arm: train the top blocks with Hadamard-cycle credit, no backprop.

No autograd, no backward pass, no optimizer state on the GPU beyond the trained slice.

Per sequence, for each target block b (deepest first):
  1. one clean forward, caching block b's output and its mlp.down_proj input;
  2. a FULL Hadamard cycle at block b's output: for every row h of a sign-flipped Sylvester
     matrix, re-run blocks b+1.. plus the head on x_out +- s h (s = sigma * rms(x_out)) and
     read the PER-TOKEN losses.  The central difference along row i at stream position p is
     d[i,p] = (L_p(+) - L_p(-)) / 2s = g_p . h_i, and H H^T = d I decodes g_p exactly:
         g = (1/D) H^T d.
  3. dL/dW_down = sum_p g_p a_p^T with a_p the cached down_proj input - one step through a
     linear map, no chaining.

Credit is own-token (gamma = 0), measured on this checkpoint at cos 0.836 to the true
gradient at block 26, against 0.218 for Dust's gamma = 0.98 (see hadamard_site.py): the
residual stream at a position mostly drives that position's own logits here, so the decayed
future-credit chain adds variance rather than signal.

The finite difference is taken in fp32: s ~ 1.8e-2 is about one bf16 ulp at rms(x) ~ 1.85,
and in bf16 the full cycle decodes cos 0.52 instead of 0.9993 (see hadamard_fwd.py).

    python3 hadamard_train.py --data assets/bundle/train_S.jsonl.gz --out arm_H_s0
"""
import argparse
import gzip
import json
import math
import os
import shutil
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from hadamard_fwd import hadamard


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--ckpt", default=os.path.expanduser(os.environ.get("PB_CTX_DIR", "assets") + "/ckpt_B_s0"))
    p.add_argument("--data", default=os.path.expanduser(os.environ.get("PB_CTX_DIR", "assets") + "/bundle/train_S.jsonl.gz"))
    p.add_argument("--out", required=True)
    p.add_argument("--blocks", type=int, default=2, help="train the top N blocks' down_proj")
    p.add_argument("--max-length", type=int, default=2048)
    p.add_argument("--budget-tokens", type=int, default=1_000_000)
    p.add_argument("--step-tokens", type=int, default=32768)
    p.add_argument("--lr", type=float, default=2e-4)
    p.add_argument("--sigma", type=float, default=0.01)
    p.add_argument("--chunk", type=int, default=16, help="probe directions per forward pass; raise it for short sequences")
    p.add_argument("--chunk-pos", type=int, default=0,
                   help="if set, shrink the chunk so that chunk x credited positions <= this (bounds the logits tensor at a large vocabulary)")
    p.add_argument("--pool-eigh-once", action="store_true",
                   help="with --pool-refresh, decompose the pooled Gram once at the end of the refresh step instead of after every "
                        "sequence (same final subspace; saves one DxD eigh per sequence, which matters at D=2048 with many short sequences; "
                        "the within-step overlap record is then not logged)")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--resume", action="store_true")
    p.add_argument("--gaussian", type=int, default=0,
                   help="baseline: K antithetic Gaussian probes at every step, no subspace and no refresh "
                        "(the estimator of BLANP and, in activation space, the MeZO family)")
    p.add_argument("--backprop", action="store_true",
                   help="reference: the autograd gradient of the same parameters (all positions), with the "
                        "same optimizer, schedule and data order")
    p.add_argument("--epochs", type=int, default=1,
                   help="passes over the records, each in a fresh seeded order (long runs)")
    p.add_argument("--eval-every", type=int, default=0,
                   help="log the held-out loss every N optimizer steps to heldout_curve.jsonl")
    p.add_argument("--resume-every", type=int, default=1,
                   help="write the resume state every N steps (two fixed-size files overwritten in turn)")
    p.add_argument("--compile", action="store_true",
                   help="run the probe forwards through torch.compile-d blocks (about 1.4x faster on an RTX "
                        "3070 Ti; bfloat16 rounding differs from the uncompiled path, so do not mix the two "
                        "within one comparison)")
    p.add_argument("--pool-refresh", action="store_true",
                   help="fit the tracked subspace to all sequences of the refresh step (pooled Gram matrix) "
                        "instead of to the last sequence alone")
    p.add_argument("--vscale", action="store_true",
                   help="scale the tracked directions to norm sqrt(D), the norm of a Hadamard row and of a "
                        "Gaussian draw, so that every arm displaces the activation by the same amount")
    p.add_argument("--reset", action="store_true",
                   help="zero the trained matrices before training, so that the checkpoint is no longer "
                        "converged in them and held-out loss has room to fall")
    p.add_argument("--records-jsonl", default=None,
                   help="train on tokenised prompt/answer records ({\"prompt\": [ids], \"answer\": [ids]} per "
                        "line) instead of the ARC bundle; the answer tokens are the credited positions (E36)")
    p.add_argument("--heldout-jsonl", default=None,
                   help="held-out records in the same format; each record is scored like one ARC query, so "
                        "grid_tf is the fraction of records with every answer token right")
    p.add_argument("--heldout", default=None,
                   help="JSON list of held-out tasks; mean answer-token loss is logged before and after training")
    p.add_argument("--r", type=int, default=32, help="probe directions between refreshes")
    p.add_argument("--loss", default="ce", choices=["ce", "hinge", "zero_one"],
                   help="per-position training loss: cross-entropy; the multiclass hinge max(0, 1 - margin) "
                        "with margin = logit(target) - max other logit, differentiable almost everywhere; "
                        "or the 0/1 token error 1[argmax != target], which has no gradient (E33)")
    p.add_argument("--refresh", type=int, default=8, help="full cycle every N steps")
    # A seed sweep is the common case and it only needs train_log.jsonl.  Writing a full
    # 441M-parameter copy plus a 3x-trainable-params optimizer state per run put several
    # GB per seed on the same filesystem as everything else, which is how a disk ran out
    # mid-sweep.  Both are opt-in now; the cost results are all read from the log.
    p.add_argument("--save-model", action="store_true",
                   help="write a self-contained checkpoint at the end (~0.9 GB)")
    p.add_argument("--save-resume", action="store_true",
                   help="write resume.pt each step, needed only for --resume (~0.3 GB)")
    a = p.parse_args()

    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer
    import grid_format
    grid_format.patch_gqa()
    dev = "cuda"
    torch.manual_seed(a.seed)
    os.makedirs(a.out, exist_ok=True)

    tok = AutoTokenizer.from_pretrained(a.ckpt)
    model = AutoModelForCausalLM.from_pretrained(a.ckpt, dtype=torch.bfloat16,
                                                 attn_implementation=grid_format.attn_impl(dev)).to(dev)
    model.eval()
    model.config.use_cache = False
    for prm in model.parameters():
        prm.requires_grad_(False)          # autograd is never used
    t = model.model
    L, D = model.config.num_hidden_layers, model.config.hidden_size
    W_head = model.lm_head.weight.float()
    targets = list(range(L - a.blocks, L))           # the top `blocks` blocks
    # only the blocks after the shallowest site are ever re-run by a probe
    probe_layers = [torch.compile(l) if (a.compile and i > L - a.blocks) else l for i, l in enumerate(t.layers)]

    def pos_loss(lg, tg):
        """Per-position training loss, zero at ignored positions (tg == -100)."""
        if a.loss == "ce":
            return torch.nn.functional.cross_entropy(lg, tg, reduction="none", ignore_index=-100)
        keep = tg != -100
        tgc = tg.clamp(min=0)
        tl = lg.gather(-1, tgc[..., None])[..., 0]
        other = lg.scatter(-1, tgc[..., None], float("-inf")).max(-1).values
        margin = tl - other
        if a.loss == "hinge":
            out = torch.relu(1.0 - margin)
        else:
            out = (margin <= 0).to(lg.dtype)
        return out * keep.to(lg.dtype)
    trained = {b: t.layers[b].mlp.down_proj for b in targets}
    n_train = sum(m.weight.numel() for m in trained.values())

    # fp32 master copies + Adam moments for the trained slice only
    master = {b: m.weight.detach().float().clone() for b, m in trained.items()}
    if a.reset:
        for b, m in trained.items():
            print(f"reset block {b}: rms was {float(master[b].pow(2).mean().sqrt()):.4f}", flush=True)
            master[b].zero_()
            m.weight.data.zero_()
    init = {b: w.clone() for b, w in master.items()}      # for the norm of the total update
    mom = {b: torch.zeros_like(w) for b, w in master.items()}
    vel = {b: torch.zeros_like(w) for b, w in master.items()}
    tstep, st = 0, None
    if a.resume:
        # two files written in turn, so that a crash during a write leaves the other intact
        cands = []
        for fn in ("resume_a.pt", "resume_b.pt", "resume.pt"):
            try:
                cands.append(torch.load(a.out + "/" + fn, map_location=dev, weights_only=False))
            except Exception:
                pass
        if cands:
            st = max(cands, key=lambda s: s["t"])
            master, mom, vel, tstep = st["master"], st["mom"], st["vel"], st["t"]
            for b, m in trained.items():
                m.weight.data.copy_(master[b].to(torch.bfloat16))
            print(f"resumed: {tstep} optimizer steps, {st['tokens']} tokens", flush=True)
    start_tokens = 0 if st is None else st["tokens"]

    if a.records_jsonl:
        recs = [(r["prompt"], r["answer"]) for r in map(json.loads, open(a.records_jsonl))
                if len(r["prompt"]) + len(r["answer"]) <= a.max_length]
        skipped, dropped = 0, 0
    else:
        recs, skipped, dropped = grid_format.build_records(tok, a.data, a.max_length, False)
    print(f"records {len(recs)} skipped {skipped} tokens {sum(len(i)+len(o) for i,o in recs)}", flush=True)
    print(f"{'backprop reference' if a.backprop else 'forward-only'}: {n_train/1e6:.1f}M trainable params "
          f"(down_proj of blocks {targets}), Adam state {3*4*n_train/1e9:.2f} GB on GPU, "
          + ("autograd gradient of the same matrices" if a.backprop else "NO autograd graph, NO backward pass"), flush=True)
    json.dump(vars(a) | {"trainable_params": n_train, "target_blocks": targets,
                         "records": len(recs), "loss_fn": a.loss, "method": "backprop" if a.backprop else "gaussian" if a.gaussian else "hadamard_budgeted", "gamma": 0.0,
                         "r": a.r, "refresh": a.refresh},
              open(a.out + "/params.json", "w"), indent=1)

    def heldout_loss():
        """Mean answer-token cross-entropy on tasks the run never trains on."""
        if not (a.heldout or a.heldout_jsonl):
            return None
        tot, n, used = 0.0, 0, 0
        nright, ngrid_ok, hsum = 0, 0, 0.0
        with torch.no_grad():
            if a.heldout_jsonl:
                pairs = [(r["prompt"], r["answer"]) for r in map(json.loads, open(a.heldout_jsonl))]
            else:
                pairs = []
                for task in json.load(open(a.heldout)):
                    for q in (task["test"] if isinstance(task["test"], list) else [task["test"]]):
                        pairs.append((tok.encode(grid_format.make_prompt(task["train"], q["input"]), add_special_tokens=False),
                                      tok.encode(grid_format.grid_to_str(q["output"]) + grid_format.EOS_TXT, add_special_tokens=False)))
            for i_, o_ in pairs:
                if len(i_) + len(o_) > a.max_length:
                    continue
                ids = torch.tensor([i_ + o_], device=dev)
                tg = torch.tensor([-100] * len(i_) + o_, device=dev)
                lg = model(input_ids=ids).logits[0][:-1].float()
                tot += float(torch.nn.functional.cross_entropy(lg, tg[1:], reduction="sum", ignore_index=-100))
                la = lg[len(i_) - 1:]; ta = tg[1:][len(i_) - 1:]        # answer positions
                tl = la.gather(1, ta[:, None])[:, 0]
                m = tl - la.scatter(1, ta[:, None], float("-inf")).max(1).values
                nright += int((m > 0).sum()); ngrid_ok += int(bool((m > 0).all()))
                hsum += float(torch.relu(1.0 - m).sum())
                n += len(o_); used += 1
        return {"loss": tot / max(n, 1), "tasks": used, "tokens": n,
                "acc": nright / max(n, 1), "wrong_tokens": n - nright,
                "grid_tf": ngrid_ok / max(used, 1), "grids_tf_ok": ngrid_ok, "hinge": hsum / max(n, 1)}
    held_before = st["held_before"] if (st is not None and st.get("held_before")) else heldout_loss()
    if held_before:
        print(f"held-out before: {json.dumps(held_before)}", flush=True)

    import random
    order = []
    for ep in range(a.epochs):
        o_ = list(range(len(recs)))
        random.Random(a.seed + 1000 * ep).shuffle(o_)      # epoch 0 is the order of the short runs
        order += o_
    start_pos = 0 if st is None else st.get("pos", 0)
    H = hadamard(D, dev, torch.float32)

    Vtrack, probe_count = {}, [0]
    overlaps = []                       # subspace overlap at each refit, for the stability record
    Vfinal = {}                         # the subspace each site ended the last refresh step with
    gram, gram_step = {}, {}
    if st is not None:
        Vtrack = st.get("Vtrack", {}); probe_count[0] = st.get("probes", 0)
        torch.manual_seed(a.seed + 7919 * tstep)

    def site_grad(h_in, block, tgt, rot_pos, step_idx=0):
        """Credit at `block`'s output.  A full cycle every `refresh` steps refits the
        subspace from the exact gradient it returns; between refreshes only `r` probes are
        spent, along V's columns, which yields exactly the projection onto span(V)."""
        T = h_in.shape[1]
        full = (a.r >= D) or (block not in Vtrack) or (step_idx % a.refresh == 0)
        if a.gaussian:
            full = False
            dirs = torch.randn(a.gaussian, D, device=dev)
        elif full:
            sg = torch.randint(0, 2, (D,), device=dev) * 2 - 1
            dirs = H * sg.float()[None, :]
        else:
            dirs = Vtrack[block].T.contiguous()          # (r, D), orthonormal rows
            if a.vscale:
                dirs = dirs * math.sqrt(D)
        h0 = h_in.float()
        s = a.sigma * float(h0.pow(2).mean().sqrt())
        dl = torch.zeros(dirs.shape[0], T - 1, device=dev)
        # the loss is zero at ignored positions, so the readout and the loss are evaluated only at the
        # credited ones (the blocks still see every position); identical dl, far fewer logits at a large vocabulary
        keep_pos = (tgt[1:] != -100).nonzero().squeeze(1)
        tgt_k = tgt[1:][keep_pos]

        def losses(hp):
            hpb = hp.to(torch.bfloat16)
            rc = t.rotary_emb(hpb, position_ids=rot_pos.expand(hpb.shape[0], -1))
            x = hpb
            for lyr in probe_layers[block + 1:]:
                o = lyr(x, position_embeddings=rc, attention_mask=None)
                x = o[0] if isinstance(o, tuple) else o
            lg = t.norm(x[:, keep_pos]).float() @ W_head.T            # (C, K, V)
            C = hp.shape[0]
            return pos_loss(lg.reshape(C * len(keep_pos), -1), tgt_k.repeat(C)).view(C, len(keep_pos))

        chunk = a.chunk if not a.chunk_pos else max(1, min(a.chunk, a.chunk_pos // max(1, len(keep_pos))))
        for i0 in range(0, dirs.shape[0], chunk):
            rows = dirs[i0:i0 + chunk]
            pert = rows[:, None, :] * s
            dl[i0:i0 + len(rows), keep_pos] = (losses(h0 + pert) - losses(h0 - pert)) / (2 * s)
        probe_count[0] += dirs.shape[0]
        if full:
            g = ((dirs.T @ dl) / D).T       # (T-1, D), exact decode
            keep = (tgt[1:] != -100)
            Gk = g[keep]
            if Gk.shape[0] >= 1 and a.r < D and a.pool_refresh:
                # pooled over the sequences of this refresh step: top-r eigenvectors of sum_k G_k^T G_k
                if gram_step.get(block) != step_idx:
                    gram[block] = torch.zeros(D, D, device=dev, dtype=torch.float64); gram_step[block] = step_idx
                gram[block] += (Gk.T @ Gk).double()
                if not a.pool_eigh_once:
                    _, evec = torch.linalg.eigh(gram[block])
                    Vnew = evec[:, -a.r:].flip(1).float().contiguous()
                    if block in Vtrack and Vtrack[block].shape == Vnew.shape:
                        overlaps.append((block, float((Vtrack[block].T @ Vnew).pow(2).sum()) / Vnew.shape[1]))
                    Vtrack[block] = Vnew
            elif Gk.shape[0] >= 2 and a.r < D:
                _, _, Vh = torch.linalg.svd(Gk, full_matrices=False)
                Vnew = Vh[:a.r].T.contiguous()
                if block in Vtrack and Vtrack[block].shape == Vnew.shape:
                    overlaps.append((block, float((Vtrack[block].T @ Vnew).pow(2).sum()) / Vnew.shape[1]))
                Vtrack[block] = Vnew
            return g
        if a.gaussian:
            return (dirs.T @ dl).T / a.gaussian          # (1/K) sum_k (g . z_k) z_k
        if a.vscale:
            return (dirs.T @ dl).T / D          # rows of norm sqrt(D)
        return (dirs.T @ dl).T              # orthonormal rows: the projection, no 1/D

    grads = {b: torch.zeros_like(master[b]) for b in targets}
    tokens, acc, step, step_ntgt = start_tokens, 0, tstep, 0
    n_steps_est = max(1, a.budget_tokens // a.step_tokens)
    warm = max(1, int(0.03 * n_steps_est))
    log = open(a.out + "/train_log.jsonl", "a")
    t0 = time.time()
    lsum, ntgt, cesum = 0.0, 0, 0.0
    held_curve = open(a.out + "/heldout_curve.jsonl", "a") if a.eval_every else None
    for pos_i, ri in enumerate(order):
        if pos_i < start_pos:
            continue
        if tokens >= a.budget_tokens:
            break
        inp, out = recs[ri]
        ids = torch.tensor([inp + out], device=dev)
        tgt = torch.tensor([-100] * len(inp) + out, device=dev)
        T = ids.shape[1]
        pos = torch.arange(T, device=dev)[None]
        with torch.no_grad():
            emb = t.embed_tokens(ids)
            rot = t.rotary_emb(emb, position_ids=pos)
            # cache each target block's input and its down_proj input
            dp_in = {}
            hooks = [trained[b].register_forward_pre_hook(
                lambda mod, args, b=b: dp_in.__setitem__(b, args[0].detach())) for b in targets]
            h = emb
            site = {}
            for i, lyr in enumerate(t.layers):
                o = lyr(h, position_embeddings=rot, attention_mask=None)
                h = o[0] if isinstance(o, tuple) else o
                if i in targets:
                    site[i] = h        # the site is block i's OUTPUT (down_proj writes into it)
            for hk in hooks:
                hk.remove()
            lg = t.norm(h)[0].float() @ W_head.T
            per = pos_loss(lg[:-1], tgt[1:])
            lsum += float(per.sum())
            cesum += float(torch.nn.functional.cross_entropy(lg[:-1], tgt[1:], reduction="sum",
                                                             ignore_index=-100))
            ntgt += int((tgt[1:] != -100).sum())
            step_ntgt += int((tgt[1:] != -100).sum())
            if not a.backprop:
                for b in sorted(targets, reverse=True):
                    g = site_grad(site[b], b, tgt, pos, step)             # (T-1, D)
                    grads[b] += (g.T @ dp_in[b][0, :-1].float())     # (D, D_ff)
        if a.backprop:
            for b in targets:
                trained[b].weight.requires_grad_(True)
            lg_ = model(input_ids=ids).logits[0][:-1].float()
            pos_loss(lg_, tgt[1:]).sum().backward()
            for b in targets:
                grads[b] += trained[b].weight.grad.float()
                trained[b].weight.grad = None
                trained[b].weight.requires_grad_(False)
            del lg_
        tokens += T
        acc += T
        if acc >= a.step_tokens:
            step += 1
            lr = a.lr * ((step / warm) if step < warm else
                         0.5 * (1 + math.cos(math.pi * (step - warm) / max(1, n_steps_est - warm))))
            # the per-token losses were summed, so divide by the step's target tokens,
            # then clip the global norm to 1.0 exactly as the backprop arms do
            inv = 1.0 / max(step_ntgt, 1)
            gn = math.sqrt(sum(float((g * inv).norm()) ** 2 for g in grads.values()))
            scale = min(1.0, 1.0 / (gn + 1e-6))
            for b in targets:
                gr = grads[b] * (inv * scale)
                mom[b].mul_(0.9).add_(gr, alpha=0.1)
                vel[b].mul_(0.95).addcmul_(gr, gr, value=0.05)
                upd = (mom[b] / (1 - 0.9 ** step)) / ((vel[b] / (1 - 0.95 ** step)).sqrt() + 1e-8)
                master[b].add_(upd, alpha=-lr)
                trained[b].weight.data.copy_(master[b].to(torch.bfloat16))
                grads[b].zero_()
            el = time.time() - t0
            rec = {"step": step, "of": n_steps_est, "loss": round(lsum / max(ntgt, 1), 4),
                   "ce": round(cesum / max(ntgt, 1), 4), "tokens": tokens, "gnorm": round(gn, 3), "sec": round(el, 1),
                   "tok_s": round((tokens - start_tokens) / el, 1)}
            log.write(json.dumps(rec) + "\n"); log.flush(); print(json.dumps(rec), flush=True)
            if a.pool_eigh_once:
                # the refresh step just closed (site_grad saw step_idx == step - 1): one eigh per site on the pooled Gram
                for b in [b for b in targets if gram_step.get(b) == step - 1]:
                    _, evec = torch.linalg.eigh(gram[b])
                    Vnew = evec[:, -a.r:].flip(1).float().contiguous()
                    if b in Vfinal and Vfinal[b].shape == Vnew.shape:
                        rec[f"overlap_final_b{b}"] = round(float((Vfinal[b].T @ Vnew).pow(2).sum()) / Vnew.shape[1], 4)
                    Vtrack[b] = Vnew; Vfinal[b] = Vnew.clone()
                    del gram[b]
                if any(k.startswith("overlap_final") for k in rec):
                    log.write(json.dumps({k: v for k, v in rec.items() if k == "step" or k.startswith("overlap")}) + "\n"); log.flush()
            if overlaps:
                for b in targets:
                    if b in Vtrack and b in Vfinal and Vfinal[b].shape == Vtrack[b].shape:
                        # the stability statistic: this refresh's final subspace against the last one's
                        rec[f"overlap_final_b{b}"] = round(float((Vfinal[b].T @ Vtrack[b]).pow(2).sum()) / Vtrack[b].shape[1], 4)
                    if b in Vtrack:
                        Vfinal[b] = Vtrack[b].clone()
                    ov = [v for bb, v in overlaps if bb == b]
                    if ov:
                        rec[f"overlap_first_b{b}"] = round(ov[0], 4)      # against the previous refresh
                        rec[f"overlap_within_b{b}"] = round(sum(ov[1:]) / max(1, len(ov) - 1), 4)
                overlaps.clear()
                log.write(json.dumps({"step": step, **{k: v for k, v in rec.items() if k.startswith("overlap")}}) + "\n"); log.flush()
            if held_curve and step % a.eval_every == 0:
                hl = heldout_loss()
                held_curve.write(json.dumps({**hl, "step": step, "train_tokens": tokens, "sec": round(time.time() - t0, 1)}) + "\n"); held_curve.flush()
                print(f"held-out at step {step}: {hl['loss']:.4f}", flush=True)
            if (a.save_resume or a.resume) and step % a.resume_every == 0:
                import io
                buf = io.BytesIO()
                torch.save({"master": master, "mom": mom, "vel": vel, "t": step, "tokens": tokens,
                            "pos": pos_i + 1, "Vtrack": Vtrack, "probes": probe_count[0], "held_before": held_before}, buf)
                fn = a.out + ("/resume_a.pt" if (step // a.resume_every) % 2 == 0 else "/resume_b.pt")
                with open(fn, "r+b" if os.path.exists(fn) else "wb") as fh_:      # overwrite in place
                    fh_.write(buf.getbuffer()); fh_.truncate(); fh_.flush(); os.fsync(fh_.fileno())
            acc, lsum, ntgt, step_ntgt, cesum = 0, 0.0, 0, 0, 0.0

    held_after = heldout_loss()
    if held_after:
        print(f"held-out after: {json.dumps(held_after)}", flush=True)
        json.dump({"seed": a.seed, "loss_fn": a.loss, "r": a.r, "refresh": a.refresh, "blocks": a.blocks, "gaussian": a.gaussian, "reset": a.reset, "lr": a.lr, "sigma": a.sigma, "vscale": a.vscale, "pool_refresh": a.pool_refresh, "backprop": a.backprop,
                   "before": held_before, "after": held_after,
                   "update_norm": math.sqrt(sum(float((master[b] - init[b]).norm()) ** 2 for b in master)),
                   "probes_total": probe_count[0], "steps": step}, open(a.out + "/heldout.json", "w"))

    # save a self-contained checkpoint for eval, only if asked
    if a.save_model:
        md = a.out + "/model"
        model.save_pretrained(md)
        for fn in ("tokenizer.json", "tokenizer_config.json", "generation_config.json"):
            if os.path.exists(os.path.join(a.ckpt, fn)):
                shutil.copy(os.path.join(a.ckpt, fn), md + "/" + fn)
        print(f"saved {md}  steps {step}  tokens {tokens}", flush=True)
    else:
        print(f"done  steps {step}  tokens {tokens}  (no checkpoint written; "
              f"pass --save-model for one)", flush=True)


if __name__ == "__main__":
    main()
