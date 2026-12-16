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
    p.add_argument("--chunk", type=int, default=16)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--resume", action="store_true")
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
    trained = {b: t.layers[b].mlp.down_proj for b in targets}
    n_train = sum(m.weight.numel() for m in trained.values())

    # fp32 master copies + Adam moments for the trained slice only
    master = {b: m.weight.detach().float().clone() for b, m in trained.items()}
    mom = {b: torch.zeros_like(w) for b, w in master.items()}
    vel = {b: torch.zeros_like(w) for b, w in master.items()}
    tstep = 0
    if a.resume and os.path.exists(a.out + "/resume.pt"):
        st = torch.load(a.out + "/resume.pt", map_location=dev, weights_only=False)
        master, mom, vel, tstep = st["master"], st["mom"], st["vel"], st["t"]
        for b, m in trained.items():
            m.weight.data.copy_(master[b].to(torch.bfloat16))
        print(f"resumed: {tstep} optimizer steps, {st['tokens']} tokens", flush=True)
    start_tokens = 0 if not (a.resume and os.path.exists(a.out + "/resume.pt")) else st["tokens"]

    recs, skipped, dropped = grid_format.build_records(tok, a.data, a.max_length, False)
    print(f"records {len(recs)} skipped {skipped} tokens {sum(len(i)+len(o) for i,o in recs)}", flush=True)
    print(f"forward-only: {n_train/1e6:.1f}M trainable params "
          f"(down_proj of blocks {targets}), Adam state {3*4*n_train/1e9:.2f} GB on GPU, "
          f"NO autograd graph, NO backward pass", flush=True)
    json.dump(vars(a) | {"trainable_params": n_train, "target_blocks": targets,
                         "records": len(recs), "method": "hadamard_forward_only", "gamma": 0.0},
              open(a.out + "/params.json", "w"), indent=1)

    import random
    order = list(range(len(recs)))
    random.Random(a.seed).shuffle(order)
    H = hadamard(D, dev, torch.float32)

    def site_grad(h_in, block, tgt, rot_pos):
        """Full Hadamard cycle at `block`'s output -> per-token dL/dx_out (gamma = 0)."""
        T = h_in.shape[1]
        sg = torch.randint(0, 2, (D,), device=dev) * 2 - 1
        Hp = H * sg.float()[None, :]
        h0 = h_in.float()
        s = a.sigma * float(h0.pow(2).mean().sqrt())
        dl = torch.zeros(D, T - 1, device=dev)

        def losses(hp):
            hpb = hp.to(torch.bfloat16)
            rc = t.rotary_emb(hpb, position_ids=rot_pos.expand(hpb.shape[0], -1))
            x = hpb
            for lyr in t.layers[block + 1:]:
                o = lyr(x, position_embeddings=rc, attention_mask=None)
                x = o[0] if isinstance(o, tuple) else o
            lg = t.norm(x).float() @ W_head.T
            return torch.stack([torch.nn.functional.cross_entropy(
                lg[i][:-1], tgt[1:], reduction="none", ignore_index=-100) for i in range(hp.shape[0])])

        for i0 in range(0, D, a.chunk):
            rows = Hp[i0:i0 + a.chunk]
            pert = rows[:, None, :] * s
            dl[i0:i0 + a.chunk] = (losses(h0 + pert) - losses(h0 - pert)) / (2 * s)
        return ((Hp.T @ dl) / D).T          # (T-1, D)

    grads = {b: torch.zeros_like(master[b]) for b in targets}
    tokens, acc, step, step_ntgt = start_tokens, 0, tstep, 0
    n_steps_est = max(1, a.budget_tokens // a.step_tokens)
    warm = max(1, int(0.03 * n_steps_est))
    log = open(a.out + "/train_log.jsonl", "a")
    t0 = time.time()
    lsum, ntgt = 0.0, 0
    for ri in order:
        if tokens - start_tokens >= a.budget_tokens:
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
            per = torch.nn.functional.cross_entropy(lg[:-1], tgt[1:], reduction="none",
                                                    ignore_index=-100)
            lsum += float(per.sum())
            ntgt += int((tgt[1:] != -100).sum())
            step_ntgt += int((tgt[1:] != -100).sum())
            for b in sorted(targets, reverse=True):
                g = site_grad(site[b], b, tgt, pos)             # (T-1, D)
                grads[b] += (g.T @ dp_in[b][0, :-1].float())     # (D, D_ff)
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
                   "tokens": tokens, "gnorm": round(gn, 3), "sec": round(el, 1),
                   "tok_s": round((tokens - start_tokens) / el, 1)}
            log.write(json.dumps(rec) + "\n"); log.flush(); print(json.dumps(rec), flush=True)
            torch.save({"master": master, "mom": mom, "vel": vel, "t": step, "tokens": tokens},
                       a.out + "/resume.pt.tmp")
            os.replace(a.out + "/resume.pt.tmp", a.out + "/resume.pt")
            acc, lsum, ntgt, step_ntgt = 0, 0.0, 0, 0

    # save a self-contained checkpoint for eval
    md = a.out + "/model"
    model.save_pretrained(md)
    for fn in ("tokenizer.json", "tokenizer_config.json", "generation_config.json"):
        if os.path.exists(os.path.join(a.ckpt, fn)):
            shutil.copy(os.path.join(a.ckpt, fn), md + "/" + fn)
    print(f"saved {md}  steps {step}  tokens {tokens}", flush=True)


if __name__ == "__main__":
    main()
