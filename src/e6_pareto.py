#!/usr/bin/env python3
"""E6: the memory and compute Pareto -- the axis on which this method competes.

At equal wall-clock, forward-only credit assignment loses to backpropagation by orders of
magnitude, and the paper says so.  What it buys is memory: no autograd graph, and optimizer
state over whatever slice is trained rather than the whole model.  This measures all of it on
one card, on the same sequence, so the comparison is not assembled from other people's
tables.

Configurations
  bp-full-gpu    backprop, every weight trains, AdamW state on the GPU
  bp-full-cpu    backprop, every weight trains, AdamW state offloaded to host RAM
  bp-lora        backprop, LoRA r=32 on q/k/v/o/gate/up/down
  bp-top2        backprop, down_proj of the top 2 blocks only
  fwd-full       forward-only, full Hadamard cycle at the top block
  fwd-budget     forward-only, r=32 subspace probes at the top block

Peak VRAM is torch.cuda.max_memory_allocated over one optimizer step; host RAM is the
process RSS delta.  Time is seconds for that step, so the forward-only rows carry their real
probe cost.

    python src/e6_pareto.py
"""
import argparse, gc, gzip, json, os, resource, sys, time
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from hadamard_fwd import hadamard, head_losses
import torch, torch.nn.functional as F


def rss_gb():
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1e6


def fresh(ckpt, dev, grid_format):
    from transformers import AutoModelForCausalLM
    m = AutoModelForCausalLM.from_pretrained(ckpt, dtype=torch.bfloat16,
                                             attn_implementation=grid_format.attn_impl(dev)).to(dev)
    m.eval(); m.config.use_cache = False
    for p in m.parameters():
        p.requires_grad_(False)
    return m


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--ckpt", default=os.path.expanduser(os.environ.get("PB_CTX_DIR", "assets") + "/ckpt_B_s0"))
    p.add_argument("--data", default=os.path.expanduser(os.environ.get("PB_CTX_DIR", "assets") + "/bundle/train_S.jsonl.gz"))
    p.add_argument("--max-len", type=int, default=1024)
    p.add_argument("--r", type=int, default=32)
    p.add_argument("--chunk", type=int, default=64)
    p.add_argument("--only", nargs="*", default=None)
    p.add_argument("--out", default="experiments/e6_pareto.jsonl")
    a = p.parse_args()

    import grid_format
    from transformers import AutoTokenizer
    grid_format.patch_gqa()
    dev = "cuda"
    tok = AutoTokenizer.from_pretrained(a.ckpt)
    rec = None
    with gzip.open(a.data, "rt") as fh:
        for line in fh:
            r = json.loads(line)
            inp = tok.encode(grid_format.make_prompt(r["train"], r["test"]["input"]), add_special_tokens=False)
            out = tok.encode(grid_format.grid_to_str(r["test"]["output"]) + grid_format.EOS_TXT, add_special_tokens=False)
            if len(inp) + len(out) <= a.max_len:
                rec = (inp, out); break
    inp, out = rec
    ids = torch.tensor([inp + out], device=dev)
    tgt = torch.tensor([-100] * len(inp) + out, device=dev)
    T = ids.shape[1]
    print(f"one sequence of {T} tokens, {int((tgt[1:] != -100).sum())} credited\n")

    CONFIGS = ["bp-full-gpu", "bp-full-cpu", "bp-lora", "bp-top2", "fwd-full", "fwd-budget",
               "bp-all-dp", "bp-all-dp-ckpt", "fwd-all-dp"]
    if a.only:
        CONFIGS = [c for c in CONFIGS if c in a.only]
    rows, fh = [], open(a.out, "w")

    for cfg in CONFIGS:
        gc.collect(); torch.cuda.empty_cache(); torch.cuda.reset_peak_memory_stats()
        rss0 = rss_gb()
        note = ""
        try:
            model = fresh(a.ckpt, dev, grid_format)
            L = model.config.num_hidden_layers
            D = model.config.hidden_size
            t0 = time.time()

            if cfg.startswith("bp"):
                if cfg == "bp-lora":
                    from peft import LoraConfig, get_peft_model
                    model = get_peft_model(model, LoraConfig(
                        r=32, lora_alpha=64, lora_dropout=0.0, bias="none", task_type="CAUSAL_LM",
                        target_modules=["q_proj", "k_proj", "v_proj", "o_proj",
                                        "gate_proj", "up_proj", "down_proj"]))
                    tp = [q for q in model.parameters() if q.requires_grad]
                elif cfg in ("bp-all-dp", "bp-all-dp-ckpt"):
                    if cfg.endswith("-ckpt"):
                        # the obvious counter-move to the memory argument: recompute the
                        # activations in the backward instead of keeping them.
                        # HF skips checkpointing unless module.training is set, so eval()
                        # silently disables it -- a false negative we hit once already.
                        model.gradient_checkpointing_enable(
                            gradient_checkpointing_kwargs={"use_reentrant": False})
                        model.config.use_cache = False
                        model.train()          # dropout is 0.0 in this config
                    tp = []
                    for b in range(L):
                        w = model.model.layers[b].mlp.down_proj.weight
                        w.requires_grad_(True); tp.append(w)
                    if cfg.endswith("-ckpt"):
                        model.enable_input_require_grads()
                        note = "gradient checkpointing on"
                elif cfg == "bp-top2":
                    tp = []
                    for b in range(L - 2, L):
                        w = model.model.layers[b].mlp.down_proj.weight
                        w.requires_grad_(True); tp.append(w)
                else:
                    for q in model.parameters():
                        q.requires_grad_(True)
                    tp = [q for q in model.parameters() if q.requires_grad]
                nprm = sum(q.numel() for q in tp)
                on_cpu = cfg == "bp-full-cpu"
                st = [(q.detach().to("cpu" if on_cpu else dev, torch.float32).clone(),
                       torch.zeros(q.numel(), dtype=torch.float32,
                                   device="cpu" if on_cpu else dev),
                       torch.zeros(q.numel(), dtype=torch.float32,
                                   device="cpu" if on_cpu else dev)) for q in tp]
                lg = model(input_ids=ids).logits[0][:-1].float()
                loss = F.cross_entropy(lg, tgt[1:], reduction="sum", ignore_index=-100)
                loss.backward()
                for q, (m_, mom, vel) in zip(tp, st):
                    g = q.grad.detach().view(-1).float()
                    if on_cpu:
                        g = g.to("cpu")
                    mom.mul_(0.9).add_(g, alpha=0.1)
                    vel.mul_(0.95).addcmul_(g, g, value=0.05)
                    m_.view(-1).addcdiv_(mom, vel.sqrt().add_(1e-8), value=-2e-5)
                    q.data.copy_(m_.to(q.device, q.dtype))
                    q.grad = None
                state_gb = 12 * nprm / 1e9
                if not note:
                    note = ("AdamW state in host RAM" if on_cpu else "AdamW state on GPU")
            elif cfg == "fwd-all-dp":
                # r probes at EVERY site: a probe at site b re-runs the blocks above it, one
                # chunk at a time, so no activation graph and no full-depth residency.
                t = model.model
                nprm = sum(t.layers[b].mlp.down_proj.weight.numel() for b in range(L))
                with torch.no_grad():
                    emb = t.embed_tokens(ids)
                    rot = t.rotary_emb(emb, position_ids=torch.arange(T, device=dev)[None])
                    h = emb; sites = {}
                    for i, lyr in enumerate(t.layers):
                        o = lyr(h, position_embeddings=rot, attention_mask=None)
                        h = o[0] if isinstance(o, tuple) else o
                        sites[i] = h.detach()
                    W = model.lm_head.weight.float()
                    for b in range(L):
                        hb = sites[b][0].float()
                        dirs = torch.linalg.qr(torch.randn(D, a.r, device=dev))[0].T.contiguous()
                        sstep = 0.1 * float(hb.pow(2).mean().sqrt())
                        for i0 in range(0, a.r, 8):
                            rr = dirs[i0:i0 + 8]
                            for sign in (1.0, -1.0):
                                hp = (hb[None] + sign * rr[:, None, :] * sstep).to(torch.bfloat16)
                                rc = t.rotary_emb(hp, position_ids=torch.arange(T, device=dev)[None]
                                                  .expand(hp.shape[0], -1))
                                x = hp
                                for lyr in t.layers[b + 1:]:
                                    o = lyr(x, position_embeddings=rc, attention_mask=None)
                                    x = o[0] if isinstance(o, tuple) else o
                                lgc = t.norm(x).float() @ W.T
                                _ = torch.stack([F.cross_entropy(lgc[i][:-1], tgt[1:],
                                                 reduction="sum", ignore_index=-100)
                                                 for i in range(hp.shape[0])])
                                del hp, rc, x, lgc
                        del dirs
                        torch.cuda.empty_cache()
                    # allocate the optimizer state for real: the backprop rows carry
                    # theirs inside their peak, so quoting an analytic figure here would
                    # compare a measured peak against a hypothetical one.
                    _mom = torch.zeros(nprm, dtype=torch.float32, device=dev)
                    _vel = torch.zeros(nprm, dtype=torch.float32, device=dev)
                    _mst = torch.zeros(nprm, dtype=torch.float32, device=dev)
                    state_gb = 12 * nprm / 1e9
                    note = f"r={a.r} probes at all {L} sites, no autograd graph"
            else:
                # forward-only at the top block's output, which is the readout site
                w = model.model.layers[L - 1].mlp.down_proj.weight
                nprm = w.numel()
                with torch.no_grad():
                    h0 = model.model(input_ids=ids).last_hidden_state[0].float()
                    W = model.lm_head.weight.float()
                    if cfg == "fwd-full":
                        Hb = hadamard(D, dev, torch.float32)
                        dirs = Hb * ((torch.randint(0, 2, (D,), device=dev) * 2 - 1).float()[None, :])
                    else:
                        dirs = torch.linalg.qr(torch.randn(D, a.r, device=dev))[0].T.contiguous()
                    s = 0.1 * float(h0.pow(2).mean().sqrt())
                    dl = torch.zeros(dirs.shape[0], T - 1, device=dev)
                    for i0 in range(0, dirs.shape[0], a.chunk):
                        rr = dirs[i0:i0 + a.chunk]
                        pert = rr[:, None, :] * s
                        lp = head_losses(model, h0[None].expand(len(rr), -1, -1) + pert, tgt, W)
                        lm = head_losses(model, h0[None].expand(len(rr), -1, -1) - pert, tgt, W)
                        dl[i0:i0 + len(rr)] = (lp - lm) / (2 * s)
                    g = (dirs.T @ dl).T / dirs.shape[0]
                    mom = torch.zeros(nprm, device=dev); vel = torch.zeros(nprm, device=dev)
                    state_gb = 12 * nprm / 1e9
                    note = f"{dirs.shape[0]} probe directions, no autograd graph"
            torch.cuda.synchronize()
            sec = time.time() - t0
            peak = torch.cuda.max_memory_allocated() / 1e9
            row = {"config": cfg, "trainable_M": round(nprm / 1e6, 2),
                   "peak_vram_gb": round(peak, 3), "opt_state_gb": round(state_gb, 3),
                   "host_rss_delta_gb": round(max(rss_gb() - rss0, 0.0), 2),
                   "sec_per_step": round(sec, 2), "note": note}
        except torch.cuda.OutOfMemoryError:
            row = {"config": cfg, "trainable_M": None, "peak_vram_gb": None,
                   "opt_state_gb": None, "host_rss_delta_gb": None,
                   "sec_per_step": None, "note": "OOM at 8 GB"}
        rows.append(row); fh.write(json.dumps(row) + "\n"); fh.flush()
        print(f"{cfg:>12s}  " + (f"{row['trainable_M']:7.2f}M trainable  "
              f"peak {row['peak_vram_gb']:5.2f} GB  state {row['opt_state_gb']:5.2f} GB  "
              f"{row['sec_per_step']:7.2f} s/step   {row['note']}"
              if row["peak_vram_gb"] is not None else row["note"]))
        for v in ("model", "st", "tp", "dirs", "dl", "h0"):
            if v in dir():
                pass
        try:
            del model
        except Exception:
            pass
        gc.collect(); torch.cuda.empty_cache()
    fh.close()
    print(f"\nwrote {a.out}")


if __name__ == "__main__":
    main()
