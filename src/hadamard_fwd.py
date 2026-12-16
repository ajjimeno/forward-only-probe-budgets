#!/usr/bin/env python3
"""Forward-only (backprop-free) gradient estimation by Hadamard central differences.

The Noise leaderboard's Hadamard entry (qlabs-eng/noise, train/arch/run.py) replaces Dust's
random Gaussian draws with rows of a sign-flipped Sylvester Hadamard matrix, so that a FULL
cycle decodes credit exactly instead of estimating it from a population:

  draw i perturbs an activation h by  +-s * h_i,  h_i = row i of H' = H diag(sigma_cols),
  the central difference            d_i = (L(h + s h_i) - L(h - s h_i)) / (2 s)  =  g . h_i,
  and because H' H'^T = d I         g   = (1/d) H'^T d                 (exact to O(s^2)).

H' entries are +-1, which is exact in bf16, and H is built once per process.

Why this is cheap at the HEAD site of the item-399 model, and expensive everywhere else:
the LM head is token-local (token t's loss depends only on h_t) and the ARC vocabulary is 264
tokens, so one draw costs a single [T,1024]x[1024,264] matmul AND yields a directional
derivative for EVERY token at once.  A 1024-row cycle thus gives the exact per-token
dL/dh for the whole sequence in 2048 tiny matmuls.  A site inside block l instead needs the
blocks after l re-run per draw, which is where the cost of the method actually lives.

    python3 hadamard_fwd.py --ckpt assets/ckpt_B_s0 --data assets/bundle/train_S.jsonl.gz
"""
import argparse
import gzip
import json
import math
import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

HADAMARDS = {}


def hadamard(d, device, dtype):
    """Sylvester Hadamard matrix of order d (a power of two), entries +-1, built once."""
    import torch
    key = (d, str(device), dtype)
    if key not in HADAMARDS:
        assert d & (d - 1) == 0, f"order {d} is not a power of two"
        H = torch.ones(1, 1, device=device, dtype=torch.float32)
        while H.shape[0] < d:
            H = torch.cat([torch.cat([H, H], 1), torch.cat([H, -H], 1)], 0)
        HADAMARDS[key] = H.to(dtype)        # +-1 is exact in bf16
    return HADAMARDS[key]


def head_losses(model, h, targets, W=None):
    """Per-token cross-entropy of the LM head on hidden states h, computed in fp32.

    h: (R, T, D) R perturbation draws sharing one sequence.  Returns (R, T-1) float32.

    fp32 is not optional here.  The central difference needs L(h +- s h_i) to differ only by
    the perturbation, but s = sigma*rms(h) ~ 1.8e-2 sits at ONE bf16 ulp of rms(h) ~ 1.85
    (bf16 eps 7.8e-3), so in bf16 the perturbation is itself quantised and the full cycle
    decodes a gradient with cos 0.52 and 1.8x the true norm instead of being exact.  The
    head is 1024x264, so fp32 here costs nothing."""
    import torch
    if W is None:
        W = model.lm_head.weight.float()
    out = []
    for i in range(h.shape[0]):
        logits = h[i].float() @ W.T
        out.append(torch.nn.functional.cross_entropy(
            logits[:-1], targets[1:], reduction="none", ignore_index=-100))
    return torch.stack(out)


def hadamard_grad_head(model, h0, targets, rows, sigma, chunk, generator=None):
    """Exact (full cycle) or unbiased (partial) forward-only dL/dh at the head site.

    rows = d uses the whole cycle and is exact to O(s^2); rows < d draws a random subset of
    Hadamard rows, which is the 'partial Hadamard cycle' of the Noise record.  Column signs
    are randomized either way, so the estimator does not favour the Sylvester axes."""
    import torch
    D = h0.shape[-1]
    h0 = h0.float()                      # the finite difference is taken in fp32 (see head_losses)
    W = model.lm_head.weight.float()
    H = hadamard(D, h0.device, torch.float32)
    col_signs = torch.randint(0, 2, (D,), device=h0.device, generator=generator) * 2 - 1
    Hp = H * col_signs.float()[None, :]
    idx = (torch.arange(D, device=h0.device) if rows >= D
           else torch.randperm(D, device=h0.device, generator=generator)[:rows])
    s = sigma * float(h0.float().pow(2).mean().sqrt())      # s = sigma * rms(h)
    T = h0.shape[1]
    deltas = torch.zeros(len(idx), T - 1, device=h0.device, dtype=torch.float32)
    n_eval = 0
    for a in range(0, len(idx), chunk):
        b = idx[a:a + chunk]
        pert = Hp[b][:, None, :] * s                        # (R,1,D) broadcast over tokens
        lp = head_losses(model, h0 + pert, targets, W)       # (R,T-1)
        lm = head_losses(model, h0 - pert, targets, W)
        deltas[a:a + len(b)] = (lp - lm) / (2 * s)
        n_eval += 2 * len(b)
    # decode: g = (1/|idx|) * Hp[idx]^T delta   (per token)
    g = (Hp[idx].T @ deltas) / len(idx)                      # (D, T-1)
    return g.T, n_eval, s                                   # (T-1, D)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--ckpt", default=os.path.expanduser(os.environ.get("PB_CTX_DIR", "assets") + "/ckpt_B_s0"))
    p.add_argument("--data", default=os.path.expanduser(os.environ.get("PB_CTX_DIR", "assets") + "/bundle/train_S.jsonl.gz"))
    p.add_argument("--rows", type=int, nargs="+", default=[32, 128, 512, 1024])
    p.add_argument("--sigma", type=float, default=0.01)
    p.add_argument("--chunk", type=int, default=32)
    p.add_argument("--seed", type=int, default=0)
    a = p.parse_args()

    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer
    import grid_format
    grid_format.patch_gqa()
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    dt = torch.bfloat16 if dev == "cuda" else torch.float32
    torch.manual_seed(a.seed)
    gen = torch.Generator(device=dev).manual_seed(a.seed)

    tok = AutoTokenizer.from_pretrained(a.ckpt)
    model = AutoModelForCausalLM.from_pretrained(a.ckpt, dtype=dt,
                                                 attn_implementation=grid_format.attn_impl(dev)).to(dev)
    model.eval()
    model.config.use_cache = False

    # one real training record
    rec = json.loads(next(iter(gzip.open(a.data, "rt"))))
    inp = tok.encode(grid_format.make_prompt(rec["train"], rec["test"]["input"]), add_special_tokens=False)
    out = tok.encode(grid_format.grid_to_str(rec["test"]["output"]) + grid_format.EOS_TXT, add_special_tokens=False)
    ids = torch.tensor([inp + out], device=dev)
    tgt = torch.tensor([-100] * len(inp) + out, device=dev)
    D = model.config.hidden_size
    print(f"device {dev} dtype {dt}  seq {ids.shape[1]} tokens  hidden {D}  vocab {model.config.vocab_size}")

    # ---- reference: the true dL/dh by autograd (used ONLY to score the estimator) ----
    h_ref = None
    with torch.enable_grad():
        hs = model.model(input_ids=ids).last_hidden_state.detach().requires_grad_(True)
        logits = model.lm_head(hs[0]).float()
        loss = torch.nn.functional.cross_entropy(logits[:-1], tgt[1:], reduction="sum", ignore_index=-100)
        loss.backward()
        h_ref = hs.grad[0, :-1].float().clone()
        clean_loss = float(loss)
    print(f"clean summed loss {clean_loss:.4f}   |dL/dh|_F {float(h_ref.norm()):.4e}")

    # ---- forward-only estimate ----
    with torch.no_grad():
        h0 = model.model(input_ids=ids).last_hidden_state
        torch.cuda.reset_peak_memory_stats() if dev == "cuda" else None
        print(f"\n{'rows':>6s} {'head evals':>11s} {'cos(g, dL/dh)':>14s} {'rel |g|':>9s} "
              f"{'sec':>7s} {'VRAM GB':>8s}")
        for r in a.rows:
            if r > D:
                continue
            t0 = time.time()
            g, n_eval, s = hadamard_grad_head(model, h0, tgt, r, a.sigma, a.chunk, gen)
            if dev == "cuda":
                torch.cuda.synchronize()
            el = time.time() - t0
            mask = tgt[1:] != -100
            cos = float(torch.nn.functional.cosine_similarity(
                g[mask].flatten(), h_ref[mask].flatten(), dim=0))
            rel = float(g[mask].norm() / h_ref[mask].norm())
            vram = torch.cuda.max_memory_allocated() / 1e9 if dev == "cuda" else 0.0
            print(f"{r:6d} {n_eval:11d} {cos:14.6f} {rel:9.4f} {el:7.2f} {vram:8.2f}")
    print(f"\nsigma {a.sigma}  s = sigma*rms(h) = {s:.4e}  (full cycle is exact to O(s^2))")

    # ---- cost of covering the whole network, not just the head ----
    L = model.config.num_hidden_layers
    print(f"\nmid-network sites: cost of ONE chunk of {a.chunk} draws, rerunning later blocks")
    print(f"{'block':>6s} {'blocks rerun':>13s} {'sec/chunk':>10s} {'sec per full cycle':>19s}")
    tot = 0.0
    for blk in [L - 2, 3 * L // 4, L // 2, 0]:
        sec = measure_rerun(model, ids, tgt, blk, a.chunk)
        cyc = sec * (2 * D / a.chunk)
        print(f"{blk:6d} {L - blk - 1:13d} {sec:10.3f} {cyc:19.1f}")
    # project: one full cycle at EVERY block
    per_blk = []
    for blk in range(L):
        frac = (L - blk - 1) / L
        per_blk.append(frac)
    base = measure_rerun(model, ids, tgt, 0, a.chunk) / ((L - 1) / L)   # sec/chunk for a whole pass
    total_cyc = sum(base * f * (2 * D / a.chunk) for f in per_blk)
    print(f"\nfull Hadamard cycle at every one of the {L} blocks, one sequence of {ids.shape[1]} tokens:")
    print(f"  {total_cyc:.0f} s = {total_cyc / 60:.1f} min  (and that is ONE optimizer step)")
    # Baseline: backpropagation over the SAME trained parameters on the SAME card, one
    # sequence, measured in src/e6_pareto.py (experiments/e6_pareto.jsonl, bp-all-dp-ckpt
    # = 0.61 s/step, bp-all-dp = 0.53 s/step).  Do not scale this to a multi-sequence
    # token budget against a remembered step time from another recipe: that is where the
    # withdrawn 4,000x came from, and it disagreed with the measured 67x by a factor of 2.
    for tag, bp in (("with gradient checkpointing", 0.61), ("without", 0.53)):
        print(f"  vs backprop on the same parameters, {tag}: "
              f"{bp:.2f} s/step -> {total_cyc / bp:,.0f}x")


def measure_rerun(model, ids, tgt, block, chunk, reps=3):
    """Time one chunk of draws at a MID-NETWORK site: perturb block `block`'s output and
    re-run every later block plus the head.  This is where the method's cost lives."""
    import torch
    t = model.model
    with torch.no_grad():
        h = t.embed_tokens(ids)
        pos = torch.arange(ids.shape[1], device=ids.device)[None]
        rot = t.rotary_emb(h, position_ids=pos)
        for i, lyr in enumerate(t.layers[:block + 1]):
            h = lyr(h, position_embeddings=rot, attention_mask=None)[0] if isinstance(
                lyr(h, position_embeddings=rot, attention_mask=None), tuple) else lyr(
                h, position_embeddings=rot, attention_mask=None)
        hb = h.expand(chunk, -1, -1).contiguous()
        W = model.lm_head.weight.float()
        torch.cuda.synchronize()
        t0 = time.time()
        for _ in range(reps):
            x = hb
            p = torch.arange(ids.shape[1], device=ids.device)[None].expand(chunk, -1)
            r = t.rotary_emb(x, position_ids=p)
            for lyr in t.layers[block + 1:]:
                o = lyr(x, position_embeddings=r, attention_mask=None)
                x = o[0] if isinstance(o, tuple) else o
            x = t.norm(x)
            for i in range(chunk):
                lg = x[i].float() @ W.T
                torch.nn.functional.cross_entropy(lg[:-1], tgt[1:], reduction="none",
                                                  ignore_index=-100)
        torch.cuda.synchronize()
        return (time.time() - t0) / reps


if __name__ == "__main__":
    main()
