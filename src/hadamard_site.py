#!/usr/bin/env python3
"""Gradient quality of a full Hadamard cycle at a MID-NETWORK site.

At the head the decode is exact because token t's loss depends only on h_t.  Inside the
network it is not: perturbing the residual stream at token t moves the loss at every token
>= t through attention, so one perturbed forward mixes the credit of all source tokens.
Dust handles this with a decayed future-credit chain (r_t = sum_{s>=t} gamma^(s-t) c_s).

This measures, against autograd, what that costs:
  exact-sum   : the full cycle's estimate of sum_t g_t (no per-token split) - should be exact
  per-token   : credit each token with its OWN loss change only (gamma = 0)
  gamma-chain : Dust's decayed future credit, for several gamma

Only `exact-sum` has a reason to be exact; the per-token variants are what a weight gradient
actually needs (dL/dW = sum_t g_t x_t^T), so their cosine is the number that decides whether
forward-only training of a mid block can work at all.
"""
import argparse, gzip, json, os, sys, time
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from hadamard_fwd import hadamard


def block_forward(t, h, start, end, rot):
    for lyr in t.layers[start:end]:
        o = lyr(h, position_embeddings=rot, attention_mask=None)
        h = o[0] if isinstance(o, tuple) else o
    return h


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--ckpt", default=os.path.expanduser(os.environ.get("PB_CTX_DIR", "assets") + "/ckpt_B_s0"))
    p.add_argument("--data", default=os.path.expanduser(os.environ.get("PB_CTX_DIR", "assets") + "/bundle/train_S.jsonl.gz"))
    p.add_argument("--block", type=int, default=26, help="perturb the output of this block")
    p.add_argument("--sigma", type=float, default=0.01)
    p.add_argument("--chunk", type=int, default=16)
    p.add_argument("--gammas", type=float, nargs="+", default=[0.0, 0.9, 0.98, 1.0])
    a = p.parse_args()

    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer
    import grid_format
    grid_format.patch_gqa()
    dev = "cuda"
    tok = AutoTokenizer.from_pretrained(a.ckpt)
    model = AutoModelForCausalLM.from_pretrained(a.ckpt, dtype=torch.bfloat16,
                                                 attn_implementation=grid_format.attn_impl(dev)).to(dev)
    model.eval(); model.config.use_cache = False
    t = model.model
    rec = json.loads(next(iter(gzip.open(a.data, "rt"))))
    inp = tok.encode(grid_format.make_prompt(rec["train"], rec["test"]["input"]), add_special_tokens=False)
    out = tok.encode(grid_format.grid_to_str(rec["test"]["output"]) + grid_format.EOS_TXT, add_special_tokens=False)
    ids = torch.tensor([inp + out], device=dev)
    tgt = torch.tensor([-100] * len(inp) + out, device=dev)
    T, D, L = ids.shape[1], model.config.hidden_size, model.config.num_hidden_layers
    W = model.lm_head.weight.float()
    print(f"seq {T} tokens, hidden {D}, {L} blocks; perturbing the output of block {a.block} "
          f"({L - a.block - 1} blocks + head re-run per draw)")

    # ---- reference: true dL/d(block output) by autograd ----
    with torch.enable_grad():
        h = t.embed_tokens(ids)
        pos = torch.arange(T, device=dev)[None]
        rot = t.rotary_emb(h, position_ids=pos)
        h = block_forward(t, h, 0, a.block + 1, rot)
        hb = h.detach().requires_grad_(True)
        x = block_forward(t, hb, a.block + 1, L, rot)
        lg = t.norm(x)[0].float() @ W.T
        loss = torch.nn.functional.cross_entropy(lg[:-1], tgt[1:], reduction="sum", ignore_index=-100)
        loss.backward()
        g_ref = hb.grad[0].float().clone()
    print(f"clean loss {float(loss):.4f}   |dL/dx|_F {float(g_ref.norm()):.4e}")

    # ---- forward-only full Hadamard cycle at that site ----
    with torch.no_grad():
        h0 = block_forward(t, t.embed_tokens(ids), 0, a.block + 1,
                           t.rotary_emb(t.embed_tokens(ids), position_ids=torch.arange(T, device=dev)[None]))
        rot = t.rotary_emb(h0, position_ids=torch.arange(T, device=dev)[None])
        h0f = h0.float()
        s = a.sigma * float(h0f.pow(2).mean().sqrt())
        H = hadamard(D, dev, torch.float32)
        sg = torch.randint(0, 2, (D,), device=dev) * 2 - 1
        Hp = H * sg.float()[None, :]

        def losses(hp):
            """per-token losses for a chunk of perturbed streams; (R, T-1).

            The stream is cast to bf16 BEFORE the rotary tables are built: taking them from the
            fp32 stream leaves q/k fp32 while v stays bf16, which SDPA rejects."""
            hpb = hp.to(torch.bfloat16)
            rotc = t.rotary_emb(hpb, position_ids=torch.arange(T, device=dev)[None].expand(hpb.shape[0], -1))
            x = block_forward(t, hpb, a.block + 1, L, rotc)
            lgc = t.norm(x).float() @ W.T
            return torch.stack([torch.nn.functional.cross_entropy(
                lgc[i][:-1], tgt[1:], reduction="none", ignore_index=-100) for i in range(hp.shape[0])])

        clean_pt = losses(h0f)[0]                       # (T-1)
        dl = torch.zeros(D, T - 1, device=dev)          # per-token loss change, per draw
        t0 = time.time()
        for i0 in range(0, D, a.chunk):
            rows = Hp[i0:i0 + a.chunk]
            pert = rows[:, None, :] * s
            lp = losses(h0f + pert)
            lm = losses(h0f - pert)
            dl[i0:i0 + a.chunk] = (lp - lm) / (2 * s)
        el = time.time() - t0
        print(f"full cycle: {2 * D} re-runs in {el:.1f}s  peak VRAM {torch.cuda.max_memory_allocated()/1e9:.2f} GB")

        # (a) exact-sum: sum over tokens of the directional derivative -> sum_t g_t
        d_sum = dl.sum(1)                               # (D)
        g_sum = (Hp.T @ d_sum) / D
        cos_sum = float(torch.nn.functional.cosine_similarity(g_sum, g_ref.sum(0), dim=0))
        print(f"\n{'variant':>14s} {'cos vs autograd':>16s} {'rel norm':>9s}")
        print(f"{'exact-sum':>14s} {cos_sum:16.6f} {float(g_sum.norm()/g_ref.sum(0).norm()):9.4f}")

        # (b) per-token credit with a decayed future-credit chain
        for gm in a.gammas:
            if gm == 0.0:
                r = dl                                   # own token only
            else:
                r = torch.zeros_like(dl)
                acc = torch.zeros(D, device=dev)
                for p in range(T - 2, -1, -1):           # r_t = c_t + gamma * r_{t+1}
                    acc = dl[:, p] + gm * acc
                    r[:, p] = acc
            g = (Hp.T @ r) / D                           # (D, T-1)
            gt = g.T                                     # (T-1, D)
            m = tgt[1:] != -100
            cos = float(torch.nn.functional.cosine_similarity(
                gt[m].flatten(), g_ref[:-1][m].flatten(), dim=0))
            rel = float(gt[m].norm() / g_ref[:-1][m].norm())
            name = "per-token" if gm == 0.0 else f"gamma {gm}"
            print(f"{name:>14s} {cos:16.6f} {rel:9.4f}")


if __name__ == "__main__":
    main()
