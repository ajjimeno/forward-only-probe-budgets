#!/usr/bin/env python3
"""Is the low-rank row space of the site gradient SHARED across data, or per-datum?

spectrum.py found the per-token site-gradient matrix G (T x D) has effective rank ~8 out of
D=1024.  If the r-dimensional row space V (a subspace of R^D) is a property of the SITE and
drifts slowly, a decoder can track it with k << D probes per step and reconstruct the full
gradient -- the cost of the method is exactly D probes, so this is the only lever that matters.
If instead V is per-datum, there is nothing to track and a full cycle is unavoidable.

Measured, for r = 4, 8, 16, 32:
  shared       mean overlap   ||P_i P_j||_F^2 / r  between records i != j   (1 = identical)
  random       the same for Haar-random subspaces: the null, = r/D
  captured     fraction of record i's gradient energy inside record j's subspace
  pooled       fraction of ALL records' energy inside the top-r subspace of the pooled G
"""
import argparse, gzip, json, os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import torch, torch.nn.functional as F


def topV(G, r):
    """top-r right singular vectors of G, as an orthonormal D x r basis."""
    _, _, Vh = torch.linalg.svd(G, full_matrices=False)
    return Vh[:r].T.contiguous()


def overlap(A, B):
    """||A^T B||_F^2 / r  for orthonormal A, B with r columns: 1 identical, r/D random."""
    return float((A.T @ B).pow(2).sum() / A.shape[1])


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--ckpt", default=os.path.expanduser(os.environ.get("PB_CTX_DIR", "assets") + "/ckpt_B_s0"))
    p.add_argument("--data", default=os.path.expanduser(os.environ.get("PB_CTX_DIR", "assets") + "/bundle/train_S.jsonl.gz"))
    p.add_argument("--block", type=int, default=26)
    p.add_argument("--nrec", type=int, default=8)
    p.add_argument("--ranks", type=int, nargs="+", default=[4, 8, 16, 32])
    a = p.parse_args()

    import grid_format
    from transformers import AutoModelForCausalLM, AutoTokenizer
    grid_format.patch_gqa()
    dev = "cuda"
    tok = AutoTokenizer.from_pretrained(a.ckpt)
    model = AutoModelForCausalLM.from_pretrained(a.ckpt, dtype=torch.bfloat16,
                                                 attn_implementation=grid_format.attn_impl(dev)).to(dev)
    model.eval(); model.config.use_cache = False
    t, W = model.model, model.lm_head.weight.float()
    D, L = model.config.hidden_size, model.config.num_hidden_layers

    Gs, info = [], []
    with gzip.open(a.data, "rt") as fh:
        for i, line in enumerate(fh):
            if i >= a.nrec: break
            rec = json.loads(line)
            inp = tok.encode(grid_format.make_prompt(rec["train"], rec["test"]["input"]), add_special_tokens=False)
            out = tok.encode(grid_format.grid_to_str(rec["test"]["output"]) + grid_format.EOS_TXT, add_special_tokens=False)
            ids = torch.tensor([inp + out], device=dev)
            tgt = torch.tensor([-100] * len(inp) + out, device=dev)
            T = ids.shape[1]
            with torch.no_grad():
                h = t.embed_tokens(ids)
                rot = t.rotary_emb(h, position_ids=torch.arange(T, device=dev)[None])
                for lyr in t.layers[:a.block + 1]:
                    o = lyr(h, position_embeddings=rot, attention_mask=None); h = o[0] if isinstance(o, tuple) else o
            with torch.enable_grad():
                hb = h.detach().requires_grad_(True); x = hb
                for lyr in t.layers[a.block + 1:]:
                    o = lyr(x, position_embeddings=rot, attention_mask=None); x = o[0] if isinstance(o, tuple) else o
                lg = t.norm(x)[0].float() @ W.T
                loss = F.cross_entropy(lg[:-1], tgt[1:], reduction="sum", ignore_index=-100)
                loss.backward()
            G = hb.grad[0].float().clone()
            keep = (tgt[1:] != -100)                      # only target rows carry gradient
            G = G[:-1][keep].contiguous()
            Gs.append(G); info.append((T, G.shape[0]))
            print(f"rec {i}: T={T} target rows={G.shape[0]} |G|={float(G.norm()):.3e}")
            del hb; torch.cuda.empty_cache()

    n = len(Gs)
    print(f"\n{'r':>4s} {'shared(i!=j)':>13s} {'random null':>12s} {'captured':>9s} {'pooled':>7s}")
    Gcat = torch.cat(Gs, 0)
    for r in a.ranks:
        Vs = [topV(G, r) for G in Gs]
        ov = [overlap(Vs[i], Vs[j]) for i in range(n) for j in range(n) if i != j]
        rnd = []
        for _ in range(6):
            A = torch.linalg.qr(torch.randn(D, r, device=dev))[0]
            B = torch.linalg.qr(torch.randn(D, r, device=dev))[0]
            rnd.append(overlap(A, B))
        cap = []
        for i in range(n):
            for j in range(n):
                if i == j: continue
                P = Gs[i] @ Vs[j]
                cap.append(float(P.pow(2).sum() / Gs[i].pow(2).sum()))
        Vp = topV(Gcat, r)
        pooled = float((Gcat @ Vp).pow(2).sum() / Gcat.pow(2).sum())
        print(f"{r:4d} {sum(ov)/len(ov):13.4f} {sum(rnd)/len(rnd):12.4f} "
              f"{sum(cap)/len(cap):9.4f} {pooled:7.4f}")

    # how fast does the pooled subspace saturate: energy captured vs r
    print("\npooled-subspace energy capture vs r (all records):")
    for r in (1, 2, 4, 8, 16, 32, 64, 128):
        Vp = topV(Gcat, r)
        print(f"  r={r:4d} ({r/D:5.1%} of a full cycle)  {float((Gcat@Vp).pow(2).sum()/Gcat.pow(2).sum()):.4f}")


if __name__ == "__main__":
    main()
