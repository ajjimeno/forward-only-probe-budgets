#!/usr/bin/env python3
"""Can fewer than D probes recover the site gradient?

A full Hadamard cycle costs D=1024 paired re-runs.  That is the whole cost of the method.
The probe responses are, exactly, d = H g.  So the question "how well does a partial cycle
of k rows do, and can a smarter decode beat the naive (1/k)H_k^T d" can be answered from
the TRUE autograd gradient alone -- no probing required.  That is what this measures.

Structures that could buy a sub-D scheme:
  (a) sparsity of g in the standard basis   -> Hadamard rows are an ideal CS ensemble
  (b) concentration of the Walsh spectrum   -> truncate by sequency
  (c) low rank of the per-token matrix G    -> probes are shared across tokens for free
"""
import argparse, gzip, json, os, sys, time
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from hadamard_fwd import hadamard
import torch, torch.nn.functional as F


def decay_curve(v):
    """fraction of total energy held by the top-m coordinates, for a few m."""
    e = v.pow(2).sort(descending=True).values
    tot = float(e.sum())
    cs = torch.cumsum(e, 0) / tot
    n = len(e)
    return {m: float(cs[min(m, n) - 1]) for m in (n // 64, n // 32, n // 16, n // 8, n // 4, n // 2)}


def iht(y, rows, k_sparse, D, iters=60):
    """iterative hard thresholding: recover a k-sparse g from y = rows @ g."""
    g = torch.zeros(D, device=y.device, dtype=y.dtype)
    scale = 1.0 / D            # distinct Hadamard rows: rows @ rows.T = D * I, so 1/D, not 1/k
    for _ in range(iters):
        r = y - rows @ g
        g = g + scale * (rows.T @ r)
        if k_sparse < D:
            thr = g.abs().sort(descending=True).values[k_sparse - 1]
            g = torch.where(g.abs() >= thr, g, torch.zeros_like(g))
    return g


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--ckpt", default=os.path.expanduser(os.environ.get("PB_CTX_DIR", "assets") + "/ckpt_B_s0"))
    p.add_argument("--data", default=os.path.expanduser(os.environ.get("PB_CTX_DIR", "assets") + "/bundle/train_S.jsonl.gz"))
    p.add_argument("--block", type=int, default=26)
    p.add_argument("--nrec", type=int, default=3)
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
    H = hadamard(D, dev, torch.float32)
    print(f"hidden {D}, {L} blocks, site = output of block {a.block}\n")

    recs = []
    with gzip.open(a.data, "rt") as fh:
        for i, line in enumerate(fh):
            if i >= a.nrec: break
            recs.append(json.loads(line))

    agg = {"sparse": [], "walsh": [], "walsh_sign": [], "rank": [], "rec": {}}
    for ri, rec in enumerate(recs):
        inp = tok.encode(grid_format.make_prompt(rec["train"], rec["test"]["input"]), add_special_tokens=False)
        out = tok.encode(grid_format.grid_to_str(rec["test"]["output"]) + grid_format.EOS_TXT, add_special_tokens=False)
        ids = torch.tensor([inp + out], device=dev)
        tgt = torch.tensor([-100] * len(inp) + out, device=dev)
        T = ids.shape[1]
        with torch.no_grad():                 # the prefix needs no graph; only hb does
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
        G = hb.grad[0].float().clone()                    # (T, D) per-token site gradient
        ntg = int((tgt[1:] != -100).sum())
        g = G.sum(0)                                      # what a weight step needs, summed

        sp = decay_curve(g)
        d_nos = H @ g                                     # Walsh spectrum, no sign scramble
        sg = torch.randint(0, 2, (D,), device=dev) * 2 - 1
        d_sg = (H * sg.float()[None, :]) @ g              # with random column signs
        sv = torch.linalg.svdvals(G)
        eff = float((sv.sum() ** 2) / (sv.pow(2).sum()))  # participation ratio = effective rank
        agg["sparse"].append(sp); agg["walsh"].append(decay_curve(d_nos))
        agg["walsh_sign"].append(decay_curve(d_sg)); agg["rank"].append((T, ntg, eff, len(sv)))
        print(f"rec {ri}: T={T} tgt={ntg} |g|={float(g.norm()):.3e} effective rank of G = {eff:.1f} / {min(T,D)}")

        # recovery from k rows: naive partial decode vs IHT at a matched sparsity
        for k in (D // 2, D // 4, D // 8, D // 16):
            idx = torch.randperm(D, device=dev)[:k]
            rows = H[idx]
            y = rows @ g
            naive = (rows.T @ y) / k
            best = {}
            for ks in (k // 4, k // 2, k):
                if ks < 1: continue
                r = iht(y, rows, ks, D)
                best[ks] = float(F.cosine_similarity(r, g, dim=0))
            cn = float(F.cosine_similarity(naive, g, dim=0))
            agg["rec"].setdefault(k, []).append((cn, best))
            bs = "  ".join(f"iht(k_s={ks}) {c:.3f}" for ks, c in best.items())
            print(f"   k={k:5d} ({k/D:5.1%} of a full cycle)  naive {cn:.3f}   {bs}")
        del G, hb; torch.cuda.empty_cache()

    def avg(dicts):
        ks = sorted(dicts[0])
        return {k: sum(d[k] for d in dicts) / len(dicts) for k in ks}
    print("\n=== energy fraction in the top-m coordinates, averaged over records ===")
    for nm in ("sparse", "walsh", "walsh_sign"):
        c = avg(agg[nm])
        print(f"{nm:12s} " + "  ".join(f"top{m}({m/D:.1%}) {v:.3f}" for m, v in c.items()))
    print("\n=== recovery cosine vs the exact gradient, averaged ===")
    for k in sorted(agg["rec"], reverse=True):
        rows = agg["rec"][k]
        cn = sum(r[0] for r in rows) / len(rows)
        bb = {ks: sum(r[1][ks] for r in rows) / len(rows) for ks in rows[0][1]}
        print(f"k={k:5d} ({k/D:5.1%})  naive {cn:.3f}   " + "  ".join(f"iht(k_s={ks}) {v:.3f}" for ks, v in bb.items()))
    print("\neffective rank of the per-token gradient matrix G:",
          "  ".join(f"{e:.1f}/{min(T,D)}" for (T, _, e, _) in agg["rank"]))


if __name__ == "__main__":
    main()
