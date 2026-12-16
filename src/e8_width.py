#!/usr/bin/env python3
"""E8: does the probe budget r grow with the hidden width D?

Everything in EVIDENCE.md is at D = 1024, where r@95% is about 32 near the output.  The
saving a budgeted decoder buys is D/r, so the whole question of whether this matters at
real scale is whether r tracks D or stays put.  Constant r means the method gets BETTER
with width; r proportional to D means our result is a fact about one small model.

No Hadamard matrix is needed to answer it: r is a property of the per-position gradient
matrix at a site, measured by SVD, so this runs on any causal LM at any width.  (Note in
passing: a Sylvester cycle needs D a power of two, which D = 1536 is not -- a real model
at such a width would need a padded or DCT basis.  That does not affect r.)

Text is this repository's own prose, so the measurement is reproducible from the repo.

    python src/e8_width.py --blocks 26 14
"""
import argparse, glob, json, os, re, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import torch, torch.nn.functional as F

MODELS = ["Qwen/Qwen3-0.6B", "Qwen/Qwen2.5-Coder-1.5B", "Qwen/Qwen3-1.7B"]


def corpus(paths, min_chars=400):
    """Paragraphs of prose for the prose experiments, in the order the runs read them.

    The prose is the author's research notes for this project. Each run read the notes as they
    were at the time, so data/prose/<commit>.json holds, for each note file, its paragraphs of at
    least 400 characters at the commit a run used. PB_PROSE names the snapshot; README.md lists
    the snapshot behind each result."""
    snap = json.load(open(os.environ.get("PB_PROSE", "data/prose/8cf5ebc.json"), encoding="utf-8"))
    return [p for f in paths for p in snap["prose"].get(f, []) if len(p) >= min_chars]


def site_rank(model, tok, texts, block, maxlen, nrec, qs, dev):
    """Pooled per-position gradient matrix at the output of `block`, and r for each q.

    requires_grad propagates FORWARD, so a parameter in the site block itself must carry it
    for the site's output to be a grad node -- enabling it in a later block makes that
    block's output differentiable, not its input."""
    w = model.model.layers[block].mlp.down_proj.weight
    was = w.requires_grad
    w.requires_grad_(True)
    Gs, ntok = [], 0
    for s in texts[:nrec]:
        ids = tok(s, return_tensors="pt", truncation=True, max_length=maxlen).input_ids.to(dev)
        if ids.shape[1] < 16:
            continue
        o = model(input_ids=ids, output_hidden_states=True)
        site = o.hidden_states[block + 1]
        site.retain_grad()
        loss = F.cross_entropy(o.logits[0][:-1].float(), ids[0][1:], reduction="sum")
        loss.backward()
        Gs.append(site.grad[0][:-1].float().clone())
        ntok += ids.shape[1] - 1
        del o, site, loss
        model.zero_grad(set_to_none=True)
        torch.cuda.empty_cache()
    w.requires_grad_(was)
    G = torch.cat(Gs, 0)
    sv = torch.linalg.svdvals(G.double())
    cum = torch.cumsum(sv.pow(2), 0) / sv.pow(2).sum()
    rq = {q: int((cum < q).sum().item()) + 1 for q in qs}
    pr = float((sv.sum() ** 2) / sv.pow(2).sum())      # participation ratio
    del G, Gs
    torch.cuda.empty_cache()
    return rq, pr, ntok


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--models", nargs="+", default=MODELS)
    p.add_argument("--blocks", type=int, nargs="+", default=[26, 14])
    p.add_argument("--nrec", type=int, default=8)
    p.add_argument("--maxlen", type=int, default=512)
    p.add_argument("--qs", type=float, nargs="+", default=[0.90, 0.95, 0.99])
    p.add_argument("--out", default="experiments/e8_width.jsonl")
    a = p.parse_args()

    from transformers import AutoModelForCausalLM, AutoTokenizer
    import grid_format
    grid_format.patch_gqa()
    dev = "cuda"
    texts = corpus(["PROPOSAL.md", "PRIOR_ART.md", "EVIDENCE.md", "README.md",
                    "experiments/E1_bias.md", "experiments/E2_drift.md"])
    print(f"{len(texts)} prose paragraphs from the repo\n")
    rows, fh = [], open(a.out, "w")
    for mid in a.models:
        tok = AutoTokenizer.from_pretrained(mid)
        model = AutoModelForCausalLM.from_pretrained(mid, dtype=torch.bfloat16,
                                                     attn_implementation=grid_format.attn_impl(dev)).to(dev)
        model.eval(); model.config.use_cache = False
        for prm in model.parameters():
            prm.requires_grad_(False)
        D, L = model.config.hidden_size, model.config.num_hidden_layers
        print(f"{mid}: D = {D}, {L} blocks")
        for b in a.blocks:
            if b >= L:
                continue
            rq, pr, ntok = site_rank(model, tok, texts, b, a.maxlen, a.nrec, a.qs, dev)
            row = {"model": mid, "D": D, "L": L, "block": b, "rel_depth": round((b + 1) / L, 3),
                   "ntok": ntok, "part_ratio": round(pr, 2),
                   **{f"r{int(q*100)}": rq[q] for q in a.qs},
                   **{f"frac{int(q*100)}": round(rq[q] / D, 4) for q in a.qs}}
            rows.append(row); fh.write(json.dumps(row) + "\n"); fh.flush()
            print(f"   block {b:2d} (rel {row['rel_depth']:.2f}): "
                  + "  ".join(f"r@{int(q*100)}% = {rq[q]:4d} ({rq[q]/D:6.2%} of D)" for q in a.qs)
                  + f"   eff.rank {pr:.1f}")
        del model; torch.cuda.empty_cache()
        print()
    fh.close()

    print("=== does r track D? ===")
    for b in a.blocks:
        sel = [r for r in rows if r["block"] == b]
        if len(sel) < 2:
            continue
        print(f"\nblock {b} (relative depth {sel[0]['rel_depth']:.2f}):")
        print(f"{'D':>6s} {'r@95%':>7s} {'r/D':>8s} {'model':>26s}")
        for r in sorted(sel, key=lambda r: r["D"]):
            print(f"{r['D']:6d} {r['r95']:7d} {r['frac95']:8.2%} {r['model'].split('/')[-1]:>26s}")
        lo, hi = min(sel, key=lambda r: r["D"]), max(sel, key=lambda r: r["D"])
        dr, dd = hi["r95"] / lo["r95"], hi["D"] / lo["D"]
        print(f"  D x{dd:.2f}  ->  r@95% x{dr:.2f}   "
              f"(x1.00 = constant r, saving grows with width; x{dd:.2f} = proportional)")
    print(f"\nwrote {a.out}")


if __name__ == "__main__":
    main()
