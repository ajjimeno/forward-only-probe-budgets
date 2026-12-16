#!/usr/bin/env python3
"""E20: does the probe budget change with the task family, on one fixed model?

E8b established that the budget is set by the diversity of the predictive residuals, but it
did so with synthetic conditions -- a repeated paragraph, a four-token cycle, a single token
forever.  Those make the point cleanly and prove nothing about data anyone would train on.
And every architecture we have measured has seen exactly one task family: the ARC model grid
puzzles, the general models English prose.

Source code is the natural second family.  It is real data, it is more predictable than
prose (rigid syntax, repeated identifiers, boilerplate), and the mechanism therefore makes
a falsifiable prediction: on the SAME model and the SAME sites, code should need a SMALLER
probe budget than prose, by roughly the ratio of their residual diversity.  If the budget is
instead a property of the model, the two will agree.

Both corpora come from this repository -- its Markdown for prose, its Python for code -- so
the measurement reproduces from a checkout.

    python src/e20_task_family.py --models Qwen/Qwen3-0.6B Qwen/Qwen2.5-Coder-1.5B
"""
import argparse, glob, json, os, re, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import torch, torch.nn.functional as F


def _snapshot():
    """The notes and sources as they were when the run was made (data/prose/<commit>.json,
    selected by PB_PROSE; README.md lists the snapshot behind each result)."""
    return json.load(open(os.environ.get("PB_PROSE", "data/prose/dd87102.json"), encoding="utf-8"))


def prose_corpus(min_chars=400):
    """Paragraphs of the author's research notes for this project, every note file in order."""
    snap = _snapshot()
    return [p for f in snap["md_order"] for p in snap["prose"][f]
            if len(p) >= min_chars and not p.startswith("#")]


def code_corpus(min_chars=400):
    """Whole function bodies from the project's own sources at the time of the run."""
    return [b for b in _snapshot()["code"] if len(b) >= min_chars]


def measure(model, tok, texts, block, maxlen, dev, qs, nrec):
    t = model.model if hasattr(model, "model") else model.transformer
    layers = t.layers if hasattr(t, "layers") else t.h
    w = layers[block].mlp.down_proj.weight if hasattr(layers[block].mlp, "down_proj") \
        else layers[block].mlp.c_proj.weight
    was = w.requires_grad; w.requires_grad_(True)
    Gs, ents, loss, ntok = [], [], 0.0, 0
    for s_ in texts[:nrec]:
        ids = tok(s_, return_tensors="pt", truncation=True, max_length=maxlen).input_ids.to(dev)
        if ids.shape[1] < 16:
            continue
        o = model(input_ids=ids, output_hidden_states=True)
        site = o.hidden_states[block + 1]; site.retain_grad()
        lg = o.logits[0][:-1].float()
        l = F.cross_entropy(lg, ids[0][1:], reduction="sum")
        l.backward()
        with torch.no_grad():
            lp = F.log_softmax(lg, -1)
            ents.append(float(-(lp.exp() * lp).sum(-1).mean()))
        Gs.append(site.grad[0][:-1].float().clone())
        loss += float(l); ntok += ids.shape[1] - 1
        model.zero_grad(set_to_none=True); del o, site, lg, l
        torch.cuda.empty_cache()
    w.requires_grad_(was)
    G = torch.cat(Gs, 0)
    sv = torch.linalg.svdvals(G.double())
    cum = torch.cumsum(sv.pow(2), 0) / sv.pow(2).sum()
    rq = {q: int((cum < q).sum().item()) + 1 for q in qs}
    out = {"rows": G.shape[0], "loss": loss / max(ntok, 1),
           "entropy": sum(ents) / len(ents), **{f"r{int(q*100)}": rq[q] for q in qs}}
    del G, Gs; torch.cuda.empty_cache()
    return out


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--models", nargs="+",
                   default=["Qwen/Qwen3-0.6B", "Qwen/Qwen2.5-Coder-1.5B"])
    p.add_argument("--blocks", type=int, nargs="+", default=[26, 20, 14])
    p.add_argument("--maxlen", type=int, default=512)
    p.add_argument("--nrec", type=int, default=8)
    p.add_argument("--qs", type=float, nargs="+", default=[0.90, 0.95])
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--no-shuffle", action="store_true",
                   help="read the passages in corpus order, as the first run (snapshot 3aec85b) did")
    p.add_argument("--out", default="experiments/e20_task_family.jsonl")
    a = p.parse_args()

    from transformers import AutoModelForCausalLM, AutoTokenizer
    import grid_format
    grid_format.patch_gqa()
    dev = "cuda"
    import random
    # the seed must move the SAMPLE: without it every "seed" reads the same first eight
    # documents and reports the variance of one draw (the lesson of E10).
    corpora = {}
    for nm, fn in (("prose", prose_corpus), ("code", code_corpus)):
        docs = fn()
        if not a.no_shuffle:
            random.Random(a.seed).shuffle(docs)
        corpora[nm] = docs
    print(f"prose paragraphs {len(corpora['prose'])}, code blocks {len(corpora['code'])}\n")
    fh = open(a.out, "w")
    for mid in a.models:
        tok = AutoTokenizer.from_pretrained(mid)
        model = AutoModelForCausalLM.from_pretrained(mid, dtype=torch.bfloat16,
                                                     attn_implementation=grid_format.attn_impl(dev)).to(dev)
        model.eval(); model.config.use_cache = False
        for prm in model.parameters():
            prm.requires_grad_(False)
        D = model.config.hidden_size
        print(f"{mid}  (D = {D})")
        print(f"{'block':>6s} {'family':>7s} {'loss/tok':>9s} {'entropy':>8s} "
              f"{'r@90%':>7s} {'r@95%':>7s} {'r95/D':>8s}")
        for b in a.blocks:
            res = {}
            for fam, txts in corpora.items():
                m = measure(model, tok, txts, b, a.maxlen, dev, a.qs, a.nrec)
                m.update(model=mid, D=D, block=b, family=fam)
                fh.write(json.dumps(m) + "\n"); fh.flush()
                res[fam] = m
                print(f"{b:6d} {fam:>7s} {m['loss']:9.3f} {m['entropy']:8.3f} "
                      f"{m['r90']:7d} {m['r95']:7d} {m['r95']/D:8.2%}")
            ratio = res["code"]["r95"] / max(res["prose"]["r95"], 1)
            print(f"{'':6s} {'ratio':>7s} {'':9s} "
                  f"{res['code']['entropy']/res['prose']['entropy']:8.2f} {'':7s} "
                  f"{ratio:7.2f}   <- code / prose")
        del model; torch.cuda.empty_cache()
        print()
    fh.close()
    print(f"wrote {a.out}")


if __name__ == "__main__":
    main()
