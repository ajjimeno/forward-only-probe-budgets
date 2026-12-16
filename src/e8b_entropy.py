#!/usr/bin/env python3
"""E8b: the probe budget is set by how concentrated the predictive distribution is.

E8 found r@95% = 394 of D=1024 at block 26 for a general LM on diverse prose, against 19
for a converged ARC fine-tune at the same block and the same all-position loss.  Mid-network
the two agree (484 vs 581), so whatever drives it acts near the output.

Mechanism under test.  At a readout site g_p = W^T (pi_p - e_{y_p}), which lies in the row
space of W.  If the model is confident, pi_p - e_y is supported on a handful of vocabulary
entries, so g_p lies in the span of a handful of embedding rows and the pooled G is low
rank.  If pi_p is spread over thousands of tokens, it is not.  The prediction is therefore
that r tracks the EFFECTIVE SUPPORT of the predictive distribution, not the architecture.

So: hold the model and the site fixed, vary only how predictable the text is, and see
whether r follows.  exp(H) is the perplexity -- the effective number of tokens in play.

    python src/e8b_entropy.py
"""
import argparse, json, os, re, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import torch, torch.nn.functional as F


def conditions(repo_texts, n=8, ntok_hint=480):
    """Four regimes of decreasing predictive entropy, same model, same site."""
    c = {}
    c["diverse prose"] = repo_texts[:n]
    # one paragraph repeated inside the sequence: induction makes later copies near-free
    base = repo_texts[0][:600]
    c["self-repeating prose"] = [(base + " ") * 6 for _ in range(n)]
    # a short fixed cycle: almost all probability on one continuation
    c["periodic tokens"] = [("alpha beta gamma delta " * 60) for _ in range(n)]
    # a single token repeated: the most confident regime available
    c["constant token"] = [("the " * 240) for _ in range(n)]
    return c


def measure(model, tok, texts, block, maxlen, dev, qs):
    w = model.model.layers[block].mlp.down_proj.weight
    was = w.requires_grad; w.requires_grad_(True)
    Gs, ents, sups, loss, ntok = [], [], [], 0.0, 0
    for s in texts:
        ids = tok(s, return_tensors="pt", truncation=True, max_length=maxlen).input_ids.to(dev)
        if ids.shape[1] < 16:
            continue
        o = model(input_ids=ids, output_hidden_states=True)
        site = o.hidden_states[block + 1]; site.retain_grad()
        lg = o.logits[0][:-1].float()
        l = F.cross_entropy(lg, ids[0][1:], reduction="sum")
        l.backward()
        with torch.no_grad():
            lp = F.log_softmax(lg, -1)
            p = lp.exp()
            H = -(p * lp).sum(-1)                      # nats, per position
            ents.append(H.mean().item())
            sups.append(float((1.0 / p.pow(2).sum(-1)).mean()))   # participation ratio of pi
        Gs.append(site.grad[0][:-1].float().clone())
        loss += float(l); ntok += ids.shape[1] - 1
        model.zero_grad(set_to_none=True); del o, site, lg, l; torch.cuda.empty_cache()
    w.requires_grad_(was)
    G = torch.cat(Gs, 0)
    sv = torch.linalg.svdvals(G.double())
    cum = torch.cumsum(sv.pow(2), 0) / sv.pow(2).sum()
    rq = {q: int((cum < q).sum().item()) + 1 for q in qs}
    out = {"rows": G.shape[0], "loss": loss / max(ntok, 1),
           "entropy": sum(ents) / len(ents), "support": sum(sups) / len(sups),
           **{f"r{int(q*100)}": rq[q] for q in qs}}
    del G, Gs; torch.cuda.empty_cache()
    return out


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--model", default="Qwen/Qwen3-0.6B")
    p.add_argument("--blocks", type=int, nargs="+", default=[27, 26, 20, 14])
    p.add_argument("--maxlen", type=int, default=480)
    p.add_argument("--n", type=int, default=8)
    p.add_argument("--qs", type=float, nargs="+", default=[0.90, 0.95, 0.99])
    p.add_argument("--out", default="experiments/e8b_entropy.jsonl")
    a = p.parse_args()

    from transformers import AutoModelForCausalLM, AutoTokenizer
    from e8_width import corpus
    import grid_format
    grid_format.patch_gqa()
    dev = "cuda"
    tok = AutoTokenizer.from_pretrained(a.model)
    model = AutoModelForCausalLM.from_pretrained(a.model, dtype=torch.bfloat16,
                                                 attn_implementation=grid_format.attn_impl(dev)).to(dev)
    model.eval(); model.config.use_cache = False
    for prm in model.parameters():
        prm.requires_grad_(False)
    D = model.config.hidden_size
    texts = corpus(["PROPOSAL.md", "PRIOR_ART.md", "EVIDENCE.md", "README.md",
                    "experiments/E1_bias.md", "experiments/E2_drift.md"])
    conds = conditions(texts, a.n, a.maxlen)
    print(f"{a.model}: D = {D}, vocab = {model.config.vocab_size}\n")
    fh = open(a.out, "w")
    for block in a.blocks:
        print(f"block {block}:")
        print(f"  {'condition':>22s} {'loss/tok':>9s} {'entropy':>8s} {'exp(H)':>9s} "
              f"{'supp(pi)':>9s} {'r@95%':>7s} {'r/D':>8s}")
        for name, txts in conds.items():
            m = measure(model, tok, txts, block, a.maxlen, dev, a.qs)
            m.update(model=a.model, D=D, block=block, condition=name)
            fh.write(json.dumps(m) + "\n"); fh.flush()
            import math
            print(f"  {name:>22s} {m['loss']:9.4f} {m['entropy']:8.3f} "
                  f"{math.exp(m['entropy']):9.1f} {m['support']:9.1f} "
                  f"{m['r95']:7d} {m['r95']/D:8.2%}")
        print()
    fh.close()
    print(f"wrote {a.out}")


if __name__ == "__main__":
    main()
