"""E32 -- effective rank of the predictive residuals for the four data conditions of E8b.

H2 says the probe budget follows the diversity of the residuals pi - e_y across positions.
E20 computed that rank for one pair of regimes (prose, code), as the participation ratio of
the singular values of the pooled residual matrix; the same statistic is reported here.  This computes it for the
four conditions of Table tab:entropy, next to the budget measured on the same texts, so
that the ordering can be compared on all four.  Forward passes plus one backward per
record for the budget; runs on the CPU in fp32.

    python src/e32_residual_rank.py
"""
import argparse, json, os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import torch, torch.nn.functional as F
from e8b_entropy import conditions, measure


def residual_rank(model, tok, texts, maxlen, qs):
    """Participation ratio and r@q of the pooled residual matrix R (rows x vocab), via its Gram."""
    Rs = []
    with torch.no_grad():
        for s in texts:
            ids = tok(s, return_tensors="pt", truncation=True, max_length=maxlen).input_ids
            if ids.shape[1] < 16:
                continue
            p = F.softmax(model(input_ids=ids).logits[0][:-1].float(), -1)
            p[torch.arange(p.shape[0]), ids[0][1:]] -= 1.0
            Rs.append(p)
    R = torch.cat(Rs, 0)
    ev = torch.linalg.eigvalsh((R @ R.T).double()).clamp_min(0).flip(0)   # squared singular values
    cum = torch.cumsum(ev, 0) / ev.sum()
    # resid_erank is the statistic of E20 (participation ratio of the singular values,
    # (sum s_i)^2 / sum s_i^2, which gave 451.8 for prose and 662.9 for code);
    # resid_erank_sq is the participation ratio of the squared singular values.
    sv = ev.sqrt()
    return {"resid_rows": R.shape[0], "resid_erank": float(sv.sum() ** 2 / ev.sum()),
            "resid_erank_sq": float(ev.sum() ** 2 / ev.pow(2).sum()),
            **{f"resid_r{int(q*100)}": int((cum < q).sum().item()) + 1 for q in qs}}


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--model", default="Qwen/Qwen3-0.6B")
    p.add_argument("--blocks", type=int, nargs="+", default=[27, 26, 14])
    p.add_argument("--maxlen", type=int, default=480)
    p.add_argument("--n", type=int, default=8)
    p.add_argument("--out", default="experiments/e32_residual_rank.jsonl")
    a = p.parse_args()
    from transformers import AutoModelForCausalLM, AutoTokenizer
    from e8_width import corpus
    tok = AutoTokenizer.from_pretrained(a.model)
    model = AutoModelForCausalLM.from_pretrained(a.model, dtype=torch.float32, attn_implementation="eager")
    model.eval(); model.config.use_cache = False
    for prm in model.parameters():
        prm.requires_grad_(False)
    texts = corpus(["PROPOSAL.md", "PRIOR_ART.md", "EVIDENCE.md", "README.md",
                    "experiments/E1_bias.md", "experiments/E2_drift.md"])
    qs = [0.90, 0.95, 0.99]
    fh = open(a.out, "w")
    for name, tx in conditions(texts, a.n, a.maxlen).items():
        row = {"condition": name, "model": a.model, **residual_rank(model, tok, tx, a.maxlen, qs)}
        for b in a.blocks:
            m = measure(model, tok, tx, b, a.maxlen, "cpu", qs)
            row[f"budget_r95_b{b}"] = m["r95"]; row["entropy"] = m["entropy"]; row["rows"] = m["rows"]
        fh.write(json.dumps(row) + "\n"); fh.flush(); print(json.dumps(row), flush=True)
    fh.close()


if __name__ == "__main__":
    main()
