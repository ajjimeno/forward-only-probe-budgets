#!/usr/bin/env python3
"""E36b -- the probe budget of a second converged fine-tune (SmolLM2-1.7B on text-to-SQL).

Same statistic as the paper's budget tables: r@q of the per-position site gradient matrix at
the credited positions, pooled over records, at several depths, next to the effective rank of
the predictive residuals (H2).  Four conditions separate task from convergence:

    fine-tuned model / SQL records      the second favourable regime (the claim under test)
    base model       / SQL records      the same task before fine-tuning
    fine-tuned model / prose            the fine-tuned model off its task
    base model       / prose            the pretraining regime of the paper's width tables

Records are the held-out test split of e36a (never trained on); the prompt is masked and the
SQL tokens plus end-of-text are credited, as in training.  Each sample pools about the same
number of credited rows as the paper's depth sweep (six ARC records, ~660 rows); three
disjoint samples give the spread.

    python src/e36b_sql_budget.py --finetuned data/ckpt/e36_smollm2_sql/merged
"""
import argparse, json, os, random, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import torch, torch.nn.functional as F
from e36a_sql_finetune import split, encode


def spectrum(M, qs):
    sv = torch.linalg.svdvals(M.double())
    e = sv.pow(2); cum = torch.cumsum(e, 0) / e.sum()
    return {**{f"r{int(q*100)}": int((cum < q).sum().item()) + 1 for q in qs},
            "erank": float(sv.sum() ** 2 / e.sum())}


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--base", default="HuggingFaceTB/SmolLM2-1.7B")
    p.add_argument("--finetuned", default=os.path.expanduser(os.environ.get("PB_DATA_DIR", "data") + "/ckpt/e36_smollm2_sql/merged"))
    p.add_argument("--data", default=os.path.expanduser(os.environ.get("PB_DATA_DIR", "data") + "/data/sql_create_context_v4.json"))
    p.add_argument("--rows", type=int, default=660, help="credited rows pooled per sample")
    p.add_argument("--samples", type=int, default=3)
    p.add_argument("--blocks", type=int, nargs="+", default=None,
                   help="default: L-1, L-2, 2L/3, L/2, L/4, 0 as in the breadth runs")
    p.add_argument("--maxlen", type=int, default=320)
    p.add_argument("--out", default="experiments/e36/e36b_budget.jsonl")
    a = p.parse_args()
    from transformers import AutoModelForCausalLM, AutoTokenizer
    from e8_width import corpus
    import grid_format
    grid_format.patch_gqa()
    dev = "cuda"
    qs = [0.90, 0.95, 0.99]
    tok = AutoTokenizer.from_pretrained(a.base)
    _, _, te = split(a.data, 20000, 500, 1000, 0)          # the e36a split, test part
    sql = encode(tok, te, a.maxlen)
    prose = corpus(["PROPOSAL.md", "PRIOR_ART.md", "EVIDENCE.md", "README.md",
                    "experiments/E1_bias.md", "experiments/E2_drift.md",
                    "experiments/E8_width.md", "experiments/E3_precision.md"])
    random.Random(0).shuffle(prose)
    os.makedirs(os.path.dirname(a.out), exist_ok=True)
    fh = open(a.out, "a")

    for mname, mpath in (("finetuned", a.finetuned), ("base", a.base)):
        model = AutoModelForCausalLM.from_pretrained(mpath, dtype=torch.bfloat16,
                                                     attn_implementation=grid_format.attn_impl(dev)).to(dev)
        model.eval(); model.config.use_cache = False
        for prm in model.parameters():
            prm.requires_grad_(False)
        L, D = model.config.num_hidden_layers, model.config.hidden_size
        blocks = a.blocks or sorted({L - 1, L - 2, (2 * L) // 3, L // 2, L // 4, 0})
        # requires_grad propagates forward: a parameter in the lowest site block must carry it
        model.model.layers[min(blocks)].mlp.down_proj.weight.requires_grad_(True)
        print(f"{mname}: {mpath}  L={L} D={D} sites {blocks}", flush=True)

        def grads(ids, rows, targets):
            o = model(input_ids=ids, output_hidden_states=True)
            sites = [o.hidden_states[b + 1] for b in blocks]
            for s in sites:
                s.retain_grad()
            lg = o.logits[0][rows].float()
            F.cross_entropy(lg, targets, reduction="sum").backward()
            with torch.no_grad():
                pr = F.softmax(lg, -1)
                res = pr.clone(); res[torch.arange(len(rows)), targets] -= 1.0
                acc = float((lg.argmax(-1) == targets).float().mean())
                loss = float(F.cross_entropy(lg, targets))
            out = [s.grad[0][rows].float().clone() for s in sites]
            model.zero_grad(set_to_none=True)
            return out, res, acc, loss

        def report(cond, sample, G, R, accs, losses, nrec):
            row = {"model": mname, "path": mpath, "data": cond, "sample": sample, "records": nrec,
                   "rows": R.shape[0], "D": D, "L": L, "acc": sum(accs) / len(accs),
                   "loss": sum(losses) / len(losses)}
            ev = torch.linalg.eigvalsh((R @ R.T).double()).clamp_min(0).flip(0)
            sv = ev.sqrt(); cum = torch.cumsum(ev, 0) / ev.sum()
            row["resid_erank"] = float(sv.sum() ** 2 / ev.sum())
            row["resid_r95"] = int((cum < 0.95).sum().item()) + 1
            for b, g in zip(blocks, G):
                s = spectrum(g, qs)
                row.update({f"b{b}_{k}": v for k, v in s.items()})
            fh.write(json.dumps(row) + "\n"); fh.flush(); print(json.dumps(row), flush=True)

        # SQL: consecutive disjoint slices of the test split until `rows` credited rows
        pos = 0
        for sample in range(a.samples):
            Gs, Rs, accs, losses, n, nrec = [[] for _ in blocks], [], [], [], 0, 0
            while n < a.rows and pos < len(sql):
                pi, ai = sql[pos]; pos += 1
                s = pi + ai
                ids = torch.tensor([s], device=dev)
                rows = torch.arange(len(pi) - 1, len(s) - 1, device=dev)      # predict each answer token
                tg = torch.tensor(ai, device=dev)
                g, res, acc, loss = grads(ids, rows, tg)
                for k, gk in enumerate(g):
                    Gs[k].append(gk)
                Rs.append(res); accs.append(acc); losses.append(loss); n += len(ai); nrec += 1
            report("sql", sample, [torch.cat(x, 0) for x in Gs], torch.cat(Rs, 0), accs, losses, nrec)

        # prose: whole passages, every position credited, until `rows` rows
        pos = 0
        for sample in range(a.samples):
            Gs, Rs, accs, losses, n, nrec = [[] for _ in blocks], [], [], [], 0, 0
            while n < a.rows and pos < len(prose):
                ids = tok(prose[pos], return_tensors="pt", truncation=True, max_length=a.maxlen).input_ids.to(dev)
                pos += 1
                T = ids.shape[1]
                take = min(T - 1, a.rows - n)
                rows = torch.arange(0, take, device=dev)
                g, res, acc, loss = grads(ids, rows, ids[0][1:take + 1])
                for k, gk in enumerate(g):
                    Gs[k].append(gk)
                Rs.append(res); accs.append(acc); losses.append(loss); n += take; nrec += 1
            report("prose", sample, [torch.cat(x, 0) for x in Gs], torch.cat(Rs, 0), accs, losses, nrec)
        del model; torch.cuda.empty_cache()
    fh.close()


if __name__ == "__main__":
    main()
