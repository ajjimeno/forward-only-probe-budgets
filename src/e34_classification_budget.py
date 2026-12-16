"""E34 -- the probe budget on standard classification tasks.

With one credited position per sequence (the label), the per-position gradient matrix pooled
over a batch has one row per example.  H1/H2 predict that its budget is set by the diversity
of the residuals at the label position, which a classification prompt concentrates on a few
label tokens.  Measured here: r@q of the pooled site gradient at the label position for n
examples, next to the residual rank, and a control with the same number of rows drawn from
the positions of ordinary prose.

Data (small samples, not redistributed): SST-2 validation and AG News test, converted to
JSONL with fields text and label in data/data/{sst2,ag_news}.jsonl.

    python src/e34_classification_budget.py
"""
import argparse, json, os, random, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import torch, torch.nn.functional as F

TASKS = {
    "sst2": ("Review: {text}\nSentiment:", [" negative", " positive"]),
    "ag_news": ("Article: {text}\nTopic:", [" World", " Sports", " Business", " Technology"]),
}


def spectrum(M, qs):
    sv = torch.linalg.svdvals(M.double())
    e = sv.pow(2); cum = torch.cumsum(e, 0) / e.sum()
    return {**{f"r{int(q*100)}": int((cum < q).sum().item()) + 1 for q in qs},
            "erank": float(sv.sum() ** 2 / e.sum())}


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--model", default="Qwen/Qwen3-0.6B")
    p.add_argument("--blocks", type=int, nargs="+", default=[27, 26, 20, 14])
    p.add_argument("--n", type=int, default=256)
    p.add_argument("--samples", type=int, default=3)
    p.add_argument("--maxlen", type=int, default=256)
    p.add_argument("--shots", type=int, nargs="+", default=[0, 4],
                   help="demonstrations prepended to each prompt, taken from records not measured")
    p.add_argument("--data", default=os.path.expanduser(os.environ.get("PB_DATA_DIR", "data") + "/data"))
    p.add_argument("--out", default="experiments/e34_classification_budget.jsonl")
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
    qs = [0.90, 0.95, 0.99]
    w = model.model.layers[min(a.blocks)].mlp.down_proj.weight; w.requires_grad_(True)

    def grads(ids, rows, targets):
        """Site gradients at the given positions (rows) for the given next-token targets."""
        o = model(input_ids=ids, output_hidden_states=True)
        sites = [o.hidden_states[b + 1] for b in a.blocks]
        for s in sites: s.retain_grad()
        lg = o.logits[0][rows].float()
        F.cross_entropy(lg, targets, reduction="sum").backward()
        with torch.no_grad():
            pr = F.softmax(lg, -1)
            res = pr.clone(); res[torch.arange(len(rows)), targets] -= 1.0
            ent = float(-(pr * torch.log(pr.clamp_min(1e-30))).sum(-1).mean())
            acc = float((lg.argmax(-1) == targets).float().mean())
        out = [s.grad[0][rows].float().clone() for s in sites]
        model.zero_grad(set_to_none=True)
        return out, res, ent, acc

    fh = open(a.out, "w")

    def report(name, sample, G, R, ent, acc, extra=None):
        row = {"task": name, "sample": sample, "rows": R.shape[0], "D": D, "model": a.model,
               "entropy": ent, "accuracy": acc, **(extra or {})}
        ev = torch.linalg.eigvalsh((R @ R.T).double()).clamp_min(0).flip(0)
        sv = ev.sqrt(); cum = torch.cumsum(ev, 0) / ev.sum()
        row["resid_erank"] = float(sv.sum() ** 2 / ev.sum())
        row["resid_r95"] = int((cum < 0.95).sum().item()) + 1
        for b, g in zip(a.blocks, G):
            s = spectrum(g, qs)
            row.update({f"b{b}_r{k[1:]}": v for k, v in s.items() if k.startswith("r")})
            row[f"b{b}_erank"] = s["erank"]
        fh.write(json.dumps(row) + "\n"); fh.flush(); print(json.dumps(row), flush=True)

    for name, (tmpl, words) in TASKS.items():
        recs = [json.loads(l) for l in open(f"{a.data}/{name}.jsonl")]
        lab = [tok.encode(wd, add_special_tokens=False)[0] for wd in words]
        for shots, sample in [(k, s) for k in a.shots for s in range(a.samples)]:
            # demonstrations: the first record of each class in turn from the held-aside tail
            tail, demos = recs[a.samples * a.n:], []
            while len(demos) < shots:
                c = len(demos) % len(words)
                demos.append(next(r for r in tail if r["label"] == c and r not in demos))
            pre = "".join(tmpl.format(text=r["text"]) + words[r["label"]] + "\n\n" for r in demos)
            batch = recs[sample * a.n:(sample + 1) * a.n]
            Gs, Rs, ents, accs = [[] for _ in a.blocks], [], [], []
            for r in batch:
                ids = tok(pre + tmpl.format(text=r["text"]), return_tensors="pt").input_ids.to(dev)
                g, res, ent, acc = grads(ids, torch.tensor([ids.shape[1] - 1], device=dev),
                                         torch.tensor([lab[r["label"]]], device=dev))
                for k, gk in enumerate(g): Gs[k].append(gk)
                Rs.append(res); ents.append(ent); accs.append(acc)
            report(name, sample, [torch.cat(x, 0) for x in Gs], torch.cat(Rs, 0),
                   sum(ents) / len(ents), sum(accs) / len(accs), {"classes": len(words), "shots": shots})

    # control: the same number of rows, drawn from the positions of ordinary prose
    texts = corpus(["PROPOSAL.md", "PRIOR_ART.md", "EVIDENCE.md", "README.md",
                    "experiments/E1_bias.md", "experiments/E2_drift.md"])
    for sample in range(a.samples):
        rng = random.Random(sample)
        Gs, Rs, ents, accs = [[] for _ in a.blocks], [], [], []
        per = max(1, a.n // 16)
        for s_ in rng.sample(texts, 16):
            ids = tok(s_, return_tensors="pt", truncation=True, max_length=a.maxlen).input_ids.to(dev)
            pos = sorted(rng.sample(range(ids.shape[1] - 1), min(per, ids.shape[1] - 1)))
            rows = torch.tensor(pos, device=dev)
            g, res, ent, acc = grads(ids, rows, ids[0][rows + 1])
            for k, gk in enumerate(g): Gs[k].append(gk)
            Rs.append(res); ents.append(ent); accs.append(acc)
        report("prose control", sample, [torch.cat(x, 0) for x in Gs], torch.cat(Rs, 0),
               sum(ents) / len(ents), sum(accs) / len(accs))
    fh.close()


if __name__ == "__main__":
    main()
