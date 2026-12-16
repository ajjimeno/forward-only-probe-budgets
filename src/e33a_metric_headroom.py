#!/usr/bin/env python3
"""E33a: is there room on a token-level metric that cross-entropy does not have?

The checkpoint is converged in cross-entropy (training loss 0.0886, held-out loss does not fall
with any decoder) yet solves 7 of 125 held-out grids.  Before building a forward-only run on a
non-differentiable per-token metric, measure whether that metric has room at all under teacher
forcing, which is the only regime in which an activation-probe cycle keeps per-position credit.

Reported on the held-out tasks of E28/E29 (answer positions only, teacher-forced):
  acc        fraction of answer tokens whose argmax is the target
  margin     logit(target) - max other logit, in the model's own units; <0 means wrong
  grid_tf    fraction of grids with every answer token right under teacher forcing
  ce         mean cross-entropy, for the link to the paper's held-out loss
for the converged checkpoint and for --reset (down_proj of the top two blocks zeroed).

    python src/e33a_metric_headroom.py --out experiments/e33a_headroom.jsonl
"""
import argparse, json, os, sys, time
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--ckpt", default=os.path.expanduser(os.environ.get("PB_CTX_DIR", "assets") + "/ckpt_B_s0"))
    p.add_argument("--heldout", default=os.path.expanduser(os.environ.get("PB_CTX_DIR", "assets") + "/bundle/eval_h125.json"))
    p.add_argument("--max-length", type=int, default=2048)
    p.add_argument("--blocks", type=int, default=2)
    p.add_argument("--out", default="experiments/e33a_headroom.jsonl")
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
    for prm in model.parameters():
        prm.requires_grad_(False)
    L = model.config.num_hidden_layers
    targets = list(range(L - a.blocks, L))
    saved = {b: model.model.layers[b].mlp.down_proj.weight.data.clone() for b in targets}

    pairs = [(task["train"], q) for task in json.load(open(a.heldout))
             for q in (task["test"] if isinstance(task["test"], list) else [task["test"]])]
    enc = []
    for demos, q in pairs:
        o_ = tok.encode(grid_format.grid_to_str(q["output"]) + grid_format.EOS_TXT, add_special_tokens=False)
        i_ = tok.encode(grid_format.make_prompt(demos, q["input"]), add_special_tokens=False)
        if len(i_) + len(o_) <= a.max_length:
            enc.append((i_, o_))
    print(f"held-out tasks {len(enc)} of {len(pairs)}", flush=True)

    def measure(label):
        t0 = time.time()
        ntok = nright = ngrid = ngrid_ok = 0; ce = 0.0; margins = []
        with torch.no_grad():
            for i_, o_ in enc:
                ids = torch.tensor([i_ + o_], device=dev)
                lg = model(input_ids=ids).logits[0][len(i_) - 1:-1].float()   # predicts the answer tokens
                tg = torch.tensor(o_, device=dev)
                ce += float(torch.nn.functional.cross_entropy(lg, tg, reduction="sum"))
                tl = lg.gather(1, tg[:, None])[:, 0]
                lg2 = lg.clone(); lg2.scatter_(1, tg[:, None], float("-inf"))
                m = tl - lg2.max(1).values
                margins.append(m.cpu())
                right = m > 0
                nright += int(right.sum()); ntok += len(o_)
                ngrid += 1; ngrid_ok += int(bool(right.all()))
        m = torch.cat(margins)
        qs = torch.quantile(m, torch.tensor([0.01, 0.05, 0.1, 0.25, 0.5]))
        rec = {"ckpt": label, "tasks": ngrid, "tokens": ntok, "ce": ce / ntok,
               "acc": nright / ntok, "wrong_tokens": ntok - nright,
               "grid_tf": ngrid_ok / ngrid, "grids_tf_ok": ngrid_ok,
               "margin_q01": float(qs[0]), "margin_q05": float(qs[1]), "margin_q10": float(qs[2]),
               "margin_q25": float(qs[3]), "margin_median": float(qs[4]),
               "frac_margin_lt_1": float((m < 1).float().mean()),
               "frac_margin_lt_3": float((m < 3).float().mean()), "sec": time.time() - t0}
        print(json.dumps(rec), flush=True)
        with open(a.out, "a") as f:
            f.write(json.dumps(rec) + "\n")

    measure("converged")
    for b in targets:
        model.model.layers[b].mlp.down_proj.weight.data.zero_()
    measure(f"reset_top{a.blocks}")
    for b in targets:
        model.model.layers[b].mlp.down_proj.weight.data.copy_(saved[b])


if __name__ == "__main__":
    main()
