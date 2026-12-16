#!/usr/bin/env python3
"""E36a -- a second favourable regime: fine-tune a non-Qwen 1B-class model on text-to-SQL.

The small probe budgets of the paper come from one converged fine-tune (Qwen3, ARC grids).
H2 predicts a small budget wherever the predictive residuals are homogeneous across the
credited positions, which should hold for any converged fine-tune on structured output.
This produces such a checkpoint on a different family (SmolLM2-1.7B, Llama architecture)
and a different task (b-mc2/sql-create-context: CREATE TABLE context + question -> SQL),
for the budget and training measurements of e36b/e36c.

LoRA on every linear map (full fine-tuning with Adam does not fit in 8 GB at 1.7B), merged
into the weights at the end so the probe code sees an ordinary model.  Credited positions
are the SQL tokens and the end-of-text token; the prompt is masked.

Restart-safe: adapter, optimizer, scheduler and data position are saved every --save-every
optimizer steps to <ckpt>/state; rerunning the same command resumes.  Held-out metrics
(answer-token loss, token accuracy, teacher-forced exact match) are appended to
experiments/e36/finetune_curve.jsonl; the merged model goes to <ckpt>/merged.

    python src/e36a_sql_finetune.py
"""
import argparse, json, math, os, random, sys, time

DATA = os.path.expanduser(os.environ.get("PB_DATA_DIR", "data") + "/data/sql_create_context_v4.json")


def fmt(ex):
    return f"{ex['context']}\nQuestion: {ex['question']}\nSQL:", " " + ex["answer"]


def split(path, n_train, n_val, n_test, seed=0):
    d = json.load(open(path))
    idx = list(range(len(d)))
    random.Random(seed).shuffle(idx)
    tr = [d[i] for i in idx[:n_train]]
    va = [d[i] for i in idx[n_train:n_train + n_val]]
    te = [d[i] for i in idx[n_train + n_val:n_train + n_val + n_test]]
    return tr, va, te


def encode(tok, exs, maxlen):
    out = []
    for ex in exs:
        p, a = fmt(ex)
        pi = tok.encode(p, add_special_tokens=False)
        ai = tok.encode(a, add_special_tokens=False) + [tok.eos_token_id]
        if len(pi) + len(ai) > maxlen:
            continue
        out.append((pi, ai))
    return out


def collate(batch, pad, dev):
    import torch
    T = max(len(p) + len(a) for p, a in batch)
    ids = torch.full((len(batch), T), pad, dtype=torch.long)
    lab = torch.full((len(batch), T), -100, dtype=torch.long)
    att = torch.zeros((len(batch), T), dtype=torch.long)
    for i, (p, a) in enumerate(batch):
        s = p + a
        ids[i, :len(s)] = torch.tensor(s)
        lab[i, len(p):len(s)] = torch.tensor(a)
        att[i, :len(s)] = 1
    return ids.to(dev), lab.to(dev), att.to(dev)


def evaluate(model, recs, pad, dev, bs=16):
    """Answer-token loss, token accuracy and exact match, teacher-forced."""
    import torch, torch.nn.functional as F
    tot, n, right, em = 0.0, 0, 0, 0
    model.eval()
    with torch.no_grad():
        for i in range(0, len(recs), bs):
            ids, lab, att = collate(recs[i:i + bs], pad, dev)
            lg = model(input_ids=ids, attention_mask=att).logits[:, :-1].float()
            tg = lab[:, 1:]
            keep = tg != -100
            tot += float(F.cross_entropy(lg[keep], tg[keep], reduction="sum"))
            pred_ok = (lg.argmax(-1) == tg) & keep
            right += int(pred_ok.sum()); n += int(keep.sum())
            em += int((pred_ok.sum(1) == keep.sum(1)).sum())
    model.train()
    return {"loss": tot / max(n, 1), "acc": right / max(n, 1), "exact": em / max(len(recs), 1),
            "tokens": n, "records": len(recs)}


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--model", default="HuggingFaceTB/SmolLM2-1.7B")
    p.add_argument("--data", default=DATA)
    p.add_argument("--ckpt", default=os.path.expanduser(os.environ.get("PB_DATA_DIR", "data") + "/ckpt/e36_smollm2_sql"))
    p.add_argument("--out", default="experiments/e36")
    p.add_argument("--n-train", type=int, default=20000)
    p.add_argument("--n-val", type=int, default=500)
    p.add_argument("--n-test", type=int, default=1000)
    p.add_argument("--maxlen", type=int, default=320)
    p.add_argument("--epochs", type=int, default=2)
    p.add_argument("--micro", type=int, default=8)
    p.add_argument("--accum", type=int, default=2)
    p.add_argument("--lr", type=float, default=2e-4)
    p.add_argument("--rank", type=int, default=16)
    p.add_argument("--eval-every", type=int, default=250)
    p.add_argument("--save-every", type=int, default=250)
    p.add_argument("--seed", type=int, default=0)
    a = p.parse_args()

    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer
    from peft import LoraConfig, get_peft_model, PeftModel
    dev = "cuda"
    torch.manual_seed(a.seed)
    os.makedirs(a.out, exist_ok=True); os.makedirs(a.ckpt, exist_ok=True)
    tok = AutoTokenizer.from_pretrained(a.model)
    pad = tok.eos_token_id
    tr, va, te = split(a.data, a.n_train, a.n_val, a.n_test, a.seed)
    json.dump({"train": a.n_train, "val": a.n_val, "test": a.n_test, "seed": a.seed,
               "val_example": va[0], "test_example": te[0]}, open(a.out + "/split.json", "w"), indent=1)
    trr, var_, ter = encode(tok, tr, a.maxlen), encode(tok, va, a.maxlen), encode(tok, te, a.maxlen)
    print(f"records train {len(trr)} val {len(var_)} test {len(ter)}; "
          f"answer tokens/record {sum(len(x[1]) for x in trr)/len(trr):.1f}", flush=True)

    model = AutoModelForCausalLM.from_pretrained(a.model, dtype=torch.bfloat16).to(dev)
    model.config.use_cache = False
    model.gradient_checkpointing_enable()
    model.enable_input_require_grads()
    state_dir = a.ckpt + "/state"
    if os.path.exists(state_dir + "/adapter_config.json"):
        model = PeftModel.from_pretrained(model, state_dir, is_trainable=True)
        st = torch.load(state_dir + "/train_state.pt", map_location="cpu", weights_only=False)
        print(f"resumed at optimizer step {st['step']}", flush=True)
    else:
        cfg = LoraConfig(r=a.rank, lora_alpha=2 * a.rank, lora_dropout=0.05, bias="none",
                         target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
                         task_type="CAUSAL_LM")
        model = get_peft_model(model, cfg)
        st = None
    model.print_trainable_parameters()
    params = [q for q in model.parameters() if q.requires_grad]
    opt = torch.optim.AdamW(params, lr=a.lr, betas=(0.9, 0.95), weight_decay=0.0)
    steps_per_epoch = len(trr) // (a.micro * a.accum)
    total = steps_per_epoch * a.epochs
    warm = max(1, int(0.03 * total))
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda s: (s + 1) / warm if s < warm else 0.5 * (1 + math.cos(math.pi * (s - warm) / max(1, total - warm))))
    step = 0
    if st is not None:
        opt.load_state_dict(st["opt"]); sched.load_state_dict(st["sched"]); step = st["step"]

    curve = open(a.out + "/finetune_curve.jsonl", "a")
    if st is None:
        m0 = evaluate(model, var_, pad, dev)
        curve.write(json.dumps({"step": 0, **m0}) + "\n"); curve.flush()
        print(f"val before: {json.dumps(m0)}", flush=True)

    def save_state():
        model.save_pretrained(state_dir)
        torch.save({"opt": opt.state_dict(), "sched": sched.state_dict(), "step": step},
                   state_dir + "/train_state.pt.tmp")
        os.replace(state_dir + "/train_state.pt.tmp", state_dir + "/train_state.pt")

    t0 = time.time()
    model.train()
    log = open(a.out + "/finetune_log.jsonl", "a")
    while step < total:
        ep = step // steps_per_epoch
        order = list(range(len(trr)))
        random.Random(a.seed + 1000 * ep).shuffle(order)
        first = (step % steps_per_epoch) * a.micro * a.accum
        for b0 in range(first, steps_per_epoch * a.micro * a.accum, a.micro * a.accum):
            lsum, ntok = 0.0, 0
            for k in range(a.accum):
                sl = order[b0 + k * a.micro: b0 + (k + 1) * a.micro]
                ids, lab, att = collate([trr[i] for i in sl], pad, dev)
                out = model(input_ids=ids, attention_mask=att, labels=lab)
                n_k = int((lab[:, 1:] != -100).sum())
                (out.loss * n_k).backward()          # sum over answer tokens, normalised below
                lsum += float(out.loss) * n_k; ntok += n_k
            for q in params:
                if q.grad is not None:
                    q.grad.div_(max(ntok, 1))
            torch.nn.utils.clip_grad_norm_(params, 1.0)
            opt.step(); sched.step(); opt.zero_grad(set_to_none=True)
            step += 1
            rec = {"step": step, "of": total, "loss": round(lsum / max(ntok, 1), 4),
                   "lr": sched.get_last_lr()[0], "sec": round(time.time() - t0, 1)}
            log.write(json.dumps(rec) + "\n"); log.flush()
            if step % 25 == 0:
                print(json.dumps(rec), flush=True)
            if step % a.eval_every == 0 or step == total:
                m = evaluate(model, var_, pad, dev)
                curve.write(json.dumps({"step": step, **m}) + "\n"); curve.flush()
                print(f"val at {step}: {json.dumps(m)}", flush=True)
            if step % a.save_every == 0 or step == total:
                save_state()
            if step >= total:
                break

    # merge and save an ordinary checkpoint; score the test split with it
    merged = model.merge_and_unload()
    merged.config.use_cache = True
    mdir = a.ckpt + "/merged"
    merged.save_pretrained(mdir, safe_serialization=True)
    tok.save_pretrained(mdir)
    mt = evaluate(merged, ter, pad, dev)
    json.dump({"model": a.model, "task": "b-mc2/sql-create-context", "steps": total, "epochs": a.epochs,
               "lr": a.lr, "lora_rank": a.rank, "test": mt, "merged": mdir,
               "minutes": round((time.time() - t0) / 60, 1)}, open(a.out + "/finetune_eval.json", "w"), indent=1)
    print(f"test: {json.dumps(mt)}; merged model at {mdir}", flush=True)


if __name__ == "__main__":
    main()
