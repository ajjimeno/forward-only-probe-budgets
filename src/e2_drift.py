#!/usr/bin/env python3
"""E2: does the site gradient's subspace drift slowly enough to track?

C3 found that one pooled r-dimensional subspace holds ~99.6% of the per-position site
gradient energy across unrelated records, at r=32 of D=1024.  That was measured at a FIXED
checkpoint.  A forward-only trainer cannot see those gradients: it would have to fit the
subspace from probes, spend a full cycle every m steps to refresh it, and use r probes in
between -- amortised (D + (m-1)r)/m, which is a win only if the subspace the trainer fitted
at step t still explains the gradient at step t+k.

This trains the same parameter slice the item-399 arms trained (mlp.down_proj of the top
blocks) and, at every step, measures how much of THAT step's gradient energy is captured by
the subspace fitted at earlier steps.  The headline number is `cap(V_0)`: the fraction
explained by the step-0 subspace, as a function of step.

The updates here are autograd, not forward-only.  That is a deliberate substitution: the
full cycle reproduces the true site gradient at cos 0.999920, so the trajectories coincide
to well within the effect being measured, and autograd costs one backward instead of 2D
forwards.
"""
import argparse, gzip, json, math, os, sys, time
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import torch, torch.nn.functional as F


def topV(G, r):
    _, _, Vh = torch.linalg.svd(G, full_matrices=False)
    return Vh[:min(r, Vh.shape[0])].T.contiguous()


def captured(G, V):
    """fraction of G's energy inside the column space of orthonormal V."""
    return float((G @ V).pow(2).sum() / G.pow(2).sum())


def overlap(A, B):
    r = min(A.shape[1], B.shape[1])
    return float((A[:, :r].T @ B[:, :r]).pow(2).sum() / r)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--ckpt", default=os.path.expanduser(os.environ.get("PB_CTX_DIR", "assets") + "/ckpt_B_s0"))
    p.add_argument("--data", default=os.path.expanduser(os.environ.get("PB_CTX_DIR", "assets") + "/bundle/train_S.jsonl.gz"))
    p.add_argument("--site", type=int, default=26, help="block whose OUTPUT is the site")
    p.add_argument("--blocks", type=int, default=2, help="train down_proj of the top N blocks")
    p.add_argument("--steps", type=int, default=24)
    p.add_argument("--per-step", type=int, default=6, help="records per optimizer step")
    p.add_argument("--max-len", type=int, default=2048)
    p.add_argument("--lr", type=float, default=2e-4)
    p.add_argument("--ranks", type=int, nargs="+", default=[8, 16, 32])
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--out", default="experiments/e2_drift.jsonl")
    a = p.parse_args()

    import grid_format
    from transformers import AutoModelForCausalLM, AutoTokenizer
    grid_format.patch_gqa()
    dev = "cuda"
    torch.manual_seed(a.seed)
    tok = AutoTokenizer.from_pretrained(a.ckpt)
    model = AutoModelForCausalLM.from_pretrained(a.ckpt, dtype=torch.bfloat16,
                                                 attn_implementation=grid_format.attn_impl(dev)).to(dev)
    model.eval(); model.config.use_cache = False
    D, L = model.config.hidden_size, model.config.num_hidden_layers
    for prm in model.parameters():
        prm.requires_grad_(False)
    targets = list(range(L - a.blocks, L))
    tp = []
    for b in targets:
        w = model.model.layers[b].mlp.down_proj.weight
        w.requires_grad_(True); tp.append(w)
    master = [w.detach().float().clone() for w in tp]
    mom = [torch.zeros_like(w) for w in master]
    vel = [torch.zeros_like(w) for w in master]
    print(f"site = output of block {a.site}; training down_proj of {targets} "
          f"({sum(w.numel() for w in tp)/1e6:.1f}M params); D = {D}")

    recs = []
    with gzip.open(a.data, "rt") as fh:
        for line in fh:
            rec = json.loads(line)
            inp = tok.encode(grid_format.make_prompt(rec["train"], rec["test"]["input"]), add_special_tokens=False)
            out = tok.encode(grid_format.grid_to_str(rec["test"]["output"]) + grid_format.EOS_TXT, add_special_tokens=False)
            if len(inp) + len(out) > a.max_len:
                continue
            recs.append((inp, out))
            if len(recs) >= a.steps * a.per_step:
                break
    print(f"{len(recs)} records <= {a.max_len} tokens\n")

    Vhist, log = {}, []
    fh = open(a.out, "w")
    for step in range(a.steps):
        Gs, tot_loss, ntok = [], 0.0, 0
        for j in range(a.per_step):
            inp, out = recs[(step * a.per_step + j) % len(recs)]
            ids = torch.tensor([inp + out], device=dev)
            tgt = torch.tensor([-100] * len(inp) + out, device=dev)
            o = model(input_ids=ids, output_hidden_states=True)
            site = o.hidden_states[a.site + 1]
            site.retain_grad()
            loss = F.cross_entropy(o.logits[0][:-1].float(), tgt[1:], reduction="sum", ignore_index=-100)
            loss.backward()
            keep = (tgt[1:] != -100)
            Gs.append(site.grad[0][:-1][keep].float().clone())
            tot_loss += float(loss); ntok += int(keep.sum())
            del o, site, loss
            torch.cuda.empty_cache()
        G = torch.cat(Gs, 0)

        rec_row = {"step": step, "loss": round(tot_loss / max(ntok, 1), 4), "rows": G.shape[0],
                   "gnorm": round(float(G.norm()), 6)}
        for r in a.ranks:
            V = topV(G, r)
            Vhist.setdefault(r, []).append(V)
            rec_row[f"self_r{r}"] = round(captured(G, V), 4)
            rec_row[f"cap_V0_r{r}"] = round(captured(G, Vhist[r][0]), 4)
            if step > 0:
                rec_row[f"cap_Vprev_r{r}"] = round(captured(G, Vhist[r][step - 1]), 4)
                rec_row[f"ov_V0_r{r}"] = round(overlap(V, Vhist[r][0]), 4)
        log.append(rec_row); fh.write(json.dumps(rec_row) + "\n"); fh.flush()
        if step % 4 == 0 or step == a.steps - 1:
            bits = "  ".join(f"r{r}: self {rec_row[f'self_r{r}']:.3f} V0 {rec_row[f'cap_V0_r{r}']:.3f}"
                             for r in a.ranks)
            print(f"step {step:3d} loss {rec_row['loss']:.4f}  {bits}")

        # Adam on the trained slice
        t_ = step + 1
        for w, m_, v_, prm in zip(master, mom, vel, tp):
            g = prm.grad.detach().float()
            m_.mul_(0.9).add_(g, alpha=0.1)
            v_.mul_(0.95).addcmul_(g, g, value=0.05)
            w.addcdiv_(m_ / (1 - 0.9 ** t_), (v_ / (1 - 0.95 ** t_)).sqrt().add_(1e-8), value=-a.lr)
            prm.data.copy_(w.to(prm.dtype)); prm.grad = None
        del G, Gs; torch.cuda.empty_cache()
    fh.close()

    print(f"\n=== energy of step-t gradient captured by the step-0 subspace ===")
    print(f"{'step':>5s} " + "  ".join(f"{'cap V0 r'+str(r):>12s} {'self r'+str(r):>9s}" for r in a.ranks))
    for row in log:
        print(f"{row['step']:5d} " + "  ".join(
            f"{row[f'cap_V0_r{r}']:12.4f} {row[f'self_r{r}']:9.4f}" for r in a.ranks))
    for r in a.ranks:
        c = [row[f"cap_V0_r{r}"] for row in log]
        s_ = [row[f"self_r{r}"] for row in log]
        print(f"\nr={r}: step-0 subspace captures {c[0]:.4f} at step 0, {c[len(c)//2]:.4f} at "
              f"step {len(c)//2}, {c[-1]:.4f} at step {len(c)-1}; "
              f"a freshly fitted subspace captures {sum(s_)/len(s_):.4f} on average")
    print(f"\nwrote {a.out}")


if __name__ == "__main__":
    main()
