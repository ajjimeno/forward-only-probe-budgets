#!/usr/bin/env python3
"""E17: a component whose straight-through estimator is genuinely crude.

E14 found probes did not uniformly beat a straight-through estimator through a uniform
quantiser, and E16 explained why: on that quantiser STE is not a crude approximation at all
-- cos(STE, unquantised) is 0.9996 at 16 levels and 1.0000 at 64.  Probes were competing
against something nearly exact.

The fair test is a component where the identity assumption is badly wrong.  Binarisation,

    B(h) = alpha * sign(h),     alpha = mean|h|,

is that component: piecewise constant, so backpropagation through it returns an exactly
zero gradient, and it discards magnitude entirely, so the STE pretence that B is the
identity is far cruder than it was for a 64-level grid.  It is also the standard trick in
binarised networks, so the comparison is against what practitioners actually do.

Our own data makes a prediction here, which is the reason to run it.  Across E14's levels
probes beat STE by more as the quantiser coarsened -- 101% at 64 levels, 127% at 8.
Binarisation is 2 levels.  If the account in E16 is right -- that probes win exactly where
the approximation is poorest -- probes should beat STE by more than 127%.  If they do not,
that account is wrong.

    python src/e17_binarise.py --seeds 0 1 2
"""
import argparse, gzip, json, os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from hadamard_fwd import hadamard
import torch, torch.nn.functional as F


def binarise(h):
    return h.abs().mean() * torch.sign(h)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--ckpt", default=os.path.expanduser(os.environ.get("PB_CTX_DIR", "assets") + "/ckpt_B_s0"))
    p.add_argument("--data", default=os.path.expanduser(os.environ.get("PB_CTX_DIR", "assets") + "/bundle/train_S.jsonl.gz"))
    p.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    p.add_argument("--steps", type=int, default=8)
    p.add_argument("--per-step", type=int, default=4)
    p.add_argument("--max-len", type=int, default=1024)
    p.add_argument("--etas", type=float, nargs="+", default=[0.01, 0.03])
    p.add_argument("--r", type=int, default=32)
    p.add_argument("--sigma", type=float, default=0.3)
    p.add_argument("--chunk", type=int, default=32)
    p.add_argument("--out", default="experiments/e17_binarise.jsonl")
    a = p.parse_args()

    import grid_format
    from transformers import AutoModelForCausalLM, AutoTokenizer
    grid_format.patch_gqa()
    dev = "cuda"
    tok = AutoTokenizer.from_pretrained(a.ckpt)
    model = AutoModelForCausalLM.from_pretrained(a.ckpt, dtype=torch.bfloat16,
                                                 attn_implementation=grid_format.attn_impl(dev)).to(dev)
    model.eval(); model.config.use_cache = False
    for prm in model.parameters():
        prm.requires_grad_(False)
    D, L = model.config.hidden_size, model.config.num_hidden_layers
    W = model.lm_head.weight.float()
    blk = L - 1
    Wd = model.model.layers[blk].mlp.down_proj.weight
    dp = {}
    hk = model.model.layers[blk].mlp.down_proj.register_forward_pre_hook(
        lambda m, args: dp.__setitem__(0, args[0].detach()))
    Hp = hadamard(D, dev, torch.float32) * (
        (torch.randint(0, 2, (D,), device=dev) * 2 - 1).float()[None, :])

    allrecs = []
    with gzip.open(a.data, "rt") as fh:
        for line in fh:
            rec = json.loads(line)
            i_ = tok.encode(grid_format.make_prompt(rec["train"], rec["test"]["input"]), add_special_tokens=False)
            o_ = tok.encode(grid_format.grid_to_str(rec["test"]["output"]) + grid_format.EOS_TXT, add_special_tokens=False)
            if len(i_) + len(o_) <= a.max_len:
                allrecs.append((i_, o_))
            if len(allrecs) >= a.steps * a.per_step * 3:
                break

    def bloss(h, t_):
        lg = binarise(h) @ W.T
        return F.cross_entropy(lg[:-1], t_[1:], reduction="none", ignore_index=-100)

    fh_out = open(a.out, "w")
    results = {}
    cos_report = []
    for seed in a.seeds:
        import random
        torch.manual_seed(seed)
        recs = list(allrecs); random.Random(seed).shuffle(recs)
        recs = recs[:a.steps * a.per_step]
        master = Wd.detach().float().clone()
        agg = {k: {e: [] for e in a.etas} for k in
               ("backprop-exact", "backprop-STE", "probe-full", "probe-subspace")}
        nz = {"backprop-exact": 0, "backprop-STE": 0}
        for step in range(a.steps):
            batch = [recs[(step * a.per_step + j) % len(recs)] for j in range(a.per_step)]
            Hs, Ts, Xs = [], [], []
            with torch.no_grad():
                for i_, o_ in batch:
                    ids = torch.tensor([i_ + o_], device=dev)
                    t_ = torch.tensor([-100] * len(i_) + o_, device=dev)
                    Hs.append(model.model(input_ids=ids).last_hidden_state[0].float())
                    Ts.append(t_); Xs.append(dp[0][0].float())
            ntg = int(sum((t_[1:] != -100).sum() for t_ in Ts))
            L0 = float(sum(bloss(h, t_).sum() for h, t_ in zip(Hs, Ts))) / max(ntg, 1)

            gw, gsite = {}, {}
            for name, ste in (("backprop-exact", False), ("backprop-STE", True)):
                accw = torch.zeros_like(master); accg = []
                for h, t_, x in zip(Hs, Ts, Xs):
                    hv = h.detach().requires_grad_(True)
                    if ste:
                        hb = hv + (binarise(hv) - hv).detach()
                    else:
                        al = hv.abs().mean().detach()
                        hb = al * torch.sign(hv)              # zero derivative a.e.
                    lg = hb @ W.T
                    F.cross_entropy(lg[:-1], t_[1:], reduction="sum",
                                    ignore_index=-100).backward()
                    keep = t_[1:] != -100
                    g = hv.grad[:-1][keep]
                    accg.append(g); accw += g.T @ x[:-1][keep]
                gw[name] = accw; gsite[name] = torch.cat(accg, 0).sum(0)
                if float(accw.abs().max()) > 0:
                    nz[name] += 1

            Gfull = []
            for h, t_ in zip(Hs, Ts):
                s = a.sigma * float(h.pow(2).mean().sqrt())
                dl = torch.zeros(D, h.shape[0] - 1, device=dev)
                for i0 in range(0, D, a.chunk):
                    rows = Hp[i0:i0 + a.chunk]
                    lp = torch.stack([bloss(h + r[None, :] * s, t_) for r in rows])
                    lm = torch.stack([bloss(h - r[None, :] * s, t_) for r in rows])
                    dl[i0:i0 + len(rows)] = (lp - lm) / (2 * s)
                keep = t_[1:] != -100
                Gfull.append(((Hp.T @ dl).T / D)[keep])
            Gf = torch.cat(Gfull, 0)
            _, _, Vh = torch.linalg.svd(Gf, full_matrices=False)
            V = Vh[:a.r].T
            Xc = torch.cat([x[:-1][t_[1:] != -100] for x, t_ in zip(Xs, Ts)], 0)
            gw["probe-full"] = Gf.T @ Xc
            gw["probe-subspace"] = ((Gf @ V) @ V.T).T @ Xc
            gsite["probe-full"] = Gf.sum(0)
            if step == 0:
                cos_report.append(float(F.cosine_similarity(
                    gsite["probe-full"], gsite["backprop-STE"], dim=0)))

            for k, g in gw.items():
                n = g.norm()
                if float(n) == 0.0:
                    for e in a.etas: agg[k][e].append(0.0)
                    continue
                u = g / (n + 1e-12)
                for e in a.etas:
                    Wd.data.copy_((master - e * u).to(Wd.dtype))
                    with torch.no_grad():
                        tot = 0.0
                        for i_, o_ in batch:
                            ids = torch.tensor([i_ + o_], device=dev)
                            t2 = torch.tensor([-100] * len(i_) + o_, device=dev)
                            h2 = model.model(input_ids=ids).last_hidden_state[0].float()
                            tot += float(bloss(h2, t2).sum())
                    agg[k][e].append(L0 - tot / max(ntg, 1))
                Wd.data.copy_(master.to(Wd.dtype))
            gf = gw["probe-full"]
            master.add_(-2e-4 * gf / (gf.norm() + 1e-12)); Wd.data.copy_(master.to(Wd.dtype))
            del Hs, Ts, Xs, Gf; torch.cuda.empty_cache()
        for k in agg:
            for e in a.etas:
                results.setdefault((k, e), []).append(sum(agg[k][e]) / a.steps)
        results.setdefault(("nz", 0), []).append(nz)
        print(f"seed {seed}: backprop-exact nonzero in {nz['backprop-exact']}/{a.steps} steps")
    hk.remove()

    import statistics as st
    print(f"\n=== binarisation, alpha*sign(h): {len(a.seeds)} seeds x {a.steps} steps ===")
    print(f"{'method':>16s} " + "  ".join(f"{'dL @'+str(e):>22s}" for e in a.etas) + f" {'vs STE':>8s}")
    base = {e: st.mean(results[("backprop-STE", e)]) for e in a.etas}
    be = max(a.etas, key=lambda e: base[e])
    for k in ("backprop-exact", "backprop-STE", "probe-full", "probe-subspace"):
        cells, row = [], {"method": k, "seeds": len(a.seeds)}
        for e in a.etas:
            v = results[(k, e)]
            m, sd = st.mean(v), (st.stdev(v) if len(v) > 1 else 0.0)
            row[f"dL_eta{e}"] = round(m, 8); row[f"sd_eta{e}"] = round(sd, 8)
            cells.append(f"{m:+.3e} +/- {sd:.1e}".rjust(22))
        pct = 100 * st.mean(results[(k, be)]) / base[be] if base[be] else float("nan")
        row["pct_of_ste"] = round(pct, 1)
        fh_out.write(json.dumps(row) + "\n")
        print(f"{k:>16s} " + "  ".join(cells) + f" {pct:7.0f}%")
    if cos_report:
        print(f"\ncos(probe, STE) at the site, first step of each seed: "
              + ", ".join(f"{c:.3f}" for c in cos_report))
    fh_out.close()
    print(f"\nwrote {a.out}")


if __name__ == "__main__":
    main()
