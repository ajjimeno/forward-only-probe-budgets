#!/usr/bin/env python3
"""E18: is the 16-level anomaly a property of that bin count, or of the staircase?

E14, over three seeds, had probes at 127% of a straight-through estimator at 8 quantisation
levels, 50% at 16 and 101% at 64.  E16 swept s/Delta and ruled out gradient fidelity: at all
three of those settings the probe recovers the obstructed direction at cos 0.96-0.99.  So
the deficit is in realized descent, not in direction.

The remaining suspect is the geometry.  A quantised loss is flat almost everywhere, so a
normalised step of length eta changes nothing unless it carries the stream across a bin
boundary somewhere that matters.  Two directions of nearly equal quality can therefore
differ a lot in descent simply by landing in different cells.  If that is what happens at
16 levels, it should show up as a difference in how often each method's update moves the
loss AT ALL -- a quantity neither E14 nor E16 measured.

Swept finely in levels at fixed probe step, three seeds:
  probe % / STE %        realized descent, as in E14
  cos(.,unquantised)     fidelity, as in E16, to confirm it stays flat
  flat fraction          share of (step, eta) pairs where dL is exactly 0
  |dL| when nonzero      size of the move when the update does cross something

    python src/e18_levels_sweep.py --levels 4 8 12 16 24 32 64
"""
import argparse, gzip, json, os, sys, statistics as st
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from hadamard_fwd import hadamard
import torch, torch.nn.functional as F


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--ckpt", default=os.path.expanduser(os.environ.get("PB_CTX_DIR", "assets") + "/ckpt_B_s0"))
    p.add_argument("--data", default=os.path.expanduser(os.environ.get("PB_CTX_DIR", "assets") + "/bundle/train_S.jsonl.gz"))
    p.add_argument("--levels", type=int, nargs="+", default=[4, 8, 12, 16, 24, 32, 64])
    p.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    p.add_argument("--steps", type=int, default=6)
    p.add_argument("--per-step", type=int, default=4)
    p.add_argument("--max-len", type=int, default=1024)
    p.add_argument("--etas", type=float, nargs="+", default=[0.01, 0.03])
    p.add_argument("--sigma", type=float, default=0.3)
    p.add_argument("--chunk", type=int, default=32)
    p.add_argument("--out", default="experiments/e18_levels.jsonl")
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

    def qloss(h, t_, d):
        lg = (torch.round(h / d) * d) @ W.T
        return F.cross_entropy(lg[:-1], t_[1:], reduction="none", ignore_index=-100)

    fh_out = open(a.out, "w")
    print(f"{'levels':>7s} {'Delta':>8s} {'s/Delta':>8s} | {'probe %':>8s} "
          f"{'cos p':>7s} {'cos STE':>8s} | {'flat p':>7s} {'flat STE':>9s} | "
          f"{'|dL| p':>9s} {'|dL| STE':>9s}")
    for levels in a.levels:
        per = {k: [] for k in ("pct", "cos_p", "cos_s", "flat_p", "flat_s", "mag_p", "mag_s",
                               "delta", "ratio")}
        for seed in a.seeds:
            import random
            torch.manual_seed(seed)
            recs = list(allrecs); random.Random(seed).shuffle(recs)
            recs = recs[:a.steps * a.per_step]
            master = Wd.detach().float().clone()
            dls = {"probe": [], "ste": []}
            cosa = {"probe": [], "ste": []}
            for step in range(a.steps):
                batch = [recs[(step * a.per_step + j) % len(recs)] for j in range(a.per_step)]
                Hs, Ts, Xs = [], [], []
                with torch.no_grad():
                    for i_, o_ in batch:
                        ids = torch.tensor([i_ + o_], device=dev)
                        t_ = torch.tensor([-100] * len(i_) + o_, device=dev)
                        Hs.append(model.model(input_ids=ids).last_hidden_state[0].float())
                        Ts.append(t_); Xs.append(dp[0][0].float())
                rms = torch.cat(Hs, 0).pow(2).mean().sqrt()
                delta = float(6.0 * rms / levels); s_ = a.sigma * float(rms)
                ntg = int(sum((t_[1:] != -100).sum() for t_ in Ts))
                L0 = float(sum(qloss(h, t_, delta).sum() for h, t_ in zip(Hs, Ts))) / max(ntg, 1)

                # unquantised reference and STE gradient
                gu, gs_, gw_ste = [], [], torch.zeros_like(master)
                for h, t_, x in zip(Hs, Ts, Xs):
                    keep = t_[1:] != -100
                    hv = h.detach().requires_grad_(True)
                    F.cross_entropy((hv @ W.T)[:-1], t_[1:], reduction="sum",
                                    ignore_index=-100).backward()
                    gu.append(hv.grad[:-1][keep].clone())
                    hv2 = h.detach().requires_grad_(True)
                    hq = hv2 + (torch.round(hv2 / delta) * delta - hv2).detach()
                    F.cross_entropy((hq @ W.T)[:-1], t_[1:], reduction="sum",
                                    ignore_index=-100).backward()
                    g = hv2.grad[:-1][keep]
                    gs_.append(g.clone()); gw_ste += g.T @ x[:-1][keep]
                g_un = torch.cat(gu, 0).sum(0); g_ste = torch.cat(gs_, 0).sum(0)

                Gf = []
                for h, t_ in zip(Hs, Ts):
                    dl = torch.zeros(D, h.shape[0] - 1, device=dev)
                    for i0 in range(0, D, a.chunk):
                        rows = Hp[i0:i0 + a.chunk]
                        lp = torch.stack([qloss(h + r[None, :] * s_, t_, delta) for r in rows])
                        lm = torch.stack([qloss(h - r[None, :] * s_, t_, delta) for r in rows])
                        dl[i0:i0 + len(rows)] = (lp - lm) / (2 * s_)
                    Gf.append(((Hp.T @ dl).T / D)[t_[1:] != -100])
                Gfc = torch.cat(Gf, 0)
                Xc = torch.cat([x[:-1][t_[1:] != -100] for x, t_ in zip(Xs, Ts)], 0)
                gw_p = Gfc.T @ Xc
                cosa["probe"].append(float(F.cosine_similarity(Gfc.sum(0), g_un, dim=0)))
                cosa["ste"].append(float(F.cosine_similarity(g_ste, g_un, dim=0)))

                for nm, g in (("probe", gw_p), ("ste", gw_ste)):
                    u = g / (g.norm() + 1e-12)
                    for e in a.etas:
                        Wd.data.copy_((master - e * u).to(Wd.dtype))
                        with torch.no_grad():
                            tot = 0.0
                            for i_, o_ in batch:
                                ids = torch.tensor([i_ + o_], device=dev)
                                t2 = torch.tensor([-100] * len(i_) + o_, device=dev)
                                h2 = model.model(input_ids=ids).last_hidden_state[0].float()
                                tot += float(qloss(h2, t2, delta).sum())
                        dls[nm].append(L0 - tot / max(ntg, 1))
                    Wd.data.copy_(master.to(Wd.dtype))
                master.add_(-2e-4 * gw_p / (gw_p.norm() + 1e-12))
                Wd.data.copy_(master.to(Wd.dtype))
                del Hs, Ts, Xs, Gf, Gfc; torch.cuda.empty_cache()
            mp, ms = st.mean(dls["probe"]), st.mean(dls["ste"])
            per["pct"].append(100 * mp / ms if ms else float("nan"))
            per["cos_p"].append(st.mean(cosa["probe"])); per["cos_s"].append(st.mean(cosa["ste"]))
            per["flat_p"].append(sum(1 for v in dls["probe"] if v == 0.0) / len(dls["probe"]))
            per["flat_s"].append(sum(1 for v in dls["ste"] if v == 0.0) / len(dls["ste"]))
            nzp = [abs(v) for v in dls["probe"] if v != 0.0]
            nzs = [abs(v) for v in dls["ste"] if v != 0.0]
            per["mag_p"].append(st.mean(nzp) if nzp else 0.0)
            per["mag_s"].append(st.mean(nzs) if nzs else 0.0)
            per["delta"].append(delta); per["ratio"].append(s_ / delta)
        row = {"levels": levels, **{k: round(st.mean(v), 4) for k, v in per.items()},
               "pct_sd": round(st.stdev(per["pct"]) if len(per["pct"]) > 1 else 0.0, 1)}
        fh_out.write(json.dumps(row) + "\n"); fh_out.flush()
        print(f"{levels:7d} {row['delta']:8.4f} {row['ratio']:8.2f} | {row['pct']:7.0f}% "
              f"{row['cos_p']:7.3f} {row['cos_s']:8.3f} | {row['flat_p']:7.2f} "
              f"{row['flat_s']:9.2f} | {row['mag_p']:9.2e} {row['mag_s']:9.2e}")
    fh_out.close(); hk.remove()
    print(f"\nwrote {a.out}")


if __name__ == "__main__":
    main()
