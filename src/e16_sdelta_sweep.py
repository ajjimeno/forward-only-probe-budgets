#!/usr/bin/env python3
"""E16: why does probing through a quantiser have a minimum at s ~ Delta?

E14 found, reproducibly over three seeds, that probes reach 127% of a straight-through
estimator at 8 quantisation levels, 50% at 16, and 101% at 64 -- a minimum near
s/Delta ~ 0.8 that the precision rule of E3 does not predict.  E3 says accuracy improves
monotonically once the step clears the discretisation.

There is a reference E14 did not use.  The quantised loss L(Q(h)) is piecewise constant, so
its true gradient is zero almost everywhere and there is nothing to compare against -- but
the UNQUANTISED loss L(h) has an ordinary autograd gradient, and that is the direction the
quantiser is obstructing.  Asking how well a probe through Q recovers it, as a function of
s/Delta, turns an anomaly into a measurement.

The hypothesis this tests: a probe at scale s does not estimate the gradient of L(Q(.)) at
all.  It estimates the gradient of L(Q(.)) SMOOTHED at scale s, and s therefore selects
which objective is being descended.  For s << Delta the smoothed function is still nearly
piecewise constant; for s >> Delta the smoothing washes the quantiser out and the recovered
direction should approach the unquantised gradient.  If the minimum is an interference
between the smoothing width and the bin spacing, it should sit near s ~ Delta and appear at
every Delta, which is what a sweep can show and a three-point comparison cannot.

Measured at each s, with Delta fixed:
  cos(g_probe, g_unquantised)   does the probe recover the obstructed direction?
  cos(g_probe, g_STE)           does it agree with the standard workaround?
  zero-response fraction        probes whose central difference is exactly 0
  |g_probe| / |g_unquantised|   scale of the recovered direction

    python src/e16_sdelta_sweep.py --levels 16 --nrec 3
"""
import argparse, gzip, json, math, os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from hadamard_fwd import hadamard
import torch, torch.nn.functional as F


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--ckpt", default=os.path.expanduser(os.environ.get("PB_CTX_DIR", "assets") + "/ckpt_B_s0"))
    p.add_argument("--data", default=os.path.expanduser(os.environ.get("PB_CTX_DIR", "assets") + "/bundle/train_S.jsonl.gz"))
    p.add_argument("--levels", type=int, nargs="+", default=[8, 16, 64])
    p.add_argument("--ratios", type=float, nargs="+",
                   default=[0.05, 0.1, 0.2, 0.4, 0.6, 0.8, 1.0, 1.4, 2.0, 3.0, 5.0, 8.0])
    p.add_argument("--nrec", type=int, default=3)
    p.add_argument("--max-len", type=int, default=1024)
    p.add_argument("--chunk", type=int, default=64)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--out", default="experiments/e16_sdelta.jsonl")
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
    for prm in model.parameters():
        prm.requires_grad_(False)
    D = model.config.hidden_size
    W = model.lm_head.weight.float()
    H = hadamard(D, dev, torch.float32)
    Hp = H * ((torch.randint(0, 2, (D,), device=dev) * 2 - 1).float()[None, :])

    recs = []
    with gzip.open(a.data, "rt") as fh:
        for line in fh:
            rec = json.loads(line)
            i_ = tok.encode(grid_format.make_prompt(rec["train"], rec["test"]["input"]), add_special_tokens=False)
            o_ = tok.encode(grid_format.grid_to_str(rec["test"]["output"]) + grid_format.EOS_TXT, add_special_tokens=False)
            if len(i_) + len(o_) <= a.max_len:
                recs.append((i_, o_))
            if len(recs) >= a.nrec * 4:
                break
    import random
    random.Random(a.seed).shuffle(recs)      # the seed must move the sample (cf. E10)
    recs = recs[:a.nrec]

    # clean streams, the unquantised autograd gradient, and the STE gradient
    Hs, Ts, Gu, Gste = [], [], [], []
    for i_, o_ in recs:
        ids = torch.tensor([i_ + o_], device=dev)
        t_ = torch.tensor([-100] * len(i_) + o_, device=dev)
        with torch.no_grad():
            h = model.model(input_ids=ids).last_hidden_state[0].float()
        hv = h.detach().requires_grad_(True)
        lg = hv @ W.T
        F.cross_entropy(lg[:-1], t_[1:], reduction="sum", ignore_index=-100).backward()
        keep = t_[1:] != -100
        Gu.append(hv.grad[:-1][keep].clone())
        Hs.append(h); Ts.append(t_)
    g_un = torch.cat(Gu, 0).sum(0)
    rms = torch.cat(Hs, 0).pow(2).mean().sqrt()
    print(f"D = {D}, rms(h) = {float(rms):.4f}, |g_unquantised| = {float(g_un.norm()):.4e}\n")

    def qloss(h, t_, delta):
        hq = torch.round(h / delta) * delta
        lg = hq @ W.T
        return F.cross_entropy(lg[:-1], t_[1:], reduction="none", ignore_index=-100)

    fh_out = open(a.out, "w")
    for levels in a.levels:
        delta = float(6.0 * rms / levels)
        # STE gradient at this delta
        acc = []
        for h, t_ in zip(Hs, Ts):
            hv = h.detach().requires_grad_(True)
            hq = hv + (torch.round(hv / delta) * delta - hv).detach()   # STE
            lg = hq @ W.T
            F.cross_entropy(lg[:-1], t_[1:], reduction="sum", ignore_index=-100).backward()
            keep = t_[1:] != -100
            acc.append(hv.grad[:-1][keep].clone())
        g_ste = torch.cat(acc, 0).sum(0)
        print(f"--- {levels} levels, Delta = {delta:.4f}, "
              f"cos(STE, unquantised) = "
              f"{float(F.cosine_similarity(g_ste, g_un, dim=0)):.4f} ---")
        print(f"{'s/Delta':>8s} {'s':>9s} {'cos(probe,unq)':>15s} {'cos(probe,STE)':>15s} "
              f"{'zero resp.':>11s} {'|g|/|g_unq|':>12s}")
        for ratio in a.ratios:
            s = ratio * delta
            gs, nzero, ntot = [], 0, 0
            for h, t_ in zip(Hs, Ts):
                l0 = qloss(h, t_, delta)
                dl = torch.zeros(D, h.shape[0] - 1, device=dev)
                for i0 in range(0, D, a.chunk):
                    rows = Hp[i0:i0 + a.chunk]
                    lp = torch.stack([qloss(h + r[None, :] * s, t_, delta) for r in rows])
                    lm = torch.stack([qloss(h - r[None, :] * s, t_, delta) for r in rows])
                    diff = lp - lm
                    nzero += int((diff == 0).sum()); ntot += diff.numel()
                    dl[i0:i0 + len(rows)] = diff / (2 * s)
                keep = t_[1:] != -100
                gs.append(((Hp.T @ dl).T / D)[keep])
            g = torch.cat(gs, 0).sum(0)
            row = {"levels": levels, "delta": delta, "ratio": ratio, "s": s,
                   "cos_unq": round(float(F.cosine_similarity(g, g_un, dim=0)), 4),
                   "cos_ste": round(float(F.cosine_similarity(g, g_ste, dim=0)), 4),
                   "zero_frac": round(nzero / max(ntot, 1), 4),
                   "norm_ratio": round(float(g.norm() / g_un.norm()), 4)}
            fh_out.write(json.dumps(row) + "\n"); fh_out.flush()
            print(f"{ratio:8.2f} {s:9.4f} {row['cos_unq']:15.4f} {row['cos_ste']:15.4f} "
                  f"{row['zero_frac']:11.3f} {row['norm_ratio']:12.4f}")
        print()
    fh_out.close()
    print(f"wrote {a.out}")


if __name__ == "__main__":
    main()
