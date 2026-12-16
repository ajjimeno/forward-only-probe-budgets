#!/usr/bin/env python3
"""E14: train through a component that has no gradient at all.

Every experiment so far runs on a fully differentiable network and uses autograd as ground
truth.  That is fine for measuring fidelity, but it never exercises the setting the whole
method is for: a forward path containing something backpropagation cannot differentiate.

Here we put one in.  A hard quantiser

    Q(h) = Delta * round(h / Delta)

sits between the trained parameter and the loss.  `round` has zero derivative almost
everywhere, so backpropagation through it returns an exactly zero gradient -- not a bad
gradient, no gradient.  The standard workaround is a straight-through estimator (STE),
which pretends Q is the identity in the backward pass and is an approximation whose error
nobody bounds.  A probe needs none of this: it only asks what the loss does when the input
moves, and Q is an ordinary function of its input.

The connection to the precision rule is exact, and is the second thing measured here.  A
probe smaller than the quantisation bin cannot move Q(h) at all, so the response is
identically zero -- the same floor as the bfloat16 ulp, with Delta in place of eps.  The
step must clear the discretisation, whatever produced it.

Compared, all on the same batch at the same weights (the paired line search of E4b):
  backprop-exact   autograd through round        -- expected to be identically zero
  backprop-STE     autograd pretending Q = id    -- the usual approximation
  probe-subspace   r probes through Q            -- our decoder, no backward pass
  probe-full       D probes through Q            -- the exact cycle, same

    python src/e14_nondifferentiable.py --levels 8 16 64
"""
import argparse, gzip, json, os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from hadamard_fwd import hadamard
import torch, torch.nn.functional as F


class HardQuant(torch.autograd.Function):
    """Q(h) = delta * round(h/delta).  Backward returns ZERO: the true derivative."""
    @staticmethod
    def forward(ctx, h, delta):
        return torch.round(h / delta) * delta

    @staticmethod
    def backward(ctx, g):
        return torch.zeros_like(g), None


class STEQuant(torch.autograd.Function):
    """The usual workaround: identity in the backward pass."""
    @staticmethod
    def forward(ctx, h, delta):
        return torch.round(h / delta) * delta

    @staticmethod
    def backward(ctx, g):
        return g, None


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--ckpt", default=os.path.expanduser(os.environ.get("PB_CTX_DIR", "assets") + "/ckpt_B_s0"))
    p.add_argument("--data", default=os.path.expanduser(os.environ.get("PB_CTX_DIR", "assets") + "/bundle/train_S.jsonl.gz"))
    p.add_argument("--levels", type=int, nargs="+", default=[8, 16, 64],
                   help="quantisation levels across +-3 rms: fewer = coarser")
    p.add_argument("--steps", type=int, default=10)
    p.add_argument("--per-step", type=int, default=4)
    p.add_argument("--max-len", type=int, default=1024)
    p.add_argument("--etas", type=float, nargs="+", default=[0.01, 0.03])
    p.add_argument("--r", type=int, default=32)
    p.add_argument("--sigma", type=float, default=0.3)
    p.add_argument("--chunk", type=int, default=32)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--out", default="experiments/e14_nondiff.jsonl")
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
    D, L = model.config.hidden_size, model.config.num_hidden_layers
    W = model.lm_head.weight.float()
    blk = L - 1
    Wd = model.model.layers[blk].mlp.down_proj.weight
    dp = {}
    hk = model.model.layers[blk].mlp.down_proj.register_forward_pre_hook(
        lambda m, args: dp.__setitem__(0, args[0].detach()))

    recs = []
    with gzip.open(a.data, "rt") as fh:
        for line in fh:
            rec = json.loads(line)
            i_ = tok.encode(grid_format.make_prompt(rec["train"], rec["test"]["input"]), add_special_tokens=False)
            o_ = tok.encode(grid_format.grid_to_str(rec["test"]["output"]) + grid_format.EOS_TXT, add_special_tokens=False)
            if len(i_) + len(o_) <= a.max_len:
                recs.append((i_, o_))
            if len(recs) >= a.steps * a.per_step * 3:
                break
    # the seed must move the DATA; the decoders are otherwise deterministic, so
    # without this repeated 'seeds' return near-identical numbers (see E10).
    import random
    random.Random(a.seed).shuffle(recs)
    recs = recs[:a.steps * a.per_step]

    Hmat = hadamard(D, dev, torch.float32)
    sg = (torch.randint(0, 2, (D,), device=dev) * 2 - 1).float()
    Hp = Hmat * sg[None, :]
    fh_out = open(a.out, "w")

    def loss_through_Q(h, tgt, delta, fn=None):
        """CE of the head on a quantised stream.  fn=None means plain forward (no graph)."""
        hq = (torch.round(h / delta) * delta) if fn is None else fn.apply(h, delta)
        lg = hq @ W.T if hq.dim() == 2 else hq.float() @ W.T
        return F.cross_entropy(lg[:-1], tgt[1:], reduction="none", ignore_index=-100)

    print(f"site = block {blk} output, D = {D}; quantiser between the stream and the head\n")
    for levels in a.levels:
        master = Wd.detach().float().clone()
        agg = {k: {e: [] for e in a.etas} for k in
               ("backprop-exact", "backprop-STE", "probe-subspace", "probe-full")}
        nz = {"backprop-exact": 0, "backprop-STE": 0}
        delta_rep = None
        for step in range(a.steps):
            batch = [recs[(step * a.per_step + j) % len(recs)] for j in range(a.per_step)]
            # clean pass: stream, delta, baseline loss
            Hs, Ts, Xs = [], [], []
            with torch.no_grad():
                for i_, o_ in batch:
                    ids = torch.tensor([i_ + o_], device=dev)
                    t_ = torch.tensor([-100] * len(i_) + o_, device=dev)
                    h = model.model(input_ids=ids).last_hidden_state[0].float()
                    Hs.append(h); Ts.append(t_); Xs.append(dp[0][0].float())
            rms = torch.cat(Hs, 0).pow(2).mean().sqrt()
            delta = float(6.0 * rms / levels)             # levels across +-3 rms
            delta_rep = delta
            L0 = float(sum(loss_through_Q(h, t_, delta).sum() for h, t_ in zip(Hs, Ts)))
            ntg = int(sum((t_[1:] != -100).sum() for t_ in Ts))
            L0 /= max(ntg, 1)

            # ---- the two backprop variants ----
            gw = {}
            for name, fn in (("backprop-exact", HardQuant), ("backprop-STE", STEQuant)):
                acc = torch.zeros_like(master)
                for h, t_, x in zip(Hs, Ts, Xs):
                    hv = h.detach().requires_grad_(True)
                    loss = fn.apply(hv, delta)
                    lg = loss @ W.T
                    l = F.cross_entropy(lg[:-1], t_[1:], reduction="sum", ignore_index=-100)
                    l.backward()
                    keep = t_[1:] != -100
                    g = hv.grad[:-1][keep]
                    acc += g.T @ x[:-1][keep]
                gw[name] = acc
                if float(acc.abs().max()) > 0:
                    nz[name] += 1

            # ---- probes through Q: full cycle and r-subspace ----
            d_all = []
            for h, t_ in zip(Hs, Ts):
                s = a.sigma * float(h.pow(2).mean().sqrt())
                l0 = loss_through_Q(h, t_, delta)
                dl = torch.zeros(D, h.shape[0] - 1, device=dev)
                for i0 in range(0, D, a.chunk):
                    rows = Hp[i0:i0 + a.chunk]
                    lp = torch.stack([loss_through_Q(h + r_[None, :] * s, t_, delta) for r_ in rows])
                    lm = torch.stack([loss_through_Q(h - r_[None, :] * s, t_, delta) for r_ in rows])
                    dl[i0:i0 + len(rows)] = (lp - lm) / (2 * s)
                d_all.append(dl)
            Gfull, Gsub = [], []
            for dl, t_ in zip(d_all, Ts):
                g = (Hp.T @ dl).T                       # (T-1, D)
                keep = t_[1:] != -100
                Gfull.append(g[keep] / D)
            Gf = torch.cat(Gfull, 0)
            _, _, Vh = torch.linalg.svd(Gf, full_matrices=False)
            V = Vh[:a.r].T
            Gs_ = (Gf @ V) @ V.T
            Xc = torch.cat([x[:-1][t_[1:] != -100] for x, t_ in zip(Xs, Ts)], 0)
            gw["probe-full"] = Gf.T @ Xc
            gw["probe-subspace"] = Gs_.T @ Xc

            # ---- paired line search ----
            for k, g in gw.items():
                n = g.norm()
                if float(n) == 0.0:
                    for e in a.etas:
                        agg[k][e].append(0.0)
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
                            tot += float(loss_through_Q(h2, t2, delta).sum())
                    agg[k][e].append(L0 - tot / max(ntg, 1))
                Wd.data.copy_(master.to(Wd.dtype))
            gf = gw["probe-full"]
            master.add_(-2e-4 * gf / (gf.norm() + 1e-12)); Wd.data.copy_(master.to(Wd.dtype))
            del Hs, Ts, Xs, d_all, Gf, Gs_; torch.cuda.empty_cache()

        print(f"--- {levels} quantisation levels (bin Delta = {delta_rep:.4f}, "
              f"probe step s = {a.sigma:.2f} rms = {a.sigma*float(rms):.4f}, "
              f"s/Delta = {a.sigma*float(rms)/delta_rep:.2f}) ---")
        print(f"{'method':>16s} {'nonzero grad':>13s} " +
              "  ".join(f"{'dL @'+str(e):>12s}" for e in a.etas))
        for k in ("backprop-exact", "backprop-STE", "probe-full", "probe-subspace"):
            ms = {e: sum(agg[k][e]) / a.steps for e in a.etas}
            flag = f"{nz[k]}/{a.steps}" if k in nz else f"{a.steps}/{a.steps}"
            row = {"levels": levels, "delta": delta_rep, "method": k, "nonzero_steps": flag,
                   **{f"dL_eta{e}": round(ms[e], 8) for e in a.etas}}
            fh_out.write(json.dumps(row) + "\n")
            print(f"{k:>16s} {flag:>13s} " + "  ".join(f"{ms[e]:+12.2e}" for e in a.etas))
        print()
    fh_out.close(); hk.remove()
    print(f"wrote {a.out}")


if __name__ == "__main__":
    main()
