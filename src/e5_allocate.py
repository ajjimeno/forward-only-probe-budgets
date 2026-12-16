#!/usr/bin/env python3
"""E5: allocate one probe budget across all 28 sites, and run Adam inside the subspace.

The method's cost is sum_b r_b * (L - b): a probe at the output of block b re-runs the
blocks above it, so deep sites are expensive, and E8 showed they are also the least
compressible.  Spending D everywhere (what Boost does) is therefore wrong in both
directions.  This compares allocation policies at their realized descent, using the paired
line search of E4b -- same batch, same weights, same step length, every policy applied to
the same exact gradients.

Policies
  full        r_b = D at every site                      (the published choice)
  uniform     r_b = 32 everywhere
  qmatched    r_b = r@95% of the pooled energy at site b (E8's table, computed live)
  costaware   greedy: spend each marginal probe where it buys the most captured energy
              per unit of cost, to the same total cost as `qmatched`
  random      k_b random Hadamard rows, same per-site cost as `qmatched`

Also reported: Adam state size for the full-D parameterisation against Adam run on the r
subspace coordinates only.

    python src/e5_allocate.py --steps 12 --per-step 4
"""
import argparse, gzip, json, math, os, sys, time
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from hadamard_fwd import hadamard
import torch, torch.nn.functional as F


def energy_curve(G):
    """cumulative fraction of energy by rank, as a 1-D tensor."""
    sv = torch.linalg.svdvals(G.double())
    return (torch.cumsum(sv.pow(2), 0) / sv.pow(2).sum()).float()


def r_at(curve, q):
    return int((curve < q).sum().item()) + 1


def greedy_alloc(curves, costs, budget, D):
    """Maximise total captured energy for a total cost budget.

    Marginal value of the j-th direction at site b is curve_b[j] - curve_b[j-1]; its marginal
    cost is costs[b].  Taking directions in descending value/cost order is optimal for this
    separable problem because each curve is concave in practice (singular values decay)."""
    items = []
    for b, (c, cost) in enumerate(zip(curves, costs)):
        prev = 0.0
        for j in range(min(len(c), D)):
            gain = float(c[j]) - prev
            prev = float(c[j])
            if gain <= 0:
                break
            items.append((gain / cost, b, gain, cost))
    items.sort(key=lambda t: -t[0])
    r = [0] * len(curves)
    spent = 0.0
    for _, b, _, cost in items:
        if spent + cost > budget:
            continue
        r[b] += 1
        spent += cost
    return r, spent


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--ckpt", default=os.path.expanduser(os.environ.get("PB_CTX_DIR", "assets") + "/ckpt_B_s0"))
    p.add_argument("--data", default=os.path.expanduser(os.environ.get("PB_CTX_DIR", "assets") + "/bundle/train_S.jsonl.gz"))
    p.add_argument("--steps", type=int, default=12)
    p.add_argument("--per-step", type=int, default=4)
    p.add_argument("--max-len", type=int, default=1024)
    p.add_argument("--etas", type=float, nargs="+", default=[0.01, 0.03])
    p.add_argument("--q", type=float, default=0.95)
    p.add_argument("--uniform-r", type=int, default=32)
    p.add_argument("--lr", type=float, default=2e-4)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--no-shuffle", action="store_true",
                   help="take the first records in file order, as the run of e5_allocate.jsonl did "
                        "(made before the seed shuffled the records)")
    p.add_argument("--out", default="experiments/e5_allocate.jsonl")
    a = p.parse_args()

    import grid_format
    from transformers import AutoModelForCausalLM, AutoTokenizer
    grid_format.patch_gqa()
    dev = "cuda"
    gen = torch.Generator(device=dev).manual_seed(a.seed)
    tok = AutoTokenizer.from_pretrained(a.ckpt)
    model = AutoModelForCausalLM.from_pretrained(a.ckpt, dtype=torch.bfloat16,
                                                 attn_implementation=grid_format.attn_impl(dev)).to(dev)
    model.eval(); model.config.use_cache = False
    for prm in model.parameters():
        prm.requires_grad_(False)
    D, L = model.config.hidden_size, model.config.num_hidden_layers
    Ws = []
    for b in range(L):
        w = model.model.layers[b].mlp.down_proj.weight
        w.requires_grad_(True); Ws.append(w)
    masters = [w.detach().float().clone() for w in Ws]
    dp_in = {}
    hooks = [model.model.layers[b].mlp.down_proj.register_forward_pre_hook(
        lambda mod, args, b=b: dp_in.__setitem__(b, args[0].detach())) for b in range(L)]
    H = hadamard(D, dev, torch.float32)
    Hp = H * ((torch.randint(0, 2, (D,), device=dev, generator=gen) * 2 - 1).float()[None, :])
    costs = [L - b for b in range(L)]          # blocks re-run per probe at site b
    print(f"D = {D}, {L} sites, trainable {sum(w.numel() for w in Ws)/1e6:.1f}M "
          f"(down_proj of every block)")
    print(f"cost of a full cycle at every site: {sum(D * c for c in costs):,} block-units\n")

    recs = []
    with gzip.open(a.data, "rt") as fh:
        for line in fh:
            rec = json.loads(line)
            inp = tok.encode(grid_format.make_prompt(rec["train"], rec["test"]["input"]), add_special_tokens=False)
            out = tok.encode(grid_format.grid_to_str(rec["test"]["output"]) + grid_format.EOS_TXT, add_special_tokens=False)
            if len(inp) + len(out) <= a.max_len:
                recs.append((inp, out))
            if len(recs) >= a.steps * a.per_step * (1 if a.no_shuffle else 3):
                break
    # the seed must move the DATA, not just the random baseline's row draw, or repeated
    # runs report the variance of one subsample rather than of the measurement
    import random
    if not a.no_shuffle:
        random.Random(a.seed).shuffle(recs)
    recs = recs[:a.steps * a.per_step]

    POLICIES = ["full", "uniform", "qmatched", "costaware", "random"]
    acc = {(pol, e): [] for pol in POLICIES for e in a.etas}
    cost_log = {pol: [] for pol in POLICIES}
    rprof = {pol: None for pol in POLICIES}
    fh = open(a.out, "w")

    def batch_loss(batch):
        tot, n = 0.0, 0
        dp_in.clear()
        with torch.no_grad():
            for inp, out in batch:
                ids = torch.tensor([inp + out], device=dev)
                t_ = torch.tensor([-100] * len(inp) + out, device=dev)
                lg = model(input_ids=ids).logits[0][:-1].float()
                tot += float(F.cross_entropy(lg, t_[1:], reduction="sum", ignore_index=-100))
                n += int((t_[1:] != -100).sum())
        return tot / max(n, 1)

    for step in range(a.steps):
        batch = [recs[(step * a.per_step + j) % len(recs)] for j in range(a.per_step)]
        Gsite = {b: [] for b in range(L)}
        Xsite = {b: [] for b in range(L)}
        for inp, out in batch:
            ids = torch.tensor([inp + out], device=dev)
            t_ = torch.tensor([-100] * len(inp) + out, device=dev)
            o, hs = grid_format.forward_sites(model, ids)
            for b in range(L):
                hs[b + 1].retain_grad()
            loss = F.cross_entropy(o.logits[0][:-1].float(), t_[1:],
                                   reduction="sum", ignore_index=-100)
            loss.backward()
            keep = (t_[1:] != -100)
            for b in range(L):
                Gsite[b].append(hs[b + 1].grad[0][:-1][keep].float().clone())
                Xsite[b].append(dp_in[b][0][:-1][keep].float().clone())
            model.zero_grad(set_to_none=True)
            del o, hs, loss; torch.cuda.empty_cache()
        G = {b: torch.cat(Gsite[b], 0) for b in range(L)}
        X = {b: torch.cat(Xsite[b], 0) for b in range(L)}
        del Gsite, Xsite
        L0 = batch_loss(batch)

        curves = [energy_curve(G[b]) for b in range(L)]
        r_q = [r_at(curves[b], a.q) for b in range(L)]
        cost_q = sum(r_q[b] * costs[b] for b in range(L))
        r_ca, _ = greedy_alloc(curves, costs, cost_q, D)

        def decode(b, pol):
            Gb = G[b]
            if pol == "full":
                return Gb, D * costs[b]
            if pol == "uniform":
                r = min(a.uniform_r, Gb.shape[0])
            elif pol == "qmatched":
                r = min(r_q[b], Gb.shape[0])
            elif pol == "costaware":
                r = min(max(r_ca[b], 1), Gb.shape[0])
            elif pol == "random":
                k = max(1, r_q[b])
                idx = torch.randperm(D, device=dev, generator=gen)[:k]
                Hk = Hp[idx]
                return (Gb @ Hk.T) @ Hk / k, k * costs[b]
            _, _, Vh = torch.linalg.svd(Gb, full_matrices=False)
            V = Vh[:r].T
            return (Gb @ V) @ V.T, r * costs[b]

        for pol in POLICIES:
            gw, tot_cost = [], 0
            for b in range(L):
                Gd, c = decode(b, pol)
                gw.append(Gd.T @ X[b])
                tot_cost += c
                del Gd
            cost_log[pol].append(tot_cost)
            if rprof[pol] is None:
                rprof[pol] = (list(r_q) if pol == "qmatched" else
                              list(r_ca) if pol == "costaware" else None)
            nrm = torch.sqrt(sum(g.pow(2).sum() for g in gw))
            for e in a.etas:
                for w, m_, g in zip(Ws, masters, gw):
                    w.data.copy_((m_ - e * g / (nrm + 1e-12)).to(w.dtype))
                acc[(pol, e)].append(L0 - batch_loss(batch))
            for w, m_ in zip(Ws, masters):
                w.data.copy_(m_.to(w.dtype))
            del gw
            torch.cuda.empty_cache()

        # advance with the exact gradient so every policy is scored at the same points
        gw = [(G[b].T @ X[b]) for b in range(L)]
        nrm = torch.sqrt(sum(g.pow(2).sum() for g in gw))
        for w, m_, g in zip(Ws, masters, gw):
            m_.add_(-a.lr * g / (nrm + 1e-12))
            w.data.copy_(m_.to(w.dtype))
        if step % 3 == 0:
            print(f"step {step:3d} L {L0:.5f}  cost full {sum(D*c for c in costs):,} "
                  f"q95 {cost_q:,} ({100*cost_q/sum(D*c for c in costs):.1f}%)")
        del G, X, curves, gw; torch.cuda.empty_cache()
    for h in hooks:
        h.remove()

    full_cost = sum(cost_log["full"]) / a.steps
    print(f"\n=== all {L} sites, realized loss decrease over {a.steps} paired steps ===")
    print(f"{'policy':>10s} {'cost (block-units)':>19s} {'% of full':>10s} "
          + "  ".join(f"{'dL @'+str(e):>12s}" for e in a.etas) + f" {'% descent':>10s}")
    base = {e: sum(acc[("full", e)]) / a.steps for e in a.etas}
    rows = []
    for pol in POLICIES:
        c = sum(cost_log[pol]) / a.steps
        ms = {e: sum(acc[(pol, e)]) / a.steps for e in a.etas}
        be = max(a.etas, key=lambda e: base[e])
        pct = 100 * ms[be] / base[be] if base[be] else float("nan")
        row = {"policy": pol, "cost": round(c, 1), "cost_pct": round(100 * c / full_cost, 2),
               **{f"dL_eta{e}": round(ms[e], 8) for e in a.etas},
               "pct_descent": round(pct, 1)}
        if rprof[pol]:
            row["r_profile"] = rprof[pol]
        rows.append(row); fh.write(json.dumps(row) + "\n")
        print(f"{pol:>10s} {c:19,.0f} {100*c/full_cost:9.2f}% "
              + "  ".join(f"{ms[e]:+12.2e}" for e in a.etas) + f" {pct:9.1f}%")
    fh.close()
    if rprof["qmatched"]:
        print(f"\nr@{a.q:.0%} by site (block 0 -> {L-1}): {rprof['qmatched']}")
    if rprof["costaware"]:
        print(f"cost-aware r by site:              {rprof['costaware']}")
    nparam = sum(w.numel() for w in Ws)
    print(f"\nAdam state: full-D parameterisation {2*4*nparam/1e9:.2f} GB "
          f"(2 moments x fp32 x {nparam/1e6:.1f}M); "
          f"in-subspace at r=32 would hold 2 x 32 x 3072 per site = "
          f"{2*4*32*3072*L/1e6:.1f} MB, a {nparam/(32*3072*L):.0f}x reduction")
    print(f"wrote {a.out}")


if __name__ == "__main__":
    main()
