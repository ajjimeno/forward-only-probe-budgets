#!/usr/bin/env python3
"""E25: the allocation comparison of E5 with subspaces a forward-only trainer could have.

E5 fits each site's subspace by SVD of the very gradient it then projects, at every step.
That is the best rank-r approximation of the exact gradient -- an ORACLE -- and it is not
runnable: knowing it costs a full cycle at every site on every step.  The runnable decoder
(src/e4_decoder.py) fits the subspace at a refresh step and spends r probes on the steps
between, on other records.  E13 measured that one site at a time and found it degrades with
depth at r = 32.  This measures it at all 28 sites together, which is the configuration the
paper's headline is about.

Policies, all scored by E5's paired line search on identical exact gradients:
  backprop       the true weight gradient, every position           (what autograd returns)
  full           r_b = D everywhere, credited rows only
  oracle-32      E5's `uniform`: in-sample SVD, refit every step        (reference only)
  tracked-r      V_b fitted at the last refresh step, r in --track-r    (runnable)
  tracked-q95    r_b = r@95% of the refresh step's pooled energy        (runnable)
  random-32am    random Hadamard rows at tracked-32's amortised count

Tracked policies are scored on the steps BETWEEN refreshes only (on a refresh step the
trainer holds the exact gradient), and charged the amortised cost (D + (m-1) r_b) / m.

Also logged per site: the cosine between the weight gradient built from credited rows only,
which is what every closed-form experiment here calls `full`, and the one built from every
position, which is what backpropagation returns.

    python src/e25_tracked_allocate.py --seed 0
"""
import argparse, gzip, json, os, random, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from hadamard_fwd import hadamard
from e5_allocate import energy_curve, r_at
import torch, torch.nn.functional as F


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--ckpt", default=os.path.expanduser(os.environ.get("PB_CTX_DIR", "assets") + "/ckpt_B_s0"))
    p.add_argument("--data", default=os.path.expanduser(os.environ.get("PB_CTX_DIR", "assets") + "/bundle/train_S.jsonl.gz"))
    p.add_argument("--steps", type=int, default=24)
    p.add_argument("--refresh", type=int, default=12)
    p.add_argument("--per-step", type=int, default=4)
    p.add_argument("--max-len", type=int, default=1024)
    p.add_argument("--etas", type=float, nargs="+", default=[0.01, 0.03])
    p.add_argument("--track-r", type=int, nargs="+", default=[32, 64, 128, 256])
    p.add_argument("--lr", type=float, default=2e-4)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--out", default="experiments/e25_tracked.jsonl")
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
    Ws = [model.model.layers[b].mlp.down_proj.weight for b in range(L)]
    for w in Ws:
        w.requires_grad_(True)
    masters = [w.detach().float().clone() for w in Ws]
    dp_in = {}
    hooks = [model.model.layers[b].mlp.down_proj.register_forward_pre_hook(
        lambda mod, args, b=b: dp_in.__setitem__(b, args[0].detach())) for b in range(L)]
    H = hadamard(D, dev, torch.float32)
    Hp = H * ((torch.randint(0, 2, (D,), device=dev, generator=gen) * 2 - 1).float()[None, :])
    costs = [L - b for b in range(L)]
    full_cost = sum(D * c for c in costs)

    recs = []
    with gzip.open(a.data, "rt") as fh:
        for line in fh:
            rec = json.loads(line)
            inp = tok.encode(grid_format.make_prompt(rec["train"], rec["test"]["input"]), add_special_tokens=False)
            out = tok.encode(grid_format.grid_to_str(rec["test"]["output"]) + grid_format.EOS_TXT, add_special_tokens=False)
            if len(inp) + len(out) <= a.max_len:
                recs.append((inp, out))
            if len(recs) >= a.steps * a.per_step * 3:
                break
    random.Random(a.seed).shuffle(recs)
    recs = recs[:a.steps * a.per_step]

    m = a.refresh
    TR = [f"tracked-{r}" for r in a.track_r] + ["tracked-q95"]
    POL = ["backprop", "full", "oracle-32"] + TR + ["random-32am"]
    acc = {(pol, e): [] for pol in POL for e in a.etas}       # between-refresh steps only
    Vtrk = {}                                                  # (policy, site) -> V
    rq = None
    cos_allpos = [[] for _ in range(L)]

    def batch_loss(batch):
        tot, n = 0.0, 0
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
        Gsite = {b: [] for b in range(L)}; Xsite = {b: [] for b in range(L)}
        gw_all = [None] * L
        for inp, out in batch:
            ids = torch.tensor([inp + out], device=dev)
            t_ = torch.tensor([-100] * len(inp) + out, device=dev)
            o, hs = grid_format.forward_sites(model, ids)
            for b in range(L):
                hs[b + 1].retain_grad()
            loss = F.cross_entropy(o.logits[0][:-1].float(), t_[1:], reduction="sum", ignore_index=-100)
            loss.backward()
            keep = (t_[1:] != -100)
            for b in range(L):
                g = hs[b + 1].grad[0][:-1].float(); x = dp_in[b][0][:-1].float()
                ga = g.T @ x
                gw_all[b] = ga if gw_all[b] is None else gw_all[b] + ga
                Gsite[b].append(g[keep].clone()); Xsite[b].append(x[keep].clone())
            model.zero_grad(set_to_none=True); del o, hs, loss
            torch.cuda.empty_cache()
        G = {b: torch.cat(Gsite[b], 0) for b in range(L)}
        X = {b: torch.cat(Xsite[b], 0) for b in range(L)}
        del Gsite, Xsite
        for b in range(L):
            gc = G[b].T @ X[b]
            cos_allpos[b].append(float(F.cosine_similarity(gc.flatten(), gw_all[b].flatten(), dim=0)))
        L0 = batch_loss(batch)

        refresh_step = (step % m == 0)
        if refresh_step:
            curves = [energy_curve(G[b]) for b in range(L)]
            rq = [r_at(curves[b], 0.95) for b in range(L)]
            for b in range(L):
                _, _, Vh = torch.linalg.svd(G[b], full_matrices=False)
                for r in a.track_r:
                    Vtrk[(f"tracked-{r}", b)] = Vh[:r].T.clone()
                Vtrk[("tracked-q95", b)] = Vh[:rq[b]].T.clone()
                del Vh
            print(f"step {step:3d} REFRESH  L {L0:.5f}  r@95 by site {rq}", flush=True)
        else:
            k_am = max(1, round((D + (m - 1) * 32) / m))
            for pol in POL:
                gw = []
                for b in range(L):
                    Gb = G[b]
                    if pol == "backprop":
                        gw.append(gw_all[b]); continue
                    if pol == "full":
                        Gd = Gb
                    elif pol == "oracle-32":
                        _, _, Vh = torch.linalg.svd(Gb, full_matrices=False)
                        V = Vh[:min(32, Gb.shape[0])].T; Gd = (Gb @ V) @ V.T
                    elif pol == "random-32am":
                        idx = torch.randperm(D, device=dev, generator=gen)[:k_am]
                        Hk = Hp[idx]; Gd = (Gb @ Hk.T) @ Hk / k_am
                    else:
                        V = Vtrk[(pol, b)]; Gd = (Gb @ V) @ V.T
                    gw.append(Gd.T @ X[b]); del Gd
                nrm = torch.sqrt(sum(g.pow(2).sum() for g in gw))
                for e in a.etas:
                    for w, m_, g in zip(Ws, masters, gw):
                        w.data.copy_((m_ - e * g / (nrm + 1e-12)).to(w.dtype))
                    acc[(pol, e)].append(L0 - batch_loss(batch))
                for w, m_ in zip(Ws, masters):
                    w.data.copy_(m_.to(w.dtype))
                del gw; torch.cuda.empty_cache()

        gw = [(G[b].T @ X[b]) for b in range(L)]
        nrm = torch.sqrt(sum(g.pow(2).sum() for g in gw))
        for w, m_, g in zip(Ws, masters, gw):
            m_.add_(-a.lr * g / (nrm + 1e-12)); w.data.copy_(m_.to(w.dtype))
        del G, X, gw; torch.cuda.empty_cache()
    for h in hooks:
        h.remove()

    n = len(acc[("full", a.etas[0])])
    base = {e: sum(acc[("full", e)]) / n for e in a.etas}
    be = max(a.etas, key=lambda e: base[e])

    def am_cost(rs):      # amortised block-units per step for a per-site r profile
        return sum(((D + (m - 1) * r) / m) * c for r, c in zip(rs, costs))
    prof = {"backprop": [D] * L, "full": [D] * L, "oracle-32": [32] * L, "tracked-q95": rq, "random-32am": [32] * L}
    for r in a.track_r:
        prof[f"tracked-{r}"] = [r] * L
    print(f"\n=== all {L} sites, {n} between-refresh steps, refresh {m}, seed {a.seed} ===")
    with open(a.out, "a") as fh:
        for pol in POL:
            ms = {e: sum(acc[(pol, e)]) / n for e in a.etas}
            pct = 100 * ms[be] / base[be]
            between = 100 * sum(r * c for r, c in zip(prof[pol], costs)) / full_cost
            amort = 100.0 if pol in ("full", "backprop") else (between if pol == "oracle-32" else 100 * am_cost(prof[pol]) / full_cost)
            row = {"seed": a.seed, "policy": pol, "refresh": m, "steps_scored": n,
                   "between_cost_pct": round(between, 2), "amortised_cost_pct": round(amort, 2),
                   **{f"dL_eta{e}": round(ms[e], 8) for e in a.etas}, "pct_descent": round(pct, 1)}
            fh.write(json.dumps(row) + "\n")
            print(f"{pol:>12s}  between {between:6.2f}%  amortised {amort:6.2f}%  "
                  + "  ".join(f"{ms[e]:+.2e}" for e in a.etas) + f"  {pct:6.1f}% of full")
        cs = [round(sum(c) / len(c), 4) for c in cos_allpos]
        fh.write(json.dumps({"seed": a.seed, "policy": "_credited_vs_allpos_cos", "by_site": cs}) + "\n")
        print(f"\ncos(credited-rows weight grad, all-position weight grad), block 0 -> {L-1}:\n{cs}")


if __name__ == "__main__":
    main()
