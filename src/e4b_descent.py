#!/usr/bin/env python3
"""E4b: how much loss does each decoder's direction actually buy, per step?

e4_decoder.py trained three trajectories and could not separate them: the checkpoint is
converged on this data (train loss 0.0886, moving by 1e-4 over 30 steps), so end-to-end loss
differences are noise -- the random decoder "won".  That is a fact about the measurement, not
the method.

This measures the thing directly and in PAIRS.  At each step the exact site gradient is
taken once, every decoder is applied to that same gradient, and each resulting update is
evaluated on the same batch at the same weights:

    realized decrease   dL_d = L(W) - L(W - eta * gw_d / |gw_d|)

Same batch, same starting weights, same step length -- so the comparison is purely about
DIRECTION, and the converged-landscape problem disappears because each decoder is scored
against its own before-and-after on identical inputs.  The trajectory itself is driven by the
exact gradient so that all decoders are always scored at the same point.

    python src/e4b_descent.py --steps 20 --etas 0.003 0.01 0.03
"""
import argparse, gzip, json, os, sys, time
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from e4_decoder import Decoder
import torch, torch.nn.functional as F


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--ckpt", default=os.path.expanduser(os.environ.get("PB_CTX_DIR", "assets") + "/ckpt_B_s0"))
    p.add_argument("--data", default=os.path.expanduser(os.environ.get("PB_CTX_DIR", "assets") + "/bundle/train_S.jsonl.gz"))
    p.add_argument("--steps", type=int, default=20)
    p.add_argument("--per-step", type=int, default=6)
    p.add_argument("--max-len", type=int, default=2048)
    p.add_argument("--etas", type=float, nargs="+", default=[0.003, 0.01, 0.03])
    p.add_argument("--r", type=int, default=32)
    p.add_argument("--refresh", type=int, default=24)
    p.add_argument("--lr", type=float, default=2e-4)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--out", default="experiments/e4b_descent.jsonl")
    p.add_argument("--per-record", action="store_true",
                   help="add random and Gaussian arms that draw their directions independently for "
                        "each record of the step, as a per-sample estimator does")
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
    blk = L - 1
    W = model.model.layers[blk].mlp.down_proj.weight
    W.requires_grad_(True)
    dp_in = {}
    hk = model.model.layers[blk].mlp.down_proj.register_forward_pre_hook(
        lambda mod, args: dp_in.__setitem__(0, args[0].detach()))

    recs = []
    with gzip.open(a.data, "rt") as fh:
        for line in fh:
            rec = json.loads(line)
            inp = tok.encode(grid_format.make_prompt(rec["train"], rec["test"]["input"]), add_special_tokens=False)
            out = tok.encode(grid_format.grid_to_str(rec["test"]["output"]) + grid_format.EOS_TXT, add_special_tokens=False)
            if len(inp) + len(out) <= a.max_len:
                recs.append((inp, out))
            if len(recs) >= a.steps * a.per_step:
                break
    k_match = max(1, round((D + (a.refresh - 1) * a.r) / a.refresh))
    kinds = ["full", "subspace", "random", "gaussian"]
    decs = {k: Decoder(k, D, dev, r=a.r, refresh=a.refresh, k=k_match, seed=a.seed) for k in kinds}
    PER = {"random_rec": "random", "gaussian_rec": "gaussian"} if a.per_record else {}
    for k, base_kind in PER.items():
        decs[k] = Decoder(base_kind, D, dev, r=a.r, refresh=a.refresh, k=k_match, seed=a.seed + 1000)
        kinds.append(k)
    print(f"{len(recs)} records, site = block {blk} output, down_proj {tuple(W.shape)}")
    print(f"subspace r={a.r} refresh {a.refresh} -> {k_match} probes/step amortised; "
          f"random matched at k={k_match}\n")

    master = W.detach().float().clone()
    mom = torch.zeros_like(master); vel = torch.zeros_like(master)
    acc = {(k, e): [] for k in kinds for e in a.etas}
    wcos = {k: [] for k in kinds}
    fh = open(a.out, "w")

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
        Gs = []
        for inp, out in batch:
            ids = torch.tensor([inp + out], device=dev)
            t_ = torch.tensor([-100] * len(inp) + out, device=dev)
            o, _sites = grid_format.forward_sites(model, ids)
            site = _sites[blk + 1]; site.retain_grad()
            loss = F.cross_entropy(o.logits[0][:-1].float(), t_[1:],
                                   reduction="sum", ignore_index=-100)
            loss.backward()
            keep = (t_[1:] != -100)
            Gs.append((site.grad[0][:-1][keep].float().clone(),
                       dp_in[0][0][:-1][keep].float().clone()))
            model.zero_grad(set_to_none=True)
            del o, site, loss; torch.cuda.empty_cache()
        Gcat = torch.cat([g for g, _ in Gs], 0)
        L0 = batch_loss(batch)

        gws = {}
        for k in kinds:
            if k in PER:        # one independent draw per record; the cost is still k probes per forward
                Gd = torch.cat([decs[k](g, step) for g, _ in Gs], 0)
                decs[k].probes -= k_match * (len(Gs) - 1)
            else:
                Gd = decs[k](Gcat, step)
            gw = torch.zeros_like(master)
            off = 0
            for g, x in Gs:
                n = g.shape[0]
                gw += Gd[off:off + n].T @ x; off += n
            gws[k] = gw
            del Gd
        for k in kinds:
            wcos[k].append(float(F.cosine_similarity(gws[k].flatten(), gws["full"].flatten(), dim=0)))

        # paired line search: same weights, same batch, same step length
        for k in kinds:
            u = gws[k] / (gws[k].norm() + 1e-12)
            for e in a.etas:
                W.data.copy_((master - e * u).to(W.dtype))
                acc[(k, e)].append(L0 - batch_loss(batch))
        W.data.copy_(master.to(W.dtype))

        # advance the trajectory with the exact gradient, so every decoder is scored
        # at the same sequence of points
        g_ex = gws["full"]
        t_i = step + 1
        inv = 1.0 / max(Gcat.shape[0], 1)
        gq = g_ex * inv
        gq = gq * min(1.0, 1.0 / float(gq.norm() + 1e-12))
        mom.mul_(0.9).add_(gq, alpha=0.1)
        vel.mul_(0.95).addcmul_(gq, gq, value=0.05)
        master.addcdiv_(mom / (1 - 0.9 ** t_i), (vel / (1 - 0.95 ** t_i)).sqrt().add_(1e-8),
                        value=-a.lr)
        W.data.copy_(master.to(W.dtype))
        if step % 5 == 0:
            bits = "  ".join(f"{k} {sum(acc[(k, a.etas[0])])/len(acc[(k, a.etas[0])]):+.2e}" for k in kinds)
            print(f"step {step:3d} L {L0:.5f}  mean dL @eta={a.etas[0]}: {bits}")
        del Gs, Gcat, gws; torch.cuda.empty_cache()
    hk.remove(); fh_rows = []

    print(f"\n=== mean realized loss decrease over {a.steps} paired steps ===")
    print(f"{'decoder':>9s} {'probes/step':>12s} {'weight cos':>11s} "
          + "  ".join(f"{'dL @'+str(e):>13s}" for e in a.etas) + f" {'% of full':>10s}")
    base = {e: sum(acc[("full", e)]) / a.steps for e in a.etas}
    for k in kinds:
        ms = {e: sum(acc[(k, e)]) / a.steps for e in a.etas}
        best_e = max(a.etas, key=lambda e: base[e])
        pct = 100 * ms[best_e] / base[best_e] if base[best_e] else float("nan")
        row = {"decoder": k, "probes_per_step": round(decs[k].probes / a.steps, 1),
               "weight_cos": round(sum(wcos[k]) / a.steps, 4),
               **{f"dL_eta{e}": round(ms[e], 8) for e in a.etas},
               "pct_of_full": round(pct, 1), "best_eta": best_e}
        fh.write(json.dumps(row) + "\n"); fh_rows.append(row)
        print(f"{k:>9s} {row['probes_per_step']:12.1f} {row['weight_cos']:11.4f} "
              + "  ".join(f"{ms[e]:+13.2e}" for e in a.etas) + f" {pct:9.1f}%")
    fh.close()
    print(f"\n(% of full taken at eta = {max(a.etas, key=lambda e: base[e])}, "
          f"the step length that serves the exact gradient best)")
    print(f"wrote {a.out}")


if __name__ == "__main__":
    main()
