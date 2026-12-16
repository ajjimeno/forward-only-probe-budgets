#!/usr/bin/env python3
"""E13: does the tracked decoder hold its descent away from the top block?

E4b compared full cycle / subspace / random at ONE site -- the top block, where the site
and the credited parameter coincide and the loss is position-local.  That is the method's
best case, and the paper says the result is one site.  This repeats the paired line search
at sites spread through the network, where the loss at a position is no longer a function
of that position's stream alone and the subspace is measurably harder to fit.

Everything else is unchanged from E4b: the decoders are the linear maps of
src/e4_decoder.py, applied in closed form, the trajectory is advanced by the exact
gradient, and each decoder's update is scored at the same weights on the same batch.

    python src/e13_multisite_descent.py --sites 27 24 20 12 4
"""
import argparse, gzip, json, os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from e4_decoder import Decoder
import torch, torch.nn.functional as F


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--ckpt", default=os.path.expanduser(os.environ.get("PB_CTX_DIR", "assets") + "/ckpt_B_s0"))
    p.add_argument("--data", default=os.path.expanduser(os.environ.get("PB_CTX_DIR", "assets") + "/bundle/train_S.jsonl.gz"))
    p.add_argument("--sites", type=int, nargs="+", default=[27, 24, 20, 12, 4])
    p.add_argument("--steps", type=int, default=12)
    p.add_argument("--per-step", type=int, default=4)
    p.add_argument("--max-len", type=int, default=1024)
    p.add_argument("--etas", type=float, nargs="+", default=[0.01, 0.03])
    p.add_argument("--r", type=int, default=32)
    p.add_argument("--refresh", type=int, default=12)
    p.add_argument("--lr", type=float, default=2e-4)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--out", default="experiments/e13_multisite.jsonl")
    a = p.parse_args()

    import grid_format
    from transformers import AutoModelForCausalLM, AutoTokenizer
    grid_format.patch_gqa()
    dev = "cuda"
    tok = AutoTokenizer.from_pretrained(a.ckpt)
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
    fh_out = open(a.out, "w")
    print(f"{len(recs)} records; r={a.r}, refresh {a.refresh}\n")
    print(f"{'site':>5s} {'tail':>5s} {'probes/step':>12s}  "
          f"{'subspace cos':>13s} {'rand cos':>9s}  {'subspace %':>11s} {'random %':>9s}")
    for site in a.sites:
        torch.manual_seed(a.seed)
        model = AutoModelForCausalLM.from_pretrained(a.ckpt, dtype=torch.bfloat16,
                                                     attn_implementation=grid_format.attn_impl(dev)).to(dev)
        model.eval(); model.config.use_cache = False
        for prm in model.parameters():
            prm.requires_grad_(False)
        D, L = model.config.hidden_size, model.config.num_hidden_layers
        W = model.model.layers[site].mlp.down_proj.weight
        W.requires_grad_(True)
        dp = {}
        hk = model.model.layers[site].mlp.down_proj.register_forward_pre_hook(
            lambda m, args: dp.__setitem__(0, args[0].detach()))
        master = W.detach().float().clone()
        kinds = ["full", "subspace", "random"]
        kmatch = max(1, round((D + (a.refresh - 1) * a.r) / a.refresh))
        decs = {k: Decoder(k, D, dev, r=a.r, refresh=a.refresh, k=kmatch, seed=a.seed) for k in kinds}
        acc = {(k, e): [] for k in kinds for e in a.etas}
        wcos = {k: [] for k in kinds}

        def batch_loss(batch):
            tot, n = 0.0, 0
            with torch.no_grad():
                for i_, o_ in batch:
                    ids = torch.tensor([i_ + o_], device=dev)
                    t_ = torch.tensor([-100] * len(i_) + o_, device=dev)
                    lg = model(input_ids=ids).logits[0][:-1].float()
                    tot += float(F.cross_entropy(lg, t_[1:], reduction="sum", ignore_index=-100))
                    n += int((t_[1:] != -100).sum())
            return tot / max(n, 1)

        for step in range(a.steps):
            batch = [recs[(step * a.per_step + j) % len(recs)] for j in range(a.per_step)]
            Gs, Xs = [], []
            for i_, o_ in batch:
                ids = torch.tensor([i_ + o_], device=dev)
                t_ = torch.tensor([-100] * len(i_) + o_, device=dev)
                out, _sites = grid_format.forward_sites(model, ids)
                st = _sites[site + 1]; st.retain_grad()
                loss = F.cross_entropy(out.logits[0][:-1].float(), t_[1:],
                                       reduction="sum", ignore_index=-100)
                loss.backward()
                keep = t_[1:] != -100
                Gs.append(st.grad[0][:-1][keep].float().clone())
                Xs.append(dp[0][0][:-1][keep].float().clone())
                model.zero_grad(set_to_none=True); del out, st, loss
                torch.cuda.empty_cache()
            G, X = torch.cat(Gs, 0), torch.cat(Xs, 0)
            L0 = batch_loss(batch)
            gws = {}
            for k in kinds:
                Gd = decs[k](G, step)
                gws[k] = Gd.T @ X
                del Gd
            for k in kinds:
                wcos[k].append(float(F.cosine_similarity(gws[k].flatten(),
                                                         gws["full"].flatten(), dim=0)))
                u = gws[k] / (gws[k].norm() + 1e-12)
                for e in a.etas:
                    W.data.copy_((master - e * u).to(W.dtype))
                    acc[(k, e)].append(L0 - batch_loss(batch))
            W.data.copy_(master.to(W.dtype))
            g = gws["full"]
            master.add_(-a.lr * g / (g.norm() + 1e-12)); W.data.copy_(master.to(W.dtype))
            del G, X, Gs, Xs, gws; torch.cuda.empty_cache()
        hk.remove()
        base = {e: sum(acc[("full", e)]) / a.steps for e in a.etas}
        be = max(a.etas, key=lambda e: base[e])
        row = {"site": site, "tail": L - site, "r": a.r,
               "probes_per_step": round(decs["subspace"].probes / a.steps, 1)}
        for k in kinds:
            ms = {e: sum(acc[(k, e)]) / a.steps for e in a.etas}
            row[f"{k}_cos"] = round(sum(wcos[k]) / a.steps, 4)
            row[f"{k}_pct"] = round(100 * ms[be] / base[be], 1) if base[be] else float("nan")
            row[f"{k}_dL"] = round(ms[be], 8)
        fh_out.write(json.dumps(row) + "\n"); fh_out.flush()
        print(f"{site:5d} {L-site:5d} {row['probes_per_step']:12.1f}  "
              f"{row['subspace_cos']:13.4f} {row['random_cos']:9.4f}  "
              f"{row['subspace_pct']:10.1f}% {row['random_pct']:8.1f}%")
        del model, master; torch.cuda.empty_cache()
    fh_out.close()
    print(f"\nwrote {a.out}")


if __name__ == "__main__":
    main()
