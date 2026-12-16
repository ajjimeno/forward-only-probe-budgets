#!/usr/bin/env python3
"""E4: does a cut probe budget cost training progress?

Everything so far is reconstruction error -- cosine against autograd -- which is not a
training claim.  This trains the same slice the item-399 arms trained, three times, changing
only the DECODER that turns probe responses into a gradient.

The decoders are linear maps on the true site gradient, so they can be applied exactly
rather than simulated with probes:

    full cycle (D probes)        g  ->  g                     (exact to O(s^2))
    r-subspace (r probes)        g  ->  V V^T g               V fitted every m steps
    k random rows (k probes)     g  ->  (1/k) H_k^T H_k g     H_k a random row subset

The first is what Boost spends.  The second is the proposal's decoder: probing along the r
columns of V gives d_j = g . v_j, and summing d_j v_j is exactly the projection.  The third
is the honest cheap baseline at matched cost.  Applying the maps in closed form isolates
DECODER error from finite-difference truncation, which E3 bounds separately (cos > 0.999
inside the usable window), so the decomposition is faithful rather than optimistic.

    python src/e4_decoder.py --steps 30
"""
import argparse, gzip, json, os, sys, time
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from hadamard_fwd import hadamard
import torch, torch.nn.functional as F


def topV(G, r):
    _, _, Vh = torch.linalg.svd(G, full_matrices=False)
    return Vh[:min(r, Vh.shape[0])].T.contiguous()


class Decoder:
    """Maps a per-position site gradient matrix G (rows x D) to what a budget would recover."""

    def __init__(self, kind, D, dev, r=32, refresh=24, k=None, seed=0):
        self.kind, self.D, self.dev, self.r, self.refresh = kind, D, dev, r, refresh
        self.k = k
        self.V = None
        self.gen = torch.Generator(device=dev).manual_seed(seed)
        H = hadamard(D, dev, torch.float32)
        self.Hp = H * ((torch.randint(0, 2, (D,), device=dev, generator=self.gen) * 2 - 1).float()[None, :])
        self.probes = 0

    def __call__(self, G, step):
        if self.kind == "full":
            self.probes += self.D
            return G
        if self.kind == "subspace":
            if self.V is None or step % self.refresh == 0:
                self.V = topV(G, self.r)          # the refresh cycle recovers G exactly
                self.probes += self.D
            else:
                self.probes += self.r
            return (G @ self.V) @ self.V.T
        if self.kind == "random":
            k = self.k
            self.probes += k
            idx = torch.randperm(self.D, device=self.dev, generator=self.gen)[:k]
            Hk = self.Hp[idx]
            return (G @ Hk.T) @ Hk / k
        if self.kind == "gaussian":
            # The published antithetic node-perturbation estimator (BLANP's, and the
            # MeZO family's in activation space), in the same closed form as the arms
            # above: K antithetic draws of eps ~ N(0, sigma^2 I) give d_k = g . eps_k to
            # first order, and the estimate is (1/(K sigma^2)) sum_k d_k eps_k.  Writing
            # eps = sigma Z with Z standard normal, sigma cancels and the map is
            # G -> G Z^T Z / K.  One antithetic pair is two partial forwards, which is
            # one probe in this paper's unit, so K draws cost K probes.
            k = self.k
            self.probes += k
            Z = torch.randn(k, self.D, device=self.dev, generator=self.gen)
            return (G @ Z.T) @ Z / k
        raise ValueError(self.kind)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--ckpt", default=os.path.expanduser(os.environ.get("PB_CTX_DIR", "assets") + "/ckpt_B_s0"))
    p.add_argument("--data", default=os.path.expanduser(os.environ.get("PB_CTX_DIR", "assets") + "/bundle/train_S.jsonl.gz"))
    p.add_argument("--site", type=int, default=-1, help="-1 = top block, so site and parameter coincide")
    p.add_argument("--blocks", type=int, default=1)
    p.add_argument("--steps", type=int, default=30)
    p.add_argument("--per-step", type=int, default=6)
    p.add_argument("--held", type=int, default=24, help="held-out records for the eval loss")
    p.add_argument("--max-len", type=int, default=2048)
    p.add_argument("--lr", type=float, default=2e-4)
    p.add_argument("--r", type=int, default=32)
    p.add_argument("--refresh", type=int, default=24)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--out", default="experiments/e4_decoder.jsonl")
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
            inp = tok.encode(grid_format.make_prompt(rec["train"], rec["test"]["input"]), add_special_tokens=False)
            out = tok.encode(grid_format.grid_to_str(rec["test"]["output"]) + grid_format.EOS_TXT, add_special_tokens=False)
            if len(inp) + len(out) <= a.max_len:
                recs.append((inp, out))
            if len(recs) >= a.steps * a.per_step + a.held:
                break
    train, held = recs[a.held:], recs[:a.held]
    # amortised probe budget of the subspace decoder, for the matched random baseline
    k_match = max(1, round((1024 + (a.refresh - 1) * a.r) / a.refresh))
    print(f"{len(train)} train / {len(held)} held-out records; site = block {a.site} output")
    print(f"subspace r={a.r}, refresh every {a.refresh} -> amortised {k_match} probes/step; "
          f"random baseline matched at k={k_match}\n")

    fh = open(a.out, "w")
    summary = []
    for kind in ("full", "subspace", "random"):
        model = AutoModelForCausalLM.from_pretrained(a.ckpt, dtype=torch.bfloat16,
                                                     attn_implementation=grid_format.attn_impl(dev)).to(dev)
        model.eval(); model.config.use_cache = False
        for prm in model.parameters():
            prm.requires_grad_(False)
        D, L = model.config.hidden_size, model.config.num_hidden_layers
        tgt_blocks = list(range(L - a.blocks, L))
        site_blk = (L - 1) if a.site < 0 else a.site
        dp_in = {}
        hooks = [model.model.layers[b].mlp.down_proj.register_forward_pre_hook(
            lambda mod, args, b=b: dp_in.__setitem__(b, args[0].detach()))
            for b in tgt_blocks]
        tp = []
        for b in tgt_blocks:
            w = model.model.layers[b].mlp.down_proj.weight
            w.requires_grad_(True); tp.append(w)
        master = [w.detach().float().clone() for w in tp]
        master0 = [w.clone() for w in master]
        mom = [torch.zeros_like(w) for w in master]
        vel = [torch.zeros_like(w) for w in master]
        dec = Decoder(kind, D, dev, r=a.r, refresh=a.refresh, k=k_match, seed=a.seed)

        def held_loss():
            tot, n = 0.0, 0
            dp_in.clear()
            with torch.no_grad():
                for inp, out in held:
                    ids = torch.tensor([inp + out], device=dev)
                    t_ = torch.tensor([-100] * len(inp) + out, device=dev)
                    lg = model(input_ids=ids).logits[0][:-1].float()
                    tot += float(F.cross_entropy(lg, t_[1:], reduction="sum", ignore_index=-100))
                    n += int((t_[1:] != -100).sum())
            return tot / max(n, 1)

        h0 = held_loss()
        cosines, wcos, trl, t0 = [], [], [], time.time()
        for step in range(a.steps):
            Gs, tl, nt = [], 0.0, 0
            for j in range(a.per_step):
                inp, out = train[(step * a.per_step + j) % len(train)]
                ids = torch.tensor([inp + out], device=dev)
                t_ = torch.tensor([-100] * len(inp) + out, device=dev)
                o = model(input_ids=ids, output_hidden_states=True)
                site = o.hidden_states[site_blk + 1]; site.retain_grad()
                loss = F.cross_entropy(o.logits[0][:-1].float(), t_[1:],
                                       reduction="sum", ignore_index=-100)
                loss.backward()
                keep = (t_[1:] != -100)
                Gs.append((site.grad[0][:-1][keep].float().clone(),
                           {b: dp_in[b][0][:-1][keep].float().clone() for b in tgt_blocks}))
                tl += float(loss); nt += int(keep.sum())
                model.zero_grad(set_to_none=True)
                del o, site, loss; torch.cuda.empty_cache()

            Gcat = torch.cat([g for g, _ in Gs], 0)
            Gdec = dec(Gcat, step)
            cosines.append(float(F.cosine_similarity(Gdec.flatten(), Gcat.flatten(), dim=0)))
            trl.append(tl / max(nt, 1))
            # weight gradient from the decoded site gradient: dL/dW = sum_p g_p x_p^T.
            # the site is block L-1's output, so the credited slice is its own down_proj;
            # for the lower block we reuse the same decoded rows (gamma = 0 credit).
            off = 0
            gw = [torch.zeros_like(w) for w in master]
            for g, xs in Gs:
                n = g.shape[0]
                gd = Gdec[off:off + n]; off += n
                for i, b in enumerate(tgt_blocks):
                    gw[i] += gd.T @ xs[b]        # dL/dW = sum_p g_p x_p^T, W is (D, inter)
            # the weight gradient is what the optimizer sees, and decoder error partly
            # CANCELS in it: dL/dW sums over positions, so per-row errors average down.
            gw_true = [torch.zeros_like(w) for w in master]
            off2 = 0
            for g, xs in Gs:
                n = g.shape[0]
                for i, b in enumerate(tgt_blocks):
                    gw_true[i] += g.T @ xs[b]
                off2 += n
            wcos.append(float(F.cosine_similarity(
                torch.cat([w.flatten() for w in gw]),
                torch.cat([w.flatten() for w in gw_true]), dim=0)))
            del gw_true
            t_i = step + 1
            inv = 1.0 / max(nt, 1)
            gnorm = float(torch.sqrt(sum((w * inv).pow(2).sum() for w in gw)))
            scale = inv * min(1.0, 1.0 / (gnorm + 1e-12))
            for w, m_, v_, g_, prm in zip(master, mom, vel, gw, tp):
                g_ = g_ * scale
                m_.mul_(0.9).add_(g_, alpha=0.1)
                v_.mul_(0.95).addcmul_(g_, g_, value=0.05)
                w.addcdiv_(m_ / (1 - 0.9 ** t_i), (v_ / (1 - 0.95 ** t_i)).sqrt().add_(1e-8),
                           value=-a.lr)
                prm.data.copy_(w.to(prm.dtype))
            del Gs, Gcat, Gdec, gw; torch.cuda.empty_cache()

        h1 = held_loss()
        dW = float(torch.sqrt(sum((w - w0).pow(2).sum()
                                  for w, w0 in zip(master, master0))))
        row = {"decoder": kind, "probes_total": dec.probes,
               "probes_per_step": round(dec.probes / a.steps, 1),
               "held_before": round(h0, 5), "held_after": round(h1, 5),
               "held_delta": round(h1 - h0, 5),
               "train_first": round(trl[0], 5),
               "train_last5": round(sum(trl[-5:]) / 5, 5),
               "site_cos": round(sum(cosines) / len(cosines), 4),
               "weight_cos": round(sum(wcos) / len(wcos), 4),
               "weight_cos_min": round(min(wcos), 4),
               "dW": round(dW, 6), "sec": round(time.time() - t0, 1)}
        summary.append(row); fh.write(json.dumps(row) + "\n"); fh.flush()
        print(f"{kind:>9s}: {row['probes_per_step']:7.1f} probes/step  "
              f"site cos {row['site_cos']:.4f}  weight cos {row['weight_cos']:.4f}  "
              f"train {row['train_first']:.5f}->{row['train_last5']:.5f}  "
              f"held {h0:.5f}->{h1:.5f}  |dW| {dW:.4f}  {row['sec']:.0f}s")
        for h in hooks:
            h.remove()
        del model, master, mom, vel, tp; torch.cuda.empty_cache()
    fh.close()

    print(f"\n{'decoder':>9s} {'probes/step':>12s} {'site cos':>9s} {'weight cos':>11s} "
          f"{'train drop':>11s} {'% of full':>10s} {'|dW|':>8s}")
    base = summary[0]["train_first"] - summary[0]["train_last5"]
    for r in summary:
        drop = r["train_first"] - r["train_last5"]
        pct = 100 * drop / base if base else float("nan")
        print(f"{r['decoder']:>9s} {r['probes_per_step']:12.1f} {r['site_cos']:9.4f} "
              f"{r['weight_cos']:11.4f} {drop:+11.5f} {pct:9.1f}% {r['dW']:8.4f}")
    print(f"\nwrote {a.out}")


if __name__ == "__main__":
    main()
