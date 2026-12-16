#!/usr/bin/env python3
"""E9: run Adam inside the subspace, not just the probes.

If the decoded gradient is confined to span(V), the weight gradient factorises.  With
G = (GV)V^T,

    gw = G^T X = V [ (GV)^T X ] = V Z,      Z of shape (r, inter)

so the update is parameterised by Z rather than by the full (D, inter) weight.  Keeping Adam
moments on Z costs 2*r*inter per site instead of 2*D*inter -- a D/r reduction -- and nothing
else about the method changes.  The question is whether the smaller preconditioner costs any
descent.

Three optimizers are fed the SAME decoded gradients at the same points:

    adam-full-D   moments on the (D, inter) weight            2*D*inter floats
    adam-subspace moments on the (r, inter) coefficients      2*r*inter floats
    sgd           no state, as a floor

At a refresh the subspace rotates, so the subspace moments are carried over by projection,
m <- (V_new^T V_old) m, which is the natural handling and is what a real trainer would do.

Both the normalised-direction comparison (is the direction as good?) and the matched-lr
comparison (does it behave the same?) are reported.

    python src/e9_subspace_adam.py --steps 24
"""
import argparse, gzip, json, os, sys, time
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import torch, torch.nn.functional as F


class AdamFull:
    name = "adam-full-D"

    def __init__(self, shape, dev):
        self.m = torch.zeros(shape, device=dev)
        self.v = torch.zeros(shape, device=dev)
        self.t = 0
        self.state_floats = 2 * shape[0] * shape[1]

    def step(self, Z, V):
        self.t += 1
        g = V @ Z
        self.m.mul_(0.9).add_(g, alpha=0.1)
        self.v.mul_(0.95).addcmul_(g, g, value=0.05)
        return (self.m / (1 - 0.9 ** self.t)) / ((self.v / (1 - 0.95 ** self.t)).sqrt() + 1e-8)


class AdamSub:
    name = "adam-subspace"

    def __init__(self, r, inter, dev):
        self.m = torch.zeros(r, inter, device=dev)
        self.v = torch.zeros(r, inter, device=dev)
        self.t = 0
        self.Vprev = None
        self.state_floats = 2 * r * inter

    def rotate(self, V):
        if self.Vprev is not None:
            R = V.T @ self.Vprev                     # (r, r)
            self.m = R @ self.m
            self.v = (R @ self.v).abs()              # second moments stay non-negative
        self.Vprev = V

    def step(self, Z, V):
        self.t += 1
        self.m.mul_(0.9).add_(Z, alpha=0.1)
        self.v.mul_(0.95).addcmul_(Z, Z, value=0.05)
        dz = (self.m / (1 - 0.9 ** self.t)) / ((self.v / (1 - 0.95 ** self.t)).sqrt() + 1e-8)
        return V @ dz


class SGD:
    name = "sgd"

    def __init__(self):
        self.state_floats = 0

    def step(self, Z, V):
        return V @ Z


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--ckpt", default=os.path.expanduser(os.environ.get("PB_CTX_DIR", "assets") + "/ckpt_B_s0"))
    p.add_argument("--data", default=os.path.expanduser(os.environ.get("PB_CTX_DIR", "assets") + "/bundle/train_S.jsonl.gz"))
    p.add_argument("--steps", type=int, default=24)
    p.add_argument("--per-step", type=int, default=6)
    p.add_argument("--max-len", type=int, default=2048)
    p.add_argument("--r", type=int, default=32)
    p.add_argument("--refresh", type=int, default=12)
    p.add_argument("--etas", type=float, nargs="+", default=[0.01, 0.03])
    p.add_argument("--lr", type=float, default=2e-4)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--out", default="experiments/e9_subspace_adam.jsonl")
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
    L, D = model.config.num_hidden_layers, model.config.hidden_size
    blk = L - 1
    W = model.model.layers[blk].mlp.down_proj.weight
    W.requires_grad_(True)
    inter = W.shape[1]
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
            if len(recs) >= a.steps * a.per_step:
                break

    opts = [AdamFull((D, inter), dev), AdamSub(a.r, inter, dev), SGD()]
    master = W.detach().float().clone()
    acc = {(o.name, e): [] for o in opts for e in a.etas}
    fh = open(a.out, "w")
    Vcur = [None]
    print(f"site = block {blk} output; W {tuple(W.shape)}; r = {a.r}, refresh {a.refresh}")
    print(f"Adam state: full-D {2*D*inter/1e6:.1f}M floats, subspace {2*a.r*inter/1e6:.1f}M "
          f"-> {D/a.r:.0f}x smaller\n")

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
            out = model(input_ids=ids, output_hidden_states=True)
            site = out.hidden_states[blk + 1]; site.retain_grad()
            loss = F.cross_entropy(out.logits[0][:-1].float(), t_[1:],
                                   reduction="sum", ignore_index=-100)
            loss.backward()
            keep = (t_[1:] != -100)
            Gs.append(site.grad[0][:-1][keep].float().clone())
            Xs.append(dp[0][0][:-1][keep].float().clone())
            model.zero_grad(set_to_none=True); del out, site, loss
            torch.cuda.empty_cache()
        G, X = torch.cat(Gs, 0), torch.cat(Xs, 0)
        L0 = batch_loss(batch)
        if Vcur[0] is None or step % a.refresh == 0:
            _, _, Vh = torch.linalg.svd(G, full_matrices=False)
            Vcur[0] = Vh[:a.r].T.contiguous()
            opts[1].rotate(Vcur[0])
        V = Vcur[0]
        Z = (G @ V).T @ X                                   # (r, inter)

        for o in opts:
            u = o.step(Z, V)
            un = u / (u.norm() + 1e-12)
            for e in a.etas:
                W.data.copy_((master - e * un).to(W.dtype))
                acc[(o.name, e)].append(L0 - batch_loss(batch))
        W.data.copy_(master.to(W.dtype))
        gw = V @ Z
        master.add_(-a.lr * gw / (gw.norm() + 1e-12))
        W.data.copy_(master.to(W.dtype))
        del G, X, Gs, Xs; torch.cuda.empty_cache()
    hk.remove()

    print(f"{'optimizer':>14s} {'state (floats)':>15s} {'vs full-D':>10s} "
          + "  ".join(f"{'dL @'+str(e):>12s}" for e in a.etas) + f" {'% of full-D':>12s}")
    base = {e: sum(acc[("adam-full-D", e)]) / a.steps for e in a.etas}
    be = max(a.etas, key=lambda e: base[e])
    for o in opts:
        ms = {e: sum(acc[(o.name, e)]) / a.steps for e in a.etas}
        pct = 100 * ms[be] / base[be] if base[be] else float("nan")
        row = {"optimizer": o.name, "state_floats": o.state_floats,
               "state_ratio": round(o.state_floats / max(opts[0].state_floats, 1), 4),
               **{f"dL_eta{e}": round(ms[e], 8) for e in a.etas},
               "pct_of_full": round(pct, 1), "r": a.r, "refresh": a.refresh}
        fh.write(json.dumps(row) + "\n")
        print(f"{o.name:>14s} {o.state_floats/1e6:12.2f}M {o.state_floats/max(opts[0].state_floats,1):10.3f} "
              + "  ".join(f"{ms[e]:+12.2e}" for e in a.etas) + f" {pct:11.1f}%")
    fh.close()
    print(f"\nwrote {a.out}")


if __name__ == "__main__":
    main()
