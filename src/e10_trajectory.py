#!/usr/bin/env python3
"""E10: Adam against tuned SGD over a TRAJECTORY, which E9 could not settle.

E9 compared optimizers by realized descent at matched normalised step length.  That test is
rigged: to first order the raw gradient IS the steepest-descent direction, so any
preconditioner loses it.  Adam's case has always rested on what per-coordinate step sizes do
over many steps, so the only fair test is to run the trajectory and tune each optimizer's
step length separately.

Run on GPT-2 and ordinary prose rather than the ARC fine-tune, because that checkpoint is
converged -- its loss moves by 1e-4 over 30 steps and swamps any difference (see
experiments/E4_decoder.md).  GPT-2 on prose starts near 4.4 with real headroom, and fp32
keeps the measurement off the noise floor.

Every optimizer is fed the SAME subspace-decoded gradient, so this isolates the optimizer,
not the decoder.  Updates are normalised and scaled by a step length that is swept per
optimizer, so no optimizer is penalised for a scale convention.

    python src/e10_trajectory.py --steps 40
"""
import argparse, json, os, sys, time
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import torch, torch.nn.functional as F


class Opt:
    def __init__(self, kind, D, inter, r, dev):
        self.kind, self.t, self.Vprev = kind, 0, None
        if kind == "adam-full":
            self.m = torch.zeros(D, inter, device=dev); self.v = torch.zeros(D, inter, device=dev)
            self.state = 2 * D * inter
        elif kind == "adam-sub":
            self.m = torch.zeros(r, inter, device=dev); self.v = torch.zeros(r, inter, device=dev)
            self.state = 2 * r * inter
        elif kind == "sgd-mom":
            self.m = torch.zeros(D, inter, device=dev); self.state = D * inter
        else:
            self.state = 0

    def rotate(self, V):
        if self.kind == "adam-sub" and self.Vprev is not None:
            R = V.T @ self.Vprev
            self.m = R @ self.m; self.v = (R @ self.v).abs()
        if self.kind == "adam-sub":
            self.Vprev = V

    def __call__(self, Z, V):
        self.t += 1
        if self.kind == "sgd":
            return V @ Z
        if self.kind == "sgd-mom":
            g = V @ Z
            self.m.mul_(0.9).add_(g, alpha=0.1)
            return self.m
        if self.kind == "adam-full":
            g = V @ Z
            self.m.mul_(0.9).add_(g, alpha=0.1)
            self.v.mul_(0.95).addcmul_(g, g, value=0.05)
            return (self.m / (1 - 0.9 ** self.t)) / ((self.v / (1 - 0.95 ** self.t)).sqrt() + 1e-8)
        self.m.mul_(0.9).add_(Z, alpha=0.1)
        self.v.mul_(0.95).addcmul_(Z, Z, value=0.05)
        return V @ ((self.m / (1 - 0.9 ** self.t)) / ((self.v / (1 - 0.95 ** self.t)).sqrt() + 1e-8))


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--model", default="gpt2")
    p.add_argument("--steps", type=int, default=40)
    p.add_argument("--per-step", type=int, default=4)
    p.add_argument("--maxlen", type=int, default=384)
    p.add_argument("--held", type=int, default=10)
    p.add_argument("--r", type=int, default=32)
    p.add_argument("--refresh", type=int, default=16)
    p.add_argument("--kinds", nargs="+", default=["adam-full", "adam-sub", "sgd-mom", "sgd"])
    p.add_argument("--lrs", type=float, nargs="+", default=[3e-3, 1e-2, 3e-2, 1e-1])
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--out", default="experiments/e10_trajectory.jsonl")
    a = p.parse_args()

    from transformers import AutoModelForCausalLM, AutoTokenizer
    from e7_breadth import find_blocks, find_out_proj
    from e8_width import corpus
    import grid_format
    grid_format.patch_gqa()
    dev = "cuda"
    tok = AutoTokenizer.from_pretrained(a.model)
    texts = corpus(["PROPOSAL.md", "PRIOR_ART.md", "EVIDENCE.md", "README.md",
                    "experiments/E1_bias.md", "experiments/E2_drift.md",
                    "experiments/E8_width.md", "experiments/E3_precision.md",
                    "experiments/E6_pareto.md", "experiments/E9_subspace_adam.md"])
    print(f"{len(texts)} paragraphs; {a.held} held out\n")
    fh = open(a.out, "w")
    results = {}

    for kind in a.kinds:
        for lr in a.lrs:
            torch.manual_seed(a.seed)
            model = AutoModelForCausalLM.from_pretrained(a.model, dtype=torch.float32).to(dev)
            model.eval(); model.config.use_cache = False
            for q in model.parameters():
                q.requires_grad_(False)
            _, blocks = find_blocks(model)
            L = len(blocks); D = model.config.hidden_size
            _, opmod = find_out_proj(blocks[-1])
            W = opmod.weight; W.requires_grad_(True)
            inter = W.shape[0] if W.shape[1] == D else W.shape[1]
            dp = {}
            hk = opmod.register_forward_pre_hook(lambda m, args: dp.__setitem__(0, args[0].detach()))
            enc = [tok(t_, return_tensors="pt", truncation=True, max_length=a.maxlen).input_ids.to(dev)
                   for t_ in texts]
            enc = [e for e in enc if e.shape[1] >= 16]
            # the seed must move the DATA: nothing else in this run is stochastic (the
            # subspace comes from an SVD, the order is fixed), so without this every seed
            # returns bit-identical numbers and "seed variance" would be vacuous.
            import random
            random.Random(a.seed).shuffle(enc)
            held, train = enc[:a.held], enc[a.held:]
            master = W.detach().float().clone()
            opt = Opt(kind, D, inter, a.r, dev)
            Vcur = [None]

            def held_loss():
                tot, n = 0.0, 0
                with torch.no_grad():
                    for ids in held:
                        lg = model(input_ids=ids).logits[0][:-1].float()
                        tot += float(F.cross_entropy(lg, ids[0][1:], reduction="sum"))
                        n += ids.shape[1] - 1
                return tot / max(n, 1)

            h0 = held_loss()
            for step in range(a.steps):
                Gs, Xs = [], []
                for j in range(a.per_step):
                    ids = train[(step * a.per_step + j) % len(train)]
                    o = model(input_ids=ids, output_hidden_states=True)
                    site = o.hidden_states[L]; site.retain_grad()
                    loss = F.cross_entropy(o.logits[0][:-1].float(), ids[0][1:], reduction="sum")
                    loss.backward()
                    Gs.append(site.grad[0][:-1].float().clone())
                    Xs.append(dp[0][0][:-1].float().clone())
                    model.zero_grad(set_to_none=True); del o, site, loss
                G, X = torch.cat(Gs, 0), torch.cat(Xs, 0)
                if Vcur[0] is None or step % a.refresh == 0:
                    _, _, Vh = torch.linalg.svd(G, full_matrices=False)
                    Vcur[0] = Vh[:a.r].T.contiguous()
                    opt.rotate(Vcur[0])
                V = Vcur[0]
                Z = (G @ V).T @ X                       # (r, inter)
                u = opt(Z, V)
                u = u / (u.norm() + 1e-12)
                if u.shape != tuple(master.shape):
                    u = u.T
                master.add_(-lr * u)
                W.data.copy_(master)
                del G, X, Gs, Xs; torch.cuda.empty_cache()
            h1 = held_loss()
            hk.remove()
            results.setdefault(kind, []).append((lr, h0, h1))
            row = {"optimizer": kind, "lr": lr, "seed": a.seed, "state_floats": opt.state,
                   "held_before": round(h0, 5), "held_after": round(h1, 5),
                   "improvement": round(h0 - h1, 5)}
            fh.write(json.dumps(row) + "\n"); fh.flush()
            print(f"{kind:>10s} lr {lr:<7.4g} held {h0:.4f} -> {h1:.4f}   "
                  f"improvement {h0-h1:+.5f}")
            del model, master, opt; torch.cuda.empty_cache()
        print()
    fh.close()

    print(f"{'optimizer':>10s} {'state (floats)':>15s} {'best lr':>9s} {'best improvement':>18s}")
    base = None
    for kind in a.kinds:
        best = max(results[kind], key=lambda t: t[1] - t[2])
        imp = best[1] - best[2]
        if base is None:
            base = imp
        st = {"adam-full": "2*D*inter", "adam-sub": "2*r*inter", "sgd-mom": "D*inter", "sgd": "0"}[kind]
        print(f"{kind:>10s} {st:>15s} {best[0]:9.4g} {imp:+18.5f}  ({100*imp/base:.0f}% of adam-full)")
    print(f"\nwrote {a.out}")


if __name__ == "__main__":
    main()
