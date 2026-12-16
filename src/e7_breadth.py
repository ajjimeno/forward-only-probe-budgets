#!/usr/bin/env python3
"""E7: does any of this hold off the architecture and the task it was found on?

Everything so far is Qwen3-shaped and, for the method claims, ARC grid fine-tuning.  This
runs the two load-bearing measurements -- the probe budget by site, and the paired descent
comparison of E4b -- on an arbitrary causal LM and ordinary prose.  GPT-2 is the useful
stress case: learned positional embeddings, LayerNorm rather than RMSNorm, GELU rather than
SwiGLU, no grouped-query attention, and Conv1D weights stored transposed.

The site is a block's output and the credited parameter is that block's MLP output
projection, found by name so the script does not assume a module layout.

    python src/e7_breadth.py --model gpt2
"""
import argparse, json, os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from hadamard_fwd import hadamard
import torch, torch.nn.functional as F


def find_blocks(model):
    """the module list of transformer blocks, whatever it is called here."""
    for path in ("model.layers", "transformer.h", "gpt_neox.layers", "model.decoder.layers"):
        obj = model
        try:
            for part in path.split("."):
                obj = getattr(obj, part)
            if len(obj) > 0:
                return path, obj
        except AttributeError:
            continue
    raise RuntimeError("could not locate the block list")


def find_out_proj(block):
    """the MLP output projection of a block: the linear whose output is the residual width."""
    for name in ("mlp.down_proj", "mlp.c_proj", "mlp.dense_4h_to_h", "mlp.fc2"):
        obj = block
        try:
            for part in name.split("."):
                obj = getattr(obj, part)
            return name, obj
        except AttributeError:
            continue
    raise RuntimeError("could not locate the MLP output projection")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--model", default="gpt2")
    p.add_argument("--blocks", type=int, nargs="+", default=None)
    p.add_argument("--steps", type=int, default=12)
    p.add_argument("--per-step", type=int, default=4)
    p.add_argument("--maxlen", type=int, default=384)
    p.add_argument("--r", type=int, default=32)
    p.add_argument("--refresh", type=int, default=24)
    p.add_argument("--etas", type=float, nargs="+", default=[0.01, 0.03])
    p.add_argument("--qs", type=float, nargs="+", default=[0.90, 0.95, 0.99])
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--no-shuffle", action="store_true",
                   help="read the passages in corpus order, as the runs of e7_breadth*.jsonl and "
                        "e15_pythia.jsonl did (made before the seed shuffled the sample)")
    p.add_argument("--fp32", action="store_true",
                   help="run the model in fp32: the bf16 forward's noise floor swamps dL")
    p.add_argument("--out", default="experiments/e7_breadth.jsonl")
    a = p.parse_args()

    from transformers import AutoModelForCausalLM, AutoTokenizer
    from e8_width import corpus
    import grid_format
    grid_format.patch_gqa()
    dev = "cuda"
    gen = torch.Generator(device=dev).manual_seed(a.seed)
    tok = AutoTokenizer.from_pretrained(a.model)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    model = AutoModelForCausalLM.from_pretrained(
        a.model, dtype=torch.float32 if a.fp32 else torch.bfloat16).to(dev)
    model.eval(); model.config.use_cache = False
    for prm in model.parameters():
        prm.requires_grad_(False)
    bpath, blocks = find_blocks(model)
    L = len(blocks)
    D = model.config.hidden_size
    opname, opmod = find_out_proj(blocks[-1])
    W = opmod.weight
    W.requires_grad_(True)
    print(f"{a.model}: D = {D}, {L} blocks at `{bpath}`, credited `{opname}` "
          f"weight {tuple(W.shape)}")
    texts = corpus(["PROPOSAL.md", "PRIOR_ART.md", "EVIDENCE.md", "README.md",
                    "experiments/E1_bias.md", "experiments/E2_drift.md",
                    "experiments/E8_width.md", "experiments/E3_precision.md"])
    # the seed must move the sample, or repeated runs report one draw's variance (cf. E10)
    import random
    if not a.no_shuffle:
        random.Random(a.seed).shuffle(texts)
    sites = a.blocks if a.blocks else sorted({L - 1, L - 2, (2 * L) // 3, L // 2, L // 4, 0})
    print(f"{len(texts)} prose paragraphs; sites {sites}\n")

    dp = {}
    hk = opmod.register_forward_pre_hook(lambda m, args: dp.__setitem__(0, args[0].detach()))
    fh = open(a.out, "w")

    # ---- part 1: the probe budget by site ----
    print(f"{'block':>6s} {'rel':>5s} " + "  ".join(f"{'r@'+str(int(q*100))+'%':>8s}" for q in a.qs)
          + f" {'r95/D':>8s}")
    for b in sites:
        # requires_grad propagates forward: a parameter in the SITE block must carry it for
        # that block's output to be a grad node (enabling it higher up is not enough).
        _, sm = find_out_proj(blocks[b])
        prev = sm.weight.requires_grad
        sm.weight.requires_grad_(True)
        Gs = []
        for s_ in texts[:8]:
            ids = tok(s_, return_tensors="pt", truncation=True, max_length=a.maxlen).input_ids.to(dev)
            if ids.shape[1] < 16:
                continue
            o = model(input_ids=ids, output_hidden_states=True)
            site = o.hidden_states[b + 1]; site.retain_grad()
            loss = F.cross_entropy(o.logits[0][:-1].float(), ids[0][1:], reduction="sum")
            loss.backward()
            Gs.append(site.grad[0][:-1].float().clone())
            model.zero_grad(set_to_none=True); del o, site, loss; torch.cuda.empty_cache()
        G = torch.cat(Gs, 0)
        sv = torch.linalg.svdvals(G.double())
        cum = torch.cumsum(sv.pow(2), 0) / sv.pow(2).sum()
        rq = {q: int((cum < q).sum().item()) + 1 for q in a.qs}
        row = {"part": "budget", "model": a.model, "D": D, "L": L, "block": b,
               "rel": round((b + 1) / L, 3), "rows": G.shape[0],
               **{f"r{int(q*100)}": rq[q] for q in a.qs}}
        fh.write(json.dumps(row) + "\n")
        print(f"{b:6d} {row['rel']:5.2f} " + "  ".join(f"{rq[q]:8d}" for q in a.qs)
              + f" {rq[0.95]/D:8.2%}")
        sm.weight.requires_grad_(prev)
        del G, Gs; torch.cuda.empty_cache()

    # ---- part 2: paired descent at the top block ----
    blk = L - 1
    Hb = hadamard(D, dev, torch.float32) if (D & (D - 1)) == 0 else None
    Hp = (Hb * ((torch.randint(0, 2, (D,), device=dev, generator=gen) * 2 - 1).float()[None, :])
          if Hb is not None else None)
    if Hp is None:
        print(f"\nD = {D} is not a power of two: the random baseline uses a Haar-random "
              f"orthonormal set of the matched size instead of Hadamard rows.")
    master = W.detach().float().clone()
    kinds = ["full", "subspace", "random"]
    k_match = max(1, round((D + (a.refresh - 1) * a.r) / a.refresh))
    acc = {(k, e): [] for k in kinds for e in a.etas}
    probes = {k: 0 for k in kinds}
    wcos = {k: [] for k in kinds}
    Vcur = [None]

    def batch_loss(batch):
        tot, n = 0.0, 0
        with torch.no_grad():
            for ids in batch:
                lg = model(input_ids=ids).logits[0][:-1].float()
                tot += float(F.cross_entropy(lg, ids[0][1:], reduction="sum"))
                n += ids.shape[1] - 1
        return tot / max(n, 1)

    enc = [tok(t_, return_tensors="pt", truncation=True, max_length=a.maxlen).input_ids.to(dev)
           for t_ in texts]
    enc = [e for e in enc if e.shape[1] >= 16]
    print(f"\npaired descent at block {blk}; subspace r={a.r} refresh {a.refresh} "
          f"-> matched k={k_match}")
    for step in range(a.steps):
        batch = [enc[(step * a.per_step + j) % len(enc)] for j in range(a.per_step)]
        Gs, Xs = [], []
        for ids in batch:
            o = model(input_ids=ids, output_hidden_states=True)
            site = o.hidden_states[blk + 1]; site.retain_grad()
            loss = F.cross_entropy(o.logits[0][:-1].float(), ids[0][1:], reduction="sum")
            loss.backward()
            Gs.append(site.grad[0][:-1].float().clone())
            Xs.append(dp[0][0][:-1].float().clone())
            model.zero_grad(set_to_none=True); del o, site, loss; torch.cuda.empty_cache()
        G, X = torch.cat(Gs, 0), torch.cat(Xs, 0)
        L0 = batch_loss(batch)

        def gw_of(kind):
            if kind == "full":
                probes[kind] += D; Gd = G
            elif kind == "subspace":
                if Vcur[0] is None or step % a.refresh == 0:
                    _, _, Vh = torch.linalg.svd(G, full_matrices=False)
                    Vcur[0] = Vh[:a.r].T.contiguous(); probes[kind] += D
                else:
                    probes[kind] += a.r
                Gd = (G @ Vcur[0]) @ Vcur[0].T
            else:
                probes[kind] += k_match
                if Hp is not None:
                    idx = torch.randperm(D, device=dev, generator=gen)[:k_match]
                    B = Hp[idx]
                    Gd = (G @ B.T) @ B / k_match
                else:
                    B = torch.linalg.qr(torch.randn(D, k_match, device=dev, generator=gen))[0]
                    Gd = (G @ B) @ B.T
            gw = Gd.T @ X
            return gw if gw.shape == tuple(W.shape) else gw.T    # Conv1D stores (in, out)

        gws = {k: gw_of(k) for k in kinds}
        for k in kinds:
            wcos[k].append(float(F.cosine_similarity(gws[k].flatten(), gws["full"].flatten(), dim=0)))
        for k in kinds:
            u = gws[k] / (gws[k].norm() + 1e-12)
            for e in a.etas:
                W.data.copy_((master - e * u).to(W.dtype))
                acc[(k, e)].append(L0 - batch_loss(batch))
        W.data.copy_(master.to(W.dtype))
        g_ex = gws["full"]
        master.add_(-1e-4 * g_ex / (g_ex.norm() + 1e-12))
        W.data.copy_(master.to(W.dtype))
        del G, X, Gs, Xs, gws; torch.cuda.empty_cache()
    hk.remove()

    print(f"\n{'decoder':>9s} {'probes/step':>12s} {'weight cos':>11s} "
          + "  ".join(f"{'dL @'+str(e):>12s}" for e in a.etas) + f" {'% of full':>10s}")
    base = {e: sum(acc[("full", e)]) / a.steps for e in a.etas}
    be = max(a.etas, key=lambda e: base[e])
    for k in kinds:
        ms = {e: sum(acc[(k, e)]) / a.steps for e in a.etas}
        pct = 100 * ms[be] / base[be] if base[be] else float("nan")
        row = {"part": "descent", "model": a.model, "decoder": k,
               "probes_per_step": round(probes[k] / a.steps, 1),
               "weight_cos": round(sum(wcos[k]) / a.steps, 4),
               **{f"dL_eta{e}": round(ms[e], 8) for e in a.etas},
               "pct_of_full": round(pct, 1)}
        fh.write(json.dumps(row) + "\n")
        print(f"{k:>9s} {row['probes_per_step']:12.1f} {row['weight_cos']:11.4f} "
              + "  ".join(f"{ms[e]:+12.2e}" for e in a.etas) + f" {pct:9.1f}%")
    fh.close()
    print(f"\nwrote {a.out}")


if __name__ == "__main__":
    main()
