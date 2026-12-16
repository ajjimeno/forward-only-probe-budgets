#!/usr/bin/env python3
"""E1: one-sided differencing dumps its leading bias into ONE coordinate, and mean-centering
removes it.

A one-sided probe at a site gives, with A the Hessian of the loss there,

    d_i = (L(x + s h_i) - L(x)) / s = g . h_i + (s/2) h_i^T A h_i + O(s^2)

Hadamard rows are +-1, so h_ij^2 = 1 and  h_i^T A h_i = tr(A) + sum_{j != k} A_jk h_ij h_ik.
The tr(A) part is IDENTICAL for every row of the cycle, and decoding a constant does not
diffuse it: column 0 of a Sylvester matrix is all ones and every other column sums to zero,
so sum_i h_i = D e_0 and

    (1/D) Hp^T (c * 1) = c * sigma_0 * e_0        Hp = H diag(sigma)

i.e. the whole (s/2) tr(A) lands in coordinate 0.  Random column signs only flip its sign.
Mean-centering d across the cycle removes exactly that component, for free; antithetic
(central) differencing removes it too, at 2x the probes.

At the head site the loss is token-local and the head is linear, so A_p is known in closed
form: for logits = W h_p with softmax probabilities p,

    A_p = W^T (diag(p) - p p^T) W,   tr(A_p) = E_p[||W_v||^2] - ||E_p[W_v]||^2

so the predicted bias is not just "concentrated" but a NUMBER, and this script checks it.

    python src/e1_bias.py --sigmas 0.003 0.01 0.03 0.1
"""
import argparse, gzip, json, os, sys, time
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from hadamard_fwd import hadamard, head_losses
import torch, torch.nn.functional as F


def cycle_responses(model, h0, tgt, Hp, s, chunk, W):
    """Per-token probe responses for a full cycle: one-sided and central, plus the clean loss.

    Returns (d_one, d_cen, l0) with d_* of shape (D, T-1) and l0 of shape (T-1)."""
    D = h0.shape[-1]
    l0 = head_losses(model, h0, tgt, W)[0]
    d_one = torch.zeros(D, h0.shape[1] - 1, device=h0.device)
    d_cen = torch.zeros_like(d_one)
    for a in range(0, D, chunk):
        rows = Hp[a:a + chunk]
        pert = rows[:, None, :] * s
        lp = head_losses(model, h0 + pert, tgt, W)
        lm = head_losses(model, h0 - pert, tgt, W)
        d_one[a:a + len(rows)] = (lp - l0[None]) / s
        d_cen[a:a + len(rows)] = (lp - lm) / (2 * s)
    return d_one, d_cen, l0


def score(g, g_ref, sig0):
    """cos, norm ratio, |error in coordinate 0|, rms error over the other D-1 coordinates."""
    err = (g - g_ref).sum(0) if g.dim() > 1 else g - g_ref
    gs, rs = (g.sum(0), g_ref.sum(0)) if g.dim() > 1 else (g, g_ref)
    return (float(F.cosine_similarity(gs, rs, dim=0)),
            float(gs.norm() / rs.norm()),
            float(err[0].abs()),
            float(err[1:].pow(2).mean().sqrt()))


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--ckpt", default=os.path.expanduser(os.environ.get("PB_CTX_DIR", "assets") + "/ckpt_B_s0"))
    p.add_argument("--data", default=os.path.expanduser(os.environ.get("PB_CTX_DIR", "assets") + "/bundle/train_S.jsonl.gz"))
    p.add_argument("--sigmas", type=float, nargs="+", default=[0.003, 0.01, 0.03, 0.1])
    p.add_argument("--chunk", type=int, default=32)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--nrec", type=int, default=2)
    # E1 originally only printed to stdout, so its numbers reached the paper with no
    # committed log and no audit check.  Write one.
    p.add_argument("--out", default="experiments/e1_bias.jsonl")
    a = p.parse_args()

    import grid_format
    from transformers import AutoModelForCausalLM, AutoTokenizer
    grid_format.patch_gqa()
    dev = "cuda"
    torch.manual_seed(a.seed)
    gen = torch.Generator(device=dev).manual_seed(a.seed)
    tok = AutoTokenizer.from_pretrained(a.ckpt)
    model = AutoModelForCausalLM.from_pretrained(a.ckpt, dtype=torch.bfloat16,
                                                 attn_implementation=grid_format.attn_impl(dev)).to(dev)
    model.eval(); model.config.use_cache = False
    D = model.config.hidden_size
    W = model.lm_head.weight.float()
    H = hadamard(D, dev, torch.float32)
    col = torch.randint(0, 2, (D,), device=dev, generator=gen) * 2 - 1
    Hp = H * col.float()[None, :]
    sig0 = float(col[0])
    print(f"hidden {D}, head {tuple(W.shape)}, sigma_0 = {sig0:+.0f}\n")

    with gzip.open(a.data, "rt") as fh:
        recs = [json.loads(l) for i, l in enumerate(fh) if i < a.nrec]

    rows = []

    for ri, rec in enumerate(recs):
        inp = tok.encode(grid_format.make_prompt(rec["train"], rec["test"]["input"]), add_special_tokens=False)
        out = tok.encode(grid_format.grid_to_str(rec["test"]["output"]) + grid_format.EOS_TXT, add_special_tokens=False)
        ids = torch.tensor([inp + out], device=dev)
        tgt = torch.tensor([-100] * len(inp) + out, device=dev)

        with torch.enable_grad():
            hs = model.model(input_ids=ids).last_hidden_state.detach().requires_grad_(True)
            lg = model.lm_head(hs[0]).float()
            loss = F.cross_entropy(lg[:-1], tgt[1:], reduction="sum", ignore_index=-100)
            loss.backward()
            g_ref = hs.grad[0, :-1].float().clone()
        with torch.no_grad():
            h0 = model.model(input_ids=ids).last_hidden_state.float()

            # closed-form predicted bias: (s/2) * sigma_0 * sum_p tr(A_p) over credited tokens
            pr = F.softmax(h0[0, :-1] @ W.T, dim=-1)                 # (T-1, V)
            wsq = W.pow(2).sum(1)                                     # (V)
            trA = (pr * wsq[None]).sum(1) - (pr @ W).pow(2).sum(1)    # (T-1)
            keep = (tgt[1:] != -100).float()
            trA_tot = float((trA * keep).sum())
            print(f"rec {ri}: {ids.shape[1]} tokens, {int(keep.sum())} credited, "
                  f"|dL/dh| {float(g_ref.norm()):.4e}, sum_p tr(A_p) = {trA_tot:.4e}")
            print(f"{'sigma':>7s} {'s':>10s} | {'scheme':>14s} {'cos':>9s} {'rel|g|':>8s} "
                  f"{'|err_0|':>10s} {'rms err_1:':>11s} {'ratio':>8s} | {'predicted |err_0|':>18s}")
            for sg in a.sigmas:
                s = sg * float(h0.pow(2).mean().sqrt())
                d_one, d_cen, _ = cycle_responses(model, h0, tgt, Hp, s, a.chunk, W)
                g_one = (Hp.T @ d_one).T / D
                g_cen = (Hp.T @ d_cen).T / D
                g_mc = (Hp.T @ (d_one - d_one.mean(0, keepdim=True))).T / D
                pred = abs(s / 2 * sig0 * trA_tot)
                for nm, g in (("one-sided", g_one), ("one-sided+mc", g_mc), ("central", g_cen)):
                    c, rn, e0, er = score(g, g_ref, sig0)
                    extra = f"{pred:18.4e}" if nm == "one-sided" else " " * 18
                    print(f"{sg:7.3f} {s:10.3e} | {nm:>14s} {c:9.6f} {rn:8.4f} "
                          f"{e0:10.3e} {er:11.3e} {e0/max(er,1e-30):8.1f} | {extra}")
                    rows.append({"rec": ri, "seed": a.seed, "sigma": sg, "s": s,
                                 "scheme": nm, "cos": c, "rel_norm": rn,
                                 "err0": e0, "rms_err_rest": er,
                                 "ratio": e0 / max(er, 1e-30),
                                 "pred_err0": pred, "trA_tot": trA_tot,
                                 "sigma0": sig0, "D": D})
            print()
        del hs; torch.cuda.empty_cache()

    with open(a.out, "w") as fh:
        for r in rows:
            fh.write(json.dumps(r) + "\n")
    print(f"wrote {len(rows)} rows to {a.out}")


if __name__ == "__main__":
    main()


def verify_confound(ckpt, data, chunk=32, seed=0):
    """Why mean-centering fails: the all-ones direction carries the TRUE g_0 too.

    mean_i(d_i) = g . mean_i(h_i) + (s/2) tr(A) = sigma_0 * g_0 + (s/2) tr(A),
    because mean_i(h_i) = (1/D) sum_i h_i = sigma_0 e_0.  Subtracting the mean therefore
    removes the bias AND the true coordinate-0 component, leaving |err_0| = |g_0| exactly,
    independent of s.  This checks that identity."""
    import grid_format
    from transformers import AutoModelForCausalLM, AutoTokenizer
    grid_format.patch_gqa()
    dev = "cuda"
    gen = torch.Generator(device=dev).manual_seed(seed)
    tok = AutoTokenizer.from_pretrained(ckpt)
    model = AutoModelForCausalLM.from_pretrained(ckpt, dtype=torch.bfloat16,
                                                 attn_implementation=grid_format.attn_impl(dev)).to(dev)
    model.eval(); model.config.use_cache = False
    D = model.config.hidden_size
    W = model.lm_head.weight.float()
    Hp = hadamard(D, dev, torch.float32) * ((torch.randint(0, 2, (D,), device=dev,
                                                           generator=gen) * 2 - 1).float()[None, :])
    rec = json.loads(next(iter(gzip.open(data, "rt"))))
    inp = tok.encode(grid_format.make_prompt(rec["train"], rec["test"]["input"]), add_special_tokens=False)
    out = tok.encode(grid_format.grid_to_str(rec["test"]["output"]) + grid_format.EOS_TXT, add_special_tokens=False)
    ids = torch.tensor([inp + out], device=dev)
    tgt = torch.tensor([-100] * len(inp) + out, device=dev)
    with torch.enable_grad():
        hs = model.model(input_ids=ids).last_hidden_state.detach().requires_grad_(True)
        lg = model.lm_head(hs[0]).float()
        loss = F.cross_entropy(lg[:-1], tgt[1:], reduction="sum", ignore_index=-100)
        loss.backward()
        g_ref = hs.grad[0, :-1].float().clone()
    g0_true = float(g_ref.sum(0)[0])
    print(f"true summed gradient at coordinate 0:  g_0 = {g0_true:+.6e},  |g_0| = {abs(g0_true):.6e}")
    with torch.no_grad():
        h0 = model.model(input_ids=ids).last_hidden_state.float()
        for sg in (0.003, 0.03):
            s = sg * float(h0.pow(2).mean().sqrt())
            d_one, _, _ = cycle_responses(model, h0, tgt, Hp, s, chunk, W)
            g_mc = (Hp.T @ (d_one - d_one.mean(0, keepdim=True))).T / D
            e0 = float((g_mc - g_ref).sum(0)[0].abs())
            print(f"  sigma {sg:5.3f}: mean-centred |err_0| = {e0:.6e}   "
                  f"ratio to |g_0| = {e0 / abs(g0_true):.6f}")
