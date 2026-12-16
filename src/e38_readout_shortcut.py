#!/usr/bin/env python3
"""E38: an exact shortcut for probes at the readout site, checked and timed.

A probe at the readout site (the output of the last block, before the final RMSNorm) adds s*h to
the activation at every position, with the same direction h at all positions.  The final norm only
rescales each position, and the readout is linear, so for the perturbed stream

    logits_t(+-s h) = (Z_t +- s c_h) / rho'_t,   Z_t = W (gamma * x_t),  c_h = W (gamma * h),
    rho'_t^2 = (||x_t||^2 +- 2 s <x_t, h> + s^2 ||h||^2) / D + eps.

Z is computed once per sequence, c_h and <x_t, h> once per direction (batched over a chunk), and
a probe then costs O(T V) elementwise work instead of an O(T D V) matrix product.  Nothing is
approximated.  This script checks the per-position loss differences of the shortcut against the
direct evaluation (fp32, the paper's setting), checks the decoded gradient against autograd, and
times a full central-difference cycle (2D evaluations) for
  direct-all       norm + readout on every position, as src/hadamard_fwd.py does,
  direct-credited  the same on the credited (answer) positions only,
  shortcut         the formula above on the credited positions,
at the model's vocabulary (264) and at a synthetic readout of the full Qwen3 vocabulary (151,936).

    python src/e38_readout_shortcut.py --out experiments/e38_readout_shortcut.json
"""
import argparse, gzip, json, os, sys, time
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", default=os.path.expanduser(os.environ.get("PB_CTX_DIR", "assets") + "/ckpt_B_s0"))
    ap.add_argument("--data", default=os.path.expanduser(os.environ.get("PB_CTX_DIR", "assets") + "/bundle/train_S.jsonl.gz"))
    ap.add_argument("--records", type=int, default=3)
    ap.add_argument("--sigma", type=float, default=0.01)
    ap.add_argument("--chunk", type=int, default=32)
    ap.add_argument("--bigV", type=int, default=151936)
    ap.add_argument("--big-sample", type=int, default=32, help="directions timed for the slow direct paths at bigV")
    ap.add_argument("--out", default="experiments/e38_readout_shortcut.json")
    a = ap.parse_args()

    import torch
    import torch.nn.functional as F
    from transformers import AutoModelForCausalLM, AutoTokenizer
    import grid_format
    from hadamard_fwd import hadamard
    grid_format.patch_gqa()
    dev = "cuda"
    torch.manual_seed(0)
    tok = AutoTokenizer.from_pretrained(a.ckpt)
    model = AutoModelForCausalLM.from_pretrained(a.ckpt, dtype=torch.bfloat16,
                                                 attn_implementation=grid_format.attn_impl(dev)).to(dev)
    model.eval(); model.config.use_cache = False
    norm = model.model.norm
    gamma = norm.weight.float(); eps = norm.variance_epsilon
    W264 = model.lm_head.weight.float()
    D = gamma.shape[0]
    H = hadamard(D, dev, torch.float32)
    Hp = H * (torch.randint(0, 2, (D,), device=dev) * 2 - 1).float()[None]

    def direct(x, tg, W, rows, s, chunk):
        """x (T,D) fp32 stream at the positions scored; tg (T,) targets. Returns (len(rows), T)."""
        out = torch.empty(len(rows), x.shape[0], device=dev)
        for i in range(0, len(rows), chunk):
            h = rows[i:i + chunk][:, None, :] * s
            res = []
            for sign in (1, -1):
                xp = x[None] + sign * h
                y = gamma * (xp * torch.rsqrt(xp.pow(2).mean(-1, keepdim=True) + eps))
                lg = y @ W.T
                res.append(F.cross_entropy(lg.flatten(0, 1), tg.repeat(lg.shape[0]),
                                           reduction="none").view(lg.shape[0], -1))
            out[i:i + chunk] = (res[0] - res[1]) / (2 * s)
        return out

    def shortcut(x, tg, W, rows, s, chunk):
        Z = (x * gamma) @ W.T                       # (T,V) once per sequence
        xx = x.pow(2).sum(-1)                       # (T,)
        out = torch.empty(len(rows), x.shape[0], device=dev)
        for i in range(0, len(rows), chunk):
            h = rows[i:i + chunk]
            C = (h * gamma) @ W.T                   # (k,V) once per direction
            xh = h @ x.T                            # (k,T)
            hh = h.pow(2).sum(-1)[:, None]          # (k,1)
            res = []
            for sign in (1, -1):
                r = torch.rsqrt((xx[None] + 2 * sign * s * xh + s * s * hh) / D + eps)   # (k,T)
                lg = (Z[None] + sign * s * C[:, None, :]) * r[..., None]               # (k,T,V)
                res.append(F.cross_entropy(lg.flatten(0, 1), tg.repeat(lg.shape[0]),
                                           reduction="none").view(lg.shape[0], -1))
            out[i:i + chunk] = (res[0] - res[1]) / (2 * s)
        return out

    def timed(fn, *args):
        torch.cuda.synchronize(); t0 = time.time(); r = fn(*args); torch.cuda.synchronize()
        return r, time.time() - t0

    recs = []
    for line in gzip.open(a.data, "rt"):
        recs.append(json.loads(line))
        if len(recs) >= a.records:
            break
    Wbig = (torch.randn(a.bigV, D, device=dev) * W264.std()).float()
    results = []
    for k, r in enumerate(recs):
        i_ = tok.encode(grid_format.make_prompt(r["train"], r["test"]["input"]), add_special_tokens=False)
        o_ = tok.encode(grid_format.grid_to_str(r["test"]["output"]) + grid_format.EOS_TXT, add_special_tokens=False)
        ids = torch.tensor([i_ + o_], device=dev)
        T = ids.shape[1]
        cap = {}
        hk = norm.register_forward_hook(lambda m, inp, o: cap.__setitem__("x", inp[0][0].detach().float()))
        with torch.no_grad():
            model(input_ids=ids)
        hk.remove()
        x = cap["x"]                                    # (T,D) output of the last block
        s = a.sigma * float(x.pow(2).mean().sqrt())
        cred = torch.arange(len(i_) - 1, T - 1, device=dev)       # positions predicting the answer
        tg = ids[0, cred + 1]
        tg_all = torch.cat([torch.full((len(i_) - 1,), -100, device=dev), ids[0, len(i_):]])
        xa = x[:-1]

        # autograd reference at the credited positions (fp32 norm + readout)
        xr = x[cred].clone().requires_grad_(True)
        y = gamma * (xr * torch.rsqrt(xr.pow(2).mean(-1, keepdim=True) + eps))
        F.cross_entropy(y @ W264.T, tg, reduction="sum").backward()
        g_ref = xr.grad

        with torch.no_grad():
            d_dir, t_dir_all = timed(direct, xa, tg_all.clamp_min(0), W264, Hp, s, a.chunk)
            d_dir = d_dir[:, cred]
            d_dc, t_dir_cred = timed(direct, x[cred], tg, W264, Hp, s, a.chunk)
            d_sc, t_short = timed(shortcut, x[cred], tg, W264, Hp, s, a.chunk)
            g_sc = (Hp.T @ d_sc / D).T
            g_dc = (Hp.T @ d_dc / D).T
            rel = float((d_sc - d_dc).norm() / d_dc.norm())
            cos = lambda u, v: float((u * v).sum() / (u.norm() * v.norm()))
            rec = {"record": k, "T": T, "credited": len(cred), "V": W264.shape[0],
                   "rel_diff_shortcut_vs_direct": rel,
                   "max_abs_diff": float((d_sc - d_dc).abs().max()),
                   "cos_shortcut_autograd": cos(g_sc, g_ref), "cos_direct_autograd": cos(g_dc, g_ref),
                   "s_direct_all": t_dir_all, "s_direct_credited": t_dir_cred, "s_shortcut": t_short}

            # full Qwen3 vocabulary, synthetic readout; slow direct paths timed on a sample and scaled
            n = a.big_sample
            tgb = tg % a.bigV
            _, tb_all = timed(direct, xa, (tg_all.clamp_min(0)) % a.bigV, Wbig, Hp[:n], s, 4)
            _, tb_cred = timed(direct, x[cred], tgb, Wbig, Hp[:n], s, 8)
            d_big_sc, tb_short = timed(shortcut, x[cred], tgb, Wbig, Hp, s, 8)
            d_big_dc = direct(x[cred], tgb, Wbig, Hp[:n], s, 8)
            rec.update({"bigV": a.bigV,
                        "bigV_rel_diff_shortcut_vs_direct": float((d_big_sc[:n] - d_big_dc).norm() / d_big_dc.norm()),
                        "bigV_s_direct_all_extrap": tb_all * D / n,
                        "bigV_s_direct_credited_extrap": tb_cred * D / n,
                        "bigV_s_shortcut": tb_short})
        results.append(rec)
        print(json.dumps(rec), flush=True)
    json.dump({"sigma": a.sigma, "chunk": a.chunk, "gpu": torch.cuda.get_device_name(),
               "records": results}, open(a.out, "w"), indent=1)
    print("wrote", a.out)


if __name__ == "__main__":
    main()
