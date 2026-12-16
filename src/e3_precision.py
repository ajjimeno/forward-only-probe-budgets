#!/usr/bin/env python3
"""E3: the usable probe step depends on the arithmetic AND on the differencing scheme.

Two errors compete.  Truncation grows with s: O(s) one-sided, O(s^2) central.  Rounding
grows as s SHRINKS, because L(x + s h) and L(x) stop differing in the working format; its
size is about eps*|L| / s.  Setting the two equal gives an optimum near eps^(1/2) for
one-sided and eps^(1/3) for central, and -- the point of this experiment -- a WINDOW of
usable s that can be empty if eps is large enough.

bf16 has eps = 7.8e-3.  The conventional s = sigma*rms(x) with sigma = 0.01 and
rms(x) ~ 1.85 is 1.8e-2, i.e. about one bf16 ulp at that scale, which is why the cycle
decodes cos 0.52 there.  This maps the whole grid so the rule can be stated rather than
anecdotally observed.

The site is the readout, where every factor is under our control: h, W, the matmul and the
reduction.  The model itself is bf16 regardless; what varies here is the dtype in which the
perturbed activation and the head are evaluated.

    python src/e3_precision.py
"""
import argparse, gzip, json, math, os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from hadamard_fwd import hadamard
import torch, torch.nn.functional as F

DTYPES = {"bf16": torch.bfloat16, "fp16": torch.float16, "fp32": torch.float32}
EPS = {"bf16": 2 ** -8, "fp16": 2 ** -11, "fp32": 2 ** -24}


def losses_at(h, W, tgt, dt):
    """Per-token CE with the activation and the head evaluated in dtype dt.

    The reduction is left in fp32: what is under test is the representability of the
    PERTURBED ACTIVATION and the head matmul, which is where a real bf16 model loses it."""
    lg = (h.to(dt) @ W.to(dt).T).float()
    return F.cross_entropy(lg[:-1], tgt[1:], reduction="none", ignore_index=-100)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--ckpt", default=os.path.expanduser(os.environ.get("PB_CTX_DIR", "assets") + "/ckpt_B_s0"))
    p.add_argument("--data", default=os.path.expanduser(os.environ.get("PB_CTX_DIR", "assets") + "/bundle/train_S.jsonl.gz"))
    p.add_argument("--chunk", type=int, default=64)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--out", default="experiments/e3_precision.jsonl")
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
    D = model.config.hidden_size
    W = model.lm_head.weight.float()
    H = hadamard(D, dev, torch.float32)
    Hp = H * ((torch.randint(0, 2, (D,), device=dev, generator=gen) * 2 - 1).float()[None, :])

    rec = json.loads(next(iter(gzip.open(a.data, "rt"))))
    inp = tok.encode(grid_format.make_prompt(rec["train"], rec["test"]["input"]), add_special_tokens=False)
    out = tok.encode(grid_format.grid_to_str(rec["test"]["output"]) + grid_format.EOS_TXT, add_special_tokens=False)
    ids = torch.tensor([inp + out], device=dev)
    tgt = torch.tensor([-100] * len(inp) + out, device=dev)

    with torch.enable_grad():
        hs = model.model(input_ids=ids).last_hidden_state.detach().requires_grad_(True)
        lg = model.lm_head(hs[0]).float()
        loss = F.cross_entropy(lg[:-1], tgt[1:], reduction="sum", ignore_index=-100)
        loss.backward()
        g_ref = hs.grad[0, :-1].float().sum(0)
    with torch.no_grad():
        h0 = model.model(input_ids=ids).last_hidden_state[0].float()
    rms = float(h0.pow(2).mean().sqrt())
    print(f"D = {D}, rms(x) = {rms:.4f}, clean loss {float(loss):.4f}")
    for n, e in EPS.items():
        print(f"  {n}: eps = {e:.2e}, one ulp at rms(x) = {e*rms:.3e}  "
              f"(sigma = {e:.2e} in units of rms)")
    sigmas = [10 ** (-k / 2) for k in range(9, -1, -1)]   # 3.2e-5 .. 1.0
    print()

    fh = open(a.out, "w")
    for dname, dt in DTYPES.items():
        print(f"--- {dname} (eps {EPS[dname]:.1e}) ---")
        print(f"{'sigma':>9s} {'s':>10s} {'s/ulp':>8s} | {'one-sided cos':>14s} {'central cos':>12s}")
        ok = {"one-sided": [], "central": []}
        for sg in sigmas:
            s = sg * rms
            l0 = losses_at(h0, W, tgt, dt)
            d_one = torch.zeros(D, h0.shape[0] - 1, device=dev)
            d_cen = torch.zeros_like(d_one)
            for i0 in range(0, D, a.chunk):
                rows = Hp[i0:i0 + a.chunk]
                lp = torch.stack([losses_at(h0 + r[None, :] * s, W, tgt, dt) for r in rows])
                lm = torch.stack([losses_at(h0 - r[None, :] * s, W, tgt, dt) for r in rows])
                d_one[i0:i0 + len(rows)] = (lp - l0[None]) / s
                d_cen[i0:i0 + len(rows)] = (lp - lm) / (2 * s)
            c1 = float(F.cosine_similarity((Hp.T @ d_one).sum(1) / D, g_ref, dim=0))
            c2 = float(F.cosine_similarity((Hp.T @ d_cen).sum(1) / D, g_ref, dim=0))
            ulp = s / (EPS[dname] * rms)
            fh.write(json.dumps({"dtype": dname, "sigma": sg, "s": s, "s_over_ulp": ulp,
                                 "cos_one": round(c1, 6), "cos_cen": round(c2, 6)}) + "\n")
            print(f"{sg:9.2e} {s:10.3e} {ulp:8.1f} | {c1:14.6f} {c2:12.6f}")
            if c1 > 0.99: ok["one-sided"].append(sg)
            if c2 > 0.99: ok["central"].append(sg)
        for scheme, lst in ok.items():
            if lst:
                print(f"  usable window ({scheme}, cos > 0.99): sigma in "
                      f"[{min(lst):.2e}, {max(lst):.2e}]  ->  {max(lst)/min(lst):.0f}x wide")
            else:
                print(f"  usable window ({scheme}, cos > 0.99): EMPTY")
        print()
    fh.close()
    print(f"wrote {a.out}")


if __name__ == "__main__":
    main()
