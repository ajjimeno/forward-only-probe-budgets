#!/usr/bin/env python3
"""E27: what a real probe cycle returns at an interior site, against backpropagation.

The closed-form experiments score decoders against the autograd gradient at credited rows.
A forward-only trainer has neither that nor the true gradient: it runs a cycle with the same
direction at every position and credits each position with its own loss change.  The paper
reported that object at one block (cos 0.836 at block 26, src/hadamard_site.py) and at a
probe step, sigma = 0.01, that its own precision section puts below the bfloat16 floor.

For each site this runs a full central-difference Hadamard cycle at two step sizes and
reports three cosines of the own-position estimate:
  site/credited   against the autograd site gradient at credited rows   (hadamard_site's number)
  weight/credited against the weight gradient built from those rows      (the closed-form `full`)
  weight/true     against the weight gradient backpropagation returns    (every position)

    python src/e27_interior_cycle.py --blocks 26 24 20 12 4
"""
import argparse, gzip, json, os, sys, time
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from hadamard_fwd import hadamard
from hadamard_site import block_forward
import torch, torch.nn.functional as F


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--ckpt", default=os.path.expanduser(os.environ.get("PB_CTX_DIR", "assets") + "/ckpt_B_s0"))
    p.add_argument("--data", default=os.path.expanduser(os.environ.get("PB_CTX_DIR", "assets") + "/bundle/train_S.jsonl.gz"))
    p.add_argument("--blocks", type=int, nargs="+", default=[26, 24, 20, 12, 4])
    p.add_argument("--sigmas", type=float, nargs="+", default=[0.01, 0.1])
    p.add_argument("--chunk", type=int, default=16)
    p.add_argument("--record", type=int, default=0)
    p.add_argument("--fp32", action="store_true", help="run the whole model in fp32, to remove bfloat16 rounding")
    p.add_argument("--out", default="experiments/e27_interior_cycle.jsonl")
    a = p.parse_args()
    from transformers import AutoModelForCausalLM, AutoTokenizer
    import grid_format
    grid_format.patch_gqa()
    dev = "cuda"
    tok = AutoTokenizer.from_pretrained(a.ckpt)
    model = AutoModelForCausalLM.from_pretrained(a.ckpt, dtype=torch.float32 if a.fp32 else torch.bfloat16,
                                                 attn_implementation=grid_format.attn_impl(dev)).to(dev)
    model.eval(); model.config.use_cache = False
    t = model.model
    with gzip.open(a.data, "rt") as fh:
        for i, line in enumerate(fh):
            if i == a.record:
                rec = json.loads(line); break
    inp = tok.encode(grid_format.make_prompt(rec["train"], rec["test"]["input"]), add_special_tokens=False)
    out = tok.encode(grid_format.grid_to_str(rec["test"]["output"]) + grid_format.EOS_TXT, add_special_tokens=False)
    ids = torch.tensor([inp + out], device=dev)
    tgt = torch.tensor([-100] * len(inp) + out, device=dev)
    T, D, L = ids.shape[1], model.config.hidden_size, model.config.num_hidden_layers
    W = model.lm_head.weight.float()
    m = tgt[1:] != -100
    cosf = lambda x, y: float(F.cosine_similarity(x.flatten(), y.flatten(), dim=0))

    for blk in a.blocks:
        xin = {}
        hk = t.layers[blk].mlp.down_proj.register_forward_pre_hook(
            lambda mod, args: xin.__setitem__(0, args[0].detach()))
        with torch.enable_grad():
            h = t.embed_tokens(ids)
            rot = t.rotary_emb(h, position_ids=torch.arange(T, device=dev)[None])
            h = block_forward(t, h, 0, blk + 1, rot)
            hb = h.detach().requires_grad_(True)
            x = block_forward(t, hb, blk + 1, L, rot)
            lg = t.norm(x)[0].float() @ W.T
            F.cross_entropy(lg[:-1], tgt[1:], reduction="sum", ignore_index=-100).backward()
            g_ref = hb.grad[0].float().clone()            # (T, D), every position
        hk.remove()
        X = xin[0][0].float()                              # (T, D_ff)
        gw_true = g_ref[:-1].T @ X[:-1]
        gw_cred = g_ref[:-1][m].T @ X[:-1][m]
        with torch.no_grad():
            h0f = h.detach().float()
            Hp = hadamard(D, dev, torch.float32) * (torch.randint(0, 2, (D,), device=dev) * 2 - 1).float()[None, :]

            def losses(hp):
                hpb = hp if a.fp32 else hp.to(torch.bfloat16)
                rc = t.rotary_emb(hpb, position_ids=torch.arange(T, device=dev)[None].expand(hpb.shape[0], -1))
                xx = block_forward(t, hpb, blk + 1, L, rc)
                lgc = t.norm(xx).float() @ W.T
                return torch.stack([F.cross_entropy(lgc[i][:-1], tgt[1:], reduction="none",
                                                    ignore_index=-100) for i in range(hp.shape[0])])
            for sg in a.sigmas:
                s = sg * float(h0f.pow(2).mean().sqrt())
                dl = torch.zeros(D, T - 1, device=dev); t0 = time.time()
                for i0 in range(0, D, a.chunk):
                    pert = Hp[i0:i0 + a.chunk][:, None, :] * s
                    dl[i0:i0 + a.chunk] = (losses(h0f + pert) - losses(h0f - pert)) / (2 * s)
                g = ((Hp.T @ dl) / D).T                    # (T-1, D), own-position credit
                gw = g[m].T @ X[:-1][m]
                row = {"block": blk, "sigma": sg, "record": a.record, "tokens": T, "precision": "fp32" if a.fp32 else "bf16",
                       "cos_site_credited": round(cosf(g[m], g_ref[:-1][m]), 4),
                       "cos_weight_credited": round(cosf(gw, gw_cred), 4),
                       "cos_weight_true": round(cosf(gw, gw_true), 4),
                       "cos_credited_vs_true": round(cosf(gw_cred, gw_true), 4),
                       "sec": round(time.time() - t0, 1)}
                with open(a.out, "a") as fh:
                    fh.write(json.dumps(row) + "\n")
                print(row, flush=True)
        del g_ref, X, gw_true, gw_cred; torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
