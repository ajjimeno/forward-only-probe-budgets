#!/usr/bin/env python3
"""E33b: at what probe step does a 0/1 token loss respond at all?

A central-difference probe sees a piecewise-constant loss only when the perturbation crosses a
decision boundary.  On the reset checkpoint, at the output of the top block, for a sweep of
relative steps: the fraction of (probe row, credited position) pairs with a non-zero 0/1
response, the fraction of credited positions touched by at least one of the rows, and, for
the hinge loss, which is differentiable almost everywhere, the cosine of the full-cycle decode
with the autograd site gradient.

    python src/e33b_zero_one_response.py --out experiments/e33/e33b_response.jsonl
"""
import argparse, json, os, sys, time
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from hadamard_fwd import hadamard


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--ckpt", default=os.path.expanduser(os.environ.get("PB_CTX_DIR", "assets") + "/ckpt_B_s0"))
    p.add_argument("--data", default=os.path.expanduser(os.environ.get("PB_CTX_DIR", "assets") + "/bundle/train_S.jsonl.gz"))
    p.add_argument("--records", type=int, default=4)
    p.add_argument("--rows", type=int, default=128, help="Hadamard rows for the 0/1 response count")
    p.add_argument("--sigmas", type=float, nargs="+", default=[0.01, 0.03, 0.1, 0.3, 1.0, 3.0])
    p.add_argument("--max-length", type=int, default=2048)
    p.add_argument("--chunk", type=int, default=16)
    p.add_argument("--out", default="experiments/e33/e33b_response.jsonl")
    a = p.parse_args()

    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer
    import grid_format
    grid_format.patch_gqa()
    dev = "cuda"
    tok = AutoTokenizer.from_pretrained(a.ckpt)
    model = AutoModelForCausalLM.from_pretrained(a.ckpt, dtype=torch.bfloat16,
                                                 attn_implementation=grid_format.attn_impl(dev)).to(dev)
    model.eval(); model.config.use_cache = False
    for prm in model.parameters():
        prm.requires_grad_(False)
    t = model.model
    L, D = model.config.num_hidden_layers, model.config.hidden_size
    W_head = model.lm_head.weight.float()
    for b in (L - 2, L - 1):                       # the reset checkpoint of E29
        t.layers[b].mlp.down_proj.weight.data.zero_()
    block = L - 1
    H = hadamard(D, dev, torch.float32)
    recs, _, _ = grid_format.build_records(tok, a.data, a.max_length, False)
    recs = recs[:a.records]

    def margins(hp, rot_pos, tgt):
        """margin per position for each perturbed copy: logit(target) - max other."""
        rc = t.rotary_emb(hp, position_ids=rot_pos.expand(hp.shape[0], -1))
        x = hp
        for lyr in t.layers[block + 1:]:
            o = lyr(x, position_embeddings=rc, attention_mask=None)
            x = o[0] if isinstance(o, tuple) else o
        lg = (t.norm(x).float() @ W_head.T)[:, :-1]
        tg = tgt[1:].clamp(min=0)[None, :, None].expand(lg.shape[0], -1, 1)
        tl = lg.gather(2, tg)[..., 0]
        other = lg.scatter(2, tg, float("-inf")).max(2).values
        return tl - other

    for ri, (inp, out) in enumerate(recs):
        ids = torch.tensor([inp + out], device=dev)
        tgt = torch.tensor([-100] * len(inp) + out, device=dev)
        keep = tgt[1:] != -100
        T = ids.shape[1]
        pos = torch.arange(T, device=dev)[None]
        with torch.no_grad():
            emb = t.embed_tokens(ids); rot = t.rotary_emb(emb, position_ids=pos)
            h = emb
            for lyr in t.layers:
                o = lyr(h, position_embeddings=rot, attention_mask=None)
                h = o[0] if isinstance(o, tuple) else o
        h0 = h.detach().float()
        rms = float(h0.pow(2).mean().sqrt())
        with torch.no_grad():
            m0 = margins(h0.to(torch.bfloat16), pos, tgt)[0]
        # autograd hinge site gradient, the reference for the hinge decode
        hh = h0.clone().requires_grad_(True)
        mm = margins(hh.to(torch.bfloat16), pos, tgt)[0]
        torch.relu(1.0 - mm)[keep].sum().backward()
        g_ref = hh.grad[0, :-1][keep]
        for sig in a.sigmas:
            s = sig * rms
            t0 = time.time()
            sg = torch.randint(0, 2, (D,), device=dev) * 2 - 1
            dirs = H * sg.float()[None, :]
            d01 = torch.zeros(D, T - 1, device=dev); dh = torch.zeros(D, T - 1, device=dev)
            with torch.no_grad():
                for i0 in range(0, D, a.chunk):
                    rows = dirs[i0:i0 + a.chunk]; pert = rows[:, None, :] * s
                    mp = margins((h0 + pert).to(torch.bfloat16), pos, tgt)
                    mn = margins((h0 - pert).to(torch.bfloat16), pos, tgt)
                    d01[i0:i0 + len(rows)] = ((mp <= 0).float() - (mn <= 0).float()) / (2 * s)
                    dh[i0:i0 + len(rows)] = (torch.relu(1 - mp) - torch.relu(1 - mn)) / (2 * s)
            d01k = d01[:a.rows][:, keep]
            nz = (d01k != 0)
            g_h = ((dirs.T @ dh) / D).T[keep]
            cos = torch.nn.functional.cosine_similarity(g_h.flatten(), g_ref.flatten(), dim=0)
            g01 = ((dirs.T @ d01) / D).T[keep]
            cos01 = torch.nn.functional.cosine_similarity(g01.flatten(), g_ref.flatten(), dim=0)
            rec = {"record": ri, "sigma": sig, "rms": rms, "credited": int(keep.sum()),
                   "wrong_at_h0": int((m0[keep] <= 0).sum()),
                   "rows": a.rows, "frac_nonzero_pairs": float(nz.float().mean()),
                   "frac_positions_touched": float(nz.any(0).float().mean()),
                   "cos_hinge_fullcycle_vs_autograd": float(cos),
                   "cos_zero_one_fullcycle_vs_hinge_autograd": float(cos01),
                   "sec": round(time.time() - t0, 1)}
            print(json.dumps(rec), flush=True)
            with open(a.out, "a") as f:
                f.write(json.dumps(rec) + "\n")


if __name__ == "__main__":
    main()
