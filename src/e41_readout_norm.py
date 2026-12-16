"""E41: the readout site before and after the final normalisation.

The readout identity g_p = W_U^T (pi_p - e_y) holds for the stream after the final RMSNorm;
before it, each gradient is also multiplied by the Jacobian of the normalisation. This script
measures, on the main checkpoint in fp32:

  1. which activation `output_hidden_states` returns as the last entry (block output or its
     normalised form), since several budget scripts take the top site from it;
  2. the cosine of the true `down_proj` weight gradient of the top block with G^T X built from
     the site gradient before and after the normalisation;
  3. per sequence, the participation ratio and r@95% of the gradient matrix at both sites and of
     the residual matrix, with the number of credited positions (the test of H1 at the readout);
  4. the same statistics pooled over the first `--pool` records.

    python src/e41_readout_norm.py
"""
import argparse, gzip, json, os, sys

import torch
import torch.nn.functional as F


def spectrum_stats(M):
    s = torch.linalg.svdvals(M.double())
    e = s ** 2
    c = torch.cumsum(e, 0) / e.sum()
    return {"erank": float(s.sum() ** 2 / e.sum()),
            "r90": int((c < 0.90).sum()) + 1, "r95": int((c < 0.95).sum()) + 1,
            "r99": int((c < 0.99).sum()) + 1, "rows": M.shape[0]}


def main():
    p = argparse.ArgumentParser()
    ctx = os.path.expanduser(os.environ.get("PB_CTX_DIR", "assets"))
    p.add_argument("--ckpt", default=ctx + "/ckpt_B_s0")
    p.add_argument("--data", default=ctx + "/bundle/train_S.jsonl.gz")
    p.add_argument("--nrec", type=int, default=12)
    p.add_argument("--pool", type=int, default=6)
    p.add_argument("--max-len", type=int, default=1024)
    p.add_argument("--out", default="experiments/e41_readout_norm.jsonl")
    a = p.parse_args()

    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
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
            if len(recs) >= a.nrec:
                break

    model = AutoModelForCausalLM.from_pretrained(a.ckpt, dtype=torch.float32,
                                                 attn_implementation="sdpa").to(dev)
    model.eval(); model.config.use_cache = False
    for prm in model.parameters():
        prm.requires_grad_(False)
    L = model.config.num_hidden_layers
    top = model.model.layers[L - 1]
    Wd = top.mlp.down_proj.weight
    Wd.requires_grad_(True)
    WU = model.lm_head.weight
    cap = {}
    top.mlp.down_proj.register_forward_pre_hook(lambda m, args: cap.__setitem__("x", args[0].detach()))

    def keep_block_out(m, args, out):
        h = out[0] if isinstance(out, tuple) else out
        h.retain_grad(); cap["pre"] = h
    top.register_forward_hook(keep_block_out)

    cos = lambda u, v: float((u * v).sum() / (u.norm() * v.norm()))
    rows, Gpre, Gpost, Res = [], [], [], []
    fh_out = open(a.out, "w")
    for ri, (i_, o_) in enumerate(recs):
        ids = torch.tensor([i_ + o_], device=dev)
        tgt = torch.tensor([-100] * len(i_) + o_, device=dev)
        with torch.enable_grad():
            o = model(input_ids=ids, output_hidden_states=True)
            last = o.hidden_states[-1]; last.retain_grad()
            lg = o.logits[0][:-1].float()
            loss = F.cross_entropy(lg, tgt[1:], reduction="sum", ignore_index=-100)
            loss.backward()
        keep = tgt[1:] != -100
        pre = cap["pre"]
        normed = model.model.norm(pre.detach())
        last_is_post = bool(torch.allclose(last.detach(), normed, atol=1e-5, rtol=1e-4))
        last_is_pre = bool(torch.allclose(last.detach(), pre.detach(), atol=1e-5, rtol=1e-4))
        g_pre = pre.grad[0][:-1][keep].double()
        g_post = last.grad[0][:-1][keep].double()
        X = cap["x"][0][:-1][keep].double()
        gw = Wd.grad.double()
        pi = torch.softmax(lg[keep].double(), -1)
        R = pi.clone(); R[torch.arange(R.shape[0]), tgt[1:][keep]] -= 1.0
        row = {"record": ri, "tokens": len(i_) + len(o_), "credited": int(keep.sum()),
               "last_hidden_is_post_norm": last_is_post, "last_hidden_is_block_output": last_is_pre,
               "cos_weightgrad_pre": cos(gw, g_pre.T @ X), "cos_weightgrad_post": cos(gw, g_post.T @ X),
               "cos_post_vs_WU_residual": cos(g_post, R @ WU.double()),
               "pre": spectrum_stats(g_pre), "post": spectrum_stats(g_post), "residual": spectrum_stats(R)}
        rows.append(row); fh_out.write(json.dumps(row) + "\n"); fh_out.flush()
        print(f"rec {ri:2d} T={row['tokens']:4d} |P|={row['credited']:3d} post_norm={last_is_post} "
              f"wcos pre {row['cos_weightgrad_pre']:.4f} post {row['cos_weightgrad_post']:.4f} | "
              f"erank pre {row['pre']['erank']:.2f} post {row['post']['erank']:.2f} resid {row['residual']['erank']:.2f} | "
              f"r95 pre {row['pre']['r95']} post {row['post']['r95']} resid {row['residual']['r95']}", flush=True)
        if ri < a.pool:
            Gpre.append(g_pre.cpu()); Gpost.append(g_post.cpu()); Res.append(R.cpu())
        model.zero_grad(set_to_none=True); Wd.grad = None
        del o, last, lg, loss; torch.cuda.empty_cache()
    pooled = {"pooled_records": len(Gpre), "pre": spectrum_stats(torch.cat(Gpre)),
              "post": spectrum_stats(torch.cat(Gpost)), "residual": spectrum_stats(torch.cat(Res))}
    fh_out.write(json.dumps(pooled) + "\n"); fh_out.close()
    print("pooled", json.dumps(pooled))


if __name__ == "__main__":
    main()
