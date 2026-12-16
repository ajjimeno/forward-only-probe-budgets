#!/usr/bin/env python3
"""E26: the forward-only memory figure of E6, measured the way the backprop rows are.

E6's `fwd-all-dp` row (2.02 GB, the paper's 9% saving) is not like-for-like with the
backpropagation rows it is compared against, in three ways that all flatter it:
  1. it allocates the optimizer state AFTER the probes have run and been freed, where the
     backprop rows hold theirs through the forward and backward, so its peak never has
     state and probe working memory resident together;
  2. it discards the loss differences, so it never forms a gradient or applies an update;
  3. it does not cache the module inputs that turn a site gradient into a weight gradient.
This runs one real budgeted step at all 28 sites -- state resident throughout, inputs
cached on the clean pass, differences decoded, weight gradient formed, Adam applied -- and
reports the peak, for several probe chunk sizes (a chunk is how many perturbed copies of
the sequence run at once: fewer is less memory and more time).

    python src/e26_memory_fair.py --chunk 8
"""
import argparse, gzip, json, os, sys, time
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import torch, torch.nn.functional as F
from e6_pareto import fresh


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--ckpt", default=os.path.expanduser(os.environ.get("PB_CTX_DIR", "assets") + "/ckpt_B_s0"))
    p.add_argument("--data", default=os.path.expanduser(os.environ.get("PB_CTX_DIR", "assets") + "/bundle/train_S.jsonl.gz"))
    p.add_argument("--max-len", type=int, default=1024)
    p.add_argument("--r", type=int, default=32)
    p.add_argument("--chunk", type=int, default=8)
    p.add_argument("--out", default="experiments/e26_memory_fair.jsonl")
    a = p.parse_args()
    import grid_format
    from transformers import AutoTokenizer
    grid_format.patch_gqa()
    dev = "cuda"
    tok = AutoTokenizer.from_pretrained(a.ckpt)
    with gzip.open(a.data, "rt") as fh:
        for line in fh:
            r = json.loads(line)
            inp = tok.encode(grid_format.make_prompt(r["train"], r["test"]["input"]), add_special_tokens=False)
            out = tok.encode(grid_format.grid_to_str(r["test"]["output"]) + grid_format.EOS_TXT, add_special_tokens=False)
            if len(inp) + len(out) <= a.max_len:
                break
    ids = torch.tensor([inp + out], device=dev)
    tgt = torch.tensor([-100] * len(inp) + out, device=dev)
    T = ids.shape[1]
    torch.cuda.empty_cache(); torch.cuda.reset_peak_memory_stats()
    model = fresh(a.ckpt, dev, grid_format)
    t = model.model; L, D = model.config.num_hidden_layers, model.config.hidden_size
    after_model = torch.cuda.memory_allocated() / 1e9
    Ws = [t.layers[b].mlp.down_proj.weight for b in range(L)]
    nprm = sum(w.numel() for w in Ws)
    # optimizer state first and resident throughout, exactly as E6's backprop rows hold it
    state = [(w.detach().float().clone(), torch.zeros_like(w, dtype=torch.float32),
              torch.zeros_like(w, dtype=torch.float32)) for w in Ws]
    after_state = torch.cuda.memory_allocated() / 1e9
    xin = {}
    hooks = [t.layers[b].mlp.down_proj.register_forward_pre_hook(
        lambda mod, args, b=b: xin.__setitem__(b, args[0].detach())) for b in range(L)]
    t0 = time.time()
    with torch.no_grad():
        emb = t.embed_tokens(ids)
        rot = t.rotary_emb(emb, position_ids=torch.arange(T, device=dev)[None])
        h = emb; sites = {}
        for i, lyr in enumerate(t.layers):
            o = lyr(h, position_embeddings=rot, attention_mask=None)
            h = o[0] if isinstance(o, tuple) else o
            sites[i] = h.detach()
        for hk in hooks:
            hk.remove()
        Wh = model.lm_head.weight.float()
        keep = (tgt[1:] != -100)
        for b in range(L):
            hb = sites[b][0].float()
            V = torch.linalg.qr(torch.randn(D, a.r, device=dev))[0].T.contiguous()   # stands in for a tracked basis
            s = 0.1 * float(hb.pow(2).mean().sqrt())
            d = torch.zeros(a.r, T - 1, device=dev)
            for i0 in range(0, a.r, a.chunk):
                rr = V[i0:i0 + a.chunk]
                ls = []
                for sign in (1.0, -1.0):
                    hp = (hb[None] + sign * rr[:, None, :] * s).to(torch.bfloat16)
                    rc = t.rotary_emb(hp, position_ids=torch.arange(T, device=dev)[None].expand(hp.shape[0], -1))
                    x = hp
                    for lyr in t.layers[b + 1:]:
                        o = lyr(x, position_embeddings=rc, attention_mask=None)
                        x = o[0] if isinstance(o, tuple) else o
                    lg = t.norm(x).float() @ Wh.T
                    ls.append(F.cross_entropy(lg[:, :-1].reshape(-1, lg.shape[-1]),
                                              tgt[1:].repeat(hp.shape[0]), reduction="none",
                                              ignore_index=-100).view(hp.shape[0], T - 1))
                    del hp, rc, x, lg
                d[i0:i0 + len(rr)] = (ls[0] - ls[1]) / (2 * s)
                del ls
            g = (d.T @ V)[keep]                              # own-position credit, credited rows
            gw = g.T @ xin[b][0][:-1][keep].float()          # the weight gradient
            m_, mom, vel = state[b]
            mom.mul_(0.9).add_(gw, alpha=0.1); vel.mul_(0.95).addcmul_(gw, gw, value=0.05)
            m_.addcdiv_(mom, vel.sqrt().add_(1e-8), value=-2e-5)
            Ws[b].data.copy_(m_.to(Ws[b].dtype))
            del V, d, g, gw
    torch.cuda.synchronize()
    row = {"config": "fwd-all-dp-fair", "r": a.r, "chunk": a.chunk, "tokens": T,
           "model_gb": round(after_model, 3), "state_gb": round(after_state - after_model, 3),
           "peak_vram_gb": round(torch.cuda.max_memory_allocated() / 1e9, 3),
           "sec_per_step": round(time.time() - t0, 2)}
    with open(a.out, "a") as fh:
        fh.write(json.dumps(row) + "\n")
    print(row)


if __name__ == "__main__":
    main()
