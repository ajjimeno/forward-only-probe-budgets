#!/usr/bin/env python3
"""E11: can the subspace be built from the clean forward pass, with no probes at all?

The paper shows the probe BUDGET can be sized for free, because the predictive residuals
pi_p - e_{y_p} come with the clean forward pass.  It does not ask the stronger question.
At a readout site the per-position gradient is exactly

    g_p = W^T (pi_p - e_{y_p}),            so      G_head = R W,   R = (rows x V) residuals

which means the head-site subspace is computable in CLOSED FORM from a forward pass -- no
probing, no autograd.  Deeper sites are not: G_b = G_head J_b for a Jacobian we do not have.
But if the free head subspace still explains the gradient at depth, the periodic full cycle
that currently dominates the amortised cost (D probes every m steps) disappears entirely,
and the decoder becomes r probes per step forever.

Measured per site, as a fraction of that site's gradient energy captured by:
  oracle   its own top-r subspace, from the autograd gradient      (the ceiling)
  free     the head subspace W^T span(R), from the clean pass only (costs nothing)
  random   a Haar-random r-subspace                                (the floor, ~ r/D)

    python src/e11_free_subspace.py --blocks 27 26 24 20 16 12 8 4 0
"""
import argparse, gzip, json, os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import torch, torch.nn.functional as F


def topV(M, r):
    _, _, Vh = torch.linalg.svd(M, full_matrices=False)
    return Vh[:min(r, Vh.shape[0])].T.contiguous()


def captured(G, V):
    return float((G @ V).pow(2).sum() / G.pow(2).sum())


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--ckpt", default=os.path.expanduser(os.environ.get("PB_CTX_DIR", "assets") + "/ckpt_B_s0"))
    p.add_argument("--data", default=os.path.expanduser(os.environ.get("PB_CTX_DIR", "assets") + "/bundle/train_S.jsonl.gz"))
    p.add_argument("--blocks", type=int, nargs="+",
                   default=[27, 26, 24, 20, 16, 12, 8, 4, 0])
    p.add_argument("--rs", type=int, nargs="+", default=[8, 16, 32, 64])
    p.add_argument("--nrec", type=int, default=6)
    p.add_argument("--max-len", type=int, default=1024)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--out", default="experiments/e11_free_subspace.jsonl")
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
    D, L = model.config.hidden_size, model.config.num_hidden_layers
    W = model.lm_head.weight.float()                    # (V, D)
    t = model.model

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

    # ---- the FREE subspace: residuals from a clean forward pass, no grad, no probes ----
    Rs = []
    with torch.no_grad():
        for i_, o_ in recs:
            ids = torch.tensor([i_ + o_], device=dev)
            tgt = torch.tensor([-100] * len(i_) + o_, device=dev)
            h = t(input_ids=ids).last_hidden_state[0].float()
            logits = h[:-1] @ W.T
            pi = F.softmax(logits, -1)
            y = tgt[1:]
            keep = y != -100
            res = pi[keep].clone()
            res[torch.arange(int(keep.sum()), device=dev), y[keep]] -= 1.0   # pi - e_y
            Rs.append(res)
    R = torch.cat(Rs, 0)                                  # (rows, V)
    G_free = R @ W                                        # exactly G at the head site
    print(f"free residual matrix {tuple(R.shape)} -> head gradient {tuple(G_free.shape)}, "
          f"no probes and no autograd\n")

    # ---- per-site: oracle vs free vs random ----
    fh = open(a.out, "w")
    hdr = "  ".join(f"r={r}".rjust(21) for r in a.rs)
    print(f"{'block':>5s} {'tail':>5s}  {hdr}")
    print(f"{'':>5s} {'':>5s}  " + "  ".join("oracle  free  rand".rjust(21) for _ in a.rs))
    for b in a.blocks:
        Gs = []
        w_ = t.layers[b].mlp.down_proj.weight
        was = w_.requires_grad; w_.requires_grad_(True)
        for i_, o_ in recs:
            ids = torch.tensor([i_ + o_], device=dev)
            tgt = torch.tensor([-100] * len(i_) + o_, device=dev)
            out = model(input_ids=ids, output_hidden_states=True)
            site = out.hidden_states[b + 1]; site.retain_grad()
            loss = F.cross_entropy(out.logits[0][:-1].float(), tgt[1:],
                                   reduction="sum", ignore_index=-100)
            loss.backward()
            keep = tgt[1:] != -100
            Gs.append(site.grad[0][:-1][keep].float().clone())
            model.zero_grad(set_to_none=True); del out, site, loss
            torch.cuda.empty_cache()
        w_.requires_grad_(was)
        G = torch.cat(Gs, 0)
        cells, row = [], {"block": b, "tail": L - b}
        for r in a.rs:
            o_cap = captured(G, topV(G, r))
            f_cap = captured(G, topV(G_free, r))
            Q = torch.linalg.qr(torch.randn(D, r, device=dev))[0]
            r_cap = captured(G, Q)
            row[f"oracle_r{r}"] = round(o_cap, 4)
            row[f"free_r{r}"] = round(f_cap, 4)
            row[f"rand_r{r}"] = round(r_cap, 4)
            cells.append(f"{o_cap:6.3f}{f_cap:6.3f}{r_cap:6.3f}".rjust(21))
        fh.write(json.dumps(row) + "\n"); fh.flush()
        print(f"{b:5d} {L-b:5d}  " + "  ".join(cells))
        del G, Gs; torch.cuda.empty_cache()
    fh.close()
    print(f"\nwrote {a.out}")
    print("free == oracle at the head is a identity check, not a result;")
    print("what matters is how far down the network `free` stays above `rand`.")


if __name__ == "__main__":
    main()
