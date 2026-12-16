#!/usr/bin/env python3
"""How many probe directions does each site actually need, and what does that save?

A full cycle at the output of block b costs D=1024 paired re-runs of the (L-b-1) blocks above
it plus the head.  If the pooled per-token gradient at that site has r_q directions holding
q of the energy, a decoder that probes only those needs r_q re-runs instead of D.  This
reports r_q per block together with the resulting cost, so the saving can be weighed against
the fact that deep sites are both the most expensive AND the least compressible.
"""
import argparse, gzip, json, os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import torch, torch.nn.functional as F


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--ckpt", default=os.path.expanduser(os.environ.get("PB_CTX_DIR", "assets") + "/ckpt_B_s0"))
    p.add_argument("--data", default=os.path.expanduser(os.environ.get("PB_CTX_DIR", "assets") + "/bundle/train_S.jsonl.gz"))
    p.add_argument("--blocks", type=int, nargs="+", default=[27, 26, 24, 20, 16, 12, 8, 4, 0])
    p.add_argument("--nrec", type=int, default=6)
    p.add_argument("--qs", type=float, nargs="+", default=[0.90, 0.95, 0.99, 0.999])
    # Without this the sweep printed to stdout only, which is how the 28-block curve in
    # fig/budget_depth.pdf came to be hardcoded in src/make_figures.py and to disagree
    # with tab:probebudget. Every point the figure draws should come from a log.
    p.add_argument("--out", help="append one JSON row per site")
    a = p.parse_args()

    import grid_format
    from transformers import AutoModelForCausalLM, AutoTokenizer
    grid_format.patch_gqa()
    dev = "cuda"
    tok = AutoTokenizer.from_pretrained(a.ckpt)
    model = AutoModelForCausalLM.from_pretrained(a.ckpt, dtype=torch.bfloat16,
                                                 attn_implementation=grid_format.attn_impl(dev)).to(dev)
    model.eval(); model.config.use_cache = False
    t, W = model.model, model.lm_head.weight.float()
    D, L = model.config.hidden_size, model.config.num_hidden_layers

    recs = []
    with gzip.open(a.data, "rt") as fh:
        for i, line in enumerate(fh):
            if i >= a.nrec: break
            rec = json.loads(line)
            inp = tok.encode(grid_format.make_prompt(rec["train"], rec["test"]["input"]), add_special_tokens=False)
            out = tok.encode(grid_format.grid_to_str(rec["test"]["output"]) + grid_format.EOS_TXT, add_special_tokens=False)
            recs.append((torch.tensor([inp + out], device=dev),
                         torch.tensor([-100] * len(inp) + out, device=dev)))

    hdr = "  ".join(f"r@{q:.1%}".rjust(8) for q in a.qs)
    print(f"D = {D}, {L} blocks, {len(recs)} records\n")
    print(f"{'block':>5s} {'tail':>5s} {hdr}  {'full cost':>10s} {'r95 cost':>9s} {'save':>6s}")
    rows = []
    for b in a.blocks:
        try:
            Gs = []
            for ids, tgt in recs:
                T = ids.shape[1]
                with torch.no_grad():
                    h = t.embed_tokens(ids)
                    rot = t.rotary_emb(h, position_ids=torch.arange(T, device=dev)[None])
                    for lyr in t.layers[:b + 1]:
                        o = lyr(h, position_embeddings=rot, attention_mask=None)
                        h = o[0] if isinstance(o, tuple) else o
                with torch.enable_grad():
                    hb = h.detach().requires_grad_(True); x = hb
                    for lyr in t.layers[b + 1:]:
                        o = lyr(x, position_embeddings=rot, attention_mask=None)
                        x = o[0] if isinstance(o, tuple) else o
                    lg = t.norm(x)[0].float() @ W.T
                    loss = F.cross_entropy(lg[:-1], tgt[1:], reduction="sum", ignore_index=-100)
                    loss.backward()
                G = hb.grad[0].float()
                keep = (tgt[1:] != -100)
                Gs.append(G[:-1][keep].clone())
                del hb, x, lg, loss; torch.cuda.empty_cache()
            Gcat = torch.cat(Gs, 0)
            sv = torch.linalg.svdvals(Gcat).double()
            cum = torch.cumsum(sv.pow(2), 0) / sv.pow(2).sum()
            rq = [int((cum < q).sum().item()) + 1 for q in a.qs]
            tail = L - b                      # blocks re-run per probe (incl. the site's own tail)
            full, cheap = D * tail, rq[1] * tail
            rows.append((b, tail, rq, full, cheap))
            if a.out:
                with open(a.out, "a") as fh:
                    fh.write(json.dumps({
                        "part": "budget_depth", "model": "arc441M", "D": D, "L": L,
                        "block": b, "rel": round((b + 1) / L, 4), "tail": tail,
                        "nrec": len(recs), "rows": int(Gcat.shape[0]),
                        **{f"r{int(q*1000)}": v for q, v in zip(a.qs, rq)},
                        "full_cost": full, "r95_cost": cheap}) + "\n")
            print(f"{b:5d} {tail:5d} " + "  ".join(f"{v:8d}" for v in rq) +
                  f"  {full:10d} {cheap:9d} {full/max(cheap,1):5.1f}x")
            del Gs, Gcat; torch.cuda.empty_cache()
        except torch.cuda.OutOfMemoryError:
            torch.cuda.empty_cache(); print(f"{b:5d}  OOM - skipped")

    if rows:
        tf = sum(r[3] for r in rows); tc = sum(r[4] for r in rows)
        print(f"\nsummed over the {len(rows)} sampled sites: full {tf}, r95 {tc}  ->  {tf/tc:.1f}x")
        print("(block-unit cost: one paired re-run of `tail` blocks; the sampled sites are not all 28)")


if __name__ == "__main__":
    main()
