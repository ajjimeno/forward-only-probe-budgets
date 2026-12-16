#!/usr/bin/env python3
"""Record the experimental setup as data, so s.setup is auditable like every result.

The setup section used to assert its numbers. src/claims.py flagged eight of them as
appearing nowhere but the paper -- the parameter count, the fine-tuning recipe, the
sequence and credit statistics -- which is the same gap that let a withdrawn cost figure
survive. This reads them back out of the checkpoint, its training record and the data
bundle, and writes experiments/e0_setup.json for src/audit.py to check the paper against.

    python src/e0_setup.py --out experiments/e0_setup.json
"""
import argparse, gzip, json, os, statistics as st, struct, sys

CKPT = os.path.expanduser(os.environ.get("PB_CTX_DIR", "assets") + "/ckpt_B_s0")
DATA = os.path.expanduser(os.environ.get("PB_CTX_DIR", "assets") + "/bundle/train_S.jsonl.gz")


def tensor_totals(path):
    """Parameter count per tensor kind, read from the safetensors header."""
    with open(path, "rb") as f:
        hdr = json.loads(f.read(struct.unpack("<Q", f.read(8))[0]))
    total, kinds = 0, {}
    for k, v in hdr.items():
        if k == "__metadata__":
            continue
        n = 1
        for d in v["shape"]:
            n *= d
        total += n
        kinds[".".join(k.split(".")[-2:])] = kinds.get(".".join(k.split(".")[-2:]), 0) + n
    return total, kinds


def readout_separate(path):
    """True if lm_head.weight is stored and differs from model.embed_tokens.weight."""
    from safetensors import safe_open
    f = safe_open(path, "pt")
    if "lm_head.weight" not in f.keys():
        return False
    return not bool((f.get_tensor("lm_head.weight") == f.get_tensor("model.embed_tokens.weight")).all())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", default=CKPT)
    ap.add_argument("--data", default=DATA)
    ap.add_argument("--n", type=int, default=200, help="records to measure for the spread")
    ap.add_argument("--out")
    a = ap.parse_args()

    cfg = json.load(open(f"{a.ckpt}/config.json"))
    total, kinds = tensor_totals(f"{a.ckpt}/model.safetensors")
    L, D = cfg["num_hidden_layers"], cfg["hidden_size"]

    sft = json.load(open(f"{a.ckpt}/fam398_sft.json"))
    log = sft.get("log", [])

    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
    from transformers import AutoTokenizer
    import grid_format
    tok = AutoTokenizer.from_pretrained(a.ckpt)
    rows = [json.loads(l) for l in gzip.open(a.data, "rt")]

    def lens(r):
        inp = tok.encode(grid_format.make_prompt(r["train"], r["test"]["input"]),
                         add_special_tokens=False)
        out = tok.encode(grid_format.grid_to_str(r["test"]["output"]) + grid_format.EOS_TXT,
                         add_special_tokens=False)
        return len(inp), len(out)

    p0, c0 = lens(rows[0])
    seq, cred = [], []
    for r in rows[:a.n]:
        i, o = lens(r)
        seq.append(i + o)
        cred.append(o)

    import torch, transformers
    out = {
        "model": {
            "params_total": total,
            "params_by_kind_M": {k: round(v / 1e6, 3) for k, v in kinds.items()},
            "blocks": L, "D": D, "D_ff": cfg["intermediate_size"],
            "heads_q": cfg["num_attention_heads"], "heads_kv": cfg["num_key_value_heads"],
            "head_dim": cfg["head_dim"], "vocab": cfg["vocab_size"],
            "rms_norm_eps": cfg["rms_norm_eps"],
            "rope_theta": cfg["rope_parameters"]["rope_theta"],
            # The config declares the readout tied to the input embedding, but the checkpoint holds two
            # different 264 x 1024 matrices and transformers 5.x loads both untied (it warns), so every
            # experiment ran with a separate readout.  Record what was loaded, not what was declared.
            "tie_declared_in_config": cfg["tie_word_embeddings"],
            "readout_separate_from_embedding": readout_separate(f"{a.ckpt}/model.safetensors"),
            "down_proj_all_M": round(kinds["mlp.down_proj"] / 1e6, 2)
            if "mlp.down_proj" in kinds else round(kinds["down_proj.weight"] / 1e6, 2),
        },
        "finetune": {
            "lr": sft["lr"], "micro": sft["micro"], "accum": sft["accum"],
            "max_length": sft["max_length"], "records": sft["records"],
            "steps": sft["steps"], "tokens": sft["tokens"], "minutes": sft["minutes"],
            "loss_first": log[0]["loss"] if log else None,
            "loss_last": log[-1]["loss"] if log else None,
        },
        "data": {
            "bundle": os.path.basename(a.data), "records_in_bundle": len(rows),
            "first_record": {"demos": len(rows[0]["train"]), "prompt_tokens": p0,
                             "answer_tokens": c0, "sequence": p0 + c0,
                             "query_grid": [len(rows[0]["test"]["input"]),
                                            len(rows[0]["test"]["input"][0])],
                             "answer_grid": [len(rows[0]["test"]["output"]),
                                             len(rows[0]["test"]["output"][0])]},
            "over_n": a.n,
            "seq_min": min(seq), "seq_max": max(seq), "seq_median": int(st.median(seq)),
            "credited_min": min(cred), "credited_max": max(cred),
            "credited_median": int(st.median(cred)),
            "credited_frac_pct": round(100 * st.mean([c / s for c, s in zip(cred, seq)]), 1),
        },
        "env": {"torch": torch.__version__, "transformers": transformers.__version__,
                "python": ".".join(map(str, sys.version_info[:2])),
                "cuda": torch.version.cuda,
                "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
                "vram_gib": round(torch.cuda.get_device_properties(0).total_memory / 2**30, 1)
                if torch.cuda.is_available() else None},
    }
    print(json.dumps(out, indent=1))
    if a.out:
        json.dump(out, open(a.out, "w"), indent=1)
        print(f"\nwrote {a.out}", file=sys.stderr)


if __name__ == "__main__":
    main()
