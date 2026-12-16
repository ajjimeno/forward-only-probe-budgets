#!/usr/bin/env python3
"""E36c, data: tokenised prompt/answer records for the trainer (`--records-jsonl`, `--heldout-jsonl`).

Training records are the first --n-train examples of the e36a training split (the fine-tune saw
them, as the ARC runs train on the fine-tune's own data); held-out records are the e36a test
split, which neither the fine-tune nor the runs ever see.  Same prompt format and tokeniser as
e36a, so the credited positions are the SQL tokens and the end-of-text token.

    python src/e36c_prepare.py
"""
import argparse, json, os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from e36a_sql_finetune import split, encode


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--model", default="HuggingFaceTB/SmolLM2-1.7B")
    p.add_argument("--data", default=os.path.expanduser(os.environ.get("PB_DATA_DIR", "data") + "/data/sql_create_context_v4.json"))
    p.add_argument("--n-train", type=int, default=4000)
    p.add_argument("--out", default=os.path.expanduser(os.environ.get("PB_DATA_DIR", "data") + "/data"))
    a = p.parse_args()
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(a.model)
    tr, _, te = split(a.data, 20000, 500, 1000, 0)
    for name, exs in (("e36_train", tr[:a.n_train]), ("e36_heldout", te)):
        recs = encode(tok, exs, 320)
        with open(f"{a.out}/{name}.jsonl", "w") as fh:
            for pi, ai in recs:
                fh.write(json.dumps({"prompt": pi, "answer": ai}) + "\n")
        print(f"{name}: {len(recs)} records, {sum(len(p_) + len(a_) for p_, a_ in recs)} tokens, "
              f"{sum(len(a_) for _, a_ in recs)} credited", flush=True)


if __name__ == "__main__":
    main()
