#!/usr/bin/env python3
"""Download the public datasets used by E34 and E36 into data/ and check them.

  data/sst2.jsonl                    SST-2 validation (872 rows), E34
  data/ag_news.jsonl                 900 rows of the AG News test split, E34
  data/sql_create_context_v4.json    b-mc2/sql-create-context, E36

The two classification files are rebuilt from the published splits with the row order in
data/indices/*.json and the same text normalisation as the runs (whitespace collapsed,
truncated to 600 characters), so no dataset text is redistributed here.

    python scripts/fetch_data.py [--out data]
"""
import argparse, hashlib, io, json, os, urllib.request

HF = "https://huggingface.co/datasets"
FILES = {
    "sst2": (f"{HF}/stanfordnlp/sst2/resolve/main/data/validation-00000-of-00001.parquet",
             "fb00fe008f6828f86ba2beda8415a4cf5da0c884f21c5f238c87131b5aa19529", "sentence"),
    "ag_news": (f"{HF}/fancyzhx/ag_news/resolve/main/data/test-00000-of-00001.parquet",
                "71de87ec66bc5737752a2502204dfa6d7fe9856ade3ea444dc6317789a4f13fb", "text"),
}
SQL = (f"{HF}/b-mc2/sql-create-context/resolve/main/sql_create_context_v4.json",
       "280961458ccb74731104ae9af715797a0332327a33a210120a6884085a5c03f0")


def get(url, sha):
    data = urllib.request.urlopen(url).read()
    got = hashlib.sha256(data).hexdigest()
    if got != sha:
        raise SystemExit(f"checksum mismatch for {url}: {got}")
    return data


def norm(s):
    return " ".join(s.split())[:600]


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--out", default=os.environ.get("PB_DATA_DIR", "data"))
    a = p.parse_args()
    import pyarrow.parquet as pq
    here = os.path.dirname(os.path.abspath(__file__))
    idx_dir = os.path.join(here, "..", "data", "indices")
    os.makedirs(a.out, exist_ok=True)
    for name, (url, sha, col) in FILES.items():
        t = pq.ParquetFile(io.BytesIO(get(url, sha))).read().to_pydict()
        idx = json.load(open(os.path.join(idx_dir, f"{name}.json")))
        with open(os.path.join(a.out, f"{name}.jsonl"), "w") as f:
            for i in idx:
                f.write(json.dumps({"text": norm(t[col][i]), "label": t["label"][i]}) + "\n")
        print(f"{name}: {len(idx)} rows")
    open(os.path.join(a.out, "sql_create_context_v4.json"), "wb").write(get(*SQL))
    print("sql_create_context_v4.json: ok")


if __name__ == "__main__":
    main()
