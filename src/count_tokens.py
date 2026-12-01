"""Count reasoning-trace tokens with each model's own tokenizer.

Characters are a biased length measure across languages: Chinese packs much
more content into a character than English. src.analyze uses these counts
instead of characters when results/token_counts.csv covers every generation.

Run on the cluster after generation (CPU is enough; tokenizers are cached in
HF_HOME from the generation runs):
    python -m src.count_tokens results
"""
import argparse
import glob
import json
import os

import pandas as pd

from .analyze import record_key
from .answer import split_think


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("results_dir")
    ap.add_argument("--out", default=None,
                    help="default: <results_dir>/token_counts.csv")
    args = ap.parse_args()
    from transformers import AutoTokenizer

    out = args.out or os.path.join(args.results_dir, "token_counts.csv")
    tokenizers = {}
    rows = []
    for path in sorted(glob.glob(os.path.join(args.results_dir, "*_*.jsonl"))):
        recs = [json.loads(line) for line in open(path, encoding="utf-8") if line.strip()]
        if not recs or "output" not in recs[0]:
            continue
        hf_id = recs[0]["model"]
        if hf_id not in tokenizers:
            tokenizers[hf_id] = AutoTokenizer.from_pretrained(hf_id)
        tok = tokenizers[hf_id]
        traces = [split_think(r["output"])[0] for r in recs]
        lengths = [len(ids) for ids in tok(traces, add_special_tokens=False)["input_ids"]]
        for r, n in zip(recs, lengths):
            model, cond = record_key(r)
            rows.append({"model": model, "cond": cond, "qid": r["qid"],
                         "sample": r["sample"], "n_tokens": n})
        print(f"{os.path.basename(path)}: {len(recs)} traces")
    pd.DataFrame(rows).to_csv(out, index=False)
    print(f"wrote {len(rows)} counts to {out}")


if __name__ == "__main__":
    main()
