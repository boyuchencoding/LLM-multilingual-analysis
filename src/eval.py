"""Score generations and summarize accuracy and reasoning language.

Example:
    python -m src.eval results/*.jsonl --out results/summary.csv
    python -m src.eval results/*.jsonl --records results/records.jsonl

--records writes one row per generation, including per-step language labels.
That file feeds the switch-position, prediction and counterfactual analyses.
"""
import argparse
import json
import math

import pandas as pd

from .answer import extract_answer, is_correct, split_think
from .langid import trace_stats


def wilson(k: int, n: int, z: float = 1.96):
    if n == 0:
        return (float("nan"), float("nan"))
    p = k / n
    d = 1 + z * z / n
    c = p + z * z / (2 * n)
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n))
    return ((c - h) / d, (c + h) / d)


def score_record(rec: dict) -> dict:
    trace, final = split_think(rec["output"])
    pred = extract_answer(final)
    stats = trace_stats(trace)
    row = {k: rec[k] for k in ("qid", "lang", "model", "mode", "prefill", "sample")}
    row["instr_pos"] = rec.get("instr_pos") or "after"
    row.update(
        gold=rec["gold"],
        pred=pred,
        correct=is_correct(pred, rec["gold"]),
        **stats,
    )
    return row


def load_records(paths):
    rows = []
    for p in paths:
        with open(p, encoding="utf-8") as f:
            for line in f:
                if line.strip():
                    rows.append(score_record(json.loads(line)))
    return pd.DataFrame(rows)


def summarize(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    df["prefill"] = df["prefill"].fillna("none")
    out = []
    for key, g in df.groupby(["model", "lang", "mode", "prefill", "instr_pos"]):
        k, n = int(g["correct"].sum()), len(g)
        lo, hi = wilson(k, n)
        row = dict(zip(["model", "lang", "mode", "prefill", "instr_pos"], key))
        row.update(n=n, acc=k / n, acc_lo=lo, acc_hi=hi,
                   zh_share=g["zh_share"].mean(),
                   frac_zh=(g["label"] == "zh").mean(),
                   frac_en=(g["label"] == "en").mean(),
                   frac_mixed=(g["label"] == "mixed").mean(),
                   frac_has_en_step=g["has_en_step"].mean())
        for lab in ("zh", "en", "mixed"):
            sub = g[g["label"] == lab]
            row[f"acc_{lab}"] = sub["correct"].mean() if len(sub) else float("nan")
        out.append(row)
    return pd.DataFrame(out)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("files", nargs="+")
    ap.add_argument("--out", default=None, help="summary CSV path")
    ap.add_argument("--records", default=None, help="per-generation JSONL path")
    args = ap.parse_args()

    df = load_records(args.files)
    summary = summarize(df)
    pd.set_option("display.width", 200)
    pd.set_option("display.max_columns", None)
    print(summary.round(3).to_string(index=False))
    if args.out:
        summary.to_csv(args.out, index=False)
    if args.records:
        df.to_json(args.records, orient="records", lines=True, force_ascii=True)


if __name__ == "__main__":
    main()
