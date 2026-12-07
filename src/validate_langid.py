"""Hand validation of the step-level language labels.

export: sample steps stratified by the automatic label and write
  <out>/langid_sample.csv  step text + an empty human_label column (blind:
                           the automatic label is not shown)
  <out>/langid_key.csv     the automatic labels, kept separate
score:  compare the filled-in human labels with the automatic ones.

Usage:
    python -m src.validate_langid export results --out results/validation
    (fill human_label with zh / en / mixed; z / e / m also work)
    python -m src.validate_langid score results/validation
"""
import argparse
import glob
import json
import os
import random

import pandas as pd

from .answer import split_think
from .langid import count_units, label_from_counts, segment

LABELS = ("zh", "en", "mixed")
DEFAULT_COUNTS = {"zh": 40, "en": 40, "mixed": 20}
SHORT = {"z": "zh", "e": "en", "m": "mixed"}


def sample_steps(results_dir, counts=DEFAULT_COUNTS, seed=0, max_chars=400):
    """Reservoir-sample steps per automatic label across all generation files,
    streaming so memory stays small."""
    rng = random.Random(seed)
    reservoirs = {lab: [] for lab in counts}
    seen = {lab: 0 for lab in counts}
    for path in sorted(glob.glob(os.path.join(results_dir, "*_*.jsonl"))):
        name = os.path.basename(path)[: -len(".jsonl")]
        with open(path, encoding="utf-8") as f:
            for line in f:
                if not line.strip():
                    continue
                rec = json.loads(line)
                if "output" not in rec:
                    continue
                trace, _ = split_think(rec["output"])
                for i, step in enumerate(segment(trace)):
                    lab = label_from_counts(*count_units(step))
                    if lab not in counts or len(step) > max_chars:
                        continue
                    seen[lab] += 1
                    item = {"file": name, "qid": rec["qid"], "sample": rec["sample"],
                            "step_idx": i, "text": step, "auto_label": lab}
                    res = reservoirs[lab]
                    if len(res) < counts[lab]:
                        res.append(item)
                    else:
                        j = rng.randrange(seen[lab])
                        if j < counts[lab]:
                            res[j] = item
    items = [it for lab in counts for it in reservoirs[lab]]
    rng.shuffle(items)  # mix labels so their order gives nothing away
    for k, it in enumerate(items):
        it["step_id"] = k
    return items, seen


def export(results_dir, out_dir, seed=0):
    os.makedirs(out_dir, exist_ok=True)
    items, seen = sample_steps(results_dir, seed=seed)
    df = pd.DataFrame(items)
    sample = df[["step_id", "text"]].assign(human_label="")
    key = df[["step_id", "file", "qid", "sample", "step_idx", "auto_label"]]
    # utf-8-sig so spreadsheet apps show Chinese correctly.
    sample.to_csv(os.path.join(out_dir, "langid_sample.csv"), index=False,
                  encoding="utf-8-sig")
    key.to_csv(os.path.join(out_dir, "langid_key.csv"), index=False)
    print(f"steps seen per automatic label: {seen}")
    print(f"wrote {len(df)} steps to {out_dir}/langid_sample.csv")


def score(out_dir):
    from sklearn.metrics import cohen_kappa_score
    sample = pd.read_csv(os.path.join(out_dir, "langid_sample.csv"), encoding="utf-8-sig",
                         dtype={"human_label": str})
    key = pd.read_csv(os.path.join(out_dir, "langid_key.csv"))
    df = sample.merge(key, on="step_id")
    df["human_label"] = (df["human_label"].fillna("").astype(str).str.strip().str.lower()
                         .replace(SHORT))
    bad = df[~df["human_label"].isin(LABELS)]
    if len(bad):
        print(f"{len(bad)} steps without a valid human label (step_id: "
              f"{', '.join(map(str, bad['step_id'].tolist()[:20]))}); they are skipped")
    df = df[df["human_label"].isin(LABELS)]
    if df.empty:
        raise SystemExit("no labeled steps: is this the labeled file? (human_label is empty)")
    agree = (df["human_label"] == df["auto_label"]).mean()
    kappa = cohen_kappa_score(df["human_label"], df["auto_label"], labels=list(LABELS))
    conf = pd.crosstab(df["auto_label"], df["human_label"], rownames=["automatic"],
                       colnames=["human"]).reindex(index=LABELS, columns=LABELS, fill_value=0)
    per_class = df.groupby("auto_label").apply(
        lambda g: (g["human_label"] == g.name).mean(), include_groups=False
    ).reindex(LABELS)
    print(f"labeled steps: {len(df)}")
    print(f"agreement: {agree:.3f}   Cohen's kappa: {kappa:.3f}")
    print("\nconfusion matrix (rows automatic, columns human):")
    print(conf.to_string())
    print("\nprecision of each automatic label (share the human agrees with):")
    print(per_class.round(3).to_string())
    out = df.assign(agree=df["human_label"] == df["auto_label"])
    out.to_csv(os.path.join(out_dir, "langid_scored.csv"), index=False, encoding="utf-8-sig")
    print(f"\nper-step comparison written to {out_dir}/langid_scored.csv")
    return {"n": len(df), "agreement": agree, "kappa": kappa, "confusion": conf,
            "per_class": per_class}


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    e = sub.add_parser("export")
    e.add_argument("results_dir")
    e.add_argument("--out", default="results/validation")
    e.add_argument("--seed", type=int, default=0)
    s = sub.add_parser("score")
    s.add_argument("out_dir")
    args = ap.parse_args()
    if args.cmd == "export":
        export(args.results_dir, args.out, args.seed)
    else:
        score(args.out_dir)


if __name__ == "__main__":
    main()
