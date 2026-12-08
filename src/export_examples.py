"""Export candidate example traces for the report appendix.

For each example type, picks the shortest correct traces (with a moderate number
of steps) that show the pattern, and writes them with per-step language and role
labels to <out>/examples.md.

Usage (on the cluster):
    python -m src.export_examples results --out results/examples
"""
import argparse
import glob
import json
import os

from .analyze import parse_record, record_key
from .answer import split_think
from .langid import segment

# (title, model short name, condition, predicate on (generation row, step rows))
SPECS = [
    ("Qwen3 thinks in Chinese from the first step (Chinese question, asked for English)",
     "Qwen3-8B", "zh/en/none",
     lambda g, s: g["switch_type"] == "from_start"),
    ("Llama-3.1 opens in English and switches to Chinese",
     "Llama-3.1-8B-Instruct", "zh/en/none",
     lambda g, s: g["switch_type"] == "mid_trace"),
    ("R1-Distill thinks in Chinese but answers in English (instruction in system prompt)",
     "DeepSeek-R1-Distill-Qwen-7B", "zh/en/none+system",
     lambda g, s: g["switch_type"] == "from_start" and g["final_label"] == "en"),
    ("Qwen3 switches to Chinese while restating the problem",
     "Qwen3-8B", "zh/en/none",
     lambda g, s: g["switch_type"] == "mid_trace" and _first_off_role(s) == "restate"),
]


def _first_off_role(step_rows):
    for r in step_rows:
        if r["off"]:
            return r["role"]
    return None


def collect(results_dir, specs=SPECS, per_spec=2, min_steps=4, max_steps=30):
    wanted = {(m, c) for _, m, c, _ in specs}
    found = {i: [] for i in range(len(specs))}
    for path in sorted(glob.glob(os.path.join(results_dir, "*_*.jsonl"))):
        with open(path, encoding="utf-8") as f:
            first = f.readline()
            if not first.strip():
                continue
            rec0 = json.loads(first)
            if "output" not in rec0 or record_key(rec0) not in wanted:
                continue
            f.seek(0)
            for line in f:
                if not line.strip():
                    continue
                rec = json.loads(line)
                g, s = parse_record(rec)
                if not g["correct"] or not (min_steps <= g["n_steps"] <= max_steps):
                    continue
                for i, (_, m, c, pred) in enumerate(specs):
                    if (g["model"], g["cond"]) == (m, c) and pred(g, s):
                        found[i].append((g["n_chars"], rec, g, s))
    picks = {}
    for i, items in found.items():
        items.sort(key=lambda t: (t[0], t[1]["qid"], t[1]["sample"]))
        picks[i] = items[:per_spec]
    return picks


def render(picks, specs=SPECS, questions=None, max_answer_chars=400):
    out = ["# Example traces (candidates for the appendix)", ""]
    for i, (title, m, c, _) in enumerate(specs):
        out += [f"## {i + 1}. {title}", ""]
        if not picks.get(i):
            out += ["(no matching trace found)", ""]
            continue
        for n_chars, rec, g, s in picks[i]:
            out += [f"### {m} | {c} | qid {rec['qid']} | sample {rec['sample']} | "
                    f"correct {g['correct']} | {g['n_steps']} steps", ""]
            if questions and rec["qid"] in questions:
                out += ["**Question:**", "", questions[rec["qid"]].strip(), ""]
            trace, final = split_think(rec["output"])
            out += ["**Reasoning** (each step: [language | role]):", ""]
            for r, text in zip(s, segment(trace)):
                mark = " <== first off-language step" if r["off"] and \
                    r["idx"] == min(x["idx"] for x in s if x["off"]) else ""
                key = " (key step)" if r["is_key"] else ""
                out.append(f"{r['idx']:>3}. [{r['label']} | {r['role']}{key}] {text}{mark}")
            out.append("")
            if "</think>" in rec["output"]:
                ans = final if len(final) <= max_answer_chars else \
                    final[:max_answer_chars] + " ..."
                out += [f"**Answer** (language: {g['final_label']}):", "", ans, ""]
    return "\n".join(out)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("results_dir")
    ap.add_argument("--out", default="results/examples")
    ap.add_argument("--no-questions", action="store_true")
    args = ap.parse_args()
    questions = None
    if not args.no_questions:
        from .data import load_mgsm
        questions = {it["qid"]: it["question"] for it in load_mgsm("zh")}
    picks = collect(args.results_dir)
    os.makedirs(args.out, exist_ok=True)
    path = os.path.join(args.out, "examples.md")
    with open(path, "w", encoding="utf-8") as f:
        f.write(render(picks, questions=questions))
    for i, (title, *_rest) in enumerate(SPECS):
        print(f"{i + 1}. {title}: {len(picks[i])} picked")
    print(f"wrote {path}")


if __name__ == "__main__":
    main()
