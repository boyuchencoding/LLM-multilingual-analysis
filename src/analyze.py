"""Analyses on the generation files.

  RQ3  where in the trace off-language steps appear (by role, key step,
       relative position), and accuracy with vs. without them
  RQ4  predict a question's off-language rate from question features
  RQ5  forced-language counterfactual vs. the unconstrained trace

"Off-language" is defined relative to the expected reasoning language of
each condition: the question language with no instruction, the instructed
language otherwise, and the prefill language when a prefill is used. So for
a Chinese question with no instruction it means a switch to English, and
under "reason in English" it means slipping back into Chinese.

Usage (after src.generate has written results/*_*.jsonl):
    python -m src.analyze results --out results/analysis
Every figure has a CSV table with the same numbers next to it.
"""
import argparse
import glob
import json
import math
import os
import re

import numpy as np
import pandas as pd

from .answer import extract_answer, is_correct, split_think
from .langid import count_units, label_from_counts, segment
from .steps import step_roles

OTHER = {"zh": "en", "en": "zh"}
BASE = ("zh", "none", "none")
COMPARISONS = [  # (name, condition) compared against BASE, in plot order
    ("instruct zh", ("zh", "zh", "none")),
    ("prefill zh", ("zh", "none", "zh")),
    ("instruct en", ("zh", "en", "none")),
]
# Fixed categorical order (validated palette); color follows the model.
MODEL_ORDER = ["Qwen2.5-7B-Instruct", "Llama-3.1-8B-Instruct", "Qwen3-8B",
               "DeepSeek-R1-Distill-Qwen-7B"]
COLORS = ["#257de0", "#f47230", "#00b894", "#f2a600"]
INK, INK2, GRID, AXIS = "#191919", "#666666", "#e7e7e7", "#c2c2c2"


def cond_name(c):
    lang, mode, prefill = c
    return f"{lang}/{mode}/{prefill}"


def expected_lang(lang, mode, prefill):
    if prefill and prefill != "none":
        return prefill
    return mode if mode in ("zh", "en") else lang


# ---------------------------------------------------------------- loading

def record_key(rec):
    """(model short name, condition name) of a generation record."""
    prefill = rec.get("prefill") or "none"
    cond = cond_name((rec["lang"], rec["mode"], prefill))
    instr_pos = rec.get("instr_pos") or "after"
    if instr_pos != "after":  # instruction-position experiment
        cond += f"+{instr_pos}"
    return rec["model"].split("/")[-1], cond


def parse_record(rec):
    """Return (generation row, list of step rows) for one generation."""
    trace, final = split_think(rec["output"])
    steps = segment(trace)
    roles, key_idx = step_roles(steps, rec["gold"])
    prefill = rec.get("prefill") or "none"
    exp = expected_lang(rec["lang"], rec["mode"], prefill)
    other = OTHER[exp]
    model, cond = record_key(rec)
    n = len(steps)
    han = latin = 0
    step_rows = []
    first_off = None
    for i, (s, role) in enumerate(zip(steps, roles)):
        h, l = count_units(s)
        han += h
        latin += l
        lab = label_from_counts(h, l)
        off = lab == other
        if off and first_off is None:
            first_off = i
        step_rows.append({
            "model": model, "cond": cond, "qid": rec["qid"], "sample": rec["sample"],
            "idx": i, "rel_pos": (i + 0.5) / n, "label": lab, "role": role,
            "is_key": i == key_idx, "off": off, "mixed": lab == "mixed",
        })
    total = han + latin
    off_units = latin if exp == "zh" else han
    pred = extract_answer(final)
    # How the trace leaves the expected language: from its first labeled step
    # (the language was chosen at the start) or only later (a mid-trace switch).
    labeled = [r["label"] for r in step_rows if r["label"] != "none"]
    if first_off is None:
        switch_type = "none"
    elif labeled and labeled[0] == other:
        switch_type = "from_start"
    else:
        switch_type = "mid_trace"
    # Reasoning models: language of the answer after </think>, to see whether
    # the instruction was applied to the answer but not to the thinking.
    has_think = "</think>" in rec["output"]
    final_label = label_from_counts(*count_units(final)) if has_think else None
    gen = {
        "model": model, "lang": rec["lang"], "mode": rec["mode"], "prefill": prefill,
        "cond": cond, "qid": rec["qid"], "sample": rec["sample"],
        "gold": rec["gold"], "pred": pred, "correct": is_correct(pred, rec["gold"]),
        "expected": exp, "n_steps": n, "n_chars": len(trace),
        "off_share": off_units / total if total else np.nan,
        "zh_share": han / total if total else np.nan,
        "has_off": first_off is not None,
        "has_mixed": any(r["mixed"] for r in step_rows),
        "first_off_rel": (first_off + 0.5) / n if first_off is not None else np.nan,
        "has_key": key_idx is not None,
        "switch_type": switch_type,
        "final_label": final_label,
        "final_off": (final_label == other) if has_think else np.nan,
    }
    for r in step_rows:
        r["correct"] = gen["correct"]
    return gen, step_rows


def load(results_dir):
    gens, steps = [], []
    # Generation files contain "_"; records.jsonl and summaries do not match.
    paths = sorted(glob.glob(os.path.join(results_dir, "*_*.jsonl")))
    if not paths:
        raise SystemExit(f"no generation files in {results_dir}")
    for p in paths:
        with open(p, encoding="utf-8") as f:
            for line in f:
                if line.strip():
                    g, s = parse_record(json.loads(line))
                    gens.append(g)
                    steps.extend(s)
    gens = pd.DataFrame(gens)
    # Token counts from src.count_tokens, if present. Characters are a biased
    # length measure across languages (Chinese packs more into a character).
    tok_path = os.path.join(results_dir, "token_counts.csv")
    keys = ["model", "cond", "qid", "sample"]
    if os.path.exists(tok_path):
        tok = pd.read_csv(tok_path)[keys + ["n_tokens"]]
        gens = gens.merge(tok, on=keys, how="left")
    else:
        gens["n_tokens"] = np.nan
    return gens, pd.DataFrame(steps)


def length_col(gens):
    """Length measure to use: tokens when every generation has a count."""
    return "n_tokens" if gens["n_tokens"].notna().all() else "n_chars"


def models_in(df):
    present = list(df["model"].unique())
    return [m for m in MODEL_ORDER if m in present] + \
           sorted(m for m in present if m not in MODEL_ORDER)


def color_of(model):
    return COLORS[MODEL_ORDER.index(model)] if model in MODEL_ORDER else INK2


# ---------------------------------------------------------------- RQ3

def rq3(gens, steps):
    s = steps[steps["label"] != "none"].copy()
    keys = ["model", "cond"]
    agg = dict(n_steps=("off", "size"), off_rate=("off", "mean"),
               mixed_rate=("mixed", "mean"))
    by_role = s.groupby(keys + ["role"]).agg(**agg).reset_index()
    by_key = s.groupby(keys + ["is_key"]).agg(**agg).reset_index()
    s["pos_bin"] = np.minimum((s["rel_pos"] * 10).astype(int), 9)
    by_pos = s.groupby(keys + ["pos_bin"]).agg(**agg).reset_index()
    by_pos["pos_mid"] = (by_pos["pos_bin"] + 0.5) / 10
    acc = (gens.groupby(keys + ["has_off"])
           .agg(n=("correct", "size"), acc=("correct", "mean")).reset_index())
    first = (gens[gens["has_off"]].groupby(keys)["first_off_rel"]
             .describe()[["count", "mean", "25%", "50%", "75%"]].reset_index())
    return {"rq3_by_role": by_role, "rq3_by_key_step": by_key,
            "rq3_by_position": by_pos, "rq3_acc_by_off": acc,
            "rq3_acc_within_question": within_question(gens),
            "rq3_switch_types": switch_types(gens),
            "rq3_first_off_position": first}


def switch_types(gens):
    """Per model x condition: how traces leave the expected language.
    from_start: the first labeled step is already off-language (the language
    was chosen at the start, not switched into). mid_trace: starts in the
    expected language and switches later. For reasoning models, final_off is
    the share of answers (after </think>) that are off-language, overall and
    among from_start traces (e.g. thinks in Chinese but answers in English)."""
    rows = []
    for (model, cond), g in gens.groupby(["model", "cond"]):
        fs = g[g["switch_type"] == "from_start"]
        mt = g[g["switch_type"] == "mid_trace"]
        thinking = g["final_off"].notna().any()
        rows.append({
            "model": model, "cond": cond, "n": len(g),
            "frac_off_any": g["has_off"].mean(),
            "frac_from_start": len(fs) / len(g),
            "frac_mid_trace": len(mt) / len(g),
            "off_share_in_from_start": fs["off_share"].mean() if len(fs) else np.nan,
            "median_first_off_rel_mid": mt["first_off_rel"].median() if len(mt) else np.nan,
            "frac_final_off": g["final_off"].astype(float).mean() if thinking else np.nan,
            "frac_final_off_given_from_start":
                fs["final_off"].astype(float).mean() if thinking and len(fs) else np.nan,
        })
    return pd.DataFrame(rows)


def within_question(gens, seed=0, min_questions=5):
    """Accuracy of off-language samples minus on-language samples of the SAME
    question, averaged over questions that have both kinds of sample. This
    controls for question difficulty, which the pooled comparison does not."""
    rng = np.random.default_rng(seed)
    rows = []
    for (model, cond), g in gens.groupby(["model", "cond"]):
        per_q = (g.groupby(["qid", "has_off"])["correct"].mean().unstack())
        if True not in per_q.columns or False not in per_q.columns:
            continue
        both = per_q.dropna()
        if len(both) < min_questions:
            continue
        d = (both[True] - both[False]).values
        delta, lo, hi, p = _paired(d, rng)
        rows.append({"model": model, "cond": cond, "n_questions": len(both),
                     "acc_off": both[True].mean(), "acc_on": both[False].mean(),
                     "delta": delta, "delta_lo": lo, "delta_hi": hi,
                     "wilcoxon_p": p})
    return pd.DataFrame(rows, columns=["model", "cond", "n_questions", "acc_off",
                                       "acc_on", "delta", "delta_lo", "delta_hi",
                                       "wilcoxon_p"])


# ---------------------------------------------------------------- RQ4

NUM = re.compile(r"\d+(?:\.\d+)?")
SENT_END = re.compile(r"[\u3002\uff01\uff1f.!?]")


def question_features(questions):
    """questions: {qid: Chinese question text} -> DataFrame indexed by qid."""
    rows = []
    for qid, q in questions.items():
        nums = [float(x) for x in NUM.findall(q.replace(",", ""))]
        rows.append({
            "qid": qid,
            "q_chars": len(q),
            "q_numbers": len(nums),
            "q_log_max_number": math.log10(1 + max(nums)) if nums else 0.0,
            "q_has_decimal": float(any(not x.is_integer() for x in nums)),
            "q_sentences": max(1, len(SENT_END.findall(q))),
            "q_latin_words": len(re.findall(r"[A-Za-z]{2,}", q)),
        })
    return pd.DataFrame(rows).set_index("qid")


def _cv_scores(X, y_cont, y_bin, seed=0):
    from scipy.stats import spearmanr
    from sklearn.linear_model import LogisticRegression, Ridge
    from sklearn.metrics import r2_score, roc_auc_score
    from sklearn.model_selection import KFold, StratifiedKFold, cross_val_predict
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler

    out = {}
    reg = make_pipeline(StandardScaler(), Ridge(alpha=1.0))
    pred = cross_val_predict(reg, X, y_cont, cv=KFold(5, shuffle=True, random_state=seed))
    out["r2_cv"] = r2_score(y_cont, pred)
    out["spearman_cv"] = spearmanr(y_cont, pred).statistic if np.std(y_cont) > 0 else np.nan
    reg.fit(X, y_cont)
    coefs = dict(zip(X.columns, reg[-1].coef_))

    pos = int(y_bin.sum())
    if min(pos, len(y_bin) - pos) >= 10:
        clf = make_pipeline(StandardScaler(),
                            LogisticRegression(class_weight="balanced", max_iter=1000))
        proba = cross_val_predict(
            clf, X, y_bin, cv=StratifiedKFold(5, shuffle=True, random_state=seed),
            method="predict_proba")[:, 1]
        out["auc_cv"] = roc_auc_score(y_bin, proba)
        out["note"] = ""
    else:
        out["auc_cv"] = np.nan
        out["note"] = f"too few positive/negative questions ({pos}/{len(y_bin) - pos}) for AUC"
    return out, coefs


def instr_position(gens, base="zh/en/none"):
    """Instruction-position experiment: does an extra copy of the language
    instruction reduce slipping back, and more so in long traces? Length bins
    are tertiles of the baseline's trace length, per model, so every variant
    is compared on the same length scale."""
    rows = []
    for model in models_in(gens):
        g = gens[(gens["model"] == model) & gens["cond"].str.startswith(base)]
        g = g[g["cond"].isin([base, base + "+both", base + "+system"])]
        if g["cond"].nunique() < 2 or base not in set(g["cond"]):
            continue
        L = length_col(gens)
        edges = np.quantile(g.loc[g["cond"] == base, L], [1 / 3, 2 / 3])
        g = g.assign(length=np.select(
            [g[L] <= edges[0], g[L] <= edges[1]],
            ["short", "medium"], "long"))
        for cond, gc in g.groupby("cond"):
            row = {"model": model, "cond": cond, "n": len(gc),
                   "acc": gc["correct"].mean(), "off_share": gc["off_share"].mean(),
                   "frac_has_off": gc["has_off"].mean(),
                   "mean_len": gc[L].mean(), "length_unit": L}
            for b in ("short", "medium", "long"):
                gb = gc[gc["length"] == b]
                row[f"frac_has_off_{b}"] = gb["has_off"].mean() if len(gb) else np.nan
                row[f"n_{b}"] = len(gb)
            rows.append(row)
    return pd.DataFrame(rows)


HAZARD_CONDS = ("zh/en/none", "zh/en/none+both", "zh/en/none+system", "en/zh/none")


def _ols_cluster(X, y, groups):
    """OLS with cluster-robust (CR1) standard errors. Returns (beta, se)."""
    XtX_inv = np.linalg.pinv(X.T @ X)
    beta = XtX_inv @ X.T @ y
    u = y - X @ beta
    scores = pd.DataFrame(X * u[:, None]).groupby(np.asarray(groups)).sum().values
    meat = scores.T @ scores
    n, k = X.shape
    G = scores.shape[0]
    c = G / max(G - 1, 1) * (n - 1) / max(n - k, 1)
    V = c * XtX_inv @ meat @ XtX_inv
    return beta, np.sqrt(np.clip(np.diag(V), 0, None))


def hazard(gens, steps, conds=HAZARD_CONDS, min_events=20):
    """Discrete-time hazard of the FIRST off-language step, for traces that
    start in the expected language (traces that are off-language from their
    first step made a choice at the start, not a switch, and are excluded).
    Each labeled step up to and including the first switch is one row; the
    outcome is whether that step is the first switch. Using only steps before
    the switch avoids reverse causation (a switch making the trace longer).

    Linear probability models, standard errors clustered by question:
      A  y ~ position + restate + difficulty
      B  y ~ position + restate, with question fixed effects (within-question:
         compares samples of the same question, so difficulty is held fixed)
    position = log2(1 + step index): a positive coefficient means the risk of
    switching rises the further the model has written (dilution / drift).
    difficulty = 1 - accuracy of the same model on the English question."""
    from scipy.stats import norm
    keys = ["model", "cond", "qid", "sample"]
    rows = []
    s_all = steps[(steps["label"] != "none") & steps["cond"].isin(conds)]
    s_all = s_all.merge(gens[keys + ["switch_type"]], on=keys, how="left")
    s_all = s_all[s_all["switch_type"] != "from_start"]
    first = s_all[s_all["off"]].groupby(keys)["idx"].min().rename("first_off_idx")
    s_all = s_all.merge(first, on=keys, how="left")
    s_all = s_all[s_all["first_off_idx"].isna() | (s_all["idx"] <= s_all["first_off_idx"])]
    diff = (gens[gens["cond"] == "en/none/none"].groupby(["model", "qid"])["correct"]
            .mean().rename("en_acc").reset_index())
    for (model, cond), s in s_all.groupby(["model", "cond"]):
        s = s.merge(diff, on=["model", "qid"], how="left").dropna(subset=["en_acc"])
        y = s["off"].astype(float).values
        n_events = int(y.sum())
        base = {"model": model, "cond": cond, "n_traces": s.groupby(keys).ngroups,
                "n_steps": len(s), "n_events": n_events,
                "mean_hazard": y.mean() if len(y) else np.nan}
        if n_events < min_events:
            rows.append({**base, "spec": "-", "note": f"fewer than {min_events} switches"})
            continue
        pos = np.log2(1 + s["idx"].values.astype(float))
        restate = (s["role"] == "restate").astype(float).values
        difficulty = 1 - s["en_acc"].values
        groups = s["qid"].values
        specs = {
            "A_difficulty": (np.column_stack([np.ones(len(s)), pos, restate, difficulty]),
                             y, ["const", "position", "restate", "difficulty"]),
        }
        # Within-question: demean outcome and regressors by question.
        dm = pd.DataFrame({"y": y, "pos": pos, "restate": restate, "q": groups})
        dm = dm[["y", "pos", "restate"]] - dm.groupby("q")[["y", "pos", "restate"]].transform("mean")
        specs["B_question_FE"] = (dm[["pos", "restate"]].values, dm["y"].values,
                                  ["position", "restate"])
        for spec, (X, yy, names) in specs.items():
            beta, se = _ols_cluster(X, yy, groups)
            row = {**base, "spec": spec, "note": ""}
            for nm, b, e in zip(names, beta, se):
                if nm == "const":
                    continue
                row[f"b_{nm}"] = b
                row[f"se_{nm}"] = e
                row[f"p_{nm}"] = 2 * norm.sf(abs(b / e)) if e > 0 else np.nan
            # Effects relative to the mean per-step hazard, e.g. rel_position =
            # 0.3 means one doubling of the step index raises the risk by ~30%.
            for nm in ("position", "restate"):
                row[f"rel_{nm}"] = row[f"b_{nm}"] / base["mean_hazard"]
            rows.append(row)
    return pd.DataFrame(rows)


RQ4_CONDS = ("zh/en/none", "en/zh/none")


def rq4(gens, questions=None, conds=RQ4_CONDS):
    """Question-level prediction of the off-language rate, per model, for the
    conditions where it varies: slipping back to the question language when
    told to reason in the other one. With no instruction the off-language
    share is ~0 and its small variation comes from Latin tokens copied from
    the question (units, names), so predicting it would be an artifact.
    Baseline for R^2 is the mean predictor (R^2 = 0); for AUC it is 0.5."""
    qfeat = question_features(questions) if questions else None
    rows, coef_rows = [], []
    for model in models_in(gens):
        g_model = gens[gens["model"] == model]
        en = g_model[g_model["cond"] == "en/none/none"].groupby("qid").agg(
            en_acc=("correct", "mean"), en_steps=("n_steps", "mean"))
        for cond in conds:
            g = g_model[g_model["cond"] == cond]
            if g.empty:
                continue
            y = g.groupby("qid").agg(off_share=("off_share", "mean"),
                                     any_off=("has_off", "max"))
            X = en.copy()
            if qfeat is not None:
                X = X.join(qfeat, how="inner")
            data = X.join(y, how="inner").dropna()
            if len(data) < 20 or X.shape[1] == 0:
                rows.append({"model": model, "cond": cond, "n_questions": len(data),
                             "note": "not enough questions or features"})
                continue
            feats = data[X.columns]
            scores, coefs = _cv_scores(feats, data["off_share"].values,
                                       data["any_off"].astype(int).values)
            rows.append({"model": model, "cond": cond, "n_questions": len(data),
                         "mean_off_share": data["off_share"].mean(),
                         "frac_questions_any_off": data["any_off"].mean(), **scores})
            for f, c in coefs.items():
                coef_rows.append({"model": model, "cond": cond, "feature": f,
                                  "std_coef": c})
    return {"rq4_prediction": pd.DataFrame(rows),
            "rq4_coefficients": pd.DataFrame(coef_rows)}


# ---------------------------------------------------------------- RQ5

def _paired(d, rng, n_boot=2000):
    from scipy.stats import wilcoxon
    d = np.asarray(d, dtype=float)
    idx = rng.integers(0, len(d), size=(n_boot, len(d)))
    boots = d[idx].mean(axis=1)
    p = wilcoxon(d).pvalue if np.any(d != 0) else 1.0
    return d.mean(), np.percentile(boots, 2.5), np.percentile(boots, 97.5), p


def rq5(gens, seed=0):
    """Per-question accuracy (mean over samples) of each forced condition minus
    the unconstrained baseline zh/none/none, paired by question.
    CI: bootstrap over questions. p: Wilcoxon signed-rank."""
    rng = np.random.default_rng(seed)
    rows = []
    base_name = cond_name(BASE)
    L = length_col(gens)
    for model in models_in(gens):
        g = gens[gens["model"] == model]
        base = g[g["cond"] == base_name].groupby("qid").agg(
            acc=("correct", "mean"), switched=("has_off", "max"),
            len=(L, "mean"), zh=("zh_share", "mean"))
        if base.empty:
            continue
        for name, c in COMPARISONS:
            alt_g = g[g["cond"] == cond_name(c)]
            if alt_g.empty:
                continue
            alt = alt_g.groupby("qid").agg(acc=("correct", "mean"),
                                          len=(L, "mean"), zh=("zh_share", "mean"))
            j = base.merge(alt, left_index=True, right_index=True, how="inner",
                           suffixes=("_base", "_alt"))
            d = j["acc_alt"] - j["acc_base"]
            delta, lo, hi, p = _paired(d, rng)
            sw = j[j["switched"]]
            rows.append({
                "model": model, "comparison": name, "condition": cond_name(c),
                "n_questions": len(j), "acc_base": j["acc_base"].mean(),
                "acc_alt": j["acc_alt"].mean(), "delta": delta,
                "delta_lo": lo, "delta_hi": hi, "wilcoxon_p": p,
                # Compliance: how much of the forced trace is still off-language.
                "alt_off_share": alt_g["off_share"].mean(),
                "len_base": j["len_base"].mean(), "len_alt": j["len_alt"].mean(),
                "length_unit": L,
                # Did forcing change the reasoning language itself? Then a length
                # change partly reflects the language, not how much was written.
                "lang_changed": abs(j["zh_alt"].mean() - j["zh_base"].mean()) > 0.5,
                "n_switched_questions": len(sw),
                "delta_on_switched": (sw["acc_alt"] - sw["acc_base"]).mean()
                if len(sw) else np.nan,
            })
    return {"rq5_counterfactual": pd.DataFrame(rows)}


def length_vs_accuracy(cf):
    """Across model x condition, does the accuracy change follow the change in
    reasoning length? Sign test on agreement of the two signs (pairs where
    either change is exactly zero are dropped) and Spearman correlation of
    the accuracy change with log2(length ratio). Aggregate-level evidence,
    not a within-question causal estimate."""
    from scipy.stats import binomtest, spearmanr
    if cf.empty:
        return pd.DataFrame()
    d_all = cf.assign(log2_len_ratio=np.log2(cf["len_alt"] / cf["len_base"]))
    subsets = [("all", d_all)]
    if "lang_changed" in d_all:
        # Robustness: drop conditions where the reasoning language changed.
        subsets.append(("same_language", d_all[~d_all["lang_changed"].astype(bool)]))
    rows = []
    for name, d in subsets:
        nz = d[(d["delta"] != 0) & (d["log2_len_ratio"] != 0)]
        agree = int((np.sign(nz["delta"]) == np.sign(nz["log2_len_ratio"])).sum())
        n = len(nz)
        ok = len(d) > 2 and d["log2_len_ratio"].nunique() > 1 and d["delta"].nunique() > 1
        rho = spearmanr(d["log2_len_ratio"], d["delta"]) if ok else None
        rows.append({
            "subset": name, "length_unit": cf["length_unit"].iloc[0]
            if "length_unit" in cf else "", "n_conditions": n, "n_same_sign": agree,
            "sign_test_p": binomtest(agree, n, 0.5).pvalue if n else np.nan,
            "spearman_rho": rho.statistic if rho is not None else np.nan,
            "spearman_p": rho.pvalue if rho is not None else np.nan,
        })
    return pd.DataFrame(rows)


# ---------------------------------------------------------------- figures

def _style(ax):
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(AXIS)
    ax.tick_params(colors=INK2, labelsize=9)
    ax.yaxis.grid(True, color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)


def _legend_below(fig, axes):
    """One legend row under the plot, so it never covers data."""
    for ax in axes:
        handles, labels = ax.get_legend_handles_labels()
        if handles:
            leg = fig.legend(handles, labels, frameon=False, fontsize=9,
                             loc="lower center", ncol=len(labels))
            for t in leg.get_texts():
                t.set_color(INK)
            fig.tight_layout(rect=(0, 0.1, 1, 1))
            return
    fig.tight_layout()


LANG_CONDS = [  # (axis label, condition) for the language-choice figure
    ("Chinese question,\nno instruction", "zh/none/none"),
    ("Chinese question,\nasked to reason in English", "zh/en/none"),
    ("English question,\nasked to reason in Chinese", "en/zh/none"),
]


def fig_off_share(gens, path):
    """Share of traces with at least one off-language step, with value labels,
    so near-zero bars read as zero rather than as missing."""
    import matplotlib.pyplot as plt
    models = models_in(gens)
    tab = gens.groupby(["model", "cond"])["has_off"].mean().unstack()
    fig, ax = plt.subplots(figsize=(7.5, 3.9), dpi=200)
    width = 0.8 / max(len(models), 1)
    for k, m in enumerate(models):
        vals = [100 * tab.loc[m].get(c, np.nan) if m in tab.index else np.nan
                for _, c in LANG_CONDS]
        xs = np.arange(len(LANG_CONDS)) + (k - (len(models) - 1) / 2) * width
        ax.bar(xs, vals, width=width, color=color_of(m), label=m,
               edgecolor="white", linewidth=1.5)
        for x, v in zip(xs, vals):
            if not np.isnan(v):
                ax.text(x, v + 1.5, f"{v:.0f}" if v >= 1 or v == 0 else f"{v:.1f}",
                        ha="center", va="bottom", fontsize=7.5, color=INK)
    ax.set_xticks(np.arange(len(LANG_CONDS)), [n for n, _ in LANG_CONDS], fontsize=8.5)
    ax.set_ylabel("Traces with an off-language step (%)", color=INK2, fontsize=9)
    ax.set_title("Departures from the expected reasoning language",
                 color=INK, fontsize=10, loc="left")
    ax.set_ylim(0, 110)
    _style(ax)
    _legend_below(fig, [ax])
    fig.savefig(path)
    plt.close(fig)


def fig_position(by_pos, path):
    import matplotlib.pyplot as plt
    panels = [("zh/en/none", "Chinese question, asked to reason in English"),
              ("en/zh/none", "English question, asked to reason in Chinese")]
    fig, axes = plt.subplots(1, 2, figsize=(8.5, 3.4), dpi=200, sharey=True)
    for ax, (cond, title) in zip(axes, panels):
        d = by_pos[by_pos["cond"] == cond]
        for m in models_in(d) if not d.empty else []:
            dm = d[d["model"] == m].sort_values("pos_mid")
            ax.plot(dm["pos_mid"], dm["off_rate"], color=color_of(m), linewidth=2,
                    marker="o", markersize=4, label=m)
        ax.set_title(title, color=INK, fontsize=10, loc="left")
        ax.set_xlabel("Relative position in trace", color=INK2, fontsize=9)
        ax.set_xlim(0, 1)
        _style(ax)
    axes[0].set_ylabel("Off-language step rate", color=INK2, fontsize=9)
    _legend_below(fig, axes)
    fig.savefig(path)
    plt.close(fig)


def fig_counterfactual(cf, path):
    import matplotlib.pyplot as plt
    names = [n for n, _ in COMPARISONS]
    models = models_in(cf) if not cf.empty else []
    fig, ax = plt.subplots(figsize=(7.5, 3.8), dpi=200)
    ax.axhline(0, color=AXIS, linewidth=1)
    step = 0.8 / max(len(models), 1)
    for k, m in enumerate(models):
        d = cf[cf["model"] == m].set_index("comparison").reindex(names)
        xs = np.arange(len(names)) + (k - (len(models) - 1) / 2) * step
        err = np.vstack([d["delta"] - d["delta_lo"], d["delta_hi"] - d["delta"]])
        ax.errorbar(xs, d["delta"], yerr=err, fmt="o", color=color_of(m),
                    markersize=5, elinewidth=1.5, capsize=0, label=m)
    ax.set_xticks(np.arange(len(names)), names)
    ax.set_ylabel("Accuracy change vs. no instruction", color=INK2, fontsize=9)
    ax.set_title("Forcing the reasoning language (95% bootstrap CI over questions)",
                 color=INK, fontsize=10, loc="left")
    _style(ax)
    _legend_below(fig, [ax])
    fig.savefig(path)
    plt.close(fig)


MARKERS = {"instruct zh": "o", "prefill zh": "s", "instruct en": "^"}


def fig_length_vs_accuracy(cf, stats, path):
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D
    fig, ax = plt.subplots(figsize=(7.0, 4.8), dpi=200)
    ax.axhline(0, color=AXIS, linewidth=1)
    ax.axvline(0, color=AXIS, linewidth=1)
    if not cf.empty:
        x = np.log2(cf["len_alt"] / cf["len_base"])
        for (_, r), xi in zip(cf.iterrows(), x):
            changed = bool(r.get("lang_changed", False))
            # Hollow marker: the forced condition changed the reasoning language,
            # so its length change is not comparable (excluded from the title test).
            ax.errorbar(xi, r["delta"],
                        yerr=[[r["delta"] - r["delta_lo"]], [r["delta_hi"] - r["delta"]]],
                        fmt=MARKERS.get(r["comparison"], "o"), color=color_of(r["model"]),
                        markersize=7, elinewidth=1.2, capsize=0,
                        markerfacecolor="white" if changed else color_of(r["model"]),
                        markeredgecolor=color_of(r["model"]) if changed else "white",
                        markeredgewidth=1.5 if changed else 1)
    unit = cf["length_unit"].iloc[0].replace("n_", "") if "length_unit" in cf else "length"
    ax.set_xlabel(f"Reasoning length ({unit}) vs. no instruction, log2 ratio",
                  color=INK2, fontsize=9)
    ax.set_ylabel("Accuracy change vs. no instruction", color=INK2, fontsize=9)
    title = "Accuracy follows reasoning length"
    if not stats.empty:
        sub = stats[stats["subset"] == "same_language"] if "subset" in stats else stats
        s = (sub if len(sub) else stats).iloc[0]
        if s["n_conditions"]:
            title += (f"\nsame sign in {int(s['n_same_sign'])}/{int(s['n_conditions'])}"
                      f" same-language conditions (sign test p = {s['sign_test_p']:.2g})")
    ax.set_title(title, color=INK, fontsize=10, loc="left")
    _style(ax)
    ax.xaxis.grid(True, color=GRID, linewidth=0.8)
    models = models_in(cf) if not cf.empty else []
    handles = [Line2D([], [], color=color_of(m), marker="o", linestyle="", markersize=7,
                      label=m) for m in models]
    handles += [Line2D([], [], color=INK2, marker=mk, linestyle="", markersize=7,
                       label=name) for name, mk in MARKERS.items()]
    if not cf.empty and cf.get("lang_changed", pd.Series(dtype=bool)).astype(bool).any():
        handles.append(Line2D([], [], color=INK2, marker="o", linestyle="", markersize=7,
                              markerfacecolor="white", label="language changed"))
    if handles:
        leg = fig.legend(handles=handles, frameon=False, fontsize=8.5,
                         loc="lower center", ncol=4)
        for t in leg.get_texts():
            t.set_color(INK)
        fig.tight_layout(rect=(0, 0.13, 1, 1))
    else:
        fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


# ---------------------------------------------------------------- main

def run(results_dir, out_dir, questions=None):
    import matplotlib
    matplotlib.use("Agg")
    os.makedirs(out_dir, exist_ok=True)
    gens, steps = load(results_dir)
    tables = {}
    tables.update(rq3(gens, steps))
    tables.update(rq4(gens, questions))
    tables.update(rq5(gens))
    tables["rq5_length_vs_accuracy"] = length_vs_accuracy(tables["rq5_counterfactual"])
    tables["instr_position"] = instr_position(gens)
    tables["rq3_hazard"] = hazard(gens, steps)
    for name, df in tables.items():
        df.to_csv(os.path.join(out_dir, f"{name}.csv"), index=False)
    off = (gens.groupby(["model", "cond"])
           .agg(n=("correct", "size"), acc=("correct", "mean"),
                off_share=("off_share", "mean"), frac_has_off=("has_off", "mean"),
                frac_key_found=("has_key", "mean")).reset_index())
    tables["overview"] = off
    off.to_csv(os.path.join(out_dir, "overview.csv"), index=False)
    fig_off_share(gens, os.path.join(out_dir, "fig_off_share.png"))
    fig_position(tables["rq3_by_position"], os.path.join(out_dir, "fig_position.png"))
    fig_counterfactual(tables["rq5_counterfactual"],
                       os.path.join(out_dir, "fig_counterfactual.png"))
    fig_length_vs_accuracy(tables["rq5_counterfactual"], tables["rq5_length_vs_accuracy"],
                           os.path.join(out_dir, "fig_length_vs_accuracy.png"))
    return tables


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("results_dir")
    ap.add_argument("--out", default="results/analysis")
    ap.add_argument("--no-questions", action="store_true",
                    help="skip loading MGSM question text (RQ4 then uses only "
                         "difficulty features)")
    args = ap.parse_args()
    questions = None
    if not args.no_questions:
        from .data import load_mgsm
        questions = {it["qid"]: it["question"] for it in load_mgsm("zh")}
    tables = run(args.results_dir, args.out, questions)
    pd.set_option("display.width", 220)
    pd.set_option("display.max_columns", None)
    for name in ("overview", "rq3_by_role", "rq3_by_key_step", "rq3_acc_by_off",
                 "rq3_acc_within_question", "rq3_switch_types",
                 "rq3_first_off_position", "rq4_prediction", "rq4_coefficients",
                 "rq5_counterfactual", "rq5_length_vs_accuracy", "instr_position",
                 "rq3_hazard"):
        print(f"\n== {name}")
        print(tables[name].round(3).to_string(index=False))
    print(f"\nwrote tables and figures to {args.out}")


if __name__ == "__main__":
    main()
