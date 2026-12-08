"""Tests for step roles, currency handling and the analysis pipeline.
The end-to-end test plants known effects in synthetic data and checks that
the analysis recovers them. Non-ASCII text uses escapes."""
import json
import os

import pandas as pd

from src.analyze import expected_lang, load, rq4, run, within_question
from src.langid import count_units
from src.steps import step_roles

# Chinese steps: "First compute the remaining eggs." / "The remaining eggs are
# 16 - 3 - 4 = 9." / "So she earns 9 * 2 = 18 dollars a day." / "Answer: 18"
ZH_PLAN = "\u5148\u8ba1\u7b97\u5269\u4e0b\u7684\u86cb\u3002"
ZH_COMPUTE = "\u5269\u4e0b\u7684\u86cb\u662f 16 - 3 - 4 = 9 \u9897\u3002"
ZH_KEY = "\u6240\u4ee5\u6bcf\u5929\u8d5a 9 * 2 = 18 \u7f8e\u5143\u3002"
ZH_ANS = "\u7b54\u6848\uff1a"
EN_PLAN = "First we compute the remaining eggs."
EN_COMPUTE = "The remaining eggs are 16 - 3 - 4 = 9 eggs."
EN_KEY = "So she earns 9 * 2 = 18 dollars every day."


def test_step_roles_and_key():
    steps = ["Janet has 16 eggs.", "First we find the rest.", "16 - 3 - 4 = 9.",
             "Wait, let me check that.", "Then 9 * 2 = 18.", "Answer: 18"]
    roles, key = step_roles(steps, 18.0)
    assert roles == ["restate", "plan", "compute", "verify", "compute", "final"]
    assert key == 4


def test_key_requires_exact_gold():
    _, key = step_roles(["9 * 20 = 180."], 18.0)
    assert key is None


def test_currency_dollars_keep_english_words():
    _, latin = count_units("She sells each egg for $2, so she makes $18 a day.")
    assert latin >= 8
    _, latin = count_units("$9 \\times 2 = 18$")
    assert latin == 0


def test_expected_lang():
    assert expected_lang("zh", "none", "none") == "zh"
    assert expected_lang("zh", "en", "none") == "en"
    assert expected_lang("zh", "none", "zh") == "zh"
    assert expected_lang("en", "none", "none") == "en"


def _trace(lang, switch_key=False, slip_last=False, answer=18, think=False):
    if lang == "zh":
        steps = [ZH_PLAN, ZH_COMPUTE, EN_KEY if switch_key else ZH_KEY]
        tail = f"{ZH_ANS}{answer}"
    else:
        steps = [EN_PLAN, EN_COMPUTE, ZH_KEY if slip_last else EN_KEY]
        tail = f"Answer: {answer}"
    body = "\n".join(steps)
    return f"<think>\n{body}\n</think>\n{tail}" if think else f"{body}\n{tail}"


def _write_synthetic(d, n_q=40, n_s=2):
    files = {}
    for model, think in (("org/Qwen2.5-7B-Instruct", False), ("org/Qwen3-8B", True)):
        short = model.split("/")[-1]
        for lang, mode, prefill in (("zh", "none", None), ("zh", "none", "zh"),
                                    ("zh", "zh", None), ("zh", "en", None),
                                    ("en", "none", None)):
            recs = []
            for q in range(n_q):
                for s in range(n_s):
                    switched = q % 4 == 0
                    if (lang, mode, prefill) == ("zh", "none", None):
                        # Planted: switch at the key step on 1/4 of questions,
                        # and those questions are answered wrongly.
                        out = _trace("zh", switch_key=switched,
                                     answer=17 if switched else 18, think=think)
                    elif mode == "en":
                        out = _trace("en", slip_last=q % 5 == 0, think=think)
                    elif lang == "en":
                        out = _trace("en", think=think)
                    else:
                        out = _trace("zh", think=think)
                    recs.append({"qid": q, "lang": lang, "model": model, "mode": mode,
                                 "prefill": prefill, "sample": s, "gold": 18.0,
                                 "output": out})
            name = f"{short}_{lang}_{mode}" + (f"_prefill{prefill}" if prefill else "")
            path = os.path.join(d, f"{name}.jsonl")
            with open(path, "w", encoding="utf-8") as f:
                for r in recs:
                    f.write(json.dumps(r, ensure_ascii=True) + "\n")
            files[name] = path
    # A records file in the same folder must be ignored by the loader.
    with open(os.path.join(d, "records.jsonl"), "w") as f:
        f.write("{}\n")
    return files


def test_pipeline_recovers_planted_effects(tmp_path):
    res = tmp_path / "results"
    res.mkdir()
    _write_synthetic(str(res))
    # Longer questions are the ones that switch (q % 4 == 0).
    questions = {q: ZH_PLAN * (5 if q % 4 == 0 else 1) + f" {q} {q + 2}"
                 for q in range(40)}
    out = tmp_path / "analysis"
    t = run(str(res), str(out), questions)

    for f in ("fig_off_share.png", "fig_position.png", "fig_counterfactual.png",
              "rq3_by_role.csv", "rq4_prediction.csv", "rq5_counterfactual.csv",
              "overview.csv"):
        assert (out / f).exists(), f

    ov = t["overview"].set_index(["model", "cond"])
    assert abs(ov.loc[("Qwen3-8B", "zh/none/none"), "frac_has_off"] - 0.25) < 1e-9
    assert ov.loc[("Qwen3-8B", "zh/none/none"), "frac_key_found"] == 1.0

    # RQ3: switches sit on the key step, and switched traces are wrong.
    k = t["rq3_by_key_step"]
    k = k[(k["model"] == "Qwen3-8B") & (k["cond"] == "zh/none/none")].set_index("is_key")
    assert k.loc[True, "off_rate"] > 0.2 and k.loc[False, "off_rate"] == 0
    a = t["rq3_acc_by_off"]
    a = a[(a["model"] == "Qwen3-8B") & (a["cond"] == "zh/none/none")].set_index("has_off")
    assert a.loc[True, "acc"] == 0 and a.loc[False, "acc"] == 1
    # Slip-back under "reason in English" lands in the last step.
    pos = t["rq3_by_position"]
    pos = pos[(pos["model"] == "Qwen3-8B") & (pos["cond"] == "zh/en/none")]
    assert pos.sort_values("pos_mid")["off_rate"].iloc[-1] > 0

    # RQ4: question length predicts switching almost perfectly.
    gens, _ = load(str(res))
    p = rq4(gens, questions, conds=("zh/none/none",))["rq4_prediction"]
    p = p.set_index(["model", "cond"])
    assert p.loc[("Qwen3-8B", "zh/none/none"), "auc_cv"] > 0.9
    # The default conditions are the slip-back ones.
    assert set(t["rq4_prediction"]["cond"]) <= {"zh/en/none", "en/zh/none"}

    # RQ5: forcing Chinese removes the switches and the errors.
    cf = t["rq5_counterfactual"].set_index(["model", "comparison"])
    row = cf.loc[("Qwen3-8B", "prefill zh")]
    assert abs(row["delta"] - 0.25) < 1e-9 and row["delta_lo"] > 0
    assert row["n_switched_questions"] == 10 and row["delta_on_switched"] == 1.0
    assert row["alt_off_share"] == 0


def test_word_arithmetic_is_compute_and_key():
    # R1-style Chinese: "the remaining eggs are 16 minus 3, equals 9" and
    # "can earn 9 times 2, equals 18 dollars".
    zh = ["\u5269\u4e0b\u7684\u86cb\u662f16\u51cf\u53bb3\u518d\u51cf\u53bb4\uff0c\u7b49\u4e8e9\u9897\u3002",
          "\u53ef\u4ee5\u8d5a9\u4e58\u4ee52\uff0c\u7b49\u4e8e18\u7f8e\u5143\u3002"]
    roles, key = step_roles(zh, 18.0)
    assert roles == ["compute", "compute"] and key == 1
    en = ["She has 16 minus 3 minus 4 eggs left.", "She makes 9 times 2 equals 18 dollars."]
    roles, key = step_roles(en, 18.0)
    assert roles == ["compute", "compute"] and key == 1


def test_within_question_controls_for_difficulty():
    # 20 questions, 4 samples each. Hard questions (qid < 10) switch more and
    # fail more, so the pooled comparison is confounded by difficulty. Within
    # a question, switched samples are always wrong: the effect is -1 there.
    rows = []
    for q in range(20):
        hard = q < 10
        for s in range(4):
            off = s < (3 if hard else 1)
            correct = (not off) and (not hard or s == 3)
            rows.append({"model": "m", "cond": "zh/en/none", "qid": q, "sample": s,
                         "has_off": off, "correct": correct})
    w = within_question(pd.DataFrame(rows)).iloc[0]
    assert w["n_questions"] == 20
    assert abs(w["delta"] + 1.0) < 1e-9 and w["delta_hi"] < 0
    # Questions with only one kind of sample are left out.
    rows = [r for r in rows if not (r["qid"] == 0 and r["has_off"])]
    assert within_question(pd.DataFrame(rows)).iloc[0]["n_questions"] == 19


def test_instr_position_conditions_are_separate(tmp_path):
    import json as _json
    from src.analyze import instr_position, load
    d = tmp_path / "res"
    d.mkdir()
    for pos, slip_every in (("after", 2), ("both", 4)):
        name = "m_zh_en" + ("" if pos == "after" else f"_instr{pos}")
        with open(d / f"{name}.jsonl", "w") as f:
            for q in range(30):
                for s in range(2):
                    out = _trace("en", slip_last=(q % slip_every == 0))
                    f.write(_json.dumps({"qid": q, "lang": "zh", "model": "org/m",
                                         "mode": "en", "prefill": None,
                                         "instr_pos": pos, "sample": s,
                                         "gold": 18.0, "output": out}) + "\n")
    gens, _ = load(str(d))
    assert set(gens["cond"]) == {"zh/en/none", "zh/en/none+both"}
    t = instr_position(gens).set_index("cond")
    assert t.loc["zh/en/none", "frac_has_off"] == 0.5
    assert abs(t.loc["zh/en/none+both", "frac_has_off"] - 8 / 30) < 1e-9


def test_length_vs_accuracy_sign_test():
    from src.analyze import length_vs_accuracy
    cf = pd.DataFrame({
        "delta":    [0.02, -0.03, 0.01, -0.01, 0.0],
        "len_base": [100.0, 100.0, 100.0, 100.0, 100.0],
        "len_alt":  [150.0, 50.0, 120.0, 130.0, 200.0],
        "lang_changed": [False, False, False, True, False],
        "length_unit": ["n_tokens"] * 5,
    })
    t = length_vs_accuracy(cf).set_index("subset")
    # The zero-delta row is dropped; 3 of the remaining 4 agree in sign.
    assert t.loc["all", "n_conditions"] == 4 and t.loc["all", "n_same_sign"] == 3
    assert 0 < t.loc["all", "sign_test_p"] <= 1
    # Dropping the language-changed row leaves 3 agreeing conditions.
    assert t.loc["same_language", "n_conditions"] == 3
    assert t.loc["same_language", "n_same_sign"] == 3


def test_switch_types_and_final_language():
    from src.analyze import parse_record, switch_types
    base = {"qid": 0, "lang": "zh", "model": "org/m", "mode": "en", "prefill": None,
            "sample": 0, "gold": 18.0}
    # Thinks in Chinese from the first step, answers in English.
    from_start = dict(base, output="<think>\n" + "\n".join([ZH_PLAN, ZH_COMPUTE, ZH_KEY])
                      + "\n</think>\nShe earns 18 dollars every day. Answer: 18")
    # Starts in English, switches to Chinese at the last step.
    mid = dict(base, sample=1, output=_trace("en", slip_last=True, think=True))
    ok = dict(base, sample=2, output=_trace("en", think=True))
    gens = pd.DataFrame([parse_record(r)[0] for r in (from_start, mid, ok)])
    assert list(gens["switch_type"]) == ["from_start", "mid_trace", "none"]
    assert gens.loc[0, "final_label"] == "en" and not gens.loc[0, "final_off"]
    t = switch_types(gens).iloc[0]
    assert abs(t["frac_from_start"] - 1 / 3) < 1e-9 and abs(t["frac_mid_trace"] - 1 / 3) < 1e-9
    assert t["frac_final_off_given_from_start"] == 0.0


def _hazard_data(slope, seed=0, n_q=80, n_s=5, n_steps=16):
    """Synthetic steps where the per-step risk of the first switch rises with
    position by `slope` (per doubling of the step index). Question difficulty
    also raises the risk, so only the within-question spec isolates position."""
    import numpy as np
    rng = np.random.default_rng(seed)
    gens, steps = [], []
    for q in range(n_q):
        hard = q % 2 == 0
        for s in range(n_s):
            first = None
            for i in range(n_steps):
                p = 0.01 + (0.03 if hard else 0.0) + slope * np.log2(1 + i)
                if first is None and rng.random() < p:
                    first = i
            for i in range(n_steps):
                off = first is not None and i >= first
                steps.append({"model": "m", "cond": "zh/en/none", "qid": q, "sample": s,
                              "idx": i, "label": "zh" if off else "en",
                              "role": "restate" if i < 2 else "compute", "off": off})
            gens.append({"model": "m", "cond": "zh/en/none", "qid": q, "sample": s,
                         "switch_type": "none" if first is None else
                         ("from_start" if first == 0 else "mid_trace"),
                         "correct": True})
            gens.append({"model": "m", "cond": "en/none/none", "qid": q, "sample": s,
                         "switch_type": "none", "correct": not hard or s < 2})
    return pd.DataFrame(gens), pd.DataFrame(steps)


def test_hazard_recovers_position_effect_within_question():
    from src.analyze import hazard
    gens, steps = _hazard_data(slope=0.02)
    h = hazard(gens, steps, conds=("zh/en/none",)).set_index("spec")
    assert h.loc["B_question_FE", "b_position"] > 0
    assert h.loc["B_question_FE", "p_position"] < 0.01
    # Harder questions (lower English accuracy) switch more.
    assert h.loc["A_difficulty", "b_difficulty"] > 0
    # Traces that are off-language from the first step are not switches.
    assert (h["n_traces"] < 80 * 5).all()


def test_hazard_no_position_effect_when_flat():
    from src.analyze import hazard
    gens, steps = _hazard_data(slope=0.0, seed=1)
    h = hazard(gens, steps, conds=("zh/en/none",)).set_index("spec")
    assert h.loc["B_question_FE", "p_position"] > 0.01 or \
        abs(h.loc["B_question_FE", "b_position"]) < 0.005


def test_count_tokens_and_load_merge(tmp_path, monkeypatch):
    import sys
    import types
    from src import count_tokens
    from src.analyze import length_col, load
    res = tmp_path / "res"
    res.mkdir()
    _write_synthetic(str(res), n_q=4, n_s=1)

    class FakeTok:
        def __call__(self, texts, add_special_tokens=False):
            return {"input_ids": [t.split() for t in texts]}
    fake = types.ModuleType("transformers")
    fake.AutoTokenizer = types.SimpleNamespace(from_pretrained=lambda _id: FakeTok())
    monkeypatch.setitem(sys.modules, "transformers", fake)
    monkeypatch.setattr(sys, "argv", ["count_tokens", str(res)])
    count_tokens.main()
    gens, _ = load(str(res))
    assert gens["n_tokens"].notna().all() and length_col(gens) == "n_tokens"


def test_validate_langid_export_is_blind_and_score_works(tmp_path):
    from src.validate_langid import export, score
    res = tmp_path / "res"
    res.mkdir()
    _write_synthetic(str(res), n_q=10, n_s=1)
    out = tmp_path / "val"
    export(str(res), str(out))
    sample = pd.read_csv(out / "langid_sample.csv", encoding="utf-8-sig")
    key = pd.read_csv(out / "langid_key.csv")
    assert list(sample.columns) == ["step_id", "text", "human_label"]
    assert "auto_label" not in sample.columns and len(sample) == len(key) > 0
    # Human agrees on all but one step; one step left blank is skipped.
    labels = key.set_index("step_id")["auto_label"].to_dict()
    sample["human_label"] = [labels[i][0] for i in sample["step_id"]]  # z / e shortcuts
    flip = sample.index[0]
    sample.loc[flip, "human_label"] = "mixed"
    sample.loc[sample.index[1], "human_label"] = ""
    sample.to_csv(out / "langid_sample.csv", index=False, encoding="utf-8-sig")
    r = score(str(out))
    assert r["n"] == len(sample) - 1
    assert abs(r["agreement"] - (r["n"] - 1) / r["n"]) < 1e-9


def test_export_examples_marks_first_switch(tmp_path):
    from src.export_examples import collect, render
    res = tmp_path / "res"
    res.mkdir()
    _write_synthetic(str(res), n_q=10, n_s=1)
    specs = [("mid-trace switch", "Qwen3-8B", "zh/en/none",
              lambda g, s: g["switch_type"] == "mid_trace"),
             ("never happens", "Qwen3-8B", "zh/en/none", lambda g, s: False)]
    picks = collect(str(res), specs=specs, per_spec=2, min_steps=1)
    assert len(picks[0]) == 2 and picks[1] == []
    text = render(picks, specs=specs, questions={0: "Q0"})
    assert text.count("<== first off-language step") == 2
    assert "(no matching trace found)" in text and "**Question:**" in text
