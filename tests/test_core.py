"""Unit tests that need no GPU or network. Non-ASCII text uses escapes."""
from src.answer import extract_answer, is_correct, split_think
from src.eval import score_record, wilson
from src.langid import label_from_counts, segment, trace_stats
from src.prompts import build_user_message

ZH_STEP = "\u5148\u8ba1\u7b97\u6bcf\u5929\u7684\u6570\u91cf\uff0c\u7136\u540e\u76f8\u52a0\u3002"
EN_STEP = "Then we add the two amounts together."
ANS_ZH = "\u7b54\u6848\uff1a42"


def test_label_thresholds():
    assert label_from_counts(10, 0) == "zh"
    assert label_from_counts(0, 10) == "en"
    assert label_from_counts(5, 5) == "mixed"
    assert label_from_counts(1, 0) == "none"


def test_math_is_ignored():
    stats = trace_stats("$3 \\times 4 = 12$ " + ZH_STEP)
    assert stats["label"] == "zh"
    assert stats["latin"] == 0


def test_switch_detected_with_position():
    trace = ZH_STEP + "\n" + ZH_STEP + "\n" + EN_STEP
    stats = trace_stats(trace)
    assert stats["has_en_step"]
    assert stats["first_en_step"] == stats["n_steps"] - 1
    assert stats["label"] == "mixed" or stats["label"] == "zh"


def test_decimal_not_split():
    assert segment("The price is 3.5 dollars. Next step.") == [
        "The price is 3.5 dollars.",
        "Next step.",
    ]


def test_answer_line_not_counted():
    stats = trace_stats(ZH_STEP + "\nAnswer: 42")
    assert stats["label"] == "zh"


def test_extract_answer_variants():
    assert extract_answer(ANS_ZH) == 42.0
    assert extract_answer("so the Answer: 1,234") == 1234.0
    assert extract_answer("answer is $\\boxed{7}$") == 7.0
    assert extract_answer("we get 5 then 9") == 9.0
    assert extract_answer("no numbers here") is None
    assert is_correct(42.0, 42.0) and not is_correct(None, 1.0)


def test_split_think():
    trace, final = split_think("<think>reasoning</think>\nAnswer: 3")
    assert trace == "reasoning" and final == "Answer: 3"
    trace, final = split_think("plain output")
    assert trace == final == "plain output"


def test_prompt_builds_for_all_combinations():
    for lang in ("zh", "en"):
        for mode in ("none", "zh", "en"):
            assert build_user_message("Q", lang, mode).startswith("Q")


def test_wilson_bounds():
    lo, hi = wilson(50, 100)
    assert 0.39 < lo < 0.41 and 0.59 < hi < 0.61


def test_score_record_end_to_end():
    rec = {"qid": 0, "lang": "zh", "model": "m", "mode": "none", "prefill": None,
           "sample": 0, "gold": 42.0, "output": ZH_STEP + "\n" + ANS_ZH}
    row = score_record(rec)
    assert row["correct"] and row["label"] == "zh"


def test_instruction_positions():
    from src.prompts import STEP_EN, build_messages
    after = build_messages("Q", "zh", "en", "after")
    both = build_messages("Q", "zh", "en", "both")
    system = build_messages("Q", "zh", "en", "system")
    assert len(after) == 1 and after[0]["content"].count(STEP_EN) == 1
    assert both[0]["content"].startswith(STEP_EN)
    assert both[0]["content"].count(STEP_EN) == 2
    assert system[0] == {"role": "system", "content": STEP_EN}
    assert system[1] == after[0]
    import pytest
    with pytest.raises(ValueError):
        build_messages("Q", "zh", "none", "both")
