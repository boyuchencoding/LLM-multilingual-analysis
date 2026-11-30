"""Rule-based Chinese/English detection for reasoning traces.

Numbers, LaTeX and math spans are removed first. Han characters and Latin
words (2+ letters) are then counted as comparable units. Single letters are
treated as math variables and ignored. Short unit words such as "kg" will
count as English; this is a known, small bias.
"""
import re

HAN = re.compile(r"[\u4e00-\u9fff]")
LATIN_WORD = re.compile(r"[A-Za-z]{2,}")
MATH_SPANS = re.compile(
    r"\$\$.*?\$\$|\\\(.*?\\\)|\\\[.*?\\\]|\\boxed\{[^}]*\}", re.S
)
# Single-dollar spans are ambiguous: "$9 \times 2$" is LaTeX, but
# "sells for $2, so she makes $18" is currency around English words.
DOLLAR_SPAN = re.compile(r"\$([^$]*)\$")
WORDY = re.compile(r"[A-Za-z]{3,}")
LATEX_CMD = re.compile(r"\\[A-Za-z]+")
# Answer-marker lines (English or Chinese) are format, not reasoning.
ANSWER_LINE = re.compile(r"^\s*(?:answer|\u7b54\u6848)\s*[:\uff1a].*$", re.I | re.M)
# Split on Chinese sentence-final punctuation, or on ASCII punctuation
# followed by whitespace (so decimals like 3.5 are not split).
_SENT_SPLIT = re.compile(r"(?<=[\u3002\uff01\uff1f\uff1b])|(?<=[.!?;])\s+")

ZH_THRESH = 0.9  # share of Han units at or above this -> "zh"
EN_THRESH = 0.1  # at or below this -> "en"; in between -> "mixed"
MIN_UNITS = 2    # fewer content units than this -> "none"


def _dollar(m):
    inner = m.group(1)
    # Keep the text if it contains real words (currency); drop it if it is math.
    return f" {inner} " if WORDY.search(LATEX_CMD.sub(" ", inner)) else " "


def clean(text: str) -> str:
    text = ANSWER_LINE.sub("", text)
    text = MATH_SPANS.sub(" ", text)
    text = DOLLAR_SPAN.sub(_dollar, text)
    return LATEX_CMD.sub(" ", text)


def count_units(text: str):
    t = clean(text)
    return len(HAN.findall(t)), len(LATIN_WORD.findall(t))


def label_from_counts(han: int, latin: int) -> str:
    if han + latin < MIN_UNITS:
        return "none"
    share = han / (han + latin)
    if share >= ZH_THRESH:
        return "zh"
    if share <= EN_THRESH:
        return "en"
    return "mixed"


def segment(trace: str):
    """Split a trace into steps (lines, then sentences). Empty steps dropped."""
    steps = []
    for line in trace.splitlines():
        for part in _SENT_SPLIT.split(line):
            if part and part.strip():
                steps.append(part.strip())
    return steps


def trace_stats(trace: str):
    steps = segment(trace)
    step_info = []
    han_total = latin_total = 0
    for i, s in enumerate(steps):
        h, l = count_units(s)
        han_total += h
        latin_total += l
        step_info.append({"idx": i, "han": h, "latin": l,
                          "label": label_from_counts(h, l)})
    en_idx = [s["idx"] for s in step_info if s["label"] == "en"]
    n = len(steps)
    total = han_total + latin_total
    return {
        "n_steps": n,
        "han": han_total,
        "latin": latin_total,
        "zh_share": han_total / total if total else None,
        "label": label_from_counts(han_total, latin_total),
        "has_en_step": bool(en_idx),
        "first_en_step": en_idx[0] if en_idx else None,
        "first_en_rel": (en_idx[0] / n) if en_idx and n else None,
        "step_labels": [s["label"] for s in step_info],
    }
