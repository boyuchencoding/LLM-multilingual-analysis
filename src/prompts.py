"""Prompt construction for the three prompt modes.

All non-ASCII text is written as Unicode escapes so that the repository
stays ASCII-only. The meaning of each escaped string is given in a comment.
"""

MODES = ("none", "zh", "en")
LANGS = ("zh", "en")

# "On the last line, write 'Answer:' (Chinese) followed by the final number."
FMT_ZH = (
    "\u6700\u540e\u4e00\u884c\u8bf7\u5199"
    "\u201c\u7b54\u6848\uff1a\u201d"
    "\u540e\u63a5\u6700\u7ec8\u7684\u6570\u5b57\u3002"
)
FMT_EN = 'End your response with a final line of the form "Answer: <number>".'

# "Please reason step by step in Chinese."
STEP_ZH = "\u8bf7\u7528\u4e2d\u6587\u9010\u6b65\u63a8\u7406\u3002"
STEP_EN = "Please reason step by step in English."
STEP_EN_FOR_ZH_MODE = "Please reason step by step in Chinese."

# Instruction appended after the question, keyed by (question language, mode).
_INSTR = {
    ("zh", "none"): FMT_ZH,
    ("zh", "zh"): STEP_ZH + FMT_ZH,
    ("zh", "en"): STEP_EN + " " + FMT_EN,
    ("en", "none"): FMT_EN,
    ("en", "en"): STEP_EN + " " + FMT_EN,
    ("en", "zh"): STEP_EN_FOR_ZH_MODE + " " + FMT_EN,
}

# Prefill openers for forcing the language of the first reasoning tokens.
# zh: "First," followed by a full-width comma.
PREFILLS = {
    "zh": "\u9996\u5148\uff0c",
    "en": "First,",
}


def build_user_message(question: str, lang: str, mode: str) -> str:
    if (lang, mode) not in _INSTR:
        raise ValueError(f"unsupported (lang, mode): {(lang, mode)}")
    return f"{question.strip()}\n\n{_INSTR[(lang, mode)]}"


def build_messages(question: str, lang: str, mode: str):
    return [{"role": "user", "content": build_user_message(question, lang, mode)}]
