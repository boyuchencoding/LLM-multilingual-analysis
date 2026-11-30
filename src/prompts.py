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


# The language part of the instruction alone, for the extra copy placed by
# the instruction-position experiment.
_STEP = {
    ("zh", "zh"): STEP_ZH,
    ("zh", "en"): STEP_EN,
    ("en", "en"): STEP_EN,
    ("en", "zh"): STEP_EN_FOR_ZH_MODE,
}

# Where the language instruction appears. "after" is the main setting: once,
# after the question. The others ADD a second copy of the language part:
# "both" before the question, "system" in a system prompt. If slipping back
# comes from the instruction being diluted over a long trace, an extra copy
# should reduce it.
POSITIONS = ("after", "both", "system")


def build_user_message(question: str, lang: str, mode: str,
                       position: str = "after") -> str:
    if (lang, mode) not in _INSTR:
        raise ValueError(f"unsupported (lang, mode): {(lang, mode)}")
    msg = f"{question.strip()}\n\n{_INSTR[(lang, mode)]}"
    if position == "both":
        msg = f"{_STEP[(lang, mode)]}\n\n{msg}"
    return msg


def build_messages(question: str, lang: str, mode: str, position: str = "after"):
    if position not in POSITIONS:
        raise ValueError(f"unknown instruction position: {position}")
    if position != "after" and (lang, mode) not in _STEP:
        raise ValueError("instruction position needs a language instruction (mode zh/en)")
    messages = [{"role": "user",
                 "content": build_user_message(question, lang, mode, position)}]
    if position == "system":
        messages.insert(0, {"role": "system", "content": _STEP[(lang, mode)]})
    return messages
