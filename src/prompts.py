"""Prompt construction for the three prompt modes."""

MODES = ("none", "zh", "en")
LANGS = ("zh", "en")

FMT_ZH = "最后一行请写“答案：”后接最终的数字。"
FMT_EN = 'End your response with a final line of the form "Answer: <number>".'

STEP_ZH = "请用中文逐步推理。"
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
PREFILLS = {
    "zh": "首先，",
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
