"""Heuristic functional roles for reasoning steps (works for zh and en).

Roles, in order of precedence:
  final    states the answer (answer marker or \\boxed)
  verify   checks or revisits earlier work
  compute  contains arithmetic
  restate  before the first computation, mentions numbers from the problem
  plan     before the first computation, no numbers
  other    after the first computation, no arithmetic

The key step is the first step that computes the gold answer ("= <gold>"),
used as an operational stand-in for the decisive step of the solution.
These rules are deliberately simple; validate them on a hand-labeled sample.
"""
import re

FINAL = re.compile(r"answer|\u7b54\u6848|\\boxed", re.I)
# check, verify, double-check, wait, hmm; Chinese: check, verify, confirm,
# cross-check, wait, "that is not right".
VERIFY = re.compile(
    r"\b(?:check|verify|double-check|confirm|wait|hmm)\b"
    r"|\u68c0\u67e5|\u9a8c\u8bc1|\u786e\u8ba4|\u6838\u5bf9|\u7b49\u7b49|\u4e0d\u5bf9",
    re.I,
)
# Arithmetic written in words. English: times, plus, minus, divided by,
# multiplied by. Chinese: multiplied by, times, plus, add, minus, subtract,
# divided by.
OP_WORDS = (r"(?:times|plus|minus|divided\s+by|multiplied\s+by"
            r"|\u4e58\u4ee5|\u4e58|\u52a0\u4e0a|\u52a0|\u51cf\u53bb|\u51cf|\u9664\u4ee5)")
# "Equals" in words. English: equals, equal to. Chinese: equals, obtain, is (as).
EQ_WORDS = r"(?:=|equals?(?:\s+to)?|\u7b49\u4e8e|\u5f97\u5230|\u4e3a)"
COMPUTE = re.compile(
    r"\d\s*(?:[-+*/=x\u00d7\u00f7]|\\times|\\div|\\cdot)\s*\\?\$?\d"
    r"|\d\s*" + OP_WORDS + r"\s*\\?\$?\d"
    r"|" + EQ_WORDS + r"\s*\\?\$?-?\d",
    re.I,
)
DIGIT = re.compile(r"\d")


def _fmt(gold: float) -> str:
    return str(int(gold)) if float(gold).is_integer() else str(gold)


def key_pattern(gold: float):
    g = re.escape(_fmt(gold))
    # "= 18", "= $18", "= 18.0", "equals 18" (en or zh), not "= 180" or "= 18.5"
    return re.compile(EQ_WORDS + r"\s*\\?\$?\s*" + g + r"(?:\.0+)?(?!\d)(?!\.\d)",
                      re.I)


def step_roles(steps, gold):
    """Return (roles, key_idx). key_idx is None if no step computes the gold."""
    key_re = key_pattern(gold)
    roles = []
    seen_compute = False
    key_idx = None
    for i, s in enumerate(steps):
        if FINAL.search(s):
            role = "final"
        elif VERIFY.search(s):
            role = "verify"
        elif COMPUTE.search(s):
            role = "compute"
        elif not seen_compute:
            role = "restate" if DIGIT.search(s) else "plan"
        else:
            role = "other"
        if COMPUTE.search(s):
            seen_compute = True
            if key_idx is None and key_re.search(s.replace(",", "")):
                key_idx = i
        roles.append(role)
    return roles, key_idx
