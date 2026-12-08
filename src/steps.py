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

FINAL = re.compile(r"answer|答案|\\boxed", re.I)
# Re-checking or revisiting earlier work.
VERIFY = re.compile(
    r"\b(?:check|verify|double-check|confirm|wait|hmm)\b"
    r"|检查|验证|确认|核对|等等|不对",
    re.I,
)
# Arithmetic written in words.
OP_WORDS = (r"(?:times|plus|minus|divided\s+by|multiplied\s+by"
            r"|乘以|乘|加上|加|减去|减|除以)")
# "Equals", as a symbol or in words.
EQ_WORDS = r"(?:=|equals?(?:\s+to)?|等于|得到|为)"
COMPUTE = re.compile(
    r"\d\s*(?:[-+*/=x×÷]|\\times|\\div|\\cdot)\s*\\?\$?\d"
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
