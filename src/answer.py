"""Split reasoning traces from final answers and extract numeric answers."""
import re

# English "answer" and Chinese "answer" (U+7B54 U+6848), with an optional
# copula and either ASCII or full-width colon.
_MARKER = re.compile(
    r"(?:answer|\u7b54\u6848)\s*(?:is|\u662f)?\s*[:\uff1a]?\s*"
    r"[\$\\\s]*(?:boxed\{)?\s*(-?[\d,]*\.?\d+)",
    re.IGNORECASE,
)
_NUMBER = re.compile(r"-?\d[\d,]*\.?\d*|-?\.\d+")


def split_think(text: str):
    """Return (trace, final). For reasoning models the trace is the
    text before the closing think tag; otherwise it is the full output."""
    if "</think>" in text:
        trace, final = text.split("</think>", 1)
        return trace.replace("<think>", "").strip(), final.strip()
    return text.strip(), text.strip()


def _to_float(s: str):
    try:
        return float(s.replace(",", "").rstrip("."))
    except ValueError:
        return None


def extract_answer(final: str):
    """Prefer the last explicit answer marker; fall back to the last number."""
    matches = _MARKER.findall(final)
    if matches:
        return _to_float(matches[-1])
    nums = _NUMBER.findall(final)
    return _to_float(nums[-1]) if nums else None


def is_correct(pred, gold, tol=1e-4):
    return pred is not None and abs(pred - gold) <= tol
