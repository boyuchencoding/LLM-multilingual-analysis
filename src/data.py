"""Load MGSM (Shi et al., 2022) from the Hugging Face hub."""
from datasets import load_dataset


def load_mgsm(lang: str):
    """Return a list of dicts with keys: qid, question, gold (float)."""
    ds = load_dataset("juletxara/mgsm", lang, split="test")
    return [
        {"qid": i, "question": r["question"], "gold": float(r["answer_number"])}
        for i, r in enumerate(ds)
    ]
