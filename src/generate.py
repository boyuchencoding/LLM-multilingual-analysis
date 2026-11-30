"""Generate model outputs on MGSM with vLLM and save them as JSONL.

Example (run on the GPU cluster):
    python -m src.generate --model Qwen/Qwen2.5-7B-Instruct --lang zh \
        --mode none --n 5 --temperature 0.6 --out results/qwen25_zh_none.jsonl

Use --prefill zh|en to force the opening tokens of the response, which is
the counterfactual intervention (reasoning forced into a given language).
Use --limit 5 for a quick smoke test.
"""
import argparse
import json
import os

from .data import load_mgsm
from .prompts import MODES, LANGS, POSITIONS, PREFILLS, build_messages


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--lang", choices=LANGS, default="zh")
    ap.add_argument("--mode", choices=MODES, default="none")
    ap.add_argument("--prefill", choices=sorted(PREFILLS), default=None)
    ap.add_argument("--instr-position", choices=POSITIONS, default="after",
                    help="add a second copy of the language instruction before "
                         "the question (both) or in a system prompt (system)")
    ap.add_argument("--n", type=int, default=1, help="samples per question")
    ap.add_argument("--temperature", type=float, default=0.0)
    ap.add_argument("--top-p", type=float, default=1.0)
    ap.add_argument("--max-tokens", type=int, default=4096)
    ap.add_argument("--max-model-len", type=int, default=8192)
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--enable-thinking", action="store_true",
                    help="reasoning model: pass enable_thinking=True to the chat "
                         "template (Qwen3) and put any prefill inside <think>")
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    if args.temperature == 0.0 and args.n > 1:
        ap.error("n > 1 needs temperature > 0")

    from vllm import LLM, SamplingParams  # imported late so tests need no GPU

    items = load_mgsm(args.lang)
    if args.limit:
        items = items[: args.limit]

    llm = LLM(model=args.model, dtype="bfloat16", max_model_len=args.max_model_len)
    tok = llm.get_tokenizer()
    prefix = PREFILLS[args.prefill] if args.prefill else ""

    tmpl_kwargs = {"enable_thinking": True} if args.enable_thinking else {}
    prompts = []
    prefixes = []
    for it in items:
        text = tok.apply_chat_template(
            build_messages(it["question"], args.lang, args.mode, args.instr_position),
            tokenize=False,
            add_generation_prompt=True,
            **tmpl_kwargs,
        )
        p = prefix
        # For reasoning models the prefill must go inside the think block,
        # otherwise it precedes "<think>" and breaks the thinking format.
        # Some templates (e.g. R1-Distill) already open the block themselves.
        if p and args.enable_thinking and not text.rstrip().endswith("<think>"):
            p = "<think>\n" + p
        prompts.append(text + p)
        prefixes.append(p)

    params = SamplingParams(
        temperature=args.temperature,
        top_p=args.top_p,
        max_tokens=args.max_tokens,
        n=args.n,
        seed=args.seed,
    )
    outputs = llm.generate(prompts, params)

    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    with open(args.out, "w", encoding="utf-8") as f:
        for it, p, out in zip(items, prefixes, outputs):
            for k, o in enumerate(out.outputs):
                rec = {
                    "qid": it["qid"],
                    "lang": args.lang,
                    "model": args.model,
                    "mode": args.mode,
                    "prefill": args.prefill,
                    "instr_pos": args.instr_position,
                    "sample": k,
                    "gold": it["gold"],
                    # The prefix is part of the prompt, so re-attach it here.
                    "output": p + o.text,
                }
                f.write(json.dumps(rec, ensure_ascii=True) + "\n")
    print(f"wrote {len(items) * args.n} records to {args.out}")


if __name__ == "__main__":
    main()
