#!/usr/bin/env bash
# Full sweep: models x prompt modes x question languages (zh main, en control),
# then the forced-language (prefill) counterfactual on Chinese questions.
# Usage: bash scripts/run_all.sh            (SMOKE=1 for a 5-question test)
set -euo pipefail

N=${N:-5}
TEMP=${TEMP:-0.6}
LIMIT_ARG=""
if [ "${SMOKE:-0}" = "1" ]; then LIMIT_ARG="--limit 5"; N=2; fi

# "name|hf_id|extra flags"
MODELS=(
  "qwen25|Qwen/Qwen2.5-7B-Instruct|"
  "llama31|meta-llama/Llama-3.1-8B-Instruct|"
  "qwen3|Qwen/Qwen3-8B|--enable-thinking --max-tokens 8192 --max-model-len 12288"
)

mkdir -p results
for spec in "${MODELS[@]}"; do
  IFS='|' read -r name model extra <<< "$spec"
  for lang in zh en; do
    for mode in none zh en; do
      python -m src.generate --model "$model" --lang "$lang" --mode "$mode" \
        --n "$N" --temperature "$TEMP" $extra $LIMIT_ARG \
        --out "results/${name}_${lang}_${mode}.jsonl"
    done
  done
  # Counterfactual: force the first tokens of the response to be Chinese.
  python -m src.generate --model "$model" --lang zh --mode none --prefill zh \
    --n "$N" --temperature "$TEMP" $extra $LIMIT_ARG \
    --out "results/${name}_zh_none_prefillzh.jsonl"
done

python -m src.eval results/*.jsonl --out results/summary.csv \
  --records results/records.jsonl
