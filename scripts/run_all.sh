#!/usr/bin/env bash
# Full sweep: models x prompt modes x question languages (zh main, en control),
# then the forced-language (prefill) counterfactual on Chinese questions.
#
# Usage: bash scripts/run_all.sh
#   SMOKE=1          5 questions, 2 samples, written to results/smoke/
#   MODELS="qwen25 qwen3"   run only these models (default: all)
# Output files that already exist are skipped, so a failed or partial run
# can be resumed by submitting again. Delete a file to regenerate it.
set -euo pipefail

N=${N:-5}
# Not named TEMP: many systems set TEMP to a temp directory path.
TEMPERATURE=${TEMPERATURE:-0.6}
LIMIT_ARG=""
OUT_DIR=results
if [ "${SMOKE:-0}" = "1" ]; then LIMIT_ARG="--limit 5"; N=2; OUT_DIR=results/smoke; fi

# "name|hf_id|extra flags"
ALL_MODELS=(
  "qwen25|Qwen/Qwen2.5-7B-Instruct|"
  "llama31|meta-llama/Llama-3.1-8B-Instruct|"
  "qwen3|Qwen/Qwen3-8B|--enable-thinking --max-tokens 8192 --max-model-len 12288"
  "r1qwen|deepseek-ai/DeepSeek-R1-Distill-Qwen-7B|--enable-thinking --max-tokens 8192 --max-model-len 12288"
)
SELECTED=${MODELS:-"qwen25 llama31 qwen3 r1qwen"}

run() {  # run <out_file> <generate args...>
  local out=$1; shift
  if [ -s "$out" ]; then
    echo "skip (exists): $out"
    return
  fi
  python -m src.generate "$@" --out "$out"
}

mkdir -p "$OUT_DIR"
for spec in "${ALL_MODELS[@]}"; do
  IFS='|' read -r name model extra <<< "$spec"
  case " $SELECTED " in *" $name "*) ;; *) echo "skip model: $name"; continue ;; esac
  for lang in zh en; do
    for mode in none zh en; do
      run "$OUT_DIR/${name}_${lang}_${mode}.jsonl" \
        --model "$model" --lang "$lang" --mode "$mode" \
        --n "$N" --temperature "$TEMPERATURE" $extra $LIMIT_ARG
    done
  done
  # Counterfactual: force the first tokens of the response to be Chinese.
  run "$OUT_DIR/${name}_zh_none_prefillzh.jsonl" \
    --model "$model" --lang zh --mode none --prefill zh \
    --n "$N" --temperature "$TEMPERATURE" $extra $LIMIT_ARG
done

# Generation files all contain "_"; records.jsonl does not, so it is not re-read.
python -m src.eval "$OUT_DIR"/*_*.jsonl --out "$OUT_DIR/summary.csv" \
  --records "$OUT_DIR/records.jsonl"
