#!/usr/bin/env bash
# Instruction-position experiment: Chinese questions, "reason in English",
# with an extra copy of the language instruction before the question (both)
# or in a system prompt (system). The baseline ("after") is the main run's
# results/<model>_zh_en.jsonl.
#
# Usage: bash scripts/run_instr_position.sh
#   MODELS="qwen3"   run only these models (default: qwen3 llama31 r1qwen)
#   SMOKE=1          5 questions, 2 samples, written to results/smoke/
# Existing output files are skipped.
set -euo pipefail

N=${N:-5}
TEMPERATURE=${TEMPERATURE:-0.6}
LIMIT_ARG=""
OUT_DIR=results
if [ "${SMOKE:-0}" = "1" ]; then LIMIT_ARG="--limit 5"; N=2; OUT_DIR=results/smoke; fi

# Same model settings as scripts/run_all.sh. "name|hf_id|extra flags"
ALL_MODELS=(
  "llama31|meta-llama/Llama-3.1-8B-Instruct|"
  "qwen3|Qwen/Qwen3-8B|--enable-thinking --max-tokens 8192 --max-model-len 12288"
  "r1qwen|deepseek-ai/DeepSeek-R1-Distill-Qwen-7B|--enable-thinking --max-tokens 8192 --max-model-len 12288"
)
SELECTED=${MODELS:-"qwen3 llama31 r1qwen"}

mkdir -p "$OUT_DIR"
for spec in "${ALL_MODELS[@]}"; do
  IFS='|' read -r name model extra <<< "$spec"
  case " $SELECTED " in *" $name "*) ;; *) echo "skip model: $name"; continue ;; esac
  for pos in both system; do
    out="$OUT_DIR/${name}_zh_en_instr${pos}.jsonl"
    if [ -s "$out" ]; then echo "skip (exists): $out"; continue; fi
    python -m src.generate --model "$model" --lang zh --mode en \
      --instr-position "$pos" --n "$N" --temperature "$TEMPERATURE" \
      $extra $LIMIT_ARG --out "$out"
  done
done
