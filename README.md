# Which Language Do LLMs Think In?

Behavioral study of reasoning-language consistency on MGSM (Chinese, with
English as control). See `PLAN.md` for the research questions and timeline.

## Layout
- `src/prompts.py`  prompt modes (none / zh / en) and prefill openers
- `src/data.py`     MGSM loader
- `src/generate.py` vLLM generation to JSONL (supports `--prefill zh|en`)
- `src/answer.py`   think/answer splitting and numeric answer extraction
- `src/langid.py`   Han vs. Latin detection, step segmentation, switch stats
- `src/eval.py`     accuracy with Wilson CIs, language shares, per-step records
- `scripts/run_all.sh` full sweep, then eval
- `tests/`          CPU-only unit tests

The repository is ASCII-only: Chinese strings are written as `\uXXXX` escapes.

## Usage
On the cluster, set up once on a compute node (conda Python is required,
see `scripts/setup_env.sh`), then activate in every new shell:
```bash
bash scripts/setup_env.sh
source scripts/activate_env.sh
```

```bash
pip install -r requirements.txt
python -m pytest -q tests                  # no GPU needed
SMOKE=1 bash scripts/run_all.sh            # 5-question smoke test on the cluster
bash scripts/run_all.sh                    # full sweep
python -m src.eval results/*.jsonl --out results/summary.csv --records results/records.jsonl
```

`results/records.jsonl` has one row per generation with the per-step language
labels (`step_labels`), `has_en_step`, and `first_en_rel`, which feed the
switch-position, switch-prediction and counterfactual analyses.

## Notes
- Gated models (Llama) need `huggingface-cli login` on the cluster.
- Reasoning models: the trace is the text before `</think>`; the final answer
  is the text after it.
- Language labels: share of Han units among Han characters + Latin words, with
  math and numbers removed. zh >= 0.9, en <= 0.1, otherwise mixed.
  Validate on a hand-labeled sample before trusting the numbers.
