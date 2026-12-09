# Which Language Do LLMs Think In?

When a language model solves a math word problem posed in Chinese, does it reason
in Chinese, switch to English, or mix the two? This project studies the reasoning
language of four open 7-8B models (Qwen2.5-7B-Instruct, Llama-3.1-8B-Instruct,
Qwen3-8B, DeepSeek-R1-Distill-Qwen-7B) on MGSM in Chinese, with the English version
as a control:

- which language the models reason in, with and without instructions;
- where in a trace the language changes, and whether it happens at the key step;
- whether a change can be predicted from the question;
- whether forcing the reasoning language (instructions, prefilling, repeated
  instructions) changes accuracy.

The paper is in `report/paper/` (`main.tex`, ACL format).

## Layout
- `src/prompts.py`  prompts for each instruction, prefill openers, instruction placement
- `src/data.py`     MGSM loader
- `src/generate.py` vLLM generation to JSONL (`--prefill`, `--instr-position`)
- `src/answer.py`   think/answer splitting and numeric answer extraction
- `src/langid.py`   Chinese/English step labels and step segmentation
- `src/steps.py`    step roles (restate / plan / compute / verify / final) and key step
- `src/eval.py`     accuracy with Wilson CIs and language shares per condition
- `src/analyze.py`  switch patterns and positions, hazard model, prediction from
  question features, forced-language comparisons, figures (each with a CSV table)
- `src/count_tokens.py`     reasoning length in tokens of each model's tokenizer
- `src/validate_langid.py`  blind hand-validation of the language labels
- `src/export_examples.py`  example traces for the appendix
- `scripts/`        environment setup, Slurm submission, experiment sweeps
- `tests/`          CPU-only unit tests

## Usage
Set up once on a compute node, then activate in every new shell:
```bash
bash scripts/setup_env.sh
source scripts/activate_env.sh
```

Run the experiments and the analysis:
```bash
python -m pytest -q tests                                  # no GPU needed
bash scripts/run_all.sh                                    # main sweep (SMOKE=1 for 5 questions)
SCRIPT=scripts/run_instr_position.sh sbatch scripts/run_all.sbatch   # instruction placement
python -m src.count_tokens results
python -m src.analyze results --out results/analysis
```

## Notes
- Llama-3.1 is a gated model and needs a Hugging Face login.
- For reasoning models the trace is the think block; the answer is the text after it.
- A step is labeled Chinese if at least 90% of its Han characters and Latin words
  (numbers and math removed) are Han, English if at most 10% are, mixed otherwise.
  An *off-language* step is one in the language other than the expected one: the
  question language without an instruction, otherwise the instructed or prefilled one.
