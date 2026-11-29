# Plan: Which Language Do LLMs Think In? (Chinese MGSM)

Boyu Chen · DS-GA 1011 final project. Builds on the proposal and incorporates Shauli's feedback.

## Research questions
- **RQ1 (proposal)** When given a Chinese math problem, what language does the CoT use (zh / en / mixed)? How does it depend on model and prompt (none / "reason in Chinese" / "reason in English")?
- **RQ2 (proposal)** Is reasoning language / switching related to correctness?
- **RQ3 (Shauli 1)** *Where* in a trace does the switch to English happen? Is it at the key or hardest step?
- **RQ4 (Shauli 2)** Can we predict, from the question alone, whether a trace will switch?
- **RQ5 (Shauli 3)** If we force Chinese reasoning (instruction or prefill), how does the counterfactual trace compare with the original?

Note: the proposal's prompt (b) "reason in Chinese" is already a crude version of Shauli 3. Upgrading it to **prefilling** the CoT opening in Chinese is the main new experiment.

## Setup
- **Data:** MGSM zh (250) as the main set, MGSM en as the control. Stretch goal: CMATH (Chinese-native), to check for translation artifacts.
- **Models (7–8B):** Qwen2.5-7B-Instruct, Llama-3.1-8B-Instruct, and one reasoning model (DeepSeek-R1-Distill-Qwen-7B or Qwen3-8B). Use vLLM, greedy decoding for the main runs, plus 5 samples at T=0.6 so that "switch propensity" is a per-question rate rather than a single noisy bit.
- **Prompts:** (a) none, (b) reason in Chinese, (c) reason in English. 3 models × 3 prompts × 250 questions, plus the en control.
- **Answer extraction:** the last number in the output, or an explicit "Answer:" marker (including its Chinese equivalent). Check it by hand on 30 outputs.

## Core tooling (weeks 1–2)
1. `generate.py`: run models via vLLM and save JSONL (question id, model, prompt, full trace, final answer, correct).
2. `langid.py`: strip numbers, equations and LaTeX, then compute the share of Han characters vs. Latin words per **step**. Label each step zh / en / mixed, and each trace zh / en / mixed (e.g. ≥90% = pure, otherwise mixed). Validate by hand on ~100 steps and report agreement. For reasoning models, handle the `<think>` block and the final answer separately.
3. `segment.py`: split traces into steps on newlines or sentence-ending punctuation (including the full-width Chinese marks) or newlines, keeping the step index and relative position.
4. `eval.py`: accuracy with Wilson/bootstrap 95% CIs (n=250 is small, so use paired comparisons: McNemar between prompts).

## Experiments
| Weeks | Work |
|---|---|
| 1–2 | Tooling above; reproduce baseline MGSM accuracy; validate langid |
| 3 | RQ1/RQ2: language share, accuracy by language label, and accuracy conditional on switched vs. unswitched traces (control for difficulty, e.g. compare within question using the en-prompt accuracy) |
| 3–4 | RQ3: tag each step as restate / plan / compute / verify / final. Define the key step operationally (e.g. the step containing the largest numeric intermediate result, or the step where correct and incorrect samples diverge). Report P(en \| step type) and the switch position distribution. |
| 4 | RQ4: per-question switch rate (from the 5 samples) as the target. Features: question length, number of quantities, number magnitude, reasoning-step count from the en reference solution, English loanword/unit presence, en-prompt accuracy as a difficulty proxy. Logistic regression and gradient-boosted trees with grouped CV, plus a probe on the last-token hidden state if time permits. Baseline: predict the majority rate. |
| 4 | RQ5: for each question where the original trace switched, produce (i) instruction-forced zh and (ii) prefill-forced zh (start the CoT with a short Chinese opening phrase meaning "First,"). Verify with langid that the trace stayed Chinese. Paired comparison of original vs. forced: accuracy, length, and where the original would have switched. Include forced-en as the opposite arm. |
| 5 | Manual analysis of 50–100 mixed/switched traces (triggers: math terms, long outputs, equations, verification), then writeup |

## Deliverables
- Figures: language share by model × prompt; accuracy by reasoning-language label; switch-position histogram by step type; predictor ROC/AUC vs. baseline; original vs. forced-zh accuracy.
- A short taxonomy of switch triggers from the manual read, with example snippets (Chinese + English).

## Risks and fallbacks
- Small n → CIs, paired tests, no over-claiming. Sampling 5× per question gives more power.
- Reasoning model too slow → drop it and keep the two instruct models. Note that Shauli's questions 1 and 3 are most interesting on the reasoning model, so prefer a smaller reasoning model over dropping it.
- Prefill unsupported in an API/chat template → build the prompt manually with the model's chat template and append the prefix.
- MGSM translation artifacts → CMATH stretch goal; otherwise state it as a limitation.
- Switch rarely occurs in some models → report it as a finding and shift the weight of RQ3/RQ4 to the models that do switch.

## Repo layout
```
data/  src/{generate,langid,segment,eval,features,predict,intervene}.py
results/  notebooks/  PLAN.md
```
