# Report outline

Working title: **Held by the Question: Reasoning-Language Consistency of LLMs on Chinese Math Problems**

Format assumption: ACL-style short paper (~4-6 pages + appendix). Adjust to the course spec.

Numbers below come from `results/analysis/` (MGSM, 250 questions x 5 samples per condition, T = 0.6).
Length is always measured in tokens of each model's own tokenizer.

---

## Abstract (~150 words)

- Question: when an LLM solves a Chinese math problem, which language does it reason in, can it be steered, and does the reasoning language matter for accuracy?
- Setup: 4 open models (two instruct, two reasoning), MGSM zh with en as control, no instruction / "reason in Chinese" / "reason in English", and a forced-Chinese prefill.
- Findings:
  1. No spontaneous switch to English: with no instruction all models reason in the question's language.
  2. The question language pulls reasoning back, asymmetrically. Told to reason in English on Chinese questions, Llama-3.1 and R1-Distill still reason in Chinese in 98-99% of traces; Qwen3 slips back in 19%.
  3. Slipping back happens early and while restating the problem; within a question its risk grows with how far the model has written, not with problem difficulty. Repeating the instruction does not prevent it.
  4. Forcing the reasoning language changes accuracy through reasoning length rather than language (10/10 same-language conditions, sign test p = 0.002).

## 1. Introduction

- Motivation: a Chinese-only reader cannot verify reasoning that silently changes language; most multilingual CoT work reports only final-answer accuracy.
- Gap: language of the trace, where it changes, whether it can be predicted, and whether forcing it matters (the three questions from the proposal feedback).
- Contributions (bullet list mirroring the four findings).

## 2. Related work (short)

- MGSM and multilingual CoT (Shi et al., 2022).
- Long CoT across languages, native vs. English reasoning (Barua et al., 2025).
- Language consistency of reasoning (Learn Globally, Speak Locally, 2025).
- English-centric internal representations (Wendler et al., 2024; Schut et al., 2025).
- Position: behavioral, Chinese-focused, step-level, with interventions.

## 3. Experimental setup

- **Data**: MGSM (250 human-translated GSM8K problems), zh main, en parallel control.
- **Models**: Qwen2.5-7B-Instruct, Llama-3.1-8B-Instruct, Qwen3-8B (thinking mode), DeepSeek-R1-Distill-Qwen-7B. vLLM, T = 0.6, 5 samples per question.
- **Conditions** (Table 1):
  - Prompt: none / "reason in Chinese" / "reason in English", for zh and en questions.
  - Prefill: response starts with a Chinese opener (inside the think block for reasoning models).
  - Instruction position (zh questions, "reason in English"): extra copy of the language instruction before the question, or in the system prompt.
- **Trace and answer**: for reasoning models the trace is the think block; answers extracted from an explicit answer marker or the last number.
- **Language measurement**: remove numbers, math and LaTeX; count Han characters and Latin words; label each step zh / en / mixed (thresholds 0.9 / 0.1). Validated on a hand-labeled sample (report agreement; TODO).
- **Off-language**: a step not in the condition's expected language (the question language with no instruction, otherwise the instructed or prefilled language).
- **Step roles**: rule-based restate / plan / compute / verify / final; key step = first step that computes the gold answer.
- **Statistics**: per-question paired comparisons, bootstrap CIs over questions, Wilcoxon signed-rank tests; cluster-robust SEs by question.

## 4. Results

### 4.1 Which language do models reason in? (Fig. 1, Table 2)

- No instruction: off-language share <= 0.2% for every model; 0-2 traces out of 1250 contain an English step.
- "Reason in English" on Chinese questions: Qwen2.5 complies (0.2% of traces slip), Qwen3 partly (19.2%), Llama-3.1 (98.0%) and R1 (99.2%) largely ignore it.
- Asymmetry: "reason in Chinese" on English questions is followed by Llama-3.1 (0.5% slip) and Qwen3 (8.5%); R1 slips in 20.6%.
- Reasoning models: the thinking is less steerable than the answer. With the instruction in the system prompt, R1 thinks in Chinese in 99% of traces but answers in English in 37%.

### 4.2 Where does the language change? (Proposal question 1; Fig. 2, Table 3)

- Two patterns: language chosen at the first step vs. a mid-trace switch.
  - R1: chosen at the start (99%).
  - Llama-3.1: 58% start in Chinese, 40% start in English and switch, at a median 19% into the trace.
  - Qwen3: 7% start in Chinese, 12% switch mid-trace (median 25% into the trace).
- By role: restating the problem has the highest slip rate (Qwen3 16% vs. 2.5% for verification steps); the key step is not elevated (8.5%).
- Discrete-time hazard of the first switch (traces starting in the expected language; steps up to the first switch; LPM with question fixed effects):
  - Risk rises with position in the trace (Qwen3 and Llama-3.1, p < 0.001).
  - Restatement steps carry much higher risk (both models, p < 0.001).
  - Difficulty (1 - accuracy on the English question) is not significant once position is controlled (Qwen3 p = 0.65, Llama-3.1 p = 0.18).
  - Report effects as relative risk per doubling of the step index (from `rq3_hazard.csv`).
- Accuracy: within a question, samples that slip are not less accurate than samples that do not (Qwen3: -2.8 pp, 95% CI [-7.0, +1.3]).

### 4.3 Can the switch be predicted from the question? (Proposal question 2; Table 4)

- Question-level prediction of slip rate (question length, number count, magnitude, decimals, sentence count, Latin words, English-version accuracy and steps); 5-fold CV.
- Partial predictability where behavior varies: AUC 0.74 (Qwen3, en question / "reason in Chinese"), 0.58 (Qwen3, zh / "reason in English"), 0.56 (R1, en / zh); R^2 near 0.
- Strongest feature: question length (positive), consistent with 4.2 (longer problems -> longer traces -> more slipping).
- Other models have no variation to predict (always or never slip).

### 4.4 Does forcing the language change accuracy? (Proposal question 3; Figs. 3-4, Table 5)

- Prefill (forced Chinese) lowers accuracy for Llama-3.1 (-5.2 pp, p = 0.009), Qwen3 (-3.0 pp, p = 0.023) and R1 (-2.8 pp, p = 0.014); Qwen2.5 unchanged.
- But all models already reason in Chinese without instruction, so the prefill changes how much is written, not the language: Qwen3 tokens 1721 -> 428, R1 314 -> 130.
- Across model x condition, accuracy change follows reasoning-length change: 10/10 same-language conditions (sign test p = 0.002, Spearman rho = 0.86); 11/12 including the two that change language.
- Llama-3.1 told to reason in English still reasons in Chinese yet gains +5.0 pp with 45% more tokens.

### 4.5 Repeating the instruction (Table 6)

- Extra copy before the question / in the system prompt does not reduce slipping:
  - Qwen3: 19.2% -> 28.7% / 45.9%, higher in every length tertile.
  - R1: unchanged (>99%).
  - Llama-3.1: before-question copy 98.0% -> 89.8% (more traces start in English but still switch early); system prompt 99.8%.
- Accuracy unchanged (within 1.6 pp).
- Together with 4.2: the drift back to the question language is not fixed by making the instruction more salient.

## 5. Discussion

- Picture: the question language is a strong default; instruction-following on reasoning language is weak and asymmetric; deviations drift back with length and when the model re-reads the problem.
- For users: reading reasoning in Chinese is the default for these models; requesting English reasoning is unreliable and not beneficial per se.
- For evaluation: accuracy differences under language interventions should be checked against reasoning length.

## 6. Limitations

- One dataset (MGSM, translated, grade-school level); results may differ on harder or Chinese-native problems.
- 7-8B models only.
- Rule-based language and role labels.
- Hazard and length analyses are observational (within-question, but not randomized).

## Appendix

- Prompts (with English glosses of Chinese strings).
- Full per-condition table (accuracy with Wilson CIs, language shares).
- Language detector validation.
- Example traces: a start-in-Chinese Qwen3 trace, a Llama-3.1 mid-trace switch, an R1 trace with Chinese thinking and an English answer.

---

## Figures and tables

| # | Content | Source |
|---|---|---|
| Fig. 1 | Off-language share by model x condition | `fig_off_share.png` |
| Fig. 2 | Off-language rate by relative position | `fig_position.png` |
| Fig. 3 | Accuracy change under forced conditions | `fig_counterfactual.png` |
| Fig. 4 | Accuracy change vs. reasoning-length change | `fig_length_vs_accuracy.png` |
| Table 1 | Conditions | write by hand |
| Table 2 | Language overview | `overview.csv` |
| Table 3 | Switch types and hazard model | `rq3_switch_types.csv`, `rq3_hazard.csv` |
| Table 4 | Prediction from question features | `rq4_prediction.csv` |
| Table 5 | Counterfactual comparisons | `rq5_counterfactual.csv` |
| Table 6 | Instruction position by length tertile | `instr_position.csv` |

## Remaining work

- Hand-validate the language detector (~100 steps) and the step-role rules (~50 steps).
- Relative-risk column for the hazard model.
- Pick appendix example traces.
