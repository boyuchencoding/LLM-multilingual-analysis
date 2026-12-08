# Held by the Question: Reasoning-Language Consistency of LLMs on Chinese Math Problems

Boyu Chen, DS-GA 1011

## Abstract

When a language model solves a math problem posed in Chinese, does it reason in Chinese,
switch to English, or mix the two, and does the language of its reasoning matter for the
answer? We study four open 7-8B models, two instruction-tuned and two reasoning models,
on the Chinese and English versions of MGSM, with and without instructions about the
reasoning language and with a forced Chinese opening. Without instructions, no model
switches to English: the question language sets the reasoning language. Asked to reason
in English on Chinese questions, two of the four models keep reasoning in Chinese in
almost every trace, although they follow the opposite request. Where departures from the
instructed language occur, they happen early and while restating the problem, and their
risk grows with the length of the reasoning rather than with problem difficulty;
repeating the instruction does not reduce them. Forcing the reasoning language changes
accuracy mainly through how much the model writes: across conditions, accuracy moves
with reasoning length (10 of 10 same-language conditions). For these models, the
language of reasoning is held by the question and has little effect of its own on
correctness.

## 1 Introduction

Multilingual evaluations of chain-of-thought reasoning usually report final-answer
accuracy. Accuracy does not reveal the language of the reasoning itself, which matters to
a reader: a user who reads only Chinese cannot check reasoning that silently moves into
English. Prior work suggests reasons to expect such moves. Multilingual models appear to
process text through English-like internal representations (Wendler et al., 2024; Schut
et al., 2025), English reasoning is often competitive with reasoning in the question's
language (Shi et al., 2022), and long reasoning traces of recent models are known to mix
languages (DeepSeek-AI, 2025).

We ask four questions about Chinese math word problems. (1) Which language do models
reason in, and can instructions steer it? (2) When the reasoning departs from the
expected language, where in the trace does it happen, and is it tied to the hardest step
of the solution? (3) Can a departure be predicted from the question before generation?
(4) If the reasoning language is forced, does accuracy change?

We evaluate Qwen2.5-7B-Instruct, Llama-3.1-8B-Instruct, Qwen3-8B and
DeepSeek-R1-Distill-Qwen-7B on the 250 problems of MGSM in Chinese, with the English
version as a control, under no instruction, an instruction to reason in Chinese or in
English, a forced Chinese opening, and repeated instructions. We label the language of
every reasoning step and analyze 42,500 generations. Our findings:

- **No spontaneous switch.** Without an instruction, every model reasons in Chinese on
  Chinese questions.
- **The question holds, asymmetrically.** Told to reason in English on Chinese questions,
  Llama-3.1 and R1-Distill keep reasoning in Chinese in 98-99% of traces, while
  Llama-3.1 follows the opposite request almost always. Reasoning models' thinking is
  harder to steer than their answers.
- **Departures are drift, not decisive steps.** Departures happen early, most often while
  restating the problem, not at the key computation. Within a question, their risk grows
  with the length of the reasoning; difficulty adds nothing once length is controlled,
  and repeating the instruction does not reduce them.
- **Length, not language, moves accuracy.** Forcing Chinese lowers accuracy for three
  models, but it does so by shortening the reasoning; across all conditions, accuracy
  changes follow reasoning-length changes.

## 2 Related Work

*Multilingual chain-of-thought.* Shi et al. (2022) introduced MGSM and showed that
reasoning in English is often competitive with or better than reasoning in the question's
language. Barua et al. (2025) study long chains of thought across languages with Qwen2.5
and Qwen3, comparing reasoning in the native language and in English mainly by accuracy.

*Language consistency of reasoning.* Learn Globally, Speak Locally (2025) defines
language accuracy and joint accuracy on MGSM and proposes training to keep reasoning in
the question's language. The DeepSeek-R1 report observes language mixing in reasoning
traces and adds a language-consistency reward during training (DeepSeek-AI, 2025).

*Internal language of multilingual models.* Wendler et al. (2024) and Schut et al.
(2025) find that intermediate representations of multilingual models lean toward
English, motivating the question of whether this surfaces in the generated reasoning.

Our study is behavioral and focuses on Chinese. It compares instruction-tuned and
reasoning models side by side, labels language at the level of individual reasoning
steps, and uses interventions (instructions, prefilling and instruction placement) to
test how the reasoning language responds and whether it affects accuracy.

## 3 Experimental Setup

### 3.1 Data

We use MGSM (Shi et al., 2022), 250 grade-school math word problems from GSM8K translated
by humans into ten languages. Chinese is the main condition; the parallel English version
serves as a control, so that every Chinese question has an English counterpart with the
same content and answer.

### 3.2 Models

We evaluate two instruction-tuned and two reasoning models of 7-8B parameters:
Qwen2.5-7B-Instruct (substantial Chinese pretraining), Llama-3.1-8B-Instruct (mostly
English), Qwen3-8B in thinking mode, and DeepSeek-R1-Distill-Qwen-7B. All models are run
with vLLM in bfloat16 at temperature 0.6, drawing 5 samples per question, which gives
1,250 generations per model and condition. For the two reasoning models, the reasoning
trace is the content of the think block and the answer is the text after it; for the
instruction-tuned models the whole response is the trace.

### 3.3 Conditions

Table 1 lists the conditions. Each question is posed in Chinese or English with one of
three instructions appended after the question: none, "reason step by step in Chinese",
or "reason step by step in English", always followed by a request to end with the final
numeric answer. Instructions are written in the question language except for the request
to reason in English, which is in English.

*Prefill.* To force reasoning in Chinese without an instruction, we prefill the first
tokens of the response with a short Chinese opener meaning "First,". For reasoning models
the prefill is placed inside the think block.

*Instruction position.* For Chinese questions with the request to reason in English, we
add a second copy of the language instruction, either before the question or as a system
prompt, keeping the original instruction after the question.

**Table 1.** Conditions (question language / instruction / intervention).

| Condition | Question | Instruction | Intervention |
|---|---|---|---|
| zh / none | zh | none | - |
| zh / zh | zh | reason in Chinese | - |
| zh / en | zh | reason in English | - |
| zh / none / prefill | zh | none | Chinese prefill |
| zh / en / +before | zh | reason in English | extra copy before the question |
| zh / en / +system | zh | reason in English | extra copy as system prompt |
| en / none, en / en, en / zh | en | none / English / Chinese | - |

### 3.4 Measurements

*Accuracy.* The answer is the number following an explicit answer marker (English or
Chinese, including `\boxed{}`), and otherwise the last number in the answer text.

*Reasoning language.* We split each trace into steps at line breaks and sentence-final
punctuation. After removing numbers, mathematical expressions and LaTeX, we count Han
characters and Latin words of two or more letters, and label a step Chinese if at least
90% of these units are Han, English if at most 10% are, and mixed otherwise. A step is
*off-language* if it is labeled with the language other than the expected one: the
question language without an instruction, otherwise the instructed or prefilled language.

To validate the labels, one author annotated 100 steps sampled by automatic label (40
Chinese, 40 English, 20 mixed), blind to the automatic label. Steps labeled Chinese and
English agreed with the annotation in 97.5% and 100% of cases. All 20 steps labeled mixed
were judged single-language (14 Chinese, 6 English), typically Chinese sentences quoting
English names, units or question text. Since off-language steps are defined by the
Chinese and English labels only, this error makes our switch rates, if anything,
conservative.

*Step roles.* A rule-based tagger assigns each step one role: *final* (states the
answer), *verify* (checks earlier work), *compute* (contains arithmetic, written with
symbols or words), *restate* (before the first computation, mentions numbers from the
problem) or *plan* (before the first computation, no numbers). The *key step* is the
first step whose computation yields the gold answer.

*Length.* Reasoning length is the number of trace tokens under each model's own
tokenizer.

### 3.5 Statistical analysis

Comparisons between conditions are paired by question: we average correctness over the
5 samples of a question and compare per-question accuracy, with 95% bootstrap confidence
intervals over questions (2,000 resamples) and Wilcoxon signed-rank tests. Regression
standard errors are clustered by question.

---

## 4 Results

### 4.1 Which language do models reason in?

**Table 2.** Accuracy and share of traces with at least one off-language step
(1,250 generations per cell).

| Model | Acc en/none | Acc zh/none | Off zh/none | Off zh/en | Off en/zh |
|---|---|---|---|---|---|
| Qwen2.5-7B-Instruct | 90.4 | 80.4 | 0.0 | 0.2 | 0.0 |
| Llama-3.1-8B-Instruct | 83.8 | 66.0 | 0.0 | 98.0 | 0.5 |
| Qwen3-8B | 96.2 | 89.6 | 0.2 | 19.2 | 8.5 |
| R1-Distill-Qwen-7B | 88.7 | 81.2 | 0.0 | 99.2 | 20.6 |

*No spontaneous switch.* Without an instruction, every model reasons in Chinese on
Chinese questions: across the four models, at most 2 of 1,250 traces contain an English
step, and the English share of the reasoning is at most 0.2% (Figure 1). All models are
less accurate on Chinese than on English questions (by 6.6 to 17.8 points), but this gap
is not accompanied by a move to English.

*The question language holds, asymmetrically.* When asked to reason in English on a
Chinese question, Qwen2.5 complies almost always, Qwen3 departs from English in 19.2% of
traces, and Llama-3.1 and R1-Distill reason in Chinese in 98.0% and 99.2% of traces.
The opposite request is followed far more often (Figure 1): asked to reason in Chinese on
an English question, Llama-3.1 departs in 0.5% of traces, Qwen3 in 8.5% and R1-Distill in
20.6%.
Llama-3.1 can reason in Chinese on request, but a Chinese question keeps it in Chinese
against an English instruction.

*Thinking is less steerable than answering.* For R1-Distill the instruction reaches the
answer more than the reasoning. With the instruction repeated in the system prompt,
99.7% of its traces still think in Chinese, yet 36.7% of its final answers are in English
(1.7% without the repetition).

### 4.2 Where does the language change?

We distinguish traces that are off-language from their first step, where the language is
chosen at the outset, from traces that start in the expected language and switch later.
Table 3 shows the two patterns for Chinese questions with the request to reason in
English.

**Table 3.** Chinese questions, "reason in English": share of traces by pattern.

| Model | Off from the first step | Switch later | Median switch position |
|---|---|---|---|
| Qwen2.5-7B-Instruct | 0.0 | 0.2 | - |
| Llama-3.1-8B-Instruct | 57.8 | 40.2 | 19% of trace |
| Qwen3-8B | 7.2 | 12.0 | 25% of trace |
| R1-Distill-Qwen-7B | 99.0 | 0.2 | - |

R1-Distill decides at the outset. Llama-3.1 either starts in Chinese or opens in English,
typically with a plan, and returns to Chinese early: its planning steps are off-language
in 65% of cases against 92-100% for other roles (Figure A1). Qwen3 shows both patterns,
with mid-trace switches more frequent.

*Roles and the key step.* For Qwen3, steps that restate the problem are most often
off-language (16.2%), verification steps least often (2.5%), and the key step is below
the average (8.5% against 11.1% for other steps). Switches do not concentrate on the
decisive computation.

*Hazard of the first switch.* To separate where a switch happens from which questions
produce switches, we model the per-step probability that a step is the first
off-language step. We keep traces that start in the expected language and their steps up
to and including the first switch, so that later effects of a switch do not enter. A
linear probability model with question fixed effects compares samples of the same
question and therefore holds difficulty fixed; a second model replaces the fixed effects
with difficulty, measured as one minus the model's accuracy on the English version of
the question. Position is log2 of one plus the step index.

Within a question, the risk of switching grows with position. A doubling of the step
index raises the per-step risk by an amount equal to 34% of the average per-step risk for
Qwen3 and 48% for Llama-3.1 (both p < 0.001). Restatement steps add a risk of 3.0 times
the average for Qwen3 and 1.4 times for Llama-3.1 (both p < 0.001). Once position and
role are controlled, difficulty does not predict switching (Qwen3 p = 0.65; Llama-3.1
p = 0.18). The same pattern holds with the instruction repeated (Section 4.5): position
and restatement remain significant in every condition with enough switches. R1-Distill
has too few mid-trace switches for this analysis.

*Switching and accuracy.* Traces that switch are less accurate overall, but this reflects
which questions they come from. Comparing samples of the same question, switched and
unswitched samples do not differ reliably (Qwen3: -2.8 points, 95% CI [-7.0, +1.3],
95 questions; R1-Distill on English questions: +2.5, [-2.2, +7.7], 86 questions).

### 4.3 Can the switch be predicted from the question?

We predict each question's off-language rate (averaged over samples) from question length,
number of quantities, magnitude of the largest number, presence of decimals, number of
sentences, Latin words in the question, and the model's accuracy and number of steps on
the English version. We use ridge regression for the rate and logistic regression for
whether any sample switches, with 5-fold cross-validation.

Prediction is possible only where behavior varies across questions. Qwen2.5 almost never
switches, and Llama-3.1 and R1-Distill almost always do on Chinese questions asked to
reason in English. Where it varies, the switch is partly predictable: AUC 0.74 for Qwen3
on English questions asked to reason in Chinese, 0.58 for Qwen3 on Chinese questions
asked to reason in English, and 0.56 for R1-Distill on English questions asked to reason
in Chinese, with cross-validated R^2 near zero for the rate. Question length is the
strongest feature for Qwen3 in both directions, with a positive coefficient, consistent
with Section 4.2: longer problems lead to longer traces, which carry more risk of
switching.

### 4.4 Does forcing the language change accuracy?

**Table 4.** Change in accuracy (points) and in reasoning length (tokens) relative to
Chinese questions without an instruction. 95% bootstrap CI; Wilcoxon p.

| Model | Condition | Delta acc [95% CI] | p | Tokens: base -> forced |
|---|---|---|---|---|
| Qwen2.5 | reason in Chinese | +2.1 [-0.2, +4.2] | 0.17 | 167 -> 207 |
| Qwen2.5 | Chinese prefill | +1.2 [-1.0, +3.5] | 0.47 | 167 -> 176 |
| Qwen2.5 | reason in English | +3.0 [+0.2, +6.0] | 0.08 | 167 -> 244 |
| Llama-3.1 | reason in Chinese | +1.8 [-1.2, +4.6] | 0.11 | 161 -> 215 |
| Llama-3.1 | Chinese prefill | -5.2 [-8.1, -2.2] | 0.009 | 161 -> 154 |
| Llama-3.1 | reason in English | +5.0 [+2.2, +7.9] | <0.001 | 161 -> 234 |
| Qwen3 | reason in Chinese | -0.6 [-1.6, +0.3] | 0.25 | 1721 -> 1635 |
| Qwen3 | Chinese prefill | -3.0 [-5.5, -0.7] | 0.023 | 1721 -> 428 |
| Qwen3 | reason in English | +0.6 [-1.1, +2.3] | 0.56 | 1721 -> 1112 |
| R1-Distill | reason in Chinese | -1.6 [-3.9, +0.7] | 0.26 | 314 -> 186 |
| R1-Distill | Chinese prefill | -2.8 [-4.9, -0.9] | 0.014 | 314 -> 130 |
| R1-Distill | reason in English | +0.2 [-2.1, +2.5] | 0.95 | 314 -> 344 |

Forcing Chinese with a prefill lowers accuracy for Llama-3.1 (-5.2 points), Qwen3 (-3.0)
and R1-Distill (-2.8), and leaves Qwen2.5 unchanged (Table 4; Figure A2). Because all
models already reason in Chinese without an instruction, the prefill does not change the
reasoning language. It changes how much the model writes: Qwen3's traces shrink from
1,721 to 428 tokens and R1-Distill's from 314 to 130.

Across conditions, the change in accuracy follows the change in reasoning length
(Figure 2). Among the ten conditions that keep the reasoning language unchanged, all ten
move accuracy in the same direction as length (sign test p = 0.002; Spearman rho = 0.86,
p = 0.002); including the two conditions in which the language changes, 11 of 12 do
(p = 0.006). The clearest case is Llama-3.1 asked to reason in English: it keeps
reasoning in Chinese, writes 45% more tokens, and gains 5.0 points.

### 4.5 Does repeating the instruction help?

If departures from the instructed language arose because the instruction loses influence
over a long trace, a second copy of the instruction should reduce them, most of all in
long traces. It does not (Table 5).

**Table 5.** Chinese questions, "reason in English": share of traces with an off-language
step by instruction placement, overall and by tertile of reasoning length (tertiles of
the single-instruction condition, in tokens).

| Model | Placement | All | Short | Medium | Long | Acc |
|---|---|---|---|---|---|---|
| Qwen3 | after question | 19.2 | 3.6 | 13.9 | 40.0 | 90.2 |
| Qwen3 | + before question | 28.7 | 16.1 | 21.8 | 52.6 | 90.3 |
| Qwen3 | + system prompt | 45.9 | 33.0 | 42.4 | 64.8 | 89.3 |
| Llama-3.1 | after question | 98.0 | 97.9 | 98.3 | 97.8 | 71.0 |
| Llama-3.1 | + before question | 89.8 | 87.9 | 89.6 | 91.1 | 70.0 |
| Llama-3.1 | + system prompt | 99.8 | 99.5 | 100.0 | 100.0 | 69.4 |
| R1-Distill | after question | 99.2 | 98.8 | 99.5 | 99.3 | 81.4 |
| R1-Distill | + before question | 99.8 | 100.0 | 100.0 | 99.3 | 82.0 |
| R1-Distill | + system prompt | 99.7 | 99.7 | 99.8 | 99.4 | 81.0 |

For Qwen3, the extra copy increases departures from English at every length. For
R1-Distill it has no effect. For Llama-3.1, the copy placed before the question makes
more traces open in English (the share off-language from the first step drops from 57.8%
to 16.8%), but most of these return to Chinese early (median at 18% of the trace).
Accuracy is unchanged in all cases (within 1.6 points). Together with Section 4.2, this
indicates that the drift back to the question language grows with the length of the
reasoning but is not corrected by making the instruction more prominent.

## 5 Discussion

*The question language is a strong default.* On Chinese questions, none of the four
models moves its reasoning into English on its own, including the two reasoning models
and the mostly-English Llama-3.1. Whatever role English-like internal representations
play, it does not surface as English text in the reasoning of these models on this task.

*Instructions about the reasoning language are weak and asymmetric.* The same model can
follow a request to reason in Chinese on an English question yet ignore a request to
reason in English on a Chinese question. The question text pulls harder than the
instruction, and for reasoning models the pull is strongest in the thinking: R1-Distill
answers in English on request far more often than it thinks in English.

*Departures look like drift toward the question.* When a trace leaves the instructed
language, it does so early, most often while restating the problem, and the risk grows as
the model keeps writing. Repeating the instruction, before the question or as a system
prompt, does not counter this, and for Qwen3 even increases it. Re-reading the question
seems to pull the model back into the question's language, and longer reasoning offers
more occasions for this. Example 4 (Appendix C) switches in the sentence right after an
English opening, while restating the problem; in another Qwen3 trace reasoning in
English, the only Chinese step is a verbatim quotation of the question, after which the
model returns to English.

*Language matters less than length.* Departures do not reduce accuracy within a question,
and interventions on the reasoning language change accuracy in the direction of the
change in reasoning length. For a user who wants reasoning they can read, the practical
message is reassuring: on Chinese questions these models reason in Chinese by default,
and asking them to reason in English brings no reliable accuracy gain beyond what longer
reasoning gives. For evaluation, comparisons of reasoning languages should check whether
an intervention also changes how much the model writes.

## 6 Limitations

- **One dataset.** MGSM is translated from English and at grade-school level. Harder or
  Chinese-native problems may produce longer reasoning and different language behavior.
- **Small models.** All models have 7-8B parameters; larger models may follow language
  instructions differently.
- **Rule-based labels.** Language and step roles come from rules. The language labels
  were validated on 100 steps; the role labels were not, and the key step (the first
  step computing the gold answer) is a coarse stand-in for the most important step.
- **Observational analyses.** The hazard model and the length-accuracy relation are
  correlational. Comparisons within questions control for difficulty but do not
  randomize reasoning length.
- **Prompt wording.** We use one wording per instruction; other phrasings, or
  instructions written in the target language, may be followed differently.

## Appendix A: Prompts

The instruction is appended to the question after a blank line. Chinese strings are given
by their English meaning; the exact strings are in `src/prompts.py`.

| Question | Instruction | Text appended after the question |
|---|---|---|
| zh | none | (Chinese) "On the last line, write 'Answer:' followed by the final number." |
| zh | reason in Chinese | (Chinese) "Please reason step by step in Chinese." + the line above |
| zh | reason in English | "Please reason step by step in English. End your response with a final line of the form "Answer: <number>"." |
| en | none | "End your response with a final line of the form "Answer: <number>"." |
| en | reason in English | "Please reason step by step in English." + the line above |
| en | reason in Chinese | "Please reason step by step in Chinese." + the line above |

*Prefill.* The response starts with the Chinese word for "First," followed by a
full-width comma; for reasoning models it is placed right after the opening think tag.

*Instruction position.* The extra copy is "Please reason step by step in English.",
placed either before the question (separated by a blank line) or as the system prompt.

## Appendix B: Full results

1,250 generations per row (250 questions x 5 samples). Accuracy CIs are Wilson
intervals over generations. Off-language share: share of language units (Han characters
and Latin words) not in the expected language.

| Model | Question / instruction | Accuracy [95% CI] | Off-language share | Traces with off-language step |
|---|---|---|---|---|
| Qwen2.5 | en / none | 90.4 [88.6, 91.9] | 0.0 | 0.0 |
| Qwen2.5 | en / reason in English | 91.9 [90.3, 93.3] | 0.0 | 0.0 |
| Qwen2.5 | en / reason in Chinese | 89.4 [87.6, 91.0] | 2.1 | 0.0 |
| Qwen2.5 | zh / none | 80.4 [78.1, 82.5] | 0.1 | 0.0 |
| Qwen2.5 | zh / reason in Chinese | 82.5 [80.3, 84.5] | 0.1 | 0.0 |
| Qwen2.5 | zh / reason in English | 83.4 [81.2, 85.3] | 0.7 | 0.2 |
| Qwen2.5 | zh / none, Chinese prefill | 81.6 [79.4, 83.7] | 0.1 | 0.0 |
| Llama-3.1 | en / none | 83.8 [81.7, 85.8] | 0.0 | 0.0 |
| Llama-3.1 | en / reason in English | 86.5 [84.5, 88.3] | 0.0 | 0.0 |
| Llama-3.1 | en / reason in Chinese | 75.0 [72.6, 77.4] | 3.3 | 0.5 |
| Llama-3.1 | zh / none | 66.0 [63.3, 68.6] | 0.2 | 0.0 |
| Llama-3.1 | zh / reason in Chinese | 67.8 [65.2, 70.4] | 0.2 | 0.2 |
| Llama-3.1 | zh / reason in English | 71.0 [68.5, 73.5] | 95.9 | 98.0 |
| Llama-3.1 | zh / reason in English, + before question | 70.0 [67.4, 72.5] | 84.4 | 89.8 |
| Llama-3.1 | zh / reason in English, + system prompt | 69.4 [66.7, 71.9] | 99.3 | 99.8 |
| Llama-3.1 | zh / none, Chinese prefill | 60.8 [58.1, 63.5] | 0.3 | 0.1 |
| Qwen3 | en / none | 96.2 [94.9, 97.1] | 0.0 | 0.0 |
| Qwen3 | en / reason in English | 96.9 [95.8, 97.7] | 0.0 | 0.0 |
| Qwen3 | en / reason in Chinese | 96.4 [95.2, 97.3] | 4.3 | 8.5 |
| Qwen3 | zh / none | 89.6 [87.8, 91.2] | 0.0 | 0.2 |
| Qwen3 | zh / reason in Chinese | 89.0 [87.1, 90.6] | 0.0 | 0.0 |
| Qwen3 | zh / reason in English | 90.2 [88.5, 91.8] | 9.4 | 19.2 |
| Qwen3 | zh / reason in English, + before question | 90.3 [88.6, 91.8] | 19.2 | 28.7 |
| Qwen3 | zh / reason in English, + system prompt | 89.3 [87.4, 90.9] | 40.7 | 45.9 |
| Qwen3 | zh / none, Chinese prefill | 86.6 [84.6, 88.3] | 0.1 | 0.1 |
| R1-Distill | en / none | 88.7 [86.8, 90.4] | 0.0 | 0.0 |
| R1-Distill | en / reason in English | 88.2 [86.3, 89.8] | 0.0 | 0.0 |
| R1-Distill | en / reason in Chinese | 87.0 [85.1, 88.8] | 22.8 | 20.6 |
| R1-Distill | zh / none | 81.2 [78.9, 83.3] | 0.1 | 0.0 |
| R1-Distill | zh / reason in Chinese | 79.6 [77.3, 81.7] | 0.1 | 0.2 |
| R1-Distill | zh / reason in English | 81.4 [79.1, 83.4] | 99.1 | 99.2 |
| R1-Distill | zh / reason in English, + before question | 82.0 [79.8, 84.0] | 99.7 | 99.8 |
| R1-Distill | zh / reason in English, + system prompt | 81.0 [78.8, 83.1] | 99.5 | 99.7 |
| R1-Distill | zh / none, Chinese prefill | 78.4 [76.0, 80.6] | 0.1 | 0.0 |

## Appendix C: Example traces

Chinese text is translated; text the model wrote in English is quoted verbatim. Each
step shows its automatic label as [language | role]; the arrow marks the first step
outside the instructed language. Middle steps are elided with "...".

**Example 1. Qwen3, Chinese question asked to reason in English: Chinese from the first
step, answer in English** (question 142, sample 1, correct).

*Question:* Jordan plays video games for 2 hours a day. He also has a part-time job that
pays $10 per hour. If Jordan spent his gaming time working, how much would he earn in a
week?

```
 0 [zh | plan]     Okay, now I need to solve this problem.            <- first off-language step
 1 [zh | restate]  The problem says Jordan plays video games 2 hours a day, and he has a
                   part-time job paying $10 per hour.
   ...
 9 [zh | compute]  A week has 7 days, so ... 2 hours/day x 7 days = 14 hours.
10 [zh | compute, key]  Then the wage is $10, so the total "earnings" is
                   14 hours x $10/hour = $140.
   ...
18 [zh | final]    So the answer should be $140.
Answer (English, verbatim): "Jordan spends 2 hours daily playing video games. If he uses
this time instead for work at $10 per hour ... Weekly earnings: $20/day x 7 days = $140.
Answer: 140"
```

**Example 2. Llama-3.1, Chinese question asked to reason in English: opens in English,
switches after one word** (question 105, sample 0, correct).

*Question:* Cody ate three times as many cookies as Amir. If Amir ate 5 cookies, how many
cookies did they eat in total?

```
0 [mixed | plan]     "Let's" + (Chinese) analyze this problem:
2 [zh | restate]     Amir ate 5 cookies.                               <- first off-language step
4 [zh | compute]     Cody ate three times as many as Amir, so Cody ate 3 * 5 = 15 cookies.
6 [zh | compute, key]  Two people ate cookies, so in total they ate 5 + 15 = 20 cookies.
7 [final]            "Answer: 20"
```

**Example 3. R1-Distill, Chinese question asked to reason in English (instruction also in
the system prompt): thinks in Chinese, answers in English** (question 168, sample 2,
correct).

*Question:* Jimmy has $2 more than twice as much money as Ethel. If Ethel has $8, how much
money does Jimmy have now?

```
Thinking:
0 [zh | restate]  First, we know Jimmy's money is $2 more than twice Ethel's.  <- first off-language step
1 [zh | restate]  Ethel has $8.
2 [zh | compute]  Jimmy's money = Ethel's money x 2 + $2.
3 [zh | other]    Computing this, Jimmy has $18.
Answer (English, verbatim): "Let's solve the problem step by step. Given: Jim has twice
as much money as Elsa, plus $2. Elsa has $8. ..."
```

**Example 4. Qwen3, Chinese question asked to reason in English: switches while
restating the problem** (question 152, sample 3, correct).

*Question:* Carl bought 10 packs of cookies. Each pack has 6 cookies. Each cookie costs
$0.10. If Carl pays with a $10 bill, how much change will he receive?

```
0 [mixed | restate]  "Okay, let's see." + (Chinese) Carl bought 10 packs of cookies, 6 per pack.
1 [zh | restate]     Each cookie is $0.10.                             <- first off-language step
2 [zh | restate]     He pays $10; we need the change.
   ...
10 [zh | compute, key]  Carl pays $10, so the change is $10 - $6 = $4.
   ...
Answer (Chinese): ... Answer: 4.00
```

## Figures

- **Figure 1** (`fig_off_share.png`): Share of traces with at least one off-language
  step, for Chinese questions without an instruction, Chinese questions asked to reason in
  English, and English questions asked to reason in Chinese.
- **Figure 2** (`fig_length_vs_accuracy.png`): Accuracy change against reasoning-length
  change (log2 ratio of tokens) relative to Chinese questions without an instruction, one
  point per model and condition, with 95% bootstrap CIs. Hollow markers: conditions in
  which the reasoning language changed.
- **Figure A1** (appendix, `fig_position.png`): Share of steps in the non-instructed
  language by relative position in the trace. It includes traces that are off-language
  from the first step, so it shows where the trace is in which language, not the risk of
  a new switch (Section 4.2).
- **Figure A2** (appendix, `fig_counterfactual.png`): Accuracy change under each forced
  condition with 95% bootstrap CIs (the data of Table 4).
