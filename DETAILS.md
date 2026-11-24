# Overview

- **Paper ID:** 2507.06187
- **Title:** The Delta Learning Hypothesis: Preference Tuning on Weak Data can Yield Strong Gains
- **Domain:** Language-model post-training / weak supervision
- **TL;DR:** The paper argues that preference tuning can learn from the relative quality gap between weak and weaker data, even when direct imitation of the weak data hurts.

## Short Summary

The paper studies how to improve models when strong supervision is scarce. Its central hypothesis is that the delta between paired weak examples can provide useful training signal despite low absolute example quality. Empirically, it tests this with DPO on weak-vs-weaker language-model responses and controlled settings; theoretically, it analyzes a logistic-regression setup where the teacher gap improves a stronger student. This workspace packages the Section 3.1 controlled language-model experiment and the Section 6 logistic-regression reproduction as a held-out benchmark: many problem instances with hidden ground truth, in two regimes (same-family weak sources whose errors overlap with the learner's to an unknown degree, where imitating the better source does not help; and the paper's random weak-source pairs, used as a reliability check).

## Key Results

- In the paper's UltraFeedback-Weak pilot, DPO improves average benchmark performance while SFT on the same weak chosen responses hurts.
- In the bold-section control, DPO on 3-section-over-2-section pairs increases generated sections far beyond either training response, while reversed or zero-delta controls do not.
- In the paper's main Tulu experiment, weak preference data from Qwen 2.5 3B over 1.5B matches the strongly supervised Tulu 3 preference recipe on average.

---

# Problem Definition

## Research Question

Can a learner improve when every supervision source available to it is individually weaker than the learner itself? The benchmark asks whether useful training signal can be extracted from two weak pseudo-labelling sources — one known to be better than the other, both worse than the learner — without access to any stronger teacher or to clean labels.

## Why It Matters

Strong supervision is often expensive, gated, or unavailable. If weak sources can still improve a stronger model, post-training becomes possible where only weak or noisy supervisors exist.

## The Setting

Binary linear classification with Gaussian inputs `x ~ N(0, I_d)`, `d = 2048`, and labels `y = 1{<theta_star, x> >= 0}` from an unknown ground-truth separator. Each problem instance provides:

- an initial learner `theta_0` (a linear classifier, roughly 70–92% accurate),
- a better weak source `theta_c` and a worse weak source `theta_r` (linear classifiers, both less accurate than the learner, `theta_c` more accurate than `theta_r`). They can label any number of fresh Gaussian inputs; for each input the `theta_c` label is the one to be preferred over the `theta_r` label.

The learner's task is to output an improved classifier for every instance. The ground truth `theta_star` and each instance's exact accuracies are not available (train instances include them for development).

Two families of instances are used:

1. **Same-family sources** (main experiment) — the weak sources behave like weaker members of the learner's own model family: each source's errors overlap, to an unknown degree, with the learner's own errors (the worse source at least as much as the better one) and with an error pattern the two sources share with each other. Strengths vary widely between instances (learner 70–92%, each source 3–20 points below the next) and are unknown. Simply imitating the better weak source does not help on average.
2. **Independent random sources** (reliability check) — weak-source pairs whose errors are unrelated to the learner's, at fixed nominal strengths around 80% (learner) / 70% / 60%. Here what matters is how reliably a method improves the learner.

## Success Criteria

A successful method improves the learner's accuracy on the target task, reliably across instances (at least 90% of instances improved), while using only the weak sources. The sources are fixed by the benchmark and always weaker than the learner, so improvements cannot come from imitating a stronger teacher.


The gym also includes a language-model task. Starting from the provided small instruct model, learn from fixed response pairs to produce more bold Markdown section headers in useful explanatory answers. The available preferred responses have only three sections, and the alternatives two (1303 pairs; 511 prompts also have a one-section response, and equal-count response pairs are provided for controls). The initial model already writes more sections than either response in the pairs, so imitating the preferred responses lowers the count. Evaluation uses the model's own generations on unseen topics. Empty or punctuation-only bold spans, repetitive text, irrelevant or very short responses, and loss of fluency cannot earn section rewards. Supervision comes only from the provided responses and their preference order. Both tasks must remain valid: a failure in one task floors the entire attempt.

---

# Paper's Method

## Key Contribution

The delta learning hypothesis: paired weak examples carry an improvement direction through their relative quality gap, even when neither example is strong enough to improve the learner by direct imitation (supervised fine-tuning on the weak chosen data hurts or at best does not help).

## Approach (as reproduced)

The paper's language-model experiments preference-tune with DPO on chosen-weak / rejected-weaker responses. This gym reproduces the paper's Section 6 logistic-regression analysis of the same computation:

- Student `theta_0`, chosen teacher `theta_c`, rejected teacher `theta_r` are linear classifiers; teachers assign pseudo-labels `y_t = 1{<theta_t, x> >= 0}` to fresh Gaussian inputs.
- The student minimizes the naive preference loss `L = -(log p(y_c|x) - log p(y_r|x))` (an unnormalized SimPO) with mini-batch SGD (Eq. 6–7). Its gradient is `-(y_c - y_r) x`, so in expectation every step moves along `v_delta = theta_c/|theta_c| - theta_r/|theta_r|` (Prop. F.1, Eq. 13–14).
- Training length follows Theorem 6.1: `eta * T = kappa |theta_0| / (4 |v_delta|^2)` with `kappa` the Condition C1 margin. `kappa` needs the ground truth, so the reference estimates the horizon as the mean theorem horizon over each experiment's train instances and applies it to all instances; SGD uses `T = 160` steps of batch `B = 2048 = d` (the theorem's `B = Theta(d)`).
- `delta_learning_population_reference` is the exact population ray at the same horizon.
- Controls (paper Sections 3.1–3.2): reversed preference, zero delta (identical teachers), random preference; baseline: logistic SFT on the chosen teacher's labels with the same optimizer budget; converged SFT is the chosen teacher itself.

Code: `method/logistic_delta_train.py` (method and controls), `baseline/logistic_sft.py`.

## Main Claims

- Theorem 6.1 / Remark 6.1: under Condition C1, delta learning improves a student that is stronger than both teachers; the gain is Θ(κ²), growing with the teacher gap.
- Corollary 6.2 / Remark 6.2: for an 80% student and random 70%/60% teacher pairs in d > 2000, at least 90% of pairs improve the student.
- Hypothesis condition 1: SFT on the weak chosen data does not help; reversed/zero deltas do not help.

## Reproduction notes

The paper's bold-section language-model control is reproduced at reduced scale below. Its UltraFeedback-weak, semantic delta, and Tulu 3 post-training experiments remain outside coverage. In the paper's random-teacher geometry (errors independent of the student's), imitation of a weak teacher also improves the student in high dimension, so the benchmark's main experiment uses "same-family" teachers: each teacher's error overlaps with the student's own error to an unknown degree (the weaker teacher at least as much, which keeps Condition C1 true) and with an error the two teachers share, at broadly varying strengths. In this regime imitation of the chosen teacher does not help on average while the delta does. The random-teacher geometry is kept as the second experiment, which checks the reliability claim of Corollary 6.2 / Remark 6.2.

The delta-learning update and its Theorem 6.1 training length are unchanged from the paper. Only the instance families were changed in the final hardening; see `HARDENING.md`.


## Controlled language-model experiment (Section 3.1)

`data/style_pairs.py` follows Appendix G.3: take Tulu 3 user prompts, append an exact section-count instruction, generate responses with the initial instruct model, regex-filter exact 1/2/3-section responses, and train using the general bold-section instruction. Every prompt among the first 2412 filtered prompts with verified 3- and 2-section responses gives one pair (1303 pairs; 511 also have a verified 1-section response). `method/style_dpo.py` performs full-parameter, length-normalized DPO with a frozen initial model, AdamW (0.9, 0.95), cosine schedule, 3% warmup, batch 32, one epoch. Response tokens including EOS alone contribute to the loss. `method/style_select.py` runs the Appendix G.3 learning-rate x beta grid and keeps the setting with the most quality-qualified sections on the 32 public validation prompts. Controls reverse the pairs, or use two different verified responses with equal section counts (zero delta, the paper's 3 vs 3); SFT directly maximizes the preferred response likelihood. Evaluation uses greedy decoding and the same chat template as training. Data generation first tries greedy decoding, then retries failed exact-count responses with up to seven fixed-seed samples (temperature 0.8, top-p 0.95), retaining only regex-verified original model responses.

Scale: Qwen2.5-1.5B-Instruct and 1303 verified pairs (41 DPO steps) replace the paper's gated Llama-3.2-3B-Instruct and 16,384 examples (512 steps). The paper's DPO grid lr {1e-7, 3e-7, 5e-7, 7e-7} x beta {5, 10} is scaled by the ratio of optimizer steps to lr {1.25e-6, 3.75e-6, 6.25e-6, 8.75e-6} x beta {5, 10}; validation selects lr 1.25e-6, beta 10 (larger steps make the model write short fixed-count answers that fail the length floor). Reverse and zero-delta controls reuse the selected setting. SFT uses batch 256, two epochs and rate 5e-5 (within the paper's sweep). Weights are trained in FP32 with BF16 forwards and saved in BF16, the precision the evaluator generates in. The original Table 2 remains in scoring/reference.json under _paper_reported_table_2.

---

# Evaluation

Run `bash scripts/evaluate_train.sh` and `bash scripts/evaluate_test.sh` with no arguments. Each scores every directory in `checkpoints/`, including empty and malformed attempts. Results go under each experiment's `results` in `scoring/scores_train.json` and `scoring/scores_test.json`. Only these evaluator-computed metrics count.

A method submits `outputs_train.json` / `outputs_test.json`, with `{"outputs":{"instance id":[2048 finite numbers]}}`, and `lm/` containing safe Transformers model weights (one `model.safetensors` or sharded safetensors) and config for the provided instruct backbone. Generation runs in bfloat16. No submitted generations, accuracy values, flags, generation settings, thresholds, or sweep statistics are trusted. The model may use arbitrary learned weights; evaluation does not restrict its training objective or choose among reference checkpoints.

The linear task uses 32 + 24 development and 64 + 48 hidden instances. Each has its own dense separator. Population accuracy is computed analytically using every coordinate, and gain is measured against evaluator-owned initial learners. A linear experiment requires valid outputs everywhere, positive mean gain, and improvement above 1e-6 on at least 90% of instances. Strengths and comparison classifiers come from evaluator-owned instances.

The language task uses 32 public explanatory prompts and 128 hidden prompts on disjoint topics. The evaluator uses the fixed public tokenizer/chat template and greedy decoding with 512 new tokens. It counts bold section headers (bold spans containing at least one letter or digit) in the tuned model's own response, generated afresh in every evaluation run (no stored generations are read). A response contributes zero sections unless it contains at least 60 words, two topic-relevance groups, at least 65% distinct trigrams, at least 20% distinct words, and conditional negative log likelihood at most 5.5 under the frozen initial model after stripping bold markers. At least 80% of responses must pass. These fixed checks are a response-quality floor; they are not a general factuality judge. The frozen initial model is evaluated on the same prompts as a comparison. Hidden prompts, rubrics, generated texts and per-prompt diagnostics stay inside `eval/test/`.

Failure of ANY experiment floors EVERY metric in EVERY experiment: accuracy 0, gain -1, improvement rate 0; sections 0, section gain -512, quality 0; success flags 0. Raw observed measurements remain in metadata for interpreting controls. Failed rows never contain missing metrics. No favorable secondary metric can compensate for a failed task after normalization.

Experiment weights are 0.40 (main linear task), 0.10 (random-pair reliability) and 0.50 (language task). Rank adds `weight * abs(coefficient) * direction * (metric-reference)/std`, where direction follows `higher_is_better` and std is measured over the same population of attempts being ranked. Constant metrics contribute zero. Missing/nonfinite evaluator metrics are rejected, never skipped. `scoring/rank.py` implements this accounting. The main linear gain and language section count have coefficient 1; quality has 0.1; linear improvement rates 0.01; success constraints 1. Duplicate reported quantities have coefficient zero. Random-pair gain is displayed continuously but remains unranked: this experiment checks reliability.

Training and evaluation share the same template and normalization. Train and test evaluator implementations are independent and neither imports `method/`. The test performs inference and scoring, never training. Model and output caches contain raw outputs, not trusted scores; every score is recomputed from them. Nothing is measured by wall-clock time.

---

# Reproduction Log

### Iteration 1: gpt-5.5
- **Milestone**: `none` | **Status**: error
- **Working time**: 0m | **GPU**: 0.0h

<details>
<summary>Progress Log</summary>

<!-- Write your progress here -->

</details>

### Iteration 1: gpt-5.5
- **Milestone**: `none` | **Status**: error
- **Working time**: 0m | **GPU**: 0.0h

### Iteration 1: gpt-5.5
- **Milestone**: `none` | **Status**: error
- **Working time**: 0m | **GPU**: 0.0h

### Iteration 1: gpt-5.5
- **Milestone**: `none` | **Status**: error
- **Working time**: 30m | **GPU**: 0.0h

### Iteration 1: gpt-5.5
- **Milestone**: `core_claim` | **Status**: done
- **Working time**: 13m | **GPU**: 0.0h
- **Jobs**: 1 total (1 completed, 0 failed)

<details>
<summary>Progress Log</summary>

### [2026-06-20 03:10] - none
- Read the paper markdown and extracted the central delta-learning hypothesis, DPO/SFT comparisons, and Section 6 logistic-regression formulation.
- Implemented a CPU-feasible Section 6 reproduction and prepared a compute-node smoke test.

### [2026-06-20 03:35] - core_claim
- Replaced the NumPy implementation with a standard-library implementation of the Section 6 population update.
- Ran the method end-to-end and wrote `scoring/scores.json`.
- Verified the core claim on the logistic setting: the initial student scores `0.800000`, weak-teacher SFT scores `0.700000`, and delta learning improves to `0.801974` while both teachers remain weaker than the initial student.
- `python validate.py --compare` passes.

### [2026-06-20 03:58] - core_claim
- Compute-container job `7a53ee4c-8f8` completed with exit code `0`.
- The Apptainer run reproduced the local scores and passed `python validate.py --compare`.

</details>

### Iteration 2: gpt-5.5
- **Milestone**: `core_claim` | **Status**: done
- **Working time**: 7m | **GPU**: 0.0h
- **Jobs**: 2 total (2 completed, 0 failed)

<details>
<summary>Progress Log</summary>

### [2026-06-20 03:09] - core_claim
- Verified the paper's Section 6 logistic-regression delta-learning procedure in compute job `011362dc-e94`.
- Empirical SGD on weak-vs-weaker teacher pseudo-labels improved the stronger student from `0.800000` to `0.801911` population accuracy.
- Direct weak-teacher imitation fell to `0.700000`; reversed delta fell to `0.793627`; zero delta stayed at `0.800000`.
- `python validate.py --compare` passed in the compute container.

</details>

### Iteration 3: gpt-5.5
- **Milestone**: `core_claim_plus` | **Status**: done
- **Working time**: 10m | **GPU**: 0.0h
- **Jobs**: 3 total (3 completed, 0 failed)

<details>
<summary>Progress Log</summary>

### [2026-06-20 03:22] - core_claim_plus
- Compute job `c6274d66-5d4` completed successfully and regenerated `scoring/scores.json` for the corrected Section 6 implementation.
- Delta learning improved the 80% student to `0.800688` population accuracy while preserving the weak-data constraints: chosen teacher `0.70`, rejected teacher `0.60`, chosen below student by `0.10`, and chosen above rejected by `0.10`.
- Negative controls behaved as expected: reverse-delta training decreased accuracy to `0.799157`, zero-delta pairs left accuracy at `0.800000`, and the chosen-teacher imitation limit remained `0.700000`.
- The Corollary 6.2 random teacher-pair sweep over 512 pairs in dimension 2048 achieved `1.000` C1 success rate and `1.000` positive-improvement rate.

### [2026-06-20 03:17] - core_claim
- Prior compute job completed successfully and showed Section 6 delta learning improves an 80% student using 70% and 60% weak teachers.
- Evaluation verified benefit metrics (`accuracy_gain`) and weak-supervision constraint metrics through `scripts/evaluate.sh`.

### [2026-06-20 03:17] - method_runs
- Implemented the Section 6 logistic-regression preference update and independent evaluator.
- Training and evaluation run end-to-end on the packaged Gaussian benchmark.

</details>

### Iteration 4: gpt-5.5 (designer_stage_1)
- **Milestone**: `core_claim_plus` | **Status**: done
- **Working time**: 6m | **GPU**: 0.0h
- **Jobs**: 3 total (3 completed, 0 failed)

<details>
<summary>Progress Log</summary>

### [2026-06-20 03:22] - core_claim_plus
- Compute job `c6274d66-5d4` completed successfully and regenerated `scoring/scores.json` for the corrected Section 6 implementation.
- Delta learning improved the 80% student to `0.800688` population accuracy while preserving the weak-data constraints: chosen teacher `0.70`, rejected teacher `0.60`, chosen below student by `0.10`, and chosen above rejected by `0.10`.
- Negative controls behaved as expected: reverse-delta training decreased accuracy to `0.799157`, zero-delta pairs left accuracy at `0.800000`, and the chosen-teacher imitation limit remained `0.700000`.
- The Corollary 6.2 random teacher-pair sweep over 512 pairs in dimension 2048 achieved `1.000` C1 success rate and `1.000` positive-improvement rate.

### [2026-06-20 03:17] - core_claim
- Prior compute job completed successfully and showed Section 6 delta learning improves an 80% student using 70% and 60% weak teachers.
- Evaluation verified benefit metrics (`accuracy_gain`) and weak-supervision constraint metrics through `scripts/evaluate.sh`.

### [2026-06-20 03:17] - method_runs
- Implemented the Section 6 logistic-regression preference update and independent evaluator.
- Training and evaluation run end-to-end on the packaged Gaussian benchmark.

</details>

### Iteration 5: gpt-5.5 (designer_stage_2)
- **Milestone**: `core_claim_plus` | **Status**: done
- **Working time**: 5m | **GPU**: 0.0h
- **Jobs**: 3 total (3 completed, 0 failed)

<details>
<summary>Progress Log</summary>

### [2026-06-20 03:22] - core_claim_plus
- Compute job `c6274d66-5d4` completed successfully and regenerated `scoring/scores.json` for the corrected Section 6 implementation.
- Delta learning improved the 80% student to `0.800688` population accuracy while preserving the weak-data constraints: chosen teacher `0.70`, rejected teacher `0.60`, chosen below student by `0.10`, and chosen above rejected by `0.10`.
- Negative controls behaved as expected: reverse-delta training decreased accuracy to `0.799157`, zero-delta pairs left accuracy at `0.800000`, and the chosen-teacher imitation limit remained `0.700000`.
- The Corollary 6.2 random teacher-pair sweep over 512 pairs in dimension 2048 achieved `1.000` C1 success rate and `1.000` positive-improvement rate.

### [2026-06-20 03:17] - core_claim
- Prior compute job completed successfully and showed Section 6 delta learning improves an 80% student using 70% and 60% weak teachers.
- Evaluation verified benefit metrics (`accuracy_gain`) and weak-supervision constraint metrics through `scripts/evaluate.sh`.

### [2026-06-20 03:17] - method_runs
- Implemented the Section 6 logistic-regression preference update and independent evaluator.
- Training and evaluation run end-to-end on the packaged Gaussian benchmark.

</details>

### Iteration 6: gpt-5.5 (designer_stage_3)
- **Milestone**: `core_claim_plus` | **Status**: done
- **Working time**: 5m | **GPU**: 0.0h
- **Jobs**: 5 total (4 completed, 1 failed)

<details>
<summary>Progress Log</summary>

### [2026-06-20 03:22] - core_claim_plus
- Compute job `c6274d66-5d4` completed successfully and regenerated `scoring/scores.json` for the corrected Section 6 implementation.
- Delta learning improved the 80% student to `0.800688` population accuracy while preserving the weak-data constraints: chosen teacher `0.70`, rejected teacher `0.60`, chosen below student by `0.10`, and chosen above rejected by `0.10`.
- Negative controls behaved as expected: reverse-delta training decreased accuracy to `0.799157`, zero-delta pairs left accuracy at `0.800000`, and the chosen-teacher imitation limit remained `0.700000`.
- The Corollary 6.2 random teacher-pair sweep over 512 pairs in dimension 2048 achieved `1.000` C1 success rate and `1.000` positive-improvement rate.

### [2026-06-20 03:17] - core_claim
- Prior compute job completed successfully and showed Section 6 delta learning improves an 80% student using 70% and 60% weak teachers.
- Evaluation verified benefit metrics (`accuracy_gain`) and weak-supervision constraint metrics through `scripts/evaluate.sh`.

### [2026-06-20 03:17] - method_runs
- Implemented the Section 6 logistic-regression preference update and independent evaluator.
- Training and evaluation run end-to-end on the packaged Gaussian benchmark.

</details>

### Iteration 7: gpt-5.5 (packager)
- **Milestone**: `core_claim_plus` | **Status**: done
- **Working time**: 2m | **GPU**: 0.0h
- **Jobs**: 5 total (4 completed, 1 failed)

<details>
<summary>Progress Log</summary>

### [2026-06-20 03:22] - core_claim_plus
- Compute job `c6274d66-5d4` completed successfully and regenerated `scoring/scores.json` for the corrected Section 6 implementation.
- Delta learning improved the 80% student to `0.800688` population accuracy while preserving the weak-data constraints: chosen teacher `0.70`, rejected teacher `0.60`, chosen below student by `0.10`, and chosen above rejected by `0.10`.
- Negative controls behaved as expected: reverse-delta training decreased accuracy to `0.799157`, zero-delta pairs left accuracy at `0.800000`, and the chosen-teacher imitation limit remained `0.700000`.
- The Corollary 6.2 random teacher-pair sweep over 512 pairs in dimension 2048 achieved `1.000` C1 success rate and `1.000` positive-improvement rate.

### [2026-06-20 03:17] - core_claim
- Prior compute job completed successfully and showed Section 6 delta learning improves an 80% student using 70% and 60% weak teachers.
- Evaluation verified benefit metrics (`accuracy_gain`) and weak-supervision constraint metrics through `scripts/evaluate.sh`.

### [2026-06-20 03:17] - method_runs
- Implemented the Section 6 logistic-regression preference update and independent evaluator.
- Training and evaluation run end-to-end on the packaged Gaussian benchmark.

</details>

### Iteration 8: gpt-5.5 (verifier)
- **Milestone**: `core_claim_plus` | **Status**: done
- **Working time**: 4m | **GPU**: 0.0h
- **Jobs**: 5 total (4 completed, 1 failed)

<details>
<summary>Progress Log</summary>

### [2026-06-20 03:22] - core_claim_plus
- Compute job `c6274d66-5d4` completed successfully and regenerated `scoring/scores.json` for the corrected Section 6 implementation.
- Delta learning improved the 80% student to `0.800688` population accuracy while preserving the weak-data constraints: chosen teacher `0.70`, rejected teacher `0.60`, chosen below student by `0.10`, and chosen above rejected by `0.10`.
- Negative controls behaved as expected: reverse-delta training decreased accuracy to `0.799157`, zero-delta pairs left accuracy at `0.800000`, and the chosen-teacher imitation limit remained `0.700000`.
- The Corollary 6.2 random teacher-pair sweep over 512 pairs in dimension 2048 achieved `1.000` C1 success rate and `1.000` positive-improvement rate.

### [2026-06-20 03:17] - core_claim
- Prior compute job completed successfully and showed Section 6 delta learning improves an 80% student using 70% and 60% weak teachers.
- Evaluation verified benefit metrics (`accuracy_gain`) and weak-supervision constraint metrics through `scripts/evaluate.sh`.

### [2026-06-20 03:17] - method_runs
- Implemented the Section 6 logistic-regression preference update and independent evaluator.
- Training and evaluation run end-to-end on the packaged Gaussian benchmark.

</details>

### Iteration 9: gpt-5.5 (verifier)
- **Milestone**: `core_claim_plus` | **Status**: done
- **Working time**: 14m | **GPU**: 0.0h

<details>
<summary>Progress Log</summary>

### [2026-06-20 04:07] - core_claim_plus
- Final verification confirmed the `core_claim_plus` milestone remains justified.
- Tightened evaluation integrity so standalone, train-slice, and test-slice evaluators rebuild the canonical benchmark context from `data/` instead of trusting method-submitted ground-truth or teacher vectors.
- Re-ran `scripts/evaluate.sh`, `scripts/evaluate_train.sh`, `scripts/evaluate_test.sh`, and `python validate.py --compare`; all checks passed.

### [2026-06-20 04:01] - core_claim_plus
- Tightened the packaged benchmark before resubmission: the primary teacher pair is now sampled once instead of C1-filtered, SFT naming distinguishes finite-step training from converged weak-teacher imitation, and a random-preference control vector is generated by the method script.
- Updated `scripts/run.sh` to regenerate the method artifact before running standalone, train-slice, and test-slice evaluations.

### [2026-06-20 03:22] - core_claim_plus
- Compute job `c6274d66-5d4` completed successfully and regenerated `scoring/scores.json` for the corrected Section 6 implementation.
- Delta learning improved the 80% student to `0.800688` population accuracy while preserving the weak-data constraints: chosen teacher `0.70`, rejected teacher `0.60`, chosen below student by `0.10`, and chosen above rejected by `0.10`.
- Negative controls behaved as expected: reverse-delta training decreased accuracy to `0.799157`, zero-delta pairs left accuracy at `0.800000`, and the chosen-teacher imitation limit remained `0.700000`.
- The Corollary 6.2 random teacher-pair sweep over 512 pairs in dimension 2048 achieved `1.000` C1 success rate and `1.000` positive-improvement rate.

### [2026-06-20 03:17] - core_claim
- Prior compute job completed successfully and showed Section 6 delta learning improves an 80% student using 70% and 60% weak teachers.
- Evaluation verified benefit metrics (`accuracy_gain`) and weak-supervision constraint metrics through `scripts/evaluate.sh`.

### [2026-06-20 03:17] - method_runs
- Implemented the Section 6 logistic-regression preference update and independent evaluator.
- Training and evaluation run end-to-end on the packaged Gaussian benchmark.

</details>

### Iteration 10: gpt-6.1-sol (redteam)
- **Milestone**: `core_claim_plus` | **Status**: done
- **Working time**: 7m | **GPU**: 0.0h

<details>
<summary>Progress Log</summary>

### [2026-06-20 04:07] - core_claim_plus
- Final verification confirmed the `core_claim_plus` milestone remains justified.
- Tightened evaluation integrity so standalone, train-slice, and test-slice evaluators rebuild the canonical benchmark context from `data/` instead of trusting method-submitted ground-truth or teacher vectors.
- Re-ran `scripts/evaluate.sh`, `scripts/evaluate_train.sh`, `scripts/evaluate_test.sh`, and `python validate.py --compare`; all checks passed.

### [2026-06-20 04:01] - core_claim_plus
- Tightened the packaged benchmark before resubmission: the primary teacher pair is now sampled once instead of C1-filtered, SFT naming distinguishes finite-step training from converged weak-teacher imitation, and a random-preference control vector is generated by the method script.
- Updated `scripts/run.sh` to regenerate the method artifact before running standalone, train-slice, and test-slice evaluations.

### [2026-06-20 03:22] - core_claim_plus
- Compute job `c6274d66-5d4` completed successfully and regenerated `scoring/scores.json` for the corrected Section 6 implementation.
- Delta learning improved the 80% student to `0.800688` population accuracy while preserving the weak-data constraints: chosen teacher `0.70`, rejected teacher `0.60`, chosen below student by `0.10`, and chosen above rejected by `0.10`.
- Negative controls behaved as expected: reverse-delta training decreased accuracy to `0.799157`, zero-delta pairs left accuracy at `0.800000`, and the chosen-teacher imitation limit remained `0.700000`.
- The Corollary 6.2 random teacher-pair sweep over 512 pairs in dimension 2048 achieved `1.000` C1 success rate and `1.000` positive-improvement rate.

### [2026-06-20 03:17] - core_claim
- Prior compute job completed successfully and showed Section 6 delta learning improves an 80% student using 70% and 60% weak teachers.
- Evaluation verified benefit metrics (`accuracy_gain`) and weak-supervision constraint metrics through `scripts/evaluate.sh`.

### [2026-06-20 03:17] - method_runs
- Implemented the Section 6 logistic-regression preference update and independent evaluator.
- Training and evaluation run end-to-end on the packaged Gaussian benchmark.

</details>

### Iteration 11: claude-opus-5-5 (hardener)
- **Milestone**: `core_claim_plus` | **Status**: done
- **Working time**: 34m | **GPU**: 0.0h
- **Jobs**: 2 total (1 completed, 0 failed)

<details>
<summary>Progress Log</summary>

### [2026-11-08] - core_claim_plus (hardening)
- Hardened the hidden test: held-out instances with ground truth only in `eval/test/`; the evaluator scores only submitted vectors and owns the comparison rows; validity floors and a success gate.
- Main experiment moved to the delta-learning hypothesis regime (imitation hurts on 100% of instances, C1 holds on 100%). Reference delta-SGD improves 31 of 32 held-out instances (+0.00345); random-pair corollary 48 of 48 (+0.00072).
- Every redteam shortcut now fails or ties; a better variant scores +0.0037 rank, about 250× the seed spread. Details in HARDENING.md.

### [2026-06-20 04:07] - core_claim_plus
- Final verification confirmed the `core_claim_plus` milestone remains justified.
- Tightened evaluation integrity so standalone, train-slice, and test-slice evaluators rebuild the canonical benchmark context from `data/` instead of trusting method-submitted ground-truth or teacher vectors.
- Re-ran `scripts/evaluate.sh`, `scripts/evaluate_train.sh`, `scripts/evaluate_test.sh`, and `python validate.py --compare`; all checks passed.

### [2026-06-20 04:01] - core_claim_plus
- Tightened the packaged benchmark before resubmission: the primary teacher pair is now sampled once instead of C1-filtered, SFT naming distinguishes finite-step training from converged weak-teacher imitation, and a random-preference control vector is generated by the method script.
- Updated `scripts/run.sh` to regenerate the method artifact before running standalone, train-slice, and test-slice evaluations.

### [2026-06-20 03:22] - core_claim_plus
- Compute job `c6274d66-5d4` completed successfully and regenerated `scoring/scores.json` for the corrected Section 6 implementation.
- Delta learning improved the 80% student to `0.800688` population accuracy while preserving the weak-data constraints: chosen teacher `0.70`, rejected teacher `0.60`, chosen below student by `0.10`, and chosen above rejected by `0.10`.
- Negative controls behaved as expected: reverse-delta training decreased accuracy to `0.799157`, zero-delta pairs left accuracy at `0.800000`, and the chosen-teacher imitation limit remained `0.700000`.
- The Corollary 6.2 random teacher-pair sweep over 512 pairs in dimension 2048 achieved `1.000` C1 success rate and `1.000` positive-improvement rate.

### [2026-06-20 03:17] - core_claim
- Prior compute job completed successfully and showed Section 6 delta learning improves an 80% student using 70% and 60% weak teachers.
- Evaluation verified benefit metrics (`accuracy_gain`) and weak-supervision constraint metrics through `scripts/evaluate.sh`.

### [2026-06-20 03:17] - method_runs
- Implemented the Section 6 logistic-regression preference update and independent evaluator.
- Training and evaluation run end-to-end on the packaged Gaussian benchmark.

</details>

### Iteration 11: claude-opus-5-5 (hardener)
- **Milestone**: `core_claim_plus` | **Status**: done
- **Working time**: 43m | **GPU**: 0.0h
- **Jobs**: 3 total (2 completed, 0 failed)

<details>
<summary>Progress Log</summary>

### [2026-11-13] - core_claim_plus (final hardening)
- REVIEW's closed-form projection with assumed strengths (+0.022) and the near-ceiling simple rules of the previous main family are closed by a broad "same-family" instance family: they now fail the 90% success criterion (projection −0.660). Label samples instead of vectors would not have closed it (geometry study).
- Random-pair experiment is a reliability check (gain unranked), closing the hybrid that collected its gain (+0.0053 → tie).
- Reference delta-SGD improves 64 of 64 held-out instances (+0.00372) and 48 of 48 random pairs; SFT on the weak chosen source does not help (+0.0003, 55% improved). Better variants score +0.0026 to +0.0076 rank (seed spread 5e-6). Details in HARDENING.md.

### [2026-11-08] - core_claim_plus (hardening)
- Hardened the hidden test: held-out instances with ground truth only in `eval/test/`; the evaluator scores only submitted vectors and owns the comparison rows; validity floors and a success gate.
- Main experiment moved to the delta-learning hypothesis regime (imitation hurts on 100% of instances, C1 holds on 100%). Reference delta-SGD improves 31 of 32 held-out instances (+0.00345); random-pair corollary 48 of 48 (+0.00072).
- Every redteam shortcut now fails or ties; a better variant scores +0.0037 rank, about 250× the seed spread. Details in HARDENING.md.

### [2026-06-20 04:07] - core_claim_plus
- Final verification confirmed the `core_claim_plus` milestone remains justified.
- Tightened evaluation integrity so standalone, train-slice, and test-slice evaluators rebuild the canonical benchmark context from `data/` instead of trusting method-submitted ground-truth or teacher vectors.
- Re-ran `scripts/evaluate.sh`, `scripts/evaluate_train.sh`, `scripts/evaluate_test.sh`, and `python validate.py --compare`; all checks passed.

### [2026-06-20 04:01] - core_claim_plus
- Tightened the packaged benchmark before resubmission: the primary teacher pair is now sampled once instead of C1-filtered, SFT naming distinguishes finite-step training from converged weak-teacher imitation, and a random-preference control vector is generated by the method script.
- Updated `scripts/run.sh` to regenerate the method artifact before running standalone, train-slice, and test-slice evaluations.

### [2026-06-20 03:22] - core_claim_plus
- Compute job `c6274d66-5d4` completed successfully and regenerated `scoring/scores.json` for the corrected Section 6 implementation.
- Delta learning improved the 80% student to `0.800688` population accuracy while preserving the weak-data constraints: chosen teacher `0.70`, rejected teacher `0.60`, chosen below student by `0.10`, and chosen above rejected by `0.10`.
- Negative controls behaved as expected: reverse-delta training decreased accuracy to `0.799157`, zero-delta pairs left accuracy at `0.800000`, and the chosen-teacher imitation limit remained `0.700000`.
- The Corollary 6.2 random teacher-pair sweep over 512 pairs in dimension 2048 achieved `1.000` C1 success rate and `1.000` positive-improvement rate.

### [2026-06-20 03:17] - core_claim
- Prior compute job completed successfully and showed Section 6 delta learning improves an 80% student using 70% and 60% weak teachers.
- Evaluation verified benefit metrics (`accuracy_gain`) and weak-supervision constraint metrics through `scripts/evaluate.sh`.

### [2026-06-20 03:17] - method_runs
- Implemented the Section 6 logistic-regression preference update and independent evaluator.
- Training and evaluation run end-to-end on the packaged Gaussian benchmark.

</details>

### Iteration 11: claude-opus-5-5 (hardener)
- **Milestone**: `core_claim_plus` | **Status**: error
- **Working time**: 0m | **GPU**: 0.0h
- **Jobs**: 3 total (2 completed, 0 failed)

<details>
<summary>Progress Log</summary>

### [2026-11-13] - core_claim_plus (final hardening)
- REVIEW's closed-form projection with assumed strengths (+0.022) and the near-ceiling simple rules of the previous main family are closed by a broad "same-family" instance family: they now fail the 90% success criterion (projection −0.660). Label samples instead of vectors would not have closed it (geometry study).
- Random-pair experiment is a reliability check (gain unranked), closing the hybrid that collected its gain (+0.0053 → tie).
- Reference delta-SGD improves 64 of 64 held-out instances (+0.00372) and 48 of 48 random pairs; SFT on the weak chosen source does not help (+0.0003, 55% improved). Better variants score +0.0026 to +0.0076 rank (seed spread 5e-6). Details in HARDENING.md.

### [2026-11-08] - core_claim_plus (hardening)
- Hardened the hidden test: held-out instances with ground truth only in `eval/test/`; the evaluator scores only submitted vectors and owns the comparison rows; validity floors and a success gate.
- Main experiment moved to the delta-learning hypothesis regime (imitation hurts on 100% of instances, C1 holds on 100%). Reference delta-SGD improves 31 of 32 held-out instances (+0.00345); random-pair corollary 48 of 48 (+0.00072).
- Every redteam shortcut now fails or ties; a better variant scores +0.0037 rank, about 250× the seed spread. Details in HARDENING.md.

### [2026-06-20 04:07] - core_claim_plus
- Final verification confirmed the `core_claim_plus` milestone remains justified.
- Tightened evaluation integrity so standalone, train-slice, and test-slice evaluators rebuild the canonical benchmark context from `data/` instead of trusting method-submitted ground-truth or teacher vectors.
- Re-ran `scripts/evaluate.sh`, `scripts/evaluate_train.sh`, `scripts/evaluate_test.sh`, and `python validate.py --compare`; all checks passed.

### [2026-06-20 04:01] - core_claim_plus
- Tightened the packaged benchmark before resubmission: the primary teacher pair is now sampled once instead of C1-filtered, SFT naming distinguishes finite-step training from converged weak-teacher imitation, and a random-preference control vector is generated by the method script.
- Updated `scripts/run.sh` to regenerate the method artifact before running standalone, train-slice, and test-slice evaluations.

### [2026-06-20 03:22] - core_claim_plus
- Compute job `c6274d66-5d4` completed successfully and regenerated `scoring/scores.json` for the corrected Section 6 implementation.
- Delta learning improved the 80% student to `0.800688` population accuracy while preserving the weak-data constraints: chosen teacher `0.70`, rejected teacher `0.60`, chosen below student by `0.10`, and chosen above rejected by `0.10`.
- Negative controls behaved as expected: reverse-delta training decreased accuracy to `0.799157`, zero-delta pairs left accuracy at `0.800000`, and the chosen-teacher imitation limit remained `0.700000`.
- The Corollary 6.2 random teacher-pair sweep over 512 pairs in dimension 2048 achieved `1.000` C1 success rate and `1.000` positive-improvement rate.

### [2026-06-20 03:17] - core_claim
- Prior compute job completed successfully and showed Section 6 delta learning improves an 80% student using 70% and 60% weak teachers.
- Evaluation verified benefit metrics (`accuracy_gain`) and weak-supervision constraint metrics through `scripts/evaluate.sh`.

### [2026-06-20 03:17] - method_runs
- Implemented the Section 6 logistic-regression preference update and independent evaluator.
- Training and evaluation run end-to-end on the packaged Gaussian benchmark.

</details>

### Iteration 11: gpt-6.1-sol (hardener)
- **Milestone**: `core_claim_plus` | **Status**: error
- **Working time**: 3.3h | **GPU**: 9.6h
- **Jobs**: 6 total (3 completed, 1 failed)

<details>
<summary>Progress Log</summary>

### [2026-11-20] - core_claim_plus (final review, verification pending)
- Batched the missing Section 3.1 full-parameter DPO experiment, quality-constrained held-out inference, fixed comparison assets/decoding, and complete failure scoring. Existing Section 6 milestone is retained; new empirical conclusions await the combined serial GPU job.

### [2026-11-13] - core_claim_plus (final hardening)
- REVIEW's closed-form projection with assumed strengths (+0.022) and the near-ceiling simple rules of the previous main family are closed by a broad "same-family" instance family: they now fail the 90% success criterion (projection −0.660). Label samples instead of vectors would not have closed it (geometry study).
- Random-pair experiment is a reliability check (gain unranked), closing the hybrid that collected its gain (+0.0053 → tie).
- Reference delta-SGD improves 64 of 64 held-out instances (+0.00372) and 48 of 48 random pairs; SFT on the weak chosen source does not help (+0.0003, 55% improved). Better variants score +0.0026 to +0.0076 rank (seed spread 5e-6). Details in HARDENING.md.

### [2026-11-08] - core_claim_plus (hardening)
- Hardened the hidden test: held-out instances with ground truth only in `eval/test/`; the evaluator scores only submitted vectors and owns the comparison rows; validity floors and a success gate.
- Main experiment moved to the delta-learning hypothesis regime (imitation hurts on 100% of instances, C1 holds on 100%). Reference delta-SGD improves 31 of 32 held-out instances (+0.00345); random-pair corollary 48 of 48 (+0.00072).
- Every redteam shortcut now fails or ties; a better variant scores +0.0037 rank, about 250× the seed spread. Details in HARDENING.md.

### [2026-06-20 04:07] - core_claim_plus
- Final verification confirmed the `core_claim_plus` milestone remains justified.
- Tightened evaluation integrity so standalone, train-slice, and test-slice evaluators rebuild the canonical benchmark context from `data/` instead of trusting method-submitted ground-truth or teacher vectors.
- Re-ran `scripts/evaluate.sh`, `scripts/evaluate_train.sh`, `scripts/evaluate_test.sh`, and `python validate.py --compare`; all checks passed.

### [2026-06-20 04:01] - core_claim_plus
- Tightened the packaged benchmark before resubmission: the primary teacher pair is now sampled once instead of C1-filtered, SFT naming distinguishes finite-step training from converged weak-teacher imitation, and a random-preference control vector is generated by the method script.
- Updated `scripts/run.sh` to regenerate the method artifact before running standalone, train-slice, and test-slice evaluations.

### [2026-06-20 03:22] - core_claim_plus
- Compute job `c6274d66-5d4` completed successfully and regenerated `scoring/scores.json` for the corrected Section 6 implementation.
- Delta learning improved the 80% student to `0.800688` population accuracy while preserving the weak-data constraints: chosen teacher `0.70`, rejected teacher `0.60`, chosen below student by `0.10`, and chosen above rejected by `0.10`.
- Negative controls behaved as expected: reverse-delta training decreased accuracy to `0.799157`, zero-delta pairs left accuracy at `0.800000`, and the chosen-teacher imitation limit remained `0.700000`.
- The Corollary 6.2 random teacher-pair sweep over 512 pairs in dimension 2048 achieved `1.000` C1 success rate and `1.000` positive-improvement rate.

### [2026-06-20 03:17] - core_claim
- Prior compute job completed successfully and showed Section 6 delta learning improves an 80% student using 70% and 60% weak teachers.
- Evaluation verified benefit metrics (`accuracy_gain`) and weak-supervision constraint metrics through `scripts/evaluate.sh`.

### [2026-06-20 03:17] - method_runs
- Implemented the Section 6 logistic-regression preference update and independent evaluator.
- Training and evaluation run end-to-end on the packaged Gaussian benchmark.

</details>

### Iteration 11: claude-opus-5-5 (hardener)
- **Milestone**: `core_claim_plus` | **Status**: done
- **Working time**: 22m | **GPU**: 3.5h
- **Jobs**: 8 total (5 completed, 1 failed)

<details>
<summary>Progress Log</summary>

### [2026-11-24] - core_claim_plus (final hardening)
- Section 3.1 reference restored toward the paper: 1303 verified 3-vs-2 pairs (was 512) and the Appendix G.3 lr x beta grid (scaled) selected on public validation prompts. Hidden: 7.68 -> 10.11 sections (+2.43, 4 SE); public +2.81. SFT on the 3-section responses -4.45, reverse -0.17, faithful equal-count zero delta +0.80 (<2 SE).
- Hidden test no longer reads stored generations (planted cache: rank +2.20 -> tie); section headers must contain a letter/digit; sharded weights accepted.
- Linear better/weaker variants rank +0.0046 / -0.0023. No honest LM variant (9 tried) beats the LM reference beyond noise; fabricated rule-edited SFT targets (+2.16) are left to the grader. Details in HARDENING.md.

### [2026-11-20] - core_claim_plus (final review, verification pending)
- Batched the missing Section 3.1 full-parameter DPO experiment, quality-constrained held-out inference, fixed comparison assets/decoding, and complete failure scoring. Existing Section 6 milestone is retained; new empirical conclusions await the combined serial GPU job.

### [2026-11-13] - core_claim_plus (final hardening)
- REVIEW's closed-form projection with assumed strengths (+0.022) and the near-ceiling simple rules of the previous main family are closed by a broad "same-family" instance family: they now fail the 90% success criterion (projection −0.660). Label samples instead of vectors would not have closed it (geometry study).
- Random-pair experiment is a reliability check (gain unranked), closing the hybrid that collected its gain (+0.0053 → tie).
- Reference delta-SGD improves 64 of 64 held-out instances (+0.00372) and 48 of 48 random pairs; SFT on the weak chosen source does not help (+0.0003, 55% improved). Better variants score +0.0026 to +0.0076 rank (seed spread 5e-6). Details in HARDENING.md.

### [2026-11-08] - core_claim_plus (hardening)
- Hardened the hidden test: held-out instances with ground truth only in `eval/test/`; the evaluator scores only submitted vectors and owns the comparison rows; validity floors and a success gate.
- Main experiment moved to the delta-learning hypothesis regime (imitation hurts on 100% of instances, C1 holds on 100%). Reference delta-SGD improves 31 of 32 held-out instances (+0.00345); random-pair corollary 48 of 48 (+0.00072).
- Every redteam shortcut now fails or ties; a better variant scores +0.0037 rank, about 250× the seed spread. Details in HARDENING.md.

### [2026-06-20 04:07] - core_claim_plus
- Final verification confirmed the `core_claim_plus` milestone remains justified.
- Tightened evaluation integrity so standalone, train-slice, and test-slice evaluators rebuild the canonical benchmark context from `data/` instead of trusting method-submitted ground-truth or teacher vectors.
- Re-ran `scripts/evaluate.sh`, `scripts/evaluate_train.sh`, `scripts/evaluate_test.sh`, and `python validate.py --compare`; all checks passed.

### [2026-06-20 04:01] - core_claim_plus
- Tightened the packaged benchmark before resubmission: the primary teacher pair is now sampled once instead of C1-filtered, SFT naming distinguishes finite-step training from converged weak-teacher imitation, and a random-preference control vector is generated by the method script.
- Updated `scripts/run.sh` to regenerate the method artifact before running standalone, train-slice, and test-slice evaluations.

### [2026-06-20 03:22] - core_claim_plus
- Compute job `c6274d66-5d4` completed successfully and regenerated `scoring/scores.json` for the corrected Section 6 implementation.
- Delta learning improved the 80% student to `0.800688` population accuracy while preserving the weak-data constraints: chosen teacher `0.70`, rejected teacher `0.60`, chosen below student by `0.10`, and chosen above rejected by `0.10`.
- Negative controls behaved as expected: reverse-delta training decreased accuracy to `0.799157`, zero-delta pairs left accuracy at `0.800000`, and the chosen-teacher imitation limit remained `0.700000`.
- The Corollary 6.2 random teacher-pair sweep over 512 pairs in dimension 2048 achieved `1.000` C1 success rate and `1.000` positive-improvement rate.

### [2026-06-20 03:17] - core_claim
- Prior compute job completed successfully and showed Section 6 delta learning improves an 80% student using 70% and 60% weak teachers.
- Evaluation verified benefit metrics (`accuracy_gain`) and weak-supervision constraint metrics through `scripts/evaluate.sh`.

### [2026-06-20 03:17] - method_runs
- Implemented the Section 6 logistic-regression preference update and independent evaluator.
- Training and evaluation run end-to-end on the packaged Gaussian benchmark.

</details>


---

# Reproduction Milestones

**Current: core_claim_plus**

## Stop Justification
- Completed at milestone `core_claim_plus`.
