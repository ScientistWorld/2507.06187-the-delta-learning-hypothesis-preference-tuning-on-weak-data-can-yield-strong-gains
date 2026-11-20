# Overview

- **Paper ID:** 2507.06187
- **Title:** The Delta Learning Hypothesis: Preference Tuning on Weak Data can Yield Strong Gains
- **Domain:** Language-model post-training / weak supervision
- **TL;DR:** The paper argues that preference tuning can learn from the relative quality gap between weak and weaker data, even when direct imitation of the weak data hurts.

## Short Summary

The paper studies how to improve models when strong supervision is scarce. Its central hypothesis is that the delta between paired weak examples can provide useful training signal despite low absolute example quality. Empirically, it tests this with DPO on weak-vs-weaker language-model responses and controlled settings; theoretically, it analyzes a logistic-regression setup where the teacher gap improves a stronger student. This workspace packages the Section 6 logistic-regression reproduction as a held-out benchmark: many problem instances with hidden ground truth, in two regimes (same-family weak sources whose errors overlap with the learner's to an unknown degree, where imitating the better source does not help; and the paper's random weak-source pairs, used as a reliability check).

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

The paper's LLM experiments (UltraFeedback-weak, bold-section control, semantic delta, Tulu 3 post-training) are not reproduced. In the paper's random-teacher geometry (errors independent of the student's), imitation of a weak teacher also improves the student in high dimension, so the benchmark's main experiment uses "same-family" teachers: each teacher's error overlaps with the student's own error to an unknown degree (the weaker teacher at least as much, which keeps Condition C1 true) and with an error the two teachers share, at broadly varying strengths. In this regime imitation of the chosen teacher does not help on average while the delta does. The random-teacher geometry is kept as the second experiment, which checks the reliability claim of Corollary 6.2 / Remark 6.2.

The delta-learning update and its Theorem 6.1 training length are unchanged from the paper. Only the instance families were changed in the final hardening; see `HARDENING.md`.

---

# Evaluation

## Instances

- `data/instances/train.json` — visible development instances (32 same-family, 24 independent-pair), including `theta_star` and the true per-instance accuracies.
- `data/instances/test_inputs.json` — held-out instances (64 same-family, 48 independent-pair): `theta_0`, `theta_c`, `theta_r` only. Their ground truth lives with the hidden evaluator.

Every instance has its own random dense `theta_star`, so nothing transfers between instances except the method. Load either split with `data.logistic_delta.load_split("train" | "test")` (vectors are stored as base64 little-endian float32).

## What a method submits

A method directory `checkpoints/<name>/` containing

- `outputs_train.json` and `outputs_test.json`, each `{"outputs": {"<instance id>": [2048 numbers], ...}}` with one classifier per instance of that split.

Nothing else in the directory is read. Every directory under `checkpoints/` with an outputs file becomes one result row named after the directory.

## Metrics

For each instance the evaluator computes the analytic population 0-1 accuracy of the submitted classifier under `x ~ N(0, I)`, using all coordinates:

`accuracy = 1 - arccos(cos(theta, theta_star)) / pi`

and its gain over the evaluator's own copy of the initial learner. Per experiment and row:

| metric | meaning | rank coefficient: `logistic_delta_learning` | rank coefficient: `teacher_pair_success_rate` |
| --- | --- | --- | --- |
| `accuracy_gain` | mean gain over instances | 1.0 (primary) | 0.0 (reported only) |
| `population_accuracy` | mean accuracy (reported) | 0.0 | 0.0 |
| `improved_instance_rate` / `improved_pair_rate` | fraction of instances with gain > 1e-6 | 0.01 | 0.01 (primary) |
| `success_criterion_met` | 1 if all outputs are valid, mean gain > 0 and ≥ 90% of instances improve | 1.0 | 1.0 |

Experiment weights: `logistic_delta_learning` (same-family sources) 0.65, `teacher_pair_success_rate` (independent random pairs) 0.35. Rank = Σ weight × coefficient × (metric − reference metric). Because `success_criterion_met` carries coefficient 1.0, a run that fails the criterion in an experiment cannot outrank one that meets it through its other metrics. The independent-pair experiment is a reliability check: how large the gain is there does not count, only that the learner improves on at least 90% of pairs (and how often).

An output that is missing, not a list of 2048 finite numbers (NaN/Infinity rejected), or all zeros makes the whole row invalid for that experiment: it is scored with floor values (`accuracy_gain = -1`, accuracy 0, rate 0, success 0). Accuracy is scale invariant, so only the direction of a classifier matters.

## Baselines

The evaluator itself reports two fixed rows built from its own instances: `initial_student` (no change) and `sft_converged_on_chosen` (the better weak source itself, i.e. what direct imitation converges to). Packaged runs add a finite-step supervised baseline on the better source's labels and three controls with reversed, zero and random preference direction.

## Evaluation Protocol

- `bash scripts/evaluate.sh` / `bash scripts/evaluate_train.sh` — visible slice → `scoring/scores.json` / `scoring/scores_train.json`.
- `bash scripts/evaluate_test.sh` — held-out slice → `scoring/scores_test.json`; with no arguments it scores every method directory on disk.

The evaluators use only the Python standard library and never import `method/`. The scores metadata also reports evaluator-owned context per experiment (source accuracies, fraction of instances where the better source is below the learner, etc.).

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


---

# Reproduction Milestones

**Current: core_claim_plus**

## Stop Justification
- Completed at milestone `core_claim_plus`.
