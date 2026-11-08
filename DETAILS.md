# Overview

- **Paper ID:** 2507.06187
- **Title:** The Delta Learning Hypothesis: Preference Tuning on Weak Data can Yield Strong Gains
- **Domain:** Language-model post-training / weak supervision
- **TL;DR:** The paper argues that preference tuning can learn from the relative quality gap between weak and weaker data, even when direct imitation of the weak data hurts.

## Short Summary

The paper studies how to improve models when strong supervision is scarce. Its central hypothesis is that the delta between paired weak examples can provide useful training signal despite low absolute example quality. Empirically, it tests this with DPO on weak-vs-weaker language-model responses and controlled settings; theoretically, it analyzes a logistic-regression setup where the teacher gap improves a stronger student. This workspace packages the Section 6 logistic-regression reproduction first, with scripts organized so richer LLM experiments can be added later.

## Key Results

- In the paper's UltraFeedback-Weak pilot, DPO improves average benchmark performance while SFT on the same weak chosen responses hurts.
- In the bold-section control, DPO on 3-section-over-2-section pairs increases generated sections far beyond either training response, while reversed or zero-delta controls do not.
- In the paper's main Tulu experiment, weak preference data from Qwen 2.5 3B over 1.5B matches the strongly supervised Tulu 3 preference recipe on average.

---

# Problem Definition

## Research Question

Can a learner improve when the available supervision examples are individually weaker than the learner's current capability? The benchmark asks whether training signals can be extracted from weak data without requiring a teacher or dataset whose absolute quality exceeds the learner.

## Why It Matters

Strong supervision is often expensive, gated, or unavailable. A successful solution would make post-training useful in settings where only weak or noisy supervisors exist.

## Success Criteria

A successful system should improve the learner on the target task while using only supervision sources that are weaker than the initial learner. The evaluation must also verify the constraint that those supervision sources are indeed weaker, so improvements cannot be explained by simply imitating a stronger teacher.

---

# Paper's Method

## Key Contribution

The paper formulates the delta learning hypothesis: paired weak examples can provide an improvement direction through their relative quality gap, even when neither example is strong enough to improve a learner by direct imitation.

## Approach

In the language-model experiments, the paper constructs preference pairs where the chosen response comes from a weak model and the rejected response comes from an even weaker model. It then preference-tunes the learner with DPO, comparing against supervised finetuning on the chosen weak responses and against reversed or zero-delta controls.

This reproduction first implements the paper's Section 6 logistic-regression version of the same computation. A stronger initial student, a weak chosen teacher, and a weaker rejected teacher are represented by high-dimensional linear separators. For each Gaussian input, the teachers produce pseudo-labels. The learner is updated with the paper's preference loss, whose stochastic gradient is proportional to `(chosen_label - rejected_label) * x`, pushing toward the stronger weak teacher and away from the weaker one.

The implementation also samples random teacher pairs at the paper's Remark 6.2 strengths (80% student, 70% chosen teacher, 60% rejected teacher) to estimate how often Condition C1 holds in high dimension, matching the corollary that most such pairs are useful.

## Main Claims

Primary claim: a learner can improve from a quality delta between weak and weaker supervision sources, without observing individually stronger examples.

Constraint claim: direct supervised training on the weak chosen examples is not sufficient and can hurt when the chosen teacher is weaker than the learner.

Secondary claims in the full paper include the phenomenon on controlled bold-section generation, semantic weak-vs-weaker LLM outputs, and large-scale Tulu-style post-training.

---

# Evaluation

## Metrics

For the packaged benchmark, evaluation uses population 0-1 accuracy for a linear classifier under isotropic Gaussian inputs. This is computed analytically from the angle between a submitted parameter vector and the ground-truth separator:

`accuracy = 1 - arccos(cos(theta, theta_star)) / pi`.

The primary metric is `accuracy_gain`, the change in population accuracy from the initial student. Higher is better.

Constraint metrics include `chosen_below_student_margin` and `chosen_above_rejected_margin`. They verify that the better supervision source is weaker than the initial learner but stronger than the worse supervision source; otherwise the setting no longer tests improvement from weak supervision.

The expanded reliability experiment also reports `condition_c1_success_rate` and `improved_pair_rate` over random weak-source pairs in dimension 2048.

## Baselines and Targets

The benchmark includes an initial learner and two weaker supervision sources. A direct-imitation baseline is included to test whether copying the better weak source explains the result. Good results show positive `accuracy_gain` while keeping both source accuracies below the initial learner.

## Evaluation Protocol

Run `scripts/evaluate.sh` on a saved artifact containing the candidate parameter vectors. The evaluator reconstructs the canonical benchmark context from `data/`, reads submitted vectors from the artifact, and writes `scoring/scores.json`. It must not call code under `method/`.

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


---

# Reproduction Milestones

**Current: core_claim_plus**

## Stop Justification
- Completed at milestone `core_claim_plus`.
