# Reproduction Milestones

**Current: core_claim_plus**

## Progress Log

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

## Stop Justification
- Stopped at `core_claim_plus`: the packaged environment faithfully reproduces the paper's tractable Section 6 logistic-regression delta-learning theorem and adds the Corollary 6.2 random-pair high-probability setting. Reproducing the paper's full 3B-8B language-model DPO suite would require substantially more downloads and GPU time than the current budget.
