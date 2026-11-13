# Evaluation Targets

All targets are scored by `bash scripts/evaluate_test.sh` (held-out) and mirrored on the visible slice by `bash scripts/evaluate_train.sh`; a method is a directory `checkpoints/<name>/` with `outputs_train.json` / `outputs_test.json`.

## Primary: logistic_delta_learning
Improve the learner using only weak sources from its own "model family" (sources whose errors overlap with the learner's to an unknown degree).
- **Metric**: `accuracy_gain` (higher is better; mean over 64 held-out instances).
- **Paper target**: strictly positive gain (Theorem 6.1). Reference reproduction (held-out): +0.00372 accuracy, 64/64 instances improved (train: +0.00361, 32/32).

## Constraint: logistic_delta_learning
Reliable improvement with weak-only supervision.
- **Metrics**: `improved_instance_rate` (≥ 0.90 required) and `success_criterion_met` (must be 1: every output valid, positive mean gain, ≥ 90% of instances improved).
- The sources' weakness (both below the learner, better source above worse source) is fixed by the evaluator and reported in the scores metadata.

## Ablations: logistic_delta_learning
Shows the improvement does not come from generic training on weak labels.
- **Rows**: `initial_student`, `sft_converged_on_chosen` (evaluator-owned), `finite_step_sft_on_chosen`, `reverse_delta`, `zero_delta`, `random_delta`.
- **Expected and reproduced**: imitation of the better source does not help (finite SFT +0.0003 with 55% of instances improved; converged imitation −0.095); reversed preference lowers accuracy on every instance; zero and random preference do not improve. None meet the success criterion.

## Reliability check: teacher_pair_success_rate
Improve the learner across randomly drawn weak-source pairs (paper: Corollary 6.2 / Remark 6.2).
- **Metrics**: `improved_pair_rate` (primary; ≥ 0.90 required — paper: at least 90% of 70%/60% pairs improve an 80% learner for d > 2000) and `success_criterion_met` = 1.
- Reference: 48/48 pairs improved. `accuracy_gain` (+0.00058) is reported but not ranked.
