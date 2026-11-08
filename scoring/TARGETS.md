# Evaluation Targets

All targets are scored by `bash scripts/evaluate_test.sh` (held-out) and mirrored on the visible slice by `bash scripts/evaluate_train.sh`; a method is a directory `checkpoints/<name>/` with `outputs_train.json` / `outputs_test.json`.

## Primary: logistic_delta_learning
Improve the learner using only weak sources that share part of its error pattern.
- **Metric**: `accuracy_gain` (higher is better; mean over 32 held-out instances).
- **Paper target**: strictly positive gain (Theorem 6.1). Reference reproduction (held-out): +0.00345 accuracy, 31/32 instances improved; a train-tuned training length reaches +0.0087.

## Constraint: logistic_delta_learning
Reliable improvement with weak-only supervision.
- **Metrics**: `improved_instance_rate` (≥ 0.90 required) and `success_criterion_met` (must be 1: every output valid, positive mean gain, ≥ 90% of instances improved).
- The sources' weakness (both below the learner, better source above worse source) is fixed by the evaluator and reported in the scores metadata.

## Ablations: logistic_delta_learning
Shows the improvement does not come from generic training on weak labels.
- **Rows**: `initial_student`, `sft_converged_on_chosen` (evaluator-owned), `finite_step_sft_on_chosen`, `reverse_delta`, `zero_delta`, `random_delta`.
- **Expected**: imitation of the better source lowers accuracy; reversed preference lowers it; zero and random preference do not improve reliably. None meet the success criterion.

## Primary: teacher_pair_success_rate
Improve the learner across randomly drawn weak-source pairs (paper: Corollary 6.2 / Remark 6.2).
- **Metric**: `accuracy_gain` (mean over 48 held-out pairs). Reference: +0.00072, 48/48 pairs improved.
- **Constraint**: `improved_pair_rate` ≥ 0.90 (paper: at least 90% of 70%/60% pairs improve an 80% learner for d > 2000) and `success_criterion_met` = 1.
