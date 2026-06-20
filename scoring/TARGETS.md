# Evaluation Targets

## Primary: logistic_delta_learning
Tests whether a learner improves in the high-dimensional weak-supervision setting while using only teachers that are weaker than the learner.
- **Metric**: `accuracy_gain` (higher is better)
- **Run**: `bash scripts/evaluate.sh checkpoints/logistic_delta/artifacts.json`

## Constraint: logistic_delta_learning
Verifies that the supervision sources remain weaker than the initial student, so the result cannot be explained by simply imitating a stronger teacher.
- **Metrics**: `chosen_below_student_margin`, `chosen_above_rejected_margin`
- **Run**: `bash scripts/evaluate.sh checkpoints/logistic_delta/artifacts.json`

## Ablations: logistic_delta_learning
Checks that the improvement depends on the preference delta rather than generic training on weak labels.
- **Methods**: `sft_converged_on_chosen`, `finite_step_sft_on_chosen`, `teacher_imitation_limit`, `reverse_delta`, `zero_delta`, `random_delta`
- **Metric**: `accuracy_gain`
- **Run**: `bash scripts/evaluate.sh checkpoints/logistic_delta/artifacts.json`

## Primary: teacher_pair_success_rate
Tests the high-dimensional probability claim from Corollary 6.2 / Remark 6.2 by sampling random weak teacher pairs.
- **Primary metric**: `mean_population_ray_gain`
- **Diagnostics**: `condition_c1_success_rate`, `improved_pair_rate`
- **Run**: `bash scripts/evaluate.sh checkpoints/logistic_delta/artifacts.json`
