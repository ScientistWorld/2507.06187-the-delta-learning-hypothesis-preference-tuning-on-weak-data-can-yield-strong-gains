# Evaluation Targets

## Primary: logistic_delta_learning
Tests whether a learner improves in the high-dimensional weak-supervision setting while using only teachers that are weaker than the learner.
- **Metric**: `accuracy_gain` (higher is better)
- **Run**: `bash scripts/evaluate.sh checkpoints/logistic_delta/artifacts.json`

## Constraint: logistic_delta_learning
Verifies that the supervision sources remain weaker than the initial student, so the result cannot be explained by simply imitating a stronger teacher.
- **Metrics**: `chosen_teacher_accuracy`, `rejected_teacher_accuracy` (lower is better relative to the initial student)
- **Run**: `bash scripts/evaluate.sh checkpoints/logistic_delta/artifacts.json`
