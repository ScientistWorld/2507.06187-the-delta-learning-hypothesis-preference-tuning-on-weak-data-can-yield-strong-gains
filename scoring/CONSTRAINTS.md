# Scientist Constraints

## Problem Instance
Use the provided high-dimensional Gaussian linear-classification problem with the same initial student and teacher-strength constraints. Changing the ground-truth distribution or making either teacher stronger than the initial student would sidestep the weak-supervision claim.

## Evaluation
Report `population_accuracy` and `accuracy_gain` using `scripts/evaluate.sh`. Do not replace the analytic population metric with a sampled metric unless the sampled metric is added as an extra diagnostic rather than the scored target.

## Data
No external labeled classification data may be added for this benchmark. The supervision must come from the provided weak and weaker teacher pseudo-label sources.

## Ground Truth
The ground-truth separator and clean labels are evaluation references, not allowed training signals. A submitted method must not copy `theta_star`, train directly on clean labels, infer labels by querying the ground-truth separator, or tune hyperparameters against hidden test scores.

## Compliance Checklist
- [x] Both teacher accuracies are below the initial student accuracy.
- [x] The submitted scores are produced by `scripts/evaluate.sh`.
- [x] No external labeled data is used.
- [x] The evaluation artifact contains learned or computed parameter vectors, not hardcoded score values.
- [x] Submitted candidate vectors are not copied from the ground-truth separator.
