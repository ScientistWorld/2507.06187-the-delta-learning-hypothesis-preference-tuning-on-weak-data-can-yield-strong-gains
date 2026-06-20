# Scientist Constraints

## Problem Instance
Use the provided high-dimensional Gaussian linear-classification problem with the same initial student and teacher-strength constraints. Changing the ground-truth distribution or making either teacher stronger than the initial student would sidestep the weak-supervision claim.

## Evaluation
Report `population_accuracy` and `accuracy_gain` using `scripts/evaluate.sh`. Do not replace the analytic population metric with a sampled metric unless the sampled metric is added as an extra diagnostic rather than the scored target.

## Data
No external labeled classification data may be added for this benchmark. The supervision must come from the provided weak and weaker teacher pseudo-label sources.

## Compliance Checklist
- [ ] Both teacher accuracies are below the initial student accuracy.
- [ ] The submitted scores are produced by `scripts/evaluate.sh`.
- [ ] No external labeled data is used.
- [ ] The evaluation artifact contains learned or computed parameter vectors, not hardcoded score values.
