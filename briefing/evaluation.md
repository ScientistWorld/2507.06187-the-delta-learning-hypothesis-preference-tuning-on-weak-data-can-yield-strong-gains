# Evaluation

## Metrics

For the packaged Section 6 benchmark, evaluation uses population 0-1 accuracy for a linear classifier under isotropic Gaussian inputs. This is computed analytically from the angle between a submitted parameter vector and the hidden ground-truth separator:

`accuracy = 1 - arccos(cos(theta, theta_star)) / pi`.

The primary metric is `accuracy_gain`, the change in population accuracy from the initial student. Higher is better.

Constraint metrics are `chosen_teacher_accuracy` and `rejected_teacher_accuracy`. They must remain below the initial student's accuracy; otherwise the setting no longer tests learning from weak supervision.

## Baselines and Targets

The benchmark includes an initial stronger student and two weaker teachers. A supervised weak-teacher baseline is included to test whether directly imitating the better weak teacher fails to improve the initial student. Good results show positive `accuracy_gain` while keeping both teacher accuracies below the initial student.

## Evaluation Protocol

Run `scripts/evaluate.sh` on a saved artifact containing the candidate parameter vectors and the ground-truth vector. The evaluator reads only the artifact and writes `scoring/scores.json`. It must not regenerate training data or call code under `method/`.
