# Evaluation

## Metrics

For the packaged Section 6 benchmark, evaluation uses population 0-1 accuracy for a linear classifier under isotropic Gaussian inputs. This is computed analytically from the angle between a submitted parameter vector and the hidden ground-truth separator:

`accuracy = 1 - arccos(cos(theta, theta_star)) / pi`.

The primary metric is `accuracy_gain`, the change in population accuracy from the initial student. Higher is better.

Constraint metrics include `chosen_below_student_margin` and `chosen_above_rejected_margin`. They verify that the chosen teacher is weaker than the initial student but stronger than the rejected teacher; otherwise the setting no longer tests learning from a weak-over-weaker delta.

The expanded corollary experiment also reports `condition_c1_success_rate` and `improved_pair_rate` over random teacher pairs in dimension 2048.

## Baselines and Targets

The benchmark includes an initial stronger student and two weaker teachers. A supervised weak-teacher baseline is included to test whether directly imitating the better weak teacher fails to improve the initial student. Good results show positive `accuracy_gain` while keeping both teacher accuracies below the initial student.

## Evaluation Protocol

Run `scripts/evaluate.sh` on a saved artifact containing the candidate parameter vectors and the ground-truth vector. The evaluator reads only the artifact and writes `scoring/scores.json`. It must not regenerate training data or call code under `method/`.
