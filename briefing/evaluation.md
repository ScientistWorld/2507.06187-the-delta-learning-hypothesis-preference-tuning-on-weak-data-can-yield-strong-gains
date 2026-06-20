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
