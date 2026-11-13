# Evaluation

## Instances

- `data/instances/train.json` — visible development instances (32 same-family, 24 independent-pair), including `theta_star` and the true per-instance accuracies.
- `data/instances/test_inputs.json` — held-out instances (64 same-family, 48 independent-pair): `theta_0`, `theta_c`, `theta_r` only. Their ground truth lives with the hidden evaluator.

Every instance has its own random dense `theta_star`, so nothing transfers between instances except the method. Load either split with `data.logistic_delta.load_split("train" | "test")` (vectors are stored as base64 little-endian float32).

## What a method submits

A method directory `checkpoints/<name>/` containing

- `outputs_train.json` and `outputs_test.json`, each `{"outputs": {"<instance id>": [2048 numbers], ...}}` with one classifier per instance of that split.

Nothing else in the directory is read. Every directory under `checkpoints/` with an outputs file becomes one result row named after the directory.

## Metrics

For each instance the evaluator computes the analytic population 0-1 accuracy of the submitted classifier under `x ~ N(0, I)`, using all coordinates:

`accuracy = 1 - arccos(cos(theta, theta_star)) / pi`

and its gain over the evaluator's own copy of the initial learner. Per experiment and row:

| metric | meaning | rank coefficient: `logistic_delta_learning` | rank coefficient: `teacher_pair_success_rate` |
| --- | --- | --- | --- |
| `accuracy_gain` | mean gain over instances | 1.0 (primary) | 0.0 (reported only) |
| `population_accuracy` | mean accuracy (reported) | 0.0 | 0.0 |
| `improved_instance_rate` / `improved_pair_rate` | fraction of instances with gain > 1e-6 | 0.01 | 0.01 (primary) |
| `success_criterion_met` | 1 if all outputs are valid, mean gain > 0 and ≥ 90% of instances improve | 1.0 | 1.0 |

Experiment weights: `logistic_delta_learning` (same-family sources) 0.65, `teacher_pair_success_rate` (independent random pairs) 0.35. Rank = Σ weight × coefficient × (metric − reference metric). Because `success_criterion_met` carries coefficient 1.0, a run that fails the criterion in an experiment cannot outrank one that meets it through its other metrics. The independent-pair experiment is a reliability check: how large the gain is there does not count, only that the learner improves on at least 90% of pairs (and how often).

An output that is missing, not a list of 2048 finite numbers (NaN/Infinity rejected), or all zeros makes the whole row invalid for that experiment: it is scored with floor values (`accuracy_gain = -1`, accuracy 0, rate 0, success 0). Accuracy is scale invariant, so only the direction of a classifier matters.

## Baselines

The evaluator itself reports two fixed rows built from its own instances: `initial_student` (no change) and `sft_converged_on_chosen` (the better weak source itself, i.e. what direct imitation converges to). Packaged runs add a finite-step supervised baseline on the better source's labels and three controls with reversed, zero and random preference direction.

## Evaluation Protocol

- `bash scripts/evaluate.sh` / `bash scripts/evaluate_train.sh` — visible slice → `scoring/scores.json` / `scoring/scores_train.json`.
- `bash scripts/evaluate_test.sh` — held-out slice → `scoring/scores_test.json`; with no arguments it scores every method directory on disk.

The evaluators use only the Python standard library and never import `method/`. The scores metadata also reports evaluator-owned context per experiment (source accuracies, fraction of instances where the better source is below the learner, etc.).
