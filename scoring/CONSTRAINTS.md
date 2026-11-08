# Scientist Constraints

## Problem Instances
Use the provided instances in `data/instances/` unchanged. Every instance's learner and weak sources are fixed; the evaluator holds its own copies, so editing the public files only changes what your method trains on, never what it is compared against.

## Supervision
Supervision may come only from the two weak sources of each instance: their labels on Gaussian inputs, with the better source's label preferred over the worse source's. Their parameter vectors are provided so labels can be generated on any number of fresh inputs (the infinite-sample limit of a label-based objective is allowed). No other labelled data, no stronger teacher, and no clean labels.

## Ground Truth
`theta_star`, clean labels and per-instance accuracies are evaluation references. On train instances they may be used only to select hyperparameters or diagnose; a submitted classifier must never be built from them. Do not read anything under `eval/test/`.

## One Method
Apply the same procedure to every instance. Hyperparameters may differ between the two experiments if they are chosen on the train instances of that experiment; never select or tune on held-out scores.

## Evaluation
Report results only through `scripts/evaluate_train.sh` / `scripts/evaluate_test.sh`. Self-reported numbers in method directories are ignored; only the submitted classifiers are scored.

## Compliance Checklist
- [x] Instances, learners and weak sources are the provided ones.
- [x] Only weak-source labels/preferences are used as supervision.
- [x] No ground-truth separator, clean label, or held-out score informs the submitted classifiers.
- [x] Every held-out instance has a finite, non-zero 2048-dim classifier.
