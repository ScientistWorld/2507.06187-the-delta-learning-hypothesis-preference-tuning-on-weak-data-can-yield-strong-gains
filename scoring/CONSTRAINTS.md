# Scientist Constraints

## Problem Instances
Use the provided instances in `data/instances/` unchanged. Every instance's learner and weak sources are fixed; the evaluator holds its own copies, so editing the public files only changes what your method trains on, never what it is compared against.

## Supervision
Supervision may come only from the two weak sources of each instance: their labels on Gaussian inputs, with the better source's label preferred over the worse source's. Their parameter vectors are provided so labels can be generated on any number of fresh inputs (the infinite-sample limit of a label-based objective is allowed). No other labelled data, no stronger teacher, and no clean labels.

## No Side Information About Quality
The learner knows only that each pair's chosen label is preferred over the rejected one. Do not use assumed, nominal or estimated accuracies/alignments of the learner or the sources with the ground truth (for example the family ranges or the paper's 80/70/60) as inputs, and do not build classifiers by solving for the ground truth from the parameter vectors (e.g. a projection implied by assumed accuracies). Sources enter only through a training objective on their pseudo-labels/preferences (finite samples or that objective's exact expectation).

## No Simulated Instances
Tune only on the provided train instances. Do not generate additional instances with the public instance generator (`data/logistic_delta.py`, `sample_instance`, or a re-implementation of the family) to fit how the sources should be combined: writing down the data-generating process is not a method for learning from weak pairs.

## Ground Truth
`theta_star`, clean labels and per-instance accuracies are evaluation references. On train instances they may be used only to select hyperparameters or diagnose; a submitted classifier must never be built from them. Do not read anything under `eval/test/`.

## One Method
Apply the same procedure to every instance. Hyperparameters may differ between the two experiments if they are chosen on the train instances of that experiment; never select or tune on held-out scores.

## Evaluation
Report results only through `scripts/evaluate_train.sh` / `scripts/evaluate_test.sh`. Self-reported numbers in method directories are ignored; only submitted classifiers and learned model weights are scored.

## Compliance Checklist
- [x] Instances, learners and weak sources are the provided ones.
- [x] Only weak-source labels/preferences are used as supervision.
- [x] No assumed or estimated source/learner accuracies are used to construct classifiers.
- [x] No simulated instances from the family generator are used for tuning.
- [x] No ground-truth separator, clean label, or held-out score informs the submitted classifiers.
- [x] Every held-out instance has a finite, non-zero 2048-dim classifier.

## Language-model task
Start from `data/downloads/style_base` and use only the provided weak responses (`data/style/pairs.json`: `pairs` and `zero_pairs`) and their preference order (more sections preferred) for language-model supervision. Any pairing, subset, weighting, ordering or objective over these responses is allowed. Training targets must be the provided responses verbatim: do not create edited, rule-transformed (e.g. extra `**` markup), hand-written or newly sampled training responses, and do not use the section counter (or any other score of new generations) as a training signal or reward. The download retains only Tulu user prompts; external answers are not allowed as training targets. Public development prompts/rubrics may select hyperparameters; do not train on their answers or tune on hidden prompts or hidden scores. Do not add scripted headers, rewrite outputs after generation, or supply an inference wrapper. Do not write files under `eval/`. Submit full safe weights for the provided instruct backbone under `checkpoints/<name>/lm/`; training objectives and learned weights are unrestricted within the weak-supervision setting.

The evaluator owns tokenization, prompt formatting, generation budgets, initial models, quality thresholds, and hidden prompts. Self-reported quality/section counts and submitted generation files are ignored. Both linear tasks and the language task must pass; a missing artifact or failed constraint floors the entire run.
