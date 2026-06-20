# Verification Report

## Initial Assessment
The workspace started at `core_claim_plus` with a working Section 6 logistic-regression reproduction. The claimed milestone is justified: the method implements the paper's weak-source preference update, prior compute jobs produced artifacts, and `python validate.py --compare` passes.

## Issues Found
- Minor: `scoring/reference.json` included nonzero scored metrics that were present in the train/test score files but missing from standalone `scoring/scores.json`.
- Minor: `briefing/evaluation.md` and `scoring/EXPERIMENTS.md` used paper-section wording where method-agnostic benchmark wording was clearer.
- Minor: `reference.json` used instantiated theoretical targets from the paper's Remark 6.2 without an explicit notes field explaining that these are theorem-derived benchmark targets rather than table values.
- Limitation: the compact theoretical benchmark exposes the ground-truth separator as an evaluation reference, so future scientist agents must follow the documented constraint not to use it as a training signal.

## Fixes Applied
- Updated `eval/logistic_delta_eval.py` so `scripts/evaluate.sh` emits every nonzero scored metric, including nuisance energy and mean condition margin.
- Regenerated `scoring/scores.json` with `bash scripts/evaluate.sh checkpoints/logistic_delta/artifacts.json`.
- Reworded method-agnostic evaluation and experiment documentation to describe the benchmark task without unnecessary method leakage.
- Added notes to `scoring/reference.json` explaining the Section 6 / Remark 6.2 target instantiation.
- Tightened `scoring/CONSTRAINTS.md` to explicitly forbid copying `theta_star`, training on clean labels, or querying the ground-truth separator as supervision.

## Final Judgment
The workspace is ready to serve as a compact research gym for the paper's theoretical weak-supervision claim. Improve-mode and from-scratch agents can use the shared artifact format and independent evaluators, including train/test split evaluators, without importing from `method/`. The main caveat is that this gym covers the paper's logistic-regression theorem rather than the larger LLM experiments, and compliance relies on the documented prohibition against using the visible ground-truth reference as supervision.

- Milestone: core_claim_plus
- Ready for gym use: yes
- Confidence: medium
- Key limitation: theoretical synthetic benchmark only; full LLM DPO experiments are not reproduced.
