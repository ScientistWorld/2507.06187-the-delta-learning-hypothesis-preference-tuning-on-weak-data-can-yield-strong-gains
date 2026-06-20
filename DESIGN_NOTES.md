# Train/Test Evaluation Design Notes

## Checks Performed

- Read `scripts/evaluate_train.sh` and `scripts/evaluate_test.sh` side by side. The train script calls `eval/train/evaluate.py` and writes `scoring/scores_train.json`; the test script calls `eval/test/evaluate.py`, writes `scoring/scores_test.json`, and marks the held-out slice through evaluator metadata.
- Read both split evaluators. They enumerate supplied artifact paths or `checkpoints/*/artifacts.json`, read saved vectors and pair-sweep records, and do not import or execute `method/`.
- Grepped for train/test cross-imports, hardcoded `METHOD_NAME` defaults, score-stub paths, and paper-agreement metric names. No cross-imports or hardcoded method defaults were found.
- Checked that `scoring/scores_train.json` and `scoring/scores_test.json` do not exist.
- Ran static-only validation: `bash -n` for both split scripts, JSON parsing for `scoring/reference.json`, and Python bytecode compilation for the two split evaluators.

## Changes Made

- Added `fold_nuisance_energy_ratio` to both `eval/train/evaluate.py` and `eval/test/evaluate.py`.
  - The train slice measures energy on the visible nuisance coordinate fold.
  - The test slice measures energy on the complementary held-out nuisance fold.
  - This makes coordinate-specific metric gaming visible: a method that suppresses only visible nuisance dimensions can improve train scores while regressing on test.
- Added vector length validation in both split evaluators so malformed artifacts fail clearly instead of producing partial or misleading fold scores.
- Added fold metadata for signal and nuisance coordinate counts to both split evaluators.
- Updated `scoring/reference.json` so every metric with a nonzero coefficient has `higher_is_better`, `coefficient`, and `description`.
- Added the new nuisance-energy constraint metric to the `logistic_delta_learning` experiment without modifying the existing reference result values.
- Removed generated `__pycache__` artifacts from `eval/` and `scoring/`.

## Runtime Concerns For Next Iteration

- The new split metric is emitted by `eval/train/` and `eval/test/`. The legacy monolithic `eval/logistic_delta_eval.py` used by `scripts/evaluate.sh` was outside this edit scope and does not currently emit `fold_nuisance_energy_ratio`; the runner should decide whether the legacy path needs to remain schema-complete with the split path.
- The coordinate split keeps all signal coordinates in both train and test, then splits nuisance coordinates. That is intentional for this sparse logistic setup: accuracy remains scientifically meaningful while the nuisance-energy metric detects overfitting to visible coordinates.
- The teacher-pair split uses even/odd records from the saved sweep. If future artifacts omit raw `pair_sweep.records`, both slices fall back to aggregate rates and train/test become identical for that experiment; runner validation should prefer artifacts with records present.
