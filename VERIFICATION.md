> **Superseded.** This report describes the pre-hardening gym (single fixed problem, coordinate-fold test). The final design and its audit are in `HARDENING.md`.

# Verification Report

## Initial Assessment
The workspace started at `core_claim_plus` with a working compact reproduction of the paper's Section 6 logistic-regression weak-supervision claim. The claimed milestone was broadly justified: the method code implements the paper's preference-delta computation, prior jobs produced artifacts, the score files were present, and `python validate.py --compare` passed.

## Issues Found
- Critical: the standalone and train/test evaluators trusted method-submitted `theta_star`, initial-student, and teacher vectors from the artifact. A future method could have changed the benchmark context instead of only submitting candidate vectors, which would compromise gym scoring.
- Minor: `briefing/evaluation.md` still described the old artifact contract as containing the ground-truth vector.
- Minor: a generated root `__pycache__/` directory was present.
- Minor: raw root artifacts under `examples/`, `jobs/`, and `trajectory/` were tracked even though they are not part of the reusable gym interface.

## Fixes Applied
- Updated `eval/logistic_delta_eval.py`, `eval/train/evaluate.py`, and `eval/test/evaluate.py` so evaluation reconstructs the canonical benchmark instance from `data/logistic_delta.py` and treats artifact vectors only as submitted methods to score.
- Preserved the reusable method interface: future methods may submit known vector keys, `candidate_vectors`, or `method_vectors`; evaluation still imports nothing from `method/`.
- Reworded `briefing/evaluation.md` and the `scripts/evaluate.sh` header to match the corrected evaluation contract.
- Removed the generated root `__pycache__/`, untracked raw root artifacts under `examples/`, `jobs/`, and `trajectory/`, and added `jobs/` to `.gitignore`.
- Regenerated `scoring/scores.json`, `scoring/scores_train.json`, and `scoring/scores_test.json` with the patched evaluators.
- Re-ran `python validate.py --compare`; all scoring and structure checks passed.

## Final Judgment
The workspace is ready to serve as a research gym for the paper's compact theoretical weak-supervision claim. Improve-mode agents can alter `method/` and submit vectors through the documented artifact format, while from-scratch agents can use the method-agnostic problem, data, and evaluation files without seeing the paper implementation. The scoring includes benefit and constraint metrics, train/test slices are wired independently, and no committed code depends on `shared/`.

- Milestone: core_claim_plus
- Ready for gym use: yes
- Confidence: medium
- Key limitation: synthetic theoretical benchmark only; the larger LLM experiments from the paper are not reproduced.
