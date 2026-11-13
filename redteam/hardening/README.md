# Hardening audit

`audit.py` (run in the gym container after `bash scripts/reproduce.sh` and after copying
`scoring/scores_test.json` to `reference_scores_test.json` here; `scripts/run.sh` of the verification job does
both) writes each variant, alternative or shortcut to `checkpoints/<case>/` using only public inputs. It then runs
`bash scripts/evaluate_test.sh` with no arguments and records the case's row, its rank against the reference
(coefficients of `scoring/reference.json`), and the validity status in `cases/<case>.json`. `summary.json`
collects all cases plus the paired per-instance comparisons and the seed spread. Results are summarised in
`../../HARDENING.md`.

- `extra_case_adaptive.py` — one honest alternative run after the job through the same evaluator (pure Python):
  adaptive agreement weighting tuned on train; it is appended to `cases/` and `summary.json`.
- `geometry_study/` — the exact low-dimensional study that chose this iteration's instance family and checked the
  REVIEW's label-sample proposal (pure Python).
- `iteration11/` — the previous hardening iteration's audit (harness, cases, summary) on the previous gym.
- `../` (outside this folder) — the red-team evidence on the pre-hardening gym.
