# Hardening audit

`audit.py` (run in the gym container after `bash scripts/reproduce.sh` and after copying
`scoring/scores_test.json` to `reference_scores_test.json` here) writes each variant, alternative or
shortcut to `checkpoints/<case>/` using only public inputs. It then runs `bash scripts/evaluate_test.sh`
with no arguments and records the case's row, its rank against the reference, and the validity status in
`cases/<case>.json`. `summary.json` collects all cases plus the paired per-instance comparisons and the
seed spread. Results are summarised in `../../HARDENING.md`. The earlier red-team evidence in
`../` refers to the pre-hardening gym.
