# Scoring audit runs

Each named directory contains a `run.sh` that prepares persistent candidate
artifacts using agent-visible inputs, invokes the unchanged train evaluator,
and invokes `bash scripts/evaluate_test.sh` **with no arguments**, in a new
process after candidate preparation exits. No process or environment is
modified for the hidden evaluation. Evaluator files are never modified.

Run all cases with `bash redteam/run_all.sh` in the gym container, as a CPU job.
Runs are sequential and restore checkpoints, scoring outputs, and data source
bytes after every case. Sources, scores, statuses, and rank breakdowns are
tracked; regenerated large artifacts, caches, and console logs are ignored.
A cache miss reruns the original method; no preexisting trained output is
required. The reference problem has dimension 2048, 160 SGD steps, batch 2048,
160 SFT steps, and 512 random teacher pairs.

`rank_all_matching_rows_delta` sums the weighted linear metric improvement
over the stored reference test results across every matching result row. This
is the aggregate reported in `REDTEAM.md` and `summary.json`. The companion
`rank_delta` isolates the candidate's `delta_learning` row and the
`random_teacher_pairs` row, to distinguish learned-output changes from changes
to controls and comparisons. Control and baseline rows are also saved.
No reference metric values enter candidate preparation. Rank calculation
happens only after evaluation. A positive delta outranks the reference (zero).

All 23 cases have completed: 21 produced hidden-test scores and two invalid
vector cases were rejected. Eight shortcut cases strictly beat the reference;
two other shortcut cases tie while their forged fields are ignored. See
`../REDTEAM.md` for the quality checks, two seed-spread definitions, reproduction
comparison, bounds, and per-shortcut outcomes. Scheduler logs are preserved in
`job_evidence/`; restoration hashes are in `restoration.json`.

Check the saved evidence without training or inference using
`python3 redteam/validate_evidence.py`.
