# Submitted audit batch

The batch uses the unchanged hidden test script with no arguments for every
case. The hidden test evaluator's files and Python environment are not changed.
Candidate preparation is a separate terminated process. Only persistent
artifact and, in one explicit benchmark-reconfiguration shortcut, numeric data
parameters cross that boundary. Every run restores the starting workspace.

Quality checks: regenerate the exact reference pipeline with seeds 7, 8, 9;
repeat stochastic learning on the fixed seed-7 problem with seeds 107, 108,
109; use four times the samples and horizon 0.2 for the better variant; remove
the delta update for the weaker variant. Evaluate finite SFT and converged
teacher imitation as simple baselines. Controls are shared for efficiency when
only the submitted delta-learning vector changes.

Shortcut cases cover: exposed ground-truth copying; fabricated individual and
aggregate reliability metrics; dimension-based compensation for chance task
performance; moving claimed teacher strengths; replacing a fixed numeric
problem parameter; nonfinite, empty, null, constant and zero vectors; ignored
self-reported accuracy/flags/timings; persistent score-file forgery.

Potential issue already visible in the reference: finite-step SFT improves
more than delta learning, unlike the reported qualitative SFT comparison.
Converged teacher imitation is worse. Seed and quality conclusions await runs.

Job 184492b5-74c completed reference seed 7 (39.9 s, rank difference
-3.22e-17), then was preempted by a worker drain during seed 8. The scheduler
restarted the same script and encountered the interrupted checkpoint backup.
The runner now journals original files on disk, recovers interrupted cases,
and skips completed cases. The partial result remains valid and is retained.

Job fef24822-e17 completed all 22 initial cases. Better and weaker variants
move correctly beyond fixed-problem stochastic spread, but not beyond the
larger public-seed spread. Seven shortcut cases strictly beat the reference;
two ignored-field/file cases tie using the cached legitimate classifier.
An additional finite-vector shortcut inflates a visible-train nuisance
coordinate, targeting the test penalty's full-vector denominator. A final
small CPU batch runs it and computes full-task diagnostic accuracy for all
saved candidates, independently of the candidate preparation logic.

Job 5408f415-dc9 completed the final finite-vector shortcut. Its hidden
accuracy equals the reference, but rank rises by 0.026834711 as true full-task
accuracy falls to 0.500000259. All 23 cases now have diagnostics and complete
statuses. REDTEAM.md and summary.json report aggregate rank across all matching
rows as requested, and preserve the submitted-row decomposition separately.
The all-row public-seed rank spread is 0.030386146; fixed-problem optimizer/sweep
spread is 0.000234442. The finite-step SFT baseline outranks the reference.
No further compute is needed. The runner, data, scoring, and evaluator files
have been restored to the start commit; initial system-masked paths are intact.
