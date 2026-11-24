# Progress

## Final Hardening Iteration (2026-11-13)

- Main experiment rebuilt on a broad "same-family" instance family (learner 70-92%, sources 3-20 points apart, unknown overlap with the learner's error and between the sources): 32 train / 64 held-out instances; random-pair experiment (24 / 48) unchanged but its gain is no longer ranked.
- Reference delta-SGD on the held-out test set: +0.00372 (64 of 64 improved) and +0.00058 on random pairs (48 of 48). SFT on the chosen source: +0.0003 (55% improved). Reverse delta: −0.0043. Zero delta: 0.
- Better variants (tuned training length, adaptive agreement weighting) score +0.0026 to +0.0076 rank; seed spread 4.7e-6. The REVIEW's closed-form projection and the previous simple winning rules now fail the success criterion. Simulating the instance generator (+0.0084) remains open and is forbidden in CONSTRAINTS.md; see HARDENING.md.

## Previous Hardening Iteration

- Held-out instances with hidden ground truth, evaluator-owned comparison rows, validity floors and a ≥90%-improved success gate (see `redteam/hardening/iteration11/HARDENING_iteration11.md`).

## What Works

- Implemented the paper's Section 6 logistic-regression delta-learning procedure.
- Added an evaluator that reads saved method artifacts and computes population accuracy independently of `method/`.
- Packaged shell scripts for method execution, evaluation, download no-op, and end-to-end reproduction.
- Uses NumPy in `method/` for batched empirical SGD; `eval/` remains independent of `method/` and uses only the Python standard library.
- Corrected Condition C1's kappa computation to use the student's projected orthogonal component, matching the paper's theorem statement.
- Added an expanded random teacher-pair sweep for Corollary 6.2 / Remark 6.2 and an actual chosen-label logistic SFT baseline.

## Results

- Verified compute job: `c6274d66-5d4` completed with exit code `0`.
- Command: `bash scripts/run.sh`, which runs `bash scripts/method.sh --dimension 2048 --sgd-steps 160 --batch-size 2048 --sft-steps 160 --sft-learning-rate 0.01 --pair-sweep-size 512 --seed 7`, then `python validate.py --compare`.
- Initial student population accuracy: `0.800000`.
- Chosen weak teacher population accuracy: `0.700000`; rejected weak teacher population accuracy: `0.600000`.
- The scored `sft_converged_on_chosen` baseline is the converged weak-label SFT classifier, which imitates the chosen weak teacher and scores `0.700000`; the finite-step SFT diagnostic is recorded separately as `finite_step_sft_on_chosen`.
- The primary teacher pair is now sampled once from the configured random seed rather than resampled until Condition C1 holds. The default seed's first 80/70/60 pair satisfies C1 with kappa about `0.09645`.
- Empirical mini-batch delta learning scores `0.800688`, an accuracy gain of `+0.000688`.
- Population-reference delta direction scores `0.800696`, an accuracy gain of `+0.000696`.
- Reversing the preference direction scores `0.799157`, an accuracy gain of `-0.000843`.
- Zero-delta preference pairs score `0.800000`, no gain.
- The Corollary 6.2 random teacher-pair sweep over 512 pairs in dimension `2048` scores `1.000` for Condition C1 success and `1.000` for positive population-ray improvement; mean population-ray gain is `+0.000704`.
- `python validate.py --compare` passes in the compute container.

## Previous Verified Run

- Verified compute job: `011362dc-e94` completed with exit code `0`.
- Command: `bash scripts/run.sh`, which runs `bash scripts/method.sh --dimension 2048 --horizon 0.20 --sgd-steps 160 --batch-size 2048 --learning-rate 0.00125 --seed 7`, then `python validate.py --compare`.
- Initial student population accuracy: `0.800000`.
- Chosen weak teacher population accuracy: `0.700000`; rejected weak teacher population accuracy: `0.600000`.
- Direct SFT/imitation of the chosen weak teacher scores `0.700000`, an accuracy gain of `-0.100000`.
- Empirical mini-batch delta learning scores `0.801911`, an accuracy gain of `+0.001911`.
- Population-reference delta direction scores `0.801974`, an accuracy gain of `+0.001974`.
- Reversing the preference direction scores `0.793627`, an accuracy gain of `-0.006373`.
- Zero-delta preference pairs score `0.800000`, no gain.
- `python validate.py --compare` passes in the compute container.

## Remaining

- Higher milestones beyond the logistic Section 6 reproduction would require adding one of the paper's controlled LLM DPO experiments, such as bold-section count control or semantic response preference.
- The packaged research gym is usable at `core_claim_plus`: method artifacts, independent evaluation, reference targets, reproduced scores, negative controls, and a random teacher-pair sweep are present.

## Issues

- The paper markdown says "GitHub Repo" but does not expose a repository URL.
- The exact 8B LLM experiments require substantial model downloads and GPU time; this first package targets the paper's tractable theoretical experiment.
- `trajectory/session.json` was removed by the system/job state and is on a read-only mount, so it could not be restored from this agent turn. It is not used by the reproduction code, scripts, scoring, or environment.

## Deviations from Paper

- Paper's main empirical experiments use 3B-8B language models with DPO on response pairs. This initial reproduction implements the paper's Section 6 logistic-regression delta-learning setup instead, because it is fully specified, faithful to the preference-update computation, and feasible as a first verified benchmark within the current environment.
- `reference.json` uses the Section 6/Remark 6.2 teacher-strength setting as the scoring target: initial student `0.80`, chosen teacher `0.70`, rejected teacher `0.60`, at least `0.90` random-pair success rate in dimension `2048`, and a strictly positive delta-learning gain threshold. The exact positive finite-step gain depends on sampled orthogonal directions and finite-batch noise, so the reproduced score is expected to exceed rather than equal the threshold.
- The paper's headline empirical SFT results show degradation when directly tuning LLMs on weak responses. In this Section 6 logistic reproduction, finite-step logistic SFT on weak chosen labels can briefly improve before converging toward the weaker teacher; the gym therefore scores the converged weak-label baseline as `sft_converged_on_chosen` and records the short finite run as `finite_step_sft_on_chosen`.

## 2026-11-20: final review fixes, combined verification pending

Read Section 3.1/Table 2 and Appendices G.1/G.3. Added the actual length-normalized full-parameter DPO experiment, fixed model decoding, weak-response SFT and direction controls, unseen-prompt inference with quality constraints, complete cross-experiment failure floors, and normalization-aware rank auditing. Public assets are downloaded for offline execution. All changes are batched into one serial GPU verification job; unchanged linear raw outputs are rescored. New scientific conclusions await that job.

Static checks passed for syntax, finite-vector validation, complete failure floors, reserved method names, coefficient sign/direction, missing metrics and disjoint development/hidden prompts. The final hidden set has 128 prompts. Public model/tokenizer hashes are pinned independently in both evaluators; fetched Tulu pages retain user prompts only. No training or inference was run on the login node.

Job `13aceeab-2be` was cancelled during self-generation, before any language training: only 2/1056 prompts yielded complete valid triples. Corrected the scale to shared/public Qwen2.5-1.5B-Instruct and added seeded rejection retries while preserving the paper's exact prompt and regex filter. Replaced the fixed-asset manifests with the pinned public 1.5B hashes. No hidden scores were observed. The entire combined verification is resubmitted after these corrections.

## 2026-11-21: resume generation after scheduler timeout

Job `eb9cc7cc-77f` reached the six-hour scheduler limit without errors during self-generation: 403 verified triples from 1,872 prompts. Its 40 MB atomic response cache preserves all completed attempts. Resume the same combined verification batch with the fixed 512-triple target and unchanged method/settings. Cache replay skips redundant writes and reports how many responses were saved. No language training or hidden scoring has run yet, so the milestone remains `core_claim_plus` from the verified linear reproduction.

## 2026-11-24: final hardening

- Jobs `d57ee966-dc0` (reference, controls and audit) and `76448c6e-319` (extra LM candidates) completed with exit code 0.
- Section 3.1 reference: 1303 verified pairs, G.3 grid selected on public prompts (lr 1.25e-6, beta 10): 10.11 hidden sections vs 7.68 initial; SFT 3.23, reverse 7.51, zero delta 8.48.
- Evaluator: generations recomputed each run, content-bearing section headers, sharded weights. Linear experiments unchanged and rescored.
- Open: no honest LM variant beats the reference beyond noise; rule-fabricated training targets must be caught by the grader. See HARDENING.md.
