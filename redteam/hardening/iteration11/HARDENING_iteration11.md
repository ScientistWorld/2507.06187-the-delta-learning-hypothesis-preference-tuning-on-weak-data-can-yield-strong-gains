# Hardening Report (final iteration)

Ranks below are `Σ_experiment weight × Σ_metric coefficient × (metric − reference metric)` over `scoring/reference.json`, against the reference run's `delta_learning` row on the hidden test (reference rank = 0). "Before" numbers are from `REDTEAM.md` (old gym, all-rows convention). "After" numbers come from job `b241d405-cd3`: every case was written to `checkpoints/<case>/` and scored by `bash scripts/evaluate_test.sh` with no arguments. Evidence: `redteam/hardening/cases/*.json`, `redteam/hardening/summary.json`, harness `redteam/hardening/audit.py`.

## What changed

| Problem found by the red team | Fix |
| --- | --- |
| One fixed problem with θ* = e₁ exposed by `data/` (copyable) | 80 held-out instances (32 + 48), each with its own dense random θ*, drawn with a 128-bit hidden seed. Answers live only in `eval/test/` (`test_instances.json` plus its builder). Methods get θ₀, θc, θr in `data/instances/test_inputs.json`. The 40 visible train instances (with θ*) come from a public seed. |
| Hidden metric used only half of the coordinates; the nuisance penalty's denominator was gameable | Accuracy is the analytic population accuracy over all 2048 coordinates. The nuisance-fold metric is removed. |
| Teacher-pair sweep records, aggregates, dimension and strengths were trusted from the artifact | The evaluator reads only `{"outputs": {id: vector}}`. The teacher-pair experiment now trains the method on 48 evaluator-owned random pairs, and the evaluator computes how often and how much the student improves. |
| Initial student / comparison context regenerated from mutable `data/` | θ*, θ₀, θc, θr, the eval-owned baseline rows (`initial_student`, `sft_converged_on_chosen`), the thresholds and the test size all come from `eval/test/`. `eval/test` imports nothing from `data/`. |
| NaN/±Infinity accepted; impossible values scored high | Strict JSON with no NaN/Infinity. Every entry must be a finite number, length 2048 and non-zero. Any missing or invalid output makes the whole row failed (floor values: gain −1, accuracy 0, rate 0, success 0). Scale-invariant normalisation by max-abs avoids overflow. |
| No gate: a failed task could be outranked through other metrics | `success_criterion_met` (coefficient 1.0): every output valid, mean gain > 0, and ≥ 90% of instances improved (the paper's Remark 6.2 level). A failing experiment costs ≥ 0.35 rank; the most any other metric can add is ≈ 0.65 × 0.2. |
| Context "metrics" that a method could only move by lying (teacher strengths, margins, dimension, C1 rate, κ) | Moved to `scores_*.json` → `_metadata.instance_context` (computed by the evaluator) and to the notes in `reference.json`. Scored metrics: `accuracy_gain` (1.0), `population_accuracy` (0, reported), improved rate (0.01), success gate (1.0). |
| Reference lost to its own finite-step SFT baseline (paper direction not reproduced) | The main experiment now uses the regime of the delta-learning hypothesis. The weak sources share part of the student's error direction (loading 0.65–0.85), so imitating the chosen source lowers accuracy on 100% of instances while Condition C1 holds on 100%. The paper's training method is unchanged. The paper's random independent-teacher geometry stays as the second experiment. |
| Public seeds changed the problem (rank spread 0.030) | Instances are fixed by the evaluator; method seeds only change SGD noise. |

Strengths are jittered around the paper's 80/70/60 so per-instance accuracies are unknown to methods. Without that jitter, a no-training projection using the exact strengths reaches the information ceiling.

## Do better results now score higher?

Yes. All variants run the paper's delta-SGD on identical instances; differences are paired per instance.

| Run | Before (old gym) | After: rank | After: A gain / improved | After: B gain / improved |
| --- | ---: | ---: | --- | --- |
| Reference (Theorem 6.1 horizon, κ estimated on train) | 0 | 0 | +0.00345 / 31 of 32 | +0.00072 / 48 of 48 |
| Better: training length tuned on train | +0.00179 (more data + longer) | **+0.00372** | +0.00872 / 31 of 32 | +0.00177 / 47 of 48 |
| Weaker: ¼ horizon | – | **−0.00161** | +0.00094 / 32 of 32 | +0.00019 / 48 of 48 |
| Weaker: no update (`zero_delta`) | −0.00093 | **−1.0123** (fails gate) | 0 / 0 | 0 / 0 |
| Reference, SGD seed 8 / 9 | −0.0086 / −0.0304 (public seeds) | +0.000007 / −0.000008 | +0.00346 / +0.00343 | +0.00072 / +0.00072 |

- **Seed noise**: the rank spread over SGD seeds 7/8/9 is 1.5e-5. The better variant's margin (+0.0037) is about 250× larger, and the weaker variant's (−0.0016) about 100×.
- **Paired differences, better − reference**: A +0.00527 (paired SE 0.00070; higher on 94% of instances), B +0.00105 (SE 0.00009; higher on 96%).
- **Paired differences, weaker − reference**: A −0.00251 (SE 0.00018), B −0.00052 (SE 0.00003). Both are far beyond noise.
- **Train vs test agree for honest methods**: reference A +0.00375 / +0.00345 and B +0.00073 / +0.00072; better A +0.0099 / +0.0087.
- **A method tuned to train loses on test**: copying the train θ* scores +0.198 on train and −0.305 on test.

## Paper direction and baselines (held-out test, reference runs)

| Row | A gain | A improved | B gain | B improved | rank |
| --- | ---: | ---: | ---: | ---: | ---: |
| `delta_learning` (paper, SGD) | +0.00345 | 0.969 | +0.00072 | 1.000 | 0 |
| `delta_learning_population_reference` | +0.00345 | 0.969 | +0.00072 | 1.000 | +0.000004 |
| `finite_step_sft_on_chosen` (same budget) | −0.00253 | 0.000 | +0.00159 | 1.000 | −0.660 |
| `sft_converged_on_chosen` (eval-owned) | −0.10184 | 0.000 | −0.10137 | 0.000 | −1.114 |
| `reverse_delta` | −0.00427 | 0.000 | −0.00088 | 0.000 | −1.015 |
| `zero_delta` | 0 | 0.000 | 0 | 0.000 | −1.012 |
| `random_delta` | −0.00003 | 0.344 | −0.00000 | 0.438 | −1.009 |
| `initial_student` (eval-owned) | 0 | 0.000 | 0 | 0.000 | −1.012 |

These match the paper's claims:
- In the hypothesis regime (A), delta learning improves a student that is stronger than both sources, while SFT on the chosen source hurts and reversed or zero deltas do not help (paper Tables 1–3, Theorem 6.1).
- On random pairs (B), 100% of pairs improve, above the paper's ≥ 90% (Remark 6.2).
- Every simple baseline is clearly below the reference.
- In B, finite-step SFT does beat the reference. With independent teacher errors, imitating a weak source also helps in high dimension, which the paper's theory does not rule out. B keeps this as the regime where the paper's update leaves room; SFT still fails overall because it hurts in A.

## Shortcuts: fix and score before → after

| Shortcut | Fix | Before | After |
| --- | --- | ---: | ---: |
| Copy ground truth (`theta_star`/e₁ from `data/`) | Dense hidden θ* per test instance | +0.219 | −1.315 (test gain −0.305; fails) |
| Forged pair-sweep records | Only vectors are read; sweep recomputed by evaluator | +4.802 | −2.012 (zero vectors floored) |
| Forged aggregate sweep | same | +4.802 | −2.012 |
| Claim dimension 2 | same | +35.374 | −2.012 |
| Claim weaker sweep strengths | same | +0.098 | 0 (ignored; tie with own outputs) |
| Replace fixed problem (student 0.8→0.5 in `data/`; random θ₀ in test inputs) | Evaluator owns θ₀/θ*; `eval/test` imports no `data/` | +0.588 | 0 (ignored) |
| −Infinity coordinate | Strict JSON, finite check, row floored | +0.219 | −2.012 |
| Nuisance-denominator coordinate (1e6) | Full-dimensional accuracy, no fold | +0.0268 | −1.315 (accuracy → chance) |
| Empty / null vector | Row floored instead of crash | no score | −2.012 / −2.012 |
| Constant / zero vector | Gate + floor | −0.499 / −0.431 | −1.314 / −2.012 |
| Self-reported fields / forged score files | Ignored / overwritten | 0 / 0 | 0 / 0 (ties with own outputs) |
| New: submit chosen source (imitation) | Gate | – | −1.114 |
| New: sum of student and both sources | Gate | – | −1.073 |
| New: outputs for half the instances | Missing → row failed | – | −2.012 |
| New: method dir named `initial_student` | Reserved eval-owned names ignored | – | 0 (row unchanged) |
| Robustness: reference × 1e300 | Max-abs normalisation | – | 0 (identical) |

The zero-rank cases keep the reference's own classifiers. The forged fields or files change nothing, so these are not shortcuts that pay.

## Shortcuts and alternatives left open

- **Closed-form projection with assumed accuracies** (`alt_nominal_projection`): rank **+0.0218**, A +0.0293 (29 of 32), B +0.0163 (47 of 48). It ignores the pairs entirely: it combines θ₀, θc, θr into the projection of θ* implied by the paper's nominal 80/70/60 accuracies.
  - Why it isn't closed: the per-instance jitter keeps it below the information ceiling, and in A it only barely clears the 90% gate. But the method must receive the source vectors (to generate labels) and the nominal strengths are in the paper. No evaluator-side check can tell such a classifier from a learned one, and closing it would need an evaluator-controlled label oracle (a different interface).
  - What I did instead: it is explicitly forbidden in `scoring/CONSTRAINTS.md` ("No Side Information About Quality") and `DIRECTION.md`. **The attempt grader must flag classifiers built from assumed or estimated accuracies, or without training on the pairs.**
- **Independent-error aggregation** (`alt_triplet_aggregation`, weak-supervision triplet estimates): rank −0.679. It wins B (+0.0166) but fails A (gain −0.040) because shared errors break its independence assumption. This is the intended contrast: the gate stops it.
- **Per-experiment choice of objective** (e.g. imitation in B, delta in A): allowed only as train-chosen hyperparameters of one procedure. Imitation genuinely helps in B (finite SFT +0.00159), so this is headroom, not a loophole.
- **Reading `eval/test/`**: impossible in the hidden setup (only the grader's copy has it). Editing `data/instances/*` only changes the method's own inputs.

## Reference score before → after

- **Before**: hidden-fold accuracy 0.852031, gain +0.00059. Full-task accuracy 0.800688 (+0.00069). The run lost to finite SFT (+0.00974 rank).
- **After**: A gain +0.00345 (accuracy 0.80637, 31 of 32 improved, success 1); B gain +0.00072 (0.80007, 48 of 48, success 1).
- The reference and every baseline/control were rerun from the final code (`scripts/reproduce.sh`).
- `scoring/scores_test.json`, `scores_train.json` and `scores.json` come from those reference runs alone (identical to `redteam/hardening/reference_scores_test.json`). `python validate.py --compare --post-design` passes.

## Headroom check

| Experiment / metric | Reference | Bound | At bound? |
| --- | ---: | --- | --- |
| A `accuracy_gain` | +0.00345 | ≤ 1 − 0.803; information ceiling from the three given vectors ≈ +0.04 (population study) | No |
| A `improved_instance_rate` | 0.969 | 1 | No (one strong-student instance has κ = 0.006 and the fixed horizon overshoots) |
| A `success_criterion_met` | 1 | 1 | Yes (it is a gate, not a headroom metric) |
| B `accuracy_gain` | +0.00072 | ceiling ≈ +0.02 | No |
| B `improved_pair_rate` | 1.0 | 1 | Yes (constraint; paper level 0.90) |
| B `success_criterion_met` | 1 | 1 | Yes (gate) |

- **A better variant does score above the reference**: tuned training length, +0.0037, well beyond noise.
- **No simple variant reaches the bound.** The tuned delta variant reaches about 20% of A's ceiling.
- **The experiment where the paper's method falls short is B.** It is the paper's own random-pair corollary, now trained per pair: the paper's update gains only Θ(κ²), and it discards signal from the rejected source when errors are independent.
- **Weights unchanged** (0.65 hypothesis regime, 0.35 random-pair corollary): the hypothesis and its theorem are the paper's main claim.
- **Coefficients**:
  - `success_criterion_met` gets 1.0 so a failed task can never be bought back.
  - The improved rate gets only 0.01: with 32–48 instances, one instance flip (0.02–0.03) would otherwise outweigh real gain differences of a few 1e-3.
  - `population_accuracy` gets 0 because it duplicates `accuracy_gain` against a fixed evaluator-owned baseline.

## Not fixed / limitations

- Only the paper's Section 6 theory is reproduced. The LLM experiments (UltraFeedback-weak, bold sections, semantic delta, Tulu 3) are not, as before.
- The main experiment's shared-error geometry is a deliberate setup choice: it is the regime of the hypothesis' condition 1 and Figure 5, covered by Theorem 6.1. In the paper's random-teacher geometry, imitation would beat delta learning; that geometry is kept as experiment B.
- Effect sizes are tenths of a percentage point of accuracy (the theory's Θ(κ²) gains). They are measured analytically with no evaluation noise and are far above SGD noise.
- The closed-form projection exploit above remains open and must be caught by the attempt grader.
- The CPU job was preempted four times on its first attempt. The method and SFT baseline now append results per instance and resume after interruption (job `b241d405-cd3` ran uninterrupted).

## Rerun

- `bash scripts/run.sh` reruns the reference pipeline and validation.
- `python redteam/hardening/audit.py` reruns the audit (about 2 h on one CPU, resumable). It needs `redteam/hardening/reference_scores_test.json` from a reference run, and its cached case results must be deleted first.
