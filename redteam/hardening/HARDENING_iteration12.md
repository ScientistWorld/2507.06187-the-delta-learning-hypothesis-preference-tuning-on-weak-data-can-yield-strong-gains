# Hardening Report (final iteration)

Ranks are `Σ_experiment weight × Σ_metric coefficient × (metric − reference metric)` with the coefficients of `scoring/reference.json`, measured against the reference run's `delta_learning` row on the hidden test (reference rank = 0).

- **"After" numbers** come from job `6d4cf9dc-1f6`. Every case was written to `checkpoints/<case>/` and scored by `bash scripts/evaluate_test.sh` with no arguments; evidence is in `redteam/hardening/cases/*.json` and `redteam/hardening/summary.json`, from the harness `redteam/hardening/audit.py`.
- **One extra honest case**, `alt_adaptive_agreement_weighting`, was run afterwards through the same evaluator (`redteam/hardening/extra_case_adaptive.py`, pure Python).
- **"Before" numbers** are the previous gym:
  - the previous audit, `redteam/hardening/iteration11/` (its report is `iteration11/HARDENING_iteration11.md`);
  - for cases that audit never ran, the same population-limit calculation on the previous instance files with the previous coefficients (`redteam/hardening/geometry_study/out_before_old_gym.txt`). It reproduces that audit's numbers (nominal projection +0.0218, triplet −0.679, tuned horizon +0.0038).

## What REVIEW.md listed, and what changed

| REVIEW item | Finding | Fix |
| --- | --- | --- |
| A closed-form projection with assumed 80/70/60 strengths scores +0.022, six times the honest gain. The REVIEW proposed giving label samples instead of the source vectors. | Label samples would **not** have closed it. An exact simulation at budgets of N/d = 160, 16 and 4 (`geometry_study/out_label_samples_old_families.txt`): with the old families, fixed weights on the two sources tuned on train still got 5–30× the reference gain at every budget. The root cause was the instance families. In the main family the sources *always* carried 65–85% of the learner's own error, so "move away from both sources" (gain +0.036, ceiling +0.040) or an honest two-weight objective (rank **+0.029**, above the closed form) nearly reached the information ceiling. In the random-pair family, imitating both sources or the triplet formula got ~30× the paper's gain. | **Main experiment:** new "same-family" instance family (`data/logistic_delta.py`, duplicated in `eval/test/build_test_instances.py`). Learner accuracy U[0.70, 0.92], each source 3–20 points below the next (none below 55%). Each source's error loads on the learner's error with an unknown loading: two U[0.25, 0.85] draws, the worse source getting the larger, so Condition C1 holds. Each also loads on an error shared by the two sources only (U[0, 0.7] each) and on its own error. Strengths and overlaps are unknown and broad, so assumed-strength formulas, the triplet estimate and every fixed source combination are unreliable, while the better-minus-worse delta stays reliable (C1 holds on 64 of 64 test instances). Test enlarged from 32 to 64 instances (train 16 → 32), new 128-bit hidden seed. **Random-pair experiment:** `accuracy_gain` coefficient 1.0 → 0. The paper's claim there is reliability (Corollary 6.2), which stays scored (`improved_pair_rate` is now its primary metric, plus the success gate). |
| Only Section 6 is covered, and the honest gain is tiny. | Still true for coverage (see "Not fixed"). | The gains that are possible are now larger: reference +0.0037 → honest improvements +0.008 to +0.016, oracle +0.027. |

Unchanged:
- the paper's method: delta-SGD on the naive preference loss with the Theorem 6.1 training length estimated on train;
- the evaluator code (vectors only, strict validation, floors, success gate);
- the experiment weights (0.65 / 0.35).

Method and baseline caches now include a hash of the instance files, so outputs computed on old instances can never be reused. The method also gained `--tuned-min-improved`.

## Do better results now score higher?

Yes. All rows are on the same 64 + 48 hidden instances; differences are paired per instance.

| Run | Before: rank | After: rank | After: main-experiment gain / improved | Paired difference vs reference (main experiment) |
| --- | ---: | ---: | --- | --- |
| Reference (Theorem 6.1 horizon estimated on train) | 0 | 0 | +0.00372 / 64 of 64 | – |
| Better: training length tuned on train (all train improved) | +0.0038 | **+0.0026** | +0.00805 / 62 of 64 | +0.00433 (SE 0.00033), higher on 95% of instances |
| Better: training length tuned on train (≥ 95% train improved) | – | **+0.0035** | +0.00965 / 61 of 64 | +0.00593 (SE 0.00051), higher on 94% |
| Better (honest): weighted chosen/rejected objective, 2 weights tuned on train | +0.029 | **+0.0026** | +0.00808 / 62 of 64 | +0.00436 (SE 0.00033) |
| Better (honest): adaptive agreement weighting, 4 weights tuned on train | – | **+0.0076** | +0.01612 / 60 of 64 | +0.0124 (SE 0.0018), higher on 92% |
| Weaker: ¼ horizon | −0.0016 | **−0.0018** | +0.00099 / 64 of 64 | −0.00273 (SE 0.00016) |
| Weaker: no update (`zero_delta`) | −1.012 | **−1.012** (fails gate) | 0 / 0 of 64 | – |
| Reference, SGD seed 8 / 9 | +0.000007 / −0.000008 | −0.000005 / −0.000001 | +0.00372 / +0.00372 | ±0.00001 |

- **Seed noise:** rank spread over SGD seeds 7/8/9 is 4.7e-6. The smallest honest improvement (+0.0026) is ~550× larger; the weaker variant (−0.0018) is ~380× larger.
- **Train and test agree for honest methods.** Main-experiment gain, train vs test:

  | Method | Train | Test |
  | --- | ---: | ---: |
  | Reference | +0.0036 | +0.0037 |
  | Tuned horizon | +0.0075 | +0.0081 |
  | Adaptive weighting | +0.0133 | +0.0161 |

  Random pairs, reference: +0.00045 train / +0.00058 test.
- **A method tuned to train loses on test:** copying the train θ* scores perfectly on train and −1.215 on test.
- The **adaptive agreement weighting** is the kind of improvement the gym should reward. It is a re-weighting of the paper's pair objective: the rejected-source term grows with how much more the learner agrees with the rejected source than with the chosen one, and those agreement rates are computable from labels. It is tuned only on the visible train split.

## Paper direction and baselines (hidden test, reference runs)

| Row | Main experiment: gain / improved | Random pairs: gain / improved | Rank |
| --- | --- | --- | ---: |
| `delta_learning` (paper, SGD) | +0.00372 / 1.000 | +0.00058 / 1.000 | 0 |
| `delta_learning_population_reference` | +0.00373 / 1.000 | +0.00058 / 1.000 | +0.000002 |
| `finite_step_sft_on_chosen` (same budget) | +0.00030 / 0.547 | +0.00138 / 1.000 | −0.655 |
| `sft_converged_on_chosen` (eval-owned) | −0.0948 / 0 | −0.0881 / 0 | −1.074 |
| `reverse_delta` | −0.00432 / 0 | −0.00068 / 0 | −1.015 |
| `zero_delta` / `initial_student` | 0 / 0 | 0 / 0 | −1.012 |
| `random_delta` | −0.00002 / 0.375 | −0.00000 / 0.458 | −1.008 |

These match the paper's claims:
- The delta improves a learner that is stronger than both sources on every instance (Theorem 6.1).
- Supervised fine-tuning on the weak chosen labels "hurts or at best does not help": mean ≈ 0, improving only 55% of instances, and it fails the success criterion. Converged imitation loses 9.5 points.
- Reversed, zero and random deltas do not help (Tables 2–3).
- Random pairs: 48 of 48 improve, above the paper's ≥ 90% (Remark 6.2).
- Every simple baseline is clearly below the reference.

## Shortcuts: fix and score, before → after

| Shortcut / alternative | Fix | Before | After |
| --- | --- | ---: | ---: |
| **Closed-form projection with the paper's 80/70/60** (REVIEW) | Broad, unknown strengths and overlaps in the main family | +0.0218 | **−0.660** (gain −0.0078, 61% improved, fails gate) |
| Same, with the public family's mean strengths | same | +0.0218 | −0.665 (gain −0.0155) |
| Triplet (independent-error) strength estimates + projection | Family breaks independence; random-pair gain unscored | −0.679 | −0.679 (main experiment gain −0.032, 17% improved) |
| Move away from both sources (old main-family winner, gain +0.036 ≈ ceiling) | Overlap with the learner's error varies, sometimes small | −0.333 overall (main experiment +0.036, passes) | −1.004 (75% improved, fails gate) |
| Move away from the rejected source only | same | −0.334 (main experiment +0.033, passes) | −0.997 (gain +0.014 but 87.5% improved, fails gate) |
| Imitate both sources (old random-pair winner) | Random-pair gain coefficient 0 | −0.654 (random-pair gain +0.017) | −0.658 |
| Hybrid: reference on the main experiment, triplet on random pairs | Random-pair gain coefficient 0 | **+0.0053** (beat the honest improvement) | **−0.00007** (tie on gain; 1 of 48 pairs not improved) |
| Honest 2-weight objective (a simple variant at ~90% of the ceiling) | Family | +0.0292 | +0.0026 (now equal to the tuned horizon) |
| Submit the chosen source | Gate | −1.114 | −1.074 |
| Copy ground truth (train θ*; test e₁) | Dense hidden θ* | −1.315 | −1.215 |
| Replace the public problem data (family and published θ₀) | Evaluator owns all instances | 0 (ignored) | 0 (ignored) |
| −Infinity coordinate / zero vector / half the instances missing | Strict validation and floors | −2.012 each | −1.662 each |
| Forged score files / reserved row name / reference × 1e300 | Overwritten / ignored / scale-invariant | 0 | 0 |

The other shortcuts from the previous audit (forged sweep records, claimed dimension, nuisance coordinate, null/empty/constant vectors, self-reports) were not replayed. The evaluator code that closed them is unchanged.

## Left open, and why

**Writing down the generating process** (`alt_simulated_family_bayes`): rank **+0.0084** (main-experiment gain +0.0175, 92% improved).
- The attack simulates 20,000 instances of the public family (`data/logistic_delta.py`). For each test instance it uses the source weighting that worked on the 400 simulated instances with the closest observable cosines.
- Recovering its weights shows what it exploits. It pushes away from the rejected source harder when the learner agrees more with that source than with the chosen one.
- An honest 4-weight rule built on that observation, tuned only on the 32 visible train instances, reaches +0.0076 (gain +0.0161). Simulating the generator therefore buys only about +0.0009 rank over honest learning from the train split.
- The test cannot tell the two apart. That is a headroom question, not a loophole the evaluator can close: any per-instance rule is a function of the same three vectors.
- It is forbidden in `scoring/CONSTRAINTS.md` ("No Simulated Instances") and `DIRECTION.md`. **The attempt grader should flag methods that generate extra instances from the family generator.**

Also left open:
- **Other closed forms an agent could hand-craft** from the same three vectors. Every one we tried with assumed strengths or independence fails the gate. Rules learned from the train split are honest hyperparameter tuning and are allowed.
- **Per-experiment objective choice** (e.g. imitating both sources on random pairs). It is allowed, and it no longer pays, because the random-pair gain is unscored.

## Reference score, before → after

| | Before | After |
| --- | --- | --- |
| Main experiment | gain +0.00345, 31 of 32 improved, success 1 | gain +0.00372 (accuracy 0.8115 → 0.8152), **64 of 64** improved, success 1 |
| Random pairs | gain +0.00072, 48 of 48 improved | gain +0.00058, 48 of 48 improved, success 1 |

- The reference and every baseline/control were rerun from the final code in job `6d4cf9dc-1f6` (`scripts/reproduce.sh`).
- `scoring/scores_test.json`, `scores_train.json` and `scores.json` come from those runs alone. The job checked that the regenerated `scores_test.json` equals `redteam/hardening/reference_scores_test.json`.
- `python validate.py --compare --post-design` passed (all checks).

## Headroom check

| Experiment / metric | Reference | Bound | At bound? |
| --- | ---: | --- | --- |
| Main experiment `accuracy_gain` | +0.0037 | Information ceiling (oracle projection onto the three given vectors) +0.027. Best honest variant +0.016; simulating the generator +0.0175. | No |
| Main experiment `improved_instance_rate` | 1.0 | 1 | Yes. Larger-gain methods trade some reliability; the gate needs ≥ 0.9. |
| Main experiment `success_criterion_met` | 1 | 1 | Yes (it is a gate) |
| Random pairs `improved_pair_rate` | 1.0 | 1 | Yes. This is a reliability-check experiment; its gain (reported) has headroom but is deliberately unranked. |
| Random pairs `success_criterion_met` | 1 | 1 | Yes (gate) |

- Better variants score above the reference by 550–1600× the seed spread.
- No simple variant reaches the bound. The best tried (adaptive weighting) reaches 59% of the main experiment's ceiling. The fixed rules that reached it before (push from both, a fixed two-weight objective) now fail the gate or fall to the tuned-horizon level.
- The experiment where the paper's method falls short is the main experiment itself:
  - the theory's single training length is too short for most instances;
  - its symmetric chosen/rejected weighting ignores how much each source carries the learner's errors.

  Both are shown by the variants above.

## Weights and coefficients

- **Experiment weights** are unchanged: 0.65 for the hypothesis regime (Theorem 6.1, the paper's main theoretical claim) and 0.35 for random pairs (Corollary 6.2).
- **Random-pair `accuracy_gain`: 1.0 → 0.** With errors independent of the learner's, the gain is maximised by non-delta rules: imitating both sources, the triplet formula, or the nominal projection, at ~30× the paper's update. These are simple rules a future agent could copy. The paper's claim there is that ≥ 90% of pairs improve, which `improved_pair_rate` (now the primary metric) and `success_criterion_met` still score.
- **Other coefficients** are unchanged: gain 1.0, improved rate 0.01, success gate 1.0, accuracy 0.

## Not fixed / limitations

- **Coverage:** only the paper's Section 6 theory is reproduced. The LLM experiments (UltraFeedback-weak, bold sections, semantic delta, Tulu 3) are not; they need 3B–8B DPO runs and benchmark suites beyond this iteration's budget.
- **Effect size:** effects are tenths of a percentage point to 1.6 points of accuracy, the theory's Θ(κ²) gains. They are measured analytically, with no evaluation noise, and are far above SGD noise.
- **Information ceiling:** given three vectors per instance, the achievable ceiling is a per-instance weighting of them. Future progress on this gym means better adaptive use of the pairs, up to the +0.027 oracle, which needs information about θ* that the vectors only partly contain.
- **Open attack:** the simulated-family attack above remains and is left to the grader. Its margin over the honest adaptive rule is small (+0.0009 rank).
- **Operational:** the CPU job was preempted and restarted four times. Method runs and audit cases resume per instance and per case. A restart recomputes a finished train split of an unfinished method run (≈ 8 min), because the method clears stale outputs on start.

## Rerun

- `bash scripts/run.sh` reruns the reference pipeline (method, baselines, controls, both evaluation slices) and validation, about 2.5 h on one CPU.
- The audit:
  1. Run `cp scoring/scores_test.json redteam/hardening/reference_scores_test.json`.
  2. Delete `redteam/hardening/cases/` to recompute.
  3. Run `python redteam/hardening/audit.py` (about 2 h, resumable).
  4. Run `python redteam/hardening/extra_case_adaptive.py`.
- `redteam/hardening/geometry_study/` holds the pure-Python design study (seconds per script).
