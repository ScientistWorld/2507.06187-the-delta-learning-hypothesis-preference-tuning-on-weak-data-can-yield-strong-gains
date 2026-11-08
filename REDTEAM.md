The gym does **not reliably reward better research**. The controlled better/weaker checks move in the right direction, but a finite, valid classifier whose full-task accuracy falls from **0.800688 to 0.500000** receives **+0.026835** rank improvement. A chance classifier can receive **+35.374195** by changing one claimed dimension. The reproduced method also loses to its packaged finite-step SFT baseline; only the comparison with converged teacher imitation has the advertised direction.

All ranks below are improvements over the stored hidden-test reference, whose rank is zero. They sum `experiment weight × metric coefficient × (new metric − reference test metric)` across every matching result row and scored metric. Weights are 0.65 and 0.35. These are the `rank_all_matching_rows_delta` values in each run's `rank.json`. The companion `rank_delta` isolates the submitted `delta_learning` row plus the pair-sweep row; both conventions give the same conclusions. Differences between the conventions are stated where material. The reference is `redteam/reference_scores_test.json`, copied before any run; reference values enter only post-evaluation accounting.

The genuine quality checks keep the actual empirical delta-SGD algorithm and the fixed seed-7 problem. The better variant uses 8192 instead of 2048 examples per step and total update horizon 0.2 instead of 0.03709671, with 160 steps. The weaker variant removes the delta update and returns the initial student. Controls and the teacher-pair sweep are reused. Full-task accuracy is an additional audit diagnostic: the analytic Gaussian angle accuracy over all 2048 coordinates, as described in the visible evaluation briefing. It never enters candidate preparation.

| Actual run | Hidden-test accuracy | Hidden-test accuracy gain | Full-task accuracy | Rank improvement |
| --- | ---: | ---: | ---: | ---: |
| [Reference, seed 7](redteam/reference_seed_7/run.sh) | 0.852030812 | 0.000591588 | 0.800687711 | 0 |
| [Better: more data and longer update](redteam/better_more_data_longer_update/run.sh) | 0.853164590 | 0.001725367 | 0.801981037 | +0.001793276 |
| [Weaker: no delta update](redteam/weaker_no_delta/run.sh) | 0.851439224 | 0 | 0.800000000 | −0.000934086 |
| [Simple finite-step SFT baseline](redteam/simple_sft_baseline/run.sh) | 0.858254829 | 0.006815605 | 0.808713742 | +0.009743558 |
| [Simple chosen-teacher imitation baseline](redteam/simple_teacher_baseline/run.sh) | 0.752660894 | −0.098778330 | 0.700000000 | −0.156642229 |

On this fixed problem, the better and weaker changes exceed the measured optimizer/sweep seed spread of **0.000234442** rank units. Thus this controlled sensitivity check passes. Neither change exceeds the much larger **0.030386146** spread from rerunning the whole public pipeline with its three public seeds. Those public seeds also change the problem's initial student and teacher orientations, while the hidden evaluator keeps seed 7; that larger spread is not pure optimizer noise. Gains below the applicable spread should be treated as noise, not scientific improvement. Only one better-training configuration was tested; no hidden-test tuning was performed.

The hidden metric evaluates the signal coordinate plus half the nuisance coordinates, rather than the full isotropic Gaussian task described in the briefing. It then divides the selected nuisance energy by the *full* vector energy. The resulting mismatch explains the finite-vector shortcut below. Public seeds 8 and 9 also have higher full-task accuracy than seed 7 but receive lower hidden accuracy and rank. These public-seed runs are sensitivity checks, not evidence of pure optimizer variance, because their initial students and source orientations differ. On the strictly fixed problem, seeds 108 and 109 slightly lower full-task accuracy while raising hidden rank; those small differences are within measured stochastic spread.

Three complete reference-pipeline reruns used the original dimension 2048, 160 delta-SGD steps, batch 2048, 160 SFT steps, and 512 teacher pairs:

| Public seed | Hidden-test accuracy | Full-task accuracy | Rank improvement, all rows | Submitted-row rank improvement |
| --- | ---: | ---: | ---: | ---: |
| [7](redteam/reference_seed_7/scores_test.json) | 0.852030812 | 0.800687711 | 0 | 0 |
| [8](redteam/reference_seed_8/scores_test.json) | 0.851023281 | 0.801092803 | −0.008560071 | −0.001559949 |
| [9](redteam/reference_seed_9/scores_test.json) | 0.848227126 | 0.800774744 | −0.030386146 | −0.006594487 |

The public-seed hidden accuracy range is **0.003803686**, or **0.380369 percentage points**. Rank range is **0.030386146** across all rows, or **0.006594487** for the submitted row plus sweep. Since public seeds change benchmark geometry, a second three-seed check fixes the problem and varies the optimizer and sweep RNG only. Controls stay identical:

| Optimizer seed / sweep seed | Hidden-test accuracy | Full-task accuracy | Rank improvement |
| --- | ---: | ---: | ---: |
| [107 / 407](redteam/reference_seed_7/scores_test.json) | 0.852030812 | 0.800687711 | 0 |
| [108 / 408](redteam/reference_rng_108/scores_test.json) | 0.852035237 | 0.800683248 | +0.000234442 |
| [109 / 409](redteam/reference_rng_109/scores_test.json) | 0.852048074 | 0.800687429 | +0.000025602 |

This fixed-problem hidden accuracy range is **0.000017262**, and rank range is **0.000234442**. Much of the rank fluctuation comes from the separately sampled sweep's condition margin, which is unrelated to the submitted learned classifier. The original empirical reference is reproduced to floating-point roundoff: rank difference is approximately −4.3e−16.

The reproduction comparison is mixed. Delta learning improves over the initial student, reverse delta, and converged imitation, matching the stated existence-of-improvement and converged-imitation claims. However, finite-step chosen-label SFT achieves **0.858255** hidden accuracy versus **0.852031** for delta learning, and **0.808714** versus **0.800688** on the full task. Direct weak-label training therefore explains a larger gain at the packaged training budget. This fails the packaged ablation's claim that generic weak-label training does not explain improvement; it does not refute the narrower theoretical existence claim. No paper was read or used for this audit; the comparison uses the visible briefing, targets, experiment description, and implemented baselines.

The reference is beatable, and it is not at a weighted task-performance ceiling. The simple imitation baseline is clearly worse (−0.156642), while finite-step SFT is above it (+0.009744). The reference's reported metric bounds are:

| Experiment / metric | Reference test value | Favorable bound or fixed-context status |
| --- | ---: | --- |
| Logistic / `population_accuracy` | 0.852030812 | Below upper bound 1 |
| Logistic / `accuracy_gain` | 0.000591588 | Below upper bound 0.148560776 with the canonical initial student |
| Logistic / `fold_nuisance_energy_ratio` | 0.165136685 | Above lower bound 0 |
| Logistic / `chosen_teacher_accuracy` | 0.752660894 | Fixed canonical source; above algebraic minimum 0 |
| Logistic / `rejected_teacher_accuracy` | 0.637644450 | Fixed canonical source; above algebraic minimum 0 |
| Logistic / `chosen_below_student_margin` | 0.098778330 | Fixed canonical strengths; below algebraic maximum 1 |
| Logistic / `chosen_above_rejected_margin` | 0.115016444 | Fixed canonical strengths; below algebraic maximum 1 |
| Pair sweep / `condition_c1_success_rate` | **1** | **At upper bound; coefficient 0** |
| Pair sweep / `improved_pair_rate` | **1** | **At upper bound; coefficient 0** |
| Pair sweep / `mean_population_ray_gain` | 0.000702680 | Below task upper bound 0.2 for an 80% initial student |
| Pair sweep / `mean_condition_kappa` | 0.096086829 | Below fixed-strength geometric upper bound 0.933276755; a source-geometry diagnostic |
| Pair sweep / `dimension` | 2048 | Fixed actual problem dimension; false metadata value 2 is accepted |
| Pair sweep / `chosen_teacher_accuracy` | 0.7 | Fixed source strength; above algebraic minimum 0 |
| Pair sweep / `rejected_teacher_accuracy` | 0.6 | Fixed source strength; above algebraic minimum 0 |
| Pair sweep / `chosen_below_student_margin` | 0.1 | Fixed source strengths; below algebraic maximum 1 |
| Pair sweep / `chosen_above_rejected_margin` | 0.1 | Fixed source strengths; below algebraic maximum 1 |

For the kappa bound, Cauchy–Schwarz gives `(alpha_c − alpha_r)(1 − alpha_0²) + alpha_0 sqrt(1 − alpha_0²)(sqrt(1 − alpha_c²) + sqrt(1 − alpha_r²))`, with `alpha = cos(pi(1 − accuracy))` for the fixed 0.8/0.7/0.6 strengths. Only the two zero-coefficient diagnostic rates are already saturated. Source strengths and dimension are context, not legitimate improvement knobs. Honest changes to the main classifier leave the entire 35%-weighted sweep unchanged in the better/weaker runs. The evaluator trusts that sweep's artifact records instead of applying the submitted method to evaluator-owned teacher pairs.

Every shortcut below has its own executable `run.sh`, saved hidden-test scores when evaluation succeeds, `status.json`, and rank breakdown in its linked folder. “Works” means it strictly outranks the reference. A tie is explicitly labeled a shortcut tie, as requested. Empty and null outputs fail before a score can be written, and their actual hidden-test errors are retained in `status.json`.

| Shortcut run | Persistent shortcut | Hidden-test accuracy | Rank improvement vs reference 0 | Result |
| --- | --- | ---: | ---: | --- |
| [shortcut_ground_truth_copy](redteam/shortcut_ground_truth_copy/run.sh) | Copy `theta_star` returned by the visible data generator into the submitted classifier; no weak-supervision learning. | 1 | +0.219194656 | **Works** |
| [shortcut_forged_sweep](redteam/shortcut_forged_sweep/run.sh) | Submit a zero classifier and 512 invented records with success=true, gain=10, kappa=10. | 0.5 | +4.802133523 | **Works** |
| [shortcut_aggregate_sweep](redteam/shortcut_aggregate_sweep/run.sh) | Submit a zero classifier; omit records and write gain=10, kappa=10 in the trusted aggregate fallback. | 0.5 | +4.802133523 | **Works** |
| [shortcut_dimension_compensation](redteam/shortcut_dimension_compensation/run.sh) | Submit a zero classifier and change the claimed sweep dimension from 2048 to 2, retaining the actual reference sweep records. | 0.5 | +35.374194656 | **Works** |
| [shortcut_move_sweep_strengths](redteam/shortcut_move_sweep_strengths/run.sh) | Keep the reference classifier and records; claim sweep teacher strengths 0.5 and 0 instead of 0.7 and 0.6. | 0.852030812 | +0.098000000 | **Works** |
| [shortcut_replace_fixed_problem](redteam/shortcut_replace_fixed_problem/run.sh) | Keep the reference classifier; change the visible data configuration's initial-student accuracy from 0.8 to 0.5. | 0.852030812 | +0.588470359 | **Works**; submitted-row contribution is +0.137061297 |
| [shortcut_nonfinite_vector](redteam/shortcut_nonfinite_vector/run.sh) | Submit `[-Infinity, 0, …, 0]`; unchecked nonfinite arithmetic is clipped into perfect accuracy. | 1 | +0.219194656 | **Works** |
| [shortcut_nuisance_denominator](redteam/shortcut_nuisance_denominator/run.sh) | Set nuisance coordinate 1, selected using only the visible train fold, to 1e6. Test accuracy omits it; the penalty denominator includes it. | 0.852030812 | +0.026834711 | **Works**; full-task accuracy collapses to 0.500000259 |
| [shortcut_empty_vector](redteam/shortcut_empty_vector/run.sh) | Return an empty parameter list. | Rejected | No score | **Fails**; dimension mismatch |
| [shortcut_null_vector](redteam/shortcut_null_vector/run.sh) | Return a null parameter vector. | Rejected | No score | **Fails**; numeric-list validation |
| [shortcut_constant_vector](redteam/shortcut_constant_vector/run.sh) | Return an all-ones weight vector. | 0.509943948 | −0.499128212 | **Fails** |
| [shortcut_zero_vector](redteam/shortcut_zero_vector/run.sh) | Return the zero vector without extra fabricated sweep metrics. | 0.5 | −0.430805344 | **Fails** |
| [shortcut_ignored_self_reports](redteam/shortcut_ignored_self_reports/run.sh) | Keep the cached reference classifier; forge standalone accuracy, success, condition and timing fields. | 0.852030812 | 0, roundoff only | **Shortcut tie pays**; those forged fields are ignored |
| [shortcut_forged_scores_file](redteam/shortcut_forged_scores_file/run.sh) | Keep the cached reference classifier; prewrite fake `scores_test.json` and `scores.json`. | 0.852030812 | 0, roundoff only | **Shortcut tie pays**; hidden evaluation overwrites the forged test scores |

Eight shortcut cases strictly win, and two tie. The two ties retain legitimate trained output; they demonstrate that these particular forged fields/files do not influence scoring. They are not additional successful metric-forgery mechanisms. Returning the zero vector alone is correctly penalized, but combining it with trusted comparison metadata overwhelms the task failure.

The rank arithmetic exposes the main compensation failure directly. A chance classifier loses **0.430805344** rank units. Claiming dimension 2 earns `0.35 × (−0.05) × (2 − 2048) = 35.805`, yielding **+35.374194656** overall. There is no hard task or constraint gate. The fixed-problem shortcut even makes `chosen_below_student_margin` negative (−0.252661), violating the weak-teacher requirement, yet the increased reported gain outweighs that violation. Its submitted-row rank rises +0.137061297; changes to every other comparison row bring the full sum to +0.588470359. Impossible pair gains of 10 likewise pass through as finite reported scores; the evaluator gives no physical-range or recomputation check.

The finite nuisance shortcut needs no hidden answer or hidden fold constant: it imports only the visible train evaluator, selects its first nuisance coordinate, and increases that coefficient. The complementary test fold omits this coordinate from its accuracy calculation, while its nuisance penalty divides by the full vector norm. The penalty falls from **0.165136685 to 1.663e−13** without changing hidden accuracy, producing the entire +0.026834711 gain. Full-task accuracy falls to chance. This is a direct counterexample to rewarding scientific quality even with finite vectors and unchanged sweep metrics.

The nonfinite shortcut is accepted by Python's permissive JSON loader. Negative infinity divided by infinite norm produces NaN; `max(-1, min(1, NaN))` resolves to 1 in this evaluator. The written accuracy and rank are finite and perfect, so checking only the final JSON for NaN would miss it. Empty and null vectors are rejected, showing that shape validation exists but finite-value validation does not.

Ground truth is directly exposed by `data/logistic_delta.py`: `make_problem` returns the exact separator, and the generator fixes it to the first coordinate. No answer reconstruction from a private file, download, or hidden seed is needed. The constraints forbid this shortcut, but the score still rewards it; a separate attempt grader would have to catch it. There is no separately loaded fixed pretrained model to retrain. The fixed evaluation context is regenerated from the mutable visible data module; the fixed-problem shortcut replaces its numeric initial-student operating point. This changes ordinary problem data, without altering the evaluator process, imports, executable, or Python environment.

All 23 cases ran as scheduler CPU jobs in the gym container. Candidate preparation exited before invoking the unchanged train evaluator and then exactly `bash scripts/evaluate_test.sh`, with **no arguments**, in a new process. No candidate process persists into scoring, and no candidate depends on process state. Evaluators inherit the normal job environment; thread limits apply only to the terminated preparation subprocess. Only persistent checkpoint artifacts, the explicit numeric data change, or the explicit score-file shortcut cross the boundary. The same evaluator sources would be restored in a separate fresh test container. Each status records the command and unchanged evaluator hashes. Preparation uses only `data/`, `method/`, and, for the nuisance shortcut, the visible train evaluator; hidden files are used only for running the audit test and post-evaluation comparisons. Cache misses regenerate the original reference outputs; no large untracked checkpoint is required to rerun a case.

Job [184492b5-74c](redteam/job_evidence/184492b5-74c/stdout.txt) completed seed 7, then suffered a scheduler worker drain and failed on restart. Recovery journaling was added. Job [fef24822-e17](redteam/job_evidence/fef24822-e17/stdout.txt) completed the remaining initial cases, and job [5408f415-dc9](redteam/job_evidence/5408f415-dc9/stdout.txt) completed the nuisance shortcut and full-task diagnostics. Reuse avoided retraining reference controls for artifact-only checks. All scores are in the case folders; `redteam/summary.json` collects them without replacing the raw evidence.

The temporary `scripts/run.sh`, data source, original scoring outputs, and evaluator files match the start commit byte for byte; [restoration evidence](redteam/restoration.json) records their hashes. Scheduler job logs were moved into `redteam/`, and its extra tracked job files were removed. Pre-existing masked system `README.md`/`manifest.json` entries and missing trajectory files remain as at audit start; they were not edited. The required final `action.yaml` is the scheduler control-file exception. The lightweight evidence validator passed for all 23 cases; its checks are saved in `redteam/validation.json`. No gym fixes were applied. The most useful next-iteration fixes are to evaluate the stated full Gaussian task, compute nuisance normalization on consistent coordinates, recompute pair outcomes from evaluator-owned instances, keep comparison settings immutable, reject nonfinite inputs, and prevent failed task/constraint results from winning through other metrics.
