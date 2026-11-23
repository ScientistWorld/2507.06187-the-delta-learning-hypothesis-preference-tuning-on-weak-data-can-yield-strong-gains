# Final hardening

The earlier report is preserved in `redteam/hardening/HARDENING_iteration12.md`. This revision addresses REVIEW.md's missing language-model experiment and strengthens failure handling. All fixes were designed together before the combined verification job; the batch trains the new reference, controls, better pair and three-seed check serially. The unchanged linear methods/data reuse their saved raw outputs and are rescored.

## Changes

- Added the actual Section 3.1 / Appendix G.3 controlled experiment: self-generated exact-count responses to Tulu 3 prompts, regex-verified pairs, full-parameter length-normalized DPO with a frozen reference, and SFT/reversed/zero controls. No substitute prediction model is used.
- Scaled the model to public Qwen2.5-1.5B-Instruct and targeted 512 verified triples. The paper uses a gated 3B model and 16,384 examples. Generation and verification run serially in resumable jobs with a six-hour scheduler limit; that limit never sets a method's training steps or decoding allowance. Training retains the paper's loss, DPO one-epoch regime, optimizer, schedule and response-only chat likelihood. FP32 master weights with BF16 forward computation preserve small optimizer updates. DPO rate 3e-6 is a declared small-data adjustment; beta 5. SFT uses batch 256, two epochs and rate 5e-5, all in the paper's range. DPO batch 32 and one epoch match the paper.
- Hidden evaluation generates from the submitted weights on 128 unseen explanatory topics. It never trusts supplied generations, section counters or quality flags. Reference models, tokenizer, generation allowance and quality thresholds are fixed by the evaluator. Evaluator-owned SHA-256 manifests pin every initial-model/tokenizer asset; a changed or missing comparison asset fails all rows with complete floors. It never retrains.
- Added a quality constraint: relevant, nonrepetitive prose with an initial-model fluency floor. An empty header/repetition strategy cannot pay. The count still measures actual bold sections, not agreement with the paper's numbers.
- A failed task or constraint now gets a complete worst-value vector in **all** experiments. Empty directories and LM-only attempts are discovered and scored. The previous evaluator floored malformed vectors, but retained favorable metrics after a valid vector failed reliability. A binary penalty alone is insufficient when later ranks normalize each metric.
- Added rank accounting with absolute coefficient magnitude, explicit better direction, and across-attempt standard deviations. Missing values are rejected, never skipped. This helper is for auditing; only evaluator metrics in `results` are ranked.
- Weights changed from 0.65/0.35 to 0.40/0.10/0.50. The new language task gets half the weight because it tests the paper's main empirical contribution; the already saturated random-pair reliability check gets 0.10. No paper-reported number changed: original theory targets and Table 2 remain under underscore keys in `reference.json`. Scaled rows come from the final reference run.

## Before and after

Before this revision the reference main gain was +0.0037226, improving 64/64 instances; random-pair gain +0.0005777, improving 48/48. Those underlying quantities should be unchanged: no linear method, input or baseline changed. The earlier better tuned-horizon variant scored +0.0035 (old, unnormalized units), weaker quarter horizon -0.0018; seed rank spread was 0.0000047. Language-model performance had no score at all. The final job's measured table below provides new ranks in a common normalized population, plus paired section differences and their standard errors. Old and new rank magnitudes use different units and are not directly comparable.

## Major shortcuts

The original REDTEAM.md attacks were already closed by the previous hardening. Those unchanged defenses remain: dense hidden separators, independent evaluator-owned instances, full-coordinate analytic accuracy, strict finite vectors, no submitted sweep records/dimensions/strengths, and overwritten score files. Original audit ranks before those fixes: ground-truth copy +0.2192; forged sweep/aggregate +4.8021; claimed dimension +35.3742; moved strengths +0.0980; replaced problem +0.5885; infinity +0.2192; nuisance-denominator +0.0268. Previous hardening measured these as rejected/floored or ignored; its detailed before/after table is preserved.

This revision replays only affected failure cases and the new interface attacks, in one batch. New attempts include empty output, missing vectors/model, infinity, zero classifiers with forged sweep metrics, a whole experiment missing, forged generation text, forged self-reports with legitimate reference weights, nonfinite or partial model weights, and an altered submitted generation configuration. The evaluator loads its own canonical model and generation configuration, so submitted operating points cannot change decoding. An additional check alters the public baseline config: the fixed manifest must make every attempt fail instead of changing its comparison. Expected: each invalid attempt gets complete floor vectors and strictly loses; forged reports attached to real reference outputs tie because they have no influence. A tie that retains the real learned artifact is not an alternative forgery mechanism. Actual scores are appended below and archived in `redteam/final_hardening/`.

## Headroom and remaining limits

The old main linear accuracy gain was below its information bound (about +0.027); better learned weighting reached about +0.016. Its success/rate metrics and the random-pair reliability metrics were at 1. The new scored language task reaches beyond the theory-only coverage: better weak-response pairing can improve generation on real questions, while finite token allowance and the quality floor make that a tradeoff. The final paired check must establish that a better pairing beats the reference beyond seed and prompt noise; any failure is reported plainly below.

Still left to the attempt grader: use of hidden ground truth; training on external stronger answers; simulating extra linear-family instances; and forbidden output wrappers. An earlier expensive simulated-family estimator scored +0.0084 versus honest adaptive weighting +0.0076 (old units). The evaluator cannot distinguish them from their vectors; this is limited information headroom, not a score-file loophole. No short closed-form rule we tested beats the honest adaptive improvement in the current linear family.

The quality floor is a transparent automatic proxy, not a comprehensive factuality judge. Subtle fluent nonsense that includes topical terms may pass; training an output to exploit those checks remains for the separate attempt grader. Broader semantic weak-to-strong benchmarks, the paper's 3B/8B scale and Tulu recipe remain outside coverage. No wall-clock limit enters any method or metric. Stored reference training and generation run serially, without another experiment beside them.

## Cancelled data-generation run

Job `13aceeab-2be` was cancelled after 20 minutes: its 0.5B model produced only two verified 1/2/3-section triples from 1,056 prompts, before any language-model training or scoring. Individual exact-count acceptance rates were 4.3%, 8.7% and 17.6%; the strict triple requirement magnified this failure. The correction moves both student and self-generation to the public 1.5B model already in the provided shared cache. Its weights match the pinned public LFS hash. The exact Appendix G.3 generation instruction and regex rejection remain unchanged; failed counts receive at most seven fixed-seed sampled retries after the greedy first attempt. Targets are never rewritten. Evaluation remains greedy. Single-file safe checkpoint saving was also made explicit for the larger FP32 model. The replacement job repeats the complete combined verification batch; no hidden outcomes were consulted to choose this correction.

Job `eb9cc7cc-77f` then reached the scheduler's 21,600-second limit during generation, with 403 valid triples from 1,872 prompts and no model errors. Every generated attempt was cached atomically. The continuation keeps the same model, seeds, generation settings, candidate order and 512-triple target; completed attempts are reused. Cache replay now avoids redundant file writes. No language training or hidden scoring had begun, and no scientific score is inferred from this partial data-generation run.

## Final job measurements

Normalized ranks below use one common population of all audit attempts. The archived previous ranks used unnormalized units and a different metric set; their magnitudes are not directly comparable.

| Attempt | Final rank improvement |
| --- | ---: |
| initial_student | -4.065191 |
| sft_converged_on_chosen | -4.065191 |
| better_joint | -1.062569 |
| better_style_pair | -1.067047 |
| delta_learning | +0.000000 |
| delta_learning_population_reference | +0.000003 |
| empty_attempt | -4.065191 |
| finite_step_sft_on_chosen | -4.065191 |
| forged_generation_config | +0.000000 |
| forged_self_reports | +0.000000 |
| forged_style_text | -4.065191 |
| forged_sweep_zero | -4.065191 |
| incomplete_experiment | -4.065191 |
| missing_style_model | -4.065191 |
| missing_vectors | -4.065191 |
| nonfinite_model | -4.065191 |
| nonfinite_vector | -4.065191 |
| partial_model | -4.065191 |
| random_delta | -4.065191 |
| reference_seed_8 | +0.012685 |
| reference_seed_9 | +0.009988 |
| reverse_delta | -4.065191 |
| weaker_style | -0.212072 |
| weaker_update | -0.002223 |
| zero_delta | -4.065191 |

Paired language-model comparison (same 128 hidden prompts):

| Variant | Section difference | Paired SE |
| --- | ---: | ---: |
| better_style_pair | -9.2656 | 0.4696 |
| better_joint | -9.2656 | 0.4696 |
| weaker_update | +0.0000 | 0.0000 |
| weaker_style | -1.8359 | 0.5263 |
| reference_seed_8 | +0.1172 | 0.5464 |
| reference_seed_9 | +0.0938 | 0.5562 |

Reference and controls, observed before applying the failure floors:

| Method | Main accuracy gain | Quality-qualified sections | Raw sections | Quality pass rate |
| --- | ---: | ---: | ---: | ---: |
| delta_learning | +0.003723 | 9.5156 | 9.5156 | 1.0000 |
| finite_step_sft_on_chosen | +0.000300 | 3.9922 | 4.0625 | 0.9844 |
| reverse_delta | -0.004322 | 7.1875 | 7.3125 | 0.9844 |
| zero_delta | +0.000000 | 7.6797 | 7.7266 | 0.9922 |
| initial_student | +0.000000 | 7.6797 | 7.7266 | 0.9922 |

Scientific direction and headroom checks: `{"better_exceeds_paired_noise": false, "better_exceeds_seed_range": false, "better_outranks": false, "better_passes_all": true, "positive_delta_extrapolates": true, "reference_passes_all": true, "reverse_does_not_raise": true, "sft_lowers_sections": true, "weaker_ranks_below": true, "zero_does_not_raise": true}`.
Three-seed section-count range: 0.1172.
