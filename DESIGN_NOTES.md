# Train/Test Evaluation Design Notes

(Rewritten in the final hardening iteration; the earlier coordinate-fold design was removed. See HARDENING.md.)

- **Instances.** Each instance has its own dense random ground truth `theta_star` (d = 2048), an initial student and two weak sources. Experiment `logistic_delta_learning` uses sources that share part of the student's error direction (loading U[0.65, 0.85]); `teacher_pair_success_rate` uses random independent pairs (Corollary 6.2). Strengths are drawn around 80/70/60.
- **Train split.** 16 + 24 instances in `data/instances/train.json`, public seed, theta_star included (`data/build_train_instances.py`).
- **Test split.** 32 + 48 instances. Ground truth only in `eval/test/test_instances.json` (built with a 128-bit hidden seed by `eval/test/build_test_instances.py`). Public inputs are in `data/instances/test_inputs.json`.
- **Evaluators.** `eval/train/evaluate.py` and `eval/test/evaluate.py` are separate, stdlib-only files with no shared code; neither imports `method/`, and `eval/test` imports nothing from `data/`. Each scores every `checkpoints/<name>/` holding `outputs_{train,test}.json`. Rows: evaluator-owned `initial_student` and `sft_converged_on_chosen`, plus one row per method directory. Missing/invalid outputs → failed row with floor values.
- **Metrics.** Full-dimensional analytic population accuracy. `accuracy_gain` (1.0), `population_accuracy` (0), improved rate (0.01), `success_criterion_met` gate (1.0: valid, mean gain > 0, ≥ 90% improved). Context (source strengths, C1 fraction, imitation-hurts fraction) goes in `_metadata.instance_context`.
