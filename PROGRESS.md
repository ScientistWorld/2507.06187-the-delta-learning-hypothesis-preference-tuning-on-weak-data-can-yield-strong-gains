# Progress

## What Works

- Implemented the paper's Section 6 logistic-regression delta-learning procedure.
- Added an evaluator that reads saved method artifacts and computes population accuracy independently of `method/`.
- Packaged shell scripts for method execution, evaluation, download no-op, and end-to-end reproduction.
- Removed the unnecessary NumPy dependency so the benchmark runs with the Python standard library.

## Results

- Local verified run: `bash scripts/method.sh --dimension 2048 --horizon 0.20 --seed 7`.
- Initial student population accuracy: `0.800000`.
- Chosen weak teacher population accuracy: `0.700000`; rejected weak teacher population accuracy: `0.600000`.
- Direct SFT/imitation of the chosen weak teacher scores `0.700000`, an accuracy gain of `-0.100000`.
- Delta learning scores `0.801974`, an accuracy gain of `+0.001974`.
- `python validate.py --compare` passes.

## Remaining

- Submit a CPU test job to verify the same pure-Python path inside the compute container.
- Higher milestones would require adding one of the paper's controlled LLM DPO experiments, such as bold-section count control or semantic response preference.

## Issues

- The paper markdown says "GitHub Repo" but does not expose a repository URL.
- The exact 8B LLM experiments require substantial model downloads and GPU time; this first package targets the paper's tractable theoretical experiment.

## Deviations from Paper

- Paper's main empirical experiments use 3B-8B language models with DPO on response pairs. This initial reproduction implements the paper's Section 6 logistic-regression delta-learning setup instead, because it is fully specified, faithful to the preference-update computation, and feasible as a first verified benchmark within the current environment.
- `reference.json` uses the Section 6/Remark 6.2 teacher-strength setting as the scoring target: initial student `0.80`, chosen teacher `0.70`, rejected teacher `0.60`, and a strictly positive delta-learning gain threshold. The exact positive finite-step gain depends on the sampled orthogonal directions and the update horizon, so the reproduced score is expected to exceed rather than equal the threshold.
