# Progress

## What Works

- Implemented the paper's Section 6 logistic-regression delta-learning procedure.
- Added an evaluator that reads saved method artifacts and computes population accuracy independently of `method/`.
- Packaged shell scripts for method execution, evaluation, download no-op, and end-to-end reproduction.

## Results

- Pending compute-node run. The local environment is missing NumPy, so the full method will be run through the container setup path.

## Remaining

- Submit a CPU test job to verify the method runs end-to-end and writes `scoring/scores.json`.
- If the CPU reproduction supports the core claim, add a richer controlled LLM-style bold-section DPO experiment if budget remains.

## Issues

- The paper markdown says "GitHub Repo" but does not expose a repository URL.
- The exact 8B LLM experiments require substantial model downloads and GPU time; this first package targets the paper's tractable theoretical experiment.

## Deviations from Paper

- Paper's main empirical experiments use 3B-8B language models with DPO on response pairs. This initial reproduction implements the paper's Section 6 logistic-regression delta-learning setup instead, because it is fully specified, faithful to the preference-update computation, and feasible as a first verified benchmark within the current environment.
