# Reproduction Milestones

**Current: core_claim**

## Progress Log

### [2026-06-20 03:10] - none
- Read the paper markdown and extracted the central delta-learning hypothesis, DPO/SFT comparisons, and Section 6 logistic-regression formulation.
- Implemented a CPU-feasible Section 6 reproduction and prepared a compute-node smoke test.

### [2026-06-20 03:35] - core_claim
- Replaced the NumPy implementation with a standard-library implementation of the Section 6 population update.
- Ran the method end-to-end and wrote `scoring/scores.json`.
- Verified the core claim on the logistic setting: the initial student scores `0.800000`, weak-teacher SFT scores `0.700000`, and delta learning improves to `0.801974` while both teachers remain weaker than the initial student.
- `python validate.py --compare` passes.

### [2026-06-20 03:58] - core_claim
- Compute-container job `7a53ee4c-8f8` completed with exit code `0`.
- The Apptainer run reproduced the local scores and passed `python validate.py --compare`.

## Stop Justification
- Stopped at `core_claim` after a successful container-verified reproduction of the paper's tractable Section 6 theorem setting.
- Moving to higher milestones would require implementing and running LLM DPO experiments from the paper's empirical sections, which is a substantially larger extension beyond the verified reusable gym now packaged here.
