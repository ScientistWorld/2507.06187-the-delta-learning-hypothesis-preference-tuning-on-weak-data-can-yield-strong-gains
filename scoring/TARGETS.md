# Targets

Every target below is measured by the independent train and test scripts.

- `logistic_delta_learning`: positive population accuracy gain over the initial learner; at least 90% of instances improved; all classifiers valid. Gain is the primary ranked benefit, improvement rate and success are constraints. Nominal paper theory strengths and probability levels are preserved under underscore keys in reference.json.
- `teacher_pair_success_rate`: positive mean gain and at least 90% of randomly drawn weak-source pairs improve; all classifiers valid. Reliability is ranked. The continuous gain is reported to expose split and seed differences.
- `bold_sections`: greater mean count of bold section headers in useful generated responses on unseen explanatory prompts; quality pass rate at least 80%. The primary ranked benefit is mean sections, with quality rate and success as constraints. The original paper Table 2 numbers remain under `_paper_reported_table_2`, since the model and training set are scaled. Reference (hidden): 10.11 sections vs 7.68 for the initial model; SFT on the preferred responses 3.23; reversed pairs 7.51; equal-count pairs 8.48.

Controls establish the paper's direction: positive relative supervision improves the initial learner and extrapolates beyond the preferred response's three sections; direct imitation of weak responses lowers section production; reversed and zero relative supervision do not increase it. Reference/control measurements and paired better/weaker and seed comparisons are recorded in HARDENING.md. These are scientific checks, not values a submitted method may report.

A failed constraint receives the worst value in all metrics of all experiments. Scores are computed from raw classifiers and evaluator-generated responses; methods never choose comparison instances, baselines, thresholds or test size.
