# Experiment Overview

## logistic_delta_learning
Tests whether improvement is possible in a weak-supervision classification setting where all supervision sources are individually worse than the initial learner. The experiment also checks that direct training on the better weak source does not explain the improvement.

## teacher_pair_success_rate
Estimates how often random weak-over-weaker teacher pairs satisfy the paper's high-dimensional success condition and improve the learner under the population update. This checks that the result is not limited to one cherry-picked teacher pair.
