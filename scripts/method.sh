#!/bin/bash
# Run the paper's method (Section 6 delta learning) on every benchmark instance.
#
# Writes checkpoints/delta_learning/ (mini-batch SGD on the naive preference
# loss, Theorem 6.1 horizon estimated on the train split) and
# checkpoints/delta_learning_population_reference/ (exact population ray at
# the same horizon), then scores the visible train slice into scoring/scores.json.
#
# Usage:
#   bash scripts/method.sh [extra args for method/logistic_delta_train.py]

set -e

cd /home/user

python method/logistic_delta_train.py --name delta_learning --variant delta "$@"
python method/logistic_delta_train.py --name delta_learning_population_reference --variant population "$@"
bash scripts/evaluate.sh
