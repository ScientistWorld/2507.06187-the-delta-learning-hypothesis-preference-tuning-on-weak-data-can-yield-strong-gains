#!/bin/bash
# Run the paper's methods (Sections 6 and 3.1) on every benchmark instance.
#
# Writes checkpoints/delta_learning/ (mini-batch SGD on the naive preference
# loss, Theorem 6.1 horizon estimated on the train split) and
# checkpoints/delta_learning_population_reference/ (exact population ray at
# the same horizon), and the Sec 3.1 language model checkpoints/delta_learning/lm
# (one-epoch DPO, Appendix G.3 grid selected on the public validation prompts),
# then scores the visible train slice into scoring/scores.json.
#
# Usage:
#   bash scripts/method.sh [extra args for method/logistic_delta_train.py]

set -e

cd /home/user

python method/logistic_delta_train.py --name delta_learning --variant delta "$@"
python method/logistic_delta_train.py --name delta_learning_population_reference --variant population "$@"
python data/style_pairs.py
python method/style_select.py --name delta_learning
python scripts/link_reference_models.py
bash scripts/evaluate.sh
