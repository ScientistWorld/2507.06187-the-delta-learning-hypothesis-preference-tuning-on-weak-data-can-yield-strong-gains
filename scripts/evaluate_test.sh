#!/bin/bash
# Evaluate the held-out test slice. Accepts zero or more artifact JSON files or
# checkpoint directories; with no arguments it enumerates checkpoints/*/artifacts.json.

set -e

cd /home/user

mkdir -p scoring
python eval/test/evaluate.py --output scoring/scores_test.json --train-scores scoring/scores_train.json "$@"
