#!/bin/bash
# Evaluate the visible train slice. Accepts zero or more artifact JSON files or
# checkpoint directories; with no arguments it enumerates checkpoints/*/artifacts.json.

set -e

cd /home/user

mkdir -p scoring
python eval/train/evaluate.py --output scoring/scores_train.json "$@"
