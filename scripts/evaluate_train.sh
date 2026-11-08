#!/bin/bash
# Evaluate the visible train slice.  With no arguments, scores every method
# directory checkpoints/*/ containing outputs_train.json or outputs_test.json.

set -e

cd /home/user

mkdir -p scoring
python eval/train/evaluate.py --output scoring/scores_train.json "$@"
