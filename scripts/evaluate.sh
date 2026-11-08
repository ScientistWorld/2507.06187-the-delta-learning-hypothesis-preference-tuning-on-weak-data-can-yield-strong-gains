#!/bin/bash
# Standard evaluation on the visible (train) slice.
#
# Self-contained: uses only eval/train/ and data/instances/train.json, never
# method/.  Scores every method directory checkpoints/<name>/ that contains
# outputs_train.json (a mapping from instance id to a 2048-dim classifier) and
# writes scoring/scores.json.  Optional arguments restrict scoring to specific
# method directories.
#
# Usage:
#   bash scripts/evaluate.sh                     # every checkpoints/*/
#   bash scripts/evaluate.sh checkpoints/my_run  # one method directory

set -e

cd /home/user

mkdir -p scoring
python eval/train/evaluate.py --output scoring/scores.json "$@"
