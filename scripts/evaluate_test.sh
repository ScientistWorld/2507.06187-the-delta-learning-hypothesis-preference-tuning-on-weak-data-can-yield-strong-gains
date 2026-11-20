#!/bin/bash
# Evaluate the held-out test slice.  With no arguments, scores every method
# directory checkpoints/*/, including empty or malformed submissions.
# Ground truth for the test instances lives only in eval/test/.

set -e

cd /home/user

mkdir -p scoring
python eval/test/evaluate.py --output scoring/scores_test.json "$@"
