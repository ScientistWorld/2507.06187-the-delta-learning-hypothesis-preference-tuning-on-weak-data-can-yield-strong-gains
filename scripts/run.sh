#!/bin/bash
# Example job script submitted via the end-of-turn YAML block.
#
# This runs inside the compute container with:
#   - Your workspace mounted at /home/user
#   - GPU(s) available
#   - No internet access
#
# Make sure all data, code, and dependencies are already in the
# workspace or baked into the container before submitting.

set -e

cd /home/user

bash scripts/method.sh \
  --dimension 2048 \
  --sgd-steps 160 \
  --batch-size 2048 \
  --sft-steps 160 \
  --sft-learning-rate 0.01 \
  --pair-sweep-size 128 \
  --seed 7

python validate.py --compare
