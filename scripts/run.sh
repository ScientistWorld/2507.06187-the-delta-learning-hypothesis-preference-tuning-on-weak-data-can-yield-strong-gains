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
  --batch-size 512 \
  --steps 240 \
  --delta-lr 0.045 \
  --sft-lr 0.08 \
  --seed 7

python validate.py --compare
