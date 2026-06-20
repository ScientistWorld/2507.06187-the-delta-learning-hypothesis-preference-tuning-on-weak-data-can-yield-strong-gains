#!/bin/bash
set -e

cd /home/user

bash scripts/method.sh \
  --dimension 2048 \
  --sgd-steps 160 \
  --batch-size 2048 \
  --sft-steps 160 \
  --sft-learning-rate 0.01 \
  --pair-sweep-size 512 \
  --seed 7

bash scripts/evaluate_train.sh /home/user/checkpoints/logistic_delta/artifacts.json
bash scripts/evaluate_test.sh /home/user/checkpoints/logistic_delta/artifacts.json
python validate.py --compare
