#!/bin/bash
# Reproduce the reference end to end: the paper's method, the baselines and
# negative controls, then both evaluation slices.
#
# Assumes the container is built and the working directory is /home/user.
# The benchmark is procedural: instance files ship in data/instances/ (train
# instances can be regenerated with `python data/build_train_instances.py`).

set -e

cd /home/user

bash scripts/method.sh
bash scripts/baseline.sh
bash scripts/evaluate_train.sh
bash scripts/evaluate_test.sh
