#!/bin/bash
# Run the paper's proposed method.
#
# This script trains/runs the paper's method using code in method/.
#
# Usage:
#   bash scripts/method.sh

set -e

cd /home/user

python method/logistic_delta_train.py "$@"
OUTPUT_DIR="checkpoints/logistic_delta"
while [ "$#" -gt 0 ]; do
  case "$1" in
    --output-dir)
      OUTPUT_DIR="$2"
      shift 2
      ;;
    --output-dir=*)
      OUTPUT_DIR="${1#*=}"
      shift
      ;;
    *)
      shift
      ;;
  esac
done
bash scripts/evaluate.sh "$OUTPUT_DIR/artifacts.json"
