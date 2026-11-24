#!/bin/bash
# Reproduce the reference and controls end to end (serial, one GPU, no
# wall-clock budget) and validate the packaged gym.
set -euo pipefail
cd /home/user
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 TOKENIZERS_PARALLELISM=false
bash scripts/reproduce.sh
python validate.py --compare --post-design
