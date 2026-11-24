#!/bin/bash
# Second headroom check for the language-model task. The reference and its
# stored scores (scoring/scores_*.json) were produced by the previous job
# (scripts/reproduce.sh) and are not modified here.
set -euo pipefail
cd /home/user
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 TOKENIZERS_PARALLELISM=false
python redteam/last_hardening/audit2.py
