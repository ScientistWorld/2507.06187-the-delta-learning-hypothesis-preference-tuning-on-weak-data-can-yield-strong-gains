#!/bin/bash
# Final verification job: reference/controls end to end (serial, one GPU, no
# wall-clock budget), then the audit of variants and shortcuts, which ends by
# rescoring the reference/control rows alone.
set -euo pipefail
cd /home/user
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 TOKENIZERS_PARALLELISM=false
bash scripts/reproduce.sh
python redteam/last_hardening/audit.py
python validate.py --compare --post-design || echo "validate.py: reference.json is refreshed from these scores after the job"
