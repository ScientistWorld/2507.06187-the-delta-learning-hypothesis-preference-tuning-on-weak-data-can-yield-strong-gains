#!/bin/bash
# This verification job runs each reference/control and all new audit cases
# sequentially, with no competing training and no wall-clock method budget.
# Completed generation attempts and finished method artifacts resume from disk.
set -euo pipefail
cd /home/user
bash scripts/reproduce.sh
python redteam/final_hardening/audit.py
python redteam/final_hardening/finalize.py
python validate.py --compare --post-design
