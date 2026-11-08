#!/bin/bash
# Reproduce the reference end to end (method, baselines, controls, both
# evaluation slices) and validate the workspace.  The hardening audit of
# variants and shortcuts is `python redteam/hardening/audit.py` (run after
# this script; see HARDENING.md).
set -e

cd /home/user

bash scripts/reproduce.sh
python validate.py --compare --post-design
