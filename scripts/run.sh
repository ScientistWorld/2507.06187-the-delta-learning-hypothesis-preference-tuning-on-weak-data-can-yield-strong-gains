#!/bin/bash
# Reproduce the reference end to end (method, baselines, controls, both
# evaluation slices) and validate the workspace.  The hardening audit of
# variants and shortcuts is `python redteam/hardening/audit.py` plus
# `python redteam/hardening/extra_case_adaptive.py` (run after this script and
# after copying scoring/scores_test.json to
# redteam/hardening/reference_scores_test.json; see HARDENING.md).
set -e

cd /home/user

bash scripts/reproduce.sh
python validate.py --compare --post-design
