#!/bin/bash
# Hardening job: reference pipeline from the final code, then the audit of
# variants / alternatives / shortcuts through the hidden test, then the final
# reference-only score files.
set -e

cd /home/user

# Undo any tamper left by an interrupted audit, drop stale method directories.
python redteam/hardening/audit.py --restore-only
mkdir -p checkpoints
for d in checkpoints/*/; do
  [ -d "$d" ] || continue
  case "$(basename "$d")" in
    delta_learning|delta_learning_population_reference|finite_step_sft_on_chosen|reverse_delta|zero_delta|random_delta) ;;
    *) rm -rf "$d" ;;
  esac
done

# Reference method, baselines, controls; both slices.
bash scripts/reproduce.sh
mkdir -p redteam/hardening
cp scoring/scores_test.json redteam/hardening/reference_scores_test.json
cp scoring/scores_train.json redteam/hardening/reference_scores_train.json

# Variants, honest alternatives and shortcuts through `bash scripts/evaluate_test.sh`.
python redteam/hardening/audit.py

# Final score files from the reference runs alone.
bash scripts/evaluate.sh
bash scripts/evaluate_train.sh
bash scripts/evaluate_test.sh
python validate.py --compare --post-design
