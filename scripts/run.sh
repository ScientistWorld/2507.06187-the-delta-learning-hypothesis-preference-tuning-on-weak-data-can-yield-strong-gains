#!/bin/bash
# Final-hardening verification job: reproduce the reference end to end (method,
# baselines, controls, both evaluation slices), run the hardening audit of
# variants, alternatives and shortcuts through the hidden test, then regenerate
# the reference-only score files and validate.  Resumable: method runs and
# audit cases are cached per instance / per case.
set -e

cd /home/user

# Undo any data tamper and drop audit case directories left by an interrupted run.
python redteam/hardening/audit.py --restore-only
for d in checkpoints/*/; do
  [ -d "$d" ] || continue
  case "$(basename "$d")" in
    delta_learning|delta_learning_population_reference|finite_step_sft_on_chosen|reverse_delta|zero_delta|random_delta) ;;
    *) rm -rf "$d" ;;
  esac
done

bash scripts/reproduce.sh
cp scoring/scores_test.json redteam/hardening/reference_scores_test.json
cp scoring/scores_train.json redteam/hardening/reference_scores_train.json

python redteam/hardening/audit.py

# Reference-only score files (the audit overwrote scores_test.json / scores.json).
bash scripts/evaluate.sh
bash scripts/evaluate_train.sh
bash scripts/evaluate_test.sh
cmp <(python -c "import json;d=json.load(open('scoring/scores_test.json'));print(json.dumps(d['experiments'],sort_keys=True))") \
    <(python -c "import json;d=json.load(open('redteam/hardening/reference_scores_test.json'));print(json.dumps(d['experiments'],sort_keys=True))") \
  && echo "scores_test.json matches the reference run"
python validate.py --compare --post-design
