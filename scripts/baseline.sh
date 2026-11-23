#!/bin/bash
# Run the baselines and the paper's negative controls.
#
#   finite_step_sft_on_chosen  logistic SFT on the chosen source's pseudo-labels
#                              (same optimizer budget as the reference)
#   reverse_delta              preference for the rejected source (negative delta)
#   zero_delta                 identical sources (zero delta); for the language
#                              model, two different responses with equal section counts
#   random_delta               random preference direction
#
# The evaluator additionally reports two rows it builds itself:
# initial_student and sft_converged_on_chosen (direct imitation of the chosen
# source, i.e. converged SFT).
#
# Usage:
#   bash scripts/baseline.sh

set -e

cd /home/user

python baseline/logistic_sft.py --name finite_step_sft_on_chosen
python method/logistic_delta_train.py --name reverse_delta --variant reverse
python method/logistic_delta_train.py --name zero_delta --variant zero
python method/logistic_delta_train.py --name random_delta --variant random
python method/style_dpo.py --name finite_step_sft_on_chosen --mode sft --lr 0.00005
python method/style_dpo.py --name reverse_delta --mode reverse --from-selection
python method/style_dpo.py --name zero_delta --mode zero --from-selection
python scripts/link_reference_models.py
bash scripts/evaluate.sh
