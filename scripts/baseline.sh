#!/bin/bash
# Run the baselines and the paper's negative controls.
#
#   finite_step_sft_on_chosen  logistic SFT on the chosen source's pseudo-labels
#                              (same optimizer budget as the reference)
#   reverse_delta              preference for the rejected source (negative delta)
#   zero_delta                 identical sources (zero delta)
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
bash scripts/evaluate.sh
