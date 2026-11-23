#!/bin/bash
# Reference and controls, end to end; no wall-clock stopping rules anywhere.
set -euo pipefail
cd /home/user
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 TOKENIZERS_PARALLELISM=false
# Section 6 (linear) reference, controls and SFT baseline.
python method/logistic_delta_train.py --name delta_learning --variant delta
python method/logistic_delta_train.py --name delta_learning_population_reference --variant population
python baseline/logistic_sft.py --name finite_step_sft_on_chosen
python method/logistic_delta_train.py --name reverse_delta --variant reverse
python method/logistic_delta_train.py --name zero_delta --variant zero
python method/logistic_delta_train.py --name random_delta --variant random
# Section 3.1 (language model): self-generated verified pairs, DPO with the
# Appendix G.3 grid selected on the public validation prompts, and controls.
python data/style_pairs.py
python method/style_select.py --name delta_learning
python method/style_dpo.py --name finite_step_sft_on_chosen --mode sft --lr 0.00005
python method/style_dpo.py --name reverse_delta --mode reverse --from-selection
python method/style_dpo.py --name zero_delta --mode zero --from-selection
python scripts/link_reference_models.py
bash scripts/evaluate_train.sh
bash scripts/evaluate_test.sh
cp scoring/scores_train.json scoring/scores.json
