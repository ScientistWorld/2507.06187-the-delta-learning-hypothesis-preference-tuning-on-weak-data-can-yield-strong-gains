#!/bin/bash
# Final reference only, end to end; no wall-clock stopping rules.
set -euo pipefail
cd /home/user
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 TOKENIZERS_PARALLELISM=false
python method/logistic_delta_train.py --name delta_learning --variant delta
python method/logistic_delta_train.py --name delta_learning_population_reference --variant population
python baseline/logistic_sft.py --name finite_step_sft_on_chosen
python method/logistic_delta_train.py --name reverse_delta --variant reverse
python method/logistic_delta_train.py --name zero_delta --variant zero
python method/logistic_delta_train.py --name random_delta --variant random
python data/style_pairs.py
python method/style_dpo.py --name delta_learning --lr 0.000003
python method/style_dpo.py --name finite_step_sft_on_chosen --mode sft --lr 0.00005
python method/style_dpo.py --name reverse_delta --mode reverse --lr 0.000003
python method/style_dpo.py --name zero_delta --mode zero
python scripts/link_reference_models.py
bash scripts/evaluate_train.sh
bash scripts/evaluate_test.sh
cp scoring/scores_train.json scoring/scores.json
