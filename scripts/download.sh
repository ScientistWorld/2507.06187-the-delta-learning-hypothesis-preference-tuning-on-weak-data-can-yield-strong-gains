#!/bin/bash
# Public model (~3.1 GB) and 25,000 Tulu dataset rows; idempotent from an empty clone.
set -euo pipefail
cd /home/user
mkdir -p data/downloads
python3 data/fetch_style_assets.py
if [ ! -f data/instances/train.json ]; then
  python3 data/build_train_instances.py
fi
