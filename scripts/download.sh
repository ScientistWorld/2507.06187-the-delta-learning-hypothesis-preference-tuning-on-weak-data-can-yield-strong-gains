#!/bin/bash
# Download all data and models needed for this environment.
#
# Estimated total download size: 0 GB
# Estimated disk usage after extraction: 0 GB
#
# This benchmark is procedural (Gaussian inputs, linear classifiers).  It has
# no external datasets or pretrained models, so nothing is fetched.  The
# problem instances are small agent-authored files committed under
# data/instances/; the visible train instances are regenerated from a public
# seed by data/build_train_instances.py (idempotent).

set -e

cd /home/user

mkdir -p data/downloads
if [ ! -f data/instances/train.json ]; then
  python data/build_train_instances.py
fi
