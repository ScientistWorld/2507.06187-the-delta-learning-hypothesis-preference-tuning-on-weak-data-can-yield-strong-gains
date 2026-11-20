#!/bin/bash
set -euo pipefail
# No package installation is performed by jobs.
uv pip install --system 'numpy==1.26.4' 'torch==2.5.1' 'transformers==4.46.3' 'accelerate==1.1.1' 'safetensors==0.4.5'
# The chosen base image has no torchvision; text-only Transformers needs none.
