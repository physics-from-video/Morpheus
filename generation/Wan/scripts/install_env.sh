#!/bin/bash
# Generic Wan2.1 environment installer — no scheduler or environment-module
# assumptions. If your cluster needs `module load cuda`/`module load anaconda`
# (or similar) before conda/nvcc are on PATH, do that before invoking this script.
#
# Env vars (all optional):
#   WAN_REPO_DIR    Checkout of the physics-from-video/Wan2.1 fork (generate_custom.py
#                   must be dropped into it — see ../README.md). Default: ./Wan2.1
#   WAN_ENV_PREFIX  Conda env path to create. Default: ./.env_wan

set -e

WAN_REPO_DIR="${WAN_REPO_DIR:-./Wan2.1}"
WAN_ENV_PREFIX="${WAN_ENV_PREFIX:-./.env_wan}"

rm -rf "$WAN_ENV_PREFIX"
conda create -p "$WAN_ENV_PREFIX" python=3.10 -y
source activate "$WAN_ENV_PREFIX"

cd "$WAN_REPO_DIR"

pip install torch==2.4.0 torchvision==0.19.0 --index-url https://download.pytorch.org/whl/cu121 --no-cache-dir
pip install "huggingface_hub[hf_transfer]" --no-cache-dir
pip install psutil --no-cache-dir
pip install flash-attn==2.7.4.post1 --no-build-isolation --no-cache-dir
pip install -r requirements.txt --no-cache-dir
pip install git+https://github.com/huggingface/transformers@v4.49.0 accelerate hf_transfer --no-cache-dir

python -c "
import torch
print(torch.__version__)
print('CUDA available:', torch.cuda.is_available())
if torch.cuda.is_available():
    print(torch.cuda.get_device_name(0), torch.cuda.get_device_capability(0))
"
