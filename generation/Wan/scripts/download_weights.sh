#!/bin/bash
# Generic Wan2.1 + prompt-refiner weight downloader — no scheduler or
# environment-module assumptions.
#
# Env vars (all optional):
#   WAN_ENV_PREFIX  Conda env created by install_env.sh. Default: ./.env_wan
#   WAN_WEIGHTS_DIR Parent directory for downloaded checkpoints (the "checkpoint"
#                   field in ../config.json names the subdirectory created under
#                   here). Default: ./weights
#   HF_CACHE_DIR    Hugging Face cache dir. Default: $WAN_ENV_PREFIX/.cache/huggingface

set -e

WAN_ENV_PREFIX="${WAN_ENV_PREFIX:-./.env_wan}"
WAN_WEIGHTS_DIR="${WAN_WEIGHTS_DIR:-./weights}"
HF_CACHE_DIR="${HF_CACHE_DIR:-$WAN_ENV_PREFIX/.cache/huggingface}"

mkdir -p "$HF_CACHE_DIR"
source activate "$WAN_ENV_PREFIX"
pip install hf_transfer --no-cache-dir

export HF_HOME="$HF_CACHE_DIR"

LOCAL_DIR="$WAN_WEIGHTS_DIR/wan2.1_weights"
mkdir -p "$LOCAL_DIR"

HF_HUB_ENABLE_HF_TRANSFER=1 huggingface-cli download Wan-AI/Wan2.1-I2V-14B-720P --local-dir "$LOCAL_DIR/Wan2.1-I2V-14B-720P" &
HF_HUB_ENABLE_HF_TRANSFER=1 huggingface-cli download Wan-AI/Wan2.1-FLF2V-14B-720P --local-dir "$LOCAL_DIR/Wan2.1-FLF2V-14B-720P" &
HF_HUB_ENABLE_HF_TRANSFER=1 huggingface-cli download Qwen/Qwen2.5-VL-7B-Instruct --local-dir "$LOCAL_DIR/Qwen2.5-VL-7B-Instruct" &

wait

echo "Downloaded Wan weights to $LOCAL_DIR"
