#!/bin/bash
# Installs the Wan2.1 environment and downloads its checkpoints.
# See scripts/install_env.sh and scripts/download_weights.sh for the env vars each accepts.
#
# Optional: export JOBID=<slurm_job_id> to run both steps via
# `srun --jobid=$JOBID --overlap` against an existing interactive allocation.
# Unset: runs directly (bare metal, or already inside a GPU node/shell).

set -e

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

RUN_PREFIX=()
if [ -n "$JOBID" ]; then
    RUN_PREFIX=(srun --jobid="$JOBID" --overlap)
fi

echo "Installing Wan2.1 environment..."
"${RUN_PREFIX[@]}" bash "$SCRIPT_DIR/scripts/install_env.sh"

echo "Downloading Wan2.1 + prompt-refiner weights..."
"${RUN_PREFIX[@]}" bash "$SCRIPT_DIR/scripts/download_weights.sh"
