#!/usr/bin/env bash
#
# Install the Morpheus tracking + scoring + resizing environment.
#
# Works on CUDA clusters and on Apple-silicon / CPU-only machines. The single
# difference is whether SAM2's CUDA extension is built:
#
#   CUDA machine:  bash scripts/install_env.sh          # SAM2_BUILD_CUDA=1 (default)
#   Mac / CPU:     SAM2_BUILD_CUDA=0 bash scripts/install_env.sh
#
# The same environment runs tracking, scoring and resizing (resizing is pure
# OpenCV/CPU and needs no extra dependencies).
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$REPO_ROOT"

: "${SAM2_BUILD_CUDA:=1}"
: "${VENV_DIR:=.venv}"
export SAM2_BUILD_CUDA

echo "==> Repo root: $REPO_ROOT"
echo "==> SAM2_BUILD_CUDA=$SAM2_BUILD_CUDA"

# 1. Fetch the pinned SAM2 checkout (git submodule; falls back to a plain clone).
#    The submodule already records this exact commit; the clone fallback checks it
#    out explicitly so a plain `git clone` (default HEAD) still lands on the same
#    SAM2 source used for the reported results.
SAM2_COMMIT="412c70ccf2e9ff47798d052d93cd5aab1eb39351"
if [ ! -e sam2/setup.py ]; then
    if [ -f .gitmodules ] && git rev-parse --is-inside-work-tree >/dev/null 2>&1; then
        echo "==> Initialising sam2 submodule (pinned to $SAM2_COMMIT)"
        git submodule update --init --recursive sam2 || {
            git clone https://github.com/physics-from-video/sam2_local.git sam2
            git -C sam2 checkout "$SAM2_COMMIT"
        }
    else
        echo "==> Cloning sam2 (pinned to $SAM2_COMMIT)"
        git clone https://github.com/physics-from-video/sam2_local.git sam2
        git -C sam2 checkout "$SAM2_COMMIT"
    fi
fi

# 2. Create a virtual environment (prefer uv; fall back to python -m venv).
if command -v uv >/dev/null 2>&1; then
    echo "==> Creating venv with uv"
    uv venv "$VENV_DIR" --python 3.10
    # shellcheck disable=SC1091
    source "$VENV_DIR/bin/activate"
    PIP_INSTALL=(uv pip install)
else
    echo "==> Creating venv with python -m venv"
    python3 -m venv "$VENV_DIR"
    # shellcheck disable=SC1091
    source "$VENV_DIR/bin/activate"
    python -m pip install --upgrade pip setuptools wheel
    PIP_INSTALL=(pip install)
fi

# 3. Install SAM2 (editable) and build its extension.
echo "==> Installing SAM2"
"${PIP_INSTALL[@]}" -e ./sam2
( cd sam2 && python setup.py build_ext --inplace ) || \
    echo "!! SAM2 extension build failed (expected on CPU/MPS with SAM2_BUILD_CUDA=0); continuing."

# 4. Install the morpheus package + dependencies.
echo "==> Installing morpheus"
"${PIP_INSTALL[@]}" -e .

# 5. Download the SAM2.1 checkpoint (~900 MB) if missing.
if [ ! -f checkpoints/sam2.1_hiera_large.pt ]; then
    echo "==> Downloading SAM2.1 checkpoint"
    ( cd checkpoints && bash download_ckpts.sh )
fi

echo
echo "==> Done. Activate with: source $VENV_DIR/bin/activate"
echo "    Smoke test:  morpheus-track-and-score --help"
