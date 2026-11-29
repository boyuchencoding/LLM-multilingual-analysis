#!/usr/bin/env bash
# One-time environment setup on the cluster login node (no GPU needed).
# Creates a venv on scratch (home quota is small) and runs the CPU tests.
# Usage: bash scripts/setup_env.sh
set -euo pipefail

SCRATCH_DIR=${SCRATCH:-/scratch/$USER}
VENV=${VENV:-$SCRATCH_DIR/venvs/mling}

python3 --version
python3 -m venv "$VENV"
source "$VENV/bin/activate"
pip install --upgrade pip
# Keep pip's cache off the small home quota.
PIP_CACHE_DIR="$SCRATCH_DIR/pip_cache" pip install -r requirements.txt
python -m pytest -q tests
echo "venv ready at $VENV"
