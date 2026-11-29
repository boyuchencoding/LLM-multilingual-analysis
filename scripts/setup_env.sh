#!/usr/bin/env bash
# One-time environment setup (no GPU needed).
# Creates a conda env on scratch (home quota is small) and runs the CPU tests.
# A conda Python is required: Triton (used by vLLM) compiles a C stub at
# startup and needs Python.h, which the cluster's system Python lacks.
# Run it on a compute node: the login node kills pip while it resolves vLLM's
# dependencies (memory limit). For example:
#   srun --account=<account> --cpus-per-task=4 --mem=32G --time=01:00:00 --pty bash
# Usage: bash scripts/setup_env.sh
# No "set -u": module and conda activation scripts reference unset variables.
set -eo pipefail

SCRATCH_DIR=${SCRATCH:-/scratch/$USER}
ENV_DIR=${ENV_DIR:-$SCRATCH_DIR/conda/mling}
export CONDA_PKGS_DIRS=$SCRATCH_DIR/conda/pkgs
export PIP_CACHE_DIR=$SCRATCH_DIR/pip_cache

# "module" is a shell function that child shells may not inherit.
if ! type module >/dev/null 2>&1; then
  for f in /etc/profile.d/lmod.sh /etc/profile.d/modules.sh /usr/share/lmod/lmod/init/bash; do
    [ -f "$f" ] && source "$f" && break
  done
fi
echo "step: module load"
module load anaconda3/2026.07
echo "step: conda hook ($(command -v conda))"
eval "$(conda shell.bash hook)"
echo "step: create env at $ENV_DIR"
if [ ! -d "$ENV_DIR" ]; then
  # conda-forge only: the Anaconda default channels require accepting their
  # Terms of Service, and conda-forge's Python ships Python.h as well.
  conda create -y -p "$ENV_DIR" --override-channels -c conda-forge python=3.12
fi
conda activate "$ENV_DIR"

python -c "import sysconfig, os; h = os.path.join(sysconfig.get_paths()['include'], 'Python.h'); assert os.path.exists(h), h; print('Python.h found:', h)"
pip install --upgrade pip
pip install -r requirements.txt
python -m pytest -q tests
echo "env ready at $ENV_DIR"
