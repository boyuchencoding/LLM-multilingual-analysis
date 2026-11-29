#!/bin/bash
# Slurm wrapper for scripts/run_all.sh on one GPU.
# Usage (from the repo root):
#   sbatch --account=<your_account> scripts/run_all.sbatch
#   SMOKE=1 sbatch --account=<your_account> --time=00:30:00 scripts/run_all.sbatch
# A 7-8B model fits on one L40S/H100/H200; Slurm picks the partition.
#SBATCH --job-name=mling
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=08:00:00
#SBATCH --output=logs/%x_%j.out
set -euo pipefail

cd "$SLURM_SUBMIT_DIR"
SCRATCH_DIR=${SCRATCH:-/scratch/$USER}
export HF_HOME=${HF_HOME:-$SCRATCH_DIR/hf_cache}
source "${VENV:-$SCRATCH_DIR/venvs/mling}/bin/activate"

nvidia-smi
bash scripts/run_all.sh
