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
set +u  # module and conda activation scripts reference unset variables
source scripts/activate_env.sh
set -u

nvidia-smi
# SCRIPT selects the experiment, e.g. SCRIPT=scripts/run_instr_position.sh
bash "${SCRIPT:-scripts/run_all.sh}"
