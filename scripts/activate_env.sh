# Source this file to activate the project env:  source scripts/activate_env.sh
SCRATCH_DIR=${SCRATCH:-/scratch/$USER}
module load anaconda3/2026.07
eval "$(conda shell.bash hook)"
conda activate "${ENV_DIR:-$SCRATCH_DIR/conda/mling}"
export HF_HOME=${HF_HOME:-$SCRATCH_DIR/hf_cache}
