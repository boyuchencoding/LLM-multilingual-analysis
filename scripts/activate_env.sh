# Source this file to activate the project env:  source scripts/activate_env.sh
SCRATCH_DIR=${SCRATCH:-/scratch/$USER}
# "module" is a shell function that child shells may not inherit.
if ! type module >/dev/null 2>&1; then
  for f in /etc/profile.d/lmod.sh /etc/profile.d/modules.sh /usr/share/lmod/lmod/init/bash; do
    [ -f "$f" ] && source "$f" && break
  done
fi
module load anaconda3/2026.07
eval "$(conda shell.bash hook)"
conda activate "${ENV_DIR:-$SCRATCH_DIR/conda/mling}"
export HF_HOME=${HF_HOME:-$SCRATCH_DIR/hf_cache}
