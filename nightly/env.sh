# Sourced by ~/claude-config/nightly/run.sh (cwd = this worktree).
source "$HOME/miniforge3/etc/profile.d/conda.sh" && conda activate legal-sae
export PYTORCH_ENABLE_MPS_FALLBACK=1
export MPLCONFIGDIR="$PWD/nightly/logs/.mplconfig"   # sandbox: no writes outside the worktree
mkdir -p "$MPLCONFIGDIR"
