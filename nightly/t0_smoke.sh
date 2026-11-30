#!/usr/bin/env bash
# T0 smoke test: run the three pipeline stages as specified and time each one.
# Usage (from worktree root): bash nightly/t0_smoke.sh > nightly/logs/T0-smoke.log 2>&1
source nightly/env.sh
python -c "import torch; print('mps built:', torch.backends.mps.is_built(), '| mps available:', torch.backends.mps.is_available())"

stage() {
  echo "=== STAGE: $* ==="
  local t0=$(date +%s)
  "$@"
  local rc=$?
  echo "=== END: $* | exit=$rc | wall=$(( $(date +%s) - t0 ))s ==="
  return $rc
}

stage python scripts/check_sae_sanity.py &&
stage python scripts/extract_sae_codes.py --docs-per-cat 5 --tag smoke &&
stage python scripts/contrast.py --tag smoke
