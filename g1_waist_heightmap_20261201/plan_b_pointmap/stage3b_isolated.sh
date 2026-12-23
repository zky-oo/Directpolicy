#!/bin/bash
set -euo pipefail
plan_b=$(cd "$(dirname "$0")" && pwd)
cd "$plan_b"
source ../stage3_env.sh
export TMPDIR="$plan_b/runtime/tmp"
export MPLCONFIGDIR="$plan_b/runtime/mpl"
export XDG_CACHE_HOME="$plan_b/runtime/cache"
export OPENBLAS_NUM_THREADS=1 CUBLAS_WORKSPACE_CONFIG=:4096:8
warp_cache="$plan_b/runtime/warp"
if [[ "${1:-}" == python && "${3:-}" == eval_waist_pm3d_sparse.py ]]; then
  warp_cache="$plan_b/runtime/sparse_eval_warp"
fi
if [[ "${1:-}" == python && "${3:-}" == eval_waist_pm3d_sparse_v2.py ]]; then
  warp_cache="$plan_b/runtime/sparse_v2_eval_warp"
  export XDG_CACHE_HOME="$warp_cache/xdg"
fi
if [[ "${1:-}" == python && "${3:-}" == eval_waist_pm3d_sparse_v2b.py ]]; then
  warp_cache="$plan_b/runtime/sparse_v2b_eval_warp"
  export XDG_CACHE_HOME="$warp_cache/xdg"
fi
mkdir -p "$TMPDIR" "$MPLCONFIGDIR" "$XDG_CACHE_HOME" runtime/torch_extensions "$warp_cache"
exec bwrap --ro-bind / / --dev-bind /dev /dev --proc /proc \
  --bind "$plan_b" "$plan_b" \
  --bind "$plan_b/runtime/torch_extensions" "$TORCH_EXTENSIONS_DIR" \
  --bind "$warp_cache" "$WARP_CACHE_DIR" \
  --chdir "$plan_b" "$@"
