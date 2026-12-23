#!/bin/bash
set -euo pipefail
cd /var/tmp/g1_waist_heightmap_20261201
source ./stage3_env.sh
export MPLCONFIGDIR="$PWD/stage3b_runtime/mpl" XDG_CACHE_HOME="$PWD/stage3b_runtime/cache" OPENBLAS_NUM_THREADS=1
export CUBLAS_WORKSPACE_CONFIG=:4096:8
exec bwrap --ro-bind / / --dev-bind /dev /dev --proc /proc \
  --bind "$PWD" "$PWD" --bind "$PWD/stage3b_runtime/torch_extensions" "$TORCH_EXTENSIONS_DIR" \
  --bind "$PWD/stage3b_runtime/warp" "$WARP_CACHE_DIR" --chdir "$PWD" "$@"
