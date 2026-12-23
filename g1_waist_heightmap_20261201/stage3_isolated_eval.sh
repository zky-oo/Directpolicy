#!/bin/bash
set -euo pipefail
source ./stage3_env.sh
exec bwrap --ro-bind / / --dev-bind /dev /dev --proc /proc \
  --bind "$PWD" "$PWD" --bind "$PWD/stage3_runtime/torch_extensions" "$TORCH_EXTENSIONS_DIR" \
  --bind "$PWD/stage3_runtime/warp" "$WARP_CACHE_DIR" --chdir "$PWD" "$@"
