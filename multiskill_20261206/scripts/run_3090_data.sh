#!/usr/bin/env bash
set -euo pipefail
base=/data/g1_stairs_work
plan="$base/g1_waist_heightmap_20261201/plan_b_pointmap"
source "$plan/../stage3_env.sh"
gpu_slot="${CUDA_VISIBLE_DEVICES:-0}"
gpu_slot="${gpu_slot%%,*}"
[[ "$gpu_slot" =~ ^[012]$ ]]
export TMPDIR="$base/tmp" TEMP="$base/tmp" TMP="$base/tmp" MPLCONFIGDIR="$base/cache/mpl"
export XDG_CACHE_HOME="$base/cache/xdg_${gpu_slot}" WARP_CACHE_DIR="$base/cache/warp_${gpu_slot}"
export TORCH_HOME="$base/cache/torch_home" TRITON_CACHE_DIR="$base/cache/triton_${gpu_slot}"
export TORCH_EXTENSIONS_DIR="$base/cache/torch_extensions" CUDA_CACHE_PATH="$XDG_CACHE_HOME/cuda"
export OPENBLAS_NUM_THREADS=1 CUBLAS_WORKSPACE_CONFIG=:4096:8 PYTHONDONTWRITEBYTECODE=1
export PYTHONPATH="$base/g1_reference_continuity_20261121/reference:${PYTHONPATH:-}"
export WANDB_MODE=disabled HYDRA_FULL_ERROR=1
export HOME="$base/runtime_home"
mkdir -p "$TMPDIR" "$MPLCONFIGDIR" "$XDG_CACHE_HOME" "$WARP_CACHE_DIR" "$TORCH_HOME" "$TRITON_CACHE_DIR" "$TORCH_EXTENSIONS_DIR" "$CUDA_CACHE_PATH" "$HOME"
cd "$plan"
data_avail=$(df -Pk /data/g1_stairs_work | awk 'END {print $4}')
if (( data_avail < 10485760 )); then echo "data disk reserve violated: $data_avail KiB" >&2; exit 70; fi
exec "$@"
