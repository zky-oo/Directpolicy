#!/usr/bin/env bash
set -euo pipefail
base=/data/g1_stairs_work
export CUDA_VISIBLE_DEVICES=0,1,2
export TMPDIR="$base/tmp" TEMP="$base/tmp" TMP="$base/tmp"
export TORCH_HOME="$base/cache/torch_home"
export WARP_CACHE_DIR="$base/cache/warp_0"
export XDG_CACHE_HOME="$base/cache/xdg_0"
export TORCH_EXTENSIONS_DIR="$base/cache/torch_extensions"
export CUDA_CACHE_PATH="$base/cache/xdg_0/cuda"
export TRITON_CACHE_DIR="$base/cache/triton_0"
mkdir -p "$TMPDIR" "$TORCH_HOME" "$WARP_CACHE_DIR" "$XDG_CACHE_HOME" "$TORCH_EXTENSIONS_DIR" "$CUDA_CACHE_PATH" "$TRITON_CACHE_DIR"

exec /data/g1_stairs_work/multiskill_20261206/scripts/run_3090_data.sh \
  torchrun --nproc_per_node=3 --master_port=29550 \
  /data/g1_stairs_work/multiskill_20261206/scripts/stage0_distill_dc_r7.py \
  --output /data/g1_stairs_work/multiskill_20261206/dp_rl_r7/stage0_distill \
  --steps 2400 --batch-per-gpu 48 --lr 3e-5 --min-lr 2e-6 --warmup 150 \
  --ema-rate 0.985 --save-interval 400 --log-interval 50 --num-workers 2
