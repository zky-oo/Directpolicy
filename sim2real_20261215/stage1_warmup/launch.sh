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

exec /data/g1_stairs_work/multiskill_20261206/scripts/run_3090_data.sh torchrun \
  --nproc_per_node=3 --master_port=29571 \
  /data/g1_stairs_work/sim2real_20261215/scripts/train_dp_rl_sim2real.py \
  --stage warmup \
  --init-from /data/g1_stairs_work/multiskill_20261206/dp_final_r5_distill/student_final.pt \
  --output /data/g1_stairs_work/sim2real_20261215/stage1_warmup \
  --num-envs 48 --horizon 96 --episode-seconds 14.5 \
  --min-iters 60 --max-iters 100 --ev-target 0.85 \
  --critic-lr 3e-4 --value-mb 512 --seed 20261215
