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
  --nproc_per_node=3 --master_port=29560 \
  /data/g1_stairs_work/multiskill_20261206/scripts/train_dp_ddp_r5.py \
  --index /data/g1_stairs_work/multiskill_20261206/datasets/phase2_raw/dataset_index.json \
  --extra-index /data/g1_stairs_work/multiskill_20261206/datasets/dagger_r5/extra_merged_r5_index.json \
  --init-from /data/g1_stairs_work/multiskill_20261206/dp_final_r4/student_final.pt \
  --output /data/g1_stairs_work/multiskill_20261206/dp_final_r5_v2 \
  --steps 4000 --batch-per-gpu 80 --grad-accum 1 \
  --peak-lr 1.8e-5 --warmup 200 --ema-rate 0.992 \
  --p-uncond 0.15 --adj-weight 0.5 --pair-ratio 0.5 \
  --dagger-ratio 0.45 --flat-onset-ratio 0.30 \
  --r5-pool-prob 0.45 --r4-pool-prob 0.30 --handoff-prob 0.40 \
  --save-steps 1000,2000,3000,4000 --eval-interval 1000 \
  --num-workers 4 --seed 20261210 \
  --skill-weights stepping_stones_columns:0.22,low_platforms:0.20,flat:0.16,stairs_up:0.12,stairs_down:0.12,gap:0.09,slopes:0.09
