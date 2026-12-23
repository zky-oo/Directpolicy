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
  --nproc_per_node=3 --master_port=29561 \
  /data/g1_stairs_work/multiskill_20261206/scripts/stage4_distill_r5.py \
  --teacher /data/g1_stairs_work/multiskill_20261206/dp_final_r4/student_final.pt \
  --base-index /data/g1_stairs_work/multiskill_20261206/datasets/phase2_raw/dataset_index.json \
  --extra-index /data/g1_stairs_work/multiskill_20261206/datasets/dagger_r5/extra_merged_r5_index.json \
  --output /data/g1_stairs_work/multiskill_20261206/dp_final_r5_distill_v2 \
  --steps 2800 --batch-per-gpu 48 --lr 2.0e-5 --min-lr 1.5e-6 --warmup 150 \
  --ema-rate 0.995 --save-interval 400 --log-interval 50 --num-workers 2 --seed 20261211 \
  --alpha-r5 0.65 --alpha-dag-stones 0.35 --alpha-dag 0.0 --alpha-base 0.0 \
  --delta-clip 0.60 --cf-scale 1.30 --cf-prob 0.28 --det-prob 0.75
