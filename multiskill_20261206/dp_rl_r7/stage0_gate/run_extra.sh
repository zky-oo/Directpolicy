#!/usr/bin/env bash
set -euo pipefail
CKPT="${1:?checkpoint path required}"
OUT="${2:?output dir required}"
base=/data/g1_stairs_work
export TMPDIR="$base/tmp" TEMP="$base/tmp" TMP="$base/tmp"
export TORCH_HOME="$base/cache/torch_home"
export WARP_CACHE_DIR="$base/cache/warp_0"
export XDG_CACHE_HOME="$base/cache/xdg_0"
export TORCH_EXTENSIONS_DIR="$base/cache/torch_extensions"
export CUDA_CACHE_PATH="$base/cache/xdg_0/cuda"
export TRITON_CACHE_DIR="$base/cache/triton_0"
mkdir -p "$TMPDIR" "$TORCH_HOME" "$WARP_CACHE_DIR" "$XDG_CACHE_HOME" "$TORCH_EXTENSIONS_DIR" "$CUDA_CACHE_PATH" "$TRITON_CACHE_DIR" "$OUT/logs"

EVAL=/data/g1_stairs_work/multiskill_20261206/scripts/eval_multiskill_dp.py
RUN=/data/g1_stairs_work/multiskill_20261206/scripts/run_3090_data.sh

(
  CUDA_VISIBLE_DEVICES=0 $RUN python -u "$EVAL" --worker --checkpoint "$CKPT" --output "$OUT/stairs_down_d6"     --terrain stairs_down --delay-substeps 6 --num-envs 16 --vx 0.50 --seed 20261306     --cfg-mode off --cfg-scale 1.0 --noisy-depth > "$OUT/logs/gpu0_sd6.log" 2>&1
  CUDA_VISIBLE_DEVICES=0 $RUN python -u "$EVAL" --worker --checkpoint "$CKPT" --output "$OUT/low_platforms_single_d4"     --terrain low_platforms_single --delay-substeps 4 --num-envs 16 --vx 0.50 --seed 20261706     --cfg-mode off --cfg-scale 1.0 --noisy-depth > "$OUT/logs/gpu0_lps4.log" 2>&1
) &
P0=$!

(
  CUDA_VISIBLE_DEVICES=1 $RUN python -u "$EVAL" --worker --checkpoint "$CKPT" --output "$OUT/low_platforms_single_d6"     --terrain low_platforms_single --delay-substeps 6 --num-envs 16 --vx 0.50 --seed 20261706     --cfg-mode off --cfg-scale 1.0 --noisy-depth > "$OUT/logs/gpu1_lps6.log" 2>&1
) &
P1=$!

(
  CUDA_VISIBLE_DEVICES=2 $RUN python -u "$EVAL" --worker --checkpoint "$CKPT" --output "$OUT/stepping_stones_columns_d6"     --terrain stepping_stones_columns --delay-substeps 6 --num-envs 16 --vx 0.45 --seed 20261506     --cfg-mode off --cfg-scale 1.0 --noisy-depth > "$OUT/logs/gpu2_st6.log" 2>&1
) &
P2=$!

wait $P0 $P1 $P2
echo 'STAGE0_EXTRA_BASELINES_DONE'
