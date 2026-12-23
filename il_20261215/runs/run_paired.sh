#!/usr/bin/env bash
set -euo pipefail
BASE=/data/g1_stairs_work
RUN=/data/g1_stairs_work/multiskill_20261206/scripts/run_3090_data.sh
PY=/data/g1_stairs_work/il_20261215/scripts/train_il_t0_corr.py

launch_one() {
  local gid="$1" variant="$2" out="$3"
  export CUDA_VISIBLE_DEVICES="$gid"
  export TMPDIR="$BASE/tmp" TEMP="$BASE/tmp" TMP="$BASE/tmp"
  export TORCH_HOME="$BASE/cache/torch_home"
  export WARP_CACHE_DIR="$BASE/cache/warp_il_${variant}"
  export XDG_CACHE_HOME="$BASE/cache/xdg_il_${variant}"
  export TORCH_EXTENSIONS_DIR="$BASE/cache/torch_extensions"
  export CUDA_CACHE_PATH="$BASE/cache/xdg_il_${variant}/cuda"
  export TRITON_CACHE_DIR="$BASE/cache/triton_il_${variant}"
  mkdir -p "$TMPDIR" "$TORCH_HOME" "$WARP_CACHE_DIR" "$XDG_CACHE_HOME" "$TORCH_EXTENSIONS_DIR" "$CUDA_CACHE_PATH" "$TRITON_CACHE_DIR"

  "$RUN" python "$PY" \
    --mode train \
    --variant "$variant" \
    --output "$out" \
    --steps 600 --batch-anchor 32 --batch-corr 16 \
    --lr 1.0e-5 --min-lr 1.0e-6 --warmup 60 \
    --ema-rate 0.985 --det-prob 0.80 \
    --w-corr-t0 0.35 --w-corr-keep 0.15 \
    --down-prob 0.70 --tail-prob 0.35 \
    --save-interval 300 --log-interval 25 \
    --num-workers 2 --seed 20261215 \
    > "$out/train.log" 2>&1
}

launch_one 0 ctrl /data/g1_stairs_work/il_20261215/runs/ctrl_anchor_only &
PID_CTRL=$!
launch_one 2 corr /data/g1_stairs_work/il_20261215/runs/il_t0_corr &
PID_CORR=$!
echo "PID_CTRL=$PID_CTRL LOG=/data/g1_stairs_work/il_20261215/runs/ctrl_anchor_only/train.log"
echo "PID_CORR=$PID_CORR LOG=/data/g1_stairs_work/il_20261215/runs/il_t0_corr/train.log"
wait "$PID_CTRL" "$PID_CORR"
echo "PAIRED_IL_DONE"
