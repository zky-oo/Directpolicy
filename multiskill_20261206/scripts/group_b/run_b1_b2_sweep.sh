#!/usr/bin/env bash
set -euo pipefail
base=/data/g1_stairs_work
DIR="$base/multiskill_20261206"
export TMPDIR="$base/tmp/group_b" TEMP="$base/tmp/group_b" TMP="$base/tmp/group_b"
export TORCH_HOME="$base/cache/torch_home"
export WARP_CACHE_DIR="$base/cache/warp_0"
export XDG_CACHE_HOME="$base/cache/xdg_0"
export TORCH_EXTENSIONS_DIR="$base/cache/torch_extensions"
export CUDA_CACHE_PATH="$base/cache/xdg_0/cuda"
export TRITON_CACHE_DIR="$base/cache/triton_0"
mkdir -p "$TMPDIR" "$TORCH_HOME" "$WARP_CACHE_DIR" "$XDG_CACHE_HOME" "$TORCH_EXTENSIONS_DIR" "$CUDA_CACHE_PATH" "$TRITON_CACHE_DIR"
cd "$DIR"

REFGEN_CKPT="$DIR/baselines/group_b/refgen_r5/student_final.pt"
TRACKER="$DIR/baselines/group_b/tracker_ddp_v8/tracker_latest.pt"
PY="$DIR/scripts/run_3090_data.sh python"
EV="$DIR/scripts/group_b/eval_b1_b2.py"

run_b12() {
  local gpu=$1 mode=$2 replan=$3 terr=$4 dly=$5
  local odir="$DIR/evals/group_b/${mode}/${terr}_d${dly}"
  mkdir -p "$odir"
  CUDA_VISIBLE_DEVICES="$gpu" ${PY} "$EV" \
    --refgen "$REFGEN_CKPT" --tracker "$TRACKER" --output "$odir" \
    --terrain "$terr" --delay-substeps "$dly" --replan-interval "$replan" \
    > "$odir/eval.log" 2>&1
  echo "DONE ${mode} ${terr}_d${dly}"
}

(
  run_b12 0 b1_5hz 10 stepping_stones_columns 4
  run_b12 0 b1_5hz 10 stepping_stones_columns 6
  run_b12 0 b1_5hz 10 stepping_stones_columns 8
  run_b12 0 b2_50hz 1 stepping_stones_columns 4
  run_b12 0 b2_50hz 1 stepping_stones_columns 6
  run_b12 0 b2_50hz 1 stepping_stones_columns 8
) > "$DIR/evals/group_b/b1_5hz/gpu0.log" 2>&1 &
Q0=$!

(
  run_b12 1 b1_5hz 10 stairs_up 4
  run_b12 1 b1_5hz 10 stairs_up 6
  run_b12 1 b1_5hz 10 stairs_up 8
  run_b12 1 b2_50hz 1 stairs_up 4
  run_b12 1 b2_50hz 1 stairs_up 6
  run_b12 1 b2_50hz 1 stairs_up 8
) > "$DIR/evals/group_b/b1_5hz/gpu1.log" 2>&1 &
Q1=$!

(
  run_b12 2 b1_5hz 10 flat 4
  run_b12 2 b1_5hz 10 stairs_down 4
  run_b12 2 b1_5hz 10 low_platforms 4
  run_b12 2 b1_5hz 10 gap 4
  run_b12 2 b2_50hz 1 flat 4
  run_b12 2 b2_50hz 1 stairs_down 4
  run_b12 2 b2_50hz 1 low_platforms 4
  run_b12 2 b2_50hz 1 gap 4
) > "$DIR/evals/group_b/b1_5hz/gpu2.log" 2>&1 &
Q2=$!

wait "$Q0" "$Q1" "$Q2"
echo "B1_B2_SWEEP_DONE at $(date -u)"
