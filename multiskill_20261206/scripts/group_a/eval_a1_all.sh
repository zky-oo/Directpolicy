#!/usr/bin/env bash
set -euo pipefail
base=/data/g1_stairs_work
DIR="$base/multiskill_20261206"
export TMPDIR="$base/tmp/group_a" TEMP="$base/tmp/group_a" TMP="$base/tmp/group_a"
export TORCH_HOME="$base/cache/torch_home"
export WARP_CACHE_DIR="$base/cache/warp_0"
export XDG_CACHE_HOME="$base/cache/xdg_0"
export TORCH_EXTENSIONS_DIR="$base/cache/torch_extensions"
export CUDA_CACHE_PATH="$base/cache/xdg_0/cuda"
export TRITON_CACHE_DIR="$base/cache/triton_0"
mkdir -p "$DIR/evals/group_a/a1_mlp"
PY="$DIR/scripts/run_3090_data.sh python"
EV="$DIR/scripts/group_a/eval_group_a.py"
CKPT="$DIR/baselines/group_a/a1_mlp/student_final.pt"

run_ev() {
  local gpu=$1 terr=$2 dly=$3
  local odir="$DIR/evals/group_a/a1_mlp/${terr}_d${dly}"
  mkdir -p "$odir"
  CUDA_VISIBLE_DEVICES="$gpu" ${PY} "$EV"     --checkpoint "$CKPT" --output "$odir"     --terrain "$terr" --delay-substeps "$dly"     > "$odir/eval.log" 2>&1
  echo "[A1] DONE ${terr}_d${dly} at $(date -u)"
}

(
  for t in stepping_stones_columns gap flat; do
    for dly in 4 6 8; do
      run_ev 0 "$t" "$dly"
    done
  done
) > "$DIR/evals/group_a/a1_gpu0.log" 2>&1 &
P0=$!

(
  for t in stairs_up stairs_down slopes; do
    for dly in 4 6 8; do
      run_ev 1 "$t" "$dly"
    done
  done
) > "$DIR/evals/group_a/a1_gpu1.log" 2>&1 &
P1=$!

(
  for t in low_platforms low_platforms_single; do
    for dly in 4 6 8; do
      run_ev 2 "$t" "$dly"
    done
  done
) > "$DIR/evals/group_a/a1_gpu2.log" 2>&1 &
P2=$!

wait "$P0" "$P1" "$P2"
echo "=== A1_ALL_DONE at $(date -u) ==="
