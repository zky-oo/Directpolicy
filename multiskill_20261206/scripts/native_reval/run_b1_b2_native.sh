#!/usr/bin/env bash
set -euo pipefail
base=/data/g1_stairs_work
DIR="$base/multiskill_20261206"
export TMPDIR="$base/tmp/native_reval" TEMP="$base/tmp/native_reval" TMP="$base/tmp/native_reval"
export TORCH_HOME="$base/cache/torch_home"
export WARP_CACHE_DIR="$base/cache/warp_0"
export XDG_CACHE_HOME="$base/cache/xdg_0"
export TORCH_EXTENSIONS_DIR="$base/cache/torch_extensions"
export CUDA_CACHE_PATH="$base/cache/xdg_0/cuda"
export TRITON_CACHE_DIR="$base/cache/triton_0"

PY="$DIR/scripts/run_3090_data.sh python"
EV="$DIR/scripts/group_b/eval_b1_b2.py"
RG="$DIR/baselines/group_b/refgen_r5/student_final.pt"
TR="$DIR/baselines/group_b/tracker_ddp_v8/tracker_latest.pt"

run_b() {
  local gpu=$1 tag=$2 rep=$3 terr=$4 dly=$5 sec=$6 gdist=$7 seed=$8
  local odir="$DIR/evals/native_reval/${tag}/${terr}_d${dly}"
  mkdir -p "$odir"
  CUDA_VISIBLE_DEVICES="$gpu" ${PY} "$EV"     --refgen "$RG" --tracker "$TR" --output "$odir"     --terrain "$terr" --delay-substeps "$dly" --replan-interval "$rep"     --levels 2,4,6,8 --vx 0.5 --seconds "$sec" --goal-distance "$gdist" --seed "$seed"     > "$odir/eval.log" 2>&1
  echo "[G${gpu}] DONE ${tag} ${terr}_d${dly} at $(date -u)"
}

# 4 runs per GPU (~12 min total)
(
  run_b 0 b1_5hz 10 low_platforms 4 15.0 3.0 20261806
  run_b 0 b1_5hz 10 gap           4 14.0 3.0 20261606
  run_b 0 b2_50hz 1 low_platforms 4 15.0 3.0 20261806
  run_b 0 b2_50hz 1 gap           4 14.0 3.0 20261606
) > "$DIR/evals/native_reval/b_gpu0.log" 2>&1 &
P0=$!

(
  run_b 1 b1_5hz 10 stairs_down   4 14.0 3.0 20261306
  run_b 1 b1_5hz 10 stairs_up     4 14.0 2.5 20261206
  run_b 1 b2_50hz 1 stairs_down   4 14.0 3.0 20261306
  run_b 1 b2_50hz 1 stairs_up     4 14.0 2.5 20261206
) > "$DIR/evals/native_reval/b_gpu1.log" 2>&1 &
P1=$!

(
  run_b 2 b1_5hz 10 stairs_up     6 14.0 2.5 20261206
  run_b 2 b1_5hz 10 stairs_up     8 14.0 2.5 20261206
  run_b 2 b2_50hz 1 stairs_up     6 14.0 2.5 20261206
  run_b 2 b2_50hz 1 stairs_up     8 14.0 2.5 20261206
) > "$DIR/evals/native_reval/b_gpu2.log" 2>&1 &
P2=$!

wait "$P0" "$P1" "$P2"
echo "=== B1_B2_NATIVE_DONE at $(date -u) ==="
