#!/usr/bin/env bash
set -euo pipefail
base=/data/g1_stairs_work
DIR="$base/multiskill_20261206"
export TMPDIR="$base/tmp/ablations" TEMP="$base/tmp/ablations" TMP="$base/tmp/ablations"
export TORCH_HOME="$base/cache/torch_home"
export WARP_CACHE_DIR="$base/cache/warp_0"
export XDG_CACHE_HOME="$base/cache/xdg_0"
export TORCH_EXTENSIONS_DIR="$base/cache/torch_extensions"
export CUDA_CACHE_PATH="$base/cache/xdg_0/cuda"
export TRITON_CACHE_DIR="$base/cache/triton_0"
PY="$DIR/scripts/run_3090_data.sh python"
EV="$DIR/scripts/ablations/eval_single_dp.py"

while ps -ef | grep -E 'eval_pm1_ablation\.py' | grep -v grep > /dev/null 2>&1; do
  sleep 10
done
echo "PM1 evals finished at $(date -u), launching DAgger prog helpers on GPUs 0 & 1"

run_one() {
  local gpu=$1 tag=$2 ckpt=$3 terr=$4 dly=$5
  local odir="$DIR/evals/ablations/dagger_prog/${tag}/${terr}_d${dly}"
  if [ -s "$odir/result.json" ]; then
    return 0
  fi
  mkdir -p "$odir"
  CUDA_VISIBLE_DEVICES="$gpu" ${PY} "$EV"     --checkpoint "$ckpt" --output "$odir"     --terrain "$terr" --delay-substeps "$dly" --cfg-mode off     > "$odir/eval.log" 2>&1
  echo "[DAGGER-G${gpu}:${tag}] DONE ${terr}_d${dly} at $(date -u)"
}

(
  for t in stepping_stones_columns gap low_platforms low_platforms_single stairs_up stairs_down slopes flat; do
    for dly in 4 6 8; do
      run_one 0 final_r3 "$DIR/dp_final_r3/student_final.pt" "$t" "$dly"
    done
  done
) > "$DIR/evals/ablations/dagger_prog_gpu0.log" 2>&1 &
P0=$!

(
  for t in flat slopes stairs_down stairs_up low_platforms_single low_platforms gap stepping_stones_columns; do
    for dly in 8 6 4; do
      run_one 1 dagger_r2 "$DIR/dp_dagger_r2/student_final.pt" "$t" "$dly"
    done
  done
  for t in flat slopes stairs_down stairs_up low_platforms_single low_platforms gap stepping_stones_columns; do
    for dly in 8 6 4; do
      run_one 1 final_r3 "$DIR/dp_final_r3/student_final.pt" "$t" "$dly"
    done
  done
) > "$DIR/evals/ablations/dagger_prog_gpu1.log" 2>&1 &
P1=$!

wait "$P0" "$P1"
echo "=== DAGGER_PROG_GPU01_DONE at $(date -u) ==="
