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
mkdir -p "$TMPDIR" "$DIR/evals/ablations/dagger_prog"

PY="$DIR/scripts/run_3090_data.sh python"
EV="$DIR/scripts/ablations/eval_single_dp.py"

run_ckpt() {
  local tag=$1 ckpt=$2
  for t in stepping_stones_columns gap low_platforms low_platforms_single stairs_up stairs_down slopes flat; do
    for dly in 4 6 8; do
      local odir="$DIR/evals/ablations/dagger_prog/${tag}/${terr:-$t}_d${dly}"
      odir="$DIR/evals/ablations/dagger_prog/${tag}/${t}_d${dly}"
      mkdir -p "$odir"
      CUDA_VISIBLE_DEVICES=2 ${PY} "$EV"         --checkpoint "$ckpt" --output "$odir"         --terrain "$t" --delay-substeps "$dly" --cfg-mode off         > "$odir/eval.log" 2>&1
      echo "[DAGGER:${tag}] DONE ${t}_d${dly} at $(date -u)"
    done
  done
}

run_ckpt pretrain_v2 "$DIR/dp_pretrain_v2/student_final.pt"
run_ckpt dagger_r2 "$DIR/dp_dagger_r2/student_final.pt"
run_ckpt final_r3 "$DIR/dp_final_r3/student_final.pt"
echo "=== DAGGER_PROG_GPU2_DONE at $(date -u) ==="
