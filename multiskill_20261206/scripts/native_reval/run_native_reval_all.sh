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
mkdir -p "$TMPDIR" "$DIR/evals/native_reval"

PY="$DIR/scripts/run_3090_data.sh python"
EV="$DIR/scripts/native_reval/eval_unified.py"

CK_OURS="$DIR/dp_final_r5_distill/student_final.pt"
CK_R4="$DIR/dp_final_r4/student_final.pt"
CK_PM1="$DIR/ablations/pm1_frame/student_final.pt"
CK_P0="$DIR/dp_pretrain_v2/student_final.pt"
CK_P2="$DIR/dp_dagger_r2/student_final.pt"
CK_P3="$DIR/dp_final_r3/student_final.pt"
CK_A1="$DIR/baselines/group_a/a1_mlp/student_final.pt"
CK_A2="$DIR/baselines/group_a/a2_transformer_reg/student_final.pt"

run_ev() {
  local gpu=$1 tag=$2 ckpt=$3 terr=$4 dly=$5 extra=$6
  local odir="$DIR/evals/native_reval/${tag}/${terr}_d${dly}"
  if [ -s "$odir/result.json" ]; then
    return 0
  fi
  mkdir -p "$odir"
  CUDA_VISIBLE_DEVICES="$gpu" ${PY} "$EV"     --checkpoint "$ckpt" --output "$odir"     --terrain "$terr" --delay-substeps "$dly" --flat-4mode ${extra}     > "$odir/eval.log" 2>&1
  echo "[G${gpu}] DONE ${tag} ${terr}_d${dly} at $(date -u)"
}

# GPU 0 queue (~54 runs)
(
  for dly in 4 6 8; do run_ev 0 ours_r5_distill "$CK_OURS" flat "$dly" '--cfg-mode off'; done
  for dly in 4 6 8; do run_ev 0 r4_off "$CK_R4" flat "$dly" '--cfg-mode off'; done
  for dly in 4 6 8; do run_ev 0 r4_cfg "$CK_R4" flat "$dly" '--cfg-mode cfg_step2 --cfg-scale 1.25'; done
  for t in stepping_stones_columns gap flat; do
    for dly in 4 6 8; do run_ev 0 pm1_frame "$CK_PM1" "$t" "$dly" '--pm1 --cfg-mode off'; done
  done
  for t in low_platforms low_platforms_single stairs_up stairs_down slopes flat; do
    for dly in 4 6 8; do run_ev 0 pretrain_v2 "$CK_P0" "$t" "$dly" '--cfg-mode off'; done
  done
  for t in stepping_stones_columns gap; do
    for dly in 4 6 8; do run_ev 0 dagger_r2 "$CK_P2" "$t" "$dly" '--cfg-mode off'; done
  done
  for t in stepping_stones_columns gap low_platforms low_platforms_single flat; do
    for dly in 4 6 8; do run_ev 0 a2_transformer_reg "$CK_A2" "$t" "$dly" '--group-a'; done
  done
  echo "=== GPU0_QUEUE_DONE at $(date -u) ==="
) > "$DIR/evals/native_reval/gpu0.log" 2>&1 &
P0=$!

# GPU 1 queue (~51 runs)
(
  for t in low_platforms low_platforms_single stairs_up; do
    for dly in 4 6 8; do run_ev 1 pm1_frame "$CK_PM1" "$t" "$dly" '--pm1 --cfg-mode off'; done
  done
  for t in low_platforms low_platforms_single stairs_up stairs_down slopes flat; do
    for dly in 4 6 8; do run_ev 1 dagger_r2 "$CK_P2" "$t" "$dly" '--cfg-mode off'; done
  done
  for t in stairs_up stairs_down slopes; do
    for dly in 4 6 8; do run_ev 1 a2_transformer_reg "$CK_A2" "$t" "$dly" '--group-a'; done
  done
  for t in stepping_stones_columns gap flat; do
    for dly in 4 6 8; do run_ev 1 a1_mlp "$CK_A1" "$t" "$dly" '--group-a'; done
  done
  echo "=== GPU1_QUEUE_DONE at $(date -u) ==="
) > "$DIR/evals/native_reval/gpu1.log" 2>&1 &
P1=$!

# GPU 2 queue (~51 runs)
(
  for t in stairs_down slopes; do
    for dly in 4 6 8; do run_ev 2 pm1_frame "$CK_PM1" "$t" "$dly" '--pm1 --cfg-mode off'; done
  done
  for t in stepping_stones_columns gap; do
    for dly in 4 6 8; do run_ev 2 pretrain_v2 "$CK_P0" "$t" "$dly" '--cfg-mode off'; done
  done
  for t in stepping_stones_columns gap low_platforms low_platforms_single stairs_up stairs_down slopes flat; do
    for dly in 4 6 8; do run_ev 2 final_r3 "$CK_P3" "$t" "$dly" '--cfg-mode off'; done
  done
  for t in low_platforms low_platforms_single stairs_up stairs_down slopes; do
    for dly in 4 6 8; do run_ev 2 a1_mlp "$CK_A1" "$t" "$dly" '--group-a'; done
  done
  echo "=== GPU2_QUEUE_DONE at $(date -u) ==="
) > "$DIR/evals/native_reval/gpu2.log" 2>&1 &
P2=$!

wait "$P0" "$P1" "$P2"
echo "=== NATIVE_REVAL_ALL_DONE at $(date -u) ==="
