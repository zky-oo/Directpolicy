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
mkdir -p "$DIR/evals/native_reval_lp16"

PY="$DIR/scripts/run_3090_data.sh python"
EV="$DIR/scripts/native_reval/eval_unified.py"
EVB="$DIR/scripts/group_b/eval_b1_b2.py"
RG="$DIR/baselines/group_b/refgen_r5/student_final.pt"
TR="$DIR/baselines/group_b/tracker_ddp_v8/tracker_latest.pt"

run_lp() {
  local gpu=$1 tag=$2 ckpt=$3 extra=$4
  for t in low_platforms low_platforms_single; do
    for dly in 4 6 8; do
      local odir="$DIR/evals/native_reval_lp16/${tag}/${t}_d${dly}"
      if [ -s "$odir/result.json" ]; then continue; fi
      mkdir -p "$odir"
      CUDA_VISIBLE_DEVICES="$gpu" ${PY} "$EV"         --checkpoint "$ckpt" --output "$odir"         --terrain "$t" --delay-substeps "$dly" --levels 1,2,3,4,5,6 ${extra}         > "$odir/eval.log" 2>&1
      echo "[LP16-G${gpu}] DONE ${tag} ${t}_d${dly} at $(date -u)"
    done
  done
}

# GPU 0: ours, r4_off, r4_cfg (18 runs) + B1/B2 low_platforms_d4 (2 runs)
(
  run_lp 0 ours_r5_distill "$DIR/dp_final_r5_distill/student_final.pt" '--cfg-mode off'
  run_lp 0 r4_off          "$DIR/dp_final_r4/student_final.pt"         '--cfg-mode off'
  run_lp 0 r4_cfg          "$DIR/dp_final_r4/student_final.pt"         '--cfg-mode cfg_step2 --cfg-scale 1.25'
  mkdir -p "$DIR/evals/native_reval_lp16/b1_5hz/low_platforms_d4" "$DIR/evals/native_reval_lp16/b2_50hz/low_platforms_d4"
  CUDA_VISIBLE_DEVICES=0 ${PY} "$EVB" --refgen "$RG" --tracker "$TR" --output "$DIR/evals/native_reval_lp16/b1_5hz/low_platforms_d4" --terrain low_platforms --delay-substeps 4 --replan-interval 10 --levels 1,2,3,4,5,6 --vx 0.5 --seconds 15.0 --goal-distance 3.0 --seed 20261806 > "$DIR/evals/native_reval_lp16/b1_5hz/low_platforms_d4/eval.log" 2>&1
  CUDA_VISIBLE_DEVICES=0 ${PY} "$EVB" --refgen "$RG" --tracker "$TR" --output "$DIR/evals/native_reval_lp16/b2_50hz/low_platforms_d4" --terrain low_platforms --delay-substeps 4 --replan-interval 1 --levels 1,2,3,4,5,6 --vx 0.5 --seconds 15.0 --goal-distance 3.0 --seed 20261806 > "$DIR/evals/native_reval_lp16/b2_50hz/low_platforms_d4/eval.log" 2>&1
  echo "=== LP16_G0_DONE at $(date -u) ==="
) > "$DIR/evals/native_reval_lp16/gpu0.log" 2>&1 &
P0=$!

# GPU 1: pm1_frame, a2_transformer_reg, a1_mlp (18 runs)
(
  run_lp 1 pm1_frame          "$DIR/ablations/pm1_frame/student_final.pt"                '--pm1 --cfg-mode off'
  run_lp 1 a2_transformer_reg "$DIR/baselines/group_a/a2_transformer_reg/student_final.pt" '--group-a'
  run_lp 1 a1_mlp             "$DIR/baselines/group_a/a1_mlp/student_final.pt"             '--group-a'
  echo "=== LP16_G1_DONE at $(date -u) ==="
) > "$DIR/evals/native_reval_lp16/gpu1.log" 2>&1 &
P1=$!

# GPU 2: pretrain_v2, dagger_r2, final_r3 (18 runs)
(
  run_lp 2 pretrain_v2 "$DIR/dp_pretrain_v2/student_final.pt" '--cfg-mode off'
  run_lp 2 dagger_r2   "$DIR/dp_dagger_r2/student_final.pt"   '--cfg-mode off'
  run_lp 2 final_r3    "$DIR/dp_final_r3/student_final.pt"    '--cfg-mode off'
  echo "=== LP16_G2_DONE at $(date -u) ==="
) > "$DIR/evals/native_reval_lp16/gpu2.log" 2>&1 &
P2=$!

wait "$P0" "$P1" "$P2"
echo "=== LP16_ALL_DONE at $(date -u) ==="
