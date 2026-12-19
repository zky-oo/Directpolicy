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
export NCCL_SOCKET_IFNAME=lo
mkdir -p "$TMPDIR" "$DIR/ablations/pm1_frame" "$DIR/evals/ablations/pm1_frame"

TORCHRUN="/home/zky/RPL_eval_20261024/teacher_screening/runtime/hsgym/bin/torchrun"
RUN3090="$DIR/scripts/run_3090_data.sh"

echo "=== [PM1] Training 1-frame PointMap DP (6000 steps, 2-GPU DDP) at $(date -u) ==="
CUDA_VISIBLE_DEVICES=0,1 "$RUN3090" "$TORCHRUN"   --standalone --nproc_per_node=2 --master_port=29546 "$DIR/scripts/ablations/train_pm1_ablation.py"   --index "$DIR/datasets/phase2_raw/dataset_index.json"   --extra-index "$DIR/datasets/dagger_r5/extra_merged_r5_index.json"   --init-from "$DIR/dp_final_r5_distill/student_final.pt"   --output "$DIR/ablations/pm1_frame"   --steps 6000 --batch-per-gpu 64 --grad-accum 1   --peak-lr 1.5e-4 --warmup 300 --p-uncond 0.0 --adj-weight 0.5 --dagger-ratio 0.55   --save-steps 3000,6000 --eval-interval 2000 --log-interval 200   > "$DIR/ablations/pm1_frame/train.log" 2>&1

echo "=== [PM1] Training DONE at $(date -u), starting 24-benchmark eval on GPUs 0 & 1 ==="
PY="$RUN3090 python"
EV="$DIR/scripts/ablations/eval_pm1_ablation.py"
CKPT="$DIR/ablations/pm1_frame/student_final.pt"

run_ev() {
  local gpu=$1 terr=$2 dly=$3
  local odir="$DIR/evals/ablations/pm1_frame/${terr}_d${dly}"
  mkdir -p "$odir"
  CUDA_VISIBLE_DEVICES="$gpu" ${PY} "$EV"     --checkpoint "$CKPT" --output "$odir"     --terrain "$terr" --delay-substeps "$dly"     > "$odir/eval.log" 2>&1
  echo "[PM1] DONE ${terr}_d${dly} at $(date -u)"
}

(
  for t in stepping_stones_columns low_platforms stairs_down flat; do
    for dly in 4 6 8; do
      run_ev 0 "$t" "$dly"
    done
  done
) > "$DIR/evals/ablations/pm1_gpu0.log" 2>&1 &
P0=$!

(
  for t in gap low_platforms_single stairs_up slopes; do
    for dly in 4 6 8; do
      run_ev 1 "$t" "$dly"
    done
  done
) > "$DIR/evals/ablations/pm1_gpu1.log" 2>&1 &
P1=$!

wait "$P0" "$P1"
echo "=== PM1_ALL_DONE at $(date -u) ==="
