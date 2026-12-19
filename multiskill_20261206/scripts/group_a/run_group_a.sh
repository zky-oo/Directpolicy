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
export NCCL_SOCKET_IFNAME=lo
mkdir -p "$TMPDIR" "$TORCH_HOME" "$WARP_CACHE_DIR" "$XDG_CACHE_HOME" "$TORCH_EXTENSIONS_DIR" "$CUDA_CACHE_PATH" "$TRITON_CACHE_DIR"
cd "$DIR"

TORCHRUN="/home/zky/RPL_eval_20261024/teacher_screening/runtime/hsgym/bin/torchrun"
RUN3090="$DIR/scripts/run_3090_data.sh"
TRAIN="$DIR/scripts/group_a/train_group_a.py"
IDX="$DIR/datasets/phase2_raw/dataset_index.json"
EXTRA="$DIR/datasets/dagger_r5/extra_merged_r5_index.json"

echo "=== [1/2] Launching A2 (Equal-Capacity Transformer-Reg) on GPUs 0 & 1 ==="
CUDA_VISIBLE_DEVICES=0,1 "$RUN3090" "$TORCHRUN" \
  --standalone --nproc_per_node=2 --master_port=29542 "$TRAIN" \
  --arch transformer_reg \
  --index "$IDX" --extra-index "$EXTRA" \
  --output "$DIR/baselines/group_a/a2_transformer_reg" \
  --steps 12000 --batch-per-gpu 64 --grad-accum 1 \
  --peak-lr 3e-4 --warmup 500 --p-uncond 0.0 --adj-weight 0.5 --dagger-ratio 0.55 \
  --save-steps 6000,12000 --eval-interval 3000 --log-interval 200 \
  > "$DIR/baselines/group_a/a2_transformer_reg/train.log" 2>&1 &
PID_A2=$!

echo "=== [1/2] Waiting for b2_50hz/gap_d4 on GPU 2, then launching A1 (DAgger-MLP) on GPU 2 ==="
(
  while ps -ef | grep -E "eval_b1_b2\.py" | grep -v grep > /dev/null 2>&1; do
    sleep 10
  done
  echo "GPU 2 free at $(date -u), starting A1 MLP training"
  CUDA_VISIBLE_DEVICES=2 "$RUN3090" "$TORCHRUN" \
    --standalone --nproc_per_node=1 --master_port=29543 "$TRAIN" \
    --arch mlp \
    --index "$IDX" --extra-index "$EXTRA" \
    --output "$DIR/baselines/group_a/a1_mlp" \
    --steps 12000 --batch-per-gpu 64 --grad-accum 2 \
    --peak-lr 3e-4 --warmup 500 --p-uncond 0.0 --adj-weight 0.5 --dagger-ratio 0.55 \
    --save-steps 6000,12000 --eval-interval 3000 --log-interval 200 \
    > "$DIR/baselines/group_a/a1_mlp/train.log" 2>&1
) &
PID_A1=$!

wait "$PID_A2" "$PID_A1"
echo "=== GROUP A TRAINING DONE at $(date -u) ==="

echo "=== [2/2] Evaluating A1 and A2 across all 8 terrains x {d4, d6, d8} on GPUs 0, 1, 2 ==="
PY="$DIR/scripts/run_3090_data.sh python"
EV="$DIR/scripts/group_a/eval_group_a.py"
run_ev() {
  local gpu=$1 name=$2 ckpt=$3 terr=$4 dly=$5
  local odir="$DIR/evals/group_a/${name}/${terr}_d${dly}"
  mkdir -p "$odir"
  CUDA_VISIBLE_DEVICES="$gpu" ${PY} "$EV" \
    --checkpoint "$ckpt" --output "$odir" \
    --terrain "$terr" --delay-substeps "$dly" \
    > "$odir/eval.log" 2>&1
  echo "DONE ${name} ${terr}_d${dly}"
}

CKPT_A1="$DIR/baselines/group_a/a1_mlp/student_final.pt"
CKPT_A2="$DIR/baselines/group_a/a2_transformer_reg/student_final.pt"

(
  for dly in 4 6 8; do
    for t in stepping_stones_columns gap flat; do
      run_ev 0 a2_transformer_reg "$CKPT_A2" "$t" "$dly"
      run_ev 0 a1_mlp "$CKPT_A1" "$t" "$dly"
    done
  done
) > "$DIR/evals/group_a/gpu0_eval.log" 2>&1 &
E0=$!

(
  for dly in 4 6 8; do
    for t in stairs_up stairs_down slopes; do
      run_ev 1 a2_transformer_reg "$CKPT_A2" "$t" "$dly"
      run_ev 1 a1_mlp "$CKPT_A1" "$t" "$dly"
    done
  done
) > "$DIR/evals/group_a/gpu1_eval.log" 2>&1 &
E1=$!

(
  for dly in 4 6 8; do
    for t in low_platforms low_platforms_single; do
      run_ev 2 a2_transformer_reg "$CKPT_A2" "$t" "$dly"
      run_ev 2 a1_mlp "$CKPT_A1" "$t" "$dly"
    done
  done
) > "$DIR/evals/group_a/gpu2_eval.log" 2>&1 &
E2=$!

wait "$E0" "$E1" "$E2"
echo "=== GROUP_A_ALL_DONE at $(date -u) ==="
