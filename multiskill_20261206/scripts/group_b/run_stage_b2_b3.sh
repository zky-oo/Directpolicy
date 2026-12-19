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
export NCCL_SOCKET_IFNAME=lo
mkdir -p "$TMPDIR" "$TORCH_HOME" "$WARP_CACHE_DIR" "$XDG_CACHE_HOME" "$TORCH_EXTENSIONS_DIR" "$CUDA_CACHE_PATH" "$TRITON_CACHE_DIR"
cd "$DIR"

echo "=== [1/4] Waiting for existing B0 GPU0/GPU1 workers to finish ==="
while ps -ef | grep -E "run_b0_full\.sh|evals/group_b/b0_v8_full|evals/group_b/oracle" | grep -v grep > /dev/null 2>&1; do
  sleep 15
done
echo "=== Existing B0 workers finished at $(date -u) ==="

echo "=== [2/4] Finishing remaining B0 (low_platforms & gap d4/d6) on GPU 0 & 1 ==="
TRACKER="$DIR/baselines/group_b/tracker_ddp_v8/tracker_latest.pt"
ORACLE_ROOT="$DIR/evals/group_b/oracle"
B0_OUT="$DIR/evals/group_b/b0_v8_full"
run_b0_pair() {
  local gpu=$1 terr=$2 dly=$3
  local tag="${terr}_d${dly}"
  local odir="$ORACLE_ROOT/$tag"
  local bdir="$B0_OUT/$tag"
  mkdir -p "$odir" "$bdir"
  if [[ ! -s "$odir/reference.npz" || ! -s "$odir/result.json" ]]; then
    scripts/group_b/run.sh "$gpu" python scripts/group_b/evaluate.py \
      --mode oracle --terrain "$terr" --delay "$dly" --output "$odir" > "$odir/eval.log" 2>&1
  fi
  if [[ ! -s "$bdir/result.json" ]]; then
    scripts/group_b/run.sh "$gpu" python scripts/group_b/evaluate.py \
      --mode b0 --terrain "$terr" --delay "$dly" --tracker "$TRACKER" \
      --oracle "$odir" --output "$bdir" > "$bdir/eval.log" 2>&1
  fi
  echo "B0_DONE $tag"
}
( run_b0_pair 0 low_platforms 4 && run_b0_pair 0 low_platforms 6 ) &
P0=$!
( run_b0_pair 1 gap 4 && run_b0_pair 1 gap 6 ) &
P1=$!
wait "$P0" "$P1"
cp -rn "$DIR/evals/group_b/b0_ddp_v8/flat_d4" "$B0_OUT/" 2>/dev/null || true
cp -rn "$DIR/evals/group_b/b0_ddp_v8/stairs_up_d4" "$B0_OUT/" 2>/dev/null || true
echo "=== ALL B0 DONE at $(date -u) ==="

echo "=== [3/4] Training 3-GPU DDP Pure-Kinematic PointMap RefGen (4000 steps) ==="
REFGEN_OUT="$DIR/baselines/group_b/refgen_r5"
CUDA_VISIBLE_DEVICES=0,1,2 /data/g1_stairs_work/multiskill_20261206/scripts/run_3090_data.sh \
  /home/zky/RPL_eval_20261024/teacher_screening/runtime/hsgym/bin/torchrun \
  --standalone --nproc_per_node=3 --master_port=29541 \
  "$DIR/scripts/group_b/train_refgen.py" \
  --index "$DIR/datasets/phase2_raw/dataset_index.json" \
  --extra-index "$DIR/datasets/dagger_r5/extra_merged_r5_index.json" \
  --init-from "$DIR/dp_final_r5/student_final.pt" \
  --output "$REFGEN_OUT" \
  --steps 4000 --batch-per-gpu 48 --peak-lr 2e-4 --warmup 300 \
  --p-uncond 0.0 --adj-weight 0.5 --dagger-ratio 0.55 \
  --save-steps 2000,4000 --eval-interval 2000 --log-interval 100 \
  > "$REFGEN_OUT/train.log" 2>&1
echo "=== REFGEN TRAINING DONE at $(date -u) ==="

echo "=== [4/4] Running Stage B-3: B1 (5 Hz) & B2 (50 Hz) on GPUs 0, 1, 2 ==="
REFGEN_CKPT="$REFGEN_OUT/student_final.pt"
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
echo "=== GROUP_B_ALL_STAGES_DONE at $(date -u) ==="
