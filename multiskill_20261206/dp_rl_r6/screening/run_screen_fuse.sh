#!/usr/bin/env bash
set -euo pipefail
OUT=/data/g1_stairs_work/multiskill_20261206/dp_rl_r6/screening
CKPT_DIR=/data/g1_stairs_work/multiskill_20261206/dp_rl_r6/stage2_rl
EVAL=/data/g1_stairs_work/multiskill_20261206/scripts/eval_multiskill_dp.py
RUN=/data/g1_stairs_work/multiskill_20261206/scripts/run_3090_data.sh

run_fuse() {
  local gpu=$1 iter=$2 terrain=$3 d=$4 vx=$5 seed=$6 mode=$7
  local sub="$OUT/iter${iter}_${terrain}_d${d}_${mode}"
  mkdir -p "$sub"
  local extra=""
  if [ "$mode" = "nofuse" ]; then extra="--no-fuse"; fi
  CUDA_VISIBLE_DEVICES=$gpu $RUN python -u "$EVAL" --worker \
    --checkpoint "$CKPT_DIR/rl_iter${iter}.pt" \
    --output "$sub" --terrain "$terrain" --delay-substeps "$d" \
    --num-envs 16 --vx "$vx" --seed "$seed" \
    --cfg-mode off --cfg-scale 1.0 $extra --noisy-depth \
    > "$sub/run.log" 2>&1
}

# GPU 0: iter 150 fuse + d8
(
  run_fuse 0 150 stepping_stones_columns 4 0.45 20261506 fuse
  run_fuse 0 150 stepping_stones_columns 6 0.45 20261506 fuse
  run_fuse 0 150 low_platforms           6 0.50 20261806 fuse
  run_fuse 0 150 stairs_down             6 0.50 20261306 fuse
  run_fuse 0 150 low_platforms           8 0.50 20261806 fuse
  run_fuse 0 150 stairs_down             8 0.50 20261306 fuse
) &
P0=$!

# GPU 1: iter 300 fuse + d8
(
  run_fuse 1 300 stepping_stones_columns 4 0.45 20261506 fuse
  run_fuse 1 300 stepping_stones_columns 6 0.45 20261506 fuse
  run_fuse 1 300 low_platforms           6 0.50 20261806 fuse
  run_fuse 1 300 stairs_down             6 0.50 20261306 fuse
  run_fuse 1 300 low_platforms           8 0.50 20261806 fuse
  run_fuse 1 300 stairs_down             8 0.50 20261306 fuse
) &
P1=$!

# GPU 2: iter 350 fuse + iter 300 d8 nofuse
(
  run_fuse 2 350 stepping_stones_columns 4 0.45 20261506 fuse
  run_fuse 2 350 stepping_stones_columns 6 0.45 20261506 fuse
  run_fuse 2 350 low_platforms           6 0.50 20261806 fuse
  run_fuse 2 350 stairs_down             6 0.50 20261306 fuse
  run_fuse 2 300 low_platforms           8 0.50 20261806 nofuse
  run_fuse 2 300 stairs_down             8 0.50 20261306 nofuse
) &
P2=$!

wait $P0 $P1 $P2
echo "SCREEN_FUSE_DONE"
