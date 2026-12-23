#!/usr/bin/env bash
set -euo pipefail
OUT=/data/g1_stairs_work/multiskill_20261206/dp_rl_r6/screening
CKPT_DIR=/data/g1_stairs_work/multiskill_20261206/dp_rl_r6/stage2_rl
EVAL=/data/g1_stairs_work/multiskill_20261206/scripts/eval_multiskill_dp.py
RUN=/data/g1_stairs_work/multiskill_20261206/scripts/run_3090_data.sh

run_job() {
  local gpu=$1 iter=$2 terrain=$3 d=$4 vx=$5 seed=$6
  local sub="$OUT/iter${iter}_${terrain}_d${d}_nofuse"
  mkdir -p "$sub"
  CUDA_VISIBLE_DEVICES=$gpu $RUN python -u "$EVAL" --worker \
    --checkpoint "$CKPT_DIR/rl_iter${iter}.pt" \
    --output "$sub" --terrain "$terrain" --delay-substeps "$d" \
    --num-envs 16 --vx "$vx" --seed "$seed" \
    --cfg-mode off --cfg-scale 1.0 --no-fuse --noisy-depth \
    > "$sub/run.log" 2>&1
}

# GPU 0: 7 jobs
(
  run_job 0 150 stepping_stones_columns 4 0.45 20261506
  run_job 0 150 stepping_stones_columns 6 0.45 20261506
  run_job 0 150 low_platforms           6 0.50 20261806
  run_job 0 150 stairs_down             6 0.50 20261306
  run_job 0 300 stepping_stones_columns 4 0.45 20261506
  run_job 0 300 stepping_stones_columns 6 0.45 20261506
  run_job 0 300 low_platforms           6 0.50 20261806
) &
P0=$!

# GPU 1: 7 jobs
(
  run_job 1 200 stepping_stones_columns 4 0.45 20261506
  run_job 1 200 stepping_stones_columns 6 0.45 20261506
  run_job 1 200 low_platforms           6 0.50 20261806
  run_job 1 200 stairs_down             6 0.50 20261306
  run_job 1 300 stairs_down             6 0.50 20261306
  run_job 1 350 stepping_stones_columns 4 0.45 20261506
  run_job 1 350 stepping_stones_columns 6 0.45 20261506
) &
P1=$!

# GPU 2: 6 jobs
(
  run_job 2 250 stepping_stones_columns 4 0.45 20261506
  run_job 2 250 stepping_stones_columns 6 0.45 20261506
  run_job 2 250 low_platforms           6 0.50 20261806
  run_job 2 250 stairs_down             6 0.50 20261306
  run_job 2 350 low_platforms           6 0.50 20261806
  run_job 2 350 stairs_down             6 0.50 20261306
) &
P2=$!

wait $P0 $P1 $P2
echo "SCREENING_DONE"
