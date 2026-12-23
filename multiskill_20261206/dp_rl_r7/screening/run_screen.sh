#!/usr/bin/env bash
set -euo pipefail
base=/data/g1_stairs_work
export TMPDIR="$base/tmp" TEMP="$base/tmp" TMP="$base/tmp"
export TORCH_HOME="$base/cache/torch_home"
export WARP_CACHE_DIR="$base/cache/warp_0"
export XDG_CACHE_HOME="$base/cache/xdg_0"
export TORCH_EXTENSIONS_DIR="$base/cache/torch_extensions"
export CUDA_CACHE_PATH="$base/cache/xdg_0/cuda"
export TRITON_CACHE_DIR="$base/cache/triton_0"
mkdir -p "$TMPDIR" "$TORCH_HOME" "$WARP_CACHE_DIR" "$XDG_CACHE_HOME" "$TORCH_EXTENSIONS_DIR" "$CUDA_CACHE_PATH" "$TRITON_CACHE_DIR"

OUT=/data/g1_stairs_work/multiskill_20261206/dp_rl_r7/screening
CKPT_DIR=/data/g1_stairs_work/multiskill_20261206/dp_rl_r7/stage2_rl
EVAL=/data/g1_stairs_work/multiskill_20261206/scripts/eval_multiskill_dp.py
RUN=/data/g1_stairs_work/multiskill_20261206/scripts/run_3090_data.sh

run_job() {
  local gpu=$1 iter=$2 terrain=$3 d=$4 vx=$5 seed=$6
  local sub="$OUT/iter${iter}_${terrain}_d${d}_fuse"
  mkdir -p "$sub"
  CUDA_VISIBLE_DEVICES=$gpu $RUN python -u "$EVAL" --worker     --checkpoint "$CKPT_DIR/rl_iter${iter}.pt"     --output "$sub" --terrain "$terrain" --delay-substeps "$d"     --num-envs 16 --vx "$vx" --seed "$seed"     --cfg-mode off --cfg-scale 1.0 --noisy-depth     > "$sub/run.log" 2>&1
}

# GPU 0: 12 jobs (iter 200, iter 100, iter 050 partial)
(
  run_job 0 200 stairs_up                 4 0.50 20261206
  run_job 0 200 low_platforms             6 0.50 20261806
  run_job 0 200 stairs_down               6 0.50 20261306
  run_job 0 200 stepping_stones_columns   4 0.45 20261506
  run_job 0 200 stepping_stones_columns   6 0.45 20261506
  run_job 0 100 stairs_up                 4 0.50 20261206
  run_job 0 100 low_platforms             6 0.50 20261806
  run_job 0 100 stairs_down               6 0.50 20261306
  run_job 0 100 stepping_stones_columns   4 0.45 20261506
  run_job 0 100 stepping_stones_columns   6 0.45 20261506
  run_job 0 050 stairs_up                 4 0.50 20261206
  run_job 0 050 low_platforms             6 0.50 20261806
) &
P0=$!

# GPU 1: 12 jobs (iter 175, iter 125, iter 050 rest)
(
  run_job 1 175 stairs_up                 4 0.50 20261206
  run_job 1 175 low_platforms             6 0.50 20261806
  run_job 1 175 stairs_down               6 0.50 20261306
  run_job 1 175 stepping_stones_columns   4 0.45 20261506
  run_job 1 175 stepping_stones_columns   6 0.45 20261506
  run_job 1 125 stairs_up                 4 0.50 20261206
  run_job 1 125 low_platforms             6 0.50 20261806
  run_job 1 125 stairs_down               6 0.50 20261306
  run_job 1 125 stepping_stones_columns   4 0.45 20261506
  run_job 1 125 stepping_stones_columns   6 0.45 20261506
  run_job 1 050 stairs_down               6 0.50 20261306
  run_job 1 050 stepping_stones_columns   4 0.45 20261506
) &
P1=$!

# GPU 2: 11 jobs (iter 150, iter 075, iter 050 last)
(
  run_job 2 150 stairs_up                 4 0.50 20261206
  run_job 2 150 low_platforms             6 0.50 20261806
  run_job 2 150 stairs_down               6 0.50 20261306
  run_job 2 150 stepping_stones_columns   4 0.45 20261506
  run_job 2 150 stepping_stones_columns   6 0.45 20261506
  run_job 2 075 stairs_up                 4 0.50 20261206
  run_job 2 075 low_platforms             6 0.50 20261806
  run_job 2 075 stairs_down               6 0.50 20261306
  run_job 2 075 stepping_stones_columns   4 0.45 20261506
  run_job 2 075 stepping_stones_columns   6 0.45 20261506
  run_job 2 050 stepping_stones_columns   6 0.45 20261506
) &
P2=$!

wait $P0 $P1 $P2
echo 'SCREENING_R7_DONE'
