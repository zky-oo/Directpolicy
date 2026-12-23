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

OUT=/data/g1_stairs_work/multiskill_20261206/dp_rl_r7/soups/screen
SOUPS=/data/g1_stairs_work/multiskill_20261206/dp_rl_r7/soups
IT025=/data/g1_stairs_work/multiskill_20261206/dp_rl_r7/stage2_rl/rl_iter025.pt
EVAL=/data/g1_stairs_work/multiskill_20261206/scripts/eval_multiskill_dp.py
RUN=/data/g1_stairs_work/multiskill_20261206/scripts/run_3090_data.sh

run_job() {
  local gpu=$1 name=$2 ckpt=$3 terrain=$4 d=$5 vx=$6 seed=$7
  local sub="$OUT/${name}_${terrain}_d${d}_fuse"
  mkdir -p "$sub"
  CUDA_VISIBLE_DEVICES=$gpu $RUN python -u "$EVAL" --worker     --checkpoint "$ckpt"     --output "$sub" --terrain "$terrain" --delay-substeps "$d"     --num-envs 16 --vx "$vx" --seed "$seed"     --cfg-mode off --cfg-scale 1.0 --noisy-depth     > "$sub/run.log" 2>&1
}

# GPU 0: 9 jobs
(
  run_job 0 soup_s0_70_it175_30 "$SOUPS/soup_s0_70_it175_30.pt" stairs_up 4 0.50 20261206
  run_job 0 soup_s0_70_it175_30 "$SOUPS/soup_s0_70_it175_30.pt" low_platforms 6 0.50 20261806
  run_job 0 soup_s0_70_it175_30 "$SOUPS/soup_s0_70_it175_30.pt" stairs_down 6 0.50 20261306
  run_job 0 soup_s0_70_it175_30 "$SOUPS/soup_s0_70_it175_30.pt" stepping_stones_columns 4 0.45 20261506
  run_job 0 soup_s0_70_it175_30 "$SOUPS/soup_s0_70_it175_30.pt" stepping_stones_columns 6 0.45 20261506
  run_job 0 soup_s0_40_it150_30_it175_30 "$SOUPS/soup_s0_40_it150_30_it175_30.pt" stairs_up 4 0.50 20261206
  run_job 0 soup_s0_40_it150_30_it175_30 "$SOUPS/soup_s0_40_it150_30_it175_30.pt" low_platforms 6 0.50 20261806
  run_job 0 soup_s0_40_it150_30_it175_30 "$SOUPS/soup_s0_40_it150_30_it175_30.pt" stairs_down 6 0.50 20261306
  run_job 0 soup_s0_40_it150_30_it175_30 "$SOUPS/soup_s0_40_it150_30_it175_30.pt" stepping_stones_columns 4 0.45 20261506
) &
P0=$!

# GPU 1: 8 jobs
(
  run_job 1 soup_s0_50_it175_50 "$SOUPS/soup_s0_50_it175_50.pt" stairs_up 4 0.50 20261206
  run_job 1 soup_s0_50_it175_50 "$SOUPS/soup_s0_50_it175_50.pt" low_platforms 6 0.50 20261806
  run_job 1 soup_s0_50_it175_50 "$SOUPS/soup_s0_50_it175_50.pt" stairs_down 6 0.50 20261306
  run_job 1 soup_s0_50_it175_50 "$SOUPS/soup_s0_50_it175_50.pt" stepping_stones_columns 4 0.45 20261506
  run_job 1 soup_s0_50_it175_50 "$SOUPS/soup_s0_50_it175_50.pt" stepping_stones_columns 6 0.45 20261506
  run_job 1 rl_iter025 "$IT025" stairs_up 4 0.50 20261206
  run_job 1 rl_iter025 "$IT025" low_platforms 6 0.50 20261806
  run_job 1 rl_iter025 "$IT025" stairs_down 6 0.50 20261306
) &
P1=$!

# GPU 2: 8 jobs
(
  run_job 2 soup_s0_50_it150_50 "$SOUPS/soup_s0_50_it150_50.pt" stairs_up 4 0.50 20261206
  run_job 2 soup_s0_50_it150_50 "$SOUPS/soup_s0_50_it150_50.pt" low_platforms 6 0.50 20261806
  run_job 2 soup_s0_50_it150_50 "$SOUPS/soup_s0_50_it150_50.pt" stairs_down 6 0.50 20261306
  run_job 2 soup_s0_50_it150_50 "$SOUPS/soup_s0_50_it150_50.pt" stepping_stones_columns 4 0.45 20261506
  run_job 2 soup_s0_50_it150_50 "$SOUPS/soup_s0_50_it150_50.pt" stepping_stones_columns 6 0.45 20261506
  run_job 2 soup_s0_40_it150_30_it175_30 "$SOUPS/soup_s0_40_it150_30_it175_30.pt" stepping_stones_columns 6 0.45 20261506
  run_job 2 rl_iter025 "$IT025" stepping_stones_columns 4 0.45 20261506
  run_job 2 rl_iter025 "$IT025" stepping_stones_columns 6 0.45 20261506
) &
P2=$!

wait $P0 $P1 $P2
echo 'SOUP_SCREEN_DONE'
