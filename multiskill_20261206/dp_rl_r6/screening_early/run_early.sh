#!/usr/bin/env bash
set -euo pipefail
OUT=/data/g1_stairs_work/multiskill_20261206/dp_rl_r6/screening_early
EVAL=/data/g1_stairs_work/multiskill_20261206/scripts/eval_multiskill_dp.py
RUN=/data/g1_stairs_work/multiskill_20261206/scripts/run_3090_data.sh

run_q() {
  local gpu=$1 tag=$2 ckpt=$3
  for spec in \
    "stairs_up 4 0.50 20261206" \
    "stairs_down 6 0.50 20261306" \
    "stepping_stones_columns 4 0.45 20261506" \
    "low_platforms 6 0.50 20261806"
  do
    set -- $spec
    local terrain=$1 d=$2 vx=$3 seed=$4
    local sub="$OUT/${tag}_${terrain}_d${d}"
    mkdir -p "$sub"
    CUDA_VISIBLE_DEVICES=$gpu $RUN python -u "$EVAL" --worker \
      --checkpoint "$ckpt" --output "$sub" \
      --terrain "$terrain" --delay-substeps "$d" \
      --num-envs 16 --vx "$vx" --seed "$seed" \
      --cfg-mode off --cfg-scale 1.0 --noisy-depth > "$sub/run.log" 2>&1
  done
}

run_q 0 stage0 /data/g1_stairs_work/multiskill_20261206/dp_rl_r6/stage0_distill/stage0_final.pt &
P0=$!
run_q 1 iter050 /data/g1_stairs_work/multiskill_20261206/dp_rl_r6/stage2_rl/rl_iter050.pt &
P1=$!
run_q 2 iter100 /data/g1_stairs_work/multiskill_20261206/dp_rl_r6/stage2_rl/rl_iter100.pt &
P2=$!

wait $P0 $P1 $P2
echo "EARLY_SCREEN_DONE"
