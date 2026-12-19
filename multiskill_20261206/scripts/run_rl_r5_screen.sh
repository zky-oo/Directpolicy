#!/usr/bin/env bash
set -euo pipefail

PY="/data/g1_stairs_work/multiskill_20261206/scripts/run_3090_data.sh python"
EV="/data/g1_stairs_work/multiskill_20261206/scripts/eval_multiskill_dp.py"
PROBE="/data/g1_stairs_work/g1_waist_d455_20261201/flat_clean_81301/episode_000.h5"
CKPT_DIR="/data/g1_stairs_work/multiskill_20261206/dp_rl_r5/stage2_rl"
OUT="/data/g1_stairs_work/multiskill_20261206/evals/rl_r5_screen"
TERRAINS="flat,stepping_stones_columns,low_platforms,stairs_down"

eval_one() {
  local gpu="$1" tag="$2" ckpt="$3"
  echo "[GPU${gpu}] START ${tag} d4/d6/d8"
  CUDA_VISIBLE_DEVICES="${gpu}" ${PY} "${EV}" --checkpoint "${ckpt}" --output "${OUT}/${tag}_d4" --terrain "${TERRAINS}" --delay-substeps 4 --cfg-mode off --cfg-scale 1.0 --probe-h5 "${PROBE}"
  CUDA_VISIBLE_DEVICES="${gpu}" ${PY} "${EV}" --checkpoint "${ckpt}" --output "${OUT}/${tag}_d6" --terrain "${TERRAINS}" --delay-substeps 6 --cfg-mode off --cfg-scale 1.0
  CUDA_VISIBLE_DEVICES="${gpu}" ${PY} "${EV}" --checkpoint "${ckpt}" --output "${OUT}/${tag}_d8" --terrain "${TERRAINS}" --delay-substeps 8 --cfg-mode off --cfg-scale 1.0
  echo "[GPU${gpu}] DONE ${tag}"
}

(
  eval_one 0 iter150 "${CKPT_DIR}/rl_iter150.pt"
  eval_one 0 iter100 "${CKPT_DIR}/rl_iter100.pt"
) > "${OUT}/logs/gpu0.log" 2>&1 &
P0=$!

(
  eval_one 1 iter200 "${CKPT_DIR}/rl_iter200.pt"
  eval_one 1 iter050 "${CKPT_DIR}/rl_iter050.pt"
) > "${OUT}/logs/gpu1.log" 2>&1 &
P1=$!

echo "Launched RL screening GPU0=${P0} GPU1=${P1}"
wait "${P0}" "${P1}"
echo "RL_R5_SCREEN_ALL_DONE"
