#!/usr/bin/env bash
set -euo pipefail

PY="/data/g1_stairs_work/multiskill_20261206/scripts/run_3090_data.sh python"
EV="/data/g1_stairs_work/multiskill_20261206/scripts/eval_multiskill_dp.py"
PROBE="/data/g1_stairs_work/g1_waist_d455_20261201/flat_clean_81301/episode_000.h5"
CKPT_DIR="/data/g1_stairs_work/multiskill_20261206/dp_final_r4"
OUT="/data/g1_stairs_work/multiskill_20261206/evals/phase4_r4_screen"

screen_one() {
  local gpu="$1" tag="$2" ckpt="$3"
  echo "[GPU${gpu}] START ${tag} d6 + standing_probe"
  CUDA_VISIBLE_DEVICES="${gpu}" ${PY} "${EV}" \
    --checkpoint "${ckpt}" \
    --output "${OUT}/${tag}_d6" \
    --terrain stairs_down,low_platforms,stepping_stones_columns,flat \
    --delay-substeps 6 \
    --probe-h5 "${PROBE}"
  echo "[GPU${gpu}] START ${tag} d4"
  CUDA_VISIBLE_DEVICES="${gpu}" ${PY} "${EV}" \
    --checkpoint "${ckpt}" \
    --output "${OUT}/${tag}_d4" \
    --terrain stepping_stones_columns,low_platforms,flat \
    --delay-substeps 4
  echo "[GPU${gpu}] DONE ${tag}"
}

screen_one 0 s2000 "${CKPT_DIR}/student_step2000.pt" > "${OUT}/gpu0_s2000.log" 2>&1 &
P0=$!
screen_one 1 s4000 "${CKPT_DIR}/student_step4000.pt" > "${OUT}/gpu1_s4000.log" 2>&1 &
P1=$!
screen_one 2 s6000 "${CKPT_DIR}/student_final.pt"    > "${OUT}/gpu2_s6000.log" 2>&1 &
P2=$!

echo "Launched R4 screen: GPU0=${P0} GPU1=${P1} GPU2=${P2}"
FAIL=0
wait "${P0}" || FAIL=1
wait "${P1}" || FAIL=1
wait "${P2}" || FAIL=1
echo "R4_SCREEN_DONE FAIL=${FAIL}"
exit "${FAIL}"
