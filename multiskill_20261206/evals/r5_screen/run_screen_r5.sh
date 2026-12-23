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

PY="/data/g1_stairs_work/multiskill_20261206/scripts/run_3090_data.sh python"
EV="/data/g1_stairs_work/multiskill_20261206/scripts/eval_multiskill_dp.py"
PROBE="/data/g1_stairs_work/g1_waist_d455_20261201/flat_clean_81301/episode_000.h5"
CKPT_DIR="/data/g1_stairs_work/multiskill_20261206/dp_final_r5"
OUT="/data/g1_stairs_work/multiskill_20261206/evals/r5_screen"

screen_one() {
  local gpu="$1" tag="$2" ckpt="$3"
  echo "[GPU${gpu}] START ${tag} d6 + standing_probe"
  CUDA_VISIBLE_DEVICES="${gpu}" ${PY} "${EV}" \
    --checkpoint "${ckpt}" \
    --output "${OUT}/${tag}_d6" \
    --terrain stairs_down,low_platforms,low_platforms_single,stepping_stones_columns \
    --delay-substeps 6 \
    --probe-h5 "${PROBE}"
  echo "[GPU${gpu}] START ${tag} d4"
  CUDA_VISIBLE_DEVICES="${gpu}" ${PY} "${EV}" \
    --checkpoint "${ckpt}" \
    --output "${OUT}/${tag}_d4" \
    --terrain stairs_up,low_platforms_single,stepping_stones_columns \
    --delay-substeps 4
  echo "[GPU${gpu}] DONE ${tag}"
}

screen_one 0 s2000 "${CKPT_DIR}/student_step2000.pt" > "${OUT}/gpu0_s2000.log" 2>&1 &
P0=$!
screen_one 1 s4000 "${CKPT_DIR}/student_step4000.pt" > "${OUT}/gpu1_s4000.log" 2>&1 &
P1=$!
screen_one 2 s6000 "${CKPT_DIR}/student_step6000.pt" > "${OUT}/gpu2_s6000.log" 2>&1 &
P2=$!

FAIL=0
wait "${P0}" || FAIL=1
wait "${P1}" || FAIL=1
wait "${P2}" || FAIL=1
echo "R5_SCREEN_DONE FAIL=${FAIL}"
exit "${FAIL}"
