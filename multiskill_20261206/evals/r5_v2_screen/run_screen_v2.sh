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
CKPT_DIR="/data/g1_stairs_work/multiskill_20261206/dp_final_r5_v2"
OUT="/data/g1_stairs_work/multiskill_20261206/evals/r5_v2_screen"

S1="${CKPT_DIR}/student_step1000.pt"
S2="${CKPT_DIR}/student_step2000.pt"
S3="${CKPT_DIR}/student_step3000.pt"
S4="${CKPT_DIR}/student_final.pt"

eval_with_probe() {
  local gpu="$1" tag="$2" ckpt="$3"
  CUDA_VISIBLE_DEVICES="${gpu}" ${PY} "${EV}" \
    --checkpoint "${ckpt}" \
    --output "${OUT}/${tag}/su_d4" \
    --terrain stairs_up --delay-substeps 4 --seed 20261206 \
    --cfg-mode cfg_step2 --cfg-scale 1.25 \
    --probe-h5 "${PROBE}"
}

eval_one() {
  local gpu="$1" tag="$2" ckpt="$3" terrain="$4" delay="$5" seed="$6"
  CUDA_VISIBLE_DEVICES="${gpu}" ${PY} "${EV}" \
    --checkpoint "${ckpt}" \
    --output "${OUT}/${tag}/${terrain}_d${delay}" \
    --terrain "${terrain}" --delay-substeps "${delay}" --seed "${seed}" \
    --cfg-mode cfg_step2 --cfg-scale 1.25
}

(
  eval_with_probe 0 s1000 "${S1}"
  eval_one 0 s1000 "${S1}" stepping_stones_columns 4 20261206
  eval_one 0 s1000 "${S1}" stepping_stones_columns 6 20261206
  eval_one 0 s1000 "${S1}" low_platforms_single    4 20261206
  eval_one 0 s1000 "${S1}" low_platforms_single,low_platforms 6 20261206
  eval_one 0 s1000 "${S1}" stairs_down             6 20261306
  eval_with_probe 0 s4000 "${S4}"
  eval_one 0 s4000 "${S4}" stepping_stones_columns 4 20261206
  eval_one 0 s4000 "${S4}" stepping_stones_columns 6 20261206
) > "${OUT}/logs/gpu0.log" 2>&1 &
P0=$!

(
  eval_with_probe 1 s2000 "${S2}"
  eval_one 1 s2000 "${S2}" stepping_stones_columns 4 20261206
  eval_one 1 s2000 "${S2}" stepping_stones_columns 6 20261206
  eval_one 1 s2000 "${S2}" low_platforms_single    4 20261206
  eval_one 1 s2000 "${S2}" low_platforms_single,low_platforms 6 20261206
  eval_one 1 s2000 "${S2}" stairs_down             6 20261306
  eval_one 1 s4000 "${S4}" low_platforms_single    4 20261206
  eval_one 1 s4000 "${S4}" low_platforms_single,low_platforms 6 20261206
) > "${OUT}/logs/gpu1.log" 2>&1 &
P1=$!

(
  eval_with_probe 2 s3000 "${S3}"
  eval_one 2 s3000 "${S3}" stepping_stones_columns 4 20261206
  eval_one 2 s3000 "${S3}" stepping_stones_columns 6 20261206
  eval_one 2 s3000 "${S3}" low_platforms_single    4 20261206
  eval_one 2 s3000 "${S3}" low_platforms_single,low_platforms 6 20261206
  eval_one 2 s3000 "${S3}" stairs_down             6 20261306
  eval_one 2 s4000 "${S4}" stairs_down             6 20261306
) > "${OUT}/logs/gpu2.log" 2>&1 &
P2=$!

FAIL=0
wait "${P0}" || FAIL=1
wait "${P1}" || FAIL=1
wait "${P2}" || FAIL=1
echo "R5_V2_SCREEN_DONE FAIL=${FAIL}"
exit "${FAIL}"
