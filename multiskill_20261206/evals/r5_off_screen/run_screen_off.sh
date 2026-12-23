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
OUT="/data/g1_stairs_work/multiskill_20261206/evals/r5_off_screen"

run_cand() {
  local gpu="$1" tag="$2" ckpt="$3"
  echo "[GPU${gpu}] START ${tag}"
  CUDA_VISIBLE_DEVICES="${gpu}" ${PY} "${EV}" --checkpoint "${ckpt}" --output "${OUT}/${tag}/su_d4" \
    --terrain stairs_up --delay-substeps 4 --seed 20261206 --cfg-mode off --cfg-scale 1.0 --probe-h5 "${PROBE}"
  CUDA_VISIBLE_DEVICES="${gpu}" ${PY} "${EV}" --checkpoint "${ckpt}" --output "${OUT}/${tag}/stones_d4" \
    --terrain stepping_stones_columns --delay-substeps 4 --seed 20261206 --cfg-mode off --cfg-scale 1.0
  CUDA_VISIBLE_DEVICES="${gpu}" ${PY} "${EV}" --checkpoint "${ckpt}" --output "${OUT}/${tag}/stones_d6" \
    --terrain stepping_stones_columns --delay-substeps 6 --seed 20261206 --cfg-mode off --cfg-scale 1.0
  CUDA_VISIBLE_DEVICES="${gpu}" ${PY} "${EV}" --checkpoint "${ckpt}" --output "${OUT}/${tag}/lps_d4" \
    --terrain low_platforms_single --delay-substeps 4 --seed 20261206 --cfg-mode off --cfg-scale 1.0
  CUDA_VISIBLE_DEVICES="${gpu}" ${PY} "${EV}" --checkpoint "${ckpt}" --output "${OUT}/${tag}/lps_lp_d6" \
    --terrain low_platforms_single,low_platforms --delay-substeps 6 --seed 20261206 --cfg-mode off --cfg-scale 1.0
  CUDA_VISIBLE_DEVICES="${gpu}" ${PY} "${EV}" --checkpoint "${ckpt}" --output "${OUT}/${tag}/sd_d6" \
    --terrain stairs_down --delay-substeps 6 --seed 20261306 --cfg-mode off --cfg-scale 1.0
  echo "[GPU${gpu}] DONE ${tag}"
}

run_cand 0 r5v2_s3000 "/data/g1_stairs_work/multiskill_20261206/dp_final_r5_v2/student_step3000.pt" > "${OUT}/logs/gpu0.log" 2>&1 &
P0=$!
run_cand 1 r5v2_s4000 "/data/g1_stairs_work/multiskill_20261206/dp_final_r5_v2/student_final.pt"    > "${OUT}/logs/gpu1.log" 2>&1 &
P1=$!
run_cand 2 r5v1_s2000 "/data/g1_stairs_work/multiskill_20261206/dp_final_r5/student_step2000.pt"   > "${OUT}/logs/gpu2.log" 2>&1 &
P2=$!

FAIL=0
wait "${P0}" || FAIL=1
wait "${P1}" || FAIL=1
wait "${P2}" || FAIL=1
echo "R5_OFF_SCREEN_DONE FAIL=${FAIL}"
exit "${FAIL}"
