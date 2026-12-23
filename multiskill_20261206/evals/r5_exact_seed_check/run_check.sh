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
OUT="/data/g1_stairs_work/multiskill_20261206/evals/r5_exact_seed_check"
S2000="/data/g1_stairs_work/multiskill_20261206/dp_final_r5/student_step2000.pt"
S4000="/data/g1_stairs_work/multiskill_20261206/dp_final_r5/student_step4000.pt"

run_one() {
  local gpu="$1" tag="$2" ckpt="$3" terrain="$4" delay="$5" seed="$6"
  CUDA_VISIBLE_DEVICES="${gpu}" ${PY} "${EV}" \
    --checkpoint "${ckpt}" \
    --output "${OUT}/${tag}_${terrain}_d${delay}" \
    --terrain "${terrain}" \
    --delay-substeps "${delay}" \
    --seed "${seed}" \
    --cfg-mode cfg_step2 --cfg-scale 1.25
}

(
  run_one 0 s2000 "${S2000}" stepping_stones_columns 4 20261206
  run_one 0 s2000 "${S2000}" stepping_stones_columns 6 20261206
  run_one 0 s4000 "${S4000}" stepping_stones_columns 4 20261206
  run_one 0 s4000 "${S4000}" stepping_stones_columns 6 20261206
) > "${OUT}/logs/gpu0.log" 2>&1 &
P0=$!

(
  run_one 1 s2000 "${S2000}" low_platforms_single 4 20261206
  run_one 1 s2000 "${S2000}" low_platforms_single 6 20261206
  run_one 1 s4000 "${S4000}" low_platforms_single 4 20261206
  run_one 1 s4000 "${S4000}" low_platforms_single 6 20261206
) > "${OUT}/logs/gpu1.log" 2>&1 &
P1=$!

(
  run_one 2 s2000 "${S2000}" low_platforms 6 20261306
  run_one 2 s2000 "${S2000}" stairs_down   6 20261306
  run_one 2 s4000 "${S4000}" low_platforms 6 20261306
  run_one 2 s4000 "${S4000}" stairs_down   6 20261306
) > "${OUT}/logs/gpu2.log" 2>&1 &
P2=$!

FAIL=0
wait "${P0}" || FAIL=1
wait "${P1}" || FAIL=1
wait "${P2}" || FAIL=1
echo "R5_EXACT_SEED_CHECK_DONE FAIL=${FAIL}"
exit "${FAIL}"
