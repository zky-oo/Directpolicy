#!/usr/bin/env bash
set -euo pipefail

PY="/data/g1_stairs_work/multiskill_20261206/scripts/run_3090_data.sh python"
COLL="/data/g1_stairs_work/multiskill_20261206/scripts/collect_multiskill_dagger.py"
ST_CKPT="/data/g1_stairs_work/multiskill_20261206/dp_final_r3/student_final.pt"
T_STONES="/data/g1_stairs_work/multiskill_20261206/teachers/accepted/stepping_stones_columns.pt"
T_LP="/data/g1_stairs_work/multiskill_20261206/teachers/accepted/low_platforms_v3.pt"
OUT="/data/g1_stairs_work/multiskill_20261206/datasets/dagger_r4"
LOG="/data/g1_stairs_work/multiskill_20261206/phase4_wave2_logs"

run_batch() {
  local gpu="$1" name="$2" terrain="$3" tckpt="$4" split="$5" seed="$6" envs="$7" levels="$8" delay="$9" fstat="${10}" fdyn="${11}"
  echo "[GPU${gpu}] START ${name} (${terrain} ${split} seed=${seed} envs=${envs} lv=${levels} d${delay})"
  CUDA_VISIBLE_DEVICES="${gpu}" ${PY} "${COLL}" \
    --terrain "${terrain}" \
    --student-ckpt "${ST_CKPT}" \
    --teacher-ckpt "${tckpt}" \
    --output "${OUT}/${name}" \
    --seed "${seed}" \
    --split "${split}" \
    --num-envs "${envs}" \
    --levels "${levels}" \
    --seconds 14.0 \
    --delay-substeps "${delay}" \
    --static "${fstat}" \
    --dynamic "${fdyn}" \
    --kp-range 0.95,1.04 \
    --kd-range 0.95,1.06 \
    --cfg-scale 1.25
  echo "[GPU${gpu}] DONE ${name}"
}

(
  run_batch 0 stones_r4_d6_34101 stepping_stones_columns "${T_STONES}" train 34101 24 1,2,3,4,5,6 6 0.95 0.85
  run_batch 0 stones_r4_d6_34102 stepping_stones_columns "${T_STONES}" train 34102 24 1,2,3,4,5,6 6 1.05 0.95
  run_batch 0 stones_r4_d6_34103 stepping_stones_columns "${T_STONES}" train 34103 24 1,2,3,4,5,6 6 1.00 0.92
  run_batch 0 stones_r4_d5_34104 stepping_stones_columns "${T_STONES}" train 34104 24 2,3,4,5,6 5 1.00 0.92
  run_batch 0 stones_r4_d4_34105 stepping_stones_columns "${T_STONES}" train 34105 24 3,4,5,6 4 1.00 0.92
) > "${LOG}/gpu0_stones.log" 2>&1 &
P0=$!

(
  run_batch 1 stones_r4_hard_d6_34111 stepping_stones_columns "${T_STONES}" train 34111 24 4,5,6 6 0.95 0.85
  run_batch 1 stones_r4_hard_d6_34112 stepping_stones_columns "${T_STONES}" train 34112 24 4,5,6 6 1.05 0.95
  run_batch 1 stones_r4_hard_d4_34113 stepping_stones_columns "${T_STONES}" train 34113 24 4,5,6 4 1.00 0.92
  run_batch 1 stones_r4_val_39102 stepping_stones_columns "${T_STONES}" val 39102 16 1,2,3,4,5,6 6 1.00 0.92
) > "${LOG}/gpu1_stones_hard.log" 2>&1 &
P1=$!

(
  run_batch 2 low_plat_r4_d6_34201 low_platforms "${T_LP}" train 34201 32 2,3,4,5,6,7,8,9 6 0.95 0.85
  run_batch 2 low_plat_r4_d6_34202 low_platforms "${T_LP}" train 34202 32 2,3,4,5,6,7,8,9 6 1.05 0.95
  run_batch 2 low_plat_r4_d5_34203 low_platforms "${T_LP}" train 34203 32 2,3,4,5,6,7,8,9 5 1.00 0.92
  run_batch 2 low_plat_r4_d4_34204 low_platforms "${T_LP}" train 34204 32 2,3,4,5,6,7,8,9 4 1.00 0.92
  run_batch 2 low_plat_r4_val_39202 low_platforms "${T_LP}" val 39202 16 2,3,4,5,6,7,8,9 6 1.00 0.92
) > "${LOG}/gpu2_low_plat.log" 2>&1 &
P2=$!

echo "Launched Wave 2 DAgger R4: GPU0=${P0} GPU1=${P1} GPU2=${P2}"
FAIL=0
wait "${P0}" || FAIL=1
wait "${P1}" || FAIL=1
wait "${P2}" || FAIL=1
echo "PHASE4_WAVE2_DONE FAIL=${FAIL}"
exit "${FAIL}"
