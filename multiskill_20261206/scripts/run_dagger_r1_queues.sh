#!/usr/bin/env bash
set -euo pipefail

PY="/data/g1_stairs_work/g1_waist_heightmap_20261201/plan_b_pointmap/run_3090.sh python"
COLL="/data/g1_stairs_work/multiskill_20261206/scripts/collect_multiskill_dagger.py"
CKPT="/data/g1_stairs_work/multiskill_20261206/dp_pretrain_v2/student_final.pt"
OUT="/data/g1_stairs_work/multiskill_20261206/datasets/dagger_r1"

run_batch() {
  local gpu="$1" name="$2" terrain="$3" split="$4" seed="$5" envs="$6" levels="$7" delay="$8" fstat="$9" fdyn="${10}"
  echo "[GPU${gpu}] START ${name} (${terrain} ${split} seed=${seed} envs=${envs} d${delay})"
  CUDA_VISIBLE_DEVICES="${gpu}" ${PY} "${COLL}" \
    --terrain "${terrain}" \
    --student-ckpt "${CKPT}" \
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
  run_batch 0 stones_d4_31101 stepping_stones_columns train 31101 32 1,2,3,4,5,6 4 0.95 0.85
  run_batch 0 stones_d4_31102 stepping_stones_columns train 31102 32 1,2,3,4,5,6 4 1.05 0.95
  run_batch 0 stones_d4_31103 stepping_stones_columns train 31103 32 1,2,3,4,5,6 4 1.00 0.92
  run_batch 0 stones_d5_31104 stepping_stones_columns train 31104 32 1,2,3,4,5,6 5 0.95 0.85
  run_batch 0 stones_d5_31105 stepping_stones_columns train 31105 32 1,2,3,4,5,6 5 1.05 0.95
  run_batch 0 stones_val_39101 stepping_stones_columns val 39101 16 1,2,3,4,5,6 4 1.00 0.92
  run_batch 0 stairs_up_d4_31401 stairs_up train 31401 24 4,5,6,7,8,9 4 0.95 0.85
  run_batch 0 stairs_up_d5_31402 stairs_up train 31402 24 4,5,6,7,8,9 5 1.05 0.95
) > "${OUT}/logs/gpu0.log" 2>&1 &
PID0=$!

(
  run_batch 1 low_plat_d4_31201 low_platforms train 31201 32 1,2,3,4,5,6,7,8,9 4 0.95 0.85
  run_batch 1 low_plat_d4_31202 low_platforms train 31202 32 1,2,3,4,5,6,7,8,9 4 1.05 0.95
  run_batch 1 low_plat_d5_31203 low_platforms train 31203 32 1,2,3,4,5,6,7,8,9 5 1.00 0.92
  run_batch 1 low_plat_s_d4_31204 low_platforms_single train 31204 32 1,2,3,4,5,6,7,8,9 4 0.95 0.85
  run_batch 1 low_plat_s_d5_31205 low_platforms_single train 31205 24 1,2,3,4,5,6,7,8,9 5 1.05 0.95
  run_batch 1 low_plat_val_39201 low_platforms val 39201 16 1,2,3,4,5,6,7,8,9 4 1.00 0.92
) > "${OUT}/logs/gpu1.log" 2>&1 &
PID1=$!

(
  run_batch 2 stairs_dn_d4_31301 stairs_down train 31301 32 2,3,4,5,6,7,8,9 4 0.95 0.85
  run_batch 2 stairs_dn_d4_31302 stairs_down train 31302 32 2,3,4,5,6,7,8,9 4 1.05 0.95
  run_batch 2 stairs_dn_d5_31303 stairs_down train 31303 32 2,3,4,5,6,7,8,9 5 1.00 0.92
  run_batch 2 stairs_dn_val_39301 stairs_down val 39301 16 2,3,4,5,6,7,8,9 4 1.00 0.92
  run_batch 2 slopes_d4_31501 slopes train 31501 24 2,3,4,5,6,7,8 4 0.95 0.85
  run_batch 2 slopes_d5_31502 slopes train 31502 16 2,3,4,5,6,7,8 5 1.05 0.95
  run_batch 2 gap_d4_31601 gap train 31601 24 2,3,4,5,6,7,8,9 4 0.95 0.85
  run_batch 2 gap_d5_31602 gap train 31602 16 2,3,4,5,6,7,8,9 5 1.05 0.95
) > "${OUT}/logs/gpu2.log" 2>&1 &
PID2=$!

echo "Started queues: GPU0=${PID0} GPU1=${PID1} GPU2=${PID2}"
FAIL=0
wait "${PID0}" || FAIL=1
wait "${PID1}" || FAIL=1
wait "${PID2}" || FAIL=1
echo "All queues finished with FAIL=${FAIL}"
exit "${FAIL}"
