#!/usr/bin/env bash
set -euo pipefail

PY="/data/g1_stairs_work/g1_waist_heightmap_20261201/plan_b_pointmap/run_3090.sh python"
COLL_DAG="/data/g1_stairs_work/multiskill_20261206/scripts/collect_multiskill_dagger.py"
COLL_DEPTH="/data/g1_stairs_work/multiskill_20261206/scripts/collect_multiskill_depth.py"
CKPT="/data/g1_stairs_work/multiskill_20261206/dp_dagger_r1/student_step4000.pt"
OUT="/data/g1_stairs_work/multiskill_20261206/datasets/dagger_r2"

run_dag() {
  local gpu="$1" name="$2" terrain="$3" split="$4" seed="$5" envs="$6" levels="$7" delay="$8" fstat="$9" fdyn="${10}"
  echo "[GPU${gpu}] START ${name} (${terrain} ${split} seed=${seed} envs=${envs} lv=${levels} d${delay})"
  CUDA_VISIBLE_DEVICES="${gpu}" ${PY} "${COLL_DAG}" \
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

run_flat_onset() {
  local gpu="$1" name="$2" split="$3" seed="$4" envs="$5" delay="$6" fstat="$7" fdyn="${8}"
  echo "[GPU${gpu}] START ${name} (flat_step_onset ${split} seed=${seed} envs=${envs} d${delay})"
  CUDA_VISIBLE_DEVICES="${gpu}" ${PY} "${COLL_DEPTH}" \
    --terrain flat --step-onset \
    --output "${OUT}/${name}" \
    --seed "${seed}" \
    --split "${split}" \
    --num-envs "${envs}" \
    --seconds 10.5 \
    --delay-substeps "${delay}" \
    --static "${fstat}" \
    --dynamic "${fdyn}" \
    --kp-range 0.95,1.04 \
    --kd-range 0.95,1.06
  echo "[GPU${gpu}] DONE ${name}"
}

(
  run_dag 0 stones_r2_d4_32101 stepping_stones_columns train 32101 32 3,4,5,6 4 0.95 0.85
  run_dag 0 stones_r2_d4_32102 stepping_stones_columns train 32102 32 3,4,5,6 4 1.05 0.95
  run_dag 0 stones_r2_d4_32103 stepping_stones_columns train 32103 32 3,4,5,6 4 1.00 0.92
  run_dag 0 stones_r2_d5_32104 stepping_stones_columns train 32104 32 3,4,5,6 5 0.95 0.85
  run_dag 0 stones_r2_d5_32105 stepping_stones_columns train 32105 32 3,4,5,6 5 1.05 0.95
) > "${OUT}/logs/gpu0.log" 2>&1 &
PID0=$!

(
  run_flat_onset 1 flat_step_onset_d4_32701 train 32701 32 4 0.95 0.85
  run_flat_onset 1 flat_step_onset_d5_32702 train 32702 32 5 1.05 0.95
  run_dag 1 stairs_dn_r2_d4_32301 stairs_down train 32301 32 5,6,7,8,9 4 0.95 0.85
  run_dag 1 stairs_dn_r2_d5_32302 stairs_down train 32302 32 5,6,7,8,9 5 1.05 0.95
  run_dag 1 low_plat_r2_d4_32201 low_platforms train 32201 32 5,6,7,8,9 4 0.95 0.85
  run_dag 1 low_plat_r2_d5_32202 low_platforms train 32202 32 5,6,7,8,9 5 1.05 0.95
) > "${OUT}/logs/gpu1.log" 2>&1 &
PID1=$!

(
  run_dag 2 stones_hard_d4_32111 stepping_stones_columns train 32111 32 4,5,6 4 0.95 0.85
  run_dag 2 stones_hard_d4_32112 stepping_stones_columns train 32112 32 4,5,6 4 1.05 0.95
  run_dag 2 stones_hard_d5_32113 stepping_stones_columns train 32113 32 4,5,6 5 0.95 0.85
  run_dag 2 stones_hard_d5_32114 stepping_stones_columns train 32114 32 4,5,6 5 1.05 0.95
  run_dag 2 stones_hard_val_38101 stepping_stones_columns val 38101 16 4,5,6 4 1.00 0.92
) > "${OUT}/logs/gpu2.log" 2>&1 &
PID2=$!

echo "Started R2 queues: GPU0=${PID0} GPU1=${PID1} GPU2=${PID2}"
FAIL=0
wait "${PID0}" || FAIL=1
wait "${PID1}" || FAIL=1
wait "${PID2}" || FAIL=1
echo "ALL_R2_DONE FAIL=${FAIL}"
exit "${FAIL}"
