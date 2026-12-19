#!/usr/bin/env bash
set -euo pipefail

JOB="/data/g1_stairs_work/multiskill_20261206/scripts/run_teacher_job.sh"
PY="/data/g1_stairs_work/multiskill_20261206/scripts/run_3090_data.sh python"
COLL_DEP="/data/g1_stairs_work/multiskill_20261206/scripts/collect_multiskill_depth.py"
COLL_DAG="/data/g1_stairs_work/multiskill_20261206/scripts/collect_multiskill_dagger.py"
ST_CKPT="/data/g1_stairs_work/multiskill_20261206/dp_final_r3/student_final.pt"
OUT_D4="/data/g1_stairs_work/multiskill_20261206/datasets/dagger_r4"
LOG="/data/g1_stairs_work/multiskill_20261206/phase4_wave1_logs"

CUDA_VISIBLE_DEVICES=0 ${JOB} \
  exp:g1_29dof_rpl_expert_low_platforms_v3 \
  --training.checkpoint /data/g1_stairs_work/multiskill_20261206/teachers/accepted/low_platforms.pt \
  --algo.config.num-learning-iterations 800 \
  --algo.config.save-interval 400 \
  --logger.base-dir /data/g1_stairs_work/multiskill_20261206/teachers/logs \
  --training.project falcon-holosoma-g1-hm-experts \
  --training.name teacher_low_platforms_v3 \
  > "${LOG}/gpu0_low_plat_v3.log" 2>&1 &
P0=$!

CUDA_VISIBLE_DEVICES=1 ${JOB} \
  exp:g1_29dof_rpl_expert_stones_v2 \
  --training.checkpoint /data/g1_stairs_work/multiskill_20261206/teachers/rpl_official/stepping_stones_columns/20261016_223716/model_74998.pt \
  --algo.config.num-learning-iterations 800 \
  --algo.config.save-interval 400 \
  --logger.base-dir /data/g1_stairs_work/multiskill_20261206/teachers/logs \
  --training.project falcon-holosoma-g1-hm-experts \
  --training.name teacher_stones_v2 \
  > "${LOG}/gpu1_stones_v2.log" 2>&1 &
P1=$!

run_flat_lat() {
  local name="$1" split="$2" seed="$3" envs="$4" delay="$5" fstat="$6" fdyn="$7"
  echo "[GPU2] START ${name} (flat_lateral_turn ${split} seed=${seed} envs=${envs} d${delay})"
  CUDA_VISIBLE_DEVICES=2 ${PY} "${COLL_DEP}" \
    --terrain flat --lateral-turn \
    --output "${OUT_D4}/${name}" \
    --seed "${seed}" \
    --split "${split}" \
    --num-envs "${envs}" \
    --seconds 10.5 \
    --delay-substeps "${delay}" \
    --static "${fstat}" \
    --dynamic "${fdyn}" \
    --kp-range 0.95,1.04 \
    --kd-range 0.95,1.06
  echo "[GPU2] DONE ${name}"
}

run_dag_d6() {
  local name="$1" terrain="$2" split="$3" seed="$4" envs="$5" levels="$6" delay="$7" fstat="$8" fdyn="$9"
  echo "[GPU2] START ${name} (${terrain} ${split} seed=${seed} envs=${envs} lv=${levels} d${delay})"
  CUDA_VISIBLE_DEVICES=2 ${PY} "${COLL_DAG}" \
    --terrain "${terrain}" \
    --student-ckpt "${ST_CKPT}" \
    --output "${OUT_D4}/${name}" \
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
  echo "[GPU2] DONE ${name}"
}

(
  run_flat_lat flat_lateral_turn_d4_34701 train 34701 32 4 0.95 0.85
  run_flat_lat flat_lateral_turn_d5_34702 train 34702 32 5 1.00 0.92
  run_flat_lat flat_lateral_turn_d6_34703 train 34703 32 6 1.05 0.95
  run_flat_lat flat_lateral_turn_d4_34704 train 34704 32 4 1.00 0.92
  run_flat_lat flat_lateral_turn_val_39701 val 39701 16 4 1.00 0.92
  run_dag_d6 stairs_dn_r4_d6_34301 stairs_down train 34301 32 2,3,4,5,6,7,8,9 6 0.95 0.85
  run_dag_d6 stairs_dn_r4_d6_34302 stairs_down train 34302 32 2,3,4,5,6,7,8,9 6 1.05 0.95
  run_dag_d6 stairs_dn_r4_d6_34303 stairs_down train 34303 32 4,5,6,7,8,9 6 1.00 0.92
  run_dag_d6 stairs_dn_r4_val_39302 stairs_down val 39302 16 2,3,4,5,6,7,8,9 6 1.00 0.92
  run_dag_d6 stairs_up_r4_d6_34401 stairs_up train 34401 24 4,5,6,7,8,9 6 0.95 0.85
  run_dag_d6 stairs_up_r4_d6_34402 stairs_up train 34402 24 4,5,6,7,8,9 6 1.05 0.95
  run_dag_d6 slopes_r4_d6_34501 slopes train 34501 24 2,3,4,5,6,7,8 6 1.00 0.92
  run_dag_d6 gap_r4_d6_34601 gap train 34601 24 2,3,4,5,6,7,8,9 6 1.00 0.92
) > "${LOG}/gpu2_collect.log" 2>&1 &
P2=$!

echo "Launched Wave 1: GPU0=${P0} GPU1=${P1} GPU2=${P2}"
FAIL=0
wait "${P0}" || FAIL=1
wait "${P1}" || FAIL=1
wait "${P2}" || FAIL=1
echo "PHASE4_WAVE1_DONE FAIL=${FAIL}"
exit "${FAIL}"
