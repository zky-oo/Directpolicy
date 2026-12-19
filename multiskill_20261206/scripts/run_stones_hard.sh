#!/usr/bin/env bash
set -euo pipefail

PY="/data/g1_stairs_work/g1_waist_heightmap_20261201/plan_b_pointmap/run_3090.sh python"
COLL_DAG="/data/g1_stairs_work/multiskill_20261206/scripts/collect_multiskill_dagger.py"
CKPT="/data/g1_stairs_work/multiskill_20261206/dp_dagger_r1/student_step4000.pt"
OUT="/data/g1_stairs_work/multiskill_20261206/datasets/dagger_r2"

run_dag() {
  local gpu="$1" name="$2" split="$3" seed="$4" envs="$5" delay="$6" fstat="$7" fdyn="$8"
  echo "[GPU${gpu}] START ${name} (stones lv=4,5,6 ${split} seed=${seed} envs=${envs} d${delay})"
  CUDA_VISIBLE_DEVICES="${gpu}" ${PY} "${COLL_DAG}" \
    --terrain stepping_stones_columns \
    --student-ckpt "${CKPT}" \
    --output "${OUT}/${name}" \
    --seed "${seed}" \
    --split "${split}" \
    --num-envs "${envs}" \
    --levels 4,5,6 \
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
  run_dag 1 stones_hard_d4_32111 train 32111 24 4 0.95 0.85
  run_dag 1 stones_hard_d5_32113 train 32113 24 5 0.95 0.85
  run_dag 1 stones_hard_val_38101 val 38101 16 4 1.00 0.92
) > "${OUT}/logs/stones_hard_gpu1.log" 2>&1 &
P1=$!

(
  run_dag 2 stones_hard_d4_32112 train 32112 24 4 1.05 0.95
  run_dag 2 stones_hard_d5_32114 train 32114 24 5 1.05 0.95
) > "${OUT}/logs/stones_hard_gpu2.log" 2>&1 &
P2=$!

FAIL=0
wait "${P1}" || FAIL=1
wait "${P2}" || FAIL=1
echo "STONES_HARD_DONE FAIL=${FAIL}"
exit "${FAIL}"
