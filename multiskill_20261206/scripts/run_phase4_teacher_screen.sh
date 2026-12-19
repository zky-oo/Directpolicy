#!/usr/bin/env bash
set -euo pipefail
PY="/data/g1_stairs_work/multiskill_20261206/scripts/run_3090_data.sh python"
SCR="/data/g1_stairs_work/multiskill_20261206/scripts/screen_checkpoint.py"
REPO="/data/g1_stairs_work/ref_runtime"
OUT="/data/g1_stairs_work/multiskill_20261206/evals/phase4_teacher_screen"
LP_DIR="/data/g1_stairs_work/multiskill_20261206/teachers/logs/falcon-holosoma-g1-hm-experts/20261207_063633-teacher_low_platforms_v3-locomotion"
ST_DIR="/data/g1_stairs_work/multiskill_20261206/teachers/logs/falcon-holosoma-g1-hm-experts/20261207_063633-teacher_stones_v2-locomotion"

(
  CUDA_VISIBLE_DEVICES=0 ${PY} "${SCR}" --repo "${REPO}" --terrain low_platforms \
    --checkpoint "${LP_DIR}/model_76800.pt" --output "${OUT}/lp_76800" \
    --num-envs 20 --levels 2,2,2,2,4,4,4,4,6,6,6,6,8,8,8,8,9,9,9,9
  CUDA_VISIBLE_DEVICES=0 ${PY} "${SCR}" --repo "${REPO}" --terrain low_platforms \
    --checkpoint "${LP_DIR}/model_77200.pt" --output "${OUT}/lp_77200" \
    --num-envs 20 --levels 2,2,2,2,4,4,4,4,6,6,6,6,8,8,8,8,9,9,9,9
) > "${OUT}/gpu0.log" 2>&1 &
P0=$!

(
  CUDA_VISIBLE_DEVICES=1 ${PY} "${SCR}" --repo "${REPO}" --terrain low_platforms \
    --checkpoint "${LP_DIR}/model_77299.pt" --output "${OUT}/lp_77299" \
    --num-envs 20 --levels 2,2,2,2,4,4,4,4,6,6,6,6,8,8,8,8,9,9,9,9
  CUDA_VISIBLE_DEVICES=1 ${PY} "${SCR}" --repo "${REPO}" --terrain stepping_stones_columns \
    --checkpoint "${ST_DIR}/model_75200.pt" --output "${OUT}/stones_75200" \
    --num-envs 20 --levels 2,2,2,2,2,4,4,4,4,4,6,6,6,6,6,8,8,8,8,8
) > "${OUT}/gpu1.log" 2>&1 &
P1=$!

(
  CUDA_VISIBLE_DEVICES=2 ${PY} "${SCR}" --repo "${REPO}" --terrain stepping_stones_columns \
    --checkpoint "${ST_DIR}/model_75600.pt" --output "${OUT}/stones_75600" \
    --num-envs 20 --levels 2,2,2,2,2,4,4,4,4,4,6,6,6,6,6,8,8,8,8,8
  CUDA_VISIBLE_DEVICES=2 ${PY} "${SCR}" --repo "${REPO}" --terrain stepping_stones_columns \
    --checkpoint "${ST_DIR}/model_75797.pt" --output "${OUT}/stones_75797" \
    --num-envs 20 --levels 2,2,2,2,2,4,4,4,4,4,6,6,6,6,6,8,8,8,8,8
) > "${OUT}/gpu2.log" 2>&1 &
P2=$!

FAIL=0
wait "${P0}" || FAIL=1
wait "${P1}" || FAIL=1
wait "${P2}" || FAIL=1
echo "TEACHER_SCREEN_DONE FAIL=${FAIL}"
exit "${FAIL}"
