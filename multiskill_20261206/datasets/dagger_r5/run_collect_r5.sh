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
COLL="/data/g1_stairs_work/multiskill_20261206/scripts/collect_multiskill_dagger_r5.py"
ST_R4="/data/g1_stairs_work/multiskill_20261206/dp_final_r4/student_final.pt"
ST_S0="/data/g1_stairs_work/multiskill_20261206/dp_rl_r7/stage0_distill/stage0_final.pt"
T_STONES="/data/g1_stairs_work/multiskill_20261206/teachers/accepted/stepping_stones_columns.pt"
T_LP="/data/g1_stairs_work/multiskill_20261206/teachers/accepted/low_platforms_v3.pt"
T_SD="/data/g1_stairs_work/multiskill_20261206/teachers/accepted/stairs_down.pt"
OUT="/data/g1_stairs_work/multiskill_20261206/datasets/dagger_r5"
LOG="${OUT}/logs"

run_batch() {
  local gpu="$1" name="$2" terrain="$3" sckpt="$4" cfgm="$5" cfgs="$6" tckpt="$7" split="$8" seed="$9" envs="${10}" levels="${11}" delay="${12}" fstat="${13}" fdyn="${14}"
  echo "[GPU${gpu}] START ${name} (${terrain} ${split} cfg=${cfgm} seed=${seed} envs=${envs} lv=${levels} d${delay})"
  CUDA_VISIBLE_DEVICES="${gpu}" ${PY} "${COLL}" \
    --terrain "${terrain}" \
    --student-ckpt "${sckpt}" \
    --cfg-mode "${cfgm}" \
    --cfg-scale "${cfgs}" \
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
    --kd-range 0.95,1.06
  echo "[GPU${gpu}] DONE ${name}"
}

(
  run_batch 0 stones_r5_d6_35101 stepping_stones_columns "${ST_R4}" cfg_step2 1.25 "${T_STONES}" train 35101 24 1,2,3,4,5,6 6 0.95 0.85
  run_batch 0 stones_r5_d6_35102 stepping_stones_columns "${ST_R4}" cfg_step2 1.25 "${T_STONES}" train 35102 24 1,2,3,4,5,6 6 1.05 0.95
  run_batch 0 stones_r5_d6_35103 stepping_stones_columns "${ST_R4}" cfg_step2 1.25 "${T_STONES}" train 35103 24 1,2,3,4,5,6 6 1.00 0.92
  run_batch 0 stones_r5_d5_35121 stepping_stones_columns "${ST_R4}" cfg_step2 1.25 "${T_STONES}" train 35121 24 1,2,3,4,5,6 5 0.98 0.88
  run_batch 0 stones_r5_d5_35122 stepping_stones_columns "${ST_S0}" off       1.00 "${T_STONES}" train 35122 24 1,2,3,4,5,6 5 1.02 0.94
  run_batch 0 stones_r5_d4_35131 stepping_stones_columns "${ST_S0}" off       1.00 "${T_STONES}" train 35131 24 4,5,6       4 0.95 0.85
  run_batch 0 stones_r5_d4_35132 stepping_stones_columns "${ST_R4}" cfg_step2 1.25 "${T_STONES}" train 35132 24 4,5,6       4 1.00 0.92
) > "${LOG}/gpu0.log" 2>&1 &
P0=$!

(
  run_batch 1 stones_r5_hard_d6_35111 stepping_stones_columns "${ST_R4}" cfg_step2 1.25 "${T_STONES}" train 35111 24 4,5,6       6 0.95 0.85
  run_batch 1 stones_r5_hard_d6_35112 stepping_stones_columns "${ST_R4}" cfg_step2 1.25 "${T_STONES}" train 35112 24 4,5,6       6 1.05 0.95
  run_batch 1 stones_r5_hard_d6_35113 stepping_stones_columns "${ST_S0}" off       1.00 "${T_STONES}" train 35113 24 4,5,6       6 1.00 0.92
  run_batch 1 stones_r5_val_39501     stepping_stones_columns "${ST_R4}" cfg_step2 1.25 "${T_STONES}" val   39501 16 1,2,3,4,5,6 6 1.00 0.92
  run_batch 1 low_plat_r5_d6_35301    low_platforms           "${ST_S0}" off       1.00 "${T_LP}"     train 35301 32 2,3,4,5,6,7,8,9 6 1.00 0.92
  run_batch 1 stairs_dn_r5_d6_35401   stairs_down             "${ST_S0}" off       1.00 "${T_SD}"     train 35401 32 2,3,4,5,6,7,8,9 6 1.00 0.92
  run_batch 1 lpsingle_r5_val_39502   low_platforms_single    "${ST_R4}" cfg_step2 1.25 "${T_LP}"     val   39502 16 2,3,4,5,6,7,8,9 6 1.00 0.92
) > "${LOG}/gpu1.log" 2>&1 &
P1=$!

(
  run_batch 2 lpsingle_r5_d4_35201    low_platforms_single    "${ST_S0}" off       1.00 "${T_LP}"     train 35201 32 2,3,4,5,6,7,8,9 4 0.95 0.85
  run_batch 2 lpsingle_r5_d4_35202    low_platforms_single    "${ST_R4}" cfg_step2 1.25 "${T_LP}"     train 35202 32 2,3,4,5,6,7,8,9 4 1.00 0.92
  run_batch 2 lpsingle_r5_d5_35211    low_platforms_single    "${ST_R4}" cfg_step2 1.25 "${T_LP}"     train 35211 32 2,3,4,5,6,7,8,9 5 1.00 0.92
  run_batch 2 lpsingle_r5_d6_35221    low_platforms_single    "${ST_R4}" cfg_step2 1.25 "${T_LP}"     train 35221 32 2,3,4,5,6,7,8,9 6 0.95 0.85
  run_batch 2 lpsingle_r5_d6_35222    low_platforms_single    "${ST_R4}" cfg_step2 1.25 "${T_LP}"     train 35222 32 2,3,4,5,6,7,8,9 6 1.05 0.95
  run_batch 2 lpsingle_r5_d6_35223    low_platforms_single    "${ST_R4}" cfg_step2 1.25 "${T_LP}"     train 35223 32 2,3,4,5,6,7,8,9 6 1.00 0.92
) > "${LOG}/gpu2.log" 2>&1 &
P2=$!

FAIL=0
wait "${P0}" || FAIL=1
wait "${P1}" || FAIL=1
wait "${P2}" || FAIL=1
echo "DAGGER_R5_COLLECT_DONE FAIL=${FAIL}"
exit "${FAIL}"
