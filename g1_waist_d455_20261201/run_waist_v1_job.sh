#!/usr/bin/env bash
set -euo pipefail
cd /var/tmp/g1_waist_d455_20261201
export PATH="/home/zky/RPL_eval_20261024/teacher_screening/runtime/hsgym/bin:$PATH"
export LD_LIBRARY_PATH="/home/zky/RPL_eval_20261024/teacher_screening/runtime/hsgym/lib:${LD_LIBRARY_PATH:-}"
export TORCH_EXTENSIONS_DIR="/var/tmp/b4_eval_root_20261115/torch_extensions"
export WARP_CACHE_DIR="/var/tmp/b4_eval_root_20261115/cache/warp"
export PYTHONPATH="$PWD:/var/tmp/g1_reference_continuity_20261121/eval:/var/tmp/g1_reference_continuity_20261121/src:/var/tmp/g1_reference_continuity_20261121/train:/var/tmp/g1_head_stairs_20261127:/var/tmp/g1_reference_continuity_20261121/thirdparty/holosoma/src/holosoma"
export PYTHONDONTWRITEBYTECODE=1 CUBLAS_WORKSPACE_CONFIG=:4096:8 OMP_NUM_THREADS=2
export TMPDIR="$PWD/stage1_logs"
job=$1
case "$job" in
    train) script=fit_waist_v1_cmdcfg.py ;;
    screen) script=eval_waist_v1_screen.py ;;
    *) exit 64 ;;
esac
shift
exec 9>stage1_logs/waist_v1_gpu.lock
flock -w 20 9
echo "$$" > "stage1_logs/waist_v1_${job}.pid"
trap 'status=$?; df -h /var/tmp; echo "$status" > "stage1_logs/waist_v1_${job}.exit"; exit "$status"' EXIT
df -h /var/tmp
python -u "$script" "$@"

