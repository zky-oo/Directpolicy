#!/usr/bin/env bash
set -euo pipefail
cd /var/tmp/g1_waist_d455_20261201
export PATH="/home/zky/RPL_eval_20261024/teacher_screening/runtime/hsgym/bin:$PATH"
export LD_LIBRARY_PATH="/home/zky/RPL_eval_20261024/teacher_screening/runtime/hsgym/lib:${LD_LIBRARY_PATH:-}"
export TORCH_EXTENSIONS_DIR="/var/tmp/b4_eval_root_20261115/torch_extensions"
export WARP_CACHE_DIR="/var/tmp/b4_eval_root_20261115/cache/warp"
export PYTHONPATH="$PWD:/var/tmp/g1_reference_continuity_20261121/eval:/var/tmp/g1_reference_continuity_20261121/src:/var/tmp/g1_reference_continuity_20261121/train:/var/tmp/g1_head_stairs_20261127:/var/tmp/g1_reference_continuity_20261121/thirdparty/holosoma/src/holosoma"
export PYTHONDONTWRITEBYTECODE=1 CUBLAS_WORKSPACE_CONFIG=:4096:8 OMP_NUM_THREADS=2
export TMPDIR="$PWD/step4_logs"
exec 9>step4_logs/gpu.lock
echo "$$" > step4_logs/training.pid
trap 'status=$?; df -h /var/tmp; echo "$status" > step4_logs/training.exit' EXIT
flock 9
test "$(cat step4_logs/collection.exit)" = 0
df -h /var/tmp
python -u fit_waist_v2_cmdcfg.py
