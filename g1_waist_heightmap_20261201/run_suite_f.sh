#!/usr/bin/env bash
set -euo pipefail
export PATH="/home/zky/RPL_eval_20261024/teacher_screening/runtime/hsgym/bin:$PATH"
export LD_LIBRARY_PATH="/home/zky/RPL_eval_20261024/teacher_screening/runtime/hsgym/lib:${LD_LIBRARY_PATH:-}"
export TORCH_EXTENSIONS_DIR="/var/tmp/b4_eval_root_20261115/torch_extensions"
export WARP_CACHE_DIR="/var/tmp/b4_eval_root_20261115/cache/warp"
export PYTHONDONTWRITEBYTECODE=1
export PYTHONPATH="/var/tmp/g1_waist_heightmap_20261201:/var/tmp/g1_waist_d455_20261201:/var/tmp/g1_reference_continuity_20261121/eval:/var/tmp/g1_reference_continuity_20261121/src:/var/tmp/g1_reference_continuity_20261121/train:/var/tmp/g1_head_stairs_20261127:/var/tmp/g1_reference_continuity_20261121/thirdparty/holosoma/src/holosoma"
exec python -u eval_foothold_suite.py
