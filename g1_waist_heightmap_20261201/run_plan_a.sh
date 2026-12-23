#!/usr/bin/env bash
set -euo pipefail
cd /var/tmp/g1_waist_heightmap_20261201
export PATH="/home/zky/RPL_eval_20261024/teacher_screening/runtime/hsgym/bin:$PATH"
export LD_LIBRARY_PATH="/home/zky/RPL_eval_20261024/teacher_screening/runtime/hsgym/lib:${LD_LIBRARY_PATH:-}"
export TORCH_EXTENSIONS_DIR="/var/tmp/b4_eval_root_20261115/torch_extensions"
export WARP_CACHE_DIR="/var/tmp/b4_eval_root_20261115/cache/warp"
export PYTHONDONTWRITEBYTECODE=1 TMPDIR="$PWD"
export PYTHONPATH="/var/tmp/g1_waist_heightmap_20261201:/var/tmp/g1_waist_d455_20261201:/var/tmp/g1_reference_continuity_20261121/eval:/var/tmp/g1_reference_continuity_20261121/src:/var/tmp/g1_reference_continuity_20261121/train:/var/tmp/g1_head_stairs_20261127:/var/tmp/g1_reference_continuity_20261121/thirdparty/holosoma/src/holosoma"
mkdir -p plan_a_runtime/{torch_extensions,warp}
if [[ ! -f plan_a_runtime/torch_extensions/gymtorch/gymtorch.so ]]; then
    cp -a "$TORCH_EXTENSIONS_DIR/gymtorch" plan_a_runtime/torch_extensions/
fi
if [[ -z "$(ls -A plan_a_runtime/warp)" ]]; then
    cp -a "$WARP_CACHE_DIR/." plan_a_runtime/warp/
fi
export MPLCONFIGDIR="$PWD/plan_a_runtime/mpl"
for seed in "$@"; do
    if [[ "$seed" =~ ^83[01][0-9][0-9]$ ]]; then
        df -k /var/tmp
        bwrap --ro-bind / / --bind "$PWD" "$PWD" --bind "$PWD/plan_a_runtime/torch_extensions" "$TORCH_EXTENSIONS_DIR" --bind "$PWD/plan_a_runtime/warp" "$WARP_CACHE_DIR" --dev-bind /dev /dev --proc /proc --chdir "$PWD" python -u collect_waist_far_approach.py "$seed"
    else
        bwrap --ro-bind / / --bind "$PWD" "$PWD" --bind "$PWD/plan_a_runtime/torch_extensions" "$TORCH_EXTENSIONS_DIR" --bind "$PWD/plan_a_runtime/warp" "$WARP_CACHE_DIR" --dev-bind /dev /dev --proc /proc --chdir "$PWD" python -u "$seed"
    fi
done
