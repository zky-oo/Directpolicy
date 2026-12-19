#!/usr/bin/env bash
set -euo pipefail
base=/data/g1_stairs_work
project="$base/multiskill_20261206"
mode=${1:?usage: run.sh 0|1|01|cpu command ...}
shift
case "$mode" in
    0|1|01)
        inventory=$(nvidia-smi --query-gpu=index,uuid,memory.free,utilization.gpu --format=csv,noheader,nounits)
        printf '%s\n' "$inventory"
        if [[ "$mode" = 01 ]]; then slots=(0 1); else slots=("$mode"); fi
        visible=""
        for slot in "${slots[@]}"; do
            read -r uuid free < <(awk -F', *' -v id="$slot" '$1 == id { print $2, $3 }' <<< "$inventory")
            if [[ ! "$free" =~ ^[0-9]+$ ]] || (( free < 5120 )); then
                echo "GPU $slot needs at least 5120 MiB free" >&2
                exit 75
            fi
            visible="${visible:+$visible,}$uuid"
        done
        export CUDA_VISIBLE_DEVICES="$visible"
        ;;
    cpu) export CUDA_VISIBLE_DEVICES="" ;;
    *) echo "Select physical GPU 0 or 1, both with 01, or cpu" >&2; exit 64 ;;
esac
export TMPDIR="$base/tmp/group_b" TEMP="$base/tmp/group_b" TMP="$base/tmp/group_b"
export TORCH_HOME="$base/cache/torch_home" TORCH_EXTENSIONS_DIR="$base/cache/torch_extensions"
export XDG_CACHE_HOME="$base/cache/xdg_${mode}" WARP_CACHE_DIR="$base/cache/warp_${mode}"
export CUDA_CACHE_PATH="$XDG_CACHE_HOME/cuda" TRITON_CACHE_DIR="$base/cache/triton_${mode}"
export MPLCONFIGDIR="$base/cache/mpl" XDG_CONFIG_HOME="$TMPDIR/config" XDG_DATA_HOME="$TMPDIR/data"
export WANDB_MODE=disabled WANDB_DIR="$TMPDIR" WANDB_CACHE_DIR="$XDG_CACHE_HOME/wandb"
export GROUP_B_RUNTIME=1 GROUP_B_GPU_MODE="$mode" PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
export CUBLAS_WORKSPACE_CONFIG=:4096:8 HYDRA_FULL_ERROR=1
export PATH="$base/hsgym/bin:$PATH" LD_LIBRARY_PATH="$base/hsgym/lib:${LD_LIBRARY_PATH:-}"
export PYTHONPATH="$project/scripts/group_b:$project/scripts:$base/ref_runtime:$base/ref_runtime/reference:$base/ref_runtime/reference/teacher_screening:$base/ref_runtime/reference/teacher_recording_v2:$base/ref_runtime/eval:$base/ref_runtime/thirdparty/holosoma/src/holosoma:$base/g1_waist_heightmap_20261201/plan_b_pointmap:$base/g1_waist_heightmap_20261201:$base/g1_waist_d455_20261201:$base/g1_reference_continuity_20261121/reference:$base/g1_reference_continuity_20261121/src:$base/g1_reference_continuity_20261121/train:$base/g1_reference_continuity_20261121/eval"
mkdir -p "$TMPDIR" "$TORCH_HOME" "$TORCH_EXTENSIONS_DIR" "$WARP_CACHE_DIR" "$XDG_CACHE_HOME" "$CUDA_CACHE_PATH" "$TRITON_CACHE_DIR" "$MPLCONFIGDIR" "$XDG_CONFIG_HOME" "$XDG_DATA_HOME"
data_avail=$(df -Pk "$base" | awk 'END {print $4}')
if (( data_avail < 10485760 )); then echo "Data disk reserve violated: $data_avail KiB" >&2; exit 70; fi
cd "$project"
exec "$@"
