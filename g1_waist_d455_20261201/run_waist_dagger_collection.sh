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
flock -n 9
echo "$$" > step4_logs/collection.pid
trap 'status=$?; df -h /var/tmp; echo "$status" > step4_logs/collection.exit' EXIT
speeds=(0.30 0.35 0.38 0.45 0.50 0.45 0.38 0.35)
delays=(4 4 5 5 4 4 5 5)
for i in "${!speeds[@]}"; do
    df -h /var/tmp
    seed=$((85001+i))
    out=waist_dagger_$seed
    [[ -f "$out/recording_summary.json" ]] && continue
    mode=off
    (( i%2 == 0 )) || mode=cfg_step2
    python -u collect_waist_stairs_dagger.py /var/tmp/g1_reference_continuity_20261121 "$PWD/$out" "$seed" \
        --levels 4,5,6,7 --num-envs 4 --vx "${speeds[i]}" --delay-substeps "${delays[i]}" \
        --cfg-mode "$mode" --cfg-scale 1.2 > "step4_logs/$out.log" 2>&1
done
python -u summarize_waist_dagger.py
