#!/usr/bin/env bash
set -euo pipefail
cd /data/g1_stairs_work/g1_waist_heightmap_20261201/plan_b_pointmap
logs=/data/g1_stairs_work/logs
trap 'rc=$?; echo "PIPELINE_EXIT $rc $(date -u +%FT%TZ)"' EXIT
while [[ -r /proc/$1/stat ]] && [[ "$(awk '{print $3}' /proc/"$1"/stat)" != Z ]]; do
    sleep 30
done
jq -e '.training_eligible and (.accepted >= 16 or ([.audits[].terrain_seed] | max)==94012)' pm3d_dagger_far_r25/summary.json >/dev/null
echo "TRAIN $(date -u +%FT%TZ)"
CUDA_VISIBLE_DEVICES=0 ./run_3090.sh python -u fit_waist_pm3d_sparse_dagger_r25.py > "$logs/dagger_r25_training.log" 2>&1
echo "EVALUATE $(date -u +%FT%TZ)"
CUDA_VISIBLE_DEVICES=0 ./run_3090.sh python -u eval_waist_pm3d_sparse_dagger_r25.py > "$logs/dagger_r25_eval.log" 2>&1
if jq -e '.complete and .export_go' waist_pm3d_sparse_dagger_r25_phase1_eval.json >/dev/null; then
    echo "EXPORT $(date -u +%FT%TZ)"
    if CUDA_VISIBLE_DEVICES=0 ./run_3090.sh python -c 'import onnxruntime'; then
        CUDA_VISIBLE_DEVICES=0 ./run_3090.sh python -u export_waist_pm3d_sparse_dagger_r25.py > "$logs/dagger_r25_export.log" 2>&1
    else
        # Install the Python 3.8 parity runtime only for this export and release it on exit.
        parity_dir=$(mktemp -d "$PWD/.r25-ort-XXXXXXXX")
        trap 'rc=$?; rm -rf -- "$parity_dir"; echo "PIPELINE_EXIT $rc $(date -u +%FT%TZ)"' EXIT
        CUDA_VISIBLE_DEVICES=0 ./run_3090.sh python -m pip install --no-cache-dir --only-binary=:all: --no-deps --target "$parity_dir" onnxruntime==1.16.3 > "$logs/dagger_r25_ort.log" 2>&1
        # stage3_env.sh rebuilds PYTHONPATH, so supply the verified module path to the script.
        R25_ORT_DIR="$parity_dir" CUDA_VISIBLE_DEVICES=0 ./run_3090.sh python -u export_waist_pm3d_sparse_dagger_r25.py > "$logs/dagger_r25_export.log" 2>&1
    fi
fi
df -h / /data/g1_stairs_work
