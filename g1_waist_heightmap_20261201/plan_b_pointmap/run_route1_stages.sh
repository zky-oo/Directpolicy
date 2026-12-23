#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
exec 9>route1_stages.lock
flock -n 9 || exit 1
disk_guard() {
    local root_free data_free
    root_free=$(df -B1 / | awk 'END{print $4}')
    data_free=$(df -B1 /data/g1_stairs_work | awk 'END{print $4}')
    (( root_free >= 1048576*1024 && data_free >= 10*1024*1024*1024 ))
}
gpu_check() {
    disk_guard
    nvidia-smi --query-gpu=index,utilization.gpu,memory.used,memory.free --format=csv,noheader
}
stage() {
    disk_guard
    echo "$(date -Is) $1"
    printf '%s\n' "$1" > route1_stage.pending
    mv route1_stage.pending route1_stage.status
}
trap 'code=$?; echo "$(date -Is) exit $code"; if ((code)); then echo "FAILED $code $(cat route1_stage.status)" >route1_stage.status; fi' EXIT
stage collection
while ! grep -Eq '"training_eligible": true' pm3d_dagger_v3/summary.json; do
    pgrep -f '^python -u run_route1_collection.py$' >/dev/null || exit 2
    sleep 20
    disk_guard
done
stage training
if [[ ! -f weights_sparse_v3_hscan/completed.json ]]; then
    gpu_check
    CUDA_VISIBLE_DEVICES=0 ./run_3090.sh python -u fit_waist_pm3d_sparse_v3_hscan.py > route1_training.log 2>&1
fi
stage screen
if [[ ! -f waist_pm3d_sparse_v3_hscan_r36_screen.json ]]; then
    gpu_check
    CUDA_VISIBLE_DEVICES=0 ./run_3090.sh python -u eval_waist_pm3d_sparse_v3_hscan.py --stage screen >> route1_screen.log 2>&1
fi
stage phase1
if [[ ! -f waist_pm3d_sparse_v3_hscan_phase1_eval.json ]]; then
    gpu_check
    CUDA_VISIBLE_DEVICES=0 ./run_3090.sh python -u eval_waist_pm3d_sparse_v3_hscan.py --stage phase1 >> route1_phase1.log 2>&1
fi
stage export
if [[ ! -f export_waist_pm3d_sparse_v3_hscan/manifest.json ]]; then
    gpu_check
    CUDA_VISIBLE_DEVICES=0 ./run_3090.sh python -u export_waist_pm3d_sparse_v3_hscan.py >> route1_export.log 2>&1
fi
stage complete
