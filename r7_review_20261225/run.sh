#!/usr/bin/env bash
set -eu
BASE=/data/g1_stairs_work
cd "$(dirname "$0")"
export CUDA_VISIBLE_DEVICES="${R7_GPU:-2}" PYTHONUNBUFFERED=1 PYTHONUTF8=1
# The legacy queue owns device 2. Other approved devices have separate R7 locks.
if [ "$CUDA_VISIBLE_DEVICES" = 2 ]; then
    exec 9<>"$BASE/r6_allterrain_20261219/r6e_fix/queue/r6e_fix_gpu.lock"
else
    exec 9<>"$PWD/gpu_${CUDA_VISIBLE_DEVICES}.lock"
fi
flock 9
worker=${R7_WORKER:-study.py}
for job in "$@"; do
    [ ! -e STOP ] || break
    read -r -a args <<< "$job"
    label="${args[0]}"
    mkdir -p logs
    echo "$(date -Is) start $job" >> jobs.log
    if bash "$BASE/multiskill_20261206/scripts/run_3090_data.sh" "$BASE/hsgym/bin/python3" -B -u "$PWD/$worker" "${args[@]}" > "logs/$label.log" 2>&1 ; then
        echo "$(date -Is) done $label" >> jobs.log
    else
        echo "$(date -Is) failed $label" >> jobs.log
        tail -24 "logs/$label.log"
        exit 1
    fi
done
