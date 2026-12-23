#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
guard(){
    local r d
    r=$(df -B1 / | awk 'END{print $4}')
    d=$(df -B1 /data/g1_stairs_work | awk 'END{print $4}')
    (( r >= 1048576*1024 && d >= 10*1024*1024*1024 ))
}
guard
exec 9>>route1b.lock
flock -n 9 || exit 75
status(){
    guard
    echo "$(date -Is) $*"
    echo "$*" >route1b.status.pending
    mv route1b.status.pending route1b.status
}
py(){
    local gpu=$1
    shift
    guard
    nvidia-smi -i "$gpu" --query-gpu=index,memory.free,utilization.gpu --format=csv,noheader
    CUDA_VISIBLE_DEVICES="$gpu" ./run_3090.sh python -u "$@"
}
family(){
    local gpu=$1 group=$2 tag=$3
    if [[ ! -f "weights_sparse_${tag}_hscan/completed.json" ]]; then
        py "$gpu" "fit_waist_pm3d_sparse_${tag}_hscan.py" >>"route1b_${group}_train.log" 2>&1 || return $?
    fi
    py "$gpu" eval_waist_pm3d_sparse_v3b.py --stage screen --group "$group" >>"route1b_${group}_screen.log" 2>&1
}
trap 'rc=$?; if ((rc)); then status "FAILED $rc $(cat route1b.status)"; fi' EXIT
status training_and_screen
family 0 a r2 & pa=$!
family 1 b v3b & pb=$!
pc=''
if (( $(nvidia-smi -i 2 --query-gpu=memory.free --format=csv,noheader,nounits) >= 14000 )); then
    py 2 eval_waist_pm3d_sparse_v3b.py --stage controls >>route1b_controls.log 2>&1 & pc=$!
fi
rc=0
wait "$pa" || rc=$?
wait "$pb" || rc=$?
if [[ -n $pc ]]; then wait "$pc" || rc=$?; fi
(( rc==0 )) || exit "$rc"
status screen_merge
py 0 eval_waist_pm3d_sparse_v3b.py --stage screen --group merge >>route1b_merge.log 2>&1
status phase1
if [[ ! -f waist_pm3d_sparse_v3b_phase1_eval.json ]]; then
    py 0 eval_waist_pm3d_sparse_v3b.py --stage phase1 >>route1b_phase1.log 2>&1
fi
status export
if [[ ! -f export_waist_pm3d_sparse_r2_hscan/manifest.json && ! -f export_waist_pm3d_sparse_v3b_hscan/manifest.json ]]; then
    py 0 export_waist_pm3d_sparse_v3b.py >>route1b_export.log 2>&1
fi
status complete
