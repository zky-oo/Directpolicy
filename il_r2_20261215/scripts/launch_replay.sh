#!/usr/bin/env bash
set -euo pipefail
base=/data/g1_stairs_work
work="$base/il_r2_20261215"
cd "$work"
name=$1
gpu=$2
policy=$3
ref_name=$4
switch_file=$5
shift 5
case "$policy" in
    r5) checkpoint="$base/multiskill_20261206/dp_final_r5_distill/student_final.pt" ;;
    il1) checkpoint="$base/il_20261215/runs/il_t0_corr/final.pt" ;;
    *) exit 64 ;;
esac
if [ -e "diag/$name/result.json" ] || [ -e "logs/$name.pid" ]; then
    echo "Diagnostic $name already has a result or PID" >&2
    exit 1
fi
export CUDA_VISIBLE_DEVICES="$gpu" OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
nohup "$base/multiskill_20261206/scripts/run_3090_data.sh" "$base/hsgym/bin/python3" \
    "$work/scripts/eval_r2_replay.py" --worker --checkpoint "$checkpoint" --output "$work/diag/$name" \
    --terrain stairs_down --seed 20261206 --cfg-mode off --cfg-scale 1.0 --noisy-depth \
    --num-envs 16 --delay-substeps 8 --r2-mode takeover \
    --r2-switch "$work/scripts/$switch_file" --r2-replay-reference "$work/diag/$ref_name/trace.npz" \
    "$@" > "logs/$name.log" 2>&1 < /dev/null &
pid=$!
printf '%s\n' "$pid" > "logs/$name.pid"
echo "$name $pid"
