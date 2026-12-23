#!/usr/bin/env bash
set -euo pipefail

work=/var/tmp/g1_waist_d455_20261201
ref=/var/tmp/g1_reference_continuity_20261121
export PATH="/home/zky/RPL_eval_20261024/teacher_screening/runtime/hsgym/bin:$PATH"
export LD_LIBRARY_PATH="/home/zky/RPL_eval_20261024/teacher_screening/runtime/hsgym/lib:${LD_LIBRARY_PATH:-}"
export TORCH_EXTENSIONS_DIR="/var/tmp/b4_eval_root_20261115/torch_extensions"
export WARP_CACHE_DIR="/var/tmp/b4_eval_root_20261115/cache/warp"
export PYTHONPATH="$work:/var/tmp/g1_reference_continuity_20261121/eval:/var/tmp/g1_reference_continuity_20261121/src:/var/tmp/g1_reference_continuity_20261121/train:/var/tmp/g1_head_stairs_20261127:/var/tmp/g1_reference_continuity_20261121/thirdparty/holosoma/src/holosoma"
export PYTHONDONTWRITEBYTECODE=1
cd "$work"

logs="$work/stage1_logs"
mkdir -p "$logs"
exec 9>"$logs/collection.lock"
flock -n 9
trap 'status=$?; echo "COLLECTION_EXIT status=$status"' EXIT

echo "Workdir $PWD"
echo "PYTHONPATH $PYTHONPATH"
python -c 'import importlib.util, sys; print(sys.executable); print("StudentAdapter module:", importlib.util.find_spec("student_adapter").origin)'
df -h /var/tmp
nvidia-smi --query-compute-apps=pid,used_memory,process_name --format=csv
printf '%s  %s\n' e89febf95b6e35e7de1ee5cf82531b068db3a7d5603d0d8fb3eddb538cb1c7a5 \
    "$ref/rpl_training/data/models/stairs_up/20261016_222329/model_74998.pt" | sha256sum -c -

check_disk() {
    local available
    available=$(df -B1 --output=avail /var/tmp | tail -n 1)
    printf '%s %s\n' "$(date -Is)" "$available" >> "$logs/disk_available_bytes.tsv"
    if (( available < 6 * 1024**3 )); then
        printf 'Disk reserve reached with %s bytes available\n' "$available" >&2
        return 1
    fi
}

gpu_sample() {
    nvidia-smi --query-gpu=timestamp,name,memory.total,memory.used,memory.free,utilization.gpu --format=csv,noheader,nounits
}

run() {
    local name=$1 collector=$2 seed=$3 split=$4 delay=$5 static=$6 dynamic=$7
    shift 7
    local output="$work/$name" logfile="$logs/$name.log" gpulog="$logs/$name.gpu.csv"
    if [[ -f "$output/recording_summary.json" ]]; then
        echo "SKIP existing $output/recording_summary.json"
        return
    fi
    check_disk
    if pgrep -af '^([^ ]*/)?python([0-9.]+)? .*collect_(head|waist)_'; then
        echo 'Another collection process is active' >&2
        return 1
    fi
    if [[ -e "$output" ]]; then
        echo "Existing incomplete output $output" >&2
        return 1
    fi

    local -a cmd=(python -u "$work/$collector" "$ref" "$output" "$seed"
        --split "$split" --delay-substeps "$delay" --static "$static" --dynamic "$dynamic" "$@")
    printf 'START %s ' "$(date -Is)"
    printf '%q ' "${cmd[@]}"
    printf '\n'
    printf 'timestamp,name,total_mib,used_mib,free_mib,utilization_percent\n' >"$gpulog"
    gpu_sample >>"$gpulog"
    "${cmd[@]}" >"$logfile" 2>&1 &
    local child=$! result=0
    while kill -0 "$child" 2>/dev/null; do
        if ! check_disk; then
            df -h /var/tmp
            kill -TERM "$child" 2>/dev/null || true
            for attempt in {1..10}; do
                kill -0 "$child" 2>/dev/null || break
                sleep .2
            done
            kill -KILL "$child" 2>/dev/null || true
            wait "$child" || true
            return 75
        fi
        gpu_sample >>"$gpulog"
        sleep 2
    done
    wait "$child" || result=$?
    gpu_sample >>"$gpulog"
    printf 'EXIT %s %s status=%d log=%s gpu=%s\n' "$(date -Is)" "$name" "$result" "$logfile" "$gpulog"
    if (( result != 0 )); then
        tail -n 40 "$logfile"
        return "$result"
    fi
    python - "$output/recording_summary.json" <<'PY'
import json
import sys
path = sys.argv[1]
with open(path) as stream:
    summary = json.load(stream)
assert summary['episodes'] == 4
print('{}: {}/{} ({:.2%}), control_frames={}, depth_frames={}, bytes={}'.format(
    path, summary['qualified'], summary['episodes'], summary['qualified'] / summary['episodes'],
    summary['control_frames'], summary['depth_frames'], summary['bytes']))
PY
    df -h /var/tmp
    check_disk
}

while read -r seed split delay static dynamic fwd inplace left_vx left_yaw right_vx right_yaw; do
    run "flat_turn_dly_$seed" collect_waist_flat_turn_delayed.py "$seed" "$split" "$delay" "$static" "$dynamic" \
        --fwd-vx "$fwd" --inplace-yaw "$inplace" --left-vx "$left_vx" --left-yaw "$left_yaw" \
        --right-vx "$right_vx" --right-yaw "$right_yaw"
done <<'FLAT'
81001 train 3 0.80 0.70 0.35 +0.25 0.30 +0.20 0.45 -0.30
81002 train 4 1.00 0.80 0.45 -0.25 0.45 +0.30 0.50 -0.40
81003 train 5 1.20 1.00 0.50 +0.35 0.50 +0.40 0.30 -0.40
81004 train 3 1.10 0.90 0.45 -0.35 0.50 +0.20 0.45 -0.40
81005 train 4 0.90 0.75 0.50 +0.45 0.30 +0.30 0.50 -0.20
81006 train 5 1.05 0.85 0.35 -0.45 0.45 +0.40 0.30 -0.30
81007 train 3 1.15 0.95 0.50 +0.25 0.45 +0.30 0.50 -0.20
81008 train 5 0.95 0.80 0.45 -0.35 0.30 +0.20 0.45 -0.20
81101 val   4 1.08 0.88 0.35 +0.35 0.50 +0.30 0.30 -0.40
81102 val   5 1.00 0.82 0.50 -0.25 0.45 +0.30 0.50 -0.30
FLAT

while read -r seed split delay static dynamic; do
    run "flat_clean_$seed" collect_waist_flat_clean.py "$seed" "$split" "$delay" "$static" "$dynamic"
done <<'CLEAN'
81201 train 3 0.90 0.75
81202 train 4 1.10 0.90
81203 train 3 1.20 1.00
81204 train 4 1.00 0.80
81301 val   4 1.08 0.88
CLEAN

while read -r seed split delay static dynamic vx push; do
    push_args=()
    if [[ "$push" == yes ]]; then push_args=(--push); fi
    run "stairs_dly_$seed" collect_waist_stairs_delayed.py "$seed" "$split" "$delay" "$static" "$dynamic" \
        --levels 4,5,6,7 --seconds 13.0 --goal-distance 2.5 --vx "$vx" "${push_args[@]}"
done <<'STAIRS'
82001 train 3 0.90 0.75 0.35 no
82002 train 4 1.10 0.90 0.38 yes
82003 train 5 1.20 1.00 0.45 no
82004 train 3 0.80 0.70 0.50 yes
82005 train 4 1.05 0.85 0.30 no
82006 train 5 0.95 0.80 0.50 yes
82007 train 3 1.15 0.95 0.38 no
82008 train 4 1.00 0.82 0.45 yes
82009 train 5 1.08 0.88 0.35 no
82010 train 3 1.00 0.80 0.30 no
82011 train 4 1.12 0.92 0.50 no
82012 train 5 1.04 0.84 0.38 yes
82101 val   4 1.08 0.88 0.35 no
82102 val   4 1.00 0.82 0.45 no
82103 val   5 1.08 0.88 0.38 no
82104 val   5 1.00 0.82 0.45 no
STAIRS

gpu_sample
df -h /var/tmp
check_disk
