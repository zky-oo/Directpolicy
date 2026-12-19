#!/usr/bin/env bash
set -euo pipefail
base=/data/g1_stairs_work/multiskill_20261206
if [[ ${GROUP_B_RUNTIME:-} != 1 ]]; then
    exec "$base/scripts/group_b/run.sh" cpu bash "$base/scripts/group_b/run_b0_gate.sh" "$@"
fi
cd "$base"
gpu=${1:?usage: run_b0_gate.sh GPU RUN_NAME CHECKPOINT}
run=${2:?missing run directory name}
tracker=$(realpath "${3:?missing tracker checkpoint}")
case "$run" in
    *[!a-zA-Z0-9_.-]*|.|..) echo "Invalid run directory name" >&2; exit 64 ;;
esac
case "$tracker" in
    "$base"/baselines/group_b/*) ;;
    *) echo "Use a Group B tracker checkpoint" >&2; exit 64 ;;
esac
out="$base/evals/group_b/$run"
mkdir -p "$out"
frozen="$out/tracker_sha256.txt"
hash=$(sha256sum "$tracker" | awk '{print $1}')
if [[ -s "$frozen" && $(cat "$frozen") != "$hash" ]]; then
    echo "Evaluation directory belongs to a different tracker" >&2
    exit 64
fi
printf '%s\n' "$hash" > "$frozen"
run_case() {
    local terrain=$1 slot=$2
    local tag="${terrain}_d4"
    local case_dir="$out/$tag"
    mkdir -p "$case_dir"
    if [[ ! -s "$case_dir/protocol.json" || ! -s "$case_dir/result.json" ]]; then
        scripts/group_b/run.sh "$slot" python scripts/group_b/evaluate.py \
            --mode b0 --terrain "$terrain" --delay 4 --tracker "$tracker" \
            --oracle "$base/evals/group_b/oracle/$tag" --output "$case_dir" > "$case_dir/eval.log" 2>&1
    fi
    if [[ $(sha256sum "$tracker" | awk '{print $1}') != "$hash" ]]; then
        echo "Tracker changed during evaluation. Pass a frozen checkpoint." >&2
        exit 65
    fi
}

if [[ "$gpu" = 01 ]]; then
    run_case flat 0 &
    flat_pid=$!
    run_case stairs_up 1 &
    stairs_pid=$!
    gate_code=0
    wait "$flat_pid" || gate_code=$?
    wait "$stairs_pid" || gate_code=$?
    if (( gate_code != 0 )); then exit "$gate_code"; fi
else
    run_case flat "$gpu"
    run_case stairs_up "$gpu"
fi
exec scripts/group_b/run.sh cpu python scripts/group_b/b0_gate.py "$out"
