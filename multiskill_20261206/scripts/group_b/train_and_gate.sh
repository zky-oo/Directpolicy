#!/usr/bin/env bash
set -euo pipefail
base=/data/g1_stairs_work/multiskill_20261206
launcher="$base/scripts/group_b/run.sh"
if [[ ${GROUP_B_RUNTIME:-} != 1 ]]; then
    exec "$launcher" cpu bash "$base/scripts/group_b/train_and_gate.sh" "$@"
fi
cd "$base"
run=${1:?usage: train_and_gate.sh RUN_NAME extra_tracker_options...}
shift
case "$run" in
    *[!a-zA-Z0-9_.-]*|.|..) echo "Invalid run name" >&2; exit 64 ;;
esac
train="$base/baselines/group_b/tracker_$run"
out="$base/evals/group_b/b0_$run"
mkdir -p "$train" "$out"
if [[ -e "$train/exit_code" || -e "$train/tracker_latest.pt" ]]; then
    echo "Use a new run name for training" >&2
    exit 64
fi
export NCCL_SOCKET_IFNAME=lo
"$launcher" 01 torchrun --standalone --nproc_per_node=2 scripts/group_b/train_tracker.py \
    --output "$train" --num-envs 4096 "$@" > "$train/train.log" 2>&1 || {
        code=$?
        printf '%s\n' "$code" > "$train/exit_code"
        exit "$code"
    }
if ! test -s "$train/tracker_latest.pt"; then
    printf '66\n' > "$train/exit_code"
    exit 66
fi
printf '0\n' > "$train/exit_code"
if awk '/buffers to.*otherwise|otherwise, the simulation will miss|contact buffer overflow/ {seen=1} END {exit !seen}' "$train/train.log"; then
    echo "PhysX capacity warning found during tracker training" >&2
    printf '1\n' > "$out/exit_code"
    exit 1
fi
code=0
scripts/group_b/run_b0_gate.sh 01 "b0_$run" "$train/tracker_latest.pt" > "$out/gate.log" 2>&1 || code=$?
printf '%s\n' "$code" > "$out/exit_code"
exit "$code"
