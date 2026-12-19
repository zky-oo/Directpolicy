#!/usr/bin/env bash
set -euo pipefail

base=/data/g1_stairs_work
root="$base/sim2real_dr_20261215"
runner="$base/multiskill_20261206/scripts/run_3090_data.sh"
recorder="$root/scripts/diag_run3c_lateral_push.py"
reference="$root/evals/gate1_v2_1_run3c_dev20261215.json"
on="$root/teachers/sim2real_dr_20261215/20261217_054440-joint_stairs_dr_run3c_ee_on-locomotion/model_75296.pt"
out="$root/evals/diag_run3c_followup_20261217/lateral_push"
export CUDA_VISIBLE_DEVICES=2
trap 'status=$?; printf "%s lateral push batch exit %d\n" "$(date -u -Is)" "$status"; exit "$status"' EXIT

printf '%s  %s\n' \
    0e2b5c8a046d5511916d14a2b28271e25569c566564951ca34bcfe3e075c0a2f "$root/scripts/eval_teacher_dr_stress.py" \
    6a6f98f6b0ec465ee252c0a0339d66a541a50b3490ca39b89c37518c2432bf3a "$reference" \
    a35d6110622df66d7a1d707d78c1392c3245ca069a5f9e2d5f351e8e28bdf83f "$on" | sha256sum -c -
test ! -e "$out"
mkdir -p "$out"

args=(--ckpt "$on" --ref-eval-json "$reference" --seed 20261215)
for variant in orig no_y_env5 no_y_env6; do
    gpu_mem=$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits -i 2 | tr -d ' ')
    if (( gpu_mem > 100 )); then
        printf 'GPU 2 unavailable (%s MiB)\n' "$gpu_mem" >&2
        exit 2
    fi
    printf '%s lateral push %s\n' "$(date -u -Is)" "$variant"
    "$runner" python -B "$recorder" "${args[@]}" run --variant "$variant" --out-prefix "$out/$variant"
done
"$runner" python -B "$recorder" "${args[@]}" compare --out-dir "$out"
