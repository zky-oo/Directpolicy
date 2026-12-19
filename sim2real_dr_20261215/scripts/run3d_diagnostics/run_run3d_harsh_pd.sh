#!/usr/bin/env bash
set -euo pipefail
base=/data/g1_stairs_work
root="$base/sim2real_dr_20261215"
runner="$base/multiskill_20261206/scripts/run_3090_data.sh"
recorder="$root/scripts/run3d_diagnostics/diag_run3d_harsh_pd.py"
reference="$root/evals/gate1_v2_1_run3c_dev20261215.json"
baseline="$base/ref_runtime/rpl_training/data/models/stairs_up/20261016_222329/model_74998.pt"
candidate="$root/teachers/sim2real_dr_20261215/20261217_054440-joint_stairs_dr_run3c_ee_on-locomotion/model_75296.pt"
out="$root/evals/diag_run3d_20261217/harsh_cases_pd"
export CUDA_VISIBLE_DEVICES=2
trap 'status=$?; printf "%s Harsh cases PD batch exit %d\n" "$(date -u -Is)" "$status"; exit "$status"' EXIT
printf '%s  %s\n' \
    0e2b5c8a046d5511916d14a2b28271e25569c566564951ca34bcfe3e075c0a2f "$root/scripts/eval_teacher_dr_stress.py" \
    6a6f98f6b0ec465ee252c0a0339d66a541a50b3490ca39b89c37518c2432bf3a "$reference" \
    e89febf95b6e35e7de1ee5cf82531b068db3a7d5603d0d8fb3eddb538cb1c7a5 "$baseline" \
    a35d6110622df66d7a1d707d78c1392c3245ca069a5f9e2d5f351e8e28bdf83f "$candidate" | sha256sum -c -
test ! -e "$out"
mkdir -p "$out"
for terrain in stairs_down; do
    for label in baseline r3c_ee_on_100; do
        checkpoint="$baseline"
        if [[ "$label" == r3c_ee_on_100 ]]; then checkpoint="$candidate"; fi
        gpu_mem=$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits -i 2 | tr -d ' ')
        if (( gpu_mem > 100 )); then
            printf 'GPU 2 unavailable (%s MiB)\n' "$gpu_mem" >&2
            exit 2
        fi
        printf '%s Harsh cases PD %s %s\n' "$(date -u -Is)" "$terrain" "$label"
        "$runner" python -B "$recorder" --regime harsh --env-ids 5 6 --terrain "$terrain" --label "$label" \
            --ckpt "$checkpoint" --ref-eval-json "$reference" --out-prefix "$out/${terrain}_${label}"
    done
done
