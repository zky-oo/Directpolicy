#!/usr/bin/env bash
set -euo pipefail

base=/data/g1_stairs_work
root="$base/sim2real_dr_20261215"
runner="$base/multiskill_20261206/scripts/run_3090_data.sh"
recorder="$root/scripts/diag_run3c_rfi.py"
reference="$root/evals/gate1_v2_1_run3c_dev20261215.json"
baseline="$base/ref_runtime/rpl_training/data/models/stairs_up/20261016_222329/model_74998.pt"
on="$root/teachers/sim2real_dr_20261215/20261217_054440-joint_stairs_dr_run3c_ee_on-locomotion/model_75296.pt"
out="$root/evals/diag_run3c_followup_20261217/rfi"
export CUDA_VISIBLE_DEVICES=2
trap 'status=$?; printf "%s RFI batch exit %d\n" "$(date -u -Is)" "$status"; exit "$status"' EXIT

printf '%s  %s\n' \
    0e2b5c8a046d5511916d14a2b28271e25569c566564951ca34bcfe3e075c0a2f "$root/scripts/eval_teacher_dr_stress.py" \
    6a6f98f6b0ec465ee252c0a0339d66a541a50b3490ca39b89c37518c2432bf3a "$reference" \
    e89febf95b6e35e7de1ee5cf82531b068db3a7d5603d0d8fb3eddb538cb1c7a5 "$baseline" \
    a35d6110622df66d7a1d707d78c1392c3245ca069a5f9e2d5f351e8e28bdf83f "$on" | sha256sum -c -
test ! -e "$out"
mkdir -p "$out"

# Retain one shared array of planned draws; the run metadata records actual application.
"$runner" python -B - "$root/scripts" "$out" <<'PY'
from pathlib import Path
import hashlib
import sys

import numpy as np

sys.path.insert(0, sys.argv[1])
import eval_teacher_dr_stress as ev

schedule = ev.build_regime_schedule("harsh", 24, 20.0, 20261215)
noise = np.ascontiguousarray(schedule["rfi_noise"]).reshape(10000, 24, 29)
assert noise.shape == (10000, 24, 29), noise.shape
assert hashlib.sha256(noise.tobytes()).hexdigest() == schedule["rfi_noise_sha256"]
np.savez_compressed(Path(sys.argv[2]) / "scheduled_rfi_draws.npz", rfi_noise=noise)
print("Shared RFI draws", noise.shape, schedule["rfi_noise_sha256"], flush=True)
PY

for terrain in stairs_down stairs_up; do
    for label in baseline r3c_ee_on_100; do
        checkpoint="$baseline"
        if [[ "$label" == r3c_ee_on_100 ]]; then
            checkpoint="$on"
        fi
        for rfi in original zero; do
            gpu_mem=$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits -i 2 | tr -d ' ')
            if (( gpu_mem > 100 )); then
                printf 'GPU 2 unavailable (%s MiB)\n' "$gpu_mem" >&2
                exit 2
            fi
            extra=()
            if [[ "$rfi" == zero ]]; then
                extra=(--rfi-override-zero)
            fi
            printf '%s %s %s RFI=%s\n' "$(date -u -Is)" "$terrain" "$label" "$rfi"
            "$runner" python -B "$recorder" --terrain "$terrain" --label "$label" \
                --ckpt "$checkpoint" --out-prefix "$out/${terrain}_${label}_${rfi}" \
                --ref-eval-json "$reference" --seed 20261215 "${extra[@]}"
        done
    done
done
