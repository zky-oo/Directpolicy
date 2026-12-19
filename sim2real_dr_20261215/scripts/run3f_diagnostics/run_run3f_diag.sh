#!/usr/bin/env bash
set -euo pipefail

base=/data/g1_stairs_work
root="$base/sim2real_dr_20261215"
runner="$base/multiskill_20261206/scripts/run_3090_data.sh"
scripts="$root/scripts/run3f_diagnostics"
recorder="$scripts/record_run3f_diag.py"
analyzer="$scripts/analyze_run3f_diag.py"
out="$root/evals/diag_run3f_20261219"

export CUDA_VISIBLE_DEVICES=0
trap 'rc=$?; printf "%s RUN3F_DIAG_BATCH exit %d\n" "$(date -u -Is)" "$rc"; exit "$rc"' EXIT

mkdir -p "$out"

# Frozen checkpoints and reference JSONs
CKPT_BASE="$base/ref_runtime/rpl_training/data/models/stairs_up/20261016_222329/model_74998.pt"
CKPT_R3_200="$root/teachers/sim2real_dr_20261215/20261216_095644-joint_stairs_dr_run3_dr500-locomotion/model_75197.pt"
CKPT_R3D_100="$root/teachers/sim2real_dr_20261215/20261217_143522-joint_stairs_dr_run3d_duration_force-locomotion/model_75296.pt"
CKPT_R3E_50="$root/teachers/sim2real_dr_20261215/20261218_175652-joint_stairs_dr_run3e_h20s-locomotion/model_75246.pt"
CKPT_R3E_100="$root/teachers/sim2real_dr_20261215/20261218_175652-joint_stairs_dr_run3e_h20s-locomotion/model_75296.pt"

REF_R3="$root/evals/gate1_v2_1_run3_dev20261215.json"
REF_R3D="$root/evals/gate1_v2_1_run3d_dev20261215.json"
REF_R3E="$root/evals/gate1_v2_1_run3e_dev20261215.json"

# Verify frozen evaluator & all 5 checkpoints before running
printf '%s  %s\n' \
    0e2b5c8a046d5511916d14a2b28271e25569c566564951ca34bcfe3e075c0a2f "$root/scripts/eval_teacher_dr_stress.py" \
    e89febf95b6e35e7de1ee5cf82531b068db3a7d5603d0d8fb3eddb538cb1c7a5 "$CKPT_BASE" \
    0a6afd7fe022b2a7a08a7de37d695c2a1092f4d04cd9dda1035b91d67c04eb63 "$CKPT_R3_200" \
    d118ead9a6c4278edcc647a58678aba3da5d03c8f6063ecc6a53f8019d7e27a1 "$CKPT_R3D_100" \
    d74e48a77fd50d5c7dafdbaafdbc37e856980ea5309412f80a037e49e38444f0 "$CKPT_R3E_50" \
    a4e9a0200f84691995161d45327f1bd290fb3a69e3027840dc3c6cb8d45880a3 "$CKPT_R3E_100" | sha256sum -c -

# Save shared scheduled RFI draws once
if [[ ! -s "$out/scheduled_rfi_draws.npz" ]]; then
    "$runner" python -B - "$root/scripts" "$out" <<'PY'
from pathlib import Path
import hashlib
import sys
import numpy as np
sys.path.insert(0, sys.argv[1])
import eval_teacher_dr_stress as ev
schedule = ev.build_regime_schedule("harsh", 24, 20.0, 20261215)
noise = np.ascontiguousarray(schedule["rfi_noise"]).reshape(10000, 24, 29)
assert hashlib.sha256(noise.tobytes()).hexdigest() == schedule["rfi_noise_sha256"]
np.savez_compressed(Path(sys.argv[2]) / "scheduled_rfi_draws.npz", rfi_noise=noise)
print("SAVED scheduled_rfi_draws.npz", noise.shape, schedule["rfi_noise_sha256"], flush=True)
PY
fi

check_gpu0_idle() {
    local mem
    mem=$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits -i 0 | tr -d ' ')
    if (( mem > 100 )); then
        printf '%s GPU 0 unavailable (%s MiB)\n' "$(date -u -Is)" "$mem" >&2
        exit 2
    fi
}

run_one() {
    local tag="$1"
    local terrain="$2"
    local regime="$3"
    local label="$4"
    local ckpt="$5"
    local ref_json="$6"
    local ref_label="$7"
    shift 7
    local prefix="$out/$tag"
    if [[ -s "${prefix}.npz" && -s "${prefix}.json" ]]; then
        printf '%s SKIP_DONE %s\n' "$(date -u -Is)" "$tag"
        return 0
    fi
    check_gpu0_idle
    printf '%s START %s\n' "$(date -u -Is)" "$tag"
    "$runner" python -B "$recorder" \
        --terrain "$terrain" --regime "$regime" --label "$label" \
        --ckpt "$ckpt" --ref-eval-json "$ref_json" --ref-label "$ref_label" \
        --out-prefix "$prefix" --seed 20261215 --device cuda:0 "$@"
}

model_ckpt() {
    case "$1" in
        baseline) echo "$CKPT_BASE" ;;
        r3_200)   echo "$CKPT_R3_200" ;;
        r3d_100)  echo "$CKPT_R3D_100" ;;
        r3e_50)   echo "$CKPT_R3E_50" ;;
        r3e_100)  echo "$CKPT_R3E_100" ;;
    esac
}
model_ref() {
    case "$1" in
        baseline) echo "$REF_R3E" ;;
        r3_200)   echo "$REF_R3" ;;
        r3d_100)  echo "$REF_R3D" ;;
        r3e_50)   echo "$REF_R3E" ;;
        r3e_100)  echo "$REF_R3E" ;;
    esac
}

# Exp 1: Clean (5 weights x 2 terrains = 10 runs)
for terrain in stairs_down stairs_up; do
    for label in baseline r3_200 r3d_100 r3e_50 r3e_100; do
        run_one "clean_${terrain}_${label}" "$terrain" clean "$label" \
            "$(model_ckpt "$label")" "$(model_ref "$label")" "$label"
    done
done

# Exp 1 & 2: Harsh RFI=ON & RFI=OFF (5 weights x 2 terrains x 2 = 20 runs)
for terrain in stairs_down stairs_up; do
    for label in baseline r3_200 r3d_100 r3e_50 r3e_100; do
        tr_args=()
        [[ "$terrain" == "stairs_down" ]] && tr_args=(--save-env-traces "5,7")
        run_one "harsh_${terrain}_${label}_on" "$terrain" harsh "$label" \
            "$(model_ckpt "$label")" "$(model_ref "$label")" "$label" "${tr_args[@]}"
        run_one "harsh_${terrain}_${label}_off" "$terrain" harsh "$label" \
            "$(model_ckpt "$label")" "$(model_ref "$label")" "$label" --rfi-override-zero "${tr_args[@]}"
    done
done

# Exp 3: Harsh stairs_down #5/#7 delay 40->30 ms (3 runs)
for label in r3e_100 r3e_50 r3d_100; do
    run_one "harsh_stairs_down_${label}_delay30_5_7" stairs_down harsh "$label" \
        "$(model_ckpt "$label")" "$(model_ref "$label")" "$label" \
        --override-delay-env-ms "5:30,7:30" --save-env-traces "5,7"
done

# CPU analysis
printf '%s START ANALYZE\n' "$(date -u -Is)"
(
    source "$base/g1_waist_heightmap_20261201/stage3_env.sh" > /dev/null 2>&1
    export CUDA_VISIBLE_DEVICES="" OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
    python -B "$analyzer" --out-dir "$out"
)
printf '%s ALL_DONE\n' "$(date -u -Is)"
