#!/usr/bin/env bash
set -euo pipefail
base=/data/g1_stairs_work
root="$base/sim2real_dr_20261215"
bin="$root/scripts/run3d"
runner="$base/multiskill_20261206/scripts/run_3090_data.sh"
logs="$base/logs"
eval_file="$root/evals/gate1_v2_1_run3d_dev20261215.json"
baseline="$base/ref_runtime/rpl_training/data/models/stairs_up/20261016_222329/model_74998.pt"
state="$logs/run3d.state"
cd "$bin"
exec 9>"$logs/run3d.lock"
flock -n 9 || exit 8
status() {
  printf '%s %s\n' "$(date -u -Is)" "$*" | tee "$state"
}
trap 'rc=$?; status "queue exit $rc"; exit "$rc"' EXIT
test ! -e "$eval_file"
test ! -e "$root/evals/gate1_v2_1_run3d_traces"
if compgen -G "$root/teachers/*/*-joint_stairs_dr_run3d_duration_force-locomotion/run_metadata.json" >/dev/null; then
    echo 'An existing training run was found. No automatic restart.' >&2
    exit 9
fi
verify() {
    sha256sum --check --quiet SHA256SUMS
    printf '%s  %s\n' \
        0e2b5c8a046d5511916d14a2b28271e25569c566564951ca34bcfe3e075c0a2f ../eval_teacher_dr_stress.py \
        a86513013d665e73efc155cf8a1d2023f0d749edf96bfa4c9e6f183f2a37ecfe ../train_dr_teachers.py \
        22721b18d3cb7505367c2543589104bb79493c05a09a9345cd8e1a6141ae56db ../dr_custom_terms.py \
        e89febf95b6e35e7de1ee5cf82531b068db3a7d5603d0d8fb3eddb538cb1c7a5 "$baseline" | sha256sum --check --quiet -
}
idle() {
    nvidia-smi --query-gpu=index,memory.used,utilization.gpu --format=csv,noheader,nounits |
       awk -F, '$2+0 < 100 && $3+0==0 && $2 ~ /^[ 0-9]+$/ && $3 ~ /^[ 0-9]+$/ {print $1}' | sort -rn
}
choose_gpu() {
    local stage="$1" before now gpu
    status "Waiting for idle GPU to run $stage"
    while true; do
        before=$(idle)
        sleep 15
        [[ -n "$before" ]] || continue
        now=$(idle)
        for gpu in $before; do
            if [[ "$gpu" =~ ^[012]$ ]] && grep -qx "$gpu" <<<"$now"; then
                export CUDA_VISIBLE_DEVICES="$gpu"
                verify
                status "Starting $stage GPU $gpu"
                return
            fi
        done
    done
}
export PYTHONUNBUFFERED=1
verify
status 'CPU checks'
(
    source "$base/g1_waist_heightmap_20261201/stage3_env.sh"
    export CUDA_VISIBLE_DEVICES="" OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
    python -B verify_run3d.py
    python -B train_run3d.py --dry-run
)
choose_gpu preflight
"$runner" python -B "$bin/train_run3d.py" --preflight-only > "$logs/run3d_preflight.log" 2>&1
grep -q '^RUN3D_PREFLIGHT_OK' "$logs/run3d_preflight.log"
grep -q '^RUN3D_LIVE_OK' "$logs/run3d_preflight.log"
grep -q '^RUN2_PREFLIGHT_OK' "$logs/run3d_preflight.log"
choose_gpu train
"$runner" python -B "$bin/train_run3d.py" --train > "$logs/run3d_train.log" 2>&1
grep -q '^RUN3D_TRAIN_OK' "$logs/run3d_train.log"
status 'Validating training'
candidate=$(
    source "$base/g1_waist_heightmap_20261201/stage3_env.sh"
    export CUDA_VISIBLE_DEVICES="" OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
    python -B check_result.py
)
test -s "$candidate"
sha256sum "$candidate"
for terrain in stairs_down stairs_up; do
    choose_gpu "$terrain"
    flags=()
    if [[ "$terrain" == stairs_up ]]; then flags=(--append); fi
    "$runner" python -B "$root/scripts/eval_teacher_dr_stress.py" --terrain "$terrain" --regimes clean,harsh \
        --baseline-label baseline --checkpoints "baseline=$baseline,r3d_100=$candidate" \
        --seed 20261215 --trace-episodes 5,6,7,13,15,22,23 --trace-dir "$root/evals/gate1_v2_1_run3d_traces" \
        --output "$eval_file" "${flags[@]}" > "$logs/run3d_eval_$terrain.log" 2>&1
done
verify
test -s "$eval_file"
status 'Development evaluation finished'
