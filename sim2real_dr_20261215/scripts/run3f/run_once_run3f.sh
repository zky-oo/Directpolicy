#!/usr/bin/env bash
# Isolated Run 3F A/B +50 queue (STAGED — DO NOT START TRAINING WITHOUT CODEX APPROVAL).
# Trains Arm A (clean duration_cost add=0.0) and Arm B (add=-1.0) from model_74998.pt
# for EXACTLY 50 PPO updates each, then runs unmodified Gate 1 dev 20261215 evaluation
# (baseline, r3f_a_50, r3f_b_50) with traces and STOPS (NO +100, holdout, DP, or hardware).
set -euo pipefail

base=/data/g1_stairs_work
root="$base/sim2real_dr_20261215"
here="$root/scripts/run3f"
runner="$base/multiskill_20261206/scripts/run_3090_data.sh"
baseline="$base/ref_runtime/rpl_training/data/models/stairs_up/20261016_222329/model_74998.pt"
logs="$base/logs"
state="$logs/run3f.state"
eval_file="$root/evals/gate1_v2_1_run3f_p50_dev20261215.json"
trace_dir="$root/evals/gate1_v2_1_run3f_p50_traces"

dry_run=0
if [[ "${1:-}" == "--dry-run" ]]; then
    dry_run=1
elif [[ $# -gt 0 ]]; then
    echo "Unknown arg: $*" >&2
    exit 2
fi

verify_frozen() {
    printf '%s  %s\n' \
        e89febf95b6e35e7de1ee5cf82531b068db3a7d5603d0d8fb3eddb538cb1c7a5 "$baseline" \
        0e2b5c8a046d5511916d14a2b28271e25569c566564951ca34bcfe3e075c0a2f "$root/scripts/eval_teacher_dr_stress.py" \
        a86513013d665e73efc155cf8a1d2023f0d749edf96bfa4c9e6f183f2a37ecfe "$root/scripts/train_dr_teachers.py" \
        22721b18d3cb7505367c2543589104bb79493c05a09a9345cd8e1a6141ae56db "$root/scripts/dr_custom_terms.py" \
        962ccd1439091f7e5cc54c19df8bee59ab5ba53ef782b04da5dd3b513b842acd "$root/scripts/run3d/duration_term.py" \
    | sha256sum -c -
}

verify_frozen

if [[ "$dry_run" == "1" ]]; then
    (
        source "$base/g1_waist_heightmap_20261201/stage3_env.sh" > /dev/null 2>&1
        export CUDA_VISIBLE_DEVICES="" OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
        python -B "$here/train_run3f.py" --arm a --dry-run
        python -B "$here/train_run3f.py" --arm b --dry-run
    )
    echo "RUN3F_QUEUE_DRY_RUN_OK (no training started; eval_out=$eval_file)"
    exit 0
fi

# Live queue execution (only run after explicit approval!)
test ! -e "$eval_file"
test ! -e "$trace_dir"
mkdir -p "$logs"
exec 9>"$logs/run3f.lock"
flock -n 9 || exit 8
trap 'rc=$?; printf "%s queue exit %d\n" "$(date -u -Is)" "$rc" | tee -a "$state"; exit "$rc"' EXIT

status() {
    printf '%s %s\n' "$(date -u -Is)" "$*" | tee -a "$state"
}

choose_gpu() {
    local stage="$1" before now gpu
    status "Waiting for idle GPU for $stage"
    while true; do
        before=$(nvidia-smi --query-gpu=index,memory.used,utilization.gpu --format=csv,noheader,nounits |
            awk -F, '$2+0 < 100 && $3+0 == 0 {print $1}' | tr -d ' ' | sort -rn)
        sleep 15
        [[ -n "$before" ]] || continue
        now=$(nvidia-smi --query-gpu=index,memory.used,utilization.gpu --format=csv,noheader,nounits |
            awk -F, '$2+0 < 100 && $3+0 == 0 {print $1}' | tr -d ' ' | sort -rn)
        for gpu in $before; do
            if [[ "$gpu" =~ ^[012]$ ]] && grep -qx "$gpu" <<<"$now"; then
                local apps
                apps=$(nvidia-smi --id="$gpu" --query-compute-apps=pid --format=csv,noheader 2>/dev/null | tr -d '[:space:]')
                if [[ -z "$apps" ]]; then
                    export CUDA_VISIBLE_DEVICES="$gpu"
                    status "Selected idle GPU=$gpu for $stage"
                    return
                fi
            fi
        done
    done
}

for arm in a b; do
    choose_gpu "train_arm_${arm}"
    status "Starting Run 3F Arm ${arm} (+50 exact PPO updates)"
    "$runner" python -B "$here/train_run3f.py" --arm "$arm" --train > "$logs/run3f_train_arm_${arm}.log" 2>&1
    grep -q "^RUN3F_TRAIN_OK arm=${arm}" "$logs/run3f_train_arm_${arm}.log"
done

ckpt_a=$(
    source "$base/g1_waist_heightmap_20261201/stage3_env.sh" > /dev/null 2>&1
    export CUDA_VISIBLE_DEVICES="" OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
    python -B "$here/check_result_run3f.py" --arm a
)
ckpt_b=$(
    source "$base/g1_waist_heightmap_20261201/stage3_env.sh" > /dev/null 2>&1
    export CUDA_VISIBLE_DEVICES="" OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
    python -B "$here/check_result_run3f.py" --arm b
)
test -s "$ckpt_a" && test -s "$ckpt_b"
sha256sum "$ckpt_a" "$ckpt_b"

for terrain in stairs_down stairs_up; do
    choose_gpu "eval_${terrain}"
    flags=()
    [[ "$terrain" == stairs_up ]] && flags=(--append)
    "$runner" python -B "$root/scripts/eval_teacher_dr_stress.py" \
        --terrain "$terrain" --regimes clean,harsh \
        --baseline-label baseline --checkpoints "baseline=$baseline,r3f_a_50=$ckpt_a,r3f_b_50=$ckpt_b" \
        --seed 20261215 --trace-episodes 5,6,7,13,15,22,23 --trace-dir "$trace_dir" \
        --output "$eval_file" "${flags[@]}" > "$logs/run3f_eval_${terrain}.log" 2>&1
done
test -s "$eval_file"
status "Run 3F +50 A/B training & Gate 1 dev evaluation finished (NO auto +100)"
