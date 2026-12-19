#!/usr/bin/env bash
# Isolated Run 3E v2 EVALUATION-ONLY queue template.
#
# IMPORTANT SCOPE NOTE:
# - This script does NOT launch or resume training (`train_dr_teachers.py` is frozen and does not expose
#   stage-1 stop-at-+50 / optimizer+LR state resume flags). It evaluates pre-existing checkpoints cleanly
#   without overwriting retry logs and enforces a +50 early-stop / formal-Gate-1 gate before +100 evaluation.
# - Host-level `/tmp/g1_gpu_<gpu>.lock` is advisory across scripts honoring this lock; external users cannot be blocked.
set -euo pipefail

base=/data/g1_stairs_work
root="$base/sim2real_dr_20261215"
followup="$root/scripts/run3e_followup/run3e_v2"
runner="${RUN3E_V2_RUNNER:-$base/multiskill_20261206/scripts/run_3090_data.sh}"
evaluator="${RUN3E_V2_EVALUATOR:-$root/scripts/eval_teacher_dr_stress.py}"
baseline="${RUN3E_V2_BASELINE:-$base/ref_runtime/rpl_training/data/models/stairs_up/20261016_222329/model_74998.pt}"
logs_root="${RUN3E_V2_LOGS_DIR:-$base/logs}"

stage1_ckpt="${STAGE1_CKPT_PATH:-}"
stage2_ckpt="${STAGE2_CKPT_PATH:-}"
eval_mode="p50-early-stop"
dry_run=0

while [[ $# -gt 0 ]]; do
    case "$1" in
        --stage1-ckpt) stage1_ckpt="$2"; shift 2 ;;
        --stage2-ckpt) stage2_ckpt="$2"; shift 2 ;;
        --eval-mode) eval_mode="$2"; shift 2 ;;
        --logs-dir) logs_root="$2"; shift 2 ;;
        --runner) runner="$2"; shift 2 ;;
        --evaluator) evaluator="$2"; shift 2 ;;
        --dry-run) dry_run=1; shift ;;
        *) echo "Unknown argument: $1" >&2; exit 2 ;;
    esac
done

mkdir -p "$logs_root"
attempt_id="$(date -u +%Y%m%dT%H%M%SZ)_pid$$"
attempt_dir="$logs_root/run3e_v2_${attempt_id}"
mkdir -p "$attempt_dir"
state="$attempt_dir/queue.state"

exec 9>"$logs_root/run3e_v2.lock"
flock -n 9 || exit 8

GPU_LOCK_FD=10
GPU_LOCK_FILE=""
cleanup() {
    local rc=$?
    if [[ -n "$GPU_LOCK_FILE" ]]; then
        flock -u "$GPU_LOCK_FD" 2>/dev/null || true
    fi
    printf '%s queue exit %s\n' "$(date -u -Is)" "$rc" | tee -a "$state" >/dev/null
    exit "$rc"
}
trap cleanup EXIT

status() {
    printf '%s %s\n' "$(date -u -Is)" "$*" | tee -a "$state"
}

if [[ "$dry_run" == "1" ]]; then
    status "Dry-run template check OK (attempt_dir=$attempt_dir eval_mode=$eval_mode; evaluation-only template, no training/resume)"
    exit 0
fi

if [[ -z "$stage1_ckpt" || ! -s "$stage1_ckpt" ]]; then
    status "Missing or empty stage1 checkpoint: $stage1_ckpt" >&2
    exit 11
fi
if [[ -n "$stage2_ckpt" && ! -s "$stage2_ckpt" ]]; then
    status "Missing or empty stage2 checkpoint: $stage2_ckpt" >&2
    exit 12
fi

gpu_idle_list() {
    nvidia-smi --query-gpu=index,memory.used,utilization.gpu --format=csv,noheader,nounits |
        awk -F, '$2+0 < 100 && $3+0 == 0 && $2 ~ /^[ 0-9]+$/ && $3 ~ /^[ 0-9]+$/ {print $1}' | sort -rn
}

gpu_has_no_apps() {
    local gpu="$1" apps
    apps=$(nvidia-smi --id="$gpu" --query-compute-apps=pid --format=csv,noheader 2>/dev/null | tr -d '[:space:]')
    [[ -z "$apps" ]]
}

choose_gpu() {
    local stage="$1" before now gpu lockf
    if [[ -n "${RUN3E_V2_FIXED_GPU:-}" ]]; then
        export CUDA_VISIBLE_DEVICES="$RUN3E_V2_FIXED_GPU"
        status "Using RUN3E_V2_FIXED_GPU=$CUDA_VISIBLE_DEVICES for $stage"
        return
    fi
    status "Waiting for idle GPU for $stage"
    while true; do
        before=$(gpu_idle_list)
        sleep 15
        [[ -n "$before" ]] || continue
        now=$(gpu_idle_list)
        for gpu in $before; do
            if [[ "$gpu" =~ ^[012]$ ]] && grep -qx "$gpu" <<<"$now" && gpu_has_no_apps "$gpu"; then
                lockf="/tmp/g1_gpu_${gpu}.lock"
                eval "exec ${GPU_LOCK_FD}>\"$lockf\""
                if flock -n "$GPU_LOCK_FD"; then
                    GPU_LOCK_FILE="$lockf"
                    export CUDA_VISIBLE_DEVICES="$gpu"
                    status "Acquired advisory GPU lock GPU=$gpu for $stage"
                    return
                fi
            fi
        done
    done
}

release_gpu_lock() {
    if [[ -n "$GPU_LOCK_FILE" ]]; then
        flock -u "$GPU_LOCK_FD" 2>/dev/null || true
        GPU_LOCK_FILE=""
    fi
}

run_eval_pair() {
    local tag="$1" label="$2" ckpt="$3" out_json="$4"
    for terrain in stairs_down stairs_up; do
        choose_gpu "eval_${tag}_${terrain}"
        local flags=()
        [[ "$terrain" == stairs_up ]] && flags=(--append)
        "$runner" python -B "$evaluator" \
            --terrain "$terrain" --regimes clean,harsh \
            --baseline-label baseline --checkpoints "baseline=$baseline,${label}=$ckpt" \
            --seed 20261215 --output "$out_json" "${flags[@]}" \
            > "$attempt_dir/eval_${tag}_${terrain}.log" 2>&1
        release_gpu_lock
    done
    test -s "$out_json"
}

run_gate_check() {
    local json_path="$1" label="$2" check_mode="$3" decision_out="$4"
    if [[ -z "${RUN3E_V2_FIXED_GPU:-}" ]]; then
        source "$base/g1_waist_heightmap_20261201/stage3_env.sh"
        export CUDA_VISIBLE_DEVICES="" OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
        python -B "$followup/eval_gate_check.py" --eval-json "$json_path" --checkpoint-key "$label" --mode "$check_mode" > "$decision_out"
    else
        "${RUN3E_V2_PYTHON:-python3}" -B "$followup/eval_gate_check.py" --eval-json "$json_path" --checkpoint-key "$label" --mode "$check_mode" > "$decision_out"
    fi
}

eval_p50="$attempt_dir/gate1_p50.json"
eval_p100="$attempt_dir/gate1_p100.json"

run_eval_pair "p50" "r3e_50" "$stage1_ckpt" "$eval_p50"
if ! run_gate_check "$eval_p50" "r3e_50" "$eval_mode" "$attempt_dir/p50_gate_decision.json"; then
    status "Stopped after +50 check ($eval_mode): see $attempt_dir/p50_gate_decision.json"
    exit 2
fi
status "+50 check passed ($eval_mode)"

if [[ -n "$stage2_ckpt" ]]; then
    run_eval_pair "p100" "r3e_100" "$stage2_ckpt" "$eval_p100"
    if ! run_gate_check "$eval_p100" "r3e_100" "formal-gate1" "$attempt_dir/p100_gate_decision.json"; then
        status "+100 formal-gate1 failed: see $attempt_dir/p100_gate_decision.json"
        exit 2
    fi
    status "+100 formal-gate1 passed"
fi
status "Run 3E v2 evaluation queue finished cleanly"
