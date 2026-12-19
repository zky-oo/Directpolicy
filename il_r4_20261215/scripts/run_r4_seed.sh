#!/usr/bin/env bash
set -euo pipefail

GPU="$1"
SEED="$2"
TERRAIN="$3"
FORCE_FRESH="${4:-0}"

BASE="/data/g1_stairs_work"
R2_SCRIPTS="$BASE/il_r2_20261215/scripts"
R3_ROOT="$BASE/il_r3_20261215"
R4_ROOT="$BASE/il_r4_20261215"
R4_SCRIPTS="$R4_ROOT/scripts"
CKPT="$BASE/multiskill_20261206/dp_final_r5_distill/student_final.pt"
CASE="$R4_ROOT/dev/${TERRAIN}_s${SEED}_d8"
R3_CASE="$R3_ROOT/dev/${TERRAIN}_s${SEED}_d8"
PY="$BASE/hsgym/bin/python3"

export CUDA_VISIBLE_DEVICES="$GPU"
export OMP_NUM_THREADS=1
export MKL_NUM_THREADS=1

run_eval() {
    local mode="$1"
    local arm="$2"
    local ret_after="${3:-none}"
    local diag_dir="$4"
    local plan_file="${5:-}"
    local sw_file="${6:-}"
    local out="$CASE/$arm"
    mkdir -p "$out"
    "$PY" -B -c "
import json, sys
from pathlib import Path
mode, arm, seed, terrain, ret_s, diag_s, plan_s, out_s = sys.argv[1:9]
ret_after = None if ret_s == 'none' else int(ret_s)
spec = {
    'mode': mode,
    'arm': arm,
    'split': 'dev',
    'seed': int(seed),
    'terrain': terrain,
    'params': {
        'levels': '',
        'num_envs': 16,
        'delay_substeps': 8,
        'r2_onboard': True,
        'cfg_mode': 'off',
        'no_fuse': False,
        'noisy_depth': True,
        'goal_distance': None,
        'seconds': None,
        'static': 1.2,
        'dynamic': 1.0,
        'legacy_sent_last_target': False,
        'vx': 0.50,
        'return_after': ret_after,
    },
}
if mode == 'branch':
    spec['diagnosis'] = diag_s
    spec['paired_plan'] = plan_s
(Path(out_s) / 'spec.json').write_text(json.dumps(spec, indent=2) + '\n')
" "$mode" "$arm" "$SEED" "$TERRAIN" "$ret_after" "$diag_dir" "$plan_file" "$out"

    export IL4_SPEC="$out/spec.json"
    local extra=()
    if [[ -n "$sw_file" ]]; then
        extra+=(--r2-mode takeover --r2-switch "$sw_file")
    fi
    if [[ "$ret_after" != "none" ]]; then
        extra+=(--r2-return-after "$ret_after")
    fi
    "$BASE/multiskill_20261206/scripts/run_3090_data.sh" "$PY" -B \
        "$R4_SCRIPTS/run_eval_r4.py" \
        --worker --checkpoint "$CKPT" --output "$out" \
        --terrain "$TERRAIN" --seed "$SEED" \
        --cfg-mode off --cfg-scale 1.0 --noisy-depth \
        --num-envs 16 --delay-substeps 8 --vx 0.50 \
        --r2-onboard --r2-hook collect_il4_hook \
        "${extra[@]}" \
        > "$out/worker.log" 2>&1
}

if [[ "$FORCE_FRESH" == "1" ]]; then
    echo "[$(date -Is)] GPU=$GPU seed=$SEED terrain=$TERRAIN: running fresh deterministic diagnose -> early -> early_ret20"
    run_eval diagnose diagnose none "" "" ""
    run_eval branch early none "$CASE/diagnose/il4_diagnose.json" "$CASE/diagnose/r4_paired_plan.json" "$R3_CASE/diagnose/switches_early.json"
    run_eval branch early_ret20 20 "$CASE/diagnose/il4_diagnose.json" "$CASE/diagnose/r4_paired_plan.json" "$R3_CASE/diagnose/switches_early.json"
    echo "[$(date -Is)] GPU=$GPU seed=$SEED: fresh 3-arm run complete"
else
    echo "[$(date -Is)] GPU=$GPU seed=$SEED terrain=$TERRAIN: running early_ret20 against R3 diag/early"
    run_eval branch early_ret20 20 "$R3_CASE/diagnose/il3_diagnose.json" "$R3_CASE/diagnose/r3_paired_plan.json" "$R3_CASE/diagnose/switches_early.json"
    echo "[$(date -Is)] GPU=$GPU seed=$SEED: checking R3 reuse common-prehistory consistency"
    if CUDA_VISIBLE_DEVICES='' "$PY" -B "$R4_SCRIPTS/compare_il4_handback.py" --r4-dev "$R4_ROOT/dev" --r3-dev "$R3_ROOT/dev" --check-reuse-seed "$SEED" > "$CASE/reuse_check.json" 2>&1; then
        echo "[$(date -Is)] GPU=$GPU seed=$SEED: REUSE_VERIFIED exact match ([0..s) & [0..s+20))"
    else
        echo "[$(date -Is)] GPU=$GPU seed=$SEED: R3 reuse prehistory differed -> running fresh R4 diagnose + early + early_ret20"
        mv "$CASE/early_ret20" "$CASE/early_ret20_r3check"
        run_eval diagnose diagnose none "" "" ""
        run_eval branch early none "$CASE/diagnose/il4_diagnose.json" "$CASE/diagnose/r4_paired_plan.json" "$R3_CASE/diagnose/switches_early.json"
        run_eval branch early_ret20 20 "$CASE/diagnose/il4_diagnose.json" "$CASE/diagnose/r4_paired_plan.json" "$R3_CASE/diagnose/switches_early.json"
        echo "[$(date -Is)] GPU=$GPU seed=$SEED: fresh R4 3-arm run complete"
    fi
fi
