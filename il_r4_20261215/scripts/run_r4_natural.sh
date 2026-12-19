#!/usr/bin/env bash
set -euo pipefail

GPU="$1"
SEED="$2"
TERRAIN="$3"
DO_DIAG="${4:-0}"

BASE="/data/g1_stairs_work"
R4_ROOT="$BASE/il_r4_20261215"
R4_SCRIPTS="$R4_ROOT/scripts"
CKPT="$BASE/multiskill_20261206/dp_final_r5_distill/student_final.pt"
CASE="$R4_ROOT/dev/${TERRAIN}_s${SEED}_d8"
PY="$BASE/hsgym/bin/python3"

export CUDA_VISIBLE_DEVICES="$GPU"
export OMP_NUM_THREADS=1
export MKL_NUM_THREADS=1

run_eval() {
    local mode="$1"
    local arm="$2"
    local ret_after="${3:-none}"
    local diag_dir="${4:-}"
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

if [[ "$DO_DIAG" == "1" ]]; then
    echo "[$(date -Is)] GPU=$GPU seed=$SEED terrain=$TERRAIN: starting natural diagnose"
    run_eval diagnose diagnose none "" "" ""
fi

PLAN="$CASE/diagnose/r4_paired_plan.json"
COUNT=$("$PY" -B -c "import json,sys; d=json.load(open(sys.argv[1])); print(len(d['paired_envs']))" "$PLAN")
echo "[$(date -Is)] GPU=$GPU seed=$SEED: natural plan ready paired_envs=$COUNT"

if [[ "$COUNT" -gt 0 ]]; then
    echo "[$(date -Is)] GPU=$GPU seed=$SEED: starting natural_early"
    run_eval branch natural_early none "$CASE/diagnose/il4_diagnose.json" "$PLAN" "$CASE/diagnose/switches_early.json"
    echo "[$(date -Is)] GPU=$GPU seed=$SEED: natural_early done, starting natural_ret20"
    run_eval branch natural_ret20 20 "$CASE/diagnose/il4_diagnose.json" "$PLAN" "$CASE/diagnose/switches_early.json"
    echo "[$(date -Is)] GPU=$GPU seed=$SEED: natural_ret20 done"
else
    echo "[$(date -Is)] GPU=$GPU seed=$SEED: empty natural paired_envs, skipping natural branches"
fi
