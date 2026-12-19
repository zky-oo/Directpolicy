#!/usr/bin/env bash
set -euo pipefail

GPU="$1"
SEED="$2"
TERRAIN="$3"

BASE="/data/g1_stairs_work"
R2_SCRIPTS="$BASE/il_r2_20261215/scripts"
R3_ROOT="$BASE/il_r3_20261215"
R3_SCRIPTS="$R3_ROOT/scripts"
CKPT="$BASE/multiskill_20261206/dp_final_r5_distill/student_final.pt"
CASE="$R3_ROOT/dev/${TERRAIN}_s${SEED}_d8"

export CUDA_VISIBLE_DEVICES="$GPU"
export OMP_NUM_THREADS=1
export MKL_NUM_THREADS=1
export PYTHONPATH="$R3_SCRIPTS:$R2_SCRIPTS:${PYTHONPATH:-}"

run_eval() {
    local mode="$1"
    local arm="$2"
    local out="$CASE/$arm"
    local sw_file="${3:-}"
    mkdir -p "$out"
    "$BASE/hsgym/bin/python3" -B -c "
import json, sys
from pathlib import Path
mode, arm, seed, terrain, out_s = sys.argv[1:6]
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
    },
}
if mode == 'branch':
    spec['diagnosis'] = str(Path(out_s).parent / 'diagnose/il3_diagnose.json')
    spec['paired_plan'] = str(Path(out_s).parent / 'diagnose/r3_paired_plan.json')
(Path(out_s) / 'spec.json').write_text(json.dumps(spec, indent=2) + '\n')
" "$mode" "$arm" "$SEED" "$TERRAIN" "$out"

    export IL3_SPEC="$out/spec.json"
    local extra=()
    if [[ -n "$sw_file" ]]; then
        extra+=(--r2-mode takeover --r2-switch "$sw_file")
    fi
    "$BASE/multiskill_20261206/scripts/run_3090_data.sh" "$BASE/hsgym/bin/python3" -B \
        "$R3_SCRIPTS/run_eval_r3.py" \
        --worker --checkpoint "$CKPT" --output "$out" \
        --terrain "$TERRAIN" --seed "$SEED" \
        --cfg-mode off --cfg-scale 1.0 --noisy-depth \
        --num-envs 16 --delay-substeps 8 --vx 0.50 \
        --r2-onboard --r2-hook collect_il3_hook \
        "${extra[@]}" \
        > "$out/worker.log" 2>&1
}

echo "[$(date -Is)] GPU=$GPU seed=$SEED terrain=$TERRAIN: starting diagnose"
run_eval diagnose diagnose

PLAN="$CASE/diagnose/r3_paired_plan.json"
COUNT=$("$BASE/hsgym/bin/python3" -B -c "import json,sys; d=json.load(open(sys.argv[1])); print(len(d['paired_envs']))" "$PLAN")
echo "[$(date -Is)] GPU=$GPU seed=$SEED: diagnose done, paired_envs=$COUNT"

if [[ "$COUNT" -gt 0 ]]; then
    echo "[$(date -Is)] GPU=$GPU seed=$SEED: starting lead15"
    run_eval branch lead15 "$CASE/diagnose/switches_lead15.json"
    echo "[$(date -Is)] GPU=$GPU seed=$SEED: lead15 done, starting early"
    run_eval branch early "$CASE/diagnose/switches_early.json"
    echo "[$(date -Is)] GPU=$GPU seed=$SEED: early done"
else
    echo "[$(date -Is)] GPU=$GPU seed=$SEED: empty paired_envs, skipping branches"
fi
