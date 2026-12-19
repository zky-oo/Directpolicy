#!/usr/bin/env bash
set -euo pipefail

# Single R5 evaluation runner:
#   run_r5_job.sh <GPU> <COND> <MODE:diagnose|branch> <ARM> <SEED> <TERRAIN> <VX> <SCHED_MODE> <RET_AFTER:none|int|map_path> [DIAG_DIR]

GPU="$1"
COND="$2"
MODE="$3"
ARM="$4"
SEED="$5"
TERRAIN="$6"
VX="$7"
SCHED_MODE="$8"
RET_ARG="$9"
DIAG_DIR="${10:-}"

BASE="/data/g1_stairs_work"
R5_ROOT="$BASE/il_r5_20261215"
R5_SCRIPTS="$R5_ROOT/scripts"
CKPT="$BASE/multiskill_20261206/dp_final_r5_distill/student_final.pt"
CASE="$R5_ROOT/$COND/dev/${TERRAIN}_s${SEED}_d8"
OUT="$CASE/$ARM"
PY="$BASE/hsgym/bin/python3"

mkdir -p "$OUT"

export CUDA_VISIBLE_DEVICES="$GPU"
export OMP_NUM_THREADS=1
export MKL_NUM_THREADS=1

EXTRA_ARGS=()
DIAG_JSON=""
PLAN_JSON=""
SW_JSON=""
RA_MAP_JSON="none"

if [[ "$MODE" == "branch" ]]; then
    if [[ -z "$DIAG_DIR" ]]; then
        DIAG_DIR="$CASE/diagnose"
    fi
    if [[ -f "$DIAG_DIR/il5_diagnose.json" ]]; then
        DIAG_JSON="$DIAG_DIR/il5_diagnose.json"
        PLAN_JSON="$DIAG_DIR/r5_paired_plan.json"
    else
        DIAG_JSON="$DIAG_DIR/il4_diagnose.json"
        PLAN_JSON="$DIAG_DIR/r4_paired_plan.json"
    fi
    SW_JSON="$DIAG_DIR/switches_early.json"
    EXTRA_ARGS+=(--r2-mode takeover --r2-switch "$SW_JSON")

    if [[ "$RET_ARG" == "none" ]]; then
        RA_MAP_JSON="none"
    elif [[ "$RET_ARG" =~ ^[0-9]+$ ]]; then
        RA_MAP_JSON="$RET_ARG"
        EXTRA_ARGS+=(--r2-return-after "$RET_ARG")
    else
        RA_MAP_JSON="$RET_ARG"
        EXTRA_ARGS+=(--r5-return-after-map "$RET_ARG")
    fi
fi

"$PY" -B - "$MODE" "$COND" "$ARM" "$SEED" "$TERRAIN" "$VX" "$SCHED_MODE" "$RA_MAP_JSON" "$DIAG_JSON" "$PLAN_JSON" "$SW_JSON" "$OUT" <<'PYEOF'
import json, sys
from pathlib import Path

mode, cond, arm, seed, terrain, vx, sched_mode, ra_arg, diag_j, plan_j, sw_j, out_s = sys.argv[1:13]
ra_map = None
if ra_arg == 'none':
    ra_map = None
elif ra_arg.isdigit():
    sw = json.loads(Path(sw_j).read_text())
    ra_map = {str(k): int(ra_arg) for k in sw}
else:
    ra_map = json.loads(Path(ra_arg).read_text())

spec = {
    'mode': mode,
    'condition': cond,
    'arm': arm,
    'split': 'dev',
    'seed': int(seed),
    'terrain': terrain,
    'return_after_map': ra_map,
    'params': {
        'num_envs': 16,
        'delay_substeps': 8,
        'vx': float(vx),
        'cmd_schedule_mode': sched_mode,
        'cfg_mode': 'off',
        'noisy_depth': True,
        'r2_onboard': True,
    },
}
if mode == 'branch':
    spec['diagnosis'] = diag_j
    spec['paired_plan'] = plan_j
(Path(out_s) / 'spec.json').write_text(json.dumps(spec, indent=2, sort_keys=True) + '\n')
PYEOF

export IL5_SPEC="$OUT/spec.json"
"$BASE/multiskill_20261206/scripts/run_3090_data.sh" "$PY" -B \
    "$R5_SCRIPTS/run_eval_r5.py" \
    --worker \
    --checkpoint "$CKPT" \
    --output "$OUT" \
    --terrain "$TERRAIN" \
    --seed "$SEED" \
    --cfg-mode off \
    --cfg-scale 1.0 \
    --noisy-depth \
    --num-envs 16 \
    --delay-substeps 8 \
    --vx "$VX" \
    --r5-cmd-schedule-mode "$SCHED_MODE" \
    --r2-onboard \
    --r2-hook collect_il5_hook \
    "${EXTRA_ARGS[@]}" \
    > "$OUT/worker.log" 2>&1
