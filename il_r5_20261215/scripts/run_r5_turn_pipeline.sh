#!/usr/bin/env bash
set -euo pipefail

# Turning pipeline on one GPU slot:
#   run_r5_turn_pipeline.sh <GPU> <SEED> <TERRAIN>
GPU="$1"
SEED="$2"
TERRAIN="$3"

BASE="/data/g1_stairs_work"
R5_ROOT="$BASE/il_r5_20261215"
R5_SCRIPTS="$R5_ROOT/scripts"
COND="turn_vx055_yaw030"
CASE="$R5_ROOT/$COND/dev/${TERRAIN}_s${SEED}_d8"
PY="$BASE/hsgym/bin/python3"

echo "[$(date -Is)] GPU=$GPU $COND seed=$SEED terrain=$TERRAIN: starting diagnose"
"$R5_SCRIPTS/run_r5_job.sh" "$GPU" "$COND" diagnose diagnose "$SEED" "$TERRAIN" 0.55 turn_vx055_yaw030 none

PLAN="$CASE/diagnose/r5_paired_plan.json"
COUNT=$("$PY" -B -c "import json,sys; print(len(json.load(open(sys.argv[1]))['paired_envs']))" "$PLAN")
echo "[$(date -Is)] GPU=$GPU $COND seed=$SEED: diagnose done paired_envs=$COUNT"

if [[ "$COUNT" -eq 0 ]]; then
    echo "[$(date -Is)] GPU=$GPU $COND seed=$SEED: empty paired_envs -> skipping takeover branches"
    exit 0
fi

echo "[$(date -Is)] GPU=$GPU $COND seed=$SEED: starting natural_early (continuous teacher)"
"$R5_SCRIPTS/run_r5_job.sh" "$GPU" "$COND" branch natural_early "$SEED" "$TERRAIN" 0.55 turn_vx055_yaw030 none

echo "[$(date -Is)] GPU=$GPU $COND seed=$SEED: computing frozen causal handback map"
"$PY" -B - "$CASE" "$R5_SCRIPTS" <<'PYEOF'
import json, sys
from pathlib import Path
import numpy as np

case_dir = Path(sys.argv[1])
r5_scripts = Path(sys.argv[2])
sys.path.insert(0, str(r5_scripts))
from r5_core import select_causal_handback_r5

plan = json.loads((case_dir / 'diagnose/r5_paired_plan.json').read_text())
decisions = {}
ra_map = {}
with np.load(case_dir / 'natural_early/trace.npz', allow_pickle=False) as tr:
    for eid in plan['paired_envs']:
        sw = int(plan['all_envs'][str(eid)]['start_early'])
        sel = select_causal_handback_r5(tr, eid=int(eid), start_tick=sw, h_min=20, h_max=100)
        decisions[str(eid)] = sel
        ra_map[str(eid)] = sel['H']

(case_dir / 'causal_handback_decisions.json').write_text(json.dumps(decisions, indent=2, sort_keys=True) + '\n')
(case_dir / 'causal_return_after_map.json').write_text(json.dumps(ra_map, indent=2, sort_keys=True) + '\n')
print('CAUSAL_MAP:', ra_map)
PYEOF

echo "[$(date -Is)] GPU=$GPU $COND seed=$SEED: starting ret60"
"$R5_SCRIPTS/run_r5_job.sh" "$GPU" "$COND" branch ret60 "$SEED" "$TERRAIN" 0.55 turn_vx055_yaw030 60

echo "[$(date -Is)] GPU=$GPU $COND seed=$SEED: starting ret_causal"
"$R5_SCRIPTS/run_r5_job.sh" "$GPU" "$COND" branch ret_causal "$SEED" "$TERRAIN" 0.55 turn_vx055_yaw030 "$CASE/causal_return_after_map.json"

echo "[$(date -Is)] GPU=$GPU $COND seed=$SEED: turning pipeline COMPLETE"
