#!/usr/bin/env bash
set -euo pipefail
ulimit -c 0
r=/var/tmp/g1_reference_continuity_20261121
export B4_EVAL_WORK=/var/tmp/b4_eval_root_20261115 B4_EVAL_REPO="$r" G1_POLICY_RUNTIME="$r"
export PYTHONPATH="$r/eval:$r/src:$r/reference/teacher_recording_v2:$r/reference/teacher_transition"
export PYTHONUTF8=1 PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1
exec 8>/var/tmp/g1_multiterrain_train_20261119/train.lock
flock -w 10 8
for mode in discover rescue; do
  extra=()
  if test "$mode" = rescue; then extra=(--source "$PWD/discover_37101"); fi
  bash "$B4_EVAL_WORK/bin/b4_root_view_python.sh" "$PWD/collect_stone_rescue.py" "$mode" 37101 "$PWD/${mode}_37101" --quotas '{"3":75,"4":125,"5":125,"6":175}' --count 56 "${extra[@]}" > "$mode-pilot.log" 2>&1
done
