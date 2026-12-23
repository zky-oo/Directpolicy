#!/usr/bin/env bash
set -euo pipefail
ulimit -c 0

root=$(cd -- "$(dirname -- "$0")" && pwd)
meta=/home/zky/RPL_eval_20261024/student_train_g1_20261119/metadata
previous=/var/tmp/g1_causal_cross_20261121/student_final.pt
python=/home/zky/miniconda3/envs/isaaclab/bin/python
steps=${G1_REFERENCE_STEPS:-6000}
midpoint=$((steps/2))
final="$root/run"
intermediate="$final/candidate_$midpoint"
export PYTHONPATH="$root/src:$root/train" G1_POLICY_RUNTIME="$root"
export PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1

exec 9>"$root/run.lock"
flock -n 9
exec 8>/var/tmp/g1_multiterrain_train_20261119/train.lock
flock -n 8
test -z "$(nvidia-smi --query-compute-apps=pid --format=csv,noheader)"
test "$(jq -r '.expected_episodes.train' "$meta/manifest.json")" = 5000
if ! test -s "$root/reference_pose.json"; then
    "$python" "$root/train/fit_reference_pose.py" "$meta/manifest.json" \
        "$root/upper_reference.h5" "$root/reference_pose.json"
fi

training=("$python" -u "$root/train/train_g1.py" --manifest "$meta/manifest.json"
          --normalizer "$meta/normalizer.json" --upper-reference "$root/upper_reference.h5"
          --run-dir "$final" --steps "$steps" --export-for-eval)
if ! test -f "$root/preflight.log" || ! grep -q 'preflight_pass' "$root/preflight.log"; then
    "${training[@]}" --init-ema "$previous" --preflight > "$root/preflight.log" 2>&1
fi
if ! test -s "$root/selection.json"; then
    if ! test -s "$intermediate/completed.json"; then
        start=(--init-ema "$previous")
        if test -s "$final/last.pt"; then start=(--resume "$final/last.pt"); fi
        "${training[@]}" --pause-at "$midpoint" "${start[@]}" >> "$root/training.log" 2>&1
    fi
    if ! test -s "$final/completed.json"; then
        "${training[@]}" --resume "$final/last.pt" >> "$root/training.log" 2>&1
    fi
    "$python" -u "$root/eval/select_reference.py" "$meta/manifest.json" "$intermediate" "$final" \
        --selection "$root/selection.json" >> "$root/development.log" 2>&1
fi
selected=$(jq -er .candidate "$root/selection.json")
if ! test -s "$selected/flat_50hz_fresh_result.json"; then
    "$python" -u "$root/eval/evaluate.py" --training-run "$selected" --fresh-control --flat-only >> "$root/evaluation.log" 2>&1
fi
