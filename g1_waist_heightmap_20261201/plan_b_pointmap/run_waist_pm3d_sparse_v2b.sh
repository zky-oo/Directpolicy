#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")"
cache=runtime/sparse_v2b_eval_warp
test ! -e "$cache"
cleanup() {
  local status=$?
  if [[ -d "$cache" && ! -L "$cache" ]]; then
    rm -r -- "$cache"
  fi
  printf 'PIPELINE_EXIT %s\n' "$status"
  df -B1 /var/tmp
}
trap cleanup EXIT
grep -q 'PREFLIGHT PASS' waist_pm3d_sparse_v2b_preflight.log
./stage3b_isolated.sh python -u fit_waist_pm3d_sparse_v2b.py > waist_pm3d_sparse_v2b_train.log 2>&1
echo TRAIN_COMPLETE
sha256sum weights_sparse_v2b/student_final.pt
./stage3b_isolated.sh python -u eval_waist_pm3d_sparse_v2b.py > waist_pm3d_sparse_v2b_eval.log 2>&1
grep 'EVAL_COMPLETE' waist_pm3d_sparse_v2b_eval.log
sha256sum waist_pm3d_sparse_v2b_phase1_eval.json
