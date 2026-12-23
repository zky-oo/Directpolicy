#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")"
trap 'status=$?; printf "PIPELINE_EXIT %s\n" "$status"; df -k /var/tmp' EXIT
summary=teacher_1step27/summary.json
for seed in 912707 912714 912722 912700 912701 912702 912703 912704 912705 912706 912708 912709 912710 912711 912712 912713 912715 912716 912717 912718 912719 912720 912721 912723; do
  accepted=$(python3 -c 'import json, sys; print(json.load(open(sys.argv[1]))["accepted"])' "$summary")
  if (( accepted >= 16 )); then
    break
  fi
  if [[ -d "teacher_1step27/seed_$seed" ]]; then
    continue
  fi
  free_kib=$(df -Pk /var/tmp | awk 'NR == 2 {print $4}')
  if (( free_kib < 7215514 )); then
    echo 'Collection stopped to preserve the 6.85 GiB training start gate plus 32 MiB for the next batch.'
    break
  fi
  echo "COLLECTION_SEED $seed"
  ./stage3b_isolated.sh python -u collect_teacher_1step27.py "$seed" >> teacher_1step27_collect.log 2>&1
done
python3 - "$summary" <<'PY'
import json, shutil, sys
summary = json.load(open(sys.argv[1]))
assert 16 <= summary["accepted"] <= 24, summary["accepted"]
free_gib = shutil.disk_usage("/var/tmp").free / 2**30
assert free_gib >= 6.85, free_gib
print("COLLECTION_COMPLETE", summary["accepted"], "free GiB", free_gib)
PY
./stage3b_isolated.sh python -u fit_waist_pm3d_sparse_v2.py --preflight > waist_pm3d_sparse_v2_preflight.log 2>&1
grep 'PREFLIGHT PASS' waist_pm3d_sparse_v2_preflight.log
./stage3b_isolated.sh python -u fit_waist_pm3d_sparse_v2.py > waist_pm3d_sparse_v2_train.log 2>&1
echo TRAIN_COMPLETE
eval_cache=runtime/sparse_v2_eval_warp
test ! -e "$eval_cache"
cleanup_eval() {
  if [[ -d "$eval_cache" && ! -L "$eval_cache" ]]; then
    rm -r -- "$eval_cache"
  fi
}
trap 'status=$?; cleanup_eval; printf "EVAL_EXIT %s\n" "$status"; df -k /var/tmp' EXIT
./stage3b_isolated.sh python -u eval_waist_pm3d_sparse_v2.py > waist_pm3d_sparse_v2_eval.log 2>&1
grep 'EVAL_COMPLETE' waist_pm3d_sparse_v2_eval.log
cleanup_eval
python3 compare_waist_pm3d_sparse_v2.py > waist_pm3d_sparse_v2_comparison.md
sha256sum waist_pm3d_sparse_v2_phase1_eval.json
echo PIPELINE_COMPLETE
