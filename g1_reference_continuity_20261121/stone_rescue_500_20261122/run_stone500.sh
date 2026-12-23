#!/usr/bin/env bash
set -euo pipefail
ulimit -c 0
round=$(cd -- "$(dirname -- "$0")" && pwd)
cd "$round"
r=$(dirname -- "$round")
py=/home/zky/miniconda3/envs/isaaclab/bin/python
meta=/home/zky/RPL_eval_20261024/student_train_g1_20261119/metadata
export G1_POLICY_RUNTIME="$r" PYTHONUTF8=1 PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1

while ! test -s pilot.exit; do sleep 10; done
test "$(cat pilot.exit)" = 0
exec 8>/var/tmp/g1_multiterrain_train_20261119/train.lock
flock -w 60 8
test -z "$(nvidia-smi --query-compute-apps=pid --format=csv,noheader)"
if ! test -s correction_manifest.json; then
    "$py" -u "$round/drive_stone_rescue.py" --envs 64 >> collection.log 2>&1
fi
test "$(jq -er '.episodes|length' correction_manifest.json)" = 500
echo 0 > collection.exit
training=("$py" -u "$round/train_g1.py" --manifest "$meta/manifest.json" --normalizer "$meta/normalizer.json"
          --upper-reference "$r/upper_reference.h5" --stop-corrections "$r/stop_round/data/correction_manifest.json"
          --stair-corrections "$r/stair_round/collection/correction_manifest.json"
          --stone-corrections "$round/correction_manifest.json" --run-dir "$round/weights" --steps 2500 --export-for-eval)
export PYTHONPATH="$r/src:$r/stair_round/train"
init="$r/stair_round/weights/student_final.pt"
if ! test -s weights/completed.json; then
    if ! grep -q preflight_pass preflight.log 2>/dev/null; then
        "${training[@]}" --init-ema "$init" --preflight > preflight.log 2>&1
    fi
    start=(--init-ema "$init")
    if test -s weights/last.pt; then start=(--resume "$round/weights/last.pt"); fi
    "${training[@]}" "${start[@]}" >> training.log 2>&1
fi
echo 0 > train.exit

mkdir -p eval
"$py" - "$r/eval/evaluate.py" "$round/eval/evaluate.py" <<'PY'
from pathlib import Path
import sys
src, dest = map(Path,sys.argv[1:])
source=src.read_text()
edits=(
    ("default=9.)","default=7.75)"),
    ("< 9 * 2**30","< 7.75 * 2**30"),
    ("matched_terrain_only=False, stairs_only=False):","matched_terrain_only=False, stairs_only=False, stones_only=False):"),
    ("not (matched_terrain_only or stairs_only)","not (matched_terrain_only or stairs_only or stones_only)"),
    ("    elif flat_fresh or flat_only:\n", """    elif stones_only:
        chosen = [i for i in chosen if plan['cases'][i]['mode']=='matched'
                  and plan['cases'][i]['rows'][0]['terrain']=='stepping_stones_columns']
        expected = 40
    elif flat_fresh or flat_only:
"""),
    ("    elif flat_four_frame:\n        prefix", "    elif stones_only:\n        prefix = 'matched_stones_50hz_'\n    elif flat_four_frame:\n        prefix"),
    ("    parser.add_argument('--fresh-probe',","    parser.add_argument('--stones-only', action='store_true')\n    parser.add_argument('--fresh-probe',"),
    ("    if ((args.matched_terrain_only or args.stairs_only)","    if args.stones_only and (training_run == TRAIN or not args.fresh_control or args.flat_only\n"
       "                            or args.stairs_only or args.matched_terrain_only or args.fresh_probe):\n"
       "        parser.error('--stones-only requires the standard fresh 50 Hz checkpoint')\n"
       "    if ((args.matched_terrain_only or args.stairs_only)"),
    ("args.matched_terrain_only, args.stairs_only)", "args.matched_terrain_only, args.stairs_only, args.stones_only)"),
)
for old,new in edits:
    assert source.count(old)==1,old
    source=source.replace(old,new)
compile(source,str(dest),'exec')
dest.write_text(source)
PY
for f in g1_noise.py result.json other_terrains_result.json; do
    if ! test -e "eval/$f"; then ln -s "$r/eval/$f" "eval/$f"; fi
done
if ! test -s weights/matched_stones_50hz_result.json; then
    "$py" -u "$round/eval/evaluate.py" --training-run "$round/weights" --fresh-control --stones-only >> stones_eval.log 2>&1
fi
if ! test -s weights/matched_stairs_50hz_result.json; then
    "$py" -u "$round/eval/evaluate.py" --training-run "$round/weights" --fresh-control --stairs-only >> stairs_eval.log 2>&1
fi
echo 0 > eval.exit
