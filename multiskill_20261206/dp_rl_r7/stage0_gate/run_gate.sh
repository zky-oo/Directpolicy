#!/usr/bin/env bash
set -euo pipefail
CKPT="${1:?checkpoint path required}"
OUT="${2:?output dir required}"
base=/data/g1_stairs_work
export TMPDIR="$base/tmp" TEMP="$base/tmp" TMP="$base/tmp"
export TORCH_HOME="$base/cache/torch_home"
export WARP_CACHE_DIR="$base/cache/warp_0"
export XDG_CACHE_HOME="$base/cache/xdg_0"
export TORCH_EXTENSIONS_DIR="$base/cache/torch_extensions"
export CUDA_CACHE_PATH="$base/cache/xdg_0/cuda"
export TRITON_CACHE_DIR="$base/cache/triton_0"
mkdir -p "$TMPDIR" "$TORCH_HOME" "$WARP_CACHE_DIR" "$XDG_CACHE_HOME" "$TORCH_EXTENSIONS_DIR" "$CUDA_CACHE_PATH" "$TRITON_CACHE_DIR" "$OUT/logs" "$OUT/r36_d4"

EVAL=/data/g1_stairs_work/multiskill_20261206/scripts/eval_multiskill_dp.py
RUN=/data/g1_stairs_work/multiskill_20261206/scripts/run_3090_data.sh
PROBE=/data/g1_stairs_work/g1_waist_d455_20261201/flat_clean_81301/episode_000.h5

(
  CUDA_VISIBLE_DEVICES=0 $RUN python -u "$EVAL" --checkpoint "$CKPT" --output "$OUT/r36_d4"     --terrain none --suite-r36 --r36-shard 0/3 --delay-substeps 4 --cfg-mode off --cfg-scale 1.0     --noisy-depth --probe-h5 "$PROBE" > "$OUT/logs/gpu0_r36.log" 2>&1
  CUDA_VISIBLE_DEVICES=0 $RUN python -u "$EVAL" --worker --checkpoint "$CKPT" --output "$OUT/stairs_up_d4"     --terrain stairs_up --delay-substeps 4 --num-envs 16 --vx 0.50 --seed 20261206     --cfg-mode off --cfg-scale 1.0 --noisy-depth > "$OUT/logs/gpu0_sup.log" 2>&1
) &
P0=$!

(
  CUDA_VISIBLE_DEVICES=1 $RUN python -u "$EVAL" --checkpoint "$CKPT" --output "$OUT/r36_d4"     --terrain none --suite-r36 --r36-shard 1/3 --delay-substeps 4 --cfg-mode off --cfg-scale 1.0     --noisy-depth > "$OUT/logs/gpu1_r36.log" 2>&1
  CUDA_VISIBLE_DEVICES=1 $RUN python -u "$EVAL" --worker --checkpoint "$CKPT" --output "$OUT/low_platforms_d6"     --terrain low_platforms --delay-substeps 6 --num-envs 16 --vx 0.50 --seed 20261806     --cfg-mode off --cfg-scale 1.0 --noisy-depth > "$OUT/logs/gpu1_lp6.log" 2>&1
) &
P1=$!

(
  CUDA_VISIBLE_DEVICES=2 $RUN python -u "$EVAL" --checkpoint "$CKPT" --output "$OUT/r36_d4"     --terrain none --suite-r36 --r36-shard 2/3 --delay-substeps 4 --cfg-mode off --cfg-scale 1.0     --noisy-depth > "$OUT/logs/gpu2_r36.log" 2>&1
  CUDA_VISIBLE_DEVICES=2 $RUN python -u "$EVAL" --worker --checkpoint "$CKPT" --output "$OUT/stepping_stones_columns_d4"     --terrain stepping_stones_columns --delay-substeps 4 --num-envs 16 --vx 0.45 --seed 20261506     --cfg-mode off --cfg-scale 1.0 --noisy-depth > "$OUT/logs/gpu2_st4.log" 2>&1
) &
P2=$!

wait $P0 $P1 $P2

python3 - "$OUT" <<'PY'
import json, math, sys
from pathlib import Path

out = Path(sys.argv[1])
summary = {}
probe_src = json.loads((out / 'r36_d4' / 'eval_summary.json').read_text())
summary['standing_probe'] = probe_src['standing_probe']

parts = []
for idx, rseed in enumerate(range(501, 513)):
    tag = f'b{idx:02d}_s{rseed}'
    res = json.loads((out / 'r36_d4' / f'suite_r36_{tag}_d4' / 'result.json').read_text())
    res['tag'] = tag
    parts.append(res)
all_rows = [r for p in parts for r in p['rows']]
summary['suite_r36_d4'] = dict(
    terrain='suite_r36',
    delay_ms=20,
    episodes=len(all_rows),
    survived=sum(int(bool(r['survived'])) for r in all_rows),
    passed=sum(int(bool(r['passed'])) for r in all_rows),
    vx_rmse=round(math.sqrt(sum(p['vx_rmse'] ** 2 for p in parts) / len(parts)), 4),
    max_excess_deg=max(r['excess_deg'] for r in all_rows),
    knee_max_dq=max(r['knee_max_dq'] for r in all_rows),
)
for name in ('stairs_up_d4', 'low_platforms_d6', 'stepping_stones_columns_d4'):
    summary[name] = json.loads((out / name / 'result.json').read_text())

gates = dict(
    standing_probe=bool(summary['standing_probe'].get('passed')),
    suite_r36_pass=(summary['suite_r36_d4']['passed'] == 36),
    suite_r36_rmse=(summary['suite_r36_d4']['vx_rmse'] <= 0.085),
    stairs_up_d4=(summary['stairs_up_d4']['passed'] == 16),
    low_platforms_d6=(summary['low_platforms_d6']['passed'] >= 11),
    stones_d4=(summary['stepping_stones_columns_d4']['passed'] >= 10),
)
summary['gates'] = gates
summary['all_passed'] = all(gates.values())
(out / 'gate_summary.json').write_text(json.dumps(summary, indent=2) + '\n')
print(json.dumps({k: v for k, v in summary.items() if k != 'standing_probe'}), flush=True)
print('STAGE0_GATE_ALL_PASSED=', summary['all_passed'], flush=True)
PY
