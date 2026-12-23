#!/usr/bin/env bash
set -euo pipefail
base=/data/g1_stairs_work
export TMPDIR="$base/tmp" TEMP="$base/tmp" TMP="$base/tmp"
export TORCH_HOME="$base/cache/torch_home"
export WARP_CACHE_DIR="$base/cache/warp_0"
export XDG_CACHE_HOME="$base/cache/xdg_0"
export TORCH_EXTENSIONS_DIR="$base/cache/torch_extensions"
export CUDA_CACHE_PATH="$base/cache/xdg_0/cuda"
export TRITON_CACHE_DIR="$base/cache/triton_0"
mkdir -p "$TMPDIR" "$TORCH_HOME" "$WARP_CACHE_DIR" "$XDG_CACHE_HOME" "$TORCH_EXTENSIONS_DIR" "$CUDA_CACHE_PATH" "$TRITON_CACHE_DIR"

CKPT=/data/g1_stairs_work/multiskill_20261206/dp_rl_r7/soups/soup_s0_40_it150_30_it175_30.pt
OUT=/data/g1_stairs_work/multiskill_20261206/evals/rl_r7_soup40_fuse
EVAL=/data/g1_stairs_work/multiskill_20261206/scripts/eval_multiskill_dp.py
RUN=/data/g1_stairs_work/multiskill_20261206/scripts/run_3090_data.sh
PROBE=/data/g1_stairs_work/g1_waist_d455_20261201/flat_clean_81301/episode_000.h5
mkdir -p "$OUT/logs"

# GPU 0: g0 (stairs_up,stairs_down,slopes) d4/d6/d8 + probe on g0_d4 + r36 shard 0/3 d4/d6
(
  CUDA_VISIBLE_DEVICES=0 $RUN python -u "$EVAL" --checkpoint "$CKPT" --output "$OUT/g0_d4"     --terrain stairs_up,stairs_down,slopes --delay-substeps 4 --num-envs 16 --seed 20261206     --cfg-mode off --cfg-scale 1.0 --noisy-depth --probe-h5 "$PROBE" > "$OUT/logs/g0_d4.log" 2>&1
  for d in 6 8; do
    CUDA_VISIBLE_DEVICES=0 $RUN python -u "$EVAL" --checkpoint "$CKPT" --output "$OUT/g0_d${d}"       --terrain stairs_up,stairs_down,slopes --delay-substeps $d --num-envs 16 --seed 20261206       --cfg-mode off --cfg-scale 1.0 --noisy-depth > "$OUT/logs/g0_d${d}.log" 2>&1
  done
  CUDA_VISIBLE_DEVICES=0 $RUN python -u "$EVAL" --checkpoint "$CKPT" --output "$OUT/r36_d4"     --terrain none --suite-r36 --r36-shard 0/3 --delay-substeps 4 --cfg-mode off --cfg-scale 1.0     --noisy-depth > "$OUT/logs/r36_d4_s0.log" 2>&1
  CUDA_VISIBLE_DEVICES=0 $RUN python -u "$EVAL" --checkpoint "$CKPT" --output "$OUT/r36_d6"     --terrain none --suite-r36 --r36-shard 0/3 --delay-substeps 6 --cfg-mode off --cfg-scale 1.0     --noisy-depth > "$OUT/logs/r36_d6_s0.log" 2>&1
) &
P0=$!

# GPU 1: g1 (stepping_stones_columns,gap,low_platforms_single) d4/d6/d8 + r36 shard 1/3 d4/d6
(
  for d in 4 6 8; do
    CUDA_VISIBLE_DEVICES=1 $RUN python -u "$EVAL" --checkpoint "$CKPT" --output "$OUT/g1_d${d}"       --terrain stepping_stones_columns,gap,low_platforms_single --delay-substeps $d --num-envs 16 --seed 20261506       --cfg-mode off --cfg-scale 1.0 --noisy-depth > "$OUT/logs/g1_d${d}.log" 2>&1
  done
  CUDA_VISIBLE_DEVICES=1 $RUN python -u "$EVAL" --checkpoint "$CKPT" --output "$OUT/r36_d4"     --terrain none --suite-r36 --r36-shard 1/3 --delay-substeps 4 --cfg-mode off --cfg-scale 1.0     --noisy-depth > "$OUT/logs/r36_d4_s1.log" 2>&1
  CUDA_VISIBLE_DEVICES=1 $RUN python -u "$EVAL" --checkpoint "$CKPT" --output "$OUT/r36_d6"     --terrain none --suite-r36 --r36-shard 1/3 --delay-substeps 6 --cfg-mode off --cfg-scale 1.0     --noisy-depth > "$OUT/logs/r36_d6_s1.log" 2>&1
) &
P1=$!

# GPU 2: g2 (low_platforms,flat) d4/d6/d8 + r36 shard 2/3 d4/d6
(
  for d in 4 6 8; do
    CUDA_VISIBLE_DEVICES=2 $RUN python -u "$EVAL" --checkpoint "$CKPT" --output "$OUT/g2_d${d}"       --terrain low_platforms,flat --delay-substeps $d --num-envs 16 --seed 20261806       --cfg-mode off --cfg-scale 1.0 --noisy-depth > "$OUT/logs/g2_d${d}.log" 2>&1
  done
  CUDA_VISIBLE_DEVICES=2 $RUN python -u "$EVAL" --checkpoint "$CKPT" --output "$OUT/r36_d4"     --terrain none --suite-r36 --r36-shard 2/3 --delay-substeps 4 --cfg-mode off --cfg-scale 1.0     --noisy-depth > "$OUT/logs/r36_d4_s2.log" 2>&1
  CUDA_VISIBLE_DEVICES=2 $RUN python -u "$EVAL" --checkpoint "$CKPT" --output "$OUT/r36_d6"     --terrain none --suite-r36 --r36-shard 2/3 --delay-substeps 6 --cfg-mode off --cfg-scale 1.0     --noisy-depth > "$OUT/logs/r36_d6_s2.log" 2>&1
) &
P2=$!

wait $P0 $P1 $P2

python3 - <<'PY'
import json, math
from pathlib import Path

out = Path('/data/g1_stairs_work/multiskill_20261206/evals/rl_r7_soup40_fuse')
summary = {}
for grp in ('g0', 'g1', 'g2'):
    for d in (4, 6, 8):
        p = out / f'{grp}_d{d}' / 'eval_summary.json'
        assert p.is_file(), f'missing {p}'
        for k, v in json.loads(p.read_text()).items():
            if k != 'standing_probe':
                summary[k] = v

probe_src = json.loads((out / 'g0_d4' / 'eval_summary.json').read_text())
assert 'standing_probe' in probe_src, 'missing standing_probe in g0_d4'
summary['standing_probe'] = probe_src['standing_probe']

for d_sub in (4, 6):
    rdir = out / f'r36_d{d_sub}'
    parts = []
    for idx, rseed in enumerate(range(501, 513)):
        tag = f'b{idx:02d}_s{rseed}'
        rf = rdir / f'suite_r36_{tag}_d{d_sub}' / 'result.json'
        if rf.is_file():
            res = json.loads(rf.read_text())
            res['tag'] = tag
            parts.append(res)
    assert len(parts) == 12, f'Expected 12 r36 batches for d{d_sub}, got {len(parts)}'
    all_rows = [r for p in parts for r in p['rows']]
    total_eps = len(all_rows)
    summary[f'suite_r36_d{d_sub}'] = dict(
        terrain='suite_r36',
        delay_ms=d_sub * 5,
        episodes=total_eps,
        survived=sum(r['survived'] for r in all_rows),
        passed=sum(r['passed'] for r in all_rows),
        pass_rate=round(sum(r['passed'] for r in all_rows) / total_eps, 4),
        vx_rmse=round(math.sqrt(sum(p['vx_rmse'] ** 2 for p in parts) / len(parts)), 4),
        max_excess_deg=max(r['excess_deg'] for r in all_rows),
        knee_max_dq=max(r['knee_max_dq'] for r in all_rows),
        batches={p['tag']: {k: v for k, v in p.items() if k != 'rows'} for p in parts},
        rows=all_rows,
    )

(out / 'eval_summary.json').write_text(json.dumps(summary, indent=2) + '\n')
print('EVAL_R7_SOUP40_FUSE_DONE keys=', len(summary))
assert len(summary) == 27, f'Expected 27 keys, got {len(summary)}'
PY
