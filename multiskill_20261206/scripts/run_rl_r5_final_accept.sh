#!/usr/bin/env bash
set -euo pipefail

PY="/data/g1_stairs_work/multiskill_20261206/scripts/run_3090_data.sh python"
EV="/data/g1_stairs_work/multiskill_20261206/scripts/eval_multiskill_dp.py"
CKPT="/data/g1_stairs_work/multiskill_20261206/dp_rl_r5/accepted_student.pt"
PROBE="/data/g1_stairs_work/g1_waist_d455_20261201/flat_clean_81301/episode_000.h5"
OUT="/data/g1_stairs_work/multiskill_20261206/evals/rl_r5_accepted"

(
  CUDA_VISIBLE_DEVICES=0 ${PY} "${EV}" --checkpoint "${CKPT}" --output "${OUT}/g0_d4" --terrain stairs_up,stairs_down,slopes --delay-substeps 4 --cfg-mode off --cfg-scale 1.0 --probe-h5 "${PROBE}"
  CUDA_VISIBLE_DEVICES=0 ${PY} "${EV}" --checkpoint "${CKPT}" --output "${OUT}/g0_d6" --terrain stairs_up,stairs_down,slopes --delay-substeps 6 --cfg-mode off --cfg-scale 1.0
  CUDA_VISIBLE_DEVICES=0 ${PY} "${EV}" --checkpoint "${CKPT}" --output "${OUT}/g0_d8" --terrain stairs_up,stairs_down,slopes --delay-substeps 8 --cfg-mode off --cfg-scale 1.0
  CUDA_VISIBLE_DEVICES=0 ${PY} "${EV}" --checkpoint "${CKPT}" --output "${OUT}/g2_d4" --terrain low_platforms_single,low_platforms --delay-substeps 4 --cfg-mode off --cfg-scale 1.0
  CUDA_VISIBLE_DEVICES=0 ${PY} "${EV}" --checkpoint "${CKPT}" --output "${OUT}/g2_d6" --terrain low_platforms_single,low_platforms --delay-substeps 6 --cfg-mode off --cfg-scale 1.0
  CUDA_VISIBLE_DEVICES=0 ${PY} "${EV}" --checkpoint "${CKPT}" --output "${OUT}/r36_d6" --terrain none --delay-substeps 6 --cfg-mode off --cfg-scale 1.0 --suite-r36 --r36-shard 0/2
) > "${OUT}/logs/gpu0.log" 2>&1 &
P0=$!

(
  CUDA_VISIBLE_DEVICES=1 ${PY} "${EV}" --checkpoint "${CKPT}" --output "${OUT}/g1_d4" --terrain stepping_stones_columns,gap,flat --delay-substeps 4 --cfg-mode off --cfg-scale 1.0
  CUDA_VISIBLE_DEVICES=1 ${PY} "${EV}" --checkpoint "${CKPT}" --output "${OUT}/g1_d6" --terrain stepping_stones_columns,gap,flat --delay-substeps 6 --cfg-mode off --cfg-scale 1.0
  CUDA_VISIBLE_DEVICES=1 ${PY} "${EV}" --checkpoint "${CKPT}" --output "${OUT}/g1_d8" --terrain stepping_stones_columns,gap,flat --delay-substeps 8 --cfg-mode off --cfg-scale 1.0
  CUDA_VISIBLE_DEVICES=1 ${PY} "${EV}" --checkpoint "${CKPT}" --output "${OUT}/g2_d8" --terrain low_platforms_single,low_platforms --delay-substeps 8 --cfg-mode off --cfg-scale 1.0
  CUDA_VISIBLE_DEVICES=1 ${PY} "${EV}" --checkpoint "${CKPT}" --output "${OUT}/r36_d6" --terrain none --delay-substeps 6 --cfg-mode off --cfg-scale 1.0 --suite-r36 --r36-shard 1/2
) > "${OUT}/logs/gpu1.log" 2>&1 &
P1=$!

wait "${P0}" "${P1}"

python3 - <<'PYEOF'
import json, pathlib
out = pathlib.Path('/data/g1_stairs_work/multiskill_20261206/evals/rl_r5_accepted')
r36_d4 = json.loads(pathlib.Path('/data/g1_stairs_work/multiskill_20261206/evals/rl_r5_screen/iter050_r36_d4/eval_summary.json').read_text())

summary = {}
g0_d4 = json.loads((out / 'g0_d4/eval_summary.json').read_text())
summary['standing_probe'] = g0_d4['standing_probe']

for delay in (4, 6, 8):
    for g in ('g0', 'g1', 'g2'):
        gd = json.loads((out / f'{g}_d{delay}/eval_summary.json').read_text())
        for k, v in gd.items():
            if k != 'standing_probe':
                summary[k] = v

summary['suite_r36_d4'] = r36_d4['suite_r36_d4']

d6 = out / 'r36_d6'
rows = []
vx_rmses = []
for idx, rseed in enumerate(range(501, 513)):
    r = json.loads((d6 / f'suite_r36_b{idx:02d}_s{rseed}_d6/result.json').read_text())
    rows.extend(r['rows'])
    vx_rmses.append(r['vx_rmse'])
passed = sum(int(bool(x['passed'])) for x in rows)
survived = sum(int(bool(x['survived'])) for x in rows)
summary['suite_r36_d6'] = {
    'terrain': 'suite_r36',
    'delay_ms': 30,
    'episodes': len(rows),
    'survived': survived,
    'passed': passed,
    'pass_rate': round(passed / max(1, len(rows)), 4),
    'vx_rmse': round(sum(vx_rmses) / max(1, len(vx_rmses)), 4),
    'max_excess_deg': round(max(x['excess_deg'] for x in rows), 2),
    'knee_max_dq': round(max(x['knee_max_dq'] for x in rows), 2),
    'rows': rows,
}
(out / 'eval_summary.json').write_text(json.dumps(summary, indent=2))
print('RL_R5_ACCEPT_DONE keys=', len(summary), flush=True)
PYEOF
