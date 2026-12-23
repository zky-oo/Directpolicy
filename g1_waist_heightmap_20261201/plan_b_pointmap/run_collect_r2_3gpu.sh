#!/usr/bin/env bash
set -euo pipefail
cd /data/g1_stairs_work/g1_waist_heightmap_20261201/plan_b_pointmap
export TMPDIR=/data/g1_stairs_work/tmp
mkdir -p "$TMPDIR"
CUDA_VISIBLE_DEVICES=0 ./run_3090.sh python -u - <<'PY'
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import json
import os
import statistics
import shutil
import subprocess
import time

import h5py
import numpy as np

root = Path.cwd()
out = root / 'pm3d_dagger_r2'
logs = out / 'logs'
groups = [(0, 'r1527', 0.45, list(range(93001, 93007)), 20),
          (1, 'r1527', 0.50, list(range(93101, 93107)), 20),
          (2, 'far', 0.50, list(range(93201, 93205)), 12),
          (2, 'std', 0.45, list(range(93301, 93304)), 8)]

def disk_guard():
    for path, limit in (('/data/g1_stairs_work', 10.), ('/', 3.4)):
        free = shutil.disk_usage(path).free / 2**30
        if free < limit:
            raise RuntimeError('{} only {:.3f} GiB free'.format(path, free))

def load(p):
    return json.loads(p.read_text())

def batch(group, index):
    disk_guard()
    gpu, cohort, vx, seeds, _ = group
    seed = seeds[index]
    directory = out / '{}_{}'.format(cohort, seed)
    receipt = directory / 'recording_summary.json'
    if not receipt.exists():
        # All values fixed before inspection of pilot outcomes.
        offset = (index + gpu) % 4
        args = ['./run_3090.sh', 'python', '-u', 'collect_pm3d_sparse_dagger_r2.py', cohort, str(seed),
                '--vx', str(vx), '--seconds', {(0,'r1527'):'15.0', (1,'r1527'):'14.0', (2,'far'):'14.0', (2,'std'):'13.0'}[gpu,cohort],
                '--levels', '4,5,6,7,5,4,7,6', '--det-z0', '--cfg-scale', '1.2',
                '--goal-distance', '2.5' if cohort == 'std' else '8.0',
                '--lead-in', str((2.0, 2.1, 1.95, 2.15)[offset]),
                '--delay-substeps', str(4 + (index + gpu) % 2),
                '--static', str((1.0, 1.06, 0.92, 1.12)[offset]),
                '--dynamic', str((0.82, 0.88, 0.76, 0.92)[offset])]
        print('START', gpu, cohort, seed, flush=True)
        with (logs / '{}.log'.format(seed)).open('a') as log:
            subprocess.run(args, env=dict(os.environ, CUDA_VISIBLE_DEVICES=str(gpu)), stdout=log,
                           stderr=subprocess.STDOUT, check=True)
    rec = load(receipt)
    assert len(rec['audits']) == rec['episodes'] == 8
    assert rec['qualified'] == sum(a['kept'] for a in rec['audits']) == len(rec['files'])
    print('DONE', gpu, cohort, seed, rec['qualified'], '/8', flush=True)
    return rec

def merge(pilot):
    disk_guard()
    audits, episodes = [], []
    for p in sorted(out.glob('*_*/recording_summary.json')):
        rec = load(p)
        audits.extend(rec['audits'])
        for receipt in rec['files']:
            path = Path(receipt['path'])
            with h5py.File(path, 'r') as h:
                assert h.attrs['capture_recipe'] == 'waist_pm3d_sparse_dagger_r2'
                assert h.attrs['det_z0'] and h.attrs['zero_denoise_calls'] == h.attrs['replans'] > 0
                assert h.attrs['teacher_one_step_ratio'] == 1. and h.attrs['one_step_per_stair_ratio'] >= 0.90
                dz = h['post_root_pos'][:, 2] - h['root_pos'][0, 2]
                assert receipt['dz_m'] == h.attrs['dz_m'] == float(dz[-1])
                assert receipt['peak_dz_m'] == h.attrs['peak_dz_m'] == float(dz.max())
                assert dz[-1] >= (1.35 if h.attrs['source_group'] == 'pm3d_dagger_r1527' else 1.15)
                assert h['train_window_valid'][:].sum() >= 60 and h['dagger_handoff_valid'][:].sum() >= 15
                eid = h.attrs['env_id']
                for gain, bounds in [('kp', (.95, 1.04)), ('kd', (.95, 1.06))]:
                    scale = np.array(json.loads(h.attrs[gain+'_scale_legs']))
                    assert ((scale >= bounds[0]) & (scale <= bounds[1])).all()
                    if eid % 2 == 0:
                        assert (scale == 1.).all()
                if h.attrs['source_group'] != 'pm3d_dagger_std':
                    assert h.attrs['swing_riser_scuff_count'] <= 2 and h.attrs['stance_tread_edge_violation_rate'] <= .25
                tmask = (h['student_executed'][:] == 0) & h['valid'][:].astype(bool)
                diff = np.abs(h['action'][:][tmask,:12] - h['joint_pos'][:][tmask,:12])
                assert np.isclose(diff.mean(), receipt['teacher_mean_leg_diff'])
                assert np.isclose(diff[:,[3,9]].mean(), receipt['teacher_knee_diff'])
            episodes.append(dict(receipt, path=str(path.relative_to(root))))
    by_group = Counter(e['source_group'] for e in episodes)
    mean = lambda key: statistics.mean(e[key] for e in episodes) if episodes else None
    knee = mean('teacher_knee_diff')
    gates = dict(pilot=pilot['passed'], minimum=len(episodes)>=36,
                 minimum_r1527=by_group['pm3d_dagger_r1527']>=24, knee=knee is not None and knee<=.215)
    summary = dict(capture_recipe='waist_pm3d_sparse_dagger_r2', pilot=pilot, attempted=len(audits),
                   accepted=len(episodes), by_group=by_group, teacher_knee_diff_mean=knee,
                   teacher_mean_leg_diff_mean=mean('teacher_mean_leg_diff'),
                   rejection_counts=Counter(k for a in audits for k in a['rejected_by']),
                   gates=gates, training_eligible=all(gates.values()), episodes=episodes, audits=audits,
                   data_free_gib=shutil.disk_usage('/data/g1_stairs_work').free/2**30,
                   root_free_gib=shutil.disk_usage('/').free/2**30)
    p = out/'summary.json'
    tmp = p.with_suffix('.pending')
    tmp.write_text(json.dumps(summary, indent=2, allow_nan=False)+'\n')
    tmp.replace(p)
    print('COLLECTION_RESULT', json.dumps({k:v for k,v in summary.items() if k not in ('episodes','audits')}))
    return summary

disk_guard()
logs.mkdir(parents=True, exist_ok=True)
with ThreadPoolExecutor(3) as pool:
    # Predeclare the pilot. GPU 2 starts only after the two r1527 batches pass.
    futures = [pool.submit(batch, group, 0) for group in groups[:2]]
    counts = [future.result()['qualified'] for future in futures] + [0, 0]
    indices = [1, 1, 0, 0]
    kept = sum(counts)
    pilot = dict(seeds=[groups[g][3][0] for g in (0, 1)], attempted=16, accepted=kept,
                 rate=kept/16, passed=kept/16 >= .20)
    (out/'pilot.json').write_text(json.dumps(pilot, indent=2)+'\n')
    print('PILOT', json.dumps(pilot), flush=True)
    if pilot['passed']:
        while True:
            total = sum(counts)
            if total >= 48 and sum(counts[:2]) >= 24 and all(indices):
                break
            pending = []
            busy = set()
            # Progress each cohort toward its existing target and cover both GPU 2 cohorts.
            order = sorted(range(4), key=lambda g: (indices[g] > 0, counts[g]/groups[g][4], g))
            for g in order:
                gpu = groups[g][0]
                if gpu in busy or indices[g] >= len(groups[g][3]):
                    continue
                if total + 8*(len(pending)+1) > 60:
                    continue
                if g >= 2 and 60-total-8*(len(pending)+1) < max(0,24-sum(counts[:2])):
                    continue
                pending.append((g, pool.submit(batch, groups[g], indices[g])))
                busy.add(gpu)
                indices[g] += 1
            if not pending:
                break
            for g, future in pending:
                counts[g] += future.result()['qualified']
result = merge(pilot)
raise SystemExit(0 if result['training_eligible'] else 2)
PY
