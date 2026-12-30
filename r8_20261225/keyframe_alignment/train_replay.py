"""Verify on recorded training timestamps and sensor delivery times. CPU only.
Run from /data/g1_stairs_work, with prior.py and aligned.py next to this script.
"""
import argparse
import collections
import json
import multiprocessing as mp
from pathlib import Path
import sys
import types

import numpy as np

# Nothing in the selection depends on projected pixels or IMU, once a capture
# pose is given. Projector correctness is tested separately using real frames.
lm = types.ModuleType('local_heightmap')
lm.StanceFootOdometry = lambda dt: types.SimpleNamespace(reset=lambda: None)
pm = types.ModuleType('pointmap_3d')
pm.DEFAULT_CAMERA = None
pm.POINTMAP_SHAPE = (4, 54, 96)
pm.heading_rotation_np = None
pm.depth_to_pointmap_np = lambda *args, **kw: 0.0
sys.modules.update(local_heightmap=lm, pointmap_3d=pm)
import prior
import aligned


def check(args):
    p, lanes = args
    with np.load(p/'ticks.npz', allow_pickle=False) as t, np.load(p/'sensors.npz', allow_pickle=False) as s:
        poses = t['odom']
        expected = t['slot_time'] if 'slot_time' in t else t['slots']
        bank_ids = t['slots'] if 'slot_time' in t else None
        ages = t['age']
        valid = (t['valid_row'] if 'valid_row' in t else t['live']).astype(bool)
        valid &= (expected[:,:,0] >= 0)
        times = np.arange(len(poses))*.02
        scores = collections.Counter()
        first = []
        for j in range(poses.shape[1] if lanes == 0 else min(lanes, poses.shape[1])):
            if not valid[:, j].any():
                continue
            capture = s['depth_time_%d' % j]
            available = s['depth_available_time_%d' % j]
            read = np.searchsorted(available, times+1e-7, side='right') - 1
            path = poses[:, j]
            d = np.linalg.norm(np.diff(path[:, :2], axis=0), axis=1)
            distance = np.r_[0., np.cumsum(np.where(d > .001, d, 0.))]
            limit = np.flatnonzero(valid[:,j])[-1]+1
            query = np.flatnonzero(valid[:limit,j])
            ids = np.searchsorted(capture, expected[query,j]-1.e-7)
            if not np.allclose(capture[ids],expected[query,j],rtol=0,atol=1.e-8):
                raise ValueError('recorded time is not in depth bank')
            if bank_ids is not None:
                if not np.array_equal(bank_ids[query,j],ids):
                    raise ValueError('recorded DAgger index differs from depth bank')
                scores['integer_ids_checked'] += int(ids.size)
            if np.any(available[ids] > times[query,None]+1.e-7):
                raise ValueError('future depth frame selected')
            scores['lanes'] += 1
            scores['queries'] += len(query)
            scores['over_age'] += int((times[query]-expected[query,j,0] > 1.5+1e-7).sum())
            for name, module in [('old', prior), ('aligned', aligned)]:
                tracker = module.SparsePointMapTracker()
                selected = np.full((limit,4), -1.)
                last = -1
                for i, index in enumerate(read[:limit]):
                    if index > last:
                        t0 = float(capture[index])
                        k = int(round(t0 / .02))
                        if k>i or abs(t0-k*.02)>1e-6:
                            raise ValueError('noncausal timestamp')
                        tracker.add_depth(t0, None, None, None, (path[k], 0., distance[k], None, None))
                        last = index
                        if len(tracker.keyframes)>64:
                            raise ValueError('overflow')
                    if last!=-1:
                        selected[i] = tracker.selected[0]
                mismatch = np.abs(selected[query]-expected[query,j]) > 1e-8
                scores[name+'_queries_bad'] += int(mismatch.any(1).sum())
                scores[name+'_slots_bad'] += int(mismatch.sum())
                scores[name+'_latest_bad'] += int(mismatch[:,3].sum())
                actual_age = np.clip(times[query,None]-selected[query], 0., 1.5).astype(np.float32)
                scores[name+'_age_bad'] += int((np.abs(actual_age-ages[query,j]) > 1e-6).sum())
                if name=='aligned' and mismatch.any() and len(first)<2:
                    i = int(query[mismatch.any(1)][0])
                    first.append([j,i,expected[i,j].tolist(),selected[i].tolist()])
    return dict(path=str(p), scores=scores, first=first)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--lanes', type=int, default=0)
    ap.add_argument('--workers', type=int, default=3)
    ap.add_argument('--sample', action='store_true')
    args = ap.parse_args()
    todo = []
    for base in ['retrain/data','p1_dagger/data','p1_dagger/bc_native_supp']:
        root = Path('r8_20261225')/base/'train'
        runs = sorted(t.parent for t in root.glob('*/ticks.npz') if t.with_name('sensors.npz').exists())
        if not runs:
            raise FileNotFoundError(root)
        if args.sample:
            runs = list({p.name.split('-')[0]:p for p in runs}.values())
        todo += [(p, args.lanes) for p in runs]
    with mp.Pool(args.workers) as pool:
        for row in pool.imap(check, todo):
            print(json.dumps(row), flush=True)


if __name__ == '__main__':
    main()
