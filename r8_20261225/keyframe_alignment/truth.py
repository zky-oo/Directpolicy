"""Relative pose error of real R8 training observations in simulator truth.
Uses one heading frame per query (no global registration or post hoc fit).
"""
import json
from pathlib import Path
import numpy as np


def heading(dp, angle):
    c, s = np.cos(angle[:,None]), np.sin(angle[:,None])
    x, y, z = np.moveaxis(dp, 2, 0)
    return np.stack((c*x+s*y, -s*x+c*y, z), axis=-1)


def extract(t, terrain):
    poses = t['odom']
    root = t['root'].astype(float)
    slots = t['slot_time'] if 'slot_time' in t else t['slots']
    live = (t['valid_row'] if 'valid_row' in t else t['live']).astype(bool)
    if 'student_executed' in t:
        student = t['student_executed'].astype(bool)
        live &= (student[:,None] if student.ndim == 1 else student)
    tick = np.arange(len(root))
    active = live & (t['cmd'][:,:,0] > .35) & (tick[:,None] > 80) & (slots[:,:,0] >= 0)
    if terrain in ('straight', 'turn', 'stairs_up'):
        dz = root[np.minimum(tick+20,len(root)-1),:,2]-root[np.maximum(tick-20,0),:,2]
        active &= ((dz if terrain == 'stairs_up' else -dz)>.08)
    i, j = np.where(active)
    k = np.rint(slots[i,j,:]/.02).astype(int)
    assert (k >= 0).all() and (k<=i[:,None]).all()
    x,y,z,w = root[i,j,3:7].T
    yaw = np.arctan2(2*(x*y+z*w), 1-2*(y*y+z*z))
    estimate = t['estimate'][i,j]
    rel = heading(poses[k,j[:,None]]-poses[i,j,None], estimate)
    truth = heading(root[k,j[:,None],:3]-root[i,j,None,:3], yaw)
    return 100*(rel-truth), (i[:,None]-k)*.02, len(np.unique(j))


def summary(a):
    return dict(median=np.round(np.median(a,0),4).tolist(), p95=np.round(np.percentile(a,95,axis=0),4).tolist(),
                maximum=np.round(np.max(a,0),4).tolist(), within_1cm_pct=(100*(a<=1).mean(0)).round(3).tolist())


def main():
    out = {}
    for source in ['retrain/data', 'p1_dagger/data', 'p1_dagger/bc_native_supp']:
        root = Path('r8_20261225')/source/'train'
        for terrain in ('straight','turn','stairs_up','low_platforms','stepping_stones_columns','flat'):
            paths = sorted(root.glob(terrain+'-*/ticks.npz'))
            rows = []
            for file in paths:
                with np.load(file, allow_pickle=False) as t:
                    rows.append(extract(t, terrain))
            if not rows or not sum(r[2] for r in rows):
                continue
            err = np.concatenate([r[0] for r in rows])
            age = np.concatenate([r[1] for r in rows])
            L = np.linalg.norm(err, axis=-1)
            out[source+'/'+terrain] = dict(files=len(paths), lanes=sum(r[2] for r in rows), n=len(L),
                xyz_cm=summary(L), z_cm=summary(abs(err[:,:,2])), xy_cm=summary(np.linalg.norm(err[:,:,:2],axis=-1)),
                forward_cm=summary(abs(err[:,:,0])), lateral_cm=summary(abs(err[:,:,1])),
                all_history_if_z_exact_pct=round(100*(np.linalg.norm(err[:,:3,:2],axis=-1)<=1).all(1).mean(),3),
                all_history_if_xz_exact_pct=round(100*(abs(err[:,:3,1])<=1).all(1).mean(),3),
                age_med_s=np.median(age,0).round(4).tolist(), all_history_within_1cm_pct=round(100*(L[:,:3]<=1).all(1).mean(),3))
    print(json.dumps(out, indent=2))


if __name__ == '__main__':
    main()
