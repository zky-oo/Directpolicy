"""Rebuild the selection distance via actual device code, not saved odometry.
Use saved foot positions (FP64 in BC, mostly FP32 DAgger). Deliberately feed
unrelated zero external translation to ensure it cannot change the selection.
"""
from collections import Counter
import json
import multiprocessing as mp
from pathlib import Path
import numpy as np
import aligned
import sys
import os
from recording_math import URDFFK

aligned.depth_to_pointmap_np=lambda *a, **k: 0.


def solve(t):
    folder=Path(__file__).resolve().parent
    model=URDFFK(folder/'g1.urdf',json.loads((folder/'joint_names.json').read_text()))
    # Keep only the ankle ancestors, which are the first twelve DOFs.
    legs=set(['left_ankle_roll_link','right_ankle_roll_link'])
    while True:
        parents=set(k[0] for k in model.joints if k[1] in legs)
        if not (parents-legs):
            break
        legs|=parents
    model.joints=[k for k in model.joints if k[1] in legs]
    q=t['state'][:,:,:29]
    flat=q.reshape(-1,29)
    pieces=[]
    for a in range(0,len(flat),4096):
        block=flat[a:a+4096]
        kin=model.compute(block,np.zeros_like(block))
        pts=[model.point(kin,side+'_ankle_roll_link',model.sole_offsets[side])[0]
             for side in ('left','right')]
        pieces.append(np.stack(pts,axis=1))
    return np.concatenate(pieces).reshape(q.shape[0],q.shape[1],2,3)


def run(path):
    totals=Counter()
    examples=[]
    arc_diff=0.
    with np.load(path/'ticks.npz',allow_pickle=False) as t, np.load(path/'sensors.npz',allow_pickle=False) as s:
        saved=t['feet']
        feet=solve(t) if os.environ.get('FROM_Q')=='1' else saved
        root_error=float(np.max(abs(feet-saved)))

        root=t['root']
        valid=(t['valid_row'] if 'valid_row' in t else t['live']).astype(bool)
        slots=t['slot_time'] if 'slot_time' in t else t['slots']
        valid &= (slots[:,:,0]>=0)
        poses=t['odom']
        times=np.arange(len(feet))*.02
        delta=np.linalg.norm(np.diff(poses[:,:,:2],axis=0),axis=2)
        arc=np.vstack((np.zeros(feet.shape[1]),np.cumsum(np.where(delta>.001,delta,0.),axis=0)))
        for j in range(feet.shape[1]):
            if not valid[:,j].any():
                continue
            totals['lanes']+=1
            available=s['depth_available_time_%d'%j]
            capture=s['depth_time_%d'%j]
            read=np.searchsorted(available,times+1e-7,side='right')-1
            tracker=aligned.SparsePointMapTracker()
            pos=[]
            last=-1
            zero=np.zeros(29)
            vel=np.zeros((2,3))
            external=(0.,np.zeros(3))
            for i in range(np.flatnonzero(valid[:,j])[-1]+1):
                x=tracker.record_pose(feet[i,j],vel,root[i,j,3:7],zero,external_odom=external)
                if x[0].any() or x[1]!=0.:
                    raise AssertionError('external pose changed')
                pos.append(x)
                if read[i]>last:
                    last=read[i]
                    stamp=float(capture[last])
                    tracker.add_depth(stamp,None,None,None,pos[int(round(stamp/.02))])
                if not valid[i,j]:
                    continue
                arc_diff=max(arc_diff,abs(x[2]-arc[i,j]))
                mismatch=np.abs(slots[i,j]-tracker.selected[0])>1e-8
                totals['queries']+=1
                totals['bad_queries']+=int(mismatch.any())
                totals['bad_slots']+=int(mismatch.sum())
                if mismatch.any() and len(examples)<2:
                    examples.append(dict(lane=j,tick=i,expected=slots[i,j].tolist(),got=tracker.selected[0].tolist()))
    return dict(path=str(path),foot_dtype=str(feet.dtype),max_foot_delta_m=root_error,totals=totals,peak_arc_delta_m=arc_diff,examples=examples)


if __name__=='__main__':
    paths=[]
    for root in ['retrain/data','p1_dagger/data','p1_dagger/bc_native_supp']:
        paths.extend(sorted(f.parent for f in (Path('r8_20261225')/root/'train').glob('*/ticks.npz')))
    if len(sys.argv)>1:
        paths=[path for path in paths if sys.argv[1] in str(path)]
    with mp.Pool(4) as pool:
        for result in pool.imap(run,paths):
            print(json.dumps(result),flush=True)
