"""Counterfactual vertical updates on simulated R8 depth, no inference or robot."""
import sys
import argparse
from functools import lru_cache
from depth_factor import bridge, raw_horizontal
import json
from pathlib import Path
from collections import Counter
import numpy as np
from depth_factor import horizontal_points, residual
from truth import heading
sys.path.insert(0, 'g1_waist_heightmap_20261201/plan_b_pointmap')
from pointmap_3d import depth_to_pointmap_np, camera_pose_np
CAMERA = str(Path('g1_waist_d455_20261201/camera_waist_d455.json').resolve())


def score(path, terrain, multi=False, raw=False, offset=0):
    items, lanes, cases = [], [], Counter()
    cfg = json.loads(next(path.glob('*.json')).read_text())
    with np.load(path/'ticks.npz',allow_pickle=False) as t, np.load(path/'sensors.npz',allow_pickle=False) as s:
        root, p, est = t['root'].astype(float), t['odom'], t['estimate']
        slots = t['slot_time'] if 'slot_time' in t else t['slots']
        valid = (t['valid_row'] if 'valid_row' in t else t['live']).astype(bool)
        if 'student_executed' in t:
            st = t['student_executed'].astype(bool)
            valid &= (st[:,None] if st.ndim==1 else st)
        ti=np.arange(len(p))
        active=valid & (t['cmd'][:,:,0]>.35) & (ti[:,None]>80) & (slots[:,:,0]>=0)
        if terrain in ('straight','stairs_up'):
            dz = root[np.minimum(ti+20,len(ti)-1),:,2]-root[np.maximum(ti-20,0),:,2]
            active &= ((dz if terrain=='stairs_up' else -dz) > .08)
        joints = t['state'][:,:,:29]
        levels = np.asarray(cfg['levels'])
        for level in (6,8):
            for lane in np.flatnonzero(levels==level)[offset:offset+3]:
                query = np.flatnonzero(active[:,lane])[::4]
                if len(query)==0:
                    continue
                lanes.append([str(path),int(lane),level])
                dep,val,ts,K = (s['%s_%d'%(field,lane)] for field in
                                ('depth','depth_valid','depth_time','depth_intrinsics'))
                cache = {}
                def scan(k):
                    if k not in cache:
                        h=np.searchsorted(ts,k*.02-1e-7)
                        assert abs(ts[h]-k*.02)<1e-6
                        depth=dep[h].astype(np.float32)*.001
                        if raw:
                            pose=camera_pose_np(root[k,lane,3:7],joints[k,lane],camera=CAMERA)
                            cache[k]=raw_horizontal(depth,val[h],K[h],pose,est[k,lane])
                        else:
                            frame=depth_to_pointmap_np(depth,val[h],K[h],np.zeros((2,3)),
                                                       root[k,lane,3:7],joints[k,lane],camera=CAMERA)
                            cache[k]=horizontal_points(frame,est[k,lane])
                    return cache[k]
                ticks=np.rint(ts/.02).astype(int)
                available=s['depth_available_time_%d'%lane]
                assert (np.diff(ticks)>0).all() and (np.diff(available)>=0).all()
                @lru_cache(maxsize=4096)
                def factor(a,b):
                    return residual(scan(a),scan(b),p[a,lane]-p[b,lane])
                for i in query:
                    k,l=np.rint(slots[i,lane,[0,3]]/.02).astype(int)
                    assert 0<=k<=l<=i
                    assert available[np.searchsorted(ticks,l)] <= i*.02+1e-7
                    if multi:
                        correction,reason=bridge(k,l,ticks,factor)
                    else:
                        correction,reason=factor(k,l)
                    cases[reason]+=1
                    # Only now access root translations for scoring.
                    x,y,z,w=root[i,lane,3:7]
                    yaw=np.arctan2(2*(x*y+z*w),1-2*(y*y+z*z))
                    old=heading((p[k,lane]-p[i,lane])[None,None],np.array([est[i,lane]]))
                    ref=heading((root[k,lane,:3]-root[i,lane,:3])[None,None],np.array([yaw]))
                    err=(old-ref)[0,0]
                    new=err.copy()
                    if correction is not None:
                        new[2]+=correction
                    items.append([*(100*err),*(100*new),int(correction is not None)])
    return items,lanes,cases


def stats(x):
    return dict(median=round(float(np.median(x)),4),p95=round(float(np.percentile(x,95)),4),
                worst=round(float(max(x)),4),within_1cm_pct=round(100*float(np.mean(x<=1)),3))


def report(rows):
    e=np.array(rows)
    if len(e)==0:
        return None
    out={}
    for key,mask in [('all',np.ones(len(e),bool)), ('accepted',e[:,6]>0)]:
        x=e[mask]
        if len(x)==0:
            continue
        before,after=abs(x[:,2]),abs(x[:,5])
        out[key]=dict(n=len(x),z_before_cm=stats(before),z_after_cm=stats(after),
                      norm_before_cm=stats(np.linalg.norm(x[:,:3],axis=1)),norm_after_cm=stats(np.linalg.norm(x[:,3:6],axis=1)),
                      z_worse_by_more_than_1cm=int((after>before+1).sum()))
    return out


if __name__ == '__main__':
    ap=argparse.ArgumentParser()
    ap.add_argument('--multi',action='store_true')
    ap.add_argument('--val',action='store_true')
    ap.add_argument('--raw',action='store_true')
    ap.add_argument('--offset',type=int,default=0)
    ap.add_argument('--terrain',choices=('stairs_up','straight','low_platforms'))
    args=ap.parse_args()
    for terrain in ([args.terrain] if args.terrain else ('straight','stairs_up','low_platforms')):
        for source in (('retrain/data',) if args.val else ('retrain/data','p1_dagger/data')):
            paths=sorted((Path('r8_20261225')/source/('val' if args.val else 'train')).glob(terrain+'-*'))
            allrows,lanes,gates=[],[],Counter()
            for path in paths:
                rows,keys,cases=score(path,terrain,args.multi,args.raw,args.offset)
                allrows.extend(rows)
                lanes.extend(keys)
                gates.update(cases)
            print(json.dumps(dict(split="val" if args.val else "train",multi=args.multi,raw=args.raw,offset=args.offset,source=source,terrain=terrain,lanes=lanes,gates=gates,scores=report(allrows))),flush=True)
