"""Measure horizontal riser spacings in saved *simulator* camera samples.
World root and joint truth are used only in this offline geometry audit.
"""
from pathlib import Path
import argparse
import sys
import json
import numpy as np
from scipy.signal import find_peaks
from scipy.spatial.transform import Rotation

BASE=Path('/data/g1_stairs_work')
sys.path.insert(0,str(BASE/'g1_waist_heightmap_20261201/plan_b_pointmap'))
from pointmap_3d import camera_pose_np,heading_rotation_np
CAM=json.loads((BASE/'g1_waist_d455_20261201/camera_waist_d455.json').read_text())
yy,xx=np.mgrid[:54,:96]


def risers(dep,ok,k,root,q,cam):
    p,b,_=camera_pose_np(root[3:7],q,camera=cam)
    rot=Rotation.from_euler('z',heading_rotation_np(root[3:7])[0]).as_matrix()
    p=root[:3]+rot@p; b=rot@b
    d=dep.astype(float)*.001
    good=ok.astype(bool)&(d>.25)&(d<2.0)
    rays=np.stack((d,d*(k[0,2]-xx)/k[0,0],d*(k[1,2]-yy)/k[1,1]),axis=-1)
    x,y,z=(rays@b.T+p).transpose(2,0,1)
    # Vertical facets face the camera, hence nearly identical X across image rows.
    mask=good[:-1]&good[1:]&(np.abs(np.diff(x,axis=0))<.005)&(np.abs(y[:-1]-root[1])<.50)
    mask&=(np.diff(z,axis=0)<-.007)&(np.diff(z,axis=0)>-.10)
    return (x[:-1][mask]+x[1:][mask])*.5


def measure(x):
    if len(x)<80: return [],[]
    # Fit modes at 2 mm resolution. No assumed tread depth or phase.
    x=np.sort(x)
    lo=np.floor(x[0]*500)/500
    ix=((x-lo)*500).astype(int)
    if ix.max()>20000: raise ValueError('unexpected world extent')
    strength=np.convolve(np.bincount(ix),np.ones(5),mode='same')
    centers,_=find_peaks(np.pad(strength,10),distance=50,height=max(15,.04*strength.max()))
    peaks=[]
    for i in (centers-10):
        near=x[np.abs(x-(lo+.002*(i+.5)))<.01]
        if len(near)>=15: peaks.append(float(np.median(near)))
    return np.round(peaks,4).tolist(),np.round(100*np.diff(peaks),2).tolist()


def survey(path):
    rows=[]
    with np.load(path/'ticks.npz',allow_pickle=False) as ticks,np.load(path/'sensors.npz',allow_pickle=False) as s:
        root=ticks['root']; q=ticks['state'][:,:,:29]
        for env in range(root.shape[1]):
            d,ok,ks,times=(s[k+'_'+str(env)] for k in ('depth','depth_valid','depth_intrinsics','depth_time'))
            points=[]
            for j in range(0,len(d),4):
                idx=round(float(times[j])/.02)
                if not 0<=idx<len(root): continue
                points.append(risers(d[j],ok[j],ks[j],root[idx,env],q[idx,env],CAM))
            x=np.concatenate(points)
            peaks,dist=measure(x)
            rows.append(dict(env=env,edge_pixels=len(x),peaks_m=peaks,intervals_cm=dist))
    return rows


def summary(groups):
    rows=sum(list(groups.values()),[])
    d=[v for x in rows for v in x['intervals_cm']]
    consensus=[np.median(x['intervals_cm']) for x in rows if len(x['intervals_cm'])>=3]
    def bounds(a): return np.round(np.percentile(a,[0,5,50,95,100]),3).tolist() if len(a) else None
    return dict(batches=len(groups),lanes=len(rows),lanes_3plus=len(consensus),spacing_cm=bounds(consensus),
      n_intervals=len(d),interval_cm=bounds(d),n_near25=int(np.sum(np.abs(np.array(d)-25)<1.0)),
      n_near30=int(np.sum(np.abs(np.array(d)-30)<1.0)))


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('output',type=Path); ns=p.parse_args()
    z={}
    for name in ['retrain','p1_dagger']:
        paths=sorted((BASE/'r8_20261225'/name/'data/train').glob('stairs_up-*'))
        groups={path.name:survey(path) for path in paths}
        z[name]=dict(summary=summary(groups),rows=groups)
        print(name,z[name]['summary'],flush=True)
    ns.output.write_text(json.dumps(z,indent=1)+'\n')
