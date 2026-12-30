"""Substep replay of temporary synthetic scenarios recorded by closed_loop.py.
Time comparisons use integer physics tick indices. No truth input to estimation.
"""
import argparse
import json
import os
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import numpy as np
from fusion import Stream
from replay import metrics,angle,rel


def one(task):
    path,terrain,mode,lib,tag=task
    with np.load(path,allow_pickle=False) as t:
        imu,dep,caps,arr,k,ix,slots,orig,p,yaw,root,live,feet,forces=(t[key] for key in (
            'imu','dep','idx','arr','k','ticks','slots','original','current','heading','ref','live','feet','forces'))
    i=np.arange(len(root))
    sign=1. if terrain=='up' else -1.
    dz=sign*(root[np.minimum(i+20,len(i)-1),2]-root[np.maximum(i-20,0),2])
    active=live & (i>80) & (dz>.08)
    s=Stream(mode,lib)
    samples=np.empty((len(imu),43))
    samples[:,0]=np.arange(len(imu))*.002; samples[:,1:]=imu
    last=0; idx=0
    log=[]; counts=Counter(); reasons=Counter()
    rows=[]
    for j,current in enumerate(ix):
        for v in samples[last:current*10+1]:
            code=s.push(v)
            if code!=0: reasons['sample_'+str(code)]+=1
        last=current*10+1
        while idx<len(arr) and arr[idx]<=current:
            at=int(arr[idx])
            code=s.depth(int(caps[idx])*.02,at*.02,k[idx],dep[idx])
            counts[code]+=1
            r=s.report()
            log.append([caps[idx],code,*[r[key] for key in
                ('lag','support_x','support_y','support_z','rms','dp','dtheta','dv','dba','dbg','dbl','rank','edge_matches')]])
            idx+=1
        if not active[current]: continue
        cur=s.state(current*.02)
        old=[s.lookup(a*.02) for a in slots[j]]
        if cur is None or any(a is None for a in old):
            reasons['no_pose']+=1
            continue
        old=np.stack(old)
        ref=rel(root[slots[j],:3].astype('d'),root[current,:3],angle(root[current,[6,3,4,5]]))
        stance=rel(orig[j],p[j],yaw[j])
        est=rel(old[:,:3],cur[:3],angle(cur[3:7]))
        newest=rel(old[:,:3],old[-1,:3],angle(old[-1,3:7]))
        chg=angle(root[slots[j,-1],[6,3,4,5]])-angle(root[current,[6,3,4,5]])
        new=np.stack([newest[:,0]*np.cos(chg)-newest[:,1]*np.sin(chg),
                      newest[:,0]*np.sin(chg)+newest[:,1]*np.cos(chg),newest[:,2]],1)+stance[-1]
        rows.append((current,np.stack((stance-ref,est-ref,new-ref))*100.,cur[:19]))
    eig=s.mineig()
    if eig< -1.e-8: raise AssertionError(eig)
    s.close()
    if tag and rows:
        np.savez_compressed(str(tag)+'_'+path.stem+'.npz',log=log,tick=[r[0] for r in rows],
                            err=[r[1] for r in rows],x=[r[2] for r in rows])
    return dict(name=path.name,rows=rows,counts=counts,eligible=int(active.sum()),reasons=reasons,eig=eig)


def main():
    p=argparse.ArgumentParser()
    p.add_argument('folder',type=Path)
    p.add_argument('--terrain',choices=['up','down'],default='down')
    p.add_argument('--mode',type=int,default=2)
    p.add_argument('--lib',type=Path)
    p.add_argument('--output',type=Path,required=True)
    p.add_argument('--tag',type=Path)
    p.add_argument('--from-lane',type=int,default=0)
    p.add_argument('--to-lane',type=int,default=16)
    p.add_argument('--workers',type=int,default=8)
    args=p.parse_args()
    paths=sorted(args.folder.glob('lane*.npz'))[args.from_lane:args.to_lane]
    assert paths
    with ProcessPoolExecutor(args.workers) as pool:
        results=list(pool.map(one,[(p,args.terrain,args.mode,args.lib,args.tag) for p in paths]))
    z=dict(eligible=sum(r['eligible'] for r in results),count=sum(len(r['rows']) for r in results),
           resets=sum([r['reasons'] for r in results],Counter()),events=sum([r['counts'] for r in results],Counter()),
           source=args.terrain,mode=args.mode,lowest_eigenvalue=min(r['eig'] for r in results))
    z['lanes']={}
    for group in results+[dict(rows=sum([r['rows'] for r in results],[]),name='all')]:
        if not group['rows']: continue
        a=np.stack([r[1] for r in group['rows']])
        z['lanes'][group['name']]=metrics(a[:,1])
        if group['name']=='all':
            z['stance']=metrics(a[:,0]);z['joint']=metrics(a[:,1])
    print(args.output.name,z['eligible'],z['count'],z['resets'],z['joint']['xyz_p95'][0],z['joint']['abs_xyz_p95'][0],z['joint']['all3_pct'])
    args.output.write_text(json.dumps(z,indent=2)+'\n')

if __name__=='__main__': main()
