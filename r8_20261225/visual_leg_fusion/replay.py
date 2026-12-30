"""Causal frozen-trajectory R8 replay. No model, actuator or DDS access.
The retained dataset has no raw IMU accelerometer. The explicit proxy below
uses only the current and preceding simulator *velocity*. No XYZ, future state,
terrain identity, or teacher contacts are input to the estimator.
"""
from pathlib import Path
import argparse
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
import json
import numpy as np
from scipy.spatial.transform import Rotation
from fusion import Stream, calibration


def angle(q):
    w,x,y,z=np.moveaxis(q,-1,0)
    return np.arctan2(2*(x*y+z*w),1-2*(y*y+z*z))


def rel(p, current, yaw):
    c,s=np.cos(yaw),np.sin(yaw)
    x,y,z=(p-current).T
    return np.stack((c*x+s*y,-s*x+c*y,z),axis=-1)


def proxy(root, obs, seed):
    n=len(root)
    rng=np.random.default_rng(seed)
    x=np.zeros((n,43))
    x[:,0]=np.arange(n)*.02
    x[:,1:5]=root[:,[6,3,4,5]]
    x[:,5:8]=obs[:,64:67]+rng.normal(0,.005,(n,3))+[.004,-.007,.016]
    acc=np.diff(root[:,7:10],axis=0,prepend=root[0:1,7:10])/.02+[0.,0.,9.80665]
    x[:,8:11]=Rotation.from_quat(root[:,3:7]).inv().apply(acc)+rng.normal(0,.08,(n,3))+[.02,.03,-.12]
    x[:,11:26]=obs[:,:15]
    x[:,26:41]=obs[:,29:44]
    return x


def metrics(diff):
    # row x 4 slots x XYZ, centimeters. Always count missing rows separately.
    if len(diff)==0: return None
    r=np.asarray(diff)
    norm=np.linalg.norm(r,axis=2)
    def p(a,q): return np.round(np.percentile(a,q,axis=0),4).tolist()
    return dict(rows=len(r),xyz_median=p(norm,50),xyz_p95=p(norm,95),xyz_max=p(norm,100),
                abs_xyz_p95=p(abs(r),95),signed_median=p(r,50),
                within_1cm_pct=np.round(100*(norm<=1.).mean(0),3).tolist(),
                all3_pct=round(100.*(norm[:,:3]<=1).all(1).mean(),3),
                z_within_1cm_pct=np.round(100*(abs(r[:,:,2])<=1.).mean(0),3).tolist())


def lane_eval(job):
    folder,lane,terrain,config,modes,seed=job
    with np.load(folder/'ticks.npz',allow_pickle=False) as t, np.load(folder/'sensors.npz',allow_pickle=False) as s:
        root=t['root'][:,lane].astype(float)
        poses=t['odom'][:,lane]
        yaw=t['estimate'][:,lane]
        slots=(t['slot_time'] if 'slot_time' in t else t['slots'])[:,lane]
        live=(t['valid_row'] if 'valid_row' in t else t['live'])[:,lane].astype(bool)
        if 'student_executed' in t:
            exe=t['student_executed']
            live &= (exe if exe.ndim==1 else exe[:,lane]).astype(bool)
        ticks=np.arange(len(root))
        mask=live & (t['cmd'][:,lane,0]>.35) & (ticks>80) & (slots[:,0]>=0)
        if terrain in ('straight','turn','stairs_up'):
            dz=root[np.minimum(ticks+20,len(root)-1),2]-root[np.maximum(ticks-20,0),2]
            mask &= ((dz if terrain=='stairs_up' else -dz)>.08)
        samples=proxy(root,t['state'][:,lane],seed+lane)
        raw,val,times,available,K=(s[name+'_'+str(lane)] for name in
                       ('depth','depth_valid','depth_time','depth_available_time','depth_intrinsics'))
    assert (np.diff(times)>0).all() and (times<=available).all() and (np.diff(available)>0).all()
    raw[val==0]=0
    fs=[Stream(m) for m in modes]
    depth_idx=0
    errors={name:[] for name in ['stance']+['m'+str(m) for m in modes]}
    counts={str(m):Counter() for m in modes}
    reports={str(m):[] for m in modes}
    missing=0
    stats=[]
    # Collect up to and including the final eligible query. Post-termination
    # simulator states (live=False) can contain drops or environment resets.
    end=int(np.flatnonzero(mask)[-1])+1 if np.any(mask) else 0
    for i,x in enumerate(samples[:end]):
        now=x[0]
        for f in fs:
            if f.push(x)!=0: raise RuntimeError(('bad proprio',lane,i))
        while depth_idx<len(times) and available[depth_idx]<=now+1e-7:
            h=depth_idx; depth_idx+=1
            k=calibration(K[h],config)
            for f,m in zip(fs,modes):
                result=f.depth(times[h],now,k,raw[h])
                if result<=-10: raise RuntimeError(('depth',lane,i,times[h],result))
                counts[str(m)][result]+=1
                if result==1:
                    z=f.report()
                    reports[str(m)].append([z[c] for c in ('support_x','support_y','support_z','rms','dv','dba','dbg','dbl','edge_matches','rank')])
        if not mask[i]: continue
        k=np.rint(slots[i]/.02).astype(int)
        assert (k>=0).all() and (k<=i).all()
        query=[]
        for f in fs:
            cur=f.state(now)
            old=[f.lookup(a*.02) for a in k]
            if cur is None or any(y is None for y in old): break
            old=np.stack(old)
            query.append(rel(old[:,:3],cur[:3],angle(cur[3:7])))
        if len(query)!=len(modes):
            missing+=1; continue
        # Root positions and ground truth yaw used only after the causal query.
        ref=rel(root[k,:3],root[i,:3],angle(root[i,[6,3,4,5]]))
        errors['stance'].append(100*(rel(poses[k],poses[i],yaw[i])-ref))
        for e,m in zip(query,modes):
            errors['m'+str(m)].append(100*(e-ref))
        stats.append([i, float((i-k[0])*.02)])
    mineig=min([s.mineig() for s in fs])
    if mineig < -1.e-8: raise RuntimeError(('covariance',mineig))
    for s in fs: s.close()
    return dict(terrain=terrain,lane=lane,folder=folder.name,eligible=int(mask.sum()),missing=missing,
                eig=mineig,counts=counts,reports=reports,errors=errors,stats=stats)


def aggregate(items):
    streams=items[0]['counts']
    counts={m:dict(sorted(sum([x['counts'][m] for x in items],Counter()).items())) for m in streams}
    err={m:metrics([z for x in items for z in x['errors'][m]]) for m in items[0]['errors']}
    support={}
    for m in streams:
        v=[z for x in items for z in x['reports'][m]]
        if v:
            a=np.asarray(v)
            support[m]=dict(median=np.median(a,0).round(8).tolist(),
                            supported_pct=(100*(a[:,:3]>.65).mean(0)).round(3).tolist(),
                            p95=np.percentile(a,95,0).round(8).tolist())
    return dict(lanes=len(items),eligible=sum(i['eligible'] for i in items),missing=sum(i['missing'] for i in items),
                min_eig=min(x['eig'] for x in items),counts=counts,visual=support,metrics=err)


def run():
    p=argparse.ArgumentParser()
    p.add_argument('--root',type=Path,default=Path('/data/g1_stairs_work'))
    p.add_argument('--dataset',default='r8_20261225/retrain/data/val')
    p.add_argument('--terrain',nargs='+',default=['straight','turn','stairs_up','low_platforms','flat'])
    p.add_argument('--lanes',type=int,default=1000)
    p.add_argument('--batches',type=int,default=1)
    p.add_argument('--workers',type=int,default=6)
    p.add_argument('--modes',type=int,nargs='+',default=[0,1,2])
    p.add_argument('--seed',type=int,default=3068)
    p.add_argument('--output',type=Path,required=True)
    args=p.parse_args()
    config=json.loads((args.root/'g1_waist_d455_20261201/camera_waist_d455.json').read_text())
    jobs=[]
    for terrain in args.terrain:
        folders=sorted((args.root/args.dataset).glob(terrain+'-*/ticks.npz'))
        if not folders: raise FileNotFoundError(terrain)
        for path in folders[:args.batches]:
            with np.load(path,allow_pickle=False) as t:
                n=t['root'].shape[1]
            for lane in range(min(n,args.lanes)):
                jobs.append((path.parent,lane,terrain,config,args.modes,args.seed))
    with ProcessPoolExecutor(args.workers) as pool:
        items=list(pool.map(lane_eval,jobs))
    out=dict(dataset=args.dataset,seed=args.seed,files=sorted(set(i['folder'] for i in items)),
             support_fields='support_x support_y support_z rms_m dv dba dbg dbl edge_matches rank',
             modes={'stance':'recorded training odometry','m0':'inertial/contact','m1':'plus surfaces','m2':'plus surfaces and ledges'})
    for key in args.terrain+['all']:
        sub=[i for i in items if i['terrain']==key or key=='all']
        x=out[key]=aggregate(sub)
        print(key,x['eligible'],x['missing'],[(m,round(z['xyz_p95'][0],2),z['all3_pct']) for m,z in x['metrics'].items() if z])
    args.output.write_text(json.dumps(out,indent=2)+'\n')

if __name__=='__main__': run()
