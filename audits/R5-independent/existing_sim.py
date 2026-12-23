"""CPU-only audit from /data/g1_stairs_work of archived DP runs. No new rollouts."""
import json, hashlib
from pathlib import Path
import numpy as np
ck=Path('multiskill_20261206/dp_final_r5_distill/student_final.pt')
assert hashlib.sha256(ck.read_bytes()).hexdigest()=='c3864af936e34981f21e0da624551958ca0269c3f748e39f183c8a21d78d395e'
def first(mask):
    ix=np.flatnonzero(mask)
    return int(ix[0]) if len(ix) else None
def spans(mask):
    return np.flatnonzero(np.diff(np.r_[0,mask,0])).reshape(-1,2)
for fp in sorted([*Path('il_r3_20261215').glob('dev/stairs_down*/diagnose/trace.npz'),*Path('il_r4_20261215').glob('dev/stairs_down*/diagnose/trace.npz'),*Path('il_r5_20261215').glob('*/dev/stairs_down*/diagnose/trace.npz')]):
    a=dict(np.load(fp))
    assert Path(str(a["checkpoint"])).resolve()==ck.resolve() and not a['teacher_use'].any()
    assert np.isclose(a['sim_dt'],.002) and int(a['delay_ticks'])==20 and a['onboard']
    assert np.array_equal(a['diagnostic_joints'], [3,4,5,9,10,11])
    rows=json.loads((fp.parent/'result.json').read_text())['rows']
    for e,row in enumerate(rows):
        assert row['env']==e
        n=first(~a['live'][:,e].astype(bool))
        if n is None:n=len(a['step'])
        assert n>0
        g=a['gravity'][:n,e]
        roll=np.degrees(np.arctan2(-g[:,1],-g[:,2]))
        f=a['foot_force4'][:n,e].reshape(n,2,2).sum(2)
        feet=a['feet_world'][:n,e]
        # First supported lower sole center. This is a proxy, not an edge or a measured center of pressure.
        def down(minload,drop):
            m=(f>minload)&(feet[:,:,2]<a['origins'][e,2]-drop)
            good=m[1:]&m[:-1]
            i=first(good.any(1))
            return [None,None] if i is None else [i,'LRB'[int(good[i,0])+2*int(good[i,1])-1]]
        side=[down(100,.06),down(50,.06),down(100,.08)]
        contacts=[]
        for k in range(2):
            for l,r in spans(f[:,k]>100):
                if r-l<2 or l<70:continue
                x,y,z=feet[l,k]-a['origins'][e]
                ground=z-a['clearance'][l,e,k]
                contacts.append((int(l),'LR'[k],round(x,4),round(y,4),round(ground,4),int(r-l)))
        contacts.sort()
        lower=[v for v in contacts if v[0]>=side[0][0]] if side[0][0]!=None else []
        other=next((v for v in lower if v[1]!=lower[0][1]),None)
        interval=other[0]-lower[0][0] if other else None
        travel=abs(other[3]-lower[0][3]) if other else None
        body_width=simultaneous=along_y=None
        if other:
            start=lower[0][0]
            end=other[0]
            # Signed projection onto heading-left at first contact and actual interfoot spacing at second.
            x,y,z,w=a['root'][start,e,3:7]
            yaw=np.arctan2(2*(w*z+x*y),1-2*(y*y+z*z))
            ax=np.array([-np.sin(yaw),np.cos(yaw)])
            lead=0 if lower[0][1]=='L' else 1
            delta=(feet[start,lead,:2]-feet[end,1-lead,:2])*(1-2*lead)
            body_width=float(delta@ax)
            along_y=float(delta[1])
            simultaneous=float((feet[end,0,:2]-feet[end,1,:2])@ax)
        dt0=side[0][0]
        if dt0 is not None:
            s=min(n,dt0+26)
            drift=float(abs(a['root'][s-1,e,1]-a['root'][dt0,e,1]))
        else:drift=None
        tau=a['tau'][:n,e].reshape(-1,29)
        result=dict(path=str(fp),seed=int(a['seed']),env=e,level=int(a['levels'][e]),passed=bool(row['passed']),n=n,lower=side,
          width_world_y=travel,signed_y=along_y,body_width=body_width,simultaneous=simultaneous,
          step_interval=interval,drift500=drift,contacts=contacts[:12],
          roll_min=float(roll.min()),roll_max=float(roll.max()),over15_tick=first(abs(roll)>15),loads=[])
        for j in [3,9]:
            mask=abs(tau[:,j])>=139*.95
            runs=spans(mask)
            count=mask.reshape(n,10).sum(axis=0)
            result['loads'].append(dict(j=j,peak=float(abs(tau[:,j]).max()),first_sub=first(mask),
                 max_ms=int(max([r-l for l,r in runs],default=0)*2),min_50hz=int(min(count)),max_50hz=int(max(count))))
        print(json.dumps(result,allow_nan=False))
