"""State and support at the first full-forward request, before it can affect physics."""
from pathlib import Path
import json,sys
import numpy as np
from route_score import load
from route_control import RESTART as K
from acceptance import yaw,DT


def report(name):
    d=Path('runs')/name
    cfg,env,res,x=load(d)
    result=json.loads(Path('reports',name+'.stick.json').read_bytes())
    assert cfg['full_stick'] and cfg['arm']=='stop'
    assert not x['scheduled'][420:K].any()
    root=x['root']
    q=root[:,:,None,3:7].astype(float)
    q/=np.linalg.norm(q,axis=-1,keepdims=True)
    v=q[...,:3]
    sole=x['feet'].astype(float)
    leg=sole+2*np.cross(v,np.cross(v,sole)+q[...,3:]*sole)
    pos=root[:,:,:2]-np.array(env['edges'])
    rows=[]
    for i,row in enumerate(result['rows']):
        t=row['ticks']
        a=yaw(root[:t,i,3:7])
        axis=np.array([np.cos(a[K]),np.sin(a[K])])
        pre=pos[K,i]-pos[K-10,i]
        gap=(leg[K,i,1,:2]-leg[K,i,0,:2])@axis
        loads=x['force'][:t,i]
        r=loads[:,2:].sum(1)>100
        l=loads[:,:2].sum(1)>100
        def first(mask):
            indices=np.flatnonzero(mask[K:])
            return int(indices[0]+K) if indices.size else None
        def at(k):
            return dict(tick=int(k),x=float(pos[k,i,0]),y=float(pos[k,i,1]),
                        vel=root[k,i,7:9].tolist(),contact_est_v=x['state'][k,i,61:63].tolist(),
                        velocity_valid=bool(x['valid'][k,i]),yaw_deg=float(np.degrees(a[k])),
                        request=x['scheduled'][k,i].tolist(),applied=x['cmd'][k,i].tolist(),
                        support_N=loads[k].tolist(),soles=leg[k,i].tolist(),
                        right_lead=float((leg[k,i,1,:2]-leg[k,i,0,:2])@np.r_[np.cos(a[k]),np.sin(a[k])]))
        rows.append(dict(scene=i+1,level=row['level'],passed=row['passed'],survived=row['survived'],
            exited=row['exited'],axis_velocity=float(root[K,i,7]),body_velocity=float(root[K,i,7:9]@axis),
            before200=pre.tolist(),next200=(pos[K+10,i]-pos[K,i]).tolist(),next500=(pos[K+25,i]-pos[K,i]).tolist(),
            right_ahead=float(gap),load=loads[K].tolist(),left_only=first(l&~r),right_only=first(r&~l),
            first_yaw20=first(abs(np.degrees(a))>20),first_y50=first(abs(pos[:t,i,1])>.5),
            first_backwards=first(root[:t,i,7]<0),support_to_pelvis_x=leg[K,i,:,0].tolist(),
            peak_backward_500ms=float(root[K:K+25,i,7].min()),
            stop=at(420),restart=at(K),samples=[at(k) for k in range(445,min(t,496),5)]))
    def group(g):
        return dict(n=len(g),passed=sum(r['passed'] for r in g),survived=sum(r['survived'] for r in g),
                    scenes=[r['scene'] for r in g],failures=[r['scene'] for r in g if not r['passed']])
    return dict(name=name,precommand=K,axis_negative=group([r for r in rows if r['axis_velocity']<0]),
          axis_nonnegative=group([r for r in rows if r['axis_velocity']>=0]),rows=rows)


if __name__=='__main__':
    for name in sys.argv[1:]:
        r=report(name)
        print(name,r['axis_negative'],r['axis_nonnegative'])
        Path('reports',name+'.restart.json').write_text(json.dumps(r,indent=2,allow_nan=False))
