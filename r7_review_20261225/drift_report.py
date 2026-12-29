"""Decompose measured displacement into forward and transverse components.
No selected threshold or contact statistic is fed back to the controller.
"""
import sys,json
from pathlib import Path
import numpy as np
from acceptance import yaw


def parts(p,q,feet,force,angle,idx0,idx1):
    dt=.02
    # Input x and y displacements are measured in the original heading. Project
    # each interval into the pelvis frame at its beginning.
    f=np.column_stack([np.cos(angle),np.sin(angle)])
    side=np.column_stack([-f[:,1],f[:,0]])
    dx=(p*f).sum(1)
    dy=(p*side).sum(1)
    head=dx*f[:,1];cross=dy*side[:,1]
    np.testing.assert_allclose(head+cross,p[:,1],atol=1e-9)
    j=slice(idx0,idx1)
    sign=np.sign(p[j,1].sum())
    comp=(sign*head[j]<0)&(sign*cross[j]>0)
    # Kinematics of sole centers on successive, loaded frames. A rotating
    # foot can move its center with a fixed point of contact.
    rot=q[:,3:7].astype(float)
    rot/=np.linalg.norm(rot,axis=1)[:,None]
    vec=rot[:,:3][:,None,:]
    w=rot[:,3:4,None]
    rel=feet+2*np.cross(vec,np.cross(vec,feet)+w*feet)
    centers=q[:,None,:2]+rel[:,:,:2]
    loads=force.reshape(len(centers),2,2).sum(2)>100.
    load=loads[:-1]&loads[1:]
    good=load.any(1)
    dfoot=np.diff(centers,axis=0)[:,:,1]
    dbody=np.diff(q[:,1])[:,None]
    # Average both foot centers, partition consecutive intervals *per foot*.
    # Stop at the last known pre-step foot pose. Never infer the final airborne pose.
    stop=min(idx1,len(centers)-1)
    foot_slice=slice(idx0,stop)
    decomp={}
    if stop>idx0:
        moved=float(q[stop,1]-q[idx0,1])
        mid=float(centers[stop,:,1].mean()-centers[idx0,:,1].mean())
        for threshold in (30.,100.,150.):
            above=force.reshape(len(centers),2,2).sum(2)>threshold
            a=above[:-1];b=above[1:]
            def contribution(m,change=dfoot):return float((change[foot_slice]*m[foot_slice]).sum()*.5)
            heavy=contribution(a&b);light=contribution(~a&~b);transfer=contribution(a!=b)
            assert abs(mid-heavy-light-transfer)<1e-8
            decomp[int(threshold)]=dict(end=stop,body=moved,midpoint=mid,loaded=heavy,
                low_load=light,transition=transfer,body_relative=moved-mid,
                low_body=contribution(~a&~b,dbody),low_relative=contribution(~a&~b,dfoot-dbody),
                loaded_body=contribution(a&b,dbody),loaded_relative=contribution(a&b,dfoot-dbody))
    mean=np.divide((dfoot*load).sum(1),load.sum(1),where=good,out=np.zeros(len(good)))
    return dict(first=int(idx0),stop=int(idx1),seconds=(idx1-idx0)*dt,dy_m=float(p[j,1].sum()),
                forward_contribution_m=float(head[j].sum()),transverse_contribution_m=float(cross[j].sum()),
                forward_m=float(dx[j].sum()),transverse_m=float(dy[j].sum()),
                opposed_s=float(comp.sum()*dt),loaded_s=float(good[j].sum()*dt),
                loaded_center_world_y_m=float(mean[j].sum()),by_foot_load=decomp)


def report(name):
    d=Path('runs')/name
    summary=json.loads(Path('reports',name+'.field.json').read_bytes())
    with np.load(d/'ticks.npz') as f:
        x={k:f[k] for k in ('root','post','feet','force','odom','live','cmd')}
    result=[]
    for i,r in enumerate(summary['rows']):
        n=int(x['live'][:,i].sum())
        root=x['root'][:n,i].astype(float);post=x['post'][:n,i].astype(float)
        # Straight-on trials are initialized at 0 world yaw.
        th=yaw(root[:,3:7])
        assert abs(th[0])<1.e-6
        step=post[:,:2]-root[:,:2]
        ids=np.flatnonzero(post[:,0]>=r['entry'])
        first=int(ids[0]) if len(ids) else n
        exits=np.flatnonzero(post[:,0]>r['exit'])
        end=int(exits[0])+1 if len(exits) else n
        limit=n if r['limit_tick'] is None else r['limit_tick']+1
        cross=np.flatnonzero(abs(post[:,1]-root[0,1])>.5)
        breach=int(cross[0])+1 if len(cross) else n
        row=dict(scene=i+1,level=r['level'],passed=r['passed'],survived=r['survived'],
                 on_stairs=r['threshold_zone']=='flight',first_limit=r['limit_tick'],
                 first_lateral=breach-1 if len(cross) else None)
        for tag,start,stop in [('to_limit',0,limit),('flight',first,end),('to_lateral',0,breach)]:
            val=parts(step,root,x['feet'][:n,i],x['force'][:n,i],th,start,stop)
            val.update(yaw=float(np.degrees(th[stop-1])),command=float(x['cmd'][stop-1,i,2]),
                       odom_y=float(x['odom'][stop-1,i,1]))
            row[tag]=val
        result.append(row)
    return result


if __name__=='__main__':
    for name in sys.argv[1:]:
        r=report(name)
        Path('reports',name+'.drift.json').write_text(json.dumps(r,allow_nan=False,indent=2))
        print(name,[(u['scene'],*[round(u['to_lateral'][f],3) for f in
                    ('dy_m','forward_contribution_m','transverse_contribution_m','odom_y','yaw')])
                    for u in r if not u['passed'] and u['first_lateral'] is not None])
