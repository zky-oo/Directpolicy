"""What drives divergence between support-foot odometry and physical progress?
A paired window uses only adjacent observations. No measured position, velocity,
force or future score is supplied to the controller.
"""
from pathlib import Path
import sys,json,inspect,textwrap
import numpy as np
from acceptance import yaw,kinematics,DT,W
from route_control import SCORE,RESCUE
from progress_audit import ratios

root=Path(__file__).resolve().parent.parent/'g1_waist_heightmap_20261201'
sys.path[:0]=[str(root),str(root/'plan_b_pointmap')]
import local_heightmap as hm
from pointmap_3d import heading_rotation_np


def tracker():
    # Expose original support weights without changing the estimation equations.
    src=textwrap.dedent(inspect.getsource(hm.StanceFootOdometry.update))
    line='        d_est = (weights @ offsets)'
    assert src.count(line)==1
    src=src.replace(line,'        self.weight=weights/weights.sum()\n'+line)
    ns=dict(vars(hm))
    exec(compile(src,'<observe-support>','exec'),ns)
    class Probe(hm.StanceFootOdometry):
        update=ns['update']
    return Probe(.02)


def support(x,i,n,probe):
    probe.reset()
    position=np.zeros(3)
    angle=0.
    weights=[]
    for k in range(n):
        a,q=heading_rotation_np(x['root'][k,i,3:7])
        turn,(dx,dy,dz)=probe.update(a,q,x['feet'][k,i],None)
        angle+=turn
        c,s=np.cos(angle),np.sin(angle)
        position+=np.array([c*dx-s*dy,c*dy+s*dx,dz])
        if k:weights.append(probe.weight)
    np.testing.assert_allclose(x['odom'][n-1,i],position,rtol=0,atol=1e-6)
    return np.stack(weights)


def load_at(force,weight,a,b,threshold):
    load=force>threshold
    single=(load.sum(1)==1)
    # Use the same foot under high load at both endpoints. Everything else
    # stays in a separate category, including impact and aerial phases.
    same=single[a:b]&single[a+1:b+1]&(load[a:b]==load[a+1:b+1]).all(1)
    opposite=same&((load[a:b]*weight[a:b]).sum(1)<.5)
    neither=(~load[a:b].any(1))&(~load[a+1:b+1].any(1))
    return dict(loaded=same&~opposite,opposite=opposite,neither=neither,other=~same&~neither)


def measure(x,i,weight,b,threshold):
    a=b-W
    root=x['root'][a:b,i]
    post=x['post'][a:b,i]
    heading,dx,gap=kinematics(root,post,x['feet'][a:b,i])
    est=x['estimate'][a:b,i]
    body=np.stack([np.cos(est),np.sin(est)],1)
    od=(np.diff(x['odom'][a:b+1,i,:2],axis=0)*body).sum(1)
    force=x['force'][:,i].reshape(-1,2,2).sum(2)
    group=load_at(force,weight,a,b,threshold)
    df=dx-od
    req=x['scheduled'][a:b,i,0].sum(dtype=float)*DT
    parts={}
    for label,s in group.items():
        parts[label]=dict(n=int(s.sum()),physical=float(dx[s].sum()),estimated=float(od[s].sum()),
                         error_m=float(df[s].sum()),l1=float(abs(df[s]).sum()))
    assert sum(g['n'] for g in parts.values())==W
    return dict(start=a,end=b,physical=float(dx.sum()),estimated=float(od.sum()),
                truth_ratio=float(dx.sum()/req),estimate_ratio=float(od.sum()/req),
                error_m=float(df.sum()),l1=float(abs(df).sum()),x=float(post[-1,0]-root[0,0]),
                dz=float(post[-1,2]-root[0,2]),min_height=float(x['height'][a:b,i].min()),
                speed_max=float(np.linalg.norm(root[:,7:9],axis=1).max()),
                no_load_20=int((force[a:b].sum(1)<20).sum()),parts=parts)


def audit(name,probe):
    with np.load(Path('runs',name,'ticks.npz')) as z:
        x={k:z[k] for k in ('root','post','height','odom','estimate','scheduled','feet','force','live')}
    r=json.loads(Path('reports',name+'.progress.json').read_text())
    out=[]
    for i,row in enumerate(r['rows']):
        n=row['ticks']
        if not row['windows']:continue
        weight=support(x,i,n,probe)
        p,q=ratios(x,i,SCORE,n)
        alert=row['first_estimate']
        reports={}
        for tag,b in [('cut',RESCUE),('first_alert',alert),('peak',row['peak_tick'])]:
            if b is None:continue
            one=measure(x,i,weight,b,100)
            for cut in (30,150):
                one['parts_'+str(cut)]=measure(x,i,weight,b,cut)['parts']
            np.testing.assert_allclose([one['truth_ratio'],one['estimate_ratio']],[p[b-RESCUE],q[b-RESCUE]])
            reports[tag]=one
        out.append(dict(scene=i+1,complete=row['complete'],false_alert=alert is not None and not row['slow'],
                        slow=bool(row['slow']),**reports))
    return dict(name=name,rows=out)


if __name__=='__main__':
    probe=tracker()
    for name in sys.argv[1:]:
        r=audit(name,probe)
        Path('reports',name+'.support.json').write_text(json.dumps(r,indent=2,allow_nan=False))
        for v in r['rows']:
            if v['false_alert']:
                print(name,v['scene'],[(k,p['n'],round(p['error_m'],2)) for k,p in v['peak']['parts'].items()])
