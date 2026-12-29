"""Compare lateral displacement and forward progress on the same physical trace."""
from pathlib import Path
import sys,json
import numpy as np
from acceptance import yaw,DT,W
from progress_audit import ratios,totals,first
from route_control import SCORE,RESTART,RESCUE
from imu_proxy import replay


def xy_err(x,estimate,i,n):
    # Anchor both measurements at the actual restart step, in the inertial
    # frame of the walk, rotated by the initial heading.
    q=x['root'][:n,i].astype(float)
    angle=yaw(q[:,3:7])
    y=angle[RESTART]
    v=q[RESTART:,:2]-q[RESTART,:2]
    physical=v[:,1]*np.cos(y)-v[:,0]*np.sin(y)
    d=estimate['odom'][RESTART:n,i,:2]-estimate['odom'][RESTART,i,:2]
    a=estimate['estimate'][RESTART,i]
    position=d[:,1]*np.cos(a)-d[:,0]*np.sin(a)
    delta=position-physical
    # The yaw and transverse correction at k use the heading at k
    # and cross-track displacement up to k-1 respectively.
    course=np.unwrap(angle[RESTART:])-y
    actual=np.unwrap(estimate['estimate'][RESTART:n,i])-a
    ideal=(-.5*course[1:]-.25*physical[:-1]).clip(-.28,.28)
    sensed=(-.5*actual[1:]-.25*position[:-1]).clip(-.28,.28)
    return dict(peak_y_error=float(np.max(abs(delta))),rms_y_error=float(np.mean(delta**2)**.5),
                peak_yaw_error_deg=float(np.degrees(np.max(abs(actual-course)))),
                peak_rate_error=float(abs(sensed-ideal).max()),aligned=int(len(ideal)),
                opposing=int(((ideal*sensed<0)&(abs(ideal)>.05)).sum()))


def stats(x,z):
    rows=[]
    for i,k in enumerate(x['live'].sum(0)):
        n=int(k)
        r=dict(scene=i+1,ticks=n,windows=0)
        rows.append(r)
        if n<=RESCUE:continue
        a,b=ratios(z,i,SCORE,n)
        t,s=a<.35,b<.35
        r.update(windows=len(a),slow=int(t.sum()),detected=int(s.sum()),both=int((t&s).sum()),
                 truth_only=int((t&~s).sum()),estimate_only=int((s&~t).sum()),
                 first_truth=first(t,RESCUE),first_estimate=first(s,RESCUE),
                 at_543=[float(a[0]),float(b[0])],min_ratio=float(b.min()),
                 **xy_err(x,z,i,n))
    return rows


def summary(rows):
    a=totals(rows)
    good=[r for r in rows if r['windows']]
    for k in ('peak_y_error','rms_y_error','peak_rate_error'):
        a[k+'_median']=float(np.median([r[k] for r in good]))
        a[k+'_max']=max(r[k] for r in good)
    for k in ('aligned','opposing'):a[k]=sum(r[k] for r in good)
    return a


def audit(name):
    d=Path('runs',name)
    with np.load(d/'ticks.npz') as z:
        x={k:z[k] for k in ('root','state','scheduled','feet','post','live','odom','estimate')}
    cfg=json.loads((d/'config.json').read_text())
    if cfg.get('inertial'):
        data=np.load(d/'imu.npy')
        rate=500
    else:
        data=replay(x)
        rate=50
    assert data.shape==x['live'].shape+(9,) and (data[:,:,4][x['live']]==1).all()
    z=dict(x,odom=data[:,:,:3],estimate=data[:,:,3])
    a,b=stats(x,x),stats(x,z)
    out=dict(name=name,hz=rate,original=summary(a),filter=summary(b),stance=a,imu=b)
    if rate==500:
        out['clock']=json.loads((d/'result.json').read_bytes())['observer_clock']
        # Estimate a fresh 50 Hz proxy on exactly the same physical run as
        # the 500 Hz proxy, even if the replay drifted from the source.
        v=replay(x)
        out['same_trace_50_rows']=stats(x,dict(x,odom=v[:,:,:3],estimate=v[:,:,3]))
        out['same_trace_50']=summary(out['same_trace_50_rows'])
    return out


if __name__=='__main__':
    a=[];b=[]
    for n in sys.argv[1:]:
        r=audit(n)
        a.extend(r['stance']);b.extend(r['imu'])
        print(n,r['hz'],[r[k]['no_truth_alerts'] for k in ('original','filter')],
              '5',*(round(r[k][4]['at_543'][1],3) for k in ('stance','imu')))
        Path('reports',n+'.imu.json').write_text(json.dumps(r,indent=2,allow_nan=False))
    for k,group in [('stance',a),('imu',b)]:
        s=summary(group)
        print(k,{t:(round(v,3) if isinstance(v,float) else v) for t,v in s.items()})
