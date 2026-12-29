"""Compare one causal 75-interval progress window at a time on the same path.
The final post-state has no matching online odometry sample. Exclude only the
last interval in the paired audit. The original physical score is unchanged.
"""
import sys,json
from pathlib import Path
import numpy as np
from acceptance import W,DT,yaw,kinematics
from route_control import SCORE,RESTART,RESCUE


def windows(vector):
    c=np.r_[0.,np.cumsum(vector,dtype=float)]
    return c[W:]-c[:-W]


def first(mask,start):
    k=np.flatnonzero(mask)
    return None if not len(k) else int(k[0])+start


def ratios(x,i,start,n):
    def v(k):return x[k][start:n,i]
    req=v('scheduled')
    assert np.all(req[:,0]>=np.float32(.45)) and not req[:,1:].any()
    root=v('root')
    heading,dx,gap=kinematics(root,v('post'),v('feet'))
    u=v('estimate')[:-1]
    body=np.stack([np.cos(u),np.sin(u)],1)
    odm=(np.diff(v('odom')[:,:2],axis=0)*body).sum(1)
    den=windows(req[:-1,0])*DT
    physical=windows(dx[:-1])/den
    measured=windows(odm)/den
    return physical,measured


def audit(name):
    d=Path('runs',name)
    with np.load(d/'ticks.npz') as z:
        x={k:z[k] for k in ('root','post','feet','live','odom','estimate','scheduled')}
    mixed=json.loads((d/'mixed.json').read_bytes())
    rows=[]
    for i,row in enumerate(mixed['rows']):
        n=int(x['live'][:,i].sum())
        item=dict(scene=i+1,level=row['level'],ticks=n,complete=row['survived'],windows=0)
        rows.append(item)
        if n<=RESCUE:continue
        a,b=ratios(x,i,SCORE,n)
        assert len(a)==n-RESCUE
        np.testing.assert_allclose([min(a),min(b)],[row['windows']['min_truth'],row['windows']['min_odometry']])
        t=a<.35
        s=b<.35
        bad=np.flatnonzero(t|s)
        peak=int(np.abs(a-b).argmax())
        q=yaw(x['root'][RESTART:n,i,3:7])
        angle=np.rad2deg(np.unwrap(q)-q[0])
        item.update(windows=len(a),first_truth=first(t,RESCUE),first_estimate=first(s,RESCUE),
                    first_both=first(t&s,RESCUE),first_heading=first(abs(angle)>20.,RESTART),
                    slow=int(t.sum()),detected=int(s.sum()),both=int((t&s).sum()),
                    truth_only=int((t&~s).sum()),estimate_only=int((~t&s).sum()),
                    at_543=[float(a[0]),float(b[0])],yaw_543=float(angle[RESCUE-RESTART]),
                    truth_min=float(min(a)),estimate_min=float(min(b)),
                    peak_tick=RESCUE+peak,peak_pair=[float(a[peak]),float(b[peak])])
    return dict(name=name,all=totals(rows),complete=totals([r for r in rows if r['complete']]),rows=rows)


def totals(rows):
    keys=('windows','slow','detected','both','truth_only','estimate_only')
    out=dict(n=len(rows),observed=sum(r['windows']>0 for r in rows),
             **{k:sum(r.get(k,0) for r in rows) for k in keys})
    eligible=[r for r in rows if r['windows']]
    out.update(truth_runs=sum(r['slow']>0 for r in eligible),
               estimate_runs=sum(r['detected']>0 for r in eligible),
               both_runs=sum(r['both']>0 for r in eligible),
               no_truth_alerts=sum(r['detected']>0 and r['slow']==0 for r in eligible),
               truth_missed=sum(r['slow']>0 and r['both']==0 for r in eligible),
               truth_at_cut=sum(r['at_543'][0]<.35 for r in eligible),
               estimate_at_cut=sum(r['at_543'][1]<.35 for r in eligible))
    return out


if __name__=='__main__':
    rows=[]
    for name in sys.argv[1:]:
        r=audit(name)
        Path('reports',name+'.progress.json').write_text(json.dumps(r,indent=2,allow_nan=False))
        rows.extend(r['rows'])
        print(name,[k['scene'] for k in r['rows'] if k.get('slow')],
              [k['scene'] for k in r['rows'] if k.get('detected') and not k.get('slow')],
              [k['scene'] for k in r['rows'] if k['windows'] and k['at_543'][1]<.35])
    print('all',totals(rows))
    print('complete',totals([r for r in rows if r['complete']]))
