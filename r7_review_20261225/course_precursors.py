"""Inspect signals available up to the decision preceding the first route violation."""
from pathlib import Path
import sys,json
import numpy as np
from acceptance import yaw,kinematics,W,DT
from course_phases import first
from heading import course_command


def trace(x,i,row,cfg,cut):
    n=int(x['live'][:,i].sum())
    def vec(k):return x[k][:n,i]
    root=vec('root')
    angle,dx,_=kinematics(root,vec('post'),vec('feet'))
    rel=np.unwrap(angle)-angle[0]
    q=root[:,3:7].astype(float)
    tilt=np.degrees(np.arccos(np.clip(1-2*(q[:,:2]**2).sum(1)/(q**2).sum(1),-1,1)))
    v=root[:,:2].astype(float)-root[0,:2]
    y=v[:,1]*np.cos(angle[0])-v[:,0]*np.sin(angle[0])
    est=vec('odom')[:,1]
    err=np.abs(est-y)
    # Keep the original one-tick delay for cross-track displacement.
    weight=cfg.get('lateral_gain',0.)
    if cfg.get('lateral_phase')=='tail':weight=weight*(np.arange(n)>=cut)
    if cfg.get('lateral_phase')=='approach':weight=weight*(np.arange(n)<cut)
    ideal=course_command(vec('req'),rel,offset_y=np.r_[0.,y[:-1]],lateral_gain=weight)
    actual=vec('cmd')[:,2]
    diff=np.abs(ideal[:,2]-actual)
    first_bad=row['full']['first']
    end=n if first_bad is None else first_bad+1
    def at(k):
        if k is None:return None
        denom=DT*vec('scheduled')[k-W:k,0].sum(dtype=float) if k>=W else 0.
        return dict(tick=k,y=float(y[k]),sensed=float(est[k]),tilt=float(tilt[k]),
                    heading=float(np.degrees(rel[k])),command=float(actual[k]),ideal=float(ideal[k,2]),
                    prior_progress=float(dx[k-W:k].sum()/denom) if denom>0 else None)
    t=first(tilt>13.)
    # The stored height is post-step. Only k-1 is available to decision k.
    h=first(vec('height')[:-1]<.56,1)
    return dict(scene=i+1,level=row['level'],passed=row['passed'],terminated=row['terminated'],n=n,
                first_route_post=first_bad,first_route_kind=row['full']['what'],
                first_tilt=t,first_height=h,first_slow_post=row['first_stall_tick'],
                pre_tilt=t is not None and t<end,pre_height=h is not None and h<end,
                pre_route_peak_y_error=float(err[:end].max()),peak_y_error=float(err.max()),
                pre_route_peak_rate_diff=float(diff[:end].max()),peak_rate_diff=float(diff.max()),
                entry=at(row['entered']),last_decision_before_violation=at(first_bad),tilt_onset=at(t))


def summary(rows):
    out=dict(n=len(rows),tilt=sum(r['pre_tilt'] for r in rows),height=sum(r['pre_height'] for r in rows))
    if rows:
        for k in ('pre_route_peak_y_error','peak_y_error','pre_route_peak_rate_diff','peak_rate_diff'):
            v=[r[k] for r in rows]
            out[k]=[float(np.median(v)),max(v)]
    return out


def measure(name):
    d=Path('runs')/name
    p=json.loads(Path('reports',name+'.phases.json').read_bytes())
    cfg=json.loads((d/'config.json').read_bytes())
    assert cfg['loop'] and not cfg.get('curvature') and not cfg['pose']
    with np.load(d/'ticks.npz') as z:
        x={k:z[k] for k in ('live','root','post','feet','odom','req','cmd','scheduled','height')}
    rows=[trace(x,i,row,cfg,p['score_from']) for i,row in enumerate(p['rows'])]
    sections=json.loads(Path('reports',name+'.field.json').read_bytes())['rows']
    with np.load(d/'scene.npz') as z:
        grid=z['grid']
        h,v,b=float(z['hs']),float(z['vs']),int(z['border'])
        for r,section,org in zip(rows,sections,z['origins']):
            x0=b+round(section['entry']/h)
            y0=b+round(float(org[1])/h)
            drops=-np.diff(grid[x0:x0+80,y0].astype(float))*v
            assert drops[0]>0
            r.update(entry_drop_m=float(drops[0]),tread_m=int(np.flatnonzero(drops>0)[1])*h)
    l8=[r for r in rows if r['level']==8]
    return dict(name=name,all=summary(rows),passed=summary([r for r in rows if r['passed']]),
                l8=summary(l8),l8_passed=summary([r for r in l8 if r['passed']]),
                terminated=summary([r for r in rows if r['terminated']]),
                limit=summary([r for r in rows if r['first_route_post'] is not None]),rows=rows)


if __name__=='__main__':
    for name in sys.argv[1:]:
        r=measure(name)
        Path('reports',name+'.precursors.json').write_text(json.dumps(r,indent=2,allow_nan=False))
        print(name,[(r[k]['n'],r[k]['tilt'],r[k]['height']) for k in ('passed','limit','terminated')])
