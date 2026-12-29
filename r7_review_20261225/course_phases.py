"""Find the first loss of a straight course relative to either real starting frame."""
from pathlib import Path
import json,sys
from collections import Counter
import numpy as np
from acceptance import yaw


def first(mask,start=0):
    x=np.flatnonzero(mask)
    return int(x[0]+start) if len(x) else None


def limits(root,post,ref,entry,exit_):
    p=root[ref]
    angle=yaw(p[3:7])
    x=post[ref:]
    lat=(x[:,1]-p[1])*np.cos(angle)-(x[:,0]-p[0])*np.sin(angle)
    dev=np.degrees(np.unwrap(np.r_[angle,yaw(x[:,3:7])])[1:]-angle)
    iy=first(abs(lat)>.50,ref)
    ia=first(abs(dev)>20.,ref)
    bad=first((abs(lat)>.50)|(abs(dev)>20.),ref)
    what=None if bad is None else 'both' if iy==ia else 'heading' if bad==ia else 'lateral'
    where=None
    if bad is not None:
        px=post[bad,0]
        where='approach' if px<entry else 'flight' if px<=exit_ else 'apron'
    return dict(first=bad,what=what,zone=where,yaw_tick=ia,lateral_tick=iy,
                peak_y=float(abs(lat).max()),peak_yaw=float(abs(dev).max()))


def phases(name):
    d=Path('runs',name)
    a=json.loads(Path('reports',name+'.field.json').read_bytes())
    cut=json.loads((d/'result.json').read_bytes()).get('score_from',0)
    course=json.loads(Path('reports',name+'.course.json').read_bytes()) if cut else a
    with np.load(d/'ticks.npz') as f:
        x={k:f[k] for k in ('root','post','live','odom','cmd','estimate','bad')}
    rows=[]
    for i,(row,c) in enumerate(zip(a['rows'],course['rows'])):
        n=int(x['live'][:,i].sum())
        root,post=x['root'][:n,i],x['post'][:n,i]
        p,q=row['entry'],row['exit']
        enter=first(post[:,0]>=p);exit_=first(post[:,0]>q)
        start=limits(root,post,0,p,q)
        local=limits(root,post,cut,p,q) if n>cut else None
        at_cut=None
        if cut and n>cut:
            heading=float(yaw(root[cut,3:7]))
            y=float(root[cut,1]-root[0,1])
            dist=post[cut:,0].astype(float)-root[cut,0]
            lat=post[cut:,1].astype(float)-root[cut,1]
            rotate=lat*np.cos(heading)-dist*np.sin(heading)
            at_cut=dict(y_m=y,yaw_deg=float(np.degrees(heading)),x_margin_m=float(p-root[cut,0]),
                        peak_after_translation=float(abs(lat).max()),
                        peak_after_rotation=float(abs(rotate+y).max()),
                        peak_before=float(np.max(abs(post[:cut,1]-root[0,1]))))
        if local:assert row['limit_tick']==local['first']
        np.testing.assert_allclose([c['peak_y'],c['peak_yaw']],[start['peak_y'],start['peak_yaw']],atol=1.e-5)
        event=start['first']
        feedback=None
        if event is not None:
            k=event
            feedback=dict(yaw=float(np.degrees(x['estimate'][k,i])),
                    y=float(root[k,1]-root[0,1]),estimated_y=float(x['odom'][max(k-1,0),i,1]),
                    yaw_command=float(x['cmd'][k,i,2]))
        rows.append(dict(scene=i+1,level=row['level'],passed=c['passed'],tail_pass=row['passed'],
                        entered=enter,exited=exit_,full=start,tail=local,at_first=feedback,at_cut=at_cut,
                        first_stall_tick=cut+row['first_stall']-1 if row.get('first_stall') is not None else None,
                        terminal_tick=first(x['bad'][:n,i]),last_xy=post[-1,:2].tolist(),
                        terminated=not row['survived'],termination=row['termination']))
    return dict(name=name,n=len(rows),score_from=cut,
        first_zone=dict(Counter(r['full']['zone'] or 'none' for r in rows)),
        first_kind=dict(Counter(r['full']['what'] or 'none' for r in rows)),
        early=sum(r['full']['first'] is not None and r['full']['first']<cut for r in rows),
        hidden=sum(r['tail_pass'] and not r['passed'] for r in rows),rows=rows)


if __name__=='__main__':
    for name in sys.argv[1:]:
        q=phases(name)
        print(name,q['first_zone'],q['first_kind'],q['early'],q['hidden'])
        Path('reports',name+'.phases.json').write_text(json.dumps(q,indent=2,allow_nan=False))
