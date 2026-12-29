"""Validate the commanded treatment, compare before intervention and write matched scores."""
import sys,json
from pathlib import Path
import numpy as np
from acceptance import grade
from heading import course_command
from collections import Counter


def read(d):
    d=Path(d)
    with np.load(d/'ticks.npz',allow_pickle=False) as f:
        x={k:f[k] for k in ('root','post','feet','force','scheduled','cmd','live','height','state','target','sent','raw','estimate','req','weight','offset_y') if k in f}
    r=json.loads((d/'result.json').read_bytes())
    with np.load(d/'scene.npz',allow_pickle=False) as f:
        scene={k:f[k] for k in ('grid','schedule')}
    return x,grade(x,r),scene,r.get('actor_sha256',r['actual_ckpt_sha256'])


def compare(path,base):
    x,score,scene,sha=read(path)
    y,zero,scene0,sha0=read(base)
    assert sha==sha0 and all(np.array_equal(a,scene0[k]) for k,a in scene.items())
    treated='estimate' in x and json.loads((Path(path)/'config.json').read_bytes())['loop']
    if treated:
        cfg=json.loads((Path(path)/'config.json').read_bytes())
        expected=course_command(x['req'],x['estimate'],gain=cfg.get('gain',.5),cap=cfg.get('cap',.28),
                                offset_y=x.get('offset_y',0.),lateral_gain=cfg.get('lateral_gain',0.))
        if cfg.get('curvature'):
            expected[:,:,2]=x['req'][:,:,2]+x['weight']*(expected[:,:,2]-x['req'][:,:,2])
        assert np.allclose(expected[x['live']],x['cmd'][x['live']],atol=1e-6,rtol=0.)
    changes=[]
    for i,(a,b) in enumerate(zip(zero['rows'],score['rows'])):
        t=min(int(x['live'][:,i].sum()),int(y['live'][:,i].sum()))
        m=np.flatnonzero((x['cmd'][:t,i]!=y['cmd'][:t,i]).any(1))
        k=int(m[0]) if m.size else t
        match=all(np.array_equal(x[key][:k,i],y[key][:k,i]) for key in
                  ['root','post','feet','force','target','sent','state'])
        if k<t:
            match &= all(np.array_equal(x[key][k,i],y[key][k,i]) for key in ('root','state','force','feet'))
        s='kept' if a['passed'] and b['passed'] else 'gain' if b['passed'] else 'loss' if a['passed'] else 'fail'
        def delta(key):
            return b[key]-a[key] if a[key] is not None and b[key] is not None else None
        changes.append(dict(scene=i+1,prefix=bool(match),first_cmd=k,change=s,
                        dy=delta('peak_y'),dyaw=delta('peak_yaw'),
                        forward=delta('forward'),switches=delta('switches')))
    return dict(name=str(path),baseline=str(base),matched=sum(z['prefix'] for z in changes),
                counts=dict(Counter(z['change'] for z in changes)),zero=zero,test=score,pairs=changes)

if __name__=='__main__':
    a,b=sys.argv[1:3]
    val=compare(a,b)
    out=Path('reports')
    out.mkdir(exist_ok=True)
    dest=out/(Path(a).name+'_'+Path(b).name+'.json')
    dest.write_text(json.dumps(val,allow_nan=False,indent=2))
    print(dest,val['matched'],val['counts'])
    for g in ('zero','test'):
        print(g,{k:v for k,v in val[g].items() if k!='rows'})
