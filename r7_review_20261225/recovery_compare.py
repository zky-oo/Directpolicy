"""Summarise the four review arms as repeated measurements of a single event."""
import json,sys
from pathlib import Path
import numpy as np
from pose_score import summarize

def compare(names):
    d={k:Path('runs')/k for k in names}
    rows={k:json.loads((v/'recovery.json').read_bytes())['rows'] for k,v in d.items()}
    flags=['switch','survived','load','progress','recovered','continued']
    out={'groups':{},'pairs':{}}
    for k,rr in rows.items():
        out['groups'][k]={'all':summarize(rr),'fit':summarize([r for r in rr if r['right_fit']]),
             'other':summarize([r for r in rr if not r['right_fit']]),
             'short':sum(not r['observed'] for r in rr),
             'pre_swap_termination':sum(not r['survived'] and not r['switch'] for r in rr)}
    anchor=names[0]
    x=dict(np.load(d[anchor]/'ticks.npz'))
    with np.load(d[anchor]/'scene.npz') as p:
        grid=p['grid'];sched=p['schedule']
    for name in names[1:]:
        y=dict(np.load(d[name]/'ticks.npz'))
        with np.load(d[name]/'scene.npz') as p:
            assert np.array_equal(grid,p['grid']) and np.array_equal(sched,p['schedule'])
        n=len(rows[name])
        keys=[('root',0),('feet',0),('force',0),('post',0),('root',1),('out_first',1),('sent',0)]
        same=np.stack([(x[k][i]==y[k][i]).reshape(n,-1).all(-1) for k,i in keys]).all(0)
        a=x['state'][0];b=y['state'][0]
        assert np.array_equal(a[:,:67],b[:,:67]) and np.array_equal(a[:,96:],b[:,96:])
        pair={'pre_physics':int(same.sum()),'n':n,'full_state':int((a==b).all(-1).sum())}
        for f in flags:
            u,v=[np.array([r[f] for r in rows[k]]) for k in [anchor,name]]
            pair[f]={'gain':int((v&~u).sum()),'loss':int((u&~v).sum()),'both':int((u&v).sum()),
                     'net_pp':float(100*(v.sum()-u.sum())/n)}
        out['pairs'][anchor+'_'+name]=pair
    return out

if __name__=='__main__':
    names=sys.argv[1:]
    s=compare(names)
    dst=Path('reports')/('_'.join(names)+'.json')
    dst.write_text(json.dumps(s,indent=2))
    for k,r in s['pairs'].items():print(k,r['pre_physics'],r['full_state'],r['switch'],r['survived'])
