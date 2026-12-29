"""Pair an intervention at a declared decision, preserving early physical mismatches."""
from pathlib import Path
import sys,json
import numpy as np
from course_score import course
from heading import HeadingHold


def load(d):
    cfg=json.loads((d/'config.json').read_bytes())
    result=json.loads((d/'result.json').read_bytes())
    with np.load(d/'ticks.npz') as f:x=dict(f)
    with np.load(d/'scene.npz') as f:scene={k:f[k] for k in ('initial','grid','schedule','levels')}
    return cfg,result.get('actor_sha256',result['actual_ckpt_sha256']),x,scene,course(x,result)


def check_line(d):
    cfg,sha,x,_,metrics=load(d)
    assert cfg['loop'] and cfg['lateral_gain']==.25 and not cfg['pose']
    count=0
    peak=0.
    for i in range(len(metrics['rows'])):
        hold=HeadingHold(.25)
        n=int(x['live'][:,i].sum())
        out=np.stack([hold.step(x['req'][k,i],x['estimate'][k,i],True,x['odom'][k,i]) for k in range(n)])
        if cfg.get('lateral_phase'):
            from approach import CUT
            start,stop=(0,CUT) if cfg['lateral_phase']=='tail' else (CUT,n)
            yaw=HeadingHold()
            standard=np.stack([yaw.step(x['req'][k,i],x['estimate'][k,i]) for k in range(n)])
            out[start:stop]=standard[start:stop]
        peak=max(peak,float(abs(out-x['cmd'][:n,i]).max()))
        count+=n
    assert peak<1.e-6
    return dict(ticks=count,max_rate_diff=peak)


def diff(u,v):
    plus=(~u)&v
    minus=u&(~v)
    return dict(base=int(u.sum()),test=int(v.sum()),gain=int(plus.sum()),loss=int(minus.sum()),
               flips=int((u^v).sum()),net=int(v.sum()-u.sum()),gained=(np.flatnonzero(plus)+1).tolist(),
               lost=(np.flatnonzero(minus)+1).tolist())


def pair(base,test,k):
    c,s,x,e,a=load(Path('runs')/base)
    c1,z,y,f,b=load(Path('runs')/test)
    changing_actor=s!=z
    if changing_actor:
        assert {c['policy'],c1['policy']}=={'s400','plus'}
        for key in ('loop','trim','gain','cap','lateral_gain','warm','warm_seed','seed','pose','n','seconds'):
            assert c.get(key)==c1.get(key)
        # A full ten-state observation is first available on the tenth decision.
        assert k==9
        for group in (x,y):
            start=np.flatnonzero((group['raw']!=group['raw'][0]).any((1,2)))[0]
            assert start==k
    else:
        assert c.get('trim')==c1.get('trim')
    for field in e:np.testing.assert_array_equal(e[field],f[field])
    prefix={}
    outcomes={'cmd','student_cmd','post','sent','target','raw','bad','height'}
    if changing_actor:outcomes.difference_update(('cmd','student_cmd'))
    if c.get('shadow')!=c1.get('shadow'):
        # The switch itself changes the selected bank on the decision tick.
        # Check both alternative banks on that tick, not the branch's output.
        assert {c['shadow'],c1['shadow']}=={'keep','switch'}
        outcomes.update(('slots','age','cache_n','oldest'))
    # Do not compare the effects of a treatment when deciding which initial conditions match.
    for field in ['root','feet','force','state','valid','estimate','odom','req','scheduled','live',
                  'slots','age','oldest','distance','cache_n','cmd','post','sent','target','raw','bad','height',
                  'student_cmd','old_slots','new_slots']:
        if field not in x:continue
        end=k if field in outcomes else k+1
        mask=x[field][:end]!=y[field][:end]
        ids=np.flatnonzero(mask.reshape(end,a['n'],-1).any((0,2)))
        if len(ids):prefix[field]=(ids+1).tolist()
    ok=np.ones(a['n'],bool)
    for ids in prefix.values():ok[np.array(ids)-1]=False
    scores={}
    for field in ('passed','tail_pass','survived','whole_tracking'):
        u,v=[np.array([r[field] for r in g['rows']],bool) for g in (a,b)]
        scores[field]=diff(u,v)
        scores[field+'_matched']=diff(u&ok,v&ok)
    result=dict(base=base,test=test,cut=k,n=a['n'],matched=int(ok.sum()),mismatches=prefix,
                missing=(np.flatnonzero(~ok)+1).tolist(),scores=scores)
    if changing_actor:
        result.update(actors=[c['policy'],c1['policy']],weight_hashes=[s,z],
                      first_prediction_changed=int((x['raw'][k]!=y['raw'][k]).any(1).sum()))
    return result


if __name__=='__main__':
    for case in sys.argv[1:]:
        base,test,k=case.split(',')
        pair_stats=pair(base,test,int(k))
        dest=Path('reports')/(base+'_'+test+'.course_pair.json')
        dest.write_text(json.dumps(pair_stats,allow_nan=False,indent=2))
        print(base,test,pair_stats['matched'],*[pair_stats['scores']['passed'][k] for k in
              ('base','test','gain','loss','flips','net')],pair_stats['scores']['survived']['lost'])
