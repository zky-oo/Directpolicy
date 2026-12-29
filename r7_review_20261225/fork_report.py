"""Separate exact common-prefix interventions from same-scene results."""
import sys,json
from pathlib import Path
import numpy as np
from pose_score import score,summarize
from acceptance import kinematics


def read(path):
    return json.loads(path.read_bytes())


def compare(name):
    d=Path('runs')/name
    cfg=read(d/'config.json')
    base='poseS' if cfg['policy']=='s400' else 'poseF'
    source=Path('runs')/base
    is_take=cfg['take_at'] is not None
    cut=cfg['take_at'] if is_take else cfg['swap_at']
    with np.load(d/'ticks.npz') as f:x=dict(f)
    with np.load(source/'ticks.npz') as f:y=dict(f)
    with np.load(d/'scene.npz') as a,np.load(source/'scene.npz') as b:
        for k in ('grid','initial','levels','origins'):np.testing.assert_array_equal(a[k],b[k])
        np.testing.assert_array_equal(a['schedule'][:cut+1],b['schedule'][:cut+1])
    if is_take:
        from collect_index import difficult
        flags=np.array([difficult(x,i,cut) for i in range(cfg['n'])])
        assert not x['teacher'][:cut].any() and x['teacher'][cut:].all()
        post=score(d,start=cut,include=flags,stop=cut+150)
        physical=score(d,start=cut+2,include=flags,stop=cut+152)
        for step,half,source_step in [(cut+1,'out_first',cut-1),(cut+1,'out_last',cut),
                                     (cut+2,'out_first',cut),(cut+2,'out_last',cut+1)]:
            idx=flags&x['live'][step]
            np.testing.assert_allclose(x[half][step,idx],x['target'][source_step,idx],atol=1e-6)
        first_motion=[]
        for i in np.flatnonzero(flags):
            _,_,gap=kinematics(x['root'][:cut+2,i],x['post'][:cut+2,i],x['feet'][:cut+2,i])
            if gap[-1]<0:first_motion.append(int(i+1))
        with np.load(d/'index.npz') as f:picks=f['candidate4'][cut]
    else:
        np.testing.assert_array_equal(x['swapped'],np.arange(len(x['live']))>=cut)
    a=score(d,stop=150)['rows'];b=read(source/'recovery.json')['rows']
    same=[]
    for i,(r,s) in enumerate(zip(a,b)):
        fields=['root','feet','force','state','scheduled','cmd','odom','estimate','live']
        if is_take:
            fields+=['student_target','teacher_cmd']
            # A different teacher is run in parallel before takeover. Its unused
            # prediction is the treatment, never part of the student's past actions.
            if not cfg.get('teacher_actor'):fields+=['teacher_target']
        match=all(np.array_equal(x[k][:cut+1,i],y[k][:cut+1,i]) for k in fields)
        match &= all(np.array_equal(x[k][:cut,i],y[k][:cut,i]) for k in
                     ('raw','target','post','sent','out_first','out_last','height','bad'))
        same.append(match)
    def compare_rows(ids):
        stats={}
        for k in ('survived','switch','load','progress','recovered','continued'):
            left=np.array([b[i][k] for i in ids],bool)
            right=np.array([a[i][k] for i in ids],bool)
            stats[k]=dict(before=int(left.sum()),after=int(right.sum()),gain=int((right&~left).sum()),loss=int((left&~right).sum()))
        return dict(n=len(ids),**stats)
    aim=[i for i,r in enumerate(a) if r['pose']==1741]
    names={'all':list(range(len(a))),'focus':aim}
    full={}
    for k,ii in names.items():
        full[k]=compare_rows(ii)
        full[k+'_matched']=compare_rows([i for i in ii if same[i]])
    result=dict(run=name,source=base,tick=cut,**full,misses=[i+1 for i,v in enumerate(same) if not v])
    if is_take:
        result['teacher_actor']=cfg.get('teacher_actor') or 'accepted'
        result['teacher_sha256']=read(d/'scores.json')['teacher_sha256']
        # Three-second survival is scored relative to the takeover. The original
        # comparator ran for three seconds from reset. Keep the common horizon separate.
        result['common_3s_survival']=int(x['live'][149].sum()-x['bad'][149,x['live'][149]].sum())
        result['after']=post
        result['physical']=physical
        result['swapped_before_actuation']=first_motion
        result['focus_physical']=summarize([r for r in physical['rows'] if r['scene']-1 in aim])
        result['focus_after']=summarize([r for r in post['rows'] if r['scene']-1 in aim])
        result['eligible']=(np.flatnonzero(flags)+1).tolist()
        result['onset']=(np.flatnonzero(picks)+1).tolist()
        result['qualified']=[r['scene'] for r,s in zip(post['rows'],physical['rows'])
                    if r['recovered'] and r['continued'] and s['recovered'] and s['continued']
                    and picks[r['scene']-1] and r['scene'] not in first_motion]
    return result


if __name__=='__main__':
    for n in sys.argv[1:]:
        r=compare(n)
        Path('reports',n+'.fork.json').write_text(json.dumps(r,indent=2,allow_nan=False))
        print(n,len(r['misses']),r['all']['survived'],r['focus_matched']['n'],r['focus']['survived'],
              r['focus']['switch'],r.get('focus_after',''))
