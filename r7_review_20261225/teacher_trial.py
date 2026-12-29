"""Frozen-teacher counterfactuals. Never use a shadow prediction as an applied action."""
from pathlib import Path
import json,sys
import numpy as np
from pose_score import score
from course_compare import diff

METRICS=('survived','switch','load','stable','progress','recovered','continued','joint')


def read(p):
    return json.loads(Path(p).read_bytes())


def ids(mask):
    return (np.flatnonzero(mask)+1).tolist()


def flags(rows,key):
    if key=='joint':return flags(rows,'recovered')&flags(rows,'continued')
    return np.array([row[key] for row in rows],bool)


def from_ids(scenes,n):
    return np.isin(np.arange(1,n+1),scenes)


def paired(x,y,subset):
    return dict(n=int(subset.sum()),**{k:diff(flags(x,k)&subset,flags(y,k)&subset) for k in METRICS})


def compare_prefix(a,b,cut):
    for file,keys in [('scene',('grid','initial','levels','origins','schedule')),
                      ('placement',('source','world','clearance','time','right_support','contact'))]:
        with np.load(a/(file+'.npz')) as x,np.load(b/(file+'.npz')) as y:
            for k in keys:np.testing.assert_array_equal(x[k],y[k])
    before=['root','state','feet','force','valid','live','scheduled','req','cmd','estimate','odom',
            'student_cmd','teacher_cmd','student_target']
    past=['out_first','out_last','target','sent','post','bad','height','teacher']
    if cut:
        before+=['slots','age','latest','action4','fused4','pre_height','raw']
    gaps={}
    with np.load(a/'ticks.npz') as x,np.load(b/'ticks.npz') as y:
        n=x['live'].shape[1]
        for k in before+past:
            count=cut+int(k in before)
            if count==0:continue
            changed=(x[k][:count]!=y[k][:count]).reshape(count,n,-1).any((0,2))
            if changed.any():gaps[k]=ids(changed)
        for z in (x,y):
            np.testing.assert_array_equal(z['cmd'][z['live']],z['teacher_cmd'][z['live']])
            assert not z['teacher'][:cut].any() and z['teacher'][cut:].all()
            active=z['live'][cut]
            np.testing.assert_array_equal(z['target'][cut,active],z['teacher_target'][cut,active])
            for at,field in ((cut+1,'out_last'),(cut+2,'out_first')):
                use=z['live'][at]
                np.testing.assert_allclose(z[field][at,use],z['teacher_target'][cut,use],atol=1e-6)
        if cut:np.testing.assert_array_equal(x['at'][:cut+1],y['at'][:cut+1])
    missed=sorted(set().union(*gaps.values()))
    return dict(cut=cut,matched=n-len(missed),misses=missed,fields=gaps)


def get_teacher(p):
    hashes=read(p/'scores.json')
    key=hashes.get('teacher_sha256',hashes['actor_sha256'])
    cfg=read(p/'config.json')
    candidates=read('reports/teacher_candidates.json')
    source=next(v for v in candidates if v['sha256']==key)
    role=cfg.get('teacher_actor')
    assert all(source['same'].values())
    assert ('ee_'+role+'-') in source['name'] if role else source['name']=='accepted'
    return key,hashes['actual_ckpt_sha256']


def comparison(name):
    b=Path('runs',name)
    cfg=read(b/'config.json')
    cut=cfg.get('take_at') or 0
    assert cut in (0,10)
    a=Path('runs','take10' if cut else 'poseT')
    old=get_teacher(a)
    new=get_teacher(b)
    assert old[1]==new[1]
    base=read(a/'config.json')
    for key in ('teacher_history','hold'):
        assert bool(cfg.get(key))==bool(base.get(key))
    for key in ('seed','policy','loop','gain','cap','n','tread','pose','take_at'):
        assert cfg.get(key)==base.get(key),(key,cfg.get(key),base.get(key))
    prefix=compare_prefix(a,b,cut)
    rows,other=[score(p,stop=150)['rows'] for p in (a,b)]
    n=len(rows)
    matched=~from_ids(prefix['misses'],n)
    sets=dict(all=np.ones(n,bool),focus=np.array([r['pose']==1741 for r in rows]),
              hard17=from_ids(read('reports/rescue_pairs.json')['matched']['scenes'],n),
              supported=np.array([r['right_fit'] and r['early_r'] and not r['early_l'] for r in rows]))
    # Contact during the first 100 ms is observed after a direct switch.
    # Do not treat this stratum as a randomized or pre-treatment comparison.
    if not cut:sets.pop('supported')
    result=dict(base=a.name,test=name,teacher_base=old[0],teacher_test=new[0],student=old[1],
                prefix=prefix,reset={},scenes={})
    if cut:
        forks=[read('reports/'+p.name+'.fork.json') for p in (a,b)]
        u,v=[from_ids(f['eligible'],n) for f in forks]
        assert not (matched&(u^v)).any()
        sets['common_risk']=u&v
        result['eligible']=[ids(u),ids(v)]
        # Locate onset and actual post-delay windows without changing their denominators.
        for origin in ('after','physical'):
            tr=[{r['scene']:r for r in f[origin]['rows']} for f in forks]
            result[origin]={}
            for key,mask in sets.items():
                same=mask&matched&u&v
                arrays=[[d.get(i+1,{k:False for k in METRICS}) for i in range(n)] for d in tr]
                result[origin][key]=paired(*arrays,same)
        student=score(Path('runs/poseF'),stop=150)['rows']
        usable=matched&u&v&~from_ids(forks[0]['misses']+forks[1]['misses'],n)
        dual=usable&from_ids(forks[1]['qualified'],n)
        result['dual_window_candidates']=ids(dual)
        result['new_recovery_vs_student']=ids(dual&flags(other,'joint')&~flags(student,'joint'))
        result['new_recovery_vs_accepted']=ids(dual&flags(other,'joint')&~flags(rows,'joint'))
        result['dual_window_comparison']=diff(usable&from_ids(forks[0]['qualified'],n),dual)
    for key,mask in sets.items():
        result['scenes'][key]=ids(mask)
        result['reset'][key]=paired(rows,other,mask)
        result['reset'][key+'_matched']=paired(rows,other,mask&matched)
    return result


if __name__=='__main__':
    for name in sys.argv[1:]:
        result=comparison(name)
        Path('reports',name+'.teachers.json').write_text(json.dumps(result,indent=2,allow_nan=False))
        print(name,result['prefix']['matched'],[(k,[v[m]['test'] for m in METRICS])
              for k,v in result['reset'].items() if k in ('all','all_matched','hard17_matched','focus_matched')])
