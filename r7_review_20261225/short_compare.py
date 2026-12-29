"""Test how much a short, actual teacher prefix changes a student's outcome."""
import json,sys
from pathlib import Path
import numpy as np
from pose_score import score
from teacher_trial import ids,from_ids,read,paired
from acceptance import kinematics
from course_compare import diff
from delivery import observe


def open_trial(name):
    d=Path('runs',name)
    with np.load(d/'ticks.npz') as f:
        x=dict(f)
    return x,score(d,stop=150)['rows']


def equality(x,y,k,compare_student):
    # The first non-common decision is k. Keep the two outputs of the
    # unmodified queue up to and including half of the following tick.
    n=x['live'].shape[1]
    fields=['root','feet','force','state','cmd','scheduled','req','odom','estimate','valid',
            'teacher_cmd','teacher_target','student_cmd','live']
    if compare_student:fields+=['student_target','raw']
    if 'slots' in x and 'slots' in y:fields+=['slots','age','latest']
    if compare_student and 'fused4' in x and 'fused4' in y:fields+=['action4','fused4']
    counts={key:k+1 for key in fields}
    counts.update({key:k for key in ('post','target','height','sent','teacher','bad')})
    counts.update(out_first=k+2,out_last=k+1)
    misses={}
    for key,end in counts.items():
        if end==0:continue
        diff=(x[key][:end]!=y[key][:end]).reshape(end,n,-1).any((0,2))
        if diff.any():misses[key]=ids(diff)
    return ~from_ids(sorted(set().union(*misses.values())),n)&x['live'][k]&y['live'][k],misses


def progress(x,start,stop):
    # All groups, including the 150-tick controls, must be observed across
    # the same interval. Count every termination before the endpoint.
    live=x['live'][stop-1]&~x['bad'][stop-1]
    ratios=[None]*len(live)
    advanced=np.zeros(len(live),bool)
    for i in np.flatnonzero(live):
        def get(key):return x[key][start:stop,i]
        _,dx,_=kinematics(get('root'),get('post'),get('feet'))
        ratios[i]=float(dx.sum()/(.02*get('scheduled')[:,0].sum(dtype=float)))
        advanced[i]=ratios[i]>=.70
    return dict(survived=live,advanced=advanced,ratio=ratios)


def pairing(base,rows,x,sets,k,student):
    y,r=open_trial(base)
    same,gaps=equality(y,x,k,student)
    for a in (x,y):
        assert not a['bad'][:k,same].any()
    groups={}
    old,new=[progress(z,22,150) for z in (y,x)]
    common={}
    for tag,s in sets.items():
        groups[tag]=paired(r,rows,s)
        groups[tag+'_matched']=paired(r,rows,s&same)
        for key,mask in [(tag,s),(tag+'_matched',s&same)]:
            common[key]=dict(n=int(mask.sum()),**{v:diff(old[v]&mask,new[v]&mask)
                                                   for v in ('survived','advanced')})
    return dict(base=base,cut=k,matches=ids(same),mismatches=gaps,groups=groups,
                common_22_150=common,progress_before=old['ratio'],progress_after=new['ratio'])


def split_sources(loop):
    tag='locked' if loop else 'pose'
    labels=read('reports/qualified.json')['labels']
    return tag,sorted(i+1 for name,k,i in labels if name==tag+'T' and k==0)


def outcomes(r):
    return {k:r[k] for k in ('survived','load','progress','stable','ratio','recovered','continued','next_ratio')}


def labels():
    output=[]
    for loop in (False,True):
        tag,scenes=split_sources(loop)
        x,ref=open_trial(tag+'T')
        data=[]
        for suffix in ('S','F'):
            z,group=open_trial(tag+suffix)
            ok,gap=equality(x,z,0,suffix=='S')
            data.append((group,ok))
        for j in scenes:
            row=dict(scene=j,pose=ref[j-1]['pose'],teacher=outcomes(ref[j-1]),run=tag+'T')
            for label,(group,ok) in zip(('s400','plus'),data):
                row[label]=dict(matched=bool(ok[j-1]),**outcomes(group[j-1]))
            output.append(row)
    return dict(rows=output)


def audit(name):
    d=Path('runs',name)
    cfg=read(d/'config.json')
    k=cfg['prefix_length']
    tag,scenes=split_sources(cfg['loop'])
    who='S' if cfg['policy']=='s400' else 'F'
    actor=tag+who
    x,rows=open_trial(name)
    n=len(rows)
    src=read(Path('runs',actor,'scores.json'))
    ours=read(d/'scores.json')
    assert ours['actor_sha256']==src['actor_sha256']
    assert ours['teacher_sha256']==read(Path('runs',tag+'T','scores.json'))['actor_sha256']
    assert x['teacher'][:k].all() and not x['teacher'][k:].any()
    np.testing.assert_array_equal(x['target'][:k],x['teacher_target'][:k])
    np.testing.assert_array_equal(x['target'][k:],x['student_target'][k:])
    for delta,key in [(1,'out_last'),(2,'out_first')]:
        active=x['live'][delta:]
        np.testing.assert_allclose(x['target'][:-delta][active],x[key][delta:][active],atol=1e-6)
    sets=dict(all=np.ones(n,bool),onsets=from_ids(scenes,n),focus=np.array([r['pose']==1741 for r in rows]),
              hard17=from_ids(read('reports/rescue_pairs.json')['matched']['scenes'],n),
              critical=from_ids([4,12],n))
    comparisons=[pairing(actor,rows,x,sets,0,True),
                 pairing(tag+'T',rows,x,sets,k,who=='S')]
    if k==20:
        comparisons.append(pairing(name[:-2]+'4',rows,x,sets,4,True))
    after=[]
    j=k+2
    assert len(x['live'])==j+150
    delivery_out=progress(x,j,j+150)
    np.testing.assert_array_equal(delivery_out['survived'],[v['survived'] for v in read(d/'result.json')['rows']])
    for i,r in enumerate(rows):
        survived=bool(delivery_out['survived'][i])
        ratio=delivery_out['ratio'][i]
        after.append(dict(scene=i+1,pose=r['pose'],reset=outcomes(r),survived=survived,
                          delivered_progress=ratio,advanced=survived and ratio>=.7))
    delivery={key:dict(n=int(mask.sum()),survived=sum(v['survived'] for i,v in enumerate(after) if mask[i]),
                       advanced=sum(v['advanced'] for i,v in enumerate(after) if mask[i]))
              for key,mask in sets.items()}
    return dict(name=name,student=actor,cut=k,source_labels=scenes,controls=comparisons,
                actuation=observe(d,x),
                first_full_student_tick=k+2,delivery=delivery,rows=after)


if __name__=='__main__':
    if len(sys.argv)==1:
        a=labels()
        Path('reports/label_comparison.json').write_text(json.dumps(a,allow_nan=False,indent=2))
        print([(r['run'],r['scene'],r['s400']['matched'],r['plus']['matched']) for r in a['rows']])
    for run in sys.argv[1:]:
        a=audit(run)
        Path('reports',run+'.short.json').write_text(json.dumps(a,allow_nan=False,indent=2))
        m=a['controls'][0]['groups']['all']
        print(run,[(g['base'],len(g['matches'])) for g in a['controls']],
              [m[k]['test'] for k in ('survived','switch','load','progress','recovered','continued','joint')],
              a['delivery']['all'])
