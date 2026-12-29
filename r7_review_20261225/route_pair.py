"""Compare two archived-command episodes up to the planned intervention.
All scene numbers are one-based. Ticks are zero-based.
"""
from pathlib import Path
import json,sys
import numpy as np
from route_control import BRANCH,RESTART,N_TICKS,RESCUE
from course_compare import diff
from route_score import load


def first_by_lane(x,y):
    n=x.shape[1]
    changes=(x!=y).reshape(len(x),n,-1).any(-1)
    return np.where(changes.any(0),changes.argmax(0),len(x))


def pair(base,test):
    d,e=[Path('runs')/s for s in (base,test)]
    a,b=[json.loads((s/'mixed.json').read_bytes()) for s in (d,e)]
    u,ru,_,x=load(d)
    v,rv,_,y=load(e)
    assert a['actor']==b['actor'] and u['seed']==v['seed']
    assert ru['terrain']==rv['terrain'] and ru['xy']==rv['xy']
    if u.get('rescue') or v.get('rescue'):
        assert u['arm']==v['arm']=='stop' and u['release']==v['release']
        cut=RESCUE
    elif a['arm']!=b['arm']:
        assert not a['release'] and not b['release']
        cut=BRANCH
    else:
        cut=BRANCH if u.get('fork_at_entry') or v.get('fork_at_entry') else RESTART+1
    with np.load(d/'scene.npz') as g,np.load(e/'scene.npz') as h:
        for k in ('grid','initial','levels','origins'):np.testing.assert_array_equal(g[k],h[k])
        np.testing.assert_array_equal(g['schedule'][:cut],h['schedule'][:cut])
    with np.load(d/'branch.npz') as g,np.load(e/'branch.npz') as h:
        branch={k:np.all((g[k]==h[k]).reshape(a['n'],-1),axis=1) for k in g.files}
    # Include observations on the decision tick. The command, teacher preview,
    # plan, resulting actuation and physics on that tick are all downstream.
    pre=['live','state','valid','root','force','feet','odom','estimate','maps','age',
         'slots','oldest','cache_n','distance','noise','reanchor']
    post=['cmd','req','scheduled','post','target','raw','sent','bad','height','teacher','teacher_input',
          'teacher_cmd','teacher_target','student_cmd','student_target','offset_y','origin','reference',
          'encoded','fused4','raw4','out_first','out_last','input_cmd','drive','history','queue']
    first={k:first_by_lane(x[k],y[k]) for k in pre+post}
    starts=np.stack([first[k]>=cut+int(k in pre) for k in pre+post])
    identical=starts.all(0)&np.stack(list(branch.values())).all(0)&x['live'][cut]&y['live'][cut]
    def field(group,k):return np.array([r[k] for r in group['rows']],bool)
    matched=identical & field(a,'entry_ok') & field(b,'entry_ok')
    scores={}
    for k in ('passed','survived','track_ok','axis_ok','event','both'):
        left,right=field(a,k),field(b,k)
        scores[k]=diff(left,right)
        scores[k+'_matched']=diff(left&matched,right&matched)
    rows=[]
    for i in range(len(matched)):
        rows.append(dict(scene=i+1,same_prefix=bool(identical[i]),matched=bool(matched[i]),
                branch_differences=[k for k,t in branch.items() if not t[i]],
                first_diff={k:int(v[i]) for k,v in first.items() if v[i]<N_TICKS},
                before=a['rows'][i]['passed'],after=b['rows'][i]['passed']))
    if v.get('inertial'):
        assert v['prefix']==base and u['release']==v['release']
        np.testing.assert_array_equal(x['scheduled'],y['scheduled'])
        np.testing.assert_array_equal(x['ready'],y['ready'])
        np.testing.assert_array_equal(x['feedback_enabled'],y['feedback_enabled'])
        for i,row in enumerate(rows):
            lengths=[int(t['live'][:,i].sum()) for t in (x,y)]
            row['live_lengths']=lengths
            row['equal_through_both']=bool(lengths[0]==lengths[1] and not row['branch_differences']
                                           and all(v[i]>=lengths[0] for v in first.values()))
            row['full_length_equal']=bool(row['equal_through_both'] and lengths[0]==N_TICKS
                                          and a['rows'][i]['survived'] and b['rows'][i]['survived'])
            row['observed_differences']={k:t for k,t in row['first_diff'].items() if t<min(lengths)}
    return dict(base=base,test=test,cut=cut,replay=[a.get('replay'),b.get('replay')],
                same=int(identical.sum()),matched=int(matched.sum()),
                matched_complete=int((matched&field(a,'survived')&field(b,'survived')).sum()),
                scores=scores,rows=rows)


if __name__=='__main__':
    for k in sys.argv[1:]:
        base,test=k.split(',')
        r=pair(base,test)
        Path('reports',base+'_'+test+'.mixed_pair.json').write_text(json.dumps(r,indent=2,allow_nan=False))
        print(base,test,r['same'],r['matched'],r['matched_complete'],r['scores']['passed'])
