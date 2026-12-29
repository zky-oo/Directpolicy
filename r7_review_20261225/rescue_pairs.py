"""Compare the same late-risk cohort at the common reset horizon.
Retain the much smaller set of verified positive takeovers separately.
"""
from pathlib import Path
import json
import numpy as np
from pose_score import score
from acceptance import kinematics
from collect_index import difficult


def read(path):
    return json.loads(Path(path).read_bytes())


def load(name):
    path=Path("runs",name)
    with np.load(path/"ticks.npz") as f:
        t={k:f[k] for k in ("state","feet","force","root","post","scheduled","live","out_first","out_last",
                             "target","teacher_target","cmd","estimate","odom","student_target","bad")}
    return t,score(path,stop=150)['rows']


def summarize(rows,ids):
    metrics=("survived","switch","load","stable","progress","recovered","continued")
    return {name:{k:sum(r[k] for r in (rr[i] for i in ids)) for k in metrics} for name,rr in rows.items()}


def compare():
    base='poseF'
    names=[base,'take10','take25']
    x,rows=map(lambda v:dict(zip(names,v)),zip(*(load(n) for n in names)))
    r={n:read('reports/'+n+'.fork.json') for n in names[1:]}
    common=set(r['take10']['eligible'])&set(r['take25']['eligible'])
    identical=common-set(r['take10']['misses'])-set(r['take25']['misses'])
    sets=dict(common=common,matched=identical,focus={i for i in identical if rows[base][i-1]['pose']==1741},
              fit={i for i in identical if rows[base][i-1]['right_fit']})
    result={}
    for key,ids in sets.items():
        ii=sorted(i-1 for i in ids)
        a,b,c=[{i+1 for i in ii if rows[name][i]['survived']} for name in names]
        result[key]=dict(scenes=sorted(ids),n=len(ids),counts=summarize(rows,ii),
             early_rescue=sorted(b-a),late_rescue=sorted(c-a),
             early_loss=sorted(a-b),late_loss=sorted(a-c),early_only=sorted(b-c),late_only=sorted(c-b))
    samples=[]
    for name in names[1:]:
        info=r[name]
        k=info['tick']
        t=x[name]
        with np.load(Path('runs',name,'index.npz')) as index:
            np.testing.assert_array_equal(np.flatnonzero(index['candidate4'][k])+1,info['onset'])
        for j in info['eligible']:
            i=j-1
            if j not in info['misses']:
                assert difficult(x[base],i,k)
            _,_,g=kinematics(t['root'][:k+3,i],t['post'][:k+3,i],t['feet'][:k+3,i])
            # Last pre-actuation instant and first fully teacher-controlled step.
            assert min(g[-2:])>0.
            if j not in info['onset']:continue
            label=t['teacher_target'][k:k+4,i]
            np.testing.assert_array_equal(t['target'][k:k+4,i],label)
            np.testing.assert_allclose(t['out_first'][k+2:k+6,i],label,atol=1.e-6)
            np.testing.assert_allclose(t['out_last'][k+1:k+5,i],label,atol=1.e-6)
            force=t['force'][k-1:k+3,i].reshape(-1,2,2).sum(2)
            a=rows[base][i];b=rows[name][i]
            samples.append(dict(name=name,tick=k,scene=j,environment=i,pose=b['pose'],
                both_windows=j in info['qualified'],matched=j not in info['misses'],
                gap_m=g[-3:].tolist(),load_LR_N=force.tolist(),autonomous_survived=a['survived'],
                autonomous_loaded=a['load'],autonomous_continued=a['continued'],
                extra_survival=b['survived'] and not a['survived'],
                extra_recovery=b['recovered'] and not a['recovered']))
    result['onsets']=samples
    result['verified_improvements']=[[s['name'],s['tick'],s['environment']] for s in samples
                    if s['matched'] and s['both_windows'] and (s['extra_survival'] or s['extra_recovery'])]
    return result


if __name__=='__main__':
    r=compare()
    Path('reports/rescue_pairs.json').write_text(json.dumps(r,indent=2,allow_nan=False))
    for k in ('common','matched','focus','fit'):
        v=r[k]
        print(k,v['n'],[(z['survived'],z['load'],z['recovered'],z['continued']) for z in v['counts'].values()],
              v['early_only'],v['late_only'])
    print('onsets',len(r['onsets']),'extra',r['verified_improvements'])
