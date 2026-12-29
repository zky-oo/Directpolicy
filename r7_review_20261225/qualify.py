"""Keep recovery candidates, verified starts and failed trajectories separate.

A verified example here is a four-tick target at the measured restart. The
teacher must control the entire horizon. Index only, no extra copies of depth.
"""
from collections import Counter
from pathlib import Path
import json
import numpy as np


def read(folder,file):
    return json.loads((folder/file).read_bytes())


def summarize():
    table={}
    labels=[]
    failures=[]
    for name in ('poseT','lockedT','poseS','lockedS','giveA','giveB'):
        d=Path('runs')/name
        a=read(d,'collection.json')
        r=read(d,'recovery.json')
        with np.load(d/'ticks.npz') as z:
            teacher=z['teacher'];live=z['live']
        with np.load(d/'index.npz') as z:
            candidate=z['candidate4'];pre=z['from_student']
        starts={event['scene']:event for event in a['events'] if event['start']==0}
        tagged=[]
        for i,row in enumerate(r['rows']):
            if not row['survived']:
                failures.append(dict(run=name,scene=i+1,pose=row['pose'],ticks=row['ticks'],reason=row['reason']))
            if not candidate[0,i]:continue
            event=starts[i+1]
            assert event['onset_included'] and event['proof'] is not None
            confirmed=bool(row['recovered'] and row['continued'])
            pure=bool(np.all(teacher[:150,i]) and np.all(live[:150,i]))
            fit=bool(row['right_fit'] and row['early_r'])
            tag=dict(run=name,scene=i+1,pose=row['pose'],proof=event['proof'],pure=pure,confirmed=confirmed,
                     right_supported=fit,load_tick=row['load_tick'],first_ratio=row['ratio'],second_ratio=row['next_ratio'])
            tagged.append(tag)
            if name in ('poseT','lockedT') and pure and confirmed and fit:
                labels.append([name,0,i])
        table[name]=dict(failed=sum(not e['survived'] for e in r['rows']),starts=len(tagged),
                  after_student=int((candidate&pre).sum()),confirmed=sum(t['confirmed'] for t in tagged),
                  confirmed_supported=sum(t['confirmed'] and t['right_supported'] and t['pure'] for t in tagged),
                  evidence=tagged)
    return dict(runs=table,labels=labels,unit='[run, zero-based control tick, zero-based environment]',
                distinct_starts=len(set(i for _,_,i in labels)),failures=failures,
                failed_runs=dict(Counter(z['run'] for z in failures)))


if __name__=='__main__':
    s=summarize()
    Path('reports/qualified.json').write_text(json.dumps(s,allow_nan=False,indent=2))
    print(s['labels'],s['distinct_starts'],s['failed_runs'])
