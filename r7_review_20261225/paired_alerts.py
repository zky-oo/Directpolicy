"""What happens when the teacher keeps control past the timer?
All comparisons begin at the first divergent decision after an exact shared prefix.
"""
import json
from pathlib import Path
from collections import Counter
import numpy as np


def compare(a,b):
    p=json.loads(Path('reports',a+'_'+b+'.json').read_text())
    data=[]
    for k in (a,b):
        d=Path('runs')/k
        with np.load(d/'handback.npz') as h: x=dict(h)
        with np.load(d/'ticks.npz') as t:
            x.update({f:t[f] for f in ('teacher','live','post','root','out_first')})
        data.append(x)
    u,v=data
    windows={}
    for duration in (1,5,10,25,50):
        rows=[]
        for i,pair in enumerate(p['pairs']):
            k=pair['first_different']
            if not pair['matched'] or k is None:continue
            if not u['release'][k,i] or not v['teacher'][k,i]:continue
            w=slice(k+1,k+duration+1)
            if k+duration>=len(u['take']) or not v['teacher'][w,i].all():continue
            if not u['live'][w,i].all() or not v['live'][w,i].all():continue
            ta=np.flatnonzero(u['take'][w,i]);tb=np.flatnonzero(v['reason'][w,i]!='')
            e=dict(scene=i+1,cut=int(k),timer=bool(ta.size),still_teacher=bool(tb.size),
                   after_A=None,after_B=None,reason_A=None,reason_B=None,same_time=False,same_reason=False)
            if ta.size:
                e.update(after_A=int(ta[0])+1,reason_A=str(u['reason'][w,i][ta[0]]))
            if tb.size:
                e.update(after_B=int(tb[0])+1,reason_B=str(v['reason'][w,i][tb[0]]))
            if ta.size and tb.size:
                e.update(same_time=bool(v['reason'][w,i][ta[0]]!=''),same_reason=e['reason_A']==e['reason_B'])
            rows.append(e)
        cnt=Counter('both' if z['timer'] and z['still_teacher'] else 'timer_only' if z['timer']
                    else 'teacher_only' if z['still_teacher'] else 'neither' for z in rows)
        stat=dict(n=len(rows),**dict(cnt),same_reason=sum(z['same_reason'] for z in rows),
                  same_time=sum(z['same_time'] for z in rows))
        print(duration,stat)
        windows[str(duration)]={'counts':stat,'rows':rows}
    return windows


if __name__=='__main__':
    Path('reports/paired_alerts.json').write_text(json.dumps(compare('giveA','giveB'),indent=2))
