"""Count handbacks and actual control time after the original 15-substep queue."""
import json,sys
from pathlib import Path
from collections import Counter
import numpy as np
from acceptance import kinematics,spans


def read(name):
    d=Path('runs')/name
    with np.load(d/'ticks.npz') as f:
        x={k:f[k] for k in ('teacher','root','post','target','teacher_target','student_target',
              'state','out_first','out_last','live','feet','force','scheduled','sent','height',
              'cmd','teacher_cmd','student_cmd','slots','action4','fused4','age','raw')}
    with np.load(d/'handback.npz') as f:
        h=dict(f)
    res=json.loads((d/'result.json').read_bytes())
    return x,h,res['rows']


def row(i,x,h,res):
    n=int(x['live'][:,i].sum())
    def f(k):return x[k][:n,i]
    def g(k):return h[k][:n,i]
    t=f('teacher')
    # Half a control period per block. At each step the two delivered halves come
    # from decisions k-2 and k-1. The 3 initial blocks predate this experiment.
    student=np.r_[np.zeros(3,bool),np.repeat(~t,2)][:2*n]
    delta=max(float(np.max(abs(f('out_first')[2:]-f('target')[:-2]))),
              float(np.max(abs(f('out_last')[1:]-f('target')[:-1]))))
    assert delta < 1e-5
    assert np.allclose(np.where(t[:,None],f('teacher_target'),f('student_target')),f('target'))
    assert np.array_equal(np.flatnonzero(t[:-1] & ~t[1:])+1,np.flatnonzero(g('release')))
    events=[]
    # Every matched segment starts with a release; no periodic scheduled takeovers.
    for a,b in spans(~t):
        a,b=int(a),int(b)
        take=bool(b<n and g('take')[b])
        delivered=max(0,min(2*n,2*b+3)-(2*a+3))
        pre_take=int(student[2*a:2*b].sum())
        events.append(dict(release=a,length=b-a,stable_before=int(g('stable_before')[a]),
            stable_now=bool(g('stable_now')[a]),teacher_ticks=int(g('completed')[a]),
            retrigger=take,reason=str(g('reason')[b]) if take else None,
            delivered_before_next_ms=pre_take*10,delivered_ms=delivered*10,
            recurrent_1s=bool(take and b-a<=50),continuous_1s=bool(delivered>=100),
            uninterrupted_1s=bool(pre_take>=100),
            censored=bool(not take and pre_take<100)))
    _,dx,_=kinematics(f('root'),f('post'),f('feet'))
    good=bool(res['survived'])
    return dict(scene=i+1,n=n,survived=good,first=events[0] if events else None,events=events,
                released=len(events)>0,student_s=float(student.sum()*.01),
                decision_s=float((~t).sum()*.02),no_release=not events,
                repeated=int(g('take').sum()),renewals=int(g('renew').sum()),
                timeout=bool(g('timeout').any()),progress=float(dx.sum()/(.02*f('scheduled')[:,0].sum())),
                forward=float(dx.sum()),min_height=float(f('height').min()),
                successful=good and any(e['continuous_1s'] for e in events),
                uninterrupted=good and any(e['uninterrupted_1s'] for e in events),
                first_success=good and bool(events) and events[0]['continuous_1s'],
                end_student_1s=good and bool(student[-100:].all()),delivery_error=delta)


def aggregate(rr):
    events=[e for r in rr for e in r['events']]
    initial=[r['first'] for r in rr if r['first']]
    student_s=sum(r['student_s'] for r in rr)
    ts=sum(r['n'] for r in rr)*.02
    counts={k:sum(r[k] for r in rr) for k in ('survived','released','no_release','successful','uninterrupted','first_success',
                 'end_student_1s','timeout','renewals','repeated')}
    return dict(n=len(rr),**counts,student_s=round(student_s,2),student_fraction=student_s/ts if ts else None,
         per_100s=100*counts['repeated']/student_s if student_s else None,events=len(events),
         repeat_no_student=sum(e['retrigger'] and e['delivered_before_next_ms']==0 for e in events),
         first_retrigger_1s=sum(e['recurrent_1s'] for e in initial),first_short_end=sum(e['censored'] for e in initial),
         first_observed_1s=sum(not e['censored'] for e in initial),
         died_no_release=sum(r['no_release'] and not r['survived'] for r in rr),
         died_after_release=sum(r['released'] and not r['survived'] for r in rr),
         first_repeat_1s_board=sum(e['retrigger'] and e['delivered_before_next_ms']<=1000 for e in initial),
         reasons=dict(Counter(e['reason'] for e in events if e['retrigger'])),
         max_delivery_error=max((r['delivery_error'] for r in rr),default=None),
         median_first_s=float(np.median([e['release']*.02 for e in initial])) if initial else None,
         median_forward=float(np.median([r['forward'] for r in rr])) if rr else None,
         median_progress=float(np.median([r['progress'] for r in rr])) if rr else None)


def compare(a,b):
    x,h,r=read(a); y,g,s=read(b);pairs=[]
    for i in range(len(r)):
        n=min(int(x['live'][:,i].sum()),int(y['live'][:,i].sum()))
        diff=np.flatnonzero(x['teacher'][:n,i]!=y['teacher'][:n,i])
        k=int(diff[0]) if diff.size else n
        prefix={key:np.array_equal(x[key][:k,i],y[key][:k,i]) for key in ('post','sent','target','out_first','out_last','height')}
        if k==n:
            prefix['common_end']=bool(np.array_equal(x['live'][:,i],y['live'][:,i]) and
                                      r[i]['survived']==s[i]['survived'])
        for key in ('root','state','teacher_target','student_target','force','feet','cmd','slots','action4','fused4','age','raw','live','teacher_cmd','student_cmd'):
            end=min(k+1,n)
            prefix[key]=np.array_equal(x[key][:end,i],y[key][:end,i])
        for key in ('before','remaining','stable_before','reason','base_h','tilt'):
            prefix[key]=np.array_equal(g[key][:min(k+1,n),i],h[key][:min(k+1,n),i])
        pairs.append(dict(scene=i+1,first_different=None if k==n else k,matched=all(prefix.values()),
                          mismatch=[n for n,ok in prefix.items() if not ok]))
    result={'pairs':pairs,'matched':sum(p['matched'] for p in pairs),
            'diverged':sum(p['first_different'] is not None for p in pairs)}
    for name,data,trace,rows in [(a,x,h,r),(b,y,g,s)]:
        rr=[row(i,data,trace,raw) for i,raw in enumerate(rows)]
        matched=[v for v,p in zip(rr,pairs) if p['matched']]
        result[name]=dict(all=aggregate(rr),matched=aggregate(matched),rows=rr)
    return result


if __name__=='__main__':
    a,b=sys.argv[1:3]
    result=compare(a,b)
    Path('reports',a+'_'+b+'.json').write_text(json.dumps(result,indent=2,allow_nan=False))
    print('matched/diverged',result['matched'],result['diverged'])
    for name in [a,b]:print(name,result[name]['all'])
