"""Reconcile independent student control, handoff discontinuities and teacher provenance."""
import hashlib,json
from pathlib import Path
import numpy as np
from acceptance import yaw
from pose_score import summarize
from teacher_trial import read,ids,get_teacher

RUN=Path('runs')
REP=Path('reports')


def handback(name):
    with np.load(RUN/name/'ticks.npz') as f:x=dict(f)
    live=x['live']
    take=x['teacher'][1:]&~x['teacher'][:-1]&live[1:]
    back=~x['teacher'][1:]&x['teacher'][:-1]&live[1:]
    k,i=np.where(take|back); k+=1
    np.testing.assert_array_equal(x['root'][k,i],x['post'][k-1,i])
    np.testing.assert_array_equal(x['state'][k,i,67:96],x['target'][k-1,i])
    np.testing.assert_allclose(x['at'][k]-x['at'][k-1],.02,rtol=0.,atol=1.e-6)
    for key in ('student_cmd','teacher_cmd'):
        np.testing.assert_allclose(x[key][live],x['cmd'][live],rtol=0.,atol=1.e-5)
    def group(m):
        k,i=np.where(m);k+=1
        def leg(a,b):
            return np.max(np.abs(a[:,:12]-b[:,:12]),axis=1)
        key='student_target' if m is take else 'teacher_target'
        jump=leg(x['target'][k,i],x['target'][k-1,i])
        stay=leg(x[key][k,i],x['target'][k-1,i])
        diff=leg(x['teacher_target'][k,i],x['student_target'][k,i])
        def describe(a):
            return dict(median=float(np.median(a)),p95=float(np.percentile(a,95)),peak=float(a.max()))
        def motion(key):
            return describe(np.linalg.norm(x[key][k,i,:2]-x[key][k-1,i,:2],axis=1))
        valid=np.flatnonzero(k+2<len(live))
        valid=valid[live[k[valid]+2,i[valid]]]
        j,s=k[valid],i[valid]
        # k+1 contains half the new decision. By the start of k+2 it is still in force.
        np.testing.assert_allclose(x['out_last'][j+1,s],x['target'][j,s],atol=1.e-6)
        np.testing.assert_allclose(x['out_first'][j+2,s],x['target'][j,s],atol=1.e-6)
        sent=leg(x['sent'][j+1,s],x['sent'][j,s])
        peak=int(jump.argmax())
        return dict(n=len(k),leg_request_rad=describe(jump),same_actor_shadow_rad=describe(stay),
                    between_actors_rad=describe(diff),larger_than_shadow=int((jump>stay).sum()),
                    largest=dict(scene=int(i[peak])+1,tick=int(k[peak]),request=float(jump[peak]),
                                 other_actor=float(stay[peak]),between=float(diff[peak])),
                    verified_after_delay=len(valid),sent_end_to_end_rad=describe(sent),
                    root_step_m=motion('root'),odom_step_m=motion('odom'))
    return dict(teacher=get_teacher(RUN/name)[0],switches=len(k),root_continuity=True,
                previous_target_continuity=True,student_to_teacher=group(take),teacher_to_student=group(back))


def reset(names):
    results={}
    rows={}
    for name in names:
        rows[name]=read(RUN/name/'recovery.json')['rows']
    lost=[i for i,(a,b) in enumerate(zip(rows['poseS'],rows['lockedS'])) if a['survived'] and not b['survived']]
    for name,rr in rows.items():
        with np.load(RUN/name/'ticks.npz') as f:
            live=f['live'];cmd=f['cmd'];end_yaw=yaw(f['post'][:,:,3:7])
            assert not f['teacher'][live].any()
            np.testing.assert_array_equal(f['student_cmd'][live],cmd[live])
            np.testing.assert_array_equal(f['scheduled'][:,:,0][live],np.float32(.55))
            assert np.array_equal(f['target'][live],f['student_target'][live])
        def group(idx):
            data=summarize([rr[i] for i in idx])
            served=[i for i in idx if rr[i]['survived']]
            data.update(one_s_observed=sum(rr[i]['ticks']>=50 for i in idx),
                        initial_yaw_deg=float(np.median([rr[i]['yaw_deg'] for i in idx])),
                        initial_rate=float(np.median(cmd[0,idx,2])),
                        first_half_s_mean_rate=float(cmd[:25,idx,2].mean()),
                        continued_and_recovered=sum(rr[i]['continued'] and rr[i]['recovered'] for i in idx),
                        surviving_end_abs_yaw_deg=float(np.median(abs(np.degrees(end_yaw[149,served])))) if served else None)
            return data
        results[name]=dict(all=group(list(range(len(rr)))),pose1741=group([i for i,t in enumerate(rr) if t['pose']==1741]),
                           lost_under_heading=group(lost))
    return results


def history():
    d=Path('../sim2real_dr_20261215/evals')
    data={}
    for path in sorted(d.glob('gate1_v2_1_run3*.json')):
        r=read(path)
        entry=r['terrains']['stairs_down']['checkpoints']
        data[path.name]=dict(winner=r['recommended_winners']['stairs_down'],
              harsh={k:dict(passed=v['regimes']['harsh']['passed'],total=v['regimes']['harsh']['total'],
                            sha256=v['regimes']['harsh']['checkpoint_sha256']) for k,v in entry.items()})
    checkpoints={s:hashlib.sha256(Path('../multiskill_20261206/teachers/accepted/stairs_'+s+'.pt').read_bytes()).hexdigest()
                 for s in ('down','up')}
    runs={s:get_teacher(RUN/s)[0] for s in ('poseT','drOff','drOn','giveA','giveB','helpS4','steerS4')}
    assert checkpoints['up']==checkpoints['down']==runs['poseT']==runs['giveA']==runs['giveB']
    return dict(official=checkpoints,teachers=runs,old_stress_test=data)


if __name__=='__main__':
    import sys
    result=dict(history=history(),handoffs={n:handback(n) for n in ('giveA','giveB')},
         reset=reset(['poseS','lockedS','mildS','speedS']+sys.argv[1:]))
    (REP/'student_review.json').write_text(json.dumps(result,indent=2,allow_nan=False))
    for n,q in result['handoffs'].items():
        t=q['student_to_teacher']
        print(n,q['switches'],t['n'],t['larger_than_shadow'],t['largest'],t['sent_end_to_end_rad'])
    for n,q in result['reset'].items():
        a=q['pose1741'];print(n,a['survived'],a['load'],a['ratio_median'],a['surviving_end_abs_yaw_deg'])
