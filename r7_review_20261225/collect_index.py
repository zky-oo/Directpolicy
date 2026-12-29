"""Index the retained NPZ trajectories without creating a duplicate dataset.
The student can consume four action ticks. Require evidence of recovery later in
the same uninterrupted teacher segment. Always preserve unqualified attempts.
"""
import json,sys
from pathlib import Path
import numpy as np

from acceptance import spans,kinematics
from pose_score import score,first
from handback import FIX
from r6e_fix_recovery import evaluate_teacher_recovery


def take(d):
    with np.load(d/'ticks.npz') as x: ticks=dict(x)
    with np.load(d/'camera.npz') as c:
        t=c['depth_time']; avail=c['depth_available_time']
        slots=ticks['slots']
        idx=np.stack([np.searchsorted(ti,si) for ti,si in zip(t,slots.swapaxes(0,1))],axis=1)
        env=np.arange(len(t))[:,None]
        assert np.array_equal(t[env,idx],slots)
        margin=ticks['at'][:,None,None]-avail[env,idx]
        assert np.all(margin>=-1.e-7)
    return ticks,idx,float(margin.min())


def prefix(d):
    """Nine pre-roll rows used by Study.prime. Optics were held at the restart pose."""
    import xml.etree.ElementTree as ET
    base=Path(__file__).resolve().parents[1]/'ref_runtime'
    sys.path.insert(0,str(base/'reference/teacher_recording_v2'))
    from recording_math import URDFFK,quaternion_matrix
    urdf=base/'thirdparty/holosoma/src/holosoma/holosoma/data/robots/g1/g1_29dof_rev_1_0.urdf'
    joints=[e.get('name') for e in ET.parse(urdf).getroot().findall('joint') if e.get('type') in ('revolute','continuous')]
    fk=URDFFK(urdf,joints)
    with np.load('poses.npz') as h,np.load(d/'placement.npz') as p:
        ids=np.searchsorted(h['index'],p['source'])
        assert np.array_equal(h['index'][ids],p['source'])
        states=[]
        for k in range(9):
            q=h['q'][ids,k];dq=h['dq'][ids,k];kin=fk.compute(q,dq)
            pair=[fk.point(kin,s+'_ankle_roll_link',fk.sole_offsets[s]) for s in ('left','right')]
            pos,vel=[np.stack(a,axis=1).reshape(len(ids),6) for a in zip(*pair)]
            hands=np.concatenate([kin[0][s+'_wrist_yaw_link'] for s in ('left','right')],axis=1)
            gravity=-quaternion_matrix(h['attitude'][ids,k])[:,2,:]
            states.append(np.concatenate([q,dq,gravity,np.zeros_like(gravity),h['omega'][ids,k],
                                    h['last'][ids,k],pos,vel,hands],axis=1).astype('f'))
        return np.asarray(states),h['command'][ids,:9,:3].swapaxes(0,1)


def difficult(x,i,k):
    if not x['live'][k,i]:return False
    _,dx,gap=kinematics(x['root'][:k+1,i],x['post'][:k+1,i],x['feet'][:k+1,i])
    return bool(np.all(gap>.16) and dx[:k].sum()<.35*.02*x['scheduled'][:k,i,0].sum(dtype=float))


def index(name):
    d=Path('runs')/name
    x,idx,margin=take(d)
    reporting=score(d)
    if (d/'handback.npz').exists():
        with np.load(d/'handback.npz') as z:h=dict(z)
    else:h=None
    mask=np.zeros_like(x['live'])
    teacher4=np.zeros_like(mask);legacy20=np.zeros_like(mask);risk_start=np.zeros_like(mask)
    segments=[]
    for i,row in enumerate(reporting['rows']):
        n=row['ticks']
        def f(k):return x[k][:n,i]
        root=f('root')
        tilt=np.degrees(np.arccos(np.clip(-f('state')[:,60],-1,1)))
        base=np.r_[f('height')[0],f('height')[:-1]]
        if h is not None:base=h['base_h'][:n,i]
        if 'pre_height' in x:base=f('pre_height')
        feet=f('feet');gap=feet[:,1,0]-feet[:,0,0]
        _,dx,wgap=kinematics(root,f('post'),feet)
        for a,b in spans(f('teacher')):
            a,b=int(a),int(b)
            if a and h is None and not difficult(x,i,a):continue
            event='risk_warning_signed_lead' if a==0 or h is None else str(h['reason'][a,i])
            # t=0 is the measured-event restart. No new event is created by renewal.
            rec=evaluate_teacher_recovery(event,a,b,base_h=base,tilt_deg=tilt,root_xy=root[:,:2],
                      root_rot_xyzw=root[:,3:7],command=f('cmd'),signed_dx=gap)
            windows=rec['valid_recovery_window_starts']
            legacy20[windows,i]=True
            # Commands at a are completely delivered by a+2.5. Four consecutive
            # targets need at least 5.5 ticks of life. First 9 context rows are archived below.
            starts=np.arange(a,min(b-3,n-5))
            teacher4[starts,i]=True
            preceding=a>=4 and bool(np.all(~f('teacher')[a-4:a]))
            if preceding:risk_start[a,i]=True
            force=f('force').reshape(n,2,2).sum(2)
            direction=1 if wgap[a]>=0 else -1
            late=0 if direction>0 else 1
            toe=(direction*wgap[a:b]<=-.05)&(force[a:b,late]>100)&(force[a:b,1-late]<=100)
            landed=first(toe[:-1]&toe[1:])
            load=None if landed is None else int(a+landed+1)
            proof=windows if event!='risk_warning_signed_lead' else [
                t for t in windows if load is not None and t>=load]
            valid=bool(row['survived'] and proof and rec['physically_recovered'])
            # Use only the beginning through the first proven stable episode.
            # Do not propagate the success label to the following teacher gait.
            if valid:
                usable=starts[starts<=proof[0]]
                mask[usable,i]=True
            segments.append(dict(scene=i+1,pose=row['pose'],start=a,end=b,reason=event,prior4=preceding,
                        survived=row['survived'],stable_windows=len(windows),first_window=windows[0] if windows else None,
                        proof=proof[0] if proof else None,load=load,dx=float(dx[a:b].sum()),qualified=valid,
                        positive_starts=int(mask[a:b,i].sum()),onset_included=bool(mask[a,i])))
    live=x['live']
    expected=x['state'][1:,:,67:96]
    assert np.allclose(expected[live[1:]],x['target'][:-1][live[1:]],atol=1e-6)
    assert np.allclose(x['target'][:-2][live[2:]],x['out_first'][2:][live[2:]],atol=1e-6)
    assert np.allclose(x['target'][:-1][live[1:]],x['out_last'][1:][live[1:]],atol=1e-6)
    history,requests=prefix(d)
    np.savez_compressed(d/'index.npz',depth_idx=idx.astype('i2'),state_before=history,cmd_before=requests,teacher4=teacher4,
                  legacy20=legacy20,candidate4=mask,from_student=risk_start,valid=live)
    report=dict(name=name,episodes=live.shape[1],live_ticks=int(live.sum()),failed_kept=int(x['bad'][live].sum()),
           depth_slots=int(live.sum()*4),min_margin_s=margin,teacher4=int(teacher4.sum()),stable20=int(legacy20.sum()),
           candidate4=int(mask.sum()),candidate_episodes=int(mask.any(0).sum()),segments_total=len(segments),
           qualified_segments=sum(u['qualified'] for u in segments),from_student=int(risk_start.sum()),
           first_risk_usable=int((mask & risk_start).sum()),measured_starts=int(mask[0].sum()),events=segments)
    (d/'collection.json').write_text(json.dumps(report,indent=2,allow_nan=False))
    return report


if __name__=='__main__':
    for k in sys.argv[1:]:
        print({a:b for a,b in index(k).items() if a!='events'})
