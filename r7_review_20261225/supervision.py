"""Where do the four applied ticks come from? Count actual episode/tick identities.

Read only the +1600 primary sample plan, existing R6E records and a private
collector round trip. Prioritize recovery evidence over the size of the pool.
"""
from collections import Counter
from pathlib import Path
import json,hashlib,sys
import h5py
import numpy as np

HERE=Path(__file__).resolve().parent
RUN=HERE.parent/'r6_allterrain_20261219/r6e_fix/train_fusion_plus1600'
CATEGORIES=('scheduled','onset','later','unverified','unclassified')


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def classify(f,episode,draw=None):
    valid=f['train_window_valid'][:].astype(bool)
    student=f['student_executed'][:].astype(bool)
    cmd=f['command'][:,:3]
    lead=f['audit_signed_dx'][:].reshape(-1)
    triggers=json.loads(f.attrs['trigger_events_json'])
    ix=np.flatnonzero(valid)
    assert not student[ix[:,None]+np.arange(20)].any()
    full=ix[student[ix[:,None]-np.arange(1,5)].all(1)]
    event={t['step']:t for t in triggers if t['event_kind']=='from_student'}
    categories=Counter()
    covered=np.zeros_like(valid)
    for k,ev in event.items():
        end=ev['teacher_seg_end_step']
        assert not covered[k:end].any()
        covered[k:end]=True
        status='scheduled' if ev['is_scheduled'] else 'recovered' if ev['physically_recovered'] else 'unverified'
        categories[status]+=int(valid[k:end].sum())
    categories['other']=int(valid[~covered].sum())
    assert sum(categories.values())==len(ix)
    if draw is not None:assert not (set(draw)-set(ix))
    rows=[]
    for j in full:
        j=int(j)
        ev=event.get(j)
        if ev is None:kind='unclassified'
        elif ev['is_scheduled']:kind='scheduled'
        elif not ev['physically_recovered']:kind='unverified'
        elif j in ev['valid_recovery_window_starts']:kind='onset'
        else:kind='later'
        v=cmd[j]
        window=ev['valid_recovery_window_starts'] if ev else []
        rows.append(dict(episode=episode,tick=j,level=int(f.attrs['terrain_level']),
                         delay_ms=float(f.attrs['action_delay_ms']),source=str(f.attrs['source_group']),
                         status=kind,reason=ev['reason'] if ev else None,
                         first_verified=window[0] if window else None,
                         straight=bool(v[0]>=np.float32(.45) and np.abs(v[1:]).max()<.001),
                         command=[round(float(n),6) for n in v],right_lead_m=float(lead[j]),
                         draws=int(draw[j]) if draw is not None else 0))
    return rows,categories


def counts(rows):
    return dict(anchors=len(rows),draws=sum(r['draws'] for r in rows),
                distinct=sum(r['draws']>0 for r in rows),episodes=len(set(r['episode'] for r in rows)),
                sampled_episodes=len(set(r['episode'] for r in rows if r['draws'])))


def split(rows):
    return dict(all=counts(rows),**{k:counts([r for r in rows if r['status']==k]) for k in CATEGORIES})


def proof():
    d=HERE/'runs/writeProof'
    raw=json.loads((d/'storage.json').read_bytes())
    summary=json.loads((d/'summary.json').read_bytes())
    proofs=[]
    rows=[]
    win=Counter()
    with np.load(d/'course_trace.npz') as f:z=dict(f)
    for row in raw['rows']:
        p=d/row['file']
        assert sha(p)==row['sha256']
        episode=int(p.stem.split('_')[-1])
        with h5py.File(p) as f:
            n=row['ticks']
            se=f['student_executed'][:].astype(bool)
            a=f['executed_action'][:]
            np.testing.assert_allclose(f['time'][:],np.arange(n)*.02,rtol=0.,atol=2.e-6)
            np.testing.assert_array_equal(f['requested_command'][:],z['program'][:n,episode])
            for key in ('cmd','student_cmd','teacher_input','teacher_cmd','stored_cmd'):
                np.testing.assert_allclose(f['command'][:,:3],z[key][:n,episode],rtol=0.,atol=1.e-5)
            np.testing.assert_array_equal(se,z['student_used'][:n,episode])
            np.testing.assert_array_equal(f['q_target'][:],f['action'][:])
            np.testing.assert_array_equal(a[:-1],f['state'][1:,67:96])
            np.testing.assert_array_equal(a[:-1],f['substep_delayed_clamped'][1:,-1])
            np.testing.assert_array_equal(a[:-2],f['substep_delayed_clamped'][2:,0])
            obs,by=classify(f,episode)
            rows.extend(obs)
            win.update(by)
            proofs.append(dict(file=p.name,sha256=row['sha256'],windows=by,full4=split(obs),ticks=n))
    data=split(rows)
    audit=summary['postfilter_audit']
    assert sum(win.values())==raw['windows'] and len(rows)==summary['total_full4_student_anchors']
    assert data['scheduled']['anchors']==audit['scheduled_full4_anchors']
    assert data['onset']['anchors']+data['later']['anchors']==audit['non_scheduled_full4_anchors']
    return dict(files=proofs,windows=win,full4=data,rows=rows)


def training():
    src=RUN/'dataset_sources_map.json'
    plan=RUN/'sampling_plan.npz'
    sources=json.loads(src.read_bytes())
    with np.load(plan) as f:
        ep=f['episode_idx']
        tick=f['anchor_tick']
    assert len(ep)==len(tick)==204800
    down=[r for r in sources if r['terrain']=='stairs_down']
    data=[r for r in down if r['source_group'].startswith('r6e_')]
    rows=[]; win=Counter()
    draws_total=0
    for r in data:
        i=r['episode_idx']
        assert sources[i]==r and r['split']=='train'
        draws=Counter(tick[ep==i])
        draws_total+=sum(draws.values())
        with h5py.File(r['h5_path'],'r') as f:
            found,c=classify(f,i,draws)
        assert len(found)==r['full4_anchors'] and sum(c.values())==r['train_windows']
        rows.extend(found)
        win.update(c)
    by=dict(all=rows)
    for name,pred in [('L8',lambda r:r['level']==8),('L8plus',lambda r:r['level']>=8)]:
        sel=by[name]=[r for r in rows if pred(r)]
        sel=by[name+'_30ms']=[r for r in sel if r['delay_ms']==30.]
        sel=by[name+'_30ms_straight']=[r for r in sel if r['straight']]
        by[name+'_30ms_straight_right']=[r for r in sel if r['right_lead_m']>.16]
    return dict(source_sha256=sha(src),sampling_sha256=sha(plan),primary_draws=len(ep),
        down_episodes=len(down),down_draws=int(np.isin(ep,[r['episode_idx'] for r in down]).sum()),
        r6e_episodes=len(data),r6e_draws=draws_total,r6e_windows=win,
        groups={name:split(group) for name,group in by.items()},rows=rows)


if __name__=='__main__':
    for task in sys.argv[1:]:
        result={'proof':proof,'training':training}[task]()
        Path('reports',task+'.supervision.json').write_text(json.dumps(result,indent=2,allow_nan=False))
        if task=='training':
            for k,t in result['groups'].items():
                print(k,*[(a,t[a]['anchors'],t[a]['draws'],t[a]['distinct']) for a in ('all',*CATEGORIES)])
        else:print(task,result['windows'],result['full4'])
