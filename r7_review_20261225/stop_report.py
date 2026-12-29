"""Score each controller separately and compare only matched initial states."""
import json,sys
from pathlib import Path
import numpy as np
from pose_score import score,summarize,runlen
from acceptance import yaw,kinematics,progression,score as tracking
from stick_score import S400

OFFICIAL='e89febf95b6e35e7de1ee5cf82531b068db3a7d5603d0d8fb3eddb538cb1c7a5'


def follow(x,i,n):
    # Commands switch at tick 75. Both halves of tick 77 are student-owned.
    def u(k):return x[k][77:min(n,152),i]
    if n<=77:return dict(ready=False,passed=False)
    s=tracking(u('root'),u('post'),u('feet'),u('force'),u('scheduled'),True,n>=152)
    q=u('post')[:,3:7].astype(float)
    tilt=np.degrees(np.arccos(np.clip(1-2*(q[:,:2]**2).sum(1)/(q**2).sum(1),-1.,1.)))
    stable=runlen((tilt<=10)&(u('height')>=.6))>=20
    s.update(ready=n>=152,post_stable=stable,
             passed=bool(s['passed'] and s['ratio']>=.70 and stable),
             target_peak=float(abs(x['target'][75,i,:12]-x['target'][74,i,:12]).max()),
             teacher_distance_credited=0. if i>=16 else None)
    return s


def compare(d):
    cfg=json.loads((d/'config.json').read_bytes())
    handback=cfg.get('handback',False)
    result=json.loads((d/'result.json').read_bytes())
    assert result['actual_ckpt_sha256']==S400 and result['teacher_sha256']==OFFICIAL
    with np.load(d/'ticks.npz') as z:x=dict(z)
    with np.load(d/'initial_input.npz') as z:first=dict(z)
    with np.load(d/'scene.npz') as z:
        grid=z['grid']
        p=int(z['length']);w=int(z['width']);b=int(z['border']);s=int(z['spacing'])
        profiles=np.array([grid[b+j*(p+s):b+j*(p+s)+p,b+i*(w+s)+w//2] for j in range(len(cfg['arms'])) for i in range(8)])
    assert result['arms']==cfg['arms']
    assert result['command_error']<1.e-5
    mask=x['live']
    group=np.arange(cfg['n'])//8
    expected=np.broadcast_to(group[None,:]==1,mask.shape).copy()
    if handback:expected[:75,16:]=True
    np.testing.assert_array_equal(x['teacher'],expected)
    controller=np.where(x['teacher'][...,None],x['teacher_target'],x['student_target'])
    np.testing.assert_array_equal(controller[mask],x['target'][mask])
    np.testing.assert_array_equal(x['scheduled'][mask,0],np.float32(.55))
    np.testing.assert_array_equal(x['cmd'][mask,0],np.float32(.55))
    np.testing.assert_allclose(x['out_first'][2:][mask[2:]],x['target'][:-2][mask[2:]],atol=1e-6)
    np.testing.assert_allclose(x['out_last'][1:][mask[1:]],x['target'][:-1][mask[1:]],atol=1e-6)
    np.testing.assert_array_equal(x['state'][1:,:,67:96][mask[1:]],x['target'][:-1][mask[1:]])
    stats=score(d)
    assert stats['student_cmd_error']<1.e-5 and stats['teacher_cmd_error']<1.e-5
    report=dict(name=d.name,pose=result['pose_sha256'],student=S400,teacher=OFFICIAL,
         command_peak=result['command_error'],delay_ms=result['delay_ms'],source_verified=True,
         student_cmd_error=stats['student_cmd_error'],teacher_cmd_error=stats['teacher_cmd_error'],arms={})
    for i,row in enumerate(stats['rows']):
        k=i%8
        np.testing.assert_array_equal(profiles[i],profiles[k])
        changed=np.flatnonzero(x['state'][0,i]!=x['state'][0,k])
        assert set(changed.tolist())<={61,62,63} and not first['base_velocity_valid'].any()
        initial_equal=not len(changed) and np.array_equal(x['force'][0,i],x['force'][0,k])
        np.testing.assert_array_equal(x['root'][0,i,2:],x['root'][0,k,2:])
        for key in ('feet','teacher_target','cmd','teacher_cmd','out_first','out_last'):
            np.testing.assert_array_equal(x[key][0,i],x[key][0,k])
        n=row['ticks']
        def u(key):return x[key][:n,i]
        a,dx,gap=kinematics(u('root'),u('post'),u('feet'))
        m=progression(u('scheduled'),gap,dx)
        angle=np.unwrap(np.r_[a[0],yaw(u('post')[:,3:7])])-a[0]
        match=[key for key in first if not np.array_equal(first[key][i],first[key][k])]
        row.update(case=k+1,arm=result['rows'][i]['arm'],edge_distance=result['rows'][i]['edge_distance'],
                 different_inputs=match,first_force=x['force'][1:6,i].max(0).tolist(),
                 full_initial_match=bool(initial_equal),different_raw_slots=changed.tolist(),
                 pre_step_force=x['force'][0,i].tolist(),pre_valid=bool(x['valid'][0,i]),
                 full_recovery=bool(row['recovered'] and row['continued']),
                 peak_yaw_deg=float(np.degrees(abs(angle).max())),min_progress=m['min_progress'],
                 slow=m['slow'],lead_s=m['lead_s'],advance_0p4s=float(dx[:20].sum()),
                 peak_lateral=float(abs(u('post')[:,1]-u('root')[0,1]).max()))
        if handback:
            row['follow']=follow(x,i,n)
            if i>=16:
                # Translation to a different terrain row is expected. Do not claim
                # a paired physical rescue if the two pre-switch histories diverge.
                row['teacher_prefix_same']=all(np.array_equal(x[k][:75,i],x[k][:75,i-8])
                        for k in ('state','force','target','cmd','out_first','out_last'))
                row['student_targets_after_cut']=int((~x['teacher'][75:n,i]).sum())
    for arm in cfg['arms']:
        rows=[r for r in stats['rows'] if r['arm']==arm]
        group_stats=summarize(rows)
        group_stats.update(full_recovery=sum(r['full_recovery'] for r in rows),
              raw_state_and_force_matches=sum(r['full_initial_match'] for r in rows),
              inputs_identical=sum(not r['different_inputs'] for r in rows))
        if handback:
            group_stats.update(follow_passed=sum(r['follow']['passed'] for r in rows),
                          complete_window=sum(r['follow']['ready'] for r in rows),
                          follow_progress=sum(r['follow']['ready'] and r['follow']['ratio']>=.70 for r in rows))
        report['arms'][arm]=dict(summary=group_stats,rows=rows)
        print(arm,group_stats)
    return report


if __name__=='__main__':
    for name in sys.argv[1:]:
        r=compare(Path('runs',name))
        Path('reports',name+'.restarts.json').write_text(json.dumps(r,indent=2,allow_nan=False))
