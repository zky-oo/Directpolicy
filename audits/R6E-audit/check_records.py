"""Independent R6E user-space checks. Pipe after R6D-audit/control.py on training host."""
from pathlib import Path
import sys, json, hashlib, collections, h5py, os
def sha(path):
    h=hashlib.sha256()
    with open(path,'rb') as f:
        for block in iter(lambda:f.read(1024*1024),b''):h.update(block)
    return h.hexdigest()
root=Path(os.getenv('ROOT','r6d/datasets'))
ckpts=[Path(p) for p in ('r6c_r1/train/student_final.pt','r6d/train_p10_s400_v2/student_final.pt','r6d/train_p05_plus1600/ema_step800.pt','r6d/train_p05_plus1600/student_final.pt')]
models={sha(p):p for p in ckpts}
metrics=collections.defaultdict(collections.Counter)
errs=collections.defaultdict(list)
def check(p):
    with h5py.File(p) as h:
        a=h.attrs
        assert a['student_sha256'] in models and models[a['student_sha256']].samefile(a['student_ckpt'])
        assert abs(a['control_dt']-.02)<1e-7 and abs(a['sim_dt']-.002)<1e-7
        assert a['friction_injection_mode']=='precreate_asset_rigid_shape_properties'
        assert a['non_foot_max_diff']<1e-6 and a['ground_static_friction']>=a['ground_dynamic_friction']>0
        for side in ('left','right'):
            mu=np.array([a['foot_friction_'+s+side] for s in ('precreate_','postcreate_','')])
            assert np.ptp(mu)<2e-6 and min(mu)>0
        def vec(k):return np.asarray(json.loads(a[k])).reshape(-1)
        lo,hi=map(vec,['harness_lower','harness_upper'])
        ticks=int(a['delay_ticks'])
        assert ticks*2==a['action_delay_ms']
        z=h['student_executed'][:].astype(bool)
        d=h['executed_action'][:]
        sent=h['substep_sent_target'][:]
        bounds=vec('hard_joint_limits').reshape(29,2)
        assert np.allclose(lo[:15],bounds[:15,0]+.025) and np.allclose(hi[:15],bounds[:15,1]-.025)
        assert np.max(abs(np.clip(d,lo,hi)-d))<1e-6
        r=residuals(d,h['physics_q_pre'][:],h['physics_dq_pre'][:],sent,h['physics_tau_applied'][:],vec('kp_eff'),vec('kd_eff'),vec('effort_limits'),bounds,ticks)
        init=vec('init_sent')
        delayed=np.vstack([np.tile(init,(ticks,1)),np.repeat(d,10,axis=0)[:-ticks]])
        prev=np.vstack([init,sent.reshape(-1,29)[:-1]])
        slew=np.repeat([.03,.014],[15,14])
        r['delay_max']=np.max(abs(delayed-h['substep_delayed_clamped'][:].reshape(-1,29)))
        r['rate_max']=np.max(abs(np.clip(delayed,prev-slew,prev+slew)-h['substep_rate_target'][:].reshape(-1,29)))
        assert max(r['delay_max'],r['rate_max'],r['rad_max'])<1e-5 and r['tau_max']<.001,r
        valid,full,moving=history(h)
        t=np.flatnonzero(h['train_window_valid'][:])
        assert len(t)==valid
        frame=np.unique(t[:,None]+np.arange(20))
        assert not z[frame].any()
        assert (h['joint_limit_excess_physics'][:][frame]<=np.deg2rad(10)+1e-7).all()
        assert (h['depth_selected_indices'][:][frame]>=0).all()
        cmd=h['command'][:]
        act=h['action'][:]
        assert np.max(abs(np.clip(act[frame],lo,hi)-d[frame]))<1e-6
        raw_diff=abs(act[frame]-d[frame])
        starts=np.flatnonzero(np.diff(np.r_[0,z.astype(int),0])==1)
        ends=np.flatnonzero(np.diff(np.r_[0,z.astype(int),0])==-1)
        m=metrics[a['terrain_type']]
        m.update(episodes=1,valid=valid,full=full,moving=moving,total=len(z),labels=len(frame),leg_clipped=int((raw_diff[:,:12].max(1)>1e-5).sum()),arm_clipped=int((raw_diff[:,15:].max(1)>1e-5).sum()),noninitial_long=int(((ends-starts)[1:]>68).sum()),segments=len(starts))
        for k in ('delay_max','rate_max','tau_max','rad_max'):errs[k].append(float(r[k]))
        errs['leg_diff'].extend(raw_diff[:,:12].max(1))
        errs['arm_diff'].extend(raw_diff[:,15:].max(1))
files=sorted(root.rglob('episode_*.h5'))
assert files
for p in files:
    try:check(p)
    except Exception:
        print('FAILED',p)
        raise
for terrain,stats in sorted(metrics.items()):print(terrain,dict(stats))
print('ALL',dict(sum(metrics.values(),collections.Counter())))
print('p95,p99,max', {k:[float('%.7g'%v) for v in np.percentile(a,[95,99,100])] for k,a in errs.items()})
