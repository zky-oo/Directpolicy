"""Independent CPU checks of per-sample torque and saturation spans on the formal Clean cohort.
Run via python -B - in sim2real_dr_20261215/scripts with the training environment.
"""
from pathlib import Path
import json,hashlib,sys
import numpy as np
import eval_teacher_dr_stress as ev
def read(p): return json.loads(p.read_text())
def sha(p): return hashlib.sha256(p.read_bytes()).hexdigest()
base=Path('../evals/diag_run3d_20261217/clean_pd')
ref=Path('../evals/gate1_v2_1_run3c_dev20261215.json')
assert sha(ref)=='6a6f98f6b0ec465ee252c0a0339d66a541a50b3490ca39b89c37518c2432bf3a'
assert sha(Path('eval_teacher_dr_stress.py'))=='0e2b5c8a046d5511916d14a2b28271e25569c566564951ca34bcfe3e075c0a2f'
formal=read(ref)['terrains']
def run(direction,label):
    path=base/(direction+'_'+label+'.json')
    m=read(path)
    r=m['replay_official_metrics']
    old=formal[direction]['checkpoints'][label]['regimes']['clean']
    for k in ['checkpoint_sha256','realized_env_sha256','schedule_sha256']:assert r[k]==old[k]
    assert r['schedule_sha256']==ev.build_regime_schedule('clean',16,20.,20261215)['schedule_sha256']
    assert m['official_reference_sha256']==sha(ref)
    c=m['controller']
    assert c['clip_torques'] and c['clip_actions'] and not c['has_legacy_control_delay']
    assert c['env_indices']==list(range(16)) and c['delay_500hz_ticks']==[10]*16
    joints=c['lower_dof_names']
    idx=[c['sim_dof_names'].index(n) for n in joints]
    assert idx==c['lower_dof_sim_indices'] and len(joints)==15
    npz=path.with_suffix('.npz')
    with np.load(npz) as buff:
        valid=buff['valid_control'].repeat(10,axis=1)
        tau,lim=buff['submitted_nm'],buff['torque_limits_nm']
        fz=buff['foot_fz_N']
        dx=buff['root_dx_m'].repeat(10,axis=1)
        ij=buff['pd_sample_indices']
        pd=buff['pd_samples']
    assert tau.shape==(16,10000,15) and valid.all() and np.isfinite(tau).all()
    assert np.array_equal(lim,[88,139,88,139,35,35]*2+[88,35,35])
    assert np.all(abs(tau)<=lim)
    hit=(abs(tau)>=np.float32(.95)*lim)
    hard=(abs(tau)>=np.float32(.999)*lim)
    keep=hit.copy()
    keep[:,:125,:]=True
    assert np.array_equal(np.argwhere(keep),ij)
    eid,t,j=ij.T
    assert len(pd)==len(t)
    def col(k):return pd[:,c['fields'].index(k)]
    def gain(k):
        a=np.asarray(c[k],np.float32).reshape(-1)
        return a[0] if len(a)==1 else a[np.array(idx)[j]]
    def equal(x,y):np.testing.assert_array_equal(x,y)
    equal(col('actor_clipped'),np.clip(col('actor_raw'),-c['action_clip_value'],c['action_clip_value']))
    equal(col('actor_clipped'),col('fifo_input'))
    fifo=np.full_like(tau,np.nan)
    fifo[eid,t,j]=col('fifo_input')
    prev=np.zeros_like(tau)
    prev[:,10:]=fifo[:,:-10]
    prior=prev[eid,t,j]
    test=np.isfinite(prior)&(t>=10)
    equal(prior[test],col('fifo_output')[test])
    target=gain('default_dof_pos_rad')+gain('action_scale_rad')*col('fifo_output')
    equal(target,col('target_rad'))
    p=gain('p_gain')*(target-col('q_before_rad'))
    d=-gain('d_gain')*col('dq_before_rad_s')
    equal(p,col('p_term_nm'))
    equal(d,col('d_term_nm'))
    assert not col('rfi_nm').any()
    equal(p+d,col('unclipped_nm'))
    submitted=np.clip(p+d,-lim[j],lim[j])
    for a in [col('computed_nm'),col('submitted_nm'),tau[eid,t,j]]:equal(a,submitted)
    events=[]
    top=np.zeros((16,15),int)
    for a in range(16):
        for b in range(15):
            edges=np.flatnonzero(np.diff(np.r_[False,hit[a,:,b],False].astype(int)))
            for t0,t1 in edges.reshape(-1,2):
                top[a,b]=max(top[a,b],t1-t0)
                at=(eid==a)&(j==b)&(t>=t0)&(t<t1)
                events.append(dict(env=a,level=a%8+2,joint=joints[b],start_s=t0/500.,dx_m=float(dx[a,t0]),ticks=int(t1-t0),
                    sign=int(np.sign(tau[a,t0,b])),peak_ratio=float((abs(p[at]+d[at])/lim[b]).max()),p_mean=float(p[at].mean()),d_mean=float(d[at].mean()),
                    fz_before=fz[a,max(t0-1,0)].tolist(),fz_end=fz[a,t1-1].tolist()))
    assert dict(zip(joints,top.max(0)))==r['max_consec_tau_sat_substeps_per_joint']
    for k,x in [('lower_torque_sat_hits',hit),('lower_torque_hard_hits',hard)]:
        assert int(x.sum())==m['captured'][k]==r[k]
        equal(x.sum((1,2)),[u[k] for u in r['episodes']])
    assert r['lower_torque_sat_samples']==tau.size
    sat=hit[eid,t,j]
    side=np.minimum(j//6,1)
    before=fz[eid,np.maximum(t-1,0),side]
    other=fz[eid,np.maximum(t-1,0),1-side]
    error=target-col('q_before_rad')
    now=col('fifo_input')*gain('action_scale_rad')+gain('default_dof_pos_rad')
    instant=(now-col('q_before_rad'))*gain('p_gain')+d
    def desc(k):
        x=k&sat
        def n(z):return int((x&z).sum())
        pos=dx[eid,t]
        return dict(hits=int(x.sum()),hard=n(hard[eid,t,j]),clipped=n(abs(p+d)>lim[j]),positive=n(p+d>0),
            p_alone=n(abs(p)>=.95*lim[j]),d_alone=n(abs(d)>=.95*lim[j]),additive=n(p*d>0),d_larger=n(abs(d)>abs(p)),
            delayed_only_static=n(abs(instant)<.95*lim[j]),median_abs_target_error_rad=float(np.median(abs(error[x]))) if x.any() else None,
            level9=n(eid%8==7),pre_support_gt100=n((j<12)&(before>100)),pre_free_lt20=n((j<12)&(before<20)&(other>100)),
            pre_double_gt100=n((j<12)&(before>100)&(other>100)),first_250ms=n(t<125),
            by_dx=[n((pos>=a)&(pos<b)) for a,b in [(-np.inf,1.2),(1.2,3.5),(3.5,4.5),(4.5,np.inf)]])
    ratio=np.abs(tau)/lim
    exc=np.clip(ratio-.8,0,.5).reshape(16,1000,10,15).max(2)
    pk=exc+2*exc**2
    return dict(raw_sha=sha(npz),checkpoint=r['checkpoint_sha256'],summary=desc(True),
                trajectory_match={k:r[k]==old[k] for k in ['passed','survived','lower_torque_sat_hits','lower_torque_hard_hits','max_consec_tau_sat_substeps_per_joint','foot_contact_force_substep_p95_exact_n','episodes']},
                old_hits=old['lower_torque_sat_hits'],old_hard=old['lower_torque_hard_hits'],fifo_checked_at_hits=int((test&sat).sum()),
                per_joint={name:desc(j==i) for i,name in enumerate(joints) if hit[:,:,i].any()},
                per_env=hit.sum((1,2)).tolist(),runs=len(events),longest=sorted(events,key=lambda x:-x['ticks'])[:16],
                equivalent_peak_cost=float(pk.sum(dtype='f8')),any_hit_blocks=int(hit.reshape(16,1000,10,15).any(2).sum()),
                above_80=int((ratio>.8).sum()),advancing_level9=desc(eid%8==7))
out={}
for direction in ('stairs_down','stairs_up'):
    for label in ('baseline','r3c_ee_on_100'):
        if '--partial' in sys.argv and not (base/(direction+'_'+label+'.json')).exists():continue
        out.setdefault(direction,{})[label]=run(direction,label)
assert out
print(json.dumps(out,indent=2,allow_nan=False))
