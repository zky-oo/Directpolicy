import numpy as np,json,hashlib,sys
from pathlib import Path
root=Path(sys.argv[1] if len(sys.argv)>1 else '../evals/preflight_run3f_20261219')
s=json.loads((root/'frozen_rollout_summary.json').read_text())
assert s['start_checkpoint_sha256']=='e89febf95b6e35e7de1ee5cf82531b068db3a7d5603d0d8fb3eddb538cb1c7a5'
assert s['optimizer_updates']==s['nonfinite_count']==0 and s['params_sha_before']==s['params_sha_after']
assert s['num_envs']==4096 and s['dr_cohort_alpha']==1 and abs(s['dt_s']-.02)<1e-7
assert sum(s['terrain_level_hist_step0'])==4096
for key,val in s['reward_parity_checks'].items():
    if isinstance(val,(int,float)):assert abs(val)<1e-5,(key,val)
p=root/'frozen_rollout_samples.npz'
v=dict(np.load(p,allow_pickle=False))
assert all(np.isfinite(x).all() for x in v.values() if x.dtype.kind in 'fi')
c=v['cohort_id']
assert set(c)=={0,1,2} and len(c)==s['sparse_samples_count']
t=np.abs(v['torques_substep'].astype('f8'))/v['torque_limits']
assert t.shape==(len(c),10,15)
e=np.clip(t.max(axis=1)-.8,0,.5)
P=(e+2*e**2).sum(1)
F=np.maximum(v['foot_force_norms'].astype('f8')-320.,0).sum((1,2))/10
D=np.clip(10*t-8.5,0,1).sum((1,2))/10
a=-.02*(1.5*P+.025*F)
b=a-.02*D*(c==0)
actual_a,actual_b=v['arm_a_tf_lb'],v['arm_b_tf_lb']
err=[float(abs(x-y).max()) for x,y in [(a,actual_a),(b,actual_b),(b-a,actual_b-actual_a)]]
assert max(err)<1e-5,err
assert np.array_equal(actual_a[c>0],actual_b[c>0]) and np.array_equal(v['arm_a_ub'],v['arm_b_ub'])
assert ((c==0)&(D>0)).any() and ((c==0)&(D==0)).any()
review={}
if 'rfi_verification' in s:
    hit=v['is_reset_tick']
    assert hit.any() and not hit.all()
    da=v['arm_b_lb_full']-v['env_lb_full']
    assert abs(da-(b-a)).max()<1e-5
    assert np.array_equal(v['env_lb_full'],v['arm_a_lb_full'])
    review['resets']=int(hit.sum())
    review['reset_cost_hits']=int(((a>b)&hit).sum())
    review['full_maxerr']=float(abs(da-(b-a)).max())
    z=v['low_step_foot_z_window']
    force=v['low_step_foot_fz_window']
    gap=v['low_step_init_load_z_m']-z.max(1)
    assert z.shape==force.shape and z.shape[1]==10 and np.all(gap>=.14-1e-6) and np.all(force>100)
    vx=v['low_step_vx_cmd']
    low=(vx>.0)&(vx<=.45001)&(v['low_step_level']>=4)
    review['windows']=[len(z),int(low.sum()),float(gap.min()),float(force.min())]
    rv=s['rfi_verification']
    review['rfi']={}
    for phase in ['init_stats','post_reset_stats']:
        for split,q in rv[phase].items():
            if not isinstance(q,dict) or 'clean' not in q:continue
            for i,name in enumerate(['clean','moderate','harsh']):
                st=q[name]
                if not st['count_envs']: continue
                assert st['total_samples']==st['count_envs']*290
                assert st['excess_gt_tol_count']==0
                assert abs(st['theoretical_max_bound_nm']-139*.04*i)<.0001
                assert st['max_abs_nm']<=139*.04*i+.001
                assert st['nonzero_frac']>.85 if i else st['max_abs_nm']<=.001
                review['rfi']['/'.join([phase,split,name])]=[st['count_envs'],st['max_abs_nm'],st['nonzero_frac']]
    assert len(review['rfi'])>=6
print(json.dumps(dict(review=review,summary=s,sparse_sha=hashlib.sha256(p.read_bytes()).hexdigest(),errors=err,n_per_group=np.bincount(c).tolist(),unmasked_hits=[int(((c==i)&(D>0)).sum()) for i in range(3)]),indent=1))
