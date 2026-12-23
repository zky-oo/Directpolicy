"""Read-only audit from the project scripts directory. A partial run is never labelled complete."""
import json, hashlib, math, yaml,sys
from pathlib import Path
def sha(f):
    return hashlib.sha256(Path(f).read_bytes()).hexdigest()
def read(p):
    return json.loads(p.read_text())
assert sha('eval_teacher_dr_stress.py')=='0e2b5c8a046d5511916d14a2b28271e25569c566564951ca34bcfe3e075c0a2f'
root=Path('../teachers/sim2real_dr_20261215')
cfgs=[]
runs=[]
for f in sorted(root.glob('*-joint_stairs_dr_run3c_*-locomotion/nonfoot_train_telemetry.jsonl')):
    cfg=yaml.safe_load((f.parent/'holosoma_config.yaml').read_text())
    t=cfg['training']
    assert t['seed']==20261215 and t['num_envs']==4096
    assert sha(t['checkpoint'])=='0a6afd7fe022b2a7a08a7de37d695c2a1092f4d04cd9dda1035b91d67c04eb63'
    name=t.pop('name')
    w=0
    active={'joint_stairs_dr_run3c_ee_off':False,'joint_stairs_dr_run3c_ee_on':True}[name]
    meta=read(f.parent/'run_metadata.json')
    assert meta['start_checkpoint']==t['checkpoint'] and meta['seed']==t['seed']
    assert meta['control_decimation']==10 and math.isclose(meta['sim_dt'],.002,rel_tol=1e-6) and math.isclose(meta['env_dt'],.02,rel_tol=1e-6)
    assert meta['terrain_mix']['stairs_up']==meta['terrain_mix']['stairs_down']==.5
    assert meta['foot_force_term']['params']['max_contact_force']==320 and meta['foot_force_term']['weight']==-.025
    assert meta['nonfoot_contact_term']['effective_weight_in_reward_manager']==0
    assert not meta['nonfoot_contact_term']['active_in_reward_manager']
    assert meta['fixed_full_dr_alpha'] and meta['dr_cohort_alpha_init']==1
    assert meta['actor_lr']==dict(lower_body=1e-5,upper_body=2.5e-6) and set(meta['critic_lr'].values())=={3e-5}
    assert not any(meta['actor_std_requires_grad'].values())
    ee=meta['ee_reset_mask_config']
    assert ee['enable_reset_ee_mask']==active and ee['enable_ee_reset_telemetry']
    warm=ee['reset_all_ee_audit']
    assert len(warm)==ee['reset_all_calls_captured']==2
    for v in warm:
        assert v['ee_forces_enabled'] and v['masked_envs']==(4096 if active else 0)
        if active:
            assert v['mask_remaining_after_consume']==v['applied_F_nonzero_hands']==v['masked_applied_F_max_N']==v['masked_obs_cache_max_N']==0
    telemetry=[json.loads(l) for l in (f.parent/'ee_reset_train_telemetry.jsonl').read_text().splitlines()]
    assert cfg['reward']['terms']['penalty_nonfoot_contact_substep']['weight']==0
    cfgs.append(cfg)
    rows=[json.loads(x) for x in f.read_text().splitlines()]
    n=len(rows)
    assert 1<=n<=100 and len(telemetry)==n
    for i,(x,y) in enumerate(zip(telemetry,rows),1):
        assert all(math.isfinite(v) for v in x.values())
        assert x['enable_reset_ee_mask']==active and x['rollout_steps']==24
        assert x['term_ticks']==x['fall_ticks']+x['timeout_ticks']
        for field in ['abs_iter','delta_iter','J_weighted_mean_Ns','J_weighted_max_Ns','term_ticks']:
            assert x[field]==y[field]
        if active:
            assert x['mask_remaining_max']==x['masked_F_max_N']==x['masked_obs_max_N']==x['bad_F_dist_gt_2m_total']==0
            assert x['masked_envs_total']>0
        else:assert x['masked_envs_total']==0
        assert 0<x['unmasked_F_nonzero_frac']<1
    def totals(q):
        return dict(n=len(q),bad_hands=sum(r['bad_F_dist_gt_2m_total'] for r in q),
            bad_iters=sum(r['bad_F_dist_gt_2m_total']>0 for r in q),
            max_moment=max(r['tau_vs_root_max_Nm'] for r in q),
            max_J=max(r['J_weighted_max_Ns'] for r in q),
            avg_J=sum(r['J_weighted_mean_Ns'] for r in q)/len(q),
            masked=sum(r['masked_envs_total'] for r in q),
            nonzero=[min(r['unmasked_F_nonzero_frac'] for r in q),max(r['unmasked_F_nonzero_frac'] for r in q)],
            non_timeout=sum(r['fall_ticks'] for r in q),timeouts=sum(r['timeout_ticks'] for r in q))
    if '--complete' in sys.argv:assert n==100
    for i,r in enumerate(rows,1):
        assert all(math.isfinite(v) for v in r.values())
        assert r['delta_iter']==i and r['abs_iter']==75196+i
        assert r['ticks']==24 and r['env_ticks']==4096*24
        assert r['effective_weight']==w and 0<=r['term_nonzero_ticks']<=r['term_ticks']
        assert 0<=r['raw_pen_mean']<=r['nonzero_frac']<=1
        assert abs(r['J_weighted_mean_Ns']-r['J_knee_shin_mean_Ns']-2*r['J_core_upper_mean_Ns'])<.00003
        assert abs(math.tanh(r['J_weighted_max_Ns']/12)-r['raw_pen_max'])<.00002
    path=f.parent/'checkpoints_manifest.json'
    checks={}
    if path.exists():
        man=read(path)
        assert man['start_abs_iter']==75197 and man['total_delta_iters']==100 and man['milestones']==[50,100]
        for k,v in man['checkpoints'].items():
            a=int(k)
            assert a in [50,100] and v['abs_iter']==75196+a and v['delta_iters']==a and a<=n
            p=f.parent/v['filename']
            assert p.resolve()==Path(v['path']).resolve()
            assert sha(p)==v['sha256']
            checks[k]=v['sha256']
    mean=lambda key:sum(r[key] for r in rows)/n
    if '--complete' in sys.argv:assert set(checks)=={'+50','+100'}
    runs.append(dict(run=f.parent.name,n=n,weight=w,enabled=active,warm=warm,first=totals(telemetry[:1]),
                     later=totals(telemetry[1:]) if n>1 else None,all=totals(telemetry),nonzero=mean('nonzero_frac'),term_hits=sum(r['term_nonzero_ticks'] for r in rows),
                     mean_raw=mean('raw_pen_mean'),mean_term=w*.02*mean('raw_pen_mean'),mean_lower=mean('lb_step_rew_mean'),
                     mean_J=mean('J_weighted_mean_Ns'),checkpoints=checks))
diff=sorted(set(k for c in cfgs[1:] for k in c if c[k]!=cfgs[0].get(k)))
assert runs and not diff,diff
if '--complete' in sys.argv:assert len(runs)==2 and set(r['enabled'] for r in runs)=={False,True}
print(json.dumps(dict(runs=runs,config_diff_ignoring_name=diff),indent=2))
