"""From the training scripts directory, inspect the report with no access to GPU or writes."""
from pathlib import Path
import json, hashlib, numpy as np
import eval_teacher_dr_stress as ev
base=Path('../evals')
src=base/'diag_per_link_contacts_20261217/first_push_ablation_r3b.json'
stage=json.loads(src.read_text())
script=Path('diag_first_push_ablation.py').read_text()
assert hashlib.sha256(script.encode()).hexdigest()=='07f8a6858b4add99d4b363829d2d7f2c8ebc153e244731166794d2a3fb7c8442'
# Restore the original launcher in memory to verify the sole resume change.
a=script.index('    if out_json.is_file():')
b=script.index('        report = {',a)
c=script.index('    for label, ckpt_p, terrain, target_env, exp_step in CASES:',b)
orig=script[:a]+''.join(x[4:] if x.startswith('    ') else x for x in script[b:c].splitlines(True)).replace('report = {','report: Dict[str, Any] = {')+script[c:]
a=orig.index('        if case_key in report[')
b=orig.index('            continue\n',a)+len('            continue\n')
assert hashlib.sha256((orig[:a]+orig[b:]).encode()).hexdigest()=='ac93eb4ba3b04d3a71ffe6f1504c99f2976c31d334240d18733dd04bc07c19c0'
assert len(stage['cases'])==4 and stage['all_comparable']==all(p['comparison']['comparable'] for p in stage['cases'].values())
ref=json.loads((base/'gate1_v2_1_run3b_dev20261215.json').read_text())
sched=ev.build_regime_schedule('harsh',24,20.,20261215)
assert stage['regime']=='harsh' and stage['num_envs']==24 and stage['seconds']==20 and stage['seed']==20261215
result={}
for case,pair in stage['cases'].items():
    c=pair['comparison']
    diff=c['realized_env_audit_mismatches']
    info={'agy_comparable':c['comparable'],'diff':diff,'all_prefix_max':max(*c['prefix_max_abs_diff_all24'].values(),*c['at_push_step_pre_push_max_abs_diff_all24'].values()),
          'target_prefix_max':max(c['prefix_max_abs_diff_target_env'].values()),'first_action_divergence':c['first_post_push_action_divergence_step_target_env']}
    for k in ('prefix_max_abs_diff_target_env','prefix_max_abs_diff_all24','at_push_step_pre_push_max_abs_diff_all24'):
        info[k]=c[k]
    assert c['comparable']==(c['schedule_sha256_match'] and c['ckpt_sha256_match'] and not diff and info['all_prefix_max']==0)
    for kind in ('orig','no_first_push'):
        m=pair[kind]
        assert m['variant']==kind
        t=m['first_push_step'];i=m['target_env']
        assert (m['terrain'],i,t) in [('stairs_down',13,133),('stairs_up',22,132)]
        v=ref['terrains'][m['terrain']]['checkpoints'][m['label']]['regimes']['harsh']
        assert hashlib.sha256(Path(m['ckpt_path']).read_bytes()).hexdigest()==m['ckpt_sha256']==v['checkpoint_sha256']
        assert m['schedule_sha256']==sched['schedule_sha256']==v['schedule_sha256']
        a=m['realized_env_audit']
        for key in set(a) & set(v['realized_env_audit']):
            assert a[key]==v['realized_env_audit'][key],key
        assert a['obs_noise_regular_calls']==8016 and a['rfi_applied_substeps']==10000 and a['rfi_order_errors']==a['warmup_rfi_enabled_violations']==0
        assert a['rfi_applied_slice_sha256']==a['rfi_noise_sha256']==v['rfi_applied_audit']['applied_slice_sha256']
        log=m['push_log']
        splan=[x for x in sched['pushes'] if x['env']==i or x['step']==t]
        assert [(x['env'],x['step'],x['planned_delta_v']) for x in log]==[(x['env'],x['step'],x['delta_v']) for x in splan]
        first=[p['env'] for p in splan if p['step']==t]
        for p in log:
            if p['step']==t:assert p['pushed_eids_order']==first and p['set_actor_called'] and p['live_at_push']
            expected=[0.,0.,0.] if p['step']==t and p['env']==i and kind=='no_first_push' else p['planned_delta_v']
            assert p['applied_delta_v']==(expected if p['live_at_push'] else None)
        tr=m['target_trace'];s=m['target_summary']
        assert [x['step'] for x in tr]==list(range(len(tr)))
        assert len(tr)==(1000 if s['term_step'] is None else s['term_step']+1)
        assert abs(max(x['hip_knee_dq_max_substep'] for x in tr)-s['max_hip_knee_dq'])<.00011
        assert abs(sum(x['tau_sat_hits_in_step'] for x in tr)/(len(tr)*120)-s['tau_sat_ratio'])<.000001
        peak=max(tr,key=lambda x:x['hip_knee_dq_max_substep'])
        info[kind]=dict(n=len(tr),event=s['termination'],final_dx=tr[-1]['dx'],max_lateral=max(abs(x['dy']) for x in tr),min_height=min(x['base_h'] for x in tr),
                       hip_knee=peak['hip_knee_dq_max_substep'],hk_time=peak['time_s'],ankle=s['max_ankle_dq'],leg12_tau_sat_hits=sum(x['tau_sat_hits_in_step'] for x in tr),
                       step=t,before=tr[t-1]['dx'],after2=tr[t+100]['dx'] if len(tr)>t+100 else None,last_before_next_push=tr[[p['step'] for p in splan if p['env']==i][1]-1]['dx'] if len(tr)>=[p['step'] for p in splan if p['env']==i][1] else None,
                       planned_target_pushes=len([x for x in log if x['env']==i]),target_calls=sum(x['live_at_push'] for x in log if x['env']==i),
                       max_single_link_J=s['nonfoot_max_20ms_Ns'],final_obs_calls=a['obs_noise_final_calls'])
    info['traces_prefix_equal']=pair['orig']['target_trace'][:t]==pair['no_first_push']['target_trace'][:t]
    info['input_and_prefix_check']=info['all_prefix_max']==0 and info['traces_prefix_equal'] and not diff and c['schedule_sha256_match'] and c['ckpt_sha256_match']
    result[case]=info
print(json.dumps(result,indent=2,allow_nan=False))
