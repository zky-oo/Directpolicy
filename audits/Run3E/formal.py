"""Audit the frozen 3E simulation results from scripts, without initializing a simulator."""
import hashlib,json,math,sys
from pathlib import Path
import eval_teacher_dr_stress as ev
def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()
base=Path('../evals')
assert sha('eval_teacher_dr_stress.py')=='0e2b5c8a046d5511916d14a2b28271e25569c566564951ca34bcfe3e075c0a2f'
doc=base/'gate1_v2_1_run3e_dev20261215.json'
d=json.loads(doc.read_text())
prior=json.loads((base/'gate1_v2_1_run3d_dev20261215.json').read_text())
replicates=[]
trace_path=base/'gate1_v2_1_run3e_traces'
checks={'baseline':'e89febf95b6e35e7de1ee5cf82531b068db3a7d5603d0d8fb3eddb538cb1c7a5'}
checks.update(r3e_50='d74e48a77fd50d5c7dafdbaafdbc37e856980ea5309412f80a037e49e38444f0',r3e_100='a4e9a0200f84691995161d45327f1bd290fb3a69e3027840dc3c6cb8d45880a3')
assert set(d['terrains'])=={'stairs_down','stairs_up'}
results=[]
traces=[]
for regime,n in [('clean',16),('harsh',24)]:
    sched=ev.build_regime_schedule(regime,n,20.,20261215)
    for direction,t in d['terrains'].items():
        assert set(t['checkpoints'])==set(checks)
        b=t['checkpoints']['baseline']['regimes'][regime]
        for label,ck in t['checkpoints'].items():
            r=ck['regimes'][regime]
            assert r['seed']==20261215 and r['schedule_sha256']==sched['schedule_sha256']
            assert r['realized_env_sha256']==b['realized_env_sha256']
            assert sha(r['checkpoint_path'])==r['checkpoint_sha256']==checks[label]
            a=r['rfi_applied_audit']
            assert a['order_errors']==a['warmup_rfi_enabled_violations']==0 and a['obs_noise_regular_calls']==8016
            assert a['applied_substeps']==(10000 if regime=='harsh' else 0)
            if regime=='harsh':assert a['expected_rfi_noise_sha256']==a['applied_slice_sha256']
            es=r['episodes']
            assert n==len(es)==r['total'] and r['nonfinite_steps']==0
            assert r['terrain']==direction and r['regime']==regime and r['checkpoint_label']==label
            if label in ('baseline','r3e_100'):
                prev='baseline' if label=='baseline' else 'r3d_100'
                p=prior['terrains'][direction]['checkpoints'][prev]['regimes'][regime]
                if label=='baseline':assert p['checkpoint_sha256']==checks[label]
                assert p['schedule_sha256']==r['schedule_sha256']
                replicates.append(dict(terrain=direction,label=label,regime=regime,prior_label=prev,
                    same_env=p['realized_env_sha256']==r['realized_env_sha256'],
                    old_passed=p['passed'],new_passed=r['passed'],old_P95=p['foot_contact_force_substep_p95_exact_n'],new_P95=r['foot_contact_force_substep_p95_exact_n'],
                    old_peak=p['hip_knee_dq_max_exact_rad_s'],new_peak=r['hip_knee_dq_max_exact_rad_s'],
                    changed_pass=[a['episode'] for a,c in zip(p['episodes'],es) if a['passed']!=c['passed']]))
            for i,e in enumerate(es):
                assert e['episode']==i and e['goal_distance_m']==sched['goal_distances'][i]
                assert e['passed']==(e['survived'] and e['distance_m']>=e['goal_distance_m'] and e['max_lateral_m']<=3.5 and e['min_base_height_m']>=.35 and e['max_joint_limit_excess_deg']<=10)
            for k in ['passed','survived','lower_torque_sat_hits','lower_torque_sat_samples','lower_torque_hard_hits']:
                assert sum(e[k] for e in es)==r[k],k
            for k in ['hip_knee_dq_max_rad_s','ankle_max_consec_gt16_ms']:
                assert max(e[k] for e in es)==r[k]
            assert abs(r['lower_torque_sat_hits']/r['lower_torque_sat_samples']-r['lower_torque_sat_frac_exact'])<1e-9
            assert abs(sum(e['distance_m'] for e in es)/n-r['mean_distance_m'])<.0011
            speed=r['hip_knee_dq_max_exact_rad_s']<16 and r['ankle_max_consec_gt16_exact_ms']<=20 and r['dq_legs_p95_exact_rad_s']<16
            single=speed and r['passed']>=(15 if n==16 else 22)
            assert single==r['gate1_checks']['passed']
            sat=r['lower_torque_sat_hits']*b['lower_torque_sat_samples']<b['lower_torque_sat_hits']*r['lower_torque_sat_samples']
            foot=r['foot_contact_force_substep_p95_exact_n']<=b['foot_contact_force_substep_p95_exact_n']+1e-9
            pair=None
            if label!='baseline':
                p=t['paired_comparisons'][label][regime]
                ph=p['paired_checks']
                assert ph==ev.compute_paired_gate1_summary(b,r)['paired_checks']
                pair=single and sat and foot and (regime=='clean' or r['passed']>b['passed'])
                assert sat==ph['lower_torque_sat_reduced_if_baseline_gt_0'] and foot==ph['foot_contact_force_substep_p95_not_worse']
                assert pair==p['passed']==ph['passed']
                for category,x,y in [('both_pass',1,1),('base_only',1,0),('cand_only',0,1),('both_fail',0,0)]:
                    assert p['paired_counts'][category]==sum((a['passed'],c['passed'])==(x,y) for a,c in zip(b['episodes'],es))
            keys=['terrain','regime','checkpoint_label','passed','total','survived','mean_distance_m','foot_contact_force_substep_p95_exact_n','hip_knee_dq_max_exact_rad_s','dq_legs_p95_exact_rad_s','ankle_max_consec_gt16_exact_ms','lower_torque_sat_hits','lower_torque_sat_samples','push_events_applied','push_events_recovered','lower_torque_sat_frac_exact']
            results.append(dict({k:r[k] for k in keys},single=single,pair=pair,failed_checks=[k for k,v in ph.items() if not v and k!='passed'] if label!='baseline' else [],exceptions=[e for e in es if not e['passed'] or e['hip_knee_dq_max_rad_s']>=16 or e['ankle_max_consec_gt16_ms']>20]))
for direction in d['terrains']:
    eligible=[name for name in checks if name!='baseline' and all(t['pair'] for t in results if t['terrain']==direction and t['checkpoint_label']==name)]
    win=d['recommended_winners'][direction]
    assert bool(eligible)==win['passed'] and (win['label'] in eligible if eligible else win['label'] is None)
for f in sorted(trace_path.glob('*.json')):
    t=json.loads(f.read_text())
    r=d['terrains'][t['terrain']]['checkpoints'][t['checkpoint_label']]['regimes'][t['regime']]
    for k in ['seed','checkpoint_sha256','schedule_sha256','realized_env_sha256']:assert r[k]==t[k]
    e=r['episodes'][t['episode']]
    steps=t['steps']
    assert t['summary']==e
    assert len(steps)*150==e['lower_torque_sat_samples']
    assert sum(s['tau_sat_hits_in_step'] for s in steps)==e['lower_torque_sat_hits']
    assert abs(steps[-1]['dx']-e['distance_m'])<.001
    peak=max(steps,key=lambda s:s['hip_knee_dq_max_substep'])
    assert abs(peak['hip_knee_dq_max_substep']-e['hip_knee_dq_max_rad_s'])<.0011
    traces.append(dict(file=f.name,peak_s=peak['time_s'],peak=peak['hip_knee_dq_max_substep'],kneeL=peak['knee_L_dq_max_substep'],kneeR=peak['knee_R_dq_max_substep']))
assert len(results)==12 and sum(r['total'] for r in results)==240
ids=[5,6,7,13,15,22,23] 
expected={f"{terrain}_{label}_{regime}_seed20261215_ep{i}.json" for terrain in d['terrains'] for label in checks for regime,n in [('clean',16),('harsh',24)] for i in ids if i<n}
assert {t['file'] for t in traces}==expected
print(json.dumps(dict(runs=results,traces=traces,sha=sha(doc),checkpoints=checks,winners=d['recommended_winners'],replicates=replicates,case13_pushes=[p for p in sched['pushes'] if p['env']==13]),indent=2))
