"""Run under stage3_env.sh from the trainer's scripts directory. No simulator required."""
from pathlib import Path
import numpy as np,json,re
import eval_teacher_dr_stress as ev
def load(p):return json.loads(p.read_text())
base=Path('../evals')
out={}
schedule=ev.build_regime_schedule('harsh',24,20.,20261215)
first=[next(v['step'] for v in schedule['pushes'] if v['env']==e) for e in range(24)]
out['push_before_3s']=[e for e,s in enumerate(first) if s<150]
out['first_steps']=first
r=next(p.parent for p in Path('../teachers').glob('*/*run3d*/run_metadata.json'))
meta=load(r/'run_metadata.json')
rows=[json.loads(l) for l in (r/'ee_reset_train_telemetry.jsonl').read_text().splitlines()]
assert len(rows)==100 and all(x['term_ticks']==x['fall_ticks']+x['timeout_ticks'] for x in rows)
ticks=sum(x['rollout_steps'] for x in rows)*4096
out['training']=dict(ticks=ticks,seconds_per_reset=ticks*.02/sum(x['term_ticks'] for x in rows),timeouts=sum(x['timeout_ticks'] for x in rows),falls=sum(x['fall_ticks'] for x in rows))
for k,a in load(r/'run3d_actual.json').items():
    name='harsh' if 'feet' in k else 'clean'
    n=meta['cohort_stats'][name]['count']*a['calls']
    w,orig=(1.4,.025) if name=='harsh' else (1.,1.5)
    out['training'][name]=dict(eligible=n,activation=a['active_env_ticks']/n,mean_increment_per_eligible=a['additional_sum']*w/n,increment_over_all_old=a['additional_sum']*w/(a['raw_sum']*orig))
    assert abs(a['combined_sum']*orig-a['raw_sum']*orig-w*a['additional_sum'])<.001*a['raw_sum']*orig
for tag,label in [('3c','r3c_ee_on_100'),('3d','r3d_100')]:
    doc=load(base/f'gate1_v2_1_run{tag}_dev20261215.json')
    by={}
    for terrain in ['stairs_down','stairs_up']:
        g=doc['terrains'][terrain]['checkpoints'][label]['regimes']['harsh']
        assert g['schedule_sha256']==schedule['schedule_sha256']
        by[terrain]={'passed':g['passed'],'recovered':g['push_events_recovered'],'applied':g['push_events_applied'],'sat':g['lower_torque_sat_hits'],'peak':g['hip_knee_dq_max_rad_s'],'force':g['foot_contact_force_substep_p95_exact_n'],'episodes':{}}
        for i in (5,6,7,13,15,22,23):
            t=load(base/f'gate1_v2_1_run{tag}_traces'/f'{terrain}_{label}_harsh_seed20261215_ep{i}.json')
            assert t['summary']==g['episodes'][i] and t['checkpoint_sha256']==g['checkpoint_sha256']
            assert t['schedule_sha256']==g['schedule_sha256'] and t['realized_env_sha256']==g['realized_env_sha256']
            a=t['steps']
            assert len(a)==1000
            early=first[i]
            rec=dict(first_t=early*.02,recovered=t['pushes'][0]['recovered'],kick=t['pushes'][0]['delta_v'],snapshots={})
            for j in (early-1,early+100,341,499,999):
                rec['snapshots'][j]={k:a[j][k] for k in ('time_s','dx','dy','vx','base_h')}
            for region,sel in [('all',a),('exit',[z for z in a if z['dx']>=4.5]),('late',a[500:])]:
                rec[region]=dict(n=len(sel),sat=sum(x['tau_sat_hits_in_step'] for x in sel),peakL=max((x['knee_L_dq_max_substep'] for x in sel),default=None),peaks470=sum(x['foot_fnorm_substep_max']>=470 for x in sel))
            if i==22 and terrain=='stairs_up':
                rec['over16']=[x['time_s'] for x in a if x['knee_L_dq_max_substep']>=16]
                rec['event']=[{k:x[k] for k in ('time_s','dx','dy','vx','base_h','knee_L_dq_max_substep','knee_R_dq_max_substep','foot_fz_L_substep_max','foot_fz_R_substep_max','tau_sat_hits_in_step')} for x in a[332:347]]
                rec['min_dy']=min((x['dy'],x['time_s']) for x in a)
                rec['maxF']=max((x['foot_fnorm_substep_max'],x['time_s']) for x in a)
            by[terrain]['episodes'][i]=rec
    out[tag]=by
# Full 500 Hz source only available for Run 3C. Match identical completed control times.
for direction in ('stairs_down','stairs_up'):
    arms=[]
    for label in ('baseline','r3c_ee_on_100'):
        with np.load(base/'diag_run3c_followup_20261217/rfi'/f'{direction}_{label}_original.npz') as x:
            arms.append((np.linalg.norm(x['foot_contact_xyz'],axis=-1),x['root_dx'],x['alive_post']))
    ok=arms[0][2]&arms[1][2]
    after=ok&(arms[0][1]>=4.5)&(arms[1][1]>=4.5)
    out[direction]={}
    for region,m in [('common',ok),('exit',after),('late_exit',after&(np.arange(1000)>=500))]:
        results=[]
        for f,x,v in arms:
            z=f[m]
            old=np.maximum(z-320,0).mean()*2*.025
            add=np.clip((z-400)/70,0,1).mean()*2*1.4
            results.append(dict(ticks=int(m.sum()),old=float(old),add=float(add),combined=float(old+add),P95=float(np.quantile(z,.95)),over470=float((z>=470).mean())))
        out[direction][region]=results
        if region=='common':
            # Whole episodes are the units for sensitivity. Threshold is descriptive only.
            def gap(mask):
                terms=[]
                for f,x,v in arms:
                    y=f[mask].astype(float)
                    terms.append([np.maximum(y-320,0).mean()*.05,np.clip((y-400)/70,0,1).mean()*2,np.quantile(y,.95)])
                a,b,c=np.subtract(terms[1],terms[0])
                return [float(a+1.4*b),float(c),float(-a/b) if b>0 else None]
            loo=[gap(m&(np.arange(24)[:,None]!=i)) for i in range(24)]
            out[direction]['sensitivity']=dict(full=gap(m),leave_one_out=loo)
print(json.dumps(out,indent=2,allow_nan=False))
