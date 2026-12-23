"""Read-only analysis of independent case trajectories and training horizon."""
from pathlib import Path
import json, numpy as np
import eval_teacher_dr_stress as ev
root=Path('../evals')
sched=ev.build_regime_schedule('harsh',24,20.,20261215)
doc=json.loads((root/'gate1_v2_1_run3b_dev20261215.json').read_text())
cases={}
for kind in ('ctrl','nonfoot'):
    label=f'r3b_{kind}_100'
    p=root/'diag_per_link_contacts_20261217'/f'perlink_stairs_down_{label}.npz'
    assert json.loads(p.with_suffix('.json').read_text())['schedule_sha256']==sched['schedule_sha256']
    with np.load(p) as data:
        assert data['alive_post'][13].all()
        x=data['root_dx'][13,:].astype(float)
        force=data['nonfoot_norm'][13].sum(1,dtype=float)
        ff=data['foot_norm'][13]
        j=np.convolve(force,np.ones(10)*.002,'valid')
        pp=int(j.argmax())
        t0=int(np.flatnonzero(j>10)[0])
        i=int(x.argmax())
        row=doc['terrains']['stairs_down']['checkpoints'][label]['regimes']['harsh']['episodes'][13]
        down=dict(formal=row,replica_end_x=float(x[-1]),replica_max_x=float(x[i]),max_x_time=(i+1)*.02,
            first_10_ns_window_start=t0*.002,peak_start=pp*.002,max_20ms=float(j.max()),peak_x=float(x[pp//10]),
            prior_J_at_max_x=float(j[:(i+1)*10-9].max()),x_before_push=float(x[132]),
            x_at_5s=float(x[249]),x_at_10s=float(x[499]),x_at_15s=float(x[749]),
            replica_foot_p95=float(np.quantile(ff,.95)))
    up=json.loads((root/'gate1_v2_1_run3b_traces'/f'stairs_up_{label}_harsh_seed20261215_ep22.json').read_text())
    ss=up['steps']
    pp=root/'diag_per_link_contacts_20261217'/f'perlink_stairs_up_{label}.npz'
    with np.load(pp) as d:
        x=d['root_dx'][22]
        dx_error=float(abs(x-np.array([s['dx'] for s in ss])).max())
        f_error=float(abs(d['foot_norm'][22].reshape(1000,-1).max(1)-np.array([s['foot_fnorm_substep_max'] for s in ss])).max())
        assert dx_error<=.000051 and f_error<=.051
        jr=np.convolve(d['nonfoot_norm'][22].sum(1,dtype=float),np.ones(10)*.002,'valid')
        xidx=131+int(x[131:223].argmax())
        ua=dict(dx_max_abs_diff=dx_error,foot_peak_max_abs_diff=f_error,max_J_Ns=jr.max(),max_J_start_s=jr.argmax()*.002,
            max_x_before_4_46=float(x[xidx]),max_x_s=(xidx+1)*.02,first_10ns_s=float(np.flatnonzero(jr>10)[0])*.002 if any(jr>10) else None)
    first=next((s['step'] for s in ss if s['knee_R_dq_max_substep']>16),None)
    cases[label]=dict(down13=down,up22=dict(crosscheck=ua,first_push=up['pushes'][0],first_right_knee_gt16=first,near_peak=ss[218:225]))
ticks=500
renew=[0.]
first=[0.,(ticks+1)/(2*ticks)]+[(ticks+1-j)/ticks**2 for j in range(2,25)]
baseline={}
for j in range(1,25):
    renew.append(sum(1+renew[j-i] for i in range(1,j+1))/ticks)
    if j in [1,20,24]:
        baseline[j]=4096*sum(first[i]*(1+renew[j-i]) for i in range(1,j+1))
delays=np.round(np.arange(300001)/150000/.02+150)
coverage=np.maximum(0,1-delays/500).mean()
coverage2=np.maximum(0,1-(delays+100)/500).mean()
print(json.dumps(dict(cases=cases,idealized_motion_end_counts=baseline,idealized_first_push_before_end=coverage,
                       idealized_full_2s_follow_up=coverage2,formal_first_pushes_before_3s=sum(p['step']<150 for p in sched['pushes']),
                       total_pushes=len(sched['pushes']),pushes_after_10s=sum(p['step']>=500 for p in sched['pushes'])),indent=2))
