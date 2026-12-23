import h5py, json, os
from pathlib import Path
from collections import defaultdict, Counter
root=Path('r6d/datasets')
r1=Path('r6c_r1/train/student_final.pt')
def audit(p):
    with h5py.File(p,'r') as h:
        a=h.attrs
        def vec(key):
            return np.array(json.loads(a[key])).reshape(-1)
        assert a['student_sha256']=='1101e6cd8e71eba75c26d1393c5da2ecab1ef7d7219a35347b443d8873118ec1'
        assert Path(a['student_ckpt']).samefile(r1) and a['success'] and not a['stand_bad']
        assert abs(a['sim_dt']-.002)<1e-7 and abs(a['control_dt']-.020)<1e-7 and not a['student_q_pm_078_clamp']
        ticks=a['delay_ticks']
        assert ticks*2==a['action_delay_ms']
        assert a['friction_injection_mode']=='precreate_asset_rigid_shape_properties'
        assert a['ground_static_friction']>=a['ground_dynamic_friction']>0 and a['non_foot_max_diff']<1e-6
        for side in ('left','right'):
            vals=[a['foot_friction_'+stage+side] for stage in ['precreate_','postcreate_','']]
            assert np.isfinite(vals).all() and min(vals)>0 and np.ptp(vals)<2e-6
        d=h['executed_action'][:]
        z=h['student_executed'][:].astype(bool)
        lo,hi=vec('harness_lower'),vec('harness_upper')
        assert np.abs(d-np.clip(d,lo,hi)).max()<1e-6
        assert np.abs(np.clip(h['action'][:][~z],lo,hi)-d[~z]).max()<1e-6
        q,dq,s,tau=[h[k][:] for k in ['physics_q_pre','physics_dq_pre','substep_sent_target','physics_tau_applied']]
        bounds=vec('hard_joint_limits').reshape(29,2)
        assert np.allclose(lo[:15],bounds[:15,0]+.025) and np.allclose(hi[:15],bounds[:15,1]-.025)
        result=residuals(d,q,dq,s,tau,vec('kp_eff'),vec('kd_eff'),vec('effort_limits'),bounds,ticks)
        init=vec('init_sent')
        delayed=np.vstack([np.tile(init,(ticks,1)),np.repeat(d,10,0)[:-ticks]])
        prev=np.vstack([init,s.reshape(-1,29)[:-1]])
        slew=np.repeat([.03,.014],[15,14])
        result['fifo']=float(np.max(abs(delayed-h['substep_delayed_clamped'][:].reshape(-1,29))))
        result['rate']=float(np.max(abs(np.clip(delayed,prev-slew,prev+slew)-h['substep_rate_target'][:].reshape(-1,29))))
        assert result['fifo']<1e-5 and result['rate']<1e-5 and result['tau_max']<.001 and result['rad_max']<1e-5,result
        valid,full,moving=history(h)
        assert (h['depth_selected_indices'][:][h['train_window_valid'][:].astype(bool)]>=0).all()
        return dict(id=a['episode_id'],skill=a['terrain_type'],seed=int(a['terrain_seed']),split=a['split'],ticks=int(ticks),nominal=int(a['is_nominal']),n=len(z),z=int(sum(z)),valid=valid,full=full,moving=moving,mu_l=float(a['foot_friction_left']),mu_r=float(a['foot_friction_right']),gnd=float(a['ground_dynamic_friction']),**result)
if os.environ.get('INDEX'):
    idx=json.load(open(os.environ['INDEX']))
    paths=[Path(r['h5_path']) for r in idx.values() if r['source_group'].startswith('r6d')]
else:
    paths=sorted(root.rglob("*.h5"))
rows=[]
for p in paths:
    try:rows.append(audit(p))
    except Exception:
        print('CHECK FILE',p,flush=True)
        raise
assert rows and len(set(r['id'] for r in rows))==len(rows)
for k in sorted(set(r['skill'] for r in rows)):
    rr=[r for r in rows if r['skill']==k]
    print(k,len(rr),{k:sum(r[k] for r in rr) for k in ('nominal','valid','full','moving')},sorted({r['ticks'] for r in rr}),sorted(set(round(r['gnd'],3) for r in rr)))
print('PASS',len(rows), {k:max(r[k] for r in rows) for k in ('fifo','rate','rad_max','tau_max')},{k:sum(r[k] for r in rows) for k in ('n','slew_hits','projection_hits')})
