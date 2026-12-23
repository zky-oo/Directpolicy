"""Do actual feet cross, transfer and bear load on the lower plane? Independent of FK projection."""
import hashlib,json
from pathlib import Path
import numpy as np
import eval_teacher_dr_stress as ev
def sha(f):return hashlib.sha256(f.read_bytes()).hexdigest()
def load(f):return json.loads(f.read_text())
base=Path('../evals/diag_run3d_20261217/harsh_cases_pd')
formal=load(Path('../evals/gate1_v2_1_run3c_dev20261215.json'))['terrains']['stairs_down']['checkpoints']
out={}
s=ev.build_regime_schedule('harsh',24,20.,20261215)
def stable(x,span=10):
    start=np.flatnonzero(np.convolve(x.astype(int),np.ones(span,dtype=int),'valid')>=span)
    return int(start[0]) if start.size else None
def stats(a):return np.percentile(a,[0,50,100]).tolist()
for label in ('baseline','r3c_ee_on_100'):
    name=base/('stairs_down_'+label+'.npz')
    m=load(name.with_suffix('.json'))
    c=m['controller']
    ref=formal[label]['regimes']['harsh']
    assert sha(Path(m['urdf_path']))==m['urdf_sha256']
    for k in ('checkpoint_sha256','schedule_sha256','realized_env_sha256'):
        assert ref[k]==m['replay_official_metrics'][k]
    assert c['env_indices']==[5,6]
    with np.load(name) as data:
        z=dict(data)
    pos=z['sphere_candidate_world_xyz'].reshape(2,10000,2,4,3)
    ticks=np.arange(10000)
    names=c['lower_dof_names']
    out[label]=dict(sha256=sha(name),envs={})
    for i,e in enumerate([5,6]):
        pd=z['pd_samples'][i]
        def field(k):return pd[:,:,c['fields'].index(k)]
        valid=z['valid_control'][i].repeat(10)
        lag=c['delay_500hz_ticks'][e]
        assert lag*2==ref['episodes'][e]['delay_ms']
        assert np.array_equal(field('fifo_input')[:-lag][valid[lag:]],field('fifo_output')[lag:][valid[lag:]])
        assert np.array_equal(field('actor_clipped'),field('fifo_input'))
        assert np.array_equal(field('submitted_nm'),z['submitted_nm'][i])
        js=c['lower_dof_sim_indices']
        qs=np.array(c['default_dof_pos_rad'],np.float32).reshape(-1)[js]+np.array(c['action_scale_rad'],np.float32).reshape(-1)[js]*field('fifo_output')
        assert np.array_equal(qs,field('target_rad'))
        for k,v in [('p_term_nm',s['kp_scale'][e,js]*(qs-field('q_before_rad'))*np.array(c['p_gain']).reshape(-1)[js]),
                    ('d_term_nm',-s['kd_scale'][e,js]*field('dq_before_rad_s')*np.array(c['d_gain']).reshape(-1)[js])]:
            np.testing.assert_allclose(field(k)[valid],v[valid],atol=1e-4,rtol=1e-5)
        mesh=z['local_solver_mesh_triangles_env'+str(e)]
        tx=mesh[:,:,0]; tz=mesh[:,:,2]
        walls=(np.ptp(tx,axis=1)<1e-5)&(np.ptp(tz,axis=1)>.15)
        edge=tx[walls].min()
        surface=tz[walls&(tx[:,0]==edge)]
        assert abs(edge-{5:116.95,6:132.95}[e])<1e-4
        toe=pos[i,:,:,:,0].max(-1)-edge
        rear=pos[i,:,:,:,0].min(-1)-edge
        bottom=pos[i,:,:,:,2].min(-1)
        fz=z['foot_fz_N'][i]
        root=z['root_world_control'][i,:,0]
        first=np.flatnonzero((toe>=0).any(1)&valid)[0]
        near_low=(np.abs(bottom-surface.min())<.03)&(rear>0)&(fz>100)&valid[:,None]
        landing=stable(near_low.any(1))
        sel=(ticks>=2000)&(ticks<5000)&valid
        sat=abs(field('submitted_nm'))>=.95*z['torque_limits_nm']
        pre=np.r_[fz[:1],fz[:-1]]
        unloaded=(pre<20)&(pre[:,::-1]>100)&sel[:,None]
        swing=unloaded.repeat(6,axis=1)
        half=(toe+rear)*.5
        out[label]['envs'][e]=dict(lag_ms=lag*2,edge=float(edge),heights=stats(surface.ravel()),window_size=int(sel.sum()),
            first_toe_s=float((first+1)*.002),first_lower_support_20ms_s=float((landing+1)*.002) if landing is not None else None,
            x_change_4_10_m=float(root[499]-root[199]),midfoot_margin_m=stats(half[sel].max(1)),toe_margin_m=stats(toe[sel].max(1)),
            below_support_samples=int(near_low[sel].sum()),start_of_cross_root_gap_m=float(edge-root[max(0,first//10-1)]),
            root_gap_4_10_m=stats(edge-root[200:500]),swing_samples=int(unloaded.sum()),
            swing_sat={names[j]:int((sat[:,j]&swing[:,j]).sum()) for j in range(12)},
            joint_sat={names[j]:int((sat[:,j]&sel).sum()) for j in range(15)},valid_ticks=int(valid.sum()))
print(json.dumps(out,indent=2))
