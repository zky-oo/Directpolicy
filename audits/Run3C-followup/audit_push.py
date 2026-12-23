"""Independent CPU audit of Run3C first-lateral-push ablation. Run in scripts with the result directory."""
import json, hashlib, sys
import numpy as np
from pathlib import Path
import eval_teacher_dr_stress as ev
def sha(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()
def load(path):return json.loads(Path(path).read_text())
def dist(x):
    if not len(x):return None
    return [float(v) for v in np.quantile(x,[.05,.5,.95])]
def maxdiff(a,b):return float(np.abs(a.astype(float)-b.astype(float)).max())
folder=Path(sys.argv[1])
orig_only='--original' in sys.argv
refpath=Path('../evals/gate1_v2_1_run3c_dev20261215.json')
assert sha(refpath)=='6a6f98f6b0ec465ee252c0a0339d66a541a50b3490ca39b89c37518c2432bf3a'
assert sha('eval_teacher_dr_stress.py')=='0e2b5c8a046d5511916d14a2b28271e25569c566564951ca34bcfe3e075c0a2f'
ref=load(refpath)['terrains']['stairs_down']['checkpoints']['r3c_ee_on_100']['regimes']['harsh']
plan=ev.build_regime_schedule('harsh',24,20.,20261215)
steps={5:184,6:177}
def rotate(q,p):
    a=q[...,:3]
    b=q[...,3:]
    return 2*np.sum(a*p,axis=-1,keepdims=True)*a+(2*b*b-1)*p+2*b*np.cross(a,p)
def read(name,target):
    m=load(folder/(name+'.json'))
    f=folder/(name+'.npz')
    assert name==m['variant'] and m['intervened_env']==target and m['terrain']=='stairs_down'
    assert sha(refpath)==m['reference_eval_json_sha256'] and m['ckpt_sha256']==ref['checkpoint_sha256']==sha(m['ckpt_path'])
    assert plan['schedule_sha256']==m['schedule_sha256']==ref['schedule_sha256']
    assert m['realized_env_sha256_before_rollout']==ref['realized_env_sha256']
    assert m['npz_size_bytes']==f.stat().st_size
    a=m['realized_env_audit']
    for k,v in ref['realized_env_audit'].items():assert a[k]==v,k
    assert a['rfi_applied_slice_sha256']==ref['rfi_applied_audit']['applied_slice_sha256']
    assert a['rfi_applied_substeps']==10000 and a['obs_noise_regular_calls']==8016
    assert a['rfi_order_errors']==a['warmup_rfi_enabled_violations']==0
    g=m['foot_geometry']
    assert g['urdf_sha256']==sha(g['urdf_path'])
    assert g['foot_names']==['left_ankle_roll_link','right_ankle_roll_link']
    with np.load(f) as z:v=dict(z)
    assert list(v['target_envs'])==[5,6] and np.all(np.diff(v['alive_post'].astype(int),axis=1)<=0)
    assert all(np.isfinite(arr).all() for arr in v.values())
    pushes=sorted(plan['pushes'],key=lambda p:p['step'])
    assert len(m['push_log'])==len(pushes)
    def live(e,t):return t==0 or bool(v['alive_post'][e,t-1])
    for h,w in zip(m['push_log'],pushes):
        e,t=w['env'],w['step']
        dv=np.asarray(w['delta_v'],np.float32)
        assert (e,t)==(h['env'],h['step']) and np.array_equal(h['planned_delta_v'],dv)
        assert h['live_at_push']==live(e,t) and h['pushed_eids_order']==[x['env'] for x in pushes if x['step']==t and live(x['env'],t)]
        if live(e,t):
            before=v['pre_root_states'][e,t,7:10]
            if e==target and t==steps[e]:dv[1]=0
            assert np.array_equal(h['commanded_delta_v'],dv)
            assert np.array_equal(h['root_velocity_before'],before)
            assert np.array_equal(h['root_velocity_written'],before+dv)
            assert np.array_equal(h['setter_root_velocity_f32'],before+dv)
            assert np.array_equal(h['actual_delta_v_f32'],(before+dv)-before)
    assert np.allclose(v['foot_norm'],np.linalg.norm(v['foot_xyz'].astype(float),axis=-1),rtol=1e-6,atol=.0001)
    state=v['foot_state'].astype(float)
    q=state[...,3:7]
    assert np.max(abs(np.linalg.norm(q,axis=-1)-1))<1e-5
    centers=v['collision_sphere_centers_link_m']
    rr=v['collision_sphere_radii_m']
    candidate=state[...,None,:3]+rotate(q[...,None,:],centers)
    candidate[...,2]-=rr
    com=state[...,:3]+rotate(q,v['foot_com_link_xyz_m'][:,None,None])
    vel=state[...,None,7:10]+np.cross(state[...,None,10:13],candidate-com[...,None,:])
    erp=maxdiff(candidate,v['sphere_candidate_world_xyz'])
    erv=maxdiff(vel,v['sphere_candidate_world_vxyz'])
    assert erp<1e-4 and erv<.003,(erp,erv)
    # Separate linear velocity at the origin and at the centre of mass by finite differences.
    def residual(pos):
        p=pos.reshape(2,10000,2,3)
        linear=state.reshape(2,10000,2,13)[:,1:,:,7:10]
        return dist(np.linalg.norm(np.diff(p,axis=1)/.002-linear,axis=-1).ravel())
    result=dict(sha=sha(f),static=m['realized_env_sha256_before_rollout'],events=len(pushes),
      applied=sum(p['live_at_push'] for p in m['push_log']),metadata=g,max_candidate_xyz_error=erp,max_candidate_v_error=erv,
      com_residual=residual(com),origin_residual=residual(state[...,:3]),env={})
    for k,e in enumerate(steps):
        o=m['target_summaries'][str(e)]
        x=v['root_dx'][e]
        alive=v['alive_post'][e]
        tt=np.flatnonzero((x>=1.2)&alive)
        hit=float((tt[0]+1)*.02) if len(tt) else None
        assert hit==o['first_dx_1p2_s']
        assert abs(float(x[499]-x[199])-o['forward_4_to_10s_m'])<1e-5
        assert alive[-1]==o['survived_20s']
        if alive[-1]:assert x[-1]==o['final_dx_m']
        tr=m['target_traces'][str(e)]
        assert maxdiff(np.array([r['dx'] for r in tr]),x[:len(tr)])<.00001
        assert maxdiff(v['pre_root_states'][e,1:,0]-v['pre_root_states'][e,0,0],x[:-1])<1e-4 if alive[-1] else True
        result['env'][e]=dict(summary=o,pushes=[r['step']*.02 for r in m['push_log'] if r['env']==e and r['live_at_push']],
            first_push=[r for r in m['push_log'] if r['env']==e][0])
        if name=='orig':
            official=load(refpath.parent/'gate1_v2_1_run3c_traces'/f'stairs_down_r3c_ee_on_100_harsh_seed20261215_ep{e}.json')
            assert official['schedule_sha256']==plan['schedule_sha256']
            result['env'][e]['official_dx_max_diff_m']=maxdiff(x,np.array([s['dx'] for s in official['steps']]))
        if not alive[499]:continue
        # Feet are indexed by target row, force by global env. No inference of solver contact point.
        pos=candidate[k].reshape(10000,2,-1,3)
        speed=vel[k].reshape(10000,2,-1,3)
        near=v['sphere_candidate_terrain_neighbor_z'][k].reshape(10000,2,-1,7,2)
        base_z=near[:,:,:,3,0]
        clear=pos[:,:,:,2]-base_z
        fz=v['foot_xyz'][e].reshape(10000,2,3)[:,:,2]
        stamps=np.arange(10000)
        window=(stamps>=2000)&(stamps<5000)
        single=(fz>100)&(fz[:,::-1]<10)&window[:,None]
        phases=np.where(single)[1]
        side_changes=int((np.diff(phases)!=0).sum())
        stationary={}
        # Estimate the first forward drop using the observed grid transects only.
        cells=v['sphere_candidate_terrain_cell_xy'][k].reshape(10000,2,-1,2)[...,0]
        same_top=np.median(base_z[500:1500])
        initial_x=v['pre_root_states'][e,0,0]
        cut=np.where((near[..., :-1,0]>same_top-.02)&(near[...,1:,0]<same_top-.05)&(near[..., :-1,0]-near[...,1:,0]>.05))
        if len(cut[0]):
            edge_x=(cells[cut[:3]]+cut[-1]-2)*g['horizontal_scale_m']-g['border_size_m']
            edge_x=float(np.median(edge_x))
            head=pos[:,:,:,0].max(2)
            onset=np.flatnonzero((head>edge_x).any(1))
            edge=dict(top_m=float(same_top),first_low_grid_x=edge_x,first_low_grid_dx=float(edge_x-initial_x),
              toe_first_reaches_low_grid_s=float((onset[0]+1)*.002) if len(onset) else None,
              single_support_toe_margin=dist(edge_x-head[single]),min_all_toe_margin=float(edge_x-head[window].max()),
              toe_past_low_grid_frac=float(np.mean(head[single]>=edge_x)),drop_m=dist(near[..., :-1,0][cut]-near[...,1:,0][cut]))
            # First persistent descent: sustained foot load with low contact geometry.
            loadable=(fz>100)&(pos[...,2].min(axis=2)<same_top-.08)
            desc=np.flatnonzero(np.convolve(loadable.any(1).astype(int),np.ones(20,dtype=int),'valid')==20)
            edge['first_lower_40ms_s']=float((desc[0]+1)*.002) if len(desc) else None
            edge['pre_push_toe_x_margin']=float(edge_x-head[steps[e]*10-1].max())
            edge['pre_push_single_foot_fz']=fz[steps[e]*10-10:steps[e]*10].max(axis=0).tolist()
            # End-of-control frames align toe position and pelvis; decompose forward margin.
            toe=head[9::10].max(1)-initial_x
            need=(edge_x-initial_x)-x
            reach=toe-x
            assert np.allclose(need-reach,edge_x-initial_x-toe,atol=.0001)
            first=np.flatnonzero((toe>=edge_x-initial_x)&alive)
            edge['reach_4_10_m']=dist(reach[199:500])
            edge['need_4_10_m']=dist(need[199:500])
            edge['first_cross_tick']=None
            if len(first):
                j=first[0]
                edge['first_cross_tick']={'s':float((j+1)*.02),'toe_minus_pelvis':float(reach[j]),'pelvis_dx':float(x[j]),'need':float(need[j])}
            result['env'][e]['edge']=edge
        
        for side in [0,1]:
            t=np.where(single[:,side])[0]
            if not len(t):continue
            idx=np.argmin(abs(clear[t,side]),axis=-1)
            gaps=clear[t,side,idx]
            horizontal=np.linalg.norm(speed[t,side,idx,:2],axis=-1)
            # Track stance-centre placements, ignoring transients under 40 ms.
            bouts=np.split(t,np.flatnonzero(np.diff(t)>1)+1)
            holds=[]
            foot=state[k].reshape(10000,2,13)
            for run in bouts:
                if len(run)<20:continue
                holds.append([round((run[0]+1)*.002,3),round((run[-1]+1)*.002,3),
                    float(np.median(foot[run,side,0])-v['pre_root_states'][e,0,0]),
                    float(np.median(foot[run,side,1])-v['pre_root_states'][e,0,1]),float(np.median(foot[run,side,2]))])
            stationary[side]=dict(n=len(t),clearance_m=dist(gaps),candidate_speed_m_s=dist(horizontal),bouts=holds,
               speed_5mm=dist(horizontal[abs(gaps)<=.005]),samples_5mm=int((abs(gaps)<=.005).sum()),
               near_edge_frac=float((np.ptp(near[t,side],axis=(-2,-1))>.02).any(1).mean()),
               candidate_height_m=dist(pos[t,side,idx,2]),terrain_height_m=dist(base_z[t,side,idx]))
        seq=v['pre_root_states'][e]
        stable=[]
        for side in [0,1]:
            starts=np.flatnonzero(single[:,side])
            if not len(starts):continue
            for bout in np.split(starts,np.flatnonzero(np.diff(starts)>1)+1):
                if len(bout)<50:continue
                # central 60% of >=100ms bouts; ankle displacement is a proxy only
                start=bout[len(bout)//5];end=bout[-1-len(bout)//5]
                link=state[k].reshape(10000,2,13)
                stable.append(abs(float(link[end,side,0]-link[start,side,0])))
        result['env'][e]['midstance_abs_dx_m']=dist(stable)
        result['env'][e].update(steps_4_to_10=stationary,switches=side_changes,pre_push_dx=float(x[steps[e]-1]),
             nonfoot_peak=float(v['nonfoot_norm'][e,200:500].max()),pelvis_z=dist(seq[200:501,2]),
             dx_100ms=[round(float(y),5) for y in x[4::5]],
             yaw_4_to_10=dist(np.array([r['yaw_rad'] for r in tr[199:500]])))
    return result,m,v
if __name__=='__main__':
    report={}
    base,m0,x0=read('orig',None)
    report['orig']=base
    if not orig_only:
        pairs=load(folder/'comparison.json')['comparisons']
        for e,step in steps.items():
            name='no_y_env'+str(e)
            data,m,x=read(name,e)
            diffs={}
            for k in ['pre_root_states','pre_dof_pos','pre_dof_vel','actions_seq','foot_norm','foot_xyz','nonfoot_norm']:
                stop=step+(1 if k in ('pre_root_states','pre_dof_pos','pre_dof_vel','actions_seq') else 0)
                diffs[k]=maxdiff(x[k][:,:stop],x0[k][:,:stop])
            p=next(p for p in pairs if p['env']==e)
            assert diffs==p['max_abs_prefix_diff_all24']
            obs=np.array_equal(x['pre_actor_input_sha256'][:step+1],x0['pre_actor_input_sha256'][:step+1])
            same=m['realized_env_audit']==m0['realized_env_audit']
            strict=bool(same and obs and not max(diffs.values()))
            assert strict==p['comparable_strict']
            o=base['env'][e]['summary']
            a=data['env'][e]['summary']
            assert o['survived_20s'] and o['final_dx_m']<4.8 and o['first_dx_1p2_s']>=8 and o['forward_4_to_10s_m']<1
            ok=bool(a['survived_20s'] and a['first_dx_1p2_s'] is not None and a['first_dx_1p2_s']<8 and a['forward_4_to_10s_m']>=1)
            assert ok==p['altered_outcome_meets_dx_thresholds']
            assert o==p['original'] and a==p['altered']
            tick=np.flatnonzero(np.any(x['actions_seq'][e]!=x0['actions_seq'][e],axis=1))
            assert (None if not len(tick) else int(tick[0]))==p['first_action_divergence_step_in_target']
            other=11-e
            data['match']=dict(max_abs_diff=diffs,actor_input=obs,audit_equal=same,strict=strict,meets=ok,
                target_foot_xyz_diff=maxdiff(x['foot_xyz'][e,:step],x0['foot_xyz'][e,:step]),
                target_foot_pose_diff=maxdiff(x['foot_state'][e-5,:step],x0['foot_state'][e-5,:step]),
                first_action=p['first_action_divergence_step_in_target'],
                non_target_dx_max_diff=maxdiff(x['root_dx'][other],x0['root_dx'][other]))
            report[name]=data
    print(json.dumps(report,allow_nan=False,indent=2))
