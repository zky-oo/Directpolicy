"""Independent verification of case 22 using the two frozen worker outputs."""
from pathlib import Path
import json,hashlib
import numpy as np
import eval_teacher_dr_stress as ev
root=Path('../evals')
new=root/'diag_run3e_20261218'
def read(path):return json.loads(path.read_text())
def sha(path):return hashlib.sha256(path.read_bytes()).hexdigest()
ref=root/'gate1_v2_1_run3d_dev20261215.json'
assert sha(ref)=='c54ac996e457d9de71c3013b9c30c06358717b3b88584b5df8a0ef50a80dc2bb'
gate=read(ref)['terrains']['stairs_up']['checkpoints']['r3d_100']['regimes']['harsh']
trace=read(root/'gate1_v2_1_run3d_traces/stairs_up_r3d_100_harsh_seed20261215_ep22.json')
schedule=ev.build_regime_schedule('harsh',24,20.,20261215)
assert schedule['schedule_sha256']==trace['schedule_sha256']==gate['schedule_sha256']
assert gate['checkpoint_sha256']==sha(Path(gate['checkpoint_path']))
events=[e for e in schedule['pushes'] if e['env']==22]
start,stop=[e['step'] for e in events[:2]]
assert (start,stop)==(132,389)
def stats(mask):
    edges=np.flatnonzero(np.diff(np.r_[False,mask,False].astype(int)))
    return dict(n=int(mask.sum()),longest_ms=int(2*max(edges[1::2]-edges[::2],default=0)))
def compare(u,v):
    assert u.shape==v.shape
    dif=np.abs(u.astype(float)-v.astype(float))
    assert np.isfinite(dif).all()
    return dict(same=bool(np.array_equal(u,v)),max=float(dif.max()),changed=int(np.count_nonzero(dif)))
def pd_verify(pd,c,limits):
    js=c['lower_dof_sim_indices']
    def field(name):return pd[:,:,c['fields'].index(name)]
    def control(name):return np.array(c[name],dtype='f4').reshape(-1)[js]
    assert c['lower_dof_names'][3]=='left_knee_joint' and c['delay_500hz_ticks'][22]==15
    np.testing.assert_array_equal(field('fifo_input')[:-15],field('fifo_output')[15:])
    np.testing.assert_array_equal(field('actor_clipped'),field('fifo_input'))
    target=control('default_dof_pos_rad')+control('action_scale_rad')*field('fifo_output')
    np.testing.assert_array_equal(target,field('target_rad'))
    p=schedule['kp_scale'][22,js]*control('p_gain')*(target-field('q_before_rad'))
    d=-schedule['kd_scale'][22,js]*control('d_gain')*field('dq_before_rad_s')
    u=np.random.default_rng([20261215,909,22]).uniform(-1,1,(10000,29)).astype('f4')
    rfi=u[:,js]*np.float32(.08)*limits
    for name,vals in [('p_term_nm',p),('d_term_nm',d),('rfi_nm',rfi),('submitted_nm',np.clip(p+d+rfi,-limits,limits))]:
        np.testing.assert_allclose(field(name),vals,atol=.0001,rtol=1e-5)
    return field
import copy,sys
def check(name):
    meta=read(new/(name+'.json'))
    z=dict(np.load(new/(name+'.npz')))
    q=meta['replay_official_metrics']
    for k in ['realized_env_sha256','checkpoint_sha256']:assert q[k]==gate[k]
    sched=copy.deepcopy(schedule)
    if name=='up_zero':
        next(e for e in sched['pushes'] if e['env']==22 and e['step']==132)['delta_v']=[0.,0.,0.]
    assert q['schedule_sha256']==ev.compute_schedule_sha256(sched)
    checks=meta['push_verification']['per_scheduled_event_check']
    n=int(z['valid_control'][22].sum())
    assert all(e['matched'] for e in checks if e['step']<n)
    assert n>=stop
    m=meta['observer']
    c=m['controller_snapshot']
    limits=np.array(m['torque_limits_lower_nm'],dtype='f4')
    pd=z['pd_22_samples']
    f=pd_verify(pd,c,limits)
    dq=f('dq_before_rad_s')[:,3]
    np.testing.assert_array_equal(dq,z['left_knee_dq_22'])
    foot=np.linalg.norm(z['foot_fxyz_22'],axis=2)
    np.testing.assert_allclose(foot,z['foot_fnorm_500hz'][22],atol=.001,rtol=1e-6)
    nf=np.linalg.norm(z['nonfoot_fxyz_22'],axis=2)
    sat=np.abs(f('submitted_nm'))>=np.float32(.95)*limits
    root=z['root_world_control'][22]
    base=z['initial_root_state'][22]
    if name=='up_orig':
        assert n==len(trace['steps'])==1000
        checks_trace={}
        for k,col in [('xyz',[[round(float(x),4) for x in v] for v in root[:,:3]]),('knee_L_dq_max_substep',[round(float(x),3) for x in abs(dq).reshape(-1,10).max(1)]),('tau_sat_hits_in_step',sat.reshape(1000,-1).sum(1))]:
            v=np.array([[s[x] for x in k] if k=='xyz' else s[k] for s in trace['steps']])
            w=np.array(col)
            diff=np.flatnonzero((v!=w).reshape(1000,-1).any(1))
            checks_trace[k]=dict(**compare(v,w),first=diff[:3],reference=v.max(),replay=w.max())
        checks_trace['point_compare']=[[i,trace['steps'][i]['dx'],z['root_dx_m'][22,i],trace['steps'][i]['dy'],root[i,1]-base[1]] for i in [131,232,281,341,388,999]]
    else:checks_trace=None
    def window(a,b):
        b=min(b,n)
        if b<=a:return None
        sl=slice(a*10,b*10)
        j=int(a*10+abs(dq[sl]).argmax())
        r=root[a:b]
        d=r[:,:2]-(root[a-1] if a else base)[:2]
        return dict(peak_t=j/500,peak=dq[j],hits=stats(abs(dq[sl])>=16),sat=int(sat[sl].sum()),
                    x_range=[d[:,0].min(),d[:,0].max()],end_xy=d[-1],lateral=abs(d[:,1]).max(),
                    vx_range=[r[:,7].min(),r[:,7].max()],left_unloaded=(foot[sl,0]<1).mean(),
                    foot_at_peak=foot[j],nf_max=nf[sl].max(),nf_contacts={k:float(v) for k,v in zip(m['nonfoot_names'],nf[sl].max(0)) if v>1})
    peak=int(start*10+abs(dq[start*10:stop*10]).argmax())
    def row(i):
        return [i/500,*pd[i,3,[4,5,6,7,8,9,12]],*foot[i],nf[i].max()]
    onset=np.flatnonzero(abs(dq[start*10:stop*10])>=16)+start*10
    j=int(onset[0]) if len(onset) else peak
    out=dict(formal=checks_trace,sha=sha(new/(name+'.npz')),n=n,pushes=[e['observed_events'][0]['observed_delta_v_m_s'] for e in checks if e['matched']],
             pre=window(0,start),first2=window(start,start+100),between=window(start,stop),full=window(0,n),event=window(330,355),
             columns='t target q dq P D RFI submitted L R nonfootMax',
             samples=[row(i) for i in sorted(set(range(j-40,j+6,5))|set(range(peak-5,peak+6)))],
             event_knee_sat=int(sat[3300:3550,3].sum()),peak_drive=abs(f('submitted_nm')[3370:3441,3]).max(),
             event_nf={i/500:{k:v for k,v in zip(m['nonfoot_names'],nf[i]) if v>10} for i in range(3360,3430) if nf[i].max()>10},
             dq_threshold_times=[i/500 for i in onset],event_history=[row(i) for i in range(3270,3550)],limit=limits[3],
             joint_hits=sat[:n*10].sum(0),joints=c['lower_dof_names'])
    return z,out
a,x=check('up_orig')
report={'orig':x}
if len(sys.argv)==1:
    b,y=check('up_zero')
    report['zero']=y
    report['prefix']={k:compare(a[k],b[k]) for k in a if k.startswith(('initial','prefix','pre_intervention','intervention_step'))}
    for k in ['root_world_control','foot_fnorm_500hz','pd_22_samples','foot_fxyz_22','nonfoot_fxyz_22']:
        cut=(np.s_[:,:132] if k.startswith('root') else np.s_[:,:1320] if k.startswith('foot_fnorm') else np.s_[:1320])
        report['prefix'][k]=compare(a[k][cut],b[k][cut])
    dr=abs(a['root_world_control']-b['root_world_control'])
    dist=np.linalg.norm(dr[:,:,:3],axis=2)
    report['control_drift']={str(i):dict(first_different=int(np.argmax(dr[i].max(1)>0)) if dr[i].max()>0 else None,
            first_cm=int(np.argmax(dist[i]>.01)) if dist[i].max()>.01 else None,
            first2_max_m=dist[i,132:232].max(),between_max_m=dist[i,132:389].max(),full_max_m=dist[i].max()) for i in range(24)}
    report['foot_prefix_22']=compare(a['foot_fnorm_500hz'][22,:1320],b['foot_fnorm_500hz'][22,:1320])
    rest=np.arange(24)!=22
    report['controls']={k:compare(a[k][rest],b[k][rest]) for k in ['root_world_control','foot_fnorm_500hz','valid_control']}
print(json.dumps(report,default=lambda v:v.tolist(),allow_nan=False))
