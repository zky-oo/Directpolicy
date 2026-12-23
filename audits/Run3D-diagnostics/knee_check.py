"""Read-only CPU reanalysis. Run in sim2real_dr_20261215/scripts. No parameter for both directions. Extends audit_rfi.py with a separate torque reconstruction."""
import hashlib, json, sys
from pathlib import Path
import numpy as np
import eval_teacher_dr_stress as ev
def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()
def canon(d):
    return hashlib.sha256(json.dumps(d,sort_keys=True,separators=(',',':')).encode()).hexdigest()
def q(x,p=.95):
    return float(np.quantile(x,p)) if len(x) else None
assert sha('eval_teacher_dr_stress.py')=='0e2b5c8a046d5511916d14a2b28271e25569c566564951ca34bcfe3e075c0a2f'
ref=Path('../evals/gate1_v2_1_run3c_dev20261215.json')
assert sha(ref)=='6a6f98f6b0ec465ee252c0a0339d66a541a50b3490ca39b89c37518c2432bf3a'
doc=json.loads(ref.read_text())
folder=Path('../evals/diag_run3c_followup_20261217/rfi')
new=Path('../evals/diag_run3d_20261217/knee_rfi')
schedule=ev.build_regime_schedule('harsh',24,20.,20261215)
rfi=np.stack([np.random.default_rng([20261215,909,i]).uniform(-1.,1.,size=(10000,29)).astype(np.float32) for i in range(24)])
noisehash=hashlib.sha256(rfi.transpose(1,0,2).tobytes()).hexdigest()
labels=('baseline','r3c_ee_on_100')
files={}
for path in sorted(folder.glob('*.json'))+sorted(new.glob('*.json')):
    if not path.with_suffix('.npz').is_file():continue
    m=json.loads(path.read_text())
    if 'rfi_override_zero' not in m:continue
    key=(m['terrain'],m['label'],'knee' if m.get('rfi_knee_only_zero') else 'off' if m['rfi_override_zero'] else 'full')
    assert key not in files,key
    files[key]=path
def read(key):
    terrain,label,mode=key
    off=mode=="off"
    f=files[key]
    m=json.loads(f.read_text())
    ref=doc['terrains'][terrain]['checkpoints'][label]['regimes']['harsh']
    assert m['seed']==20261215 and m['regime']=='harsh' and m['diagnostic_only_not_for_gate1_acceptance']
    assert m['ckpt_sha256']==ref['checkpoint_sha256']==sha(m['ckpt_path'])
    assert m['schedule_sha256']==ref['schedule_sha256']==schedule['schedule_sha256']
    pre,post=m['realized_env_audit_pre'],m['realized_env_audit_post']
    assert pre==ref['realized_env_audit'] and canon(pre)==m['realized_env_sha256_pre_override']==ref['realized_env_sha256']
    assert pre['rfi_enabled_realized'] and pre['rfi_lim_realized']==.08
    if mode=="knee":
        scale=np.ones((24,29),np.float32)
        scale[:,[3,9]]=0
        assert post==dict(pre,rfi_joint_masked_dof_names=['left_knee_joint','right_knee_joint'],rfi_lim_scale_sha256=hashlib.sha256(scale.tobytes()).hexdigest())
    else:
        assert post==(dict(pre,rfi_enabled_realized=False,rfi_lim_realized=0.) if off else pre)
    assert canon(post)==m['realized_env_sha256_post_override']==m['realized_env_sha256']
    a=m['rfi_audit_summary']
    assert a['warmup_substep_calls']==10 and a['substep_calls_total']==10010
    assert a['order_errors']==a['warmup_rfi_enabled_violations']==0 and a['obs_noise_regular_calls']==8016
    assert a['applied_substeps']==(0 if off else 10000)
    assert pre['rfi_noise_sha256']==noisehash==ref['rfi_applied_audit']['applied_slice_sha256']
    assert m['reference_eval_json_sha256']=='6a6f98f6b0ec465ee252c0a0339d66a541a50b3490ca39b89c37518c2432bf3a'
    assert m['knee_q_joint_names']==['left_knee_joint','right_knee_joint']
    assert m['scheduled_rfi_noise_sha256']==a['expected_rfi_noise_sha256']==noisehash
    assert a['applied_slice_sha256']==(hashlib.sha256(b'').hexdigest() if off else noisehash)
    assert not m['ee_forces_enabled'] and m['ext_force_abs_max']==0
    for field in ['applied_delta_abs_max','applied_delta_abs_sum']:
        assert (a[field]==0 if off else a[field]>0)
    assert [m['body_names'][i] for i in m['feet_indices']]==['left_ankle_roll_link','right_ankle_roll_link']
    npz=f.with_suffix('.npz')
    with np.load(npz,allow_pickle=False) as vals:v=dict(vals)
    masked_sha=None
    if mode=="knee":
        cfg=ev.validate_checkpoint_cpu(Path(m['ckpt_path']))[0]['experiment_config']['robot']
        assert [cfg['dof_names'][i] for i in (3,9)]==m['knee_q_joint_names']
        torque=rfi.transpose(1,0,2)*np.float32(.08)*np.asarray(cfg['dof_effort_limit_list'],dtype=np.float32)
        expected=torque*scale
        masked_sha=hashlib.sha256(expected.tobytes()).hexdigest()
        summary=m['rfi_per_substep_joint_audit_summary']
        assert masked_sha==summary['actual_unclipped_injection_sha256']
        assert summary['applied_draw_sha256']==noisehash
        z=v['rfi_per_substep_joint_audit']
        assert z.shape==(10000,9,29) and (z>=0).all() and not z[:,5:].any()
        for i,u in enumerate((torque,expected)):
            assert np.allclose(z[:,i],np.abs(u).sum(axis=1,dtype='f8'),rtol=1e-6)
        assert not z[:,3,[3,9]].any() and not z[:,4,scale[0]>0].any()
        assert (z[:,4,[3,9]].sum(axis=0)>0).all()
        del torque,expected
    assert not v['ext_force_xyz'].any()
    assert v['alive_pre'][:,0].all() and np.array_equal(v['alive_pre'][:,1:],v['alive_post'][:,:-1])
    assert not (v['alive_post']&~v['alive_pre']).any()
    applied=np.zeros((24,1000),bool)
    dv=np.zeros((24,1000,3),np.float32)
    for push in schedule['pushes']:
        i,s=push['env'],push['step']
        if v['alive_pre'][i,s]:
            applied[i,s]=True
            dv[i,s]=push['delta_v']
    assert np.array_equal(applied,v['push_applied']) and np.array_equal(dv,v['push_dv'])
    mass=v['true_total_mass'].astype(float)
    assert np.allclose(mass,v['true_body_masses'].sum(1))
    foot=v['foot_contact_xyz'].reshape(24,10000,2,3).astype(float)
    total=v['all_body_contact_xyz'].reshape(24,10000,3).astype(float)
    extra=v['non_foot_contact_xyz'].reshape(24,10000,3).astype(float)
    assert np.allclose(total,foot.sum(2)+extra,atol=.002)
    norm=np.linalg.norm(foot,axis=-1)
    p=v['total_p_xyz'].reshape(24,10000,3).astype(float)
    implied=np.diff(p[:,:,2],axis=1,prepend=v['init_p_xyz'][:,None,2])/.002+mass[:,None]*9.81
    active=v['alive_pre'].repeat(10,axis=1)
    valid=(v['alive_post']&~applied).repeat(10,axis=1)
    valid[:,:10]=False
    assert np.all(np.isfinite(implied[valid])) and np.all(np.isfinite(norm[active]))
    actual=q(norm[active])
    assert abs(actual-m['diag_f_sub_p95_exact_n'])<.001
    assert m['ref_f_sub_p95_exact_n']==ref['foot_contact_force_substep_p95_exact_n']
    if mode=='full':assert abs(actual-m['ref_f_sub_p95_exact_n'])<=1
    rec=dict(path=str(f),masked_sha=masked_sha,raw_sha=sha(npz),checkpoint=m['ckpt_sha256'],pre=canon(pre),post=canon(post),
             p95=actual,ref=m['ref_f_sub_p95_exact_n'],survived=int(v['alive_post'][:,-1].sum()),applied=int(applied.sum()),audit=a,
             vert_median_abs_error=q(abs(implied[valid]-total[:,:,2][valid]),.5))
    return dict(v=v,norm=norm,force=foot,extra=extra,active=active,valid=valid,pz=implied,vel=p[:,:,0]/mass[:,None],
                dx=v['root_dx'].repeat(10,axis=1),rec=rec)
def calc(vals):
    x,y,a,b,c,d=vals
    return dict(values=vals,gap_on=y-x,gap_knee_zero=b-a,gap_off=d-c,interaction=(y-x)-(b-a),residual=(b-a)-(d-c))
def pooled(group,mask,loo=False):
    assert mask.any()
    out=dict(envs=int(mask.any(1).sum()),substeps=int(mask.sum()),**calc([q(d['norm'][mask]) for d in group]))
    if loo:
        rr=[]; ee=[]
        for i in np.flatnonzero(mask.any(1)):
            ids=mask.copy();ids[i]=False
            rr.append(calc([q(d['norm'][ids]) for d in group])['interaction'])
            ee.append(dict(env=int(i),n=int(mask[i].sum()),**calc([q(d['norm'][i,mask[i]]) for d in group])))
        out.update(leave_one_out_range=[min(rr),max(rr)],episodes=ee)
    return out

def support(d):
    # Select on the PRECEDING completed 20 ms only. Do not select on the response.
    x=d['norm']
    ok=(np.linalg.norm(d['extra'],axis=-1)<1)&(np.max(np.abs(d['force'][...,:2]),axis=(2,3))<1)&d['valid']
    flag=(x>100)&(x[:,:,::-1]<10)&ok[:,:,None]
    c=np.pad(np.cumsum(~flag,axis=1),((0,0),(1,0),(0,0)))
    valid=(c[:,10:-2]==c[:,:-12])
    eligible=(~d['v']['push_applied']).repeat(10,axis=1)
    e,t,s=np.where(valid & eligible[:,10:-1,None])
    t+=10
    assert np.all(d['active'][e,t])
    assert np.all(flag[e,t-1,s]) and np.all(flag[e,t-10,s])
    ang=d['v']['knee_q_rad'].reshape(24,10000,2)
    assert np.isfinite(ang[e,t-1,s]).all()
    return dict(e=e,t=t,s=s,y=d['pz'][e,t],f=x[e,t,s],u=rfi[e,t,s*6+3].astype(float),future=rfi[e,t+1,s*6+3].astype(float),
                angle=ang[e,t-1,s],vx=d['vel'][e,t-1],dx=d['v']['root_dx'][e,t//10-1])
def slope(x,y,w):
    xm=np.average(x,weights=w); ym=np.average(y,weights=w)
    return float(np.sum(w*(x-xm)*(y-ym))/np.sum(w*(x-xm)**2))
def stats(d,w):
    ix=w>0
    def quantiles(x):
        j=np.argsort(x)
        return np.interp([.05,.5,.95],(np.cumsum(w[j])-w[j]*.5)/w.sum(),x[j]).tolist()
    def est(name):return slope(d[name],d['y'],w)
    return dict(n=int(ix.sum()),envs=len(np.unique(d['e'][ix])),equivalent_n=float(w.sum()),knee_gain=est('u'),
                future_gain=est('future'),foot_gain=slope(d['u'],d['f'],w),contact_N=quantiles(d['f']),
                whole_body_N=quantiles(d['y']),speed=quantiles(d['vx']),angle=quantiles(d['angle']))
def match_support(group,width=.1,angle=True):
    keys=[]
    for v in group:
        ix=v['dx']>=4.5
        speed=np.floor(v['vx']/width).astype(int)
        qbin=np.floor(v['angle']/width).astype(int) if angle else np.zeros(len(ix),int)
        keys.append(np.stack([v['s'][ix],speed[ix],qbin[ix]],axis=1))
    coords,inv=np.unique(np.concatenate(keys),axis=0,return_inverse=True)
    ids=np.split(inv.reshape(-1),np.cumsum([len(v) for v in keys])[:-1])
    populations=np.array([np.bincount(k,minlength=len(coords)) for k in ids])
    overlap=populations.min(0)
    overlap[overlap<30]=0
    if not overlap.sum():return None
    rows=[]
    for g,k,n in zip(group,ids,populations):
        weights=np.zeros(len(g['dx']))
        weights[g['dx']>=4.5]=overlap[k]/n[k]
        rows.append(stats(g,weights))
    return dict(cells=int((overlap>0).sum()),rows=rows)
def mechanism(d):
    # Multivariate response of whole-body vertical momentum to 29 independently drawn inputs.
    sel=d['dx']>=4.5
    i,t,s=d['e'][sel],d['t'][sel],d['s'][sel]
    X=rfi[i,t].astype(float)
    X[s==1,:12]=np.roll(X[s==1,:12],6,axis=1)
    X-=X.mean(0)
    y=d['y'][sel]; y=y-y.mean()
    coef=np.linalg.lstsq(X,y,rcond=None)[0]
    return dict(support_first_coef=coef.tolist(),r2=float(1-np.var(y-X@coef)/np.var(y)),
                max_idx=int(np.abs(coef).argmax()),knee_share_linear=float(coef[3]**2/np.dot(coef,coef)))
def analyze(terrain):
    keys=[(terrain,l,o) for o in ('full','knee','off') for l in labels]
    group=[read(k) for k in keys]
    common=np.logical_and.reduce([d['active'] for d in group])
    good=np.logical_and.reduce([d['valid'] for d in group])
    for d in group:
        for k in ['true_body_masses','true_body_coms','levels','vx_cmd','delay_ms']:
            assert np.array_equal(group[0]['v'][k],d['v'][k])
    def band(lo,hi):
        return np.logical_and.reduce([(d['dx']>=lo)&(d['dx']<hi) for d in group])
    exit_mask=band(4.5,np.inf)
    clean=good&exit_mask
    no_extra=clean&np.logical_and.reduce([np.linalg.norm(d['extra'],axis=-1)<1 for d in group])
    support_set=[support(d) for d in group]
    ticks=clean.reshape(24,1000,10).all(-1)
    assert np.any(ticks)
    # Compare averaging scales on identical complete ticks for all six arms.
    curves={}
    for n in [1,2,5,10]:
        curves[str(n*2)]=calc([q(d['norm'].reshape(24,1000,10,2)[ticks].reshape(-1,n,2).mean(1)) for d in group])
    # Matched controls within each policy use the same side, velocity and angle bins.
    within=[match_support([support_set[i],support_set[i+2]]) for i in range(2)]
    assert group[0]['rec']['audit']['applied_delta_abs_sum']==group[1]['rec']['audit']['applied_delta_abs_sum']
    for j in [0,2,4]:
        assert group[j]['rec']['audit']['applied_delta_abs_sum']==group[j+1]['rec']['audit']['applied_delta_abs_sum']
    approach={}
    if terrain=='stairs_down':
        for e,t in [(5,184),(6,177)]:
            approach[e]=[]
            for d in group:
                v=d['v']; x=v['root_dx'][e]; mask=v['alive_post'][e]
                assert np.flatnonzero(v['push_applied'][e])[0]==t
                reach=np.flatnonzero((x>=1.2)&mask)
                approach[e].append(dict(dx_1s_before=float(x[t-1]-x[t-51]),dx_half_s_before=float(x[t-1]-x[t-26]),dx4_10=float(x[499]-x[199]) if mask[499] else None,
                    first_1_2=float((reach[0]+1)*.02) if len(reach) else None,survived=bool(mask[-1]),valid_ticks=int(mask.sum()),
                    dx_pre_push=float(x[t-1]),dx_end=float(x[-1]) if mask[-1] else None))
    return dict(order=keys,approach=approach,window_ms=curves,within=within,metadata=[d['rec'] for d in group],
        all=pooled(group,common,True),exit=pooled(group,common&exit_mask,True),late=pooled(group,common&band(5,np.inf)),
        stairs=pooled(group,common&band(1.2,3.5)),no_push=pooled(group,clean),no_net_extra=pooled(group,no_extra),
        vertical=calc([q(d['force'][clean,:,2]) for d in group]),whole_body=calc([q(d['pz'][clean]) for d in group]),
        tick_avg=calc([q(d['norm'].reshape(24,1000,10,2)[ticks].mean(1)) for d in group]),
        tick_count=int(ticks.sum()),support_unmatched=[stats(d,(d['dx']>=4.5).astype(float)) for d in support_set],
        side_speed=match_support(support_set,angle=False),side_speed_angle=match_support(support_set),
        fine=match_support(support_set,.05),broad=match_support(support_set,.2),linear=[mechanism(d) for d in support_set])
if __name__=='__main__':
    with np.load(folder/'scheduled_rfi_draws.npz') as z:
        assert np.array_equal(z['rfi_noise'].reshape(10000,24,29),rfi.transpose(1,0,2))
    if '--one' in sys.argv:
        print(json.dumps([read(k)['rec'] for k in files if k[2]=='knee'],allow_nan=False))
    else:
        dirs=['stairs_down'] if '--down' in sys.argv else ['stairs_down','stairs_up']
        print(json.dumps({k:analyze(k) for k in dirs},indent=2,allow_nan=False))
