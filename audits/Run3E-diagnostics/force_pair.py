"""Paired CPU comparison. Use inside sim2real_dr_20261215/scripts, no GPU."""
from pathlib import Path
import hashlib,json,sys
import numpy as np
import eval_teacher_dr_stress as ev
def load(p):return json.loads(p.read_text())
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
root=Path('../evals')
old=root/'diag_run3c_followup_20261217/rfi'
new=root/'diag_run3e_20261218'
ref=root/'gate1_v2_1_run3d_dev20261215.json'
assert sha(ref)=='c54ac996e457d9de71c3013b9c30c06358717b3b88584b5df8a0ef50a80dc2bb'
assert sha(Path('eval_teacher_dr_stress.py'))=='0e2b5c8a046d5511916d14a2b28271e25569c566564951ca34bcfe3e075c0a2f'
def summary(z):
    z=z.astype('f8')
    assert z.ndim==3 and z.shape[1:]==(10,2)
    old=.05*np.maximum(z-320,0).mean()
    extra=2.8*np.clip((z-400)/70,0,1).mean()
    low=.05*np.clip(z-320,0,80).mean()
    mid=.05*np.clip(z-400,0,70).mean()
    high=.05*np.maximum(z-470,0).mean()
    assert np.isclose(old,low+mid+high) and np.isclose(mid*.8,extra)
    return dict(old_low=low,old_mid=mid,old_high=high,P95=np.quantile(z,.95),P95_20ms=np.quantile(z.mean(1),.95),old=old,extra=extra,total=old+extra,
                above600=(z>=600).mean(),above1000=(z>=1000).mean(),above470=(z>=470).mean(),above435=(z>=435).mean(),below400=(z<400).mean(),ticks=len(z))
def paired(a,b,mask,loo):
    def calc(m):
        u,v=[summary(x[m]) for x in [a,b]]
        return dict(base=u,model=v,delta={k:v[k]-u[k] for k in u})
    d=calc(mask)
    ids=np.nonzero(mask.any(1))[0]
    d.update(envs=ids.tolist())
    if loo:
        d['leave_out']={int(i):calc(mask&(np.arange(24)[:,None]!=i))['delta'] for i in ids}
        d['per_env']={int(i):calc(mask&(np.arange(24)[:,None]==i))['delta'] for i in ids}
    return d
def run(direction):
    doc=load(ref)['terrains'][direction]['checkpoints']
    b=doc['baseline']['regimes']['harsh']
    r=doc['r3d_100']['regimes']['harsh']
    key=direction+'_baseline_original'
    meta=load(old/(key+'.json'))
    assert meta['ckpt_sha256']==b['checkpoint_sha256']
    assert meta['realized_env_sha256_pre_override']==b['realized_env_sha256']==r['realized_env_sha256']
    assert meta['schedule_sha256']==b['schedule_sha256']==r['schedule_sha256']
    with np.load(old/(key+'.npz')) as z:
        bf=np.linalg.norm(z['foot_contact_xyz'].astype(float),axis=-1)
        bx=z['root_dx']
        bv=z['alive_pre']
    mf,mx,mv=read_new(direction,r)
    assert mf.shape==bf.shape==(24,1000,10,2)
    assert np.isfinite(mf[mv]).all() and (mf[mv]>=0).all()
    common=bv&mv
    late=np.arange(1000)[None,:]>=500
    exits=common&(bx>=4.5)&(mx>=4.5)
    windows=dict(common=common,exit=exits,stairs=common&(bx>=1.2)&(mx>=1.2)&(bx<3.5)&(mx<3.5),
                 first10=common&~late,last10=common&late,approach=common&(bx<1.2)&(mx<1.2))
    return dict(baseline_raw_sha=sha(old/(key+'.npz')),reference=[q['foot_contact_force_substep_p95_exact_n'] for q in [b,r]],
                unpaired=[summary(bf[bv]),summary(mf[mv])],exit_late=int((exits&late).sum()),model_exit=int((mv&(mx>=4.5)).sum()),
                model_ticks=int(mv.sum()),**{k:paired(bf,mf,m,k in ('common','exit')) for k,m in windows.items()})
def read_new(direction,r):
    key='up_orig' if direction=='stairs_up' else 'down_orig'
    m=load(new/(key+'.json'))
    q=m['replay_official_metrics']
    for k in ['checkpoint_sha256','realized_env_sha256','schedule_sha256']:
        assert q[k]==r[k]
    with np.load(new/(key+'.npz')) as z:
        f=z['foot_fnorm_500hz'].reshape(24,1000,10,2)
        x=z['root_dx_m']
        v=z['valid_control']
    assert abs(summary(f[v])['P95']-q['foot_contact_force_substep_p95_exact_n'])<.001
    return f,x,v
results={}
for d in sys.argv[1:] or ['stairs_up','stairs_down']:
    out=run(d)
    key='up_orig' if d=='stairs_up' else 'down_orig'
    out['sha']=sha(new/(key+'.npz'))
    out['comparison']=load(new/(key+'.json'))['formal_comparison']
    results[d]=out
print(json.dumps(results,allow_nan=False,indent=1))
