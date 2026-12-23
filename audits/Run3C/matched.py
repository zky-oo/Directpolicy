"""Compare Harsh diagnostic forces for the same episode IDs and timestamps.
Run in scripts via stdin. The reference baseline comes from pre-3B diagnostics.
"""
import json, sys, hashlib
import numpy as np
from pathlib import Path
base=Path('../evals')
old=base/'diag_per_link_contacts_20261217'
ref=json.loads((base/sys.argv[1]).read_text())
current=base/sys.argv[2]
result={}
for direction,t in ref['terrains'].items():
    groups=list(t['checkpoints'])
    feet={}
    masks={}
    nfs={}
    dist={}
    raw={}
    for g in groups:
        f=(old if g=='baseline' else current)/('perlink_'+direction+'_'+g+'.json')
        m=json.loads(f.read_text())
        r=t['checkpoints'][g]['regimes']['harsh']
        assert m['label']==g and m['terrain']==direction and m['seed']==20261215
        assert (m['ckpt_sha256'],m['realized_env_sha256'],m['schedule_sha256'])==(r['checkpoint_sha256'],r['realized_env_sha256'],r['schedule_sha256'])
        assert m['feet_names']==['left_ankle_roll_link','right_ankle_roll_link']
        with np.load(f.with_suffix('.npz')) as v:
            feet[g]=v['foot_norm']
            masks[g]=v['alive_pre'].repeat(10,axis=1)
            nfs[g]=(v['nonfoot_norm']>5).any(2)
            dist[g]=v['root_dx'].repeat(10,axis=1)
        p=float(np.quantile(feet[g][masks[g]],.95))
        assert abs(p-m['diag_f_sub_p95_exact_n'])<.001
        raw[g]=dict(diag=p,formal=r['foot_contact_force_substep_p95_exact_n'],npz_sha256=hashlib.sha256(f.with_suffix('.npz').read_bytes()).hexdigest())
    common=np.logical_and.reduce(list(masks.values()))
    clear=common&~np.logical_or.reduce(list(nfs.values()))
    full=common.all(1)[:,None]&common
    def window(a):
        if not a.any():return None
        out=dict(valid_substeps=int(a.sum()),envs=int(a.any(1).sum()),p95={},above_baseline={},episode_p95={})
        for g in groups:
            out['p95'][g]=float(np.quantile(feet[g][a],.95))
            out['episode_p95'][g]=[float(np.quantile(f[b],.95)) if b.any() else None for f,b in zip(feet[g],a)]
            if g!='baseline':
                out['above_baseline'][g]=sum(x>y for x,y in zip(out['episode_p95'][g],out['episode_p95']['baseline']) if x is not None)
        return out
    assert groups[0]=='baseline'
    result[direction]=dict(raw=raw,common=window(common),no_other_gt5=window(clear),full=window(full),
        first_10s=window(common&(np.arange(10000)<5000)),last_10s=window(common&(np.arange(10000)>=5000)))
    th=result[direction]['common']['p95']['baseline']
    result[direction]['bands']={}
    for name,lo,hi in [('start',-np.inf,1.2),('stairs',1.2,3.5),('edge',3.5,4.5),('exit',4.5,np.inf),('late_exit',5,np.inf)]:
        masks_g={g:common&(dist[g]>=lo)&(dist[g]<hi) for g in groups}
        matched=window(np.logical_and.reduce(list(masks_g.values())))
        contribution={g:float(np.sum(feet[g][masks_g[g]]>th)*100/(2*common.sum())) for g in groups}
        result[direction]['bands'][name]=dict(matched=matched,contribution_pp=contribution)
    for g in groups:
        total=sum(result[direction]['bands'][key]['contribution_pp'][g] for key in ['start','stairs','edge','exit'])
        assert abs(total-100*(feet[g][common]>th).mean())<1e-8
print(json.dumps(result,indent=2,allow_nan=False))
