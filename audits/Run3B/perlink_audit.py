"""Recompute AGY diagnostic results. Run from scripts via stdin. Read-only."""
import sys
import json
import hashlib
from pathlib import Path
import numpy as np

def read_json(path):
    return json.loads(Path(path).read_text())

def check(meta_path, reference):
    m=read_json(meta_path)
    key=m['terrain']
    assert m['regime']=='harsh' and m['seed']==20261215
    assert m['diagnostic_only_not_for_gate1_acceptance'] is True
    assert m['rfi_audit_summary']['warmup_rfi_enabled_violations']==0
    path=Path(m['ckpt_path'])
    assert hashlib.sha256(path.read_bytes()).hexdigest()==m['ckpt_sha256']
    lookup=reference['terrains'][key]['checkpoints']
    ref=lookup[m['label']]['regimes']['harsh']
    assert m['ckpt_sha256']==ref['checkpoint_sha256']
    assert m['realized_env_sha256']==ref['realized_env_sha256']
    assert m['schedule_sha256']==ref['schedule_sha256']
    r=m['rfi_audit_summary']
    assert (r['applied_substeps'],r['obs_noise_regular_calls'],r['order_errors'])==(10000,8016,0)
    assert sorted(m['feet_names'])==['left_ankle_roll_link','right_ankle_roll_link']
    assert set(m['nonfoot_indices'])==set(range(32))-set(m['feet_indices'])
    assert len(set(m['nonfoot_names']))==30
    with np.load(meta_path.with_suffix('.npz')) as a:
        v=dict(a)
    mask=v['alive_pre']
    assert np.array_equal(mask[:,1:],v['alive_post'][:,:-1])
    assert np.all(np.diff(mask.astype(int),axis=1)<=0)
    assert not (v['alive_post']&v['reset_occurred']).any()
    foot=v['foot_norm'].reshape(24,1000,10,2)
    observed=float(np.quantile(foot[mask],.95))
    assert abs(observed-m['diag_f_sub_p95_exact_n'])<.001
    weight=np.array([1 if name.endswith(('_knee_link','_ankle_pitch_link')) else 2 for name in m['nonfoot_names']])
    assert (weight==1).sum()==4
    count=0
    result=[]
    for i in range(24):
        n=10*int(mask[i].sum())
        z=v['agg_nonfoot_fz'][i].reshape(-1)[:n].astype(float)
        raw=v['nonfoot_norm'][i].reshape(-1,30)[:n].astype(float)
        assert np.all(np.isfinite(raw)) and np.all(raw>=0)
        step_j=.002*(np.maximum(raw-5,0)@weight).reshape(-1,10).sum(1)
        hypothetical=.06*np.tanh(step_j/12)
        row=m['episodes'][i]
        assert n==row['valid_substeps']
        w=np.ones(10)*.002
        norm_j=np.convolve(raw.sum(1),w,'valid')
        z_j=np.convolve(z,w,'valid')
        start=int(norm_j.argmax())
        k=int(z.argmax())
        kz=int(z_j.argmax())
        assert np.all(np.abs(z)<=raw.sum(1)+.01)
        assert np.allclose(z_j[kz],z[kz:kz+10].sum()*.002)
        instantaneous={m['nonfoot_names'][b]:float(raw[k,b]) for b in range(30) if raw[k,b]>.01}
        peak=dict(k=k,total_fz_N=float(z[k]),norms_N=instantaneous,foot_N=foot[i].reshape(-1,2)[k].tolist())
        tick_j=raw.sum(1).reshape(-1,10).sum(1)*.002
        assert max(tick_j)<=max(norm_j)+1e-6
        per_link=.002*raw[start:start+10].sum(axis=0)
        assert np.isclose(per_link.sum(),norm_j.max(),atol=1e-6)
        for val,field in ((norm_j.max(),'unweighted_norm'),(z_j.max(),'agg_nonfoot_fz')):
            assert abs(val-row[field]['max_20ms_Ns'])<.000051
        count+=int(norm_j.max()>10)
        links={m['nonfoot_names'][j]:round(float(per_link[j]),5) for j in np.argsort(-per_link) if per_link[j]>.0001}
        result.append(dict(id=i,alive=bool(v['alive_post'][i,-1]),max_J_Ns=float(norm_j.max()),max_Fz_J_Ns=float(z_j.max()),
                           ticks=n//10,nf_ticks=int((step_j>0).sum()),
                           hypothetical_cost=float(hypothetical.sum()),peak_step_cost=float(hypothetical.max()),
                           start_s=start*.002,peak_z=peak,aligned_J_Ns=float(max(tick_j)),peak_window_z_Ns=float(z_j[start]),contribution_Ns=links,peak_sum_N=float(raw.sum(1).max())))
    assert abs(observed-ref['foot_contact_force_substep_p95_exact_n'])<=1.0
    assert count==m['summary']['unweighted_no_deadband_norm']['over_10Ns_envs']
    worst=max(result,key=lambda y:y['max_J_Ns'])
    ticks=sum(rr['ticks'] for rr in result)
    share=sum(rr['nf_ticks'] for rr in result)/ticks
    cost=sum(rr['hypothetical_cost'] for rr in result)/ticks
    return dict(nf_tick_fraction=share,hypothetical_cost_per_tick=cost,label=m['label'],terrain=key,ckpt=m['ckpt_sha256'],sha_env=m['realized_env_sha256'],schedule=m['schedule_sha256'],
                survived=int(v['alive_post'][:,-1].sum()),p95=observed,over10=count,worst=worst,rows=result)

if __name__=='__main__':
    ref=read_json(sys.argv[1])
    paths=sorted(Path(sys.argv[2]).glob('perlink_*.json'))
    paths=[p for p in paths if any(p.stem=='perlink_'+k+'_'+label for k,t in ref['terrains'].items() for label in t['checkpoints'] if label!='baseline' or 'run3b' not in sys.argv[1])]
    assert len(paths)==4, 'No diagnostic data found'
    print(json.dumps([check(p,ref) for p in paths],indent=2,allow_nan=False))
