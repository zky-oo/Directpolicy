"""Read-only audit from the project scripts directory. A partial run is never labelled complete."""
import json, hashlib, math, yaml
from pathlib import Path
def sha(f):
    return hashlib.sha256(Path(f).read_bytes()).hexdigest()
def read(p):
    return json.loads(p.read_text())
assert sha('eval_teacher_dr_stress.py')=='0e2b5c8a046d5511916d14a2b28271e25569c566564951ca34bcfe3e075c0a2f'
root=Path('../teachers/sim2real_dr_20261215')
cfgs=[]
runs=[]
for f in sorted(root.glob('*-joint_stairs_dr_run3b_*-locomotion/nonfoot_train_telemetry.jsonl')):
    cfg=yaml.safe_load((f.parent/'holosoma_config.yaml').read_text())
    t=cfg['training']
    assert t['seed']==20261215 and t['num_envs']==4096
    assert sha(t['checkpoint'])=='0a6afd7fe022b2a7a08a7de37d695c2a1092f4d04cd9dda1035b91d67c04eb63'
    name=t.pop('name')
    w={'joint_stairs_dr_run3b_ctrl':0,'joint_stairs_dr_run3b_nonfoot':-3}[name]
    assert cfg['reward']['terms']['penalty_nonfoot_contact_substep']['weight']==0
    cfgs.append(cfg)
    rows=[json.loads(x) for x in f.read_text().splitlines()]
    n=len(rows)
    assert 1<=n<=100
    for i,r in enumerate(rows,1):
        assert all(math.isfinite(v) for v in r.values())
        assert r['delta_iter']==i and r['abs_iter']==75196+i
        assert r['ticks']==24 and r['env_ticks']==4096*24
        assert r['effective_weight']==w and 0<=r['term_nonzero_ticks']<=r['term_ticks']
        assert 0<=r['raw_pen_mean']<=r['nonzero_frac']<=1
        assert abs(r['J_weighted_mean_Ns']-r['J_knee_shin_mean_Ns']-2*r['J_core_upper_mean_Ns'])<.00003
        assert abs(math.tanh(r['J_weighted_max_Ns']/12)-r['raw_pen_max'])<.00002
    path=f.parent/'checkpoints_manifest.json'
    checks={}
    if path.exists():
        man=read(path)
        assert man['start_abs_iter']==75197 and man['total_delta_iters']==100 and man['milestones']==[50,100]
        for k,v in man['checkpoints'].items():
            a=int(k)
            assert a in [50,100] and v['abs_iter']==75196+a and v['delta_iters']==a and a<=n
            p=f.parent/v['filename']
            assert p.resolve()==Path(v['path']).resolve()
            assert sha(p)==v['sha256']
            checks[k]=v['sha256']
    mean=lambda key:sum(r[key] for r in rows)/n
    runs.append(dict(run=f.parent.name,n=n,weight=w,nonzero=mean('nonzero_frac'),term_hits=sum(r['term_nonzero_ticks'] for r in rows),
                     mean_raw=mean('raw_pen_mean'),mean_term=w*.02*mean('raw_pen_mean'),mean_lower=mean('lb_step_rew_mean'),
                     mean_J=mean('J_weighted_mean_Ns'),checkpoints=checks))
diff=sorted(set(k for c in cfgs[1:] for k in c if c[k]!=cfgs[0].get(k)))
print(json.dumps(dict(runs=runs,config_diff_ignoring_name=diff),indent=2))
