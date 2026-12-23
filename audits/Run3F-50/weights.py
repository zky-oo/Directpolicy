"""Check both training manifests and loaded PPO states from the project scripts directory."""
import json, torch, hashlib, sys
from pathlib import Path
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def read(p):return torch.load(str(p),map_location='cpu',weights_only=False)
base=Path('/data/g1_stairs_work/ref_runtime/rpl_training/data/models/stairs_up/20261016_222329/model_74998.pt')
assert sha(base)=='e89febf95b6e35e7de1ee5cf82531b068db3a7d5603d0d8fb3eddb538cb1c7a5'
d=read(base)
assert d['iter']==74998
results={}
for arg in sys.argv[1:]:
    root=Path(arg)
    m=json.loads((root/'checkpoints_manifest.json').read_text())
    assert (m['start_abs_iter'],m['total_delta_iters'],m['milestones'],list(m['checkpoints']))==(74998,50,[50],['+50'])
    checkpoint=m['checkpoints']['+50']
    p=root/'model_75047.pt'
    assert checkpoint['abs_iter']==75047 and checkpoint['sha256']==sha(p)
    ck=read(p)
    assert ck['iter']==75047 and ck['iteration']==75047
    cfg=ck['experiment_config']
    assert cfg['training']['seed']==20261215 and cfg['training']['num_envs']==4096
    assert Path(cfg['training']['checkpoint']).resolve()==base.resolve()
    info={'sha':sha(p),'name':cfg['training']['name'],'iter':ck['iter'],'path':str(p)}
    for key in ['actor','critic']:
        for body in ['lower_body','upper_body']:
            field=key+'_model_state_dict'
            orig=d[field][body]
            w=ck[field][body]
            assert w.keys()==orig.keys() and all(torch.isfinite(x).all() for x in w.values())
            if key=='actor':assert torch.equal(orig['std'],w['std'])
            delta=sum((x-orig[n]).double().square().sum().item() for n,x in w.items())**.5
            assert delta>0
            group=key+'_optimizer_state_dict'
            state=ck[group][body]
            lr=state['param_groups'][0]['lr']
            assert abs(lr-(3e-5 if key=='critic' else (1e-5 if body=='lower_body' else 2.5e-6)))<1e-12
            assert state['state'].keys()==d[group][body]['state'].keys()
            for idx,slot in state['state'].items():
                assert all(torch.isfinite(x).all() for x in slot.values() if torch.is_tensor(x))
                a=d[group][body]['state'][idx]
                frozen=key=='actor' and idx==0
                assert int(slot['step'])-int(a['step'])==(0 if frozen else 1000),(key,body,idx,slot['step'])
                if frozen:assert all(torch.equal(slot[k],a[k]) for k in ('exp_avg','exp_avg_sq'))
            info[key+'_'+body]=dict(lr=lr,L2=delta,step_counts=sorted(set(int(x['step']) for x in state['state'].values())))
    lines=list(map(json.loads,(root/'ee_reset_train_telemetry.jsonl').read_text().splitlines()))
    assert len(lines)==50
    for i,x in enumerate(lines):
        assert x['enable_reset_ee_mask'] and x['abs_iter']==74998+i and x['delta_iter']==i+1
        assert all(x[k]==0 for k in ('bad_F_dist_gt_2m_total','mask_remaining_max','masked_F_max_N','masked_obs_max_N'))
    info['masked']=sum(x['masked_envs_total'] for x in lines)
    info['fall_ticks']=sum(x['fall_ticks'] for x in lines)
    info['timeouts']=sum(x['timeout_ticks'] for x in lines)
    results[arg]=info
assert results and len(set(x['sha'] for x in results.values()))==len(results)
print(json.dumps(results,indent=2))
