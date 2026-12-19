"""Fail closed before evaluation if the run is incomplete, uses wrong weights or contains nonfinite state."""
import hashlib,json,sys
from pathlib import Path
import torch
def read(p):return json.loads(p.read_text())
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
root=Path(__file__).resolve().parents[2]
runs=[p for p in (root/'teachers/sim2real_dr_20261215').glob('*-joint_stairs_dr_run3d_duration_force-locomotion') if (p/'run_metadata.json').exists()]
assert len(runs)==1,runs
run=runs[0]
meta=read(run/'run_metadata.json')
assert meta['ee_reset_mask_config']['enable_reset_ee_mask'] and meta['fixed_full_dr_alpha']
assert meta['seed']==20261215
assert sha(Path(meta['start_checkpoint']))=='0a6afd7fe022b2a7a08a7de37d695c2a1092f4d04cd9dda1035b91d67c04eb63'
real=read(run/'run3d_actual.json')
assert len(real)==2 and all(x['calls']>=2400 and x['active_env_ticks']>0 for x in real.values())
lines=[json.loads(line) for line in (run/'ee_reset_train_telemetry.jsonl').read_text().splitlines()]
assert [x['delta_iter'] for x in lines]==list(range(1,101))
for x in lines:
    assert x['enable_reset_ee_mask'] and x['bad_F_dist_gt_2m_total']==x['masked_F_max_N']==x['masked_obs_max_N']==x['mask_remaining_max']==0
manifest=read(run/'checkpoints_manifest.json')['checkpoints']
assert set(manifest)=={'+50','+100'}
def check(x):
    if torch.is_tensor(x):assert torch.isfinite(x).all()
    elif isinstance(x,dict):
        for v in x.values():check(v)
    elif isinstance(x,(tuple,list)):
        for v in x:check(v)
for key in ['+50','+100']:
    p=run/manifest[key]['filename']
    assert p.name==('model_75246.pt' if key=='+50' else 'model_75296.pt')
    assert sha(p)==manifest[key]['sha256']
    model=torch.load(str(p),map_location='cpu',weights_only=False)
    assert model['experiment_config']['training']['name']=='joint_stairs_dr_run3d_duration_force'
    for k,v in model.items():
        if k!='experiment_config':check(v)
    del model
print(p)
