from __future__ import annotations
import math,ast,hashlib,json,torch
from pathlib import Path as P
from types import SimpleNamespace as NS
root=P('../../multiskill_20261206')
p=P('../../ref_runtime/rpl_training/terms/command.py')
print('command.py sha',hashlib.sha256(p.read_bytes()).hexdigest())
classes={n.name:n for n in ast.parse(p.read_text()).body if isinstance(n,ast.ClassDef)}
for node in [m for c in classes.values() for m in c.body if isinstance(m,ast.FunctionDef) and m.name in ['_terrain_mask','_resample_falcon','_resample']]:
 if node.name=='_resample' and node.lineno<300:continue
 exec(compile(ast.Module([node],type_ignores=[]),str(p),'exec'))
def torch_rand_float(low,high,shape,device=None):return torch.rand(shape,device=device)*(high-low)+low
def noop(*a):pass
class Fake:
 _terrain_mask=_terrain_mask
 _resample_falcon=_resample_falcon
 _resample=_resample
 _resample_lin_vel_x_per_terrain=_sample_stand=_update_stand_flag=_update_ang_vel_from_heading=_resample_waist_and_height=staticmethod(noop)
 _stand_prob_for=staticmethod(lambda x:0.)
n=4096
for f in sorted((root/'teachers/accepted').glob('*.pt')):
 c=torch.load(f,map_location='cpu',weights_only=True)['experiment_config']
 cfg=c['command']['setup_terms']['locomotion_command'];params=cfg['params']
 print(f.name, cfg.get('func'), params.get('lin_vel_y_terrain_mask'),params.get('falcon_stance_resample'),params['command_ranges']['lin_vel_y'])
 if f.name!='stairs_up.pt':continue
 print('flat uses',f.resolve(),hashlib.sha256(f.read_bytes()).hexdigest())
 print('obs',str(c.get('observation',{}).get('groups',{}).keys())[:450])
 for mask in [params['lin_vel_y_terrain_mask'],None]:
  for falcon in (True,False):
   x=Fake(); x.env=NS(num_envs=n,device='cpu');x._stand_mask=torch.zeros(n,dtype=torch.bool);x.commands=torch.zeros(n,5)
   x._lin_vel_y_terrain_mask=mask;x._heading_terrain_mask=None;x.lin_vel_deadband=params.get('lin_vel_deadband',.2);x.falcon_stance_resample=falcon
   x.command_ranges=params['command_ranges']
   torch.manual_seed(61229001);x._resample(torch.arange(n))
   print('mask',mask,'falcon',falcon,'vy nonzero',torch.count_nonzero(x.commands[:,1]).item(),'of',n)
for f in sorted((root/'datasets/dagger_r4').glob('flat_lateral*/recording_summary.json'))[:2]:
 d=json.loads(f.read_text())
 print(f.name,{k:str(v)[:132] for k,v in d.items() if 'teacher' in k or k in ['qualified','saved_episodes','checkpoint','command_profile']})
g=c['observation']['groups']['actor_state_obs']
print('obs',g.get('terms',{}).get('command_lin_vel'))
print(str(c['algo']['config']['module_dict']['actor_lower_body']['input_dim'])[:120])
