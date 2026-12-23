"""CPU only, run from sim2real_dr_20261215/scripts via stage3_env.sh."""
import json,hashlib,sys,inspect,traceback,math
from pathlib import Path
from types import SimpleNamespace as NS
import numpy as np
import collect_dr_depth as cd
import screen_teachers as core
import torch,recording_io,dagger_io
import collect_dr_dagger as da
from holosoma.managers.action.terms.joint_control import JointPositionActionTerm as Term
from holosoma.utils.motion_lib import MotionLibRobot
print("Python",sys.version.split()[0])
for f in [cd,da,core,recording_io,dagger_io,Term,MotionLibRobot]:
 p=Path(inspect.getfile(f))
 print(p,hashlib.sha256(p.read_bytes()).hexdigest())
ns=NS(repo=cd.REPO,terrain='stairs_down',num_envs=24,seed=20261215,seconds=14,vx=.50,friction_static=1.,friction_dynamic=1.)
cp=Path(json.load(open('../evals/gate1_v2_1_run3d_dev20261215.json'))['terrains']['stairs_down']['checkpoints']['r3d_100']['checkpoint_path'])
assert hashlib.sha256(cp.read_bytes()).hexdigest()=='d118ead9a6c4278edcc647a58678aba3da5d03c8f6063ecc6a53f8019d7e27a1'
for p in (cp,cd.ACCEPTED_DIR/'stairs_down.pt'):
 try:
  ck=torch.load(p,map_location='cpu',weights_only=True)
  cfg=core.add_clean_camera(core.configure(ck,ns))
  print('CONFIG',p,cfg.simulator.config.sim.fps,cfg.simulator.config.sim.control_decimation)
  print('reward',[(k,str(v.func)) for k,v in cfg.reward.terms.items() if 'dr_custom' in str(v.func)])
 except Exception:traceback.print_exc()
sys.path.insert(0,'run3e')
import train_run3e as e
c=e.config()
print('RUN3E',c.simulator.config.sim.fps,c.simulator.config.sim.control_decimation,c.training.checkpoint)
# Run the collector's real FIFO closures with input/output adapters instead of simulator calls
Term._orig_process_actions=lambda self,a:setattr(self,'_actions_after_delay',a.clone())
Term._orig_apply_actions=lambda self:None
for d in (4,6,8):
 cd.install_substep_delay_dr(d)
 fake=NS(env=NS(default_dof_pos=0),action_scales=1,dof_pos_substep=torch.zeros(1,10,29))
 data=[]
 for j in range(4):
  Term.process_actions(fake,torch.full((1,29),float(j>0)))
  for sub in range(10):
   fake._substep_idx=sub
   Term.apply_actions(fake)
   data.append(float(fake._actions_after_delay[0,0]))
 print('FIFO',d,'declared_ms',5*d,'measured_ticks',data.index(1.)-10,'at500Hz_ms',2*(data.index(1.)-10))
print('motion time 9,10,12,20s',MotionLibRobot._calc_frame_blend(None,torch.tensor([9.,10.,12.,20.]),torch.tensor([10.]),torch.tensor([501]),torch.tensor([.02])))
for suffix in ('','_early10','_h20s'):
 base=Path('../evals/diag_run3e_20261218/coverage'+suffix)
 z=np.load(base.with_suffix('.npz'))
 m=json.loads(base.with_suffix('.json').read_text())
 print('frozen',suffix,m['terrain'],m['columns'],m.get('horizon_audit',{}).get('motion_time_gt_len_frac'))
 ids,d,g,l,t,x,pk,w,p=z['episodes'].T
 assert np.all(np.bincount(ids.astype(int),weights=t)==1000)
 for i,name in enumerate(m['terrain']):
  a=(d==i)&(g==2)
  b=a&(w>0)
  u=a&((w.astype(int)&3)!=0)
  print(name,'exit',x[a].sum(),t[a].sum(),'completed',b.sum(),'exit_compl',(x[b]>0).sum(),'instability',u.sum(),'per_completed_pct',round(100*u.sum()/b.sum(),4),'per10k',round(1e4*u.sum()/t[a].sum(),4),'env_any_pct',round(100*len(set(ids[u]))/len(set(ids[a])),4),'level8+ share',round(t[a&(l>=8)].sum()/t[a].sum(),4))
