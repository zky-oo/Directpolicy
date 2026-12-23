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

import eval_gate2_suite as g
Term._orig_process_actions=lambda self,a:setattr(self,'_actions_after_delay',a.clone())
Term._orig_apply_actions=lambda self:None
Term._orig_reset=lambda self,ids:None
for sub in (4,10):
 for legacy in (4,6,8):
  dt=.02/sub
  k,ms,target=cd.resolve_delay_substeps(None,legacy,dt)
  assert cd.resolve_delay_substeps(legacy*5,None,dt)==(k,ms,target)
  cd.install_substep_delay_dr(k,sim_dt=dt)
  fake=NS(env=NS(default_dof_pos=0),action_scales=1,dof_pos_substep=torch.zeros(2,sub,29))
  data=[]
  for j in range(6):
   if j==2:Term.reset(fake,torch.tensor([0]))
   Term.process_actions(fake,torch.full((2,29),float(j>0)))
   for s in range(sub):
    fake._substep_idx=s
    Term.apply_actions(fake)
    data.append(fake._actions_after_delay[:,0].tolist())
  d=np.array(data)
  assert np.array_equal(d[:,1],np.arange(len(d))>=sub+k)
  assert np.array_equal(d[2*sub:,0],np.arange(4*sub)>=k)
  print('Hz',round(1/dt),'legacy',legacy,'measured delay ms',(np.argmax(d[:,1])-sub)*dt*1000,'partial_reset OK')
for n in (1,24):
 live=np.arange(n)%2==0
 hits,samples,mx=np.zeros((3,n),dtype=int)
 consec=np.zeros((n,15),int)
 for t in range(20):
  a=np.zeros((n,10,29))
  a[:,9 if t<10 else 0,14]=-96
  a[:,:,15:]=300
  g.compute_substep_torque_saturation(a,t%10+1,list(range(15)),np.full(15,100),live,hits,samples,consec,mx)
 assert (hits==2*live).all() and (samples==300*live).all() and (mx==2*live).all()
 print('Gate2 synthetic N',n,'hits/samples/max_run',hits[0],samples[0],mx[0],'inactive excluded OK')

