"""Synthetic CPU translation test of the actual force calculation and physics loop.
No GPU simulator, model execution or parameter update. A constant Jacobian isolates translation.
"""
import isaacgym
from types import SimpleNamespace as NS
import torch, yaml, json
from pathlib import Path
import rpl_training.envs.loco_manip_force_manager as fm
cfg=yaml.safe_load(next(Path('../teachers/sim2real_dr_20261215').glob('*012716-*/holosoma_config.yaml')).read_text())
C=fm.LeggedRobotLocoManipForceManager
class Dummy:
    ee_forces_enabled=C.ee_forces_enabled
    _refresh_command_masks=C._refresh_command_masks
    _resample_random_tapping_dir=C._resample_random_tapping_dir
    _calculate_max_ee_forces=C._calculate_max_ee_forces
    _scale_forces=C._scale_forces
    _calculate_ee_forces=C._calculate_ee_forces
    _apply_force_in_physics_step=C._apply_force_in_physics_step
torch.manual_seed(412)
a=Dummy()
a.force_config={**fm._DEFAULT_FORCE_CONFIG,**cfg['command']['params']['ee_force_config']}
a.device='cpu'
a.num_envs=2
a.num_bodies=32
a.robot_config=NS(dof_effort_limit_list=[35.]*29)
a.base_quat=torch.tensor([[0.,0.,0.,1.]]).repeat(2,1)
a.left_hand_link_index=23
a.right_hand_link_index=31
a.left_arm_dof_indices=[15,16]
a.right_arm_dof_indices=[22,23]
a.command_manager=NS(commands=torch.tensor([[.5,0.,0.,0.,1.]]).repeat(2,1))
a.render=lambda:None
a.action_manager=None
calls=[]
a.simulator=NS(jacobian=torch.zeros(2,32,6,35),simulator_config=NS(sim=NS(control_decimation=10)),
     simulate_at_each_physics_step=lambda:None,apply_rigid_body_force_at_pos_tensor=lambda f,p:calls.append((f.clone(),p.clone())))
C._init_force_settings(a)
for z in ['left_zero_force','right_zero_force','force_xyz_scale','left_ee_apply_force_phase','right_ee_apply_force_phase']:
    w=getattr(a,z)
    w[1]=w[0]
a.left_zero_force[:,2]=0
a.right_zero_force[:,2]=1
a.left_ee_apply_force_phase[:]=.3
orig=torch.rand
def same_draw(*args,**kwargs):
    t=orig(*args,**kwargs)
    if t.shape==(2,3):t[1]=t[0]
    return t
try:
    torch.rand=same_draw
    C._physics_step(a)
finally:torch.rand=orig
assert len(calls)==10 and all(torch.equal(f[0],f[1]) and not p.any() for f,p in calls)
f,p=calls[0]
roots=torch.tensor([[4.,4.,.8],[54.,4.,.8]])
def m(pos):
    return torch.cross(pos-roots[:,None,:],f,dim=-1).sum(1)
true_pos=roots[:,None,:]+torch.tensor([.25,.21,.12])
assert torch.allclose(m(true_pos)[0],m(true_pos)[1],atol=.0002)
assert torch.allclose((m(p)[1]-m(p)[0]).norm(),f[0,23,2].abs()*50)
print(json.dumps(dict(Fz_N=f[:,23,2].tolist(),warmup_moment_Nm=m(p).tolist(),translated_local_moment_Nm=m(true_pos).tolist())))
