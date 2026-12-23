"""Run via stdin from scripts with CPU only. Exercise trainer and Holosoma hand forces.
Dummy PPO constructor, simulator call capture, synthetic roots, zero Jacobian.
"""
import isaacgym
from types import SimpleNamespace as NS
from pathlib import Path
import json, torch, yaml
import train_dr_teachers as trainer
from holosoma.agents.ppo.ppo_ma import PPOMultiActorCritic as PPO
import rpl_training.envs.loco_manip_force_manager as fm
cfg=yaml.safe_load(next(Path('../teachers/sim2real_dr_20261215').glob('*run3c_ee_off-*/holosoma_config.yaml')).read_text())
C=fm.LeggedRobotLocoManipForceManager
class Dummy:
    ee_forces_enabled=C.ee_forces_enabled
    _refresh_command_masks=C._refresh_command_masks
    _resample_random_tapping_dir=C._resample_random_tapping_dir
    _calculate_max_ee_forces=C._calculate_max_ee_forces
    _scale_forces=C._scale_forces
    _calculate_ee_forces=C._calculate_ee_forces
    _apply_force_in_physics_step=C._apply_force_in_physics_step
    _physics_step=C._physics_step

PPO.__init__=lambda p,env,*a,**kw:env.reset_all()
N=4
events=[[[0,1,2,3]],[],[[1],[1,3]],[[1]],[],[[0,2]],[],[[]]]
roots=torch.tensor([[20.*i+4,4.,.8] for i in range(N)])
local=roots[:,None,:]+torch.tensor([.25,.21,.12])
def test(mode):
    torch.manual_seed(412)
    a=Dummy()
    a.force_config={**fm._DEFAULT_FORCE_CONFIG,**cfg['command']['params']['ee_force_config']}
    a.device='cpu'
    a.num_envs=N
    a.num_bodies=32
    a.robot_config=NS(dof_effort_limit_list=[35.]*29)
    a.base_quat=torch.tensor([[0.,0.,0.,1.]]).repeat(N,1)
    a.left_hand_link_index=23
    a.right_hand_link_index=31
    a.left_arm_dof_indices=[15,16]
    a.right_arm_dof_indices=[22,23]
    a.command_manager=NS(commands=torch.tensor([[.5,0.,0.,0.,1.]]).repeat(N,1))
    a.render=lambda:None
    a.action_manager=None
    calls=[]
    a.simulator=NS(robot_root_states=roots.clone(),jacobian=torch.zeros(N,32,6,35),simulator_config=NS(sim=NS(control_decimation=10)),
        simulate_at_each_physics_step=lambda:None,apply_rigid_body_force_at_pos_tensor=lambda f,p:calls.append((f.clone(),p.clone())))
    C._init_force_settings(a)
    a.left_zero_force[:,2]=0
    a.right_zero_force[:,2]=0
    a.left_ee_apply_force_phase[:]=.3
    a.right_ee_apply_force_phase[:]=.3
    def reset(ids,target_states=None,target_buf=None):
        a.apply_force_pos_tensor[ids]=0.
        return 'ok'
    a.reset_envs_idx=reset
    def reset_all():
        a.reset_envs_idx(torch.arange(N))
        a._physics_step()
    a.reset_all=reset_all
    states=[]
    for i,batches in enumerate(events):
        if not i:
            if mode=='native':
                reset_all()
            else:
                trainer.install_relative_checkpoint_patch(run2_controls=True,enable_reset_ee_mask=mode=='on',enable_ee_reset_telemetry=True)
                PPO(a,None,None)
        else:
            a.apply_force_pos_tensor[:]=local
            for ids in batches:
                assert a.reset_envs_idx(torch.tensor(ids,dtype=torch.long))=='ok'
            a._physics_step()
        assert len(calls)==10
        f,p=calls[0]
        assert all(torch.equal(v,f) and torch.equal(w,p) for v,w in calls)
        states.append((f,p,torch.stack((a.left_ee_apply_force,a.right_ee_apply_force),1).clone(),torch.get_rng_state()))
        calls.clear()
    if mode!='native':
        assert not a._ee_force_skip_mask.any()
        assert a._r3c_ee_iter_stats['masked_envs_total']==(5 if mode=='on' else 0)
        if mode=='on':assert not a._r3c_ee_iter_stats['bad_F_dist_gt_2m_total']
    return states
native,off,on=[test(m) for m in ('native','off','on')]
out=[]
for i,(ref,ctrl,fix) in enumerate(zip(native,off,on)):
    ids=sorted(set(sum(events[i],[])))
    assert all(torch.equal(u,v) for u,v in zip(ref,ctrl))
    for index,(u,v) in enumerate(zip(ctrl,fix)):
        expected=u.clone()
        if index in [0,2]:expected[ids]=0
        assert torch.equal(v,expected),(i,index,(v-expected).abs().max())
    active=lambda pair:int((torch.norm(pair[0],dim=-1)>1e-6).sum())
    assert active(ctrl)==2*N and active(fix)==2*(N-len(ids))
    out.append(dict(tick=i,reset_ids=ids,force_calls=10,native_active_hands=active(ref),off_active_hands=active(ctrl),on_active_hands=active(fix)))
print(json.dumps(dict(all_checks_passed=True,events=out)))
