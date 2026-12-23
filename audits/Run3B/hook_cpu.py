"""CPU integration check. Simulated force tensor and dummy PPO init, real AGY hooks and reward manager."""
import isaacgym
import torch, json
from pathlib import Path
from types import SimpleNamespace as NS
from dataclasses import replace,asdict
import train_dr_teachers as t
from holosoma.agents.ppo.ppo_ma import PPOMultiActorCritic as PPO
from holosoma.managers.action.terms.joint_control import JointPositionActionTerm as A
from holosoma.managers.reward.manager import MultiAgentRewardManager as RM
data=json.loads(Path('../evals/diag_foot_force_20261217/harsh_stairs_down_baseline.json').read_text())
names=data['body_names']
def init(self,env,*args,**kwargs):
    assert env._substep_nonfoot_count==0
PPO.__init__=init
A.process_actions=lambda a,x:setattr(a,'_actions_after_delay',x)
t.install_training_substep_delay_wrapper()
def probe(stage,weight):
    t.install_relative_checkpoint_patch(run2_controls=True,dr500_r3_schedule=True,enable_nonfoot_substep_hook=True,nonfoot_train_weight=weight)
    cfg=t.build_run2_joint_stairs_experiment(stage='dr500_r3b_'+stage)
    name='penalty_nonfoot_contact_substep'
    term=cfg.reward.terms[name]
    sim=NS(_body_list=names,sim=None,gym=NS(refresh_net_contact_force_tensor=lambda *a:None),contact_forces=torch.zeros(2,32,3),simulate_at_each_physics_step=lambda:None)
    e=NS(device='cpu',num_envs=2,simulator=sim,feet_indices=torch.tensor(data['feet_indices']),dt=.02,sim_dt=.002,extras={},reset_buf=torch.tensor([0,1]))
    e.reward_manager=RM(replace(cfg.reward,terms={name:term}),e,'cpu')
    def compute():
        e.reward_manager.compute(e.dt)
        e.extras['rewards_ma']=e.reward_manager.last_multi_agent_rewards
    e._compute_reward=compute
    PPO(e,None,None)
    assert term.weight==0
    action=NS(env=e,_action_dim=29)
    for j in range(2):
        A.process_actions(action,torch.zeros(2,29))
        assert e._substep_nonfoot_count==0
        for k in range(10):
            sim.contact_forces.zero_()
            sim.contact_forces[:,[6,12],2]=5000.
            if j==0 and k==9:
                sim.contact_forces[0,names.index('left_knee_link'),1]=1005.
                sim.contact_forces[1,names.index('pelvis'),2]=1005.
            sim.simulate_at_each_physics_step()
        e._compute_reward()
        assert e._substep_nonfoot_count==10
        assert torch.equal(e._last_nonfoot_J_weighted,torch.tensor([2.,4.])*(1-j))
        r=e.extras['rewards_ma']
        assert torch.allclose(r['lower_body'],weight*.02*torch.tanh(e._last_nonfoot_J_weighted/12)),r
        assert not r['upper_body'].any()
    assert e._r3b_nf_stats['term_nonzero_ticks']==1
    A.process_actions(action,torch.zeros(2,29))
    for _ in range(9):sim.simulate_at_each_physics_step()
    try:e._compute_reward()
    except RuntimeError as exc:assert 'got 9' in str(exc)
    else:raise AssertionError("undetected missing substep")
    print(stage,'pass',e._r3b_nf_stats['sum_lb_rew'])
    return asdict(cfg)
left=probe('ctrl',0)
right=probe('nonfoot',-3)
def diff(a,b,p=''):
    if isinstance(a,dict) and isinstance(b,dict):
        for k in set(a)|set(b): diff(a.get(k),b.get(k),p+'/'+str(k))
    elif repr(a)!=repr(b):print(p,str(a)[:85],str(b)[:85])
diff(left,right)
