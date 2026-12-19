"""CPU replay through the real multi-agent reward manager, against independent arrays."""
import train_run3d as d
from dataclasses import replace
from types import SimpleNamespace as Bag
from pathlib import Path
import json
import numpy as np
import torch
cfg=d.config()
from holosoma.managers.reward.manager import MultiAgentRewardManager
from duration_term import test_duration_cost_cpu
torch.set_num_threads(1)
test_duration_cost_cpu()
root=Path(__file__).resolve().parents[2]/'evals'
cohorts=torch.tensor([0,1,2]*2)
rc=cfg.robot
n=len(cohorts)
limits=torch.tensor(rc.dof_effort_limit_list,dtype=torch.float32)
term=Bag(torques_substep=torch.zeros(n,10,len(limits)))
env=Bag(_dr_cohort_ids=cohorts,num_envs=n,robot_config=rc,torque_limits=limits,device='cpu',
        simulator=Bag(dof_names=rc.dof_names),action_manager=Bag(get_term=lambda name:term),
        _substep_foot_force_norms=torch.zeros(n,10,2),_substep_ff_cursor=10)
r=replace(cfg.reward,terms={k:cfg.reward.terms[k] for k in (d.T,d.F)})
env.reward_manager=rm=MultiAgentRewardManager(r,env,'cpu')
assert list(rc.lower_dof_names)==list(rc.dof_names[:15])
orig=MultiAgentRewardManager(r,env,'cpu')
audit=d.install_costs(env,None)
term.torques_substep[:,0,14]=limits[14]
term.torques_substep[:,-1,28]=limits[28]
env._substep_foot_force_norms[:,0,0]=470
env._substep_foot_force_norms[:,1:,0]=350
def compare(expected):
    orig.compute(.02)
    rm.compute(.02)
    assert torch.equal(orig.last_multi_agent_rewards['upper_body'],rm.last_multi_agent_rewards['upper_body'])
    actual=rm.last_multi_agent_rewards['lower_body']-orig.last_multi_agent_rewards['lower_body']
    torch.testing.assert_close(actual,torch.tensor(expected)*.02,atol=3e-7,rtol=2e-5)
compare([-.1,0.,-.14]*2)
term.torques_substep[:,:,14]=-limits[14]
env._substep_foot_force_norms.fill_(435.)
compare([-1.,0.,-1.4]*2)
term.torques_substep.zero_()
env._substep_foot_force_norms.fill_(0.)
compare([0.]*6)
audit(3)
env._substep_ff_cursor=9
try:rm.compute(.02)
except RuntimeError as err:assert 'incomplete contact' in str(err)
else:raise AssertionError('Missing last physics sample passed')
from duration_term import duration_cost
out={}
for direction in ('stairs_down','stairs_up'):
    vals=[]
    for m in ('baseline','r3c_ee_on_100'):
        k=direction+'_'+m
        with np.load(root/'diag_run3d_20261217'/'clean_pd'/(k+'.npz')) as z:
            tau=torch.from_numpy(z['submitted_nm']).reshape(-1,10,15)
            lim=torch.from_numpy(z['torque_limits_nm'])
            cost=duration_cost(tau,lim)
            hit=(tau.abs()>=.95*lim).sum()
            expected=np.clip((np.abs(tau.numpy().astype(float))/lim.numpy()-.85)*10,0,1).sum((1,2))/10
            np.testing.assert_allclose(cost.numpy(),expected,rtol=1e-5,atol=2e-6)
        with np.load(root/'diag_run3c_followup_20261217'/'rfi'/(k+'_original.npz')) as z:
            forces=np.linalg.norm(z['foot_contact_xyz'][z['alive_pre']],axis=-1)
            fcost=d.force_cost(torch.from_numpy(forces))
            expected=np.clip((forces.astype(float)-400.)/70,0,1).sum((1,2))/10
            np.testing.assert_allclose(fcost.numpy(),expected,rtol=1e-5,atol=2e-6)
        vals.append([int(hit),float(cost.sum()),float(np.quantile(forces,.95)),float(fcost.mean())])
    assert all(x<y for x,y in zip(*vals)),vals
    out[direction]=vals
print('RUN3D_REPLAY_OK',json.dumps(out))
