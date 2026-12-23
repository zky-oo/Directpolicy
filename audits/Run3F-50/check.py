"""CPU contract test. Run on training host in scripts/ with stage3_env."""
import isaacgym
import sys,os,hashlib,json
from pathlib import Path
from types import SimpleNamespace as NS
from dataclasses import replace,asdict
def sha(p): return hashlib.sha256(Path(p).read_bytes()).hexdigest()
for path,expected in [('train_dr_teachers.py','a86513013d665e73efc155cf8a1d2023f0d749edf96bfa4c9e6f183f2a37ecfe'),('dr_custom_terms.py','22721b18d3cb7505367c2543589104bb79493c05a09a9345cd8e1a6141ae56db'),('run3d/duration_term.py','962ccd1439091f7e5cc54c19df8bee59ab5ba53ef782b04da5dd3b513b842acd'),('eval_teacher_dr_stress.py','0e2b5c8a046d5511916d14a2b28271e25569c566564951ca34bcfe3e075c0a2f')]:
    assert sha(path)==expected
import train_dr_teachers as tr
old=tr.build_cfg_for_direction('joint',mode='run3c_ee_on')
T='limits_lower_body_torque_substep'
F='penalty_feet_contact_forces_substep'
start='/data/g1_stairs_work/ref_runtime/rpl_training/data/models/stairs_up/20261016_222329/model_74998.pt'
assert sha(start)=='e89febf95b6e35e7de1ee5cf82531b068db3a7d5603d0d8fb3eddb538cb1c7a5'
def contract(cfg):
    a=cfg.algo.config
    assert a.load_optimizer and a.schedule=='fixed' and a.num_learning_epochs*a.num_mini_batches==20
    assert cfg.training.seed==20261215 and cfg.training.num_envs==4096
    assert cfg.training.checkpoint==start and a.num_learning_iterations==50 and a.save_interval==50
    assert not cfg.reward.only_positive_rewards and 'motion_end' in cfg.termination.terms
    assert cfg.reward.terms[T].weight==-1.5 and cfg.reward.terms[T].params==dict(torque_softness=.8,quad_coef=2.)
    assert cfg.reward.terms[F].weight==-.025 and cfg.reward.terms[F].params==dict(max_contact_force=320.)
    assert cfg.randomization.setup_terms['correlated_cohort_dr'].params==dict(enabled=True,rfi_lim=.08,clean_delay_ticks=10,moderate_delay_choices=[10,15],harsh_delay_choices=[15,20])
    expected=replace(old,training=replace(old.training,name=cfg.training.name,checkpoint=start),algo=replace(old.algo,config=replace(old.algo.config,num_learning_iterations=50)))
    diff=[k for k,v in vars(expected).items() if v!=getattr(cfg,k)]
    assert not diff,diff
def synthetic(cfg,arm):
    import torch
    from holosoma.managers.reward.manager import MultiAgentRewardManager
    torch.manual_seed(431)
    N=600
    ids=torch.arange(N)%3
    lim=torch.tensor(cfg.robot.dof_effort_limit_list,dtype=torch.float32)
    assert lim.shape==(29,)
    ratio=torch.rand(N,10,29)*2.-1.
    ratio[:33,:,:15]=0.
    for i,r in enumerate([0,.8,.8499,.85,.9,.95,1.,-.90,-.95,-1.,1.]):
        ratio[3*i:3*i+3,:(1 if i==8 else 5 if i==9 else 10),4]=r
    ratio[30:33,:,:15]=1.
    torques=lim*ratio
    act=NS(torques_substep=torques)
    forces=torch.rand(N,10,2)*700
    env=NS(num_envs=N,device='cpu',_dr_cohort_ids=ids,robot_config=cfg.robot,simulator=NS(dof_names=cfg.robot.dof_names),torque_limits=lim,action_manager=NS(get_term=lambda x:act),_substep_foot_force_norms=forces,_substep_ff_cursor=10,dt=.02)
    rm=env.reward_manager=MultiAgentRewardManager(replace(cfg.reward,terms={k:cfg.reward.terms[k] for k in (T,F)}),env,'cpu')
    install(env,arm)
    r=rm.compute(.02).clone()
    e=(ratio[:,:,:15].abs().amax(1)-.80).clamp(0,.5)
    peak=(e+2*e.square()).sum(1)
    foot=(forces-320).clamp_min(0).sum((1,2))/10
    duration=((ratio[:,:,:15].abs()-.85)*10).clamp(0,1).sum((1,2))/10*(ids==0)
    ref=(-1.5*peak-.025*foot-(arm=='B')*duration)*.02
    assert torch.allclose(r,ref,atol=3e-7,rtol=2e-6),(r-ref).abs().max()
    assert torch.equal(r,rm.last_multi_agent_rewards['lower_body'])
    assert not rm.last_multi_agent_rewards['upper_body'].any()
    return r,duration
import torch
from run3f import train_run3f as trainer
from contextlib import redirect_stdout
def install(env,arm):
    with redirect_stdout(sys.stderr):
        trainer.install_run3f_cost(env,arm.lower(),None)
a,b=trainer.config('a'),trainer.config('b')
contract(a)
contract(b)
assert replace(a,training=replace(a.training,name=b.training.name))==b
ra,d=synthetic(a,'A')
rb,_=synthetic(b,'B')
err=torch.abs(rb-ra+.02*d)
assert err.max()<3e-7
assert torch.equal(ra[torch.arange(len(d))%3!=0],rb[torch.arange(len(d))%3!=0])
print(json.dumps(dict(configs=[a.training.name,b.training.name],sha=sha('run3f/train_run3f.py'),tests=len(ra),maxerr=err.max().item(),examples=(rb-ra)[:33:3].tolist())))
