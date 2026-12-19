"""Run 3D. Use unchanged Run 3C reset, PPO and checkpoint path. Additional costs are training-only."""
from __future__ import annotations
import argparse
import hashlib
import json
from dataclasses import replace
from pathlib import Path
import sys

HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent))
T='limits_lower_body_torque_substep'
F='penalty_feet_contact_forces_substep'
PARENT={T:-1.5,F:-0.025}
WEIGHT={T:-1.0,F:-1.4}
NAME='joint_stairs_dr_run3d_duration_force'
def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()

def force_cost(forces):
    if forces.ndim!=3 or forces.shape[1:]!=(10,2):
        raise ValueError('Expected 10 physics samples of two force norms per env')
    return ((forces-400.)/70.).clamp(0.,1.).mean(1).sum(1)

def config():
    import train_dr_teachers as parent
    cfg=parent.build_cfg_for_direction('joint',mode='run3c_ee_on')
    assert cfg.training.seed==20261215 and cfg.training.num_envs==4096
    assert cfg.algo.config.num_learning_iterations==100 and cfg.algo.config.save_interval==50
    assert cfg.training.checkpoint==parent.R3_200_CKPT
    assert sha(cfg.training.checkpoint)==parent.EXPECTED_R3_200_SHA256
    for k in (T,F):
        assert cfg.reward.terms[k].weight==PARENT[k]
        assert cfg.reward.terms[k].ma_reward_group=='lower_body'
        assert cfg.reward.terms[k].func=='dr_custom_terms:'+k
    return replace(cfg,training=replace(cfg.training,name=NAME))

def install_costs(env,log_dir):
    """Wrap two existing manager functions in this trainer only. Leave evaluator-compatible cfg unchanged."""
    import torch
    from duration_term import duration_cost
    rm=env.reward_manager
    ids=env._dr_cohort_ids
    assert ids.shape==(env.num_envs,) and torch.all((ids>=0)&(ids<=2))
    masks={T:ids==0,F:ids==2}
    for mask in masks.values():assert mask.any()
    lower=env.robot_config.lower_dof_names
    idx=[env.simulator.dof_names.index(n) for n in lower]
    assert len(idx)==len(set(idx))==15 and list(env.robot_config.dof_names)==list(env.simulator.dof_names)
    joint=torch.as_tensor(idx,device=ids.device)
    limits=env.torque_limits[joint]
    assert torch.isfinite(limits).all() and (limits>0).all()
    term=env.action_manager.get_term('joint_control')
    assert env._substep_foot_force_norms.shape==(env.num_envs,10,2)
    stats={k:torch.zeros(4,device=ids.device,dtype=torch.float64) for k in (T,F)}
    counts={T:0,F:0}
    spec=dict(name=NAME,additional_cost_weights=WEIGHT,original_weights=PARENT,lower=lower,
            duration_ratio=[.85,.95],force_N=[400,470],cohorts={T:0,F:2},
            n={k:int(mask.sum()) for k,mask in masks.items()},
            trainer_sha=sha(__file__),duration_sha=sha(HERE/'duration_term.py'),
            note='Training-only additions before the original curriculum and time scaling. Resume via this trainer.')
    for k in (T,F):
        assert rm.get_term_cfg(k).weight==PARENT[k] and rm._term_names.count(k)==1
        original=rm._term_funcs[k]
        assert original.__name__==k
        def with_cost(env, *args, _key=k, _orig=original, **kwargs):
            raw=_orig(env,*args,**kwargs)
            if env._substep_ff_cursor!=10:raise RuntimeError('incomplete contact substeps')
            if _key==T:
                c=duration_cost(term.torques_substep.index_select(2,joint),limits)
            else:
                c=force_cost(env._substep_foot_force_norms)
            add=c*masks[_key]
            result=raw+add*(WEIGHT[_key]/PARENT[_key])
            assert result.shape==raw.shape==(len(ids),)
            counts[_key]+=1
            with torch.no_grad():
                stats[_key].add_(torch.stack((raw.sum(),add.sum(),(add>0).sum(),result.sum())))
            return result
        rm._term_funcs[k]=with_cost
    if log_dir is not None:
        (Path(log_dir)/'run3d_costs.json').write_text(json.dumps(spec,indent=2))
    print('RUN3D_CONFIG',json.dumps(spec),flush=True)
    def audit(min_steps):
        assert counts[T]==counts[F] and counts[T]>=min_steps,counts
        result={}
        for k,s in stats.items():
            assert torch.isfinite(s).all()
            raw,add,hits,combined=s.tolist()
            assert hits>0 and add>0,(k,hits,add)
            assert abs(combined-raw-add*WEIGHT[k]/PARENT[k])<1e-5*max(1,combined)
            result[k]=dict(calls=counts[k],active_env_ticks=int(hits),raw_sum=raw,additional_sum=add,combined_sum=combined)
        print('RUN3D_LIVE_OK',json.dumps(result),flush=True)
        if log_dir is not None:
            (Path(log_dir)/'run3d_actual.json').write_text(json.dumps(result,indent=2))
    return audit

def main():
    parser=argparse.ArgumentParser()
    group=parser.add_mutually_exclusive_group(required=True)
    for mode in ('dry-run','preflight-only','train'):group.add_argument('--'+mode,action='store_true')
    args=parser.parse_args()
    if not args.dry_run:
        import isaacgym
    import train_dr_teachers as parent
    cfg=config()
    if args.dry_run:
        print('RUN3D_DRY_OK',cfg.training.name,cfg.training.checkpoint,WEIGHT)
        return
    from holosoma.train_agent import train
    parent.validate_preflight(cfg)
    parent.install_training_substep_delay_wrapper(default_delay_ticks=10,max_delay_ticks=20)
    parent.install_relative_checkpoint_patch(
        save_deltas=(50,100),run2_controls=True,preflight_only=args.preflight_only,
        actor_lr_lower=1e-5,actor_lr_upper=2.5e-6,critic_lr=3e-5,ankle_scale_ramp=False,
        dr500_r3_schedule=True,fixed_full_dr_alpha=True,enable_nonfoot_substep_hook=True,
        nonfoot_train_weight=0.,enable_reset_ee_mask=True,enable_ee_reset_telemetry=True)
    from holosoma.agents.ppo.ppo_ma import PPOMultiActorCritic
    learn=PPOMultiActorCritic.learn
    completed=[]
    def learn_d(self):
        audit=install_costs(self.env,self.log_dir)
        learn(self)
        audit(20 if args.preflight_only else 2400)
        completed.append(True)
    PPOMultiActorCritic.learn=learn_d
    train(cfg)
    assert completed==[True]
    print('RUN3D_PREFLIGHT_OK' if args.preflight_only else 'RUN3D_TRAIN_OK',flush=True)
if __name__=='__main__':main()
