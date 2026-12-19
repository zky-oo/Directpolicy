"""Run 3E. Single-variable short training on top of Run 3D: 20s horizon + motion_end disabled.

Reuses train_dr_teachers and run3d (read-only) for config, reset/PPO/checkpoint path and
duration/force costs. Horizon and termination changes are applied in this trainer only.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from dataclasses import replace
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
sys.path.insert(0, str(HERE.parent / "run3d"))

import train_run3d as run3d  # noqa: E402

NAME = "joint_stairs_dr_run3e_h20s"
HORIZON_S = 20.0
HORIZON_STEPS = 1000


def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def config():
    import train_dr_teachers as parent

    cfg = run3d.config()
    assert sorted(cfg.termination.terms) == ["gravity", "low_height", "motion_end", "timeout"], sorted(
        cfg.termination.terms
    )
    assert "motion_end" in cfg.termination.terms
    terms = dict(cfg.termination.terms)
    terms.pop("motion_end")
    termination = replace(cfg.termination, terms=terms)
    assert "motion_end" not in termination.terms, sorted(termination.terms)
    sim = replace(cfg.simulator.config.sim, max_episode_length_s=HORIZON_S)
    assert float(sim.max_episode_length_s) == HORIZON_S
    simulator = replace(cfg.simulator, config=replace(cfg.simulator.config, sim=sim))
    cfg = replace(
        cfg,
        training=replace(cfg.training, name=NAME),
        termination=termination,
        simulator=simulator,
    )
    assert cfg.training.name == NAME
    assert "motion_end" not in cfg.termination.terms, sorted(cfg.termination.terms)
    assert float(cfg.simulator.config.sim.max_episode_length_s) == HORIZON_S
    assert sha(cfg.training.checkpoint) == parent.EXPECTED_R3_200_SHA256
    assert int(cfg.training.num_envs) == 4096
    assert int(cfg.algo.config.num_learning_iterations) == 100
    assert int(cfg.algo.config.save_interval) == 50
    return cfg


def main():
    parser = argparse.ArgumentParser()
    group = parser.add_mutually_exclusive_group(required=True)
    for mode in ("dry-run", "preflight-only", "train"):
        group.add_argument("--" + mode, action="store_true")
    args = parser.parse_args()
    if not args.dry_run:
        import isaacgym  # noqa: F401
    import train_dr_teachers as parent

    cfg = config()
    if args.dry_run:
        print(
            "RUN3E_DRY_OK",
            cfg.training.name,
            cfg.training.checkpoint,
            "motion_end_disabled=" + str("motion_end" not in cfg.termination.terms),
            "max_episode_length_s=" + str(float(cfg.simulator.config.sim.max_episode_length_s)),
            flush=True,
        )
        return
    from holosoma.train_agent import train

    parent.validate_preflight(cfg)
    parent.install_training_substep_delay_wrapper(default_delay_ticks=10, max_delay_ticks=20)
    parent.install_relative_checkpoint_patch(
        save_deltas=(50, 100),
        run2_controls=True,
        preflight_only=args.preflight_only,
        actor_lr_lower=1e-5,
        actor_lr_upper=2.5e-6,
        critic_lr=3e-5,
        ankle_scale_ramp=False,
        dr500_r3_schedule=True,
        fixed_full_dr_alpha=True,
        enable_nonfoot_substep_hook=True,
        nonfoot_train_weight=0.0,
        enable_reset_ee_mask=True,
        enable_ee_reset_telemetry=True,
    )
    from holosoma.agents.ppo.ppo_ma import PPOMultiActorCritic

    learn = PPOMultiActorCritic.learn
    completed = []
    run3d_trainer_sha = sha(HERE.parent / "run3d" / "train_run3d.py")

    def learn_e(self):
        env = self.env
        assert "motion_end" not in env.termination_manager._term_names, env.termination_manager._term_names
        assert "motion_end" not in env.termination_manager.cfg.terms, sorted(env.termination_manager.cfg.terms)
        env.max_episode_length_s = HORIZON_S
        env.max_episode_length = int(round(HORIZON_S / float(env.dt)))
        assert int(env.max_episode_length) == HORIZON_STEPS, env.max_episode_length
        assert float(env.max_episode_length_s) == HORIZON_S, env.max_episode_length_s
        print(
            "RUN3E_HORIZON_OK max_episode_length_s=%.3f max_episode_length=%d"
            % (float(env.max_episode_length_s), int(env.max_episode_length)),
            flush=True,
        )
        if self.is_main_process and self.log_dir is not None:
            horizon = {
                "max_episode_length_s": float(env.max_episode_length_s),
                "max_episode_length": int(env.max_episode_length),
                "motion_end_disabled": True,
                "train_sha": sha(__file__),
                "parent_ckpt": str(cfg.training.checkpoint),
                "parent_sha": sha(cfg.training.checkpoint),
                "run3d_trainer_sha": run3d_trainer_sha,
            }
            assert horizon["max_episode_length"] == HORIZON_STEPS
            assert abs(horizon["max_episode_length_s"] - HORIZON_S) < 1e-9
            (Path(self.log_dir) / "run3e_horizon.json").write_text(json.dumps(horizon, indent=2))
        audit = run3d.install_costs(self.env, self.log_dir)
        learn(self)
        audit(20 if args.preflight_only else 2400)
        completed.append(True)

    PPOMultiActorCritic.learn = learn_e
    train(cfg)
    assert completed == [True]
    print("RUN3E_PREFLIGHT_OK" if args.preflight_only else "RUN3E_TRAIN_OK", flush=True)


if __name__ == "__main__":
    main()
