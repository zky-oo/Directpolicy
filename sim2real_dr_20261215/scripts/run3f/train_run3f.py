"""Run 3F isolated teacher A/B trainer (exact +50 PPO updates from model_74998.pt).

Arms differ ONLY in the Clean-cohort (dr_cohort_id == 0) additive Run 3D
85%–95% substep torque duration_cost weight:
  - Arm A: clean_duration_add_weight = 0.0  (control)
  - Arm B: clean_duration_add_weight = -1.0 (treatment)

Shared: model_74998.pt (exact SHA256), run3c_ee_on reset fix, original
reference-end termination (NO h20s), 4096 envs, seed 20261215, 500 Hz / decimation 10,
fixed full-alpha CorrelatedHarshCohortRandomizer (rfi_lim=0.08), original
limits_lower_body_torque_substep (-1.5) and penalty_feet_contact_forces_substep (-0.025).
Never touches formal scripts, weights, holdout, DP, or hardware.
"""
from __future__ import annotations

import argparse
from dataclasses import replace
import hashlib
import json
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
SCRIPTS_DIR = HERE.parent
RUN3D_DIR = SCRIPTS_DIR / "run3d"
for _p in (str(SCRIPTS_DIR), str(RUN3D_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

BASE_CKPT = "/data/g1_stairs_work/ref_runtime/rpl_training/data/models/stairs_up/20261016_222329/model_74998.pt"
EXPECTED_BASE_SHA256 = "e89febf95b6e35e7de1ee5cf82531b068db3a7d5603d0d8fb3eddb538cb1c7a5"
EXPECTED_DURATION_SHA256 = "962ccd1439091f7e5cc54c19df8bee59ab5ba53ef782b04da5dd3b513b842acd"

T = "limits_lower_body_torque_substep"
F = "penalty_feet_contact_forces_substep"
PARENT_WEIGHTS = {T: -1.5, F: -0.025}
EXACT_UPDATES = 50
EXPECTED_START_ITER = 74998
EXPECTED_SAVE_ITER = EXPECTED_START_ITER + EXACT_UPDATES - 1  # 75047

ARM_SPECS = {
    "a": {
        "name": "joint_stairs_dr_run3f_a_dur0",
        "clean_duration_add_weight": 0.0,
    },
    "b": {
        "name": "joint_stairs_dr_run3f_b_dur1",
        "clean_duration_add_weight": -1.0,
    },
}


def sha256_file(path: Path | str) -> str:
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def config(arm: str):
    if arm not in ARM_SPECS:
        raise ValueError(f"Unknown arm {arm!r}; expected one of {sorted(ARM_SPECS)}")
    import train_dr_teachers as parent

    cfg = parent.build_cfg_for_direction("joint", mode="run3c_ee_on")
    cfg = replace(
        cfg,
        training=replace(
            cfg.training,
            name=ARM_SPECS[arm]["name"],
            checkpoint=BASE_CKPT,
        ),
        algo=replace(
            cfg.algo,
            config=replace(
                cfg.algo.config,
                num_learning_iterations=EXACT_UPDATES,
                save_interval=EXACT_UPDATES,
            ),
        ),
    )

    # Hard assertions on shared invariants
    assert cfg.training.seed == 20261215, cfg.training.seed
    assert cfg.training.num_envs == 4096, cfg.training.num_envs
    assert cfg.algo.config.num_learning_iterations == EXACT_UPDATES
    assert cfg.algo.config.save_interval == EXACT_UPDATES
    assert cfg.training.checkpoint == BASE_CKPT
    assert sha256_file(cfg.training.checkpoint) == EXPECTED_BASE_SHA256
    assert cfg.reward.terms[T].weight == PARENT_WEIGHTS[T]
    assert cfg.reward.terms[F].weight == PARENT_WEIGHTS[F]
    assert cfg.reward.terms[T].ma_reward_group == "lower_body"
    assert cfg.reward.terms[F].ma_reward_group == "lower_body"
    assert cfg.reward.terms[T].func == "dr_custom_terms:" + T
    assert cfg.reward.terms[F].func == "dr_custom_terms:" + F
    assert cfg.curriculum.setup_terms["domain_rand_scale_curriculum"].params["enabled"] is False
    assert cfg.curriculum.setup_terms["penalty_curriculum"].params["enabled"] is False
    assert float(cfg.simulator.config.sim.fps) == 500.0
    assert int(cfg.simulator.config.sim.control_decimation) == 10
    mix = cfg.terrain.terrain_term.terrain_config
    assert float(mix["stairs_up"]) == 0.5 and float(mix["stairs_down"]) == 0.5, mix
    # Original reference-end termination must remain active (no h20s override)
    assert sorted(cfg.termination.terms) == ["gravity", "low_height", "motion_end", "timeout"], sorted(
        cfg.termination.terms
    )
    return cfg


def install_run3f_cost(env, arm: str, log_dir: Path | str | None, *, rm_override=None):
    """Wrap ONLY limits_lower_body_torque_substep on reward_manager; leave F untouched."""
    if arm not in ARM_SPECS:
        raise ValueError(f"Unknown arm {arm!r}")
    dur_path = RUN3D_DIR / "duration_term.py"
    dur_sha = sha256_file(dur_path)
    assert dur_sha == EXPECTED_DURATION_SHA256, f"duration_term.py SHA mismatch: {dur_sha}"

    import torch
    from duration_term import duration_cost

    rm = env.reward_manager if rm_override is None else rm_override
    ids = env._dr_cohort_ids
    assert ids.shape == (env.num_envs,) and torch.all((ids >= 0) & (ids <= 2))
    clean_mask = ids == 0
    assert clean_mask.any(), "Clean cohort (id == 0) must be non-empty"

    lower = list(env.robot_config.lower_dof_names)
    idx = [env.simulator.dof_names.index(n) for n in lower]
    assert len(idx) == len(set(idx)) == 15 and list(env.robot_config.dof_names) == list(env.simulator.dof_names)
    assert idx == list(range(15)), f"Unexpected lower joint indices: {idx}"
    joint = torch.as_tensor(idx, device=ids.device)
    limits = env.torque_limits[joint]
    assert torch.isfinite(limits).all() and (limits > 0).all()

    term = env.action_manager.get_term("joint_control")
    assert rm.get_term_cfg(T).weight == PARENT_WEIGHTS[T] and rm._term_names.count(T) == 1
    assert rm.get_term_cfg(F).weight == PARENT_WEIGHTS[F] and rm._term_names.count(F) == 1

    w_add = float(ARM_SPECS[arm]["clean_duration_add_weight"])
    parent_w = float(PARENT_WEIGHTS[T])
    ratio_scale = w_add / parent_w  # 0.0 for Arm A, +2/3 for Arm B

    original = rm._term_funcs[T]
    assert original.__name__ == T, f"Unexpected original func name: {original.__name__}"

    stats = torch.zeros(4, device=ids.device, dtype=torch.float64)
    counts = [0]

    spec = {
        "arm": arm,
        "name": ARM_SPECS[arm]["name"],
        "start_checkpoint": BASE_CKPT,
        "start_checkpoint_sha256": EXPECTED_BASE_SHA256,
        "duration_term_path": str(dur_path),
        "duration_term_sha256": dur_sha,
        "trainer_sha256": sha256_file(__file__),
        "wrapped_term": T,
        "untouched_force_term": F,
        "parent_weights": PARENT_WEIGHTS,
        "clean_duration_add_weight": w_add,
        "duration_ratio_range": [0.85, 0.95],
        "cohort_id": 0,
        "clean_count": int(clean_mask.sum().item()),
        "lower_dof_names": lower,
        "exact_updates": EXACT_UPDATES,
        "note": "Training-only Clean 85%-95% duration_cost wrapper before weight * dt scaling. Force term untouched.",
    }

    def with_run3f_cost(env_in, *args, _orig=original, _ratio=ratio_scale, _mask=clean_mask, **kwargs):
        raw = _orig(env_in, *args, **kwargs)
        if env_in._substep_ff_cursor != 10:
            raise RuntimeError(f"incomplete contact substeps: cursor={env_in._substep_ff_cursor}")
        c = duration_cost(term.torques_substep.index_select(2, joint), limits)
        add = c * _mask
        result = raw + add * _ratio if _ratio != 0.0 else raw
        assert result.shape == raw.shape == (len(ids),)
        counts[0] += 1
        with torch.no_grad():
            stats.add_(torch.stack((raw.sum(), add.sum(), (add > 0).sum(), result.sum())))
        return result

    rm._term_funcs[T] = with_run3f_cost
    if log_dir is not None:
        (Path(log_dir) / "run3f_costs.json").write_text(json.dumps(spec, indent=2) + "\n")
    print("RUN3F_CONFIG", json.dumps(spec), flush=True)

    def audit(min_steps: int, extra: dict | None = None) -> dict:
        assert counts[0] >= min_steps, f"Insufficient calls: {counts[0]} < {min_steps}"
        assert torch.isfinite(stats).all(), f"Nonfinite cost stats: {stats}"
        raw_s, add_s, hits_s, comb_s = stats.tolist()
        assert hits_s > 0 and add_s > 0, (arm, hits_s, add_s)
        if w_add == 0.0:
            assert comb_s == raw_s, f"Arm A must leave T unmodified: {comb_s} != {raw_s}"
        else:
            expected_comb = raw_s + add_s * ratio_scale
            assert abs(comb_s - expected_comb) < 1e-5 * max(1.0, abs(expected_comb)), (comb_s, expected_comb)
        out = {
            "arm": arm,
            "name": ARM_SPECS[arm]["name"],
            "clean_duration_add_weight": w_add,
            "calls": int(counts[0]),
            "active_env_ticks": int(hits_s),
            "raw_sum": raw_s,
            "clean_duration_cost_sum": add_s,
            "combined_sum": comb_s,
        }
        if extra:
            out.update(extra)
        if log_dir is not None:
            (Path(log_dir) / "run3f_actual.json").write_text(json.dumps(out, indent=2) + "\n")
        print("RUN3F_LIVE_OK", json.dumps(out), flush=True)
        return out

    return audit


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--arm", required=True, choices=sorted(ARM_SPECS))
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--dry-run", action="store_true")
    group.add_argument("--train", action="store_true")
    args = parser.parse_args()

    if not args.dry_run:
        import isaacgym  # noqa: F401
    import train_dr_teachers as parent

    cfg = config(args.arm)
    if args.dry_run:
        print(
            json.dumps({
                "status": "RUN3F_DRY_OK",
                "arm": args.arm,
                "name": cfg.training.name,
                "checkpoint": cfg.training.checkpoint,
                "checkpoint_sha256": EXPECTED_BASE_SHA256,
                "duration_term_sha256": sha256_file(RUN3D_DIR / "duration_term.py"),
                "clean_duration_add_weight": ARM_SPECS[args.arm]["clean_duration_add_weight"],
                "num_envs": int(cfg.training.num_envs),
                "seed": int(cfg.training.seed),
                "num_learning_iterations": int(cfg.algo.config.num_learning_iterations),
                "save_interval": int(cfg.algo.config.save_interval),
                "expected_save_iter": EXPECTED_SAVE_ITER,
            })
        )
        return

    from holosoma.train_agent import train
    from holosoma.agents.ppo.ppo_ma import PPOMultiActorCritic

    parent.validate_preflight(cfg)
    parent.install_training_substep_delay_wrapper(default_delay_ticks=10, max_delay_ticks=20)
    parent.install_relative_checkpoint_patch(
        save_deltas=(EXACT_UPDATES,),
        run2_controls=True,
        preflight_only=False,
        actor_lr_lower=1.0e-5,
        actor_lr_upper=2.5e-6,
        critic_lr=3.0e-5,
        ankle_scale_ramp=False,
        dr500_r3_schedule=True,
        fixed_full_dr_alpha=True,
        enable_nonfoot_substep_hook=True,
        nonfoot_train_weight=0.0,
        enable_reset_ee_mask=True,
        enable_ee_reset_telemetry=True,
    )

    orig_learn = PPOMultiActorCritic.learn
    orig_train_step = PPOMultiActorCritic._training_step
    ppo_updates = [0]
    completed = []

    def counted_train_step(self, *ts_args, **ts_kwargs):
        ppo_updates[0] += 1
        return orig_train_step(self, *ts_args, **ts_kwargs)

    def learn_f(self):
        start_iter = int(self.current_learning_iteration)
        assert start_iter == EXPECTED_START_ITER, f"Unexpected start_iter={start_iter} != {EXPECTED_START_ITER}"
        audit = install_run3f_cost(self.env, args.arm, self.log_dir)
        orig_learn(self)
        assert ppo_updates[0] == EXACT_UPDATES, f"Expected exactly {EXACT_UPDATES} PPO updates, got {ppo_updates[0]}"
        manifest_p = Path(self.log_dir) / "checkpoints_manifest.json"
        manifest = json.loads(manifest_p.read_text())
        assert set(manifest["checkpoints"].keys()) == {f"+{EXACT_UPDATES}"}, manifest["checkpoints"]
        cp_info = manifest["checkpoints"][f"+{EXACT_UPDATES}"]
        assert int(cp_info["abs_iter"]) == EXPECTED_SAVE_ITER, cp_info
        assert int(cp_info["delta_iters"]) == EXACT_UPDATES, cp_info
        audit(
            EXACT_UPDATES * 24,
            extra={
                "start_iter": start_iter,
                "ppo_updates_completed": int(ppo_updates[0]),
                "saved_checkpoint": cp_info,
            },
        )
        completed.append(True)

    PPOMultiActorCritic._training_step = counted_train_step
    PPOMultiActorCritic.learn = learn_f
    train(cfg)
    assert completed == [True]
    print(f"RUN3F_TRAIN_OK arm={args.arm}", flush=True)


if __name__ == "__main__":
    main()
