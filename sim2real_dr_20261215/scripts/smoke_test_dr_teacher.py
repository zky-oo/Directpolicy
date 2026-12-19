"""Node 1 Smoke Test: Verify all Stage 1 DR switches, resets, physics effects, 50 Hz delays, and rewards."""
from __future__ import annotations

import argparse
from dataclasses import replace
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
from types import SimpleNamespace

REF_DIR = "/data/g1_stairs_work/ref_runtime"
HOLOSOMA_DIR = "/data/g1_stairs_work/ref_runtime/thirdparty/holosoma/src/holosoma"
MULTI_SCRIPTS_DIR = "/data/g1_stairs_work/multiskill_20261206/scripts"
DR_SCRIPTS_DIR = "/data/g1_stairs_work/sim2real_dr_20261215/scripts"
for _p in (DR_SCRIPTS_DIR, MULTI_SCRIPTS_DIR, HOLOSOMA_DIR, REF_DIR):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from train_dr_teachers import (  # noqa: E402
    ACCEPTED_CKPTS,
    EXPECTED_TEACHER_SHA256,
    build_stairs_dr_experiment,
    sha256_file,
)

CKPT_PATH = ACCEPTED_CKPTS["g1_29dof_rpl_expert_stairs_down_dr"]
OUT_JSON = Path("/data/g1_stairs_work/sim2real_dr_20261215/logs/smoke_test.json")
TMP_LOG_DIR = Path("/data/g1_stairs_work/sim2real_dr_20261215/logs/smoke_tmp")


def list_allclose(actual: list[float], expected: list[float], atol: float = 1e-6) -> bool:
    return len(actual) == len(expected) and all(abs(float(a) - float(b)) <= atol for a, b in zip(actual, expected))


def query_gpu_status(target_gpu: int) -> dict:
    raw = subprocess.check_output(
        [
            "nvidia-smi",
            "--query-gpu=index,name,memory.used,memory.total,utilization.gpu",
            "--format=csv,noheader,nounits",
        ],
        text=True,
    )
    gpus = []
    target_info = None
    for line in raw.strip().splitlines():
        idx_s, name, mem_used_s, mem_tot_s, util_s = [x.strip() for x in line.split(",")]
        info = {
            "index": int(idx_s),
            "name": name,
            "memory_used_mib": int(mem_used_s),
            "memory_total_mib": int(mem_tot_s),
            "utilization_gpu_pct": int(util_s),
        }
        gpus.append(info)
        if info["index"] == target_gpu:
            target_info = info
    if target_info is None:
        raise RuntimeError(f"Target GPU {target_gpu} not found in nvidia-smi output: {gpus}")
    return {"target_gpu": target_info, "all_gpus": gpus}


def run_cpu_unit_test() -> dict:
    """CPU-only verification of Issues #1-#5 without IsaacGym or CUDA."""
    import torch
    from holosoma.managers.action.terms.joint_control import JointPositionActionTerm as Joint
    from holosoma.managers.randomization.terms import locomotion as dr
    import dr_custom_terms

    cfg = build_stairs_dr_experiment("g1_29dof_rpl_expert_stairs_down_dr", {"stairs_up": 0.0, "stairs_down": 1.0})

    # Issue #5 pinned defaults check
    assert cfg.training.checkpoint == CKPT_PATH
    assert Path(cfg.training.checkpoint).is_file()
    assert sha256_file(Path(cfg.training.checkpoint)) == EXPECTED_TEACHER_SHA256
    assert int(cfg.algo.config.num_learning_iterations) == 1000
    assert int(cfg.algo.config.save_interval) == 250
    assert str(cfg.logger.base_dir) == "/data/g1_stairs_work/sim2real_dr_20261215/teachers"

    # Issue #1 deferred dof_pos_bias startup + full reset + partial reset non-accumulation
    num_envs, num_dof = 4, 29
    sim_ns = SimpleNamespace(
        simulator_config=SimpleNamespace(sim=SimpleNamespace(control_decimation_steps=4)),
        dof_vel=torch.zeros(7, 29),
    )
    env_ns = SimpleNamespace(
        device="cpu",
        num_dof=num_dof,
        num_envs=num_envs,
        robot_config=cfg.robot,
        _randomize_ctrl_delay=False,
        _pending_torque_rfi=(False, 0.0),
        simulator=sim_ns,
    )
    r = cfg.randomization
    bias_term = dr_custom_terms.DeferredDofPosBiasRandomizer(r.setup_terms["setup_dof_pos_bias"], env_ns)
    fixed_draw = torch.tensor([[0.012 if j % 2 == 0 else -0.011 for j in range(num_dof)] for _ in range(num_envs)])
    bias_term.setup(SimpleNamespace(draw=lambda *a, **kw: fixed_draw.clone()))
    assert not hasattr(env_ns, "default_dof_pos_base"), "setup must succeed before default_dof_pos_base exists"

    # Simulate _init_buffers() running afterwards
    env_ns.default_dof_pos_base = torch.zeros(1, num_dof, dtype=torch.float32)
    env_ns.default_dof_pos = env_ns.default_dof_pos_base.repeat(num_envs, 1).clone()
    bias_term.reset(None, None)
    after_first = env_ns.default_dof_pos.clone()
    assert float(after_first.abs().max()) <= 0.015 + 1e-6 and float(after_first.abs().max()) > 0.005

    # Simulate reset_all() wiping default_dof_pos back to base + partial reset of envs [0, 2]
    env_ns.default_dof_pos = env_ns.default_dof_pos_base.repeat(num_envs, 1).clone()
    bias_term.reset(torch.tensor([0, 2]), None)
    assert torch.allclose(env_ns.default_dof_pos[[0, 2]], after_first[[0, 2]])
    assert torch.allclose(env_ns.default_dof_pos[[1, 3]], torch.zeros(2, num_dof))
    # Re-resetting [0, 2] must NOT accumulate
    bias_term.reset(torch.tensor([0, 2]), None)
    assert torch.allclose(env_ns.default_dof_pos[[0, 2]], after_first[[0, 2]])

    # Issue #2 torque RFI survives setup -> Joint.setup -> reset_terms[configure_torque_rfi]
    dr.setup_torque_rfi(env_ns, None, **r.setup_terms["setup_torque_rfi"].params)
    j = Joint.__new__(Joint)
    j.env, j._action_dim = env_ns, num_dof
    j._rfi_lim_scale = torch.ones(num_envs, num_dof)
    j._rfi_lim = 0.0
    j._randomize_torque_rfi = False
    j._kp_scale = torch.ones(num_envs, num_dof)
    j._kd_scale = torch.ones(num_envs, num_dof)
    j.p_gains = torch.ones(num_dof) * 100.0
    j.d_gains = torch.ones(num_dof) * 2.0
    j.action_scales = torch.ones(num_dof) * 0.25
    env_ns.torque_limits = torch.ones(num_dof) * 100.0
    env_ns.action_manager = SimpleNamespace(get_term=lambda name: j)
    enabled, rfi_lim = env_ns._pending_torque_rfi
    j.configure_torque_rfi(enabled=enabled, rfi_lim=rfi_lim)
    env_ns._pending_torque_rfi = (False, 0.0)
    st = SimpleNamespace(enable_rfi_lim=True)
    env_ns.randomization_manager = SimpleNamespace(get_state=lambda name: st)
    dr.configure_torque_rfi(env_ns, torch.arange(num_envs), sampler=None, **r.reset_terms["configure_torque_rfi"].params)
    assert j._randomize_torque_rfi is True and abs(j._rfi_lim - 0.08) < 1e-6 and st.enable_rfi_lim is True

    # Issue #3 float32 tolerance check
    push_f32 = torch.tensor(r.setup_terms["push_randomizer_state"].params["max_push_vel"], dtype=torch.float32).tolist()
    assert list_allclose(push_f32, [0.45, 0.45], atol=1e-6)

    # Issue #4 soft leg velocity penalty onset=14.5 rad/s, max_excess=4.0
    vel_test = torch.tensor([14.0, 14.5, 15.0, 16.0, 18.0, 19.16, 25.0])
    sim_ns.dof_vel[:, 5] = vel_test  # left ankle roll
    soft_vals = dr_custom_terms.limits_lower_body_dof_vel_soft(env_ns, vel_threshold=14.5, max_excess=4.0).tolist()
    expected_soft = [0.0, 0.0, 0.5, 1.5, 3.5, 4.0, 4.0]
    assert list_allclose(soft_vals, expected_soft, atol=1e-5), (soft_vals, expected_soft)

    result = {
        "cpu_unit_test": "PASS",
        "cuda_initialized": bool(torch.cuda.is_initialized()),
        "issue1_deferred_bias_ok": True,
        "issue2_cross_reset_rfi_ok": True,
        "issue3_push_f32_tol_ok": True,
        "issue4_soft_vel_vals": [round(x, 4) for x in soft_vals],
        "issue5_pinned_defaults_ok": True,
    }
    print(json.dumps(result, indent=2))
    return result


def run_gpu_smoke_test() -> None:
    cuda_vis = os.environ.get("CUDA_VISIBLE_DEVICES", "0")
    target_gpu = int(cuda_vis.split(",")[0])
    gpu_report = query_gpu_status(target_gpu)
    tgt = gpu_report["target_gpu"]
    assert tgt["memory_used_mib"] < 500, f"Selected GPU {target_gpu} not idle (mem={tgt[memory_used_mib]} MiB)"
    assert tgt["utilization_gpu_pct"] == 0, f"Selected GPU {target_gpu} busy (util={tgt[utilization_gpu_pct]}%)"

    if TMP_LOG_DIR.exists():
        shutil.rmtree(TMP_LOG_DIR)
    TMP_LOG_DIR.mkdir(parents=True, exist_ok=True)

    cfg = build_stairs_dr_experiment(
        "g1_29dof_rpl_expert_stairs_down_dr",
        {"stairs_up": 0.0, "stairs_down": 1.0},
    )
    cfg = replace(
        cfg,
        training=replace(
            cfg.training,
            project="sim2real_dr_20261215_smoke",
            name="smoke_stairs_down_dr",
            checkpoint=CKPT_PATH,
            headless=True,
            export_onnx=False,
        ),
        algo=replace(
            cfg.algo,
            config=replace(
                cfg.algo.config,
                num_learning_iterations=2,
                save_interval=999999,
            ),
        ),
        logger=replace(cfg.logger, type="disabled"),
    )

    from holosoma.config_types.env import get_tyro_env_config
    from holosoma.train_agent import TrainingContext, configure_multi_gpu, get_device
    from holosoma.utils.common import seeding
    from holosoma.utils.helpers import get_class
    import dr_custom_terms

    env = None
    report: dict = {"gpu": gpu_report, "checkpoint": CKPT_PATH}
    with TrainingContext(cfg):
        import torch

        distributed_conf = configure_multi_gpu()
        device = get_device(cfg, distributed_conf)
        seeding(cfg.training.seed, torch_deterministic=cfg.training.torch_deterministic)

        tyro_env_config = get_tyro_env_config(cfg)
        env = get_class(cfg.env_class)(tyro_env_config, device=device)

        tracked_terms = (
            "limits_lower_body_dof_vel",
            "limits_lower_body_dof_vel_soft",
            "limits_lower_body_torque",
            "penalty_feet_contact_forces",
            "tracking_lin_vel_x",
        )
        step_stats: dict[str, list[float]] = {k: [] for k in tracked_terms}
        step_nonzero_frac: dict[str, list[float]] = {k: [] for k in tracked_terms}
        step_max: dict[str, float] = {k: 0.0 for k in tracked_terms}
        orig_compute = env.reward_manager.compute

        def wrapped_compute(dt: float):
            prev = {k: env.reward_manager.episode_sums[k].detach().clone() for k in tracked_terms}
            out = orig_compute(dt)
            for k in tracked_terms:
                delta = (env.reward_manager.episode_sums[k] - prev[k]).abs()
                step_stats[k].append(float(delta.mean().item()))
                step_nonzero_frac[k].append(float((delta > 0.0).float().mean().item()))
                step_max[k] = max(step_max[k], float(delta.max().item()))
            return out

        env.reward_manager.compute = wrapped_compute

        algo_class = get_class(cfg.algo._target_)
        algo = algo_class(
            device=device,
            env=env,
            config=cfg.algo.config,
            log_dir=TMP_LOG_DIR,
            multi_gpu_cfg=distributed_conf,
        )
        algo.setup()
        algo.attach_checkpoint_metadata(cfg, None)
        algo.load(CKPT_PATH)
        algo.learn()

        # 1. Inspect runtime DR state right after 2 PPO iterations (which started with reset_all)
        act_state = env.randomization_manager.get_state("actuator_randomizer_state")
        push_state = env.randomization_manager.get_state("push_randomizer_state")
        jc = env.action_manager.get_term("joint_control")

        kp_scale = act_state.kp_scale_tensor.detach().cpu()
        kd_scale = act_state.kd_scale_tensor.detach().cpu()
        rfi_scale = act_state.rfi_lim_scale_tensor.detach().cpu()
        delay_idx = env.action_delay_idx.detach().cpu()
        unique_delays = sorted(int(x) for x in torch.unique(delay_idx).tolist())

        # 2. Cross-reset dof_pos_bias & torque RFI verification (full + partial reset)
        # Use torch.inference_mode() to match PPOMultiAgent._rollout_step tensor mode.
        with torch.inference_mode():
            bias_after_learn = (env.default_dof_pos - env.default_dof_pos_base).detach().cpu()
            other_before = env.default_dof_pos[2:].detach().cpu().clone()
            partial_ids = torch.tensor([0, 1], device=device, dtype=torch.long)
            env.reset_envs_idx(partial_ids)
            bias_after_partial = (env.default_dof_pos - env.default_dof_pos_base).detach().cpu()
            other_after = env.default_dof_pos[2:].detach().cpu()

        bias_non_accum = bool(torch.allclose(bias_after_partial[:2], bias_after_learn[:2], atol=1e-6))
        bias_other_untouched = bool(torch.allclose(other_before, other_after, atol=1e-6))
        bias_max_abs = float(bias_after_partial.abs().max().item())

        rfi_enabled_after_partial = bool(getattr(jc, "_randomize_torque_rfi", False))
        rfi_lim_after_partial = float(getattr(jc, "_rfi_lim", -1.0))
        act_rfi_enabled_after_partial = bool(act_state.enable_rfi_lim)

        # Unsaturated action torque residual test: compare stochastic _compute_torques(0) with RFI on vs off
        with torch.inference_mode():
            zero_act = torch.zeros(env.num_envs, env.num_dof, device=device)
            tau_a = jc._compute_torques(zero_act).detach().cpu()
            jc._randomize_torque_rfi = False
            tau_det = jc._compute_torques(zero_act).detach().cpu()
            jc._randomize_torque_rfi = rfi_enabled_after_partial
            tau_rfi_residual_mean = float((tau_a - tau_det).abs().mean().item())
            tau_rfi_residual_max = float((tau_a - tau_det).abs().max().item())

            # 3. Controlled push physical effect check (force due event on first 64 envs, step once, check root vel)
            test_push_ids = torch.arange(64, device=device, dtype=torch.long)
            env.simulator.robot_root_states[test_push_ids, 7:9] = 0.0
            env.simulator.set_actor_root_state_tensor_robots(test_push_ids, env.simulator.robot_root_states)
            interval_steps = (push_state.push_interval_s[test_push_ids] / env.dt).to(torch.int)
            push_state.push_robot_counter[test_push_ids] = torch.clamp(interval_steps - 1, min=0)
            env.step({"actions": torch.zeros(env.num_envs, env.num_dof, device=device)})
            push_buf_mag = env.record_push_robot_vel_buf[test_push_ids].abs().detach().cpu()
            push_delta_max = float(push_buf_mag.max().item())
            push_delta_mean = float(push_buf_mag.mean().item())

        # 4. Rigid-body mass readback from IsaacGym across 64 envs
        gym = env.simulator.gym
        body_list = env.simulator._body_list
        pelvis_idx = body_list.index("pelvis")
        link_names = [n for n in (env.robot_config.randomize_link_body_names or []) if n in body_list]
        link_idx = body_list.index(link_names[0]) if link_names else pelvis_idx
        sample_n = min(64, env.num_envs)
        pelvis_masses = []
        link_masses = []
        for eid in range(sample_n):
            props = gym.get_actor_rigid_body_properties(env.simulator.envs[eid], env.simulator.robot_handles[eid])
            pelvis_masses.append(float(props[pelvis_idx].mass))
            link_masses.append(float(props[link_idx].mass))
        pelvis_t = torch.tensor(pelvis_masses)
        link_t = torch.tensor(link_masses)

        # 5. Fixed-input unit check for soft leg velocity penalty on live env
        saved_vel = env.simulator.dof_vel[:7].clone()
        env.simulator.dof_vel[:7] = 0.0
        env.simulator.dof_vel[:7, 5] = torch.tensor([14.0, 14.5, 15.0, 16.0, 18.0, 19.16, 25.0], device=device)
        soft_unit = dr_custom_terms.limits_lower_body_dof_vel_soft(env, vel_threshold=14.5, max_excess=4.0)[:7].detach().cpu().tolist()
        env.simulator.dof_vel[:7] = saved_vel
        soft_unit_ok = list_allclose(soft_unit, [0.0, 0.0, 0.5, 1.5, 3.5, 4.0, 4.0], atol=1e-4)

        push_max_vel_list = [float(x) for x in push_state._max_push_vel_tensor.detach().cpu().tolist()]
        metrics = {
            "domain_rand_scale": float(getattr(env, "domain_rand_scale", -1.0)),
            "use_domain_rand_scale_curriculum": bool(getattr(env, "use_domain_rand_scale_curriculum", True)),
            "reward_penalty_scale": float(getattr(env, "reward_penalty_scale", -1.0)),
            "kp_scale": {
                "mean": float(kp_scale.mean().item()),
                "std": float(kp_scale.std().item()),
                "min": float(kp_scale.min().item()),
                "max": float(kp_scale.max().item()),
            },
            "kd_scale": {
                "mean": float(kd_scale.mean().item()),
                "std": float(kd_scale.std().item()),
                "min": float(kd_scale.min().item()),
                "max": float(kd_scale.max().item()),
            },
            "rfi_lim_scale": {
                "mean": float(rfi_scale.mean().item()),
                "std": float(rfi_scale.std().item()),
                "min": float(rfi_scale.min().item()),
                "max": float(rfi_scale.max().item()),
            },
            "torque_rfi_enabled_after_partial_reset": rfi_enabled_after_partial,
            "torque_rfi_lim_after_partial_reset": rfi_lim_after_partial,
            "act_state_enable_rfi_lim_after_partial_reset": act_rfi_enabled_after_partial,
            "torque_rfi_residual_nm": {"mean": tau_rfi_residual_mean, "max": tau_rfi_residual_max},
            "dof_pos_bias_max_abs": bias_max_abs,
            "dof_pos_bias_std": float(bias_after_partial.std().item()),
            "dof_pos_bias_non_accumulating": bias_non_accum,
            "dof_pos_bias_unreset_untouched": bias_other_untouched,
            "action_delay_unique": unique_delays,
            "action_queue_len": int(jc.action_queue.shape[1]) if jc.action_queue is not None else 0,
            "env_dt_s": float(env.dt),
            "sim_dt_s": float(env.sim_dt),
            "push_enabled": bool(push_state.enabled),
            "push_max_vel": push_max_vel_list,
            "push_forced_due_delta_mps": {"mean": push_delta_mean, "max": push_delta_max},
            "randomize_link_mass": bool(getattr(env, "_randomize_link_mass", False)),
            "randomize_base_mass": bool(getattr(env, "_randomize_base_mass", False)),
            "pelvis_mass_sample64_kg": {
                "min": float(pelvis_t.min().item()),
                "max": float(pelvis_t.max().item()),
                "std": float(pelvis_t.std().item()),
            },
            "link_mass_sample64_kg": {
                "body": link_names[0] if link_names else "pelvis",
                "min": float(link_t.min().item()),
                "max": float(link_t.max().item()),
                "std": float(link_t.std().item()),
            },
            "soft_vel_unit_values": [round(x, 4) for x in soft_unit],
            "reward_abs_mean_over_steps": {k: (sum(v) / max(1, len(v))) for k, v in step_stats.items()},
            "reward_nonzero_env_frac_over_steps": {k: (sum(v) / max(1, len(v))) for k, v in step_nonzero_frac.items()},
            "reward_abs_max_over_steps": step_max,
        }

        config_checks = {
            "idle_gpu": tgt["memory_used_mib"] < 500 and tgt["utilization_gpu_pct"] == 0,
            "domain_rand_scale_is_1": abs(metrics["domain_rand_scale"] - 1.0) < 1e-6,
            "push_configured": metrics["push_enabled"] and list_allclose(push_max_vel_list, [0.45, 0.45], atol=1e-6),
            "action_delay_50hz_1_2": metrics["action_delay_unique"] == [1, 2]
            and metrics["action_queue_len"] == 3
            and abs(metrics["env_dt_s"] - 0.02) < 1e-5,
            "mass_randomizer_flags": metrics["randomize_link_mass"] and metrics["randomize_base_mass"],
            "soft_vel_unit_check": soft_unit_ok,
        }
        sampling_checks = {
            "kp_scale_active": metrics["kp_scale"]["std"] > 0.05
            and metrics["kp_scale"]["min"] >= 0.75 - 1e-5
            and metrics["kp_scale"]["max"] <= 1.10 + 1e-5,
            "kd_scale_active": metrics["kd_scale"]["std"] > 0.05
            and metrics["kd_scale"]["min"] >= 0.80 - 1e-5
            and metrics["kd_scale"]["max"] <= 1.25 + 1e-5,
            "rfi_lim_scale_active": metrics["rfi_lim_scale"]["std"] > 0.10
            and metrics["rfi_lim_scale"]["min"] >= 0.50 - 1e-5
            and metrics["rfi_lim_scale"]["max"] <= 1.50 + 1e-5,
            "dof_pos_bias_active": 0.005 < bias_max_abs <= 0.015 + 1e-5
            and bias_non_accum
            and bias_other_untouched,
            "torque_rfi_survives_resets": rfi_enabled_after_partial
            and abs(rfi_lim_after_partial - 0.08) < 1e-6
            and act_rfi_enabled_after_partial,
        }
        physics_effect_checks = {
            "torque_rfi_residual_nonzero": tau_rfi_residual_mean > 0.5 and tau_rfi_residual_max > 1.0,
            "push_forced_due_nonzero": 0.05 < push_delta_mean and push_delta_max <= 0.45 + 1e-4,
            "pelvis_mass_spread_verified": metrics["pelvis_mass_sample64_kg"]["std"] > 0.5
            and (metrics["pelvis_mass_sample64_kg"]["max"] - metrics["pelvis_mass_sample64_kg"]["min"]) > 2.5,
            "link_mass_spread_verified": metrics["link_mass_sample64_kg"]["std"] > 0.02,
            "limits_lower_body_torque_nonzero": metrics["reward_abs_mean_over_steps"]["limits_lower_body_torque"] > 0.0,
            "penalty_feet_contact_forces_nonzero": metrics["reward_abs_mean_over_steps"]["penalty_feet_contact_forces"] > 0.0,
        }

        all_passed = all(config_checks.values()) and all(sampling_checks.values()) and all(physics_effect_checks.values())
        report["metrics"] = metrics
        report["config_checks"] = config_checks
        report["sampling_checks"] = sampling_checks
        report["physics_effect_checks"] = physics_effect_checks
        report["all_passed"] = all_passed

        if env is not None and hasattr(env, "close"):
            env.close()

    OUT_JSON.parent.mkdir(parents=True, exist_ok=True)
    OUT_JSON.write_text(json.dumps(report, indent=2))
    if TMP_LOG_DIR.exists():
        shutil.rmtree(TMP_LOG_DIR)

    print(
        json.dumps(
            {
                "config_checks": config_checks,
                "sampling_checks": sampling_checks,
                "physics_effect_checks": physics_effect_checks,
                "all_passed": all_passed,
            },
            indent=2,
        )
    )
    if not all_passed:
        raise SystemExit("SMOKE TEST FAILED")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--cpu-unit-test", action="store_true", help="Run CPU-only unit checks for Issues #1-#5")
    args = ap.parse_args()
    if args.cpu_unit_test:
        run_cpu_unit_test()
    else:
        run_gpu_smoke_test()


if __name__ == "__main__":
    main()
