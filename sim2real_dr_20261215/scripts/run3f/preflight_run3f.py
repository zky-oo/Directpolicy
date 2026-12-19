"""Run 3F frozen preflight suite (CPU config diff + boundary tests + 4096-env GPU rollout).

NO optimizer updates are performed anywhere in this script. Actor and critic
parameters are SHA256-hashed before and after the GPU rollout to prove invariance.
"""
from __future__ import annotations

import argparse
from dataclasses import asdict, is_dataclass, replace
import hashlib
import json
from pathlib import Path
import sys
import time
from types import SimpleNamespace as Bag
from typing import Any, Dict, List

import numpy as np

HERE = Path(__file__).resolve().parent
SCRIPTS_DIR = HERE.parent
RUN3D_DIR = SCRIPTS_DIR / "run3d"
for _p in (str(SCRIPTS_DIR), str(RUN3D_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)


def _to_plain(obj: Any) -> Any:
    if is_dataclass(obj) and not isinstance(obj, type):
        return _to_plain(asdict(obj))
    if isinstance(obj, dict):
        return {str(k): _to_plain(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_to_plain(v) for v in obj]
    if isinstance(obj, Path):
        return str(obj)
    if isinstance(obj, (str, int, float, bool)) or obj is None:
        return obj
    return repr(obj)


def _diff_dicts(a: Any, b: Any, prefix: str = "") -> List[Dict[str, Any]]:
    diffs: List[Dict[str, Any]] = []
    if type(a) is not type(b):
        diffs.append({"path": prefix, "arm_a": a, "arm_b": b})
        return diffs
    if isinstance(a, dict):
        for k in sorted(set(a) | set(b)):
            p = f"{prefix}.{k}" if prefix else str(k)
            if k not in a or k not in b:
                diffs.append({"path": p, "arm_a": a.get(k, "<MISSING>"), "arm_b": b.get(k, "<MISSING>")})
            else:
                diffs.extend(_diff_dicts(a[k], b[k], p))
    elif isinstance(a, list):
        if len(a) != len(b):
            diffs.append({"path": prefix, "arm_a": a, "arm_b": b})
        else:
            for i, (va, vb) in enumerate(zip(a, b)):
                diffs.extend(_diff_dicts(va, vb, f"{prefix}[{i}]"))
    elif a != b:
        diffs.append({"path": prefix, "arm_a": a, "arm_b": b})
    return diffs


def run_cpu_preflight(out_dir: Path) -> Dict[str, Any]:
    import torch
    import train_run3f as tr
    from duration_term import duration_cost, test_duration_cost_cpu
    from holosoma.managers.reward.manager import MultiAgentRewardManager

    torch.set_num_threads(1)
    out_dir.mkdir(parents=True, exist_ok=True)

    # 1. Exact recursive config diff A vs B
    cfg_a = tr.config("a")
    cfg_b = tr.config("b")
    diffs = _diff_dicts(_to_plain(cfg_a), _to_plain(cfg_b))
    assert len(diffs) == 1 and diffs[0]["path"] == "training.name", f"Unexpected A vs B config diffs: {diffs}"

    # Verify original termination settings explicitly
    term_plain = _to_plain(cfg_a.termination) if hasattr(cfg_a, "termination") else None

    # 2. Duration cost standalone boundary tests
    test_duration_cost_cpu()

    # 3. MultiAgentRewardManager boundary replay across Clean(0), Moderate(1), Harsh(2)
    cohorts = torch.tensor([0, 1, 2, 0, 1, 2], dtype=torch.long)
    rc = cfg_a.robot
    n = len(cohorts)
    limits = torch.tensor(rc.dof_effort_limit_list, dtype=torch.float32)
    term = Bag(torques_substep=torch.zeros(n, 10, len(limits), dtype=torch.float32))
    env = Bag(
        _dr_cohort_ids=cohorts,
        num_envs=n,
        robot_config=rc,
        torque_limits=limits,
        device="cpu",
        simulator=Bag(dof_names=rc.dof_names),
        action_manager=Bag(get_term=lambda name: term),
        _substep_foot_force_norms=torch.zeros(n, 10, 2, dtype=torch.float32),
        _substep_ff_cursor=10,
    )
    r_sub = replace(cfg_a.reward, terms={k: cfg_a.reward.terms[k] for k in (tr.T, tr.F)})
    rm_base = MultiAgentRewardManager(r_sub, env, "cpu")
    rm_a = MultiAgentRewardManager(r_sub, env, "cpu")
    rm_b = MultiAgentRewardManager(r_sub, env, "cpu")
    audit_a = tr.install_run3f_cost(env, "a", None, rm_override=rm_a)
    audit_b = tr.install_run3f_cost(env, "b", None, rm_override=rm_b)

    dt = 0.02
    ratio_cases = []
    for ratio, expected_per_joint in (
        (0.0, 0.0),
        (0.84, 0.0),
        (0.85, 0.0),
        (0.90, 0.5),
        (0.95, 1.0),
        (1.00, 1.0),
        (1.20, 1.0),
    ):
        term.torques_substep.zero_()
        term.torques_substep[:, :, 4] = ratio * limits[4]  # left_ankle_pitch_joint
        term.torques_substep[:, :, 28] = 1.2 * limits[28]  # upper body ignored
        env._substep_foot_force_norms.fill_(460.0)
        rm_base.compute(dt)
        rm_a.compute(dt)
        rm_b.compute(dt)
        assert torch.equal(rm_base.last_multi_agent_rewards["upper_body"], rm_a.last_multi_agent_rewards["upper_body"])
        assert torch.equal(rm_base.last_multi_agent_rewards["upper_body"], rm_b.last_multi_agent_rewards["upper_body"])
        da = rm_a.last_multi_agent_rewards["lower_body"] - rm_base.last_multi_agent_rewards["lower_body"]
        db = rm_b.last_multi_agent_rewards["lower_body"] - rm_base.last_multi_agent_rewards["lower_body"]
        exp_b = torch.tensor([-expected_per_joint * dt if c == 0 else 0.0 for c in cohorts.tolist()], dtype=torch.float32)
        torch.testing.assert_close(da, torch.zeros(n), atol=0.0, rtol=0.0)
        torch.testing.assert_close(db, exp_b, atol=1e-7, rtol=1e-5)
        ratio_cases.append({"ratio": ratio, "expected_clean_delta_lb": round(float(exp_b[0]), 6), "got_b_clean": round(float(db[0]), 6), "got_b_harsh": round(float(db[2]), 6)})

    # Equal peak (0.95), different durations (1, 5, 10 substeps)
    term.torques_substep.zero_()
    for ei, active in enumerate((1, 1, 1, 5, 5, 10)):
        term.torques_substep[ei, :active, 4] = 0.95 * limits[4]
    rm_base.compute(dt)
    rm_a.compute(dt)
    rm_b.compute(dt)
    db_dur = rm_b.last_multi_agent_rewards["lower_body"] - rm_base.last_multi_agent_rewards["lower_body"]
    torch.testing.assert_close(db_dur, torch.tensor([-0.1 * dt, 0.0, 0.0, -0.5 * dt, 0.0, 0.0]), atol=1e-7, rtol=1e-5)

    # Incomplete substep cursor guard
    env._substep_ff_cursor = 9
    guard_ok = False
    try:
        rm_b.compute(dt)
    except RuntimeError as exc:
        guard_ok = "incomplete contact substeps" in str(exc)
    assert guard_ok, "Incomplete contact substep guard failed"
    env._substep_ff_cursor = 10

    audit_a_res = audit_a(8)
    audit_b_res = audit_b(8)

    report = {
        "status": "CPU_PREFLIGHT_PASS",
        "config_diff_a_vs_b": diffs,
        "termination_cfg": term_plain,
        "ratio_boundary_cases": ratio_cases,
        "equal_peak_duration_b_delta_lb": [round(float(x), 6) for x in db_dur.tolist()],
        "incomplete_substep_guard_ok": guard_ok,
        "audit_a": audit_a_res,
        "audit_b": audit_b_res,
        "scripts_sha256": {
            "train_run3f.py": tr.sha256_file(HERE / "train_run3f.py"),
            "duration_term.py": tr.sha256_file(RUN3D_DIR / "duration_term.py"),
            "model_74998.pt": tr.EXPECTED_BASE_SHA256,
        },
    }
    out_p = out_dir / "cpu_preflight.json"
    out_p.write_text(json.dumps(report, indent=2) + "\n")
    print("CPU_PREFLIGHT_PASS", out_p, flush=True)
    return report


def _hash_algo_params(algo) -> str:
    h = hashlib.sha256()
    for grp in (algo.actors, algo.critics):
        for k in sorted(grp.keys()):
            sd = grp[k].state_dict()
            for pname in sorted(sd.keys()):
                h.update(f"{k}.{pname}:".encode("utf-8"))
                h.update(sd[pname].detach().cpu().contiguous().numpy().tobytes())
    return h.hexdigest()


def run_gpu_rollout(out_dir: Path, steps: int = 500) -> Dict[str, Any]:
    import isaacgym  # noqa: F401
    import torch
    import train_dr_teachers as parent
    import train_run3f as tr
    from duration_term import duration_cost
    from holosoma.agents.ppo.ppo_ma import PPOMultiActorCritic
    from holosoma.managers.reward.manager import MultiAgentRewardManager
    from holosoma.utils.sim_utils import setup_simulation_environment

    start = time.time()
    out_dir.mkdir(parents=True, exist_ok=True)
    cfg = tr.config("a")
    parent.validate_preflight(cfg)
    parent.install_training_substep_delay_wrapper(default_delay_ticks=10, max_delay_ticks=20)
    parent.install_relative_checkpoint_patch(
        save_deltas=(50,),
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

    torch.manual_seed(cfg.training.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(cfg.training.seed)

    env, device, _ = setup_simulation_environment(cfg, "cuda:0")
    try:
        # Instantiate PPOMultiActorCritic cleanly and load 74998 checkpoint WITHOUT calling learn()
        algo = PPOMultiActorCritic(env, cfg.algo.config, str(out_dir / "_tmp_algo_log"), device=device)
        algo.setup()
        algo.load(cfg.training.checkpoint)
        if hasattr(algo, "eval_mode"):
            algo.eval_mode()
        for key in algo.keys:
            algo.actors[key].std.requires_grad_(False)
            algo.actors[key].eval()
            algo.critics[key].eval()

        # Match exact run2_controls initial setup before rollout
        state = env.terrain_manager.get_state("locomotion_terrain")
        n = int(env.num_envs)
        strat_levels = parent._build_stratified_terrain_levels(n, device)
        all_ids = torch.arange(n, device=device, dtype=torch.long)
        state._terrain_levels[all_ids] = strat_levels
        state._max_terrain_levels[all_ids] = strat_levels
        state.refresh_env_origins(all_ids)
        env._dr_cohort_alpha = 1.0
        env._ankle_soft_vel_scale = 1.0

        t_curr = env.curriculum_manager._class_terms.get("terrain_curriculum")
        orig_tc = bool(getattr(t_curr, "enabled", True)) if t_curr is not None else None
        if t_curr is not None:
            t_curr.enabled = False
        try:
            obs_dict = env.reset_all()
        finally:
            if t_curr is not None and orig_tc is not None:
                t_curr.enabled = orig_tc
        obs_dict = {k: v.to(device) for k, v in obs_dict.items()}

        level_hist_init = torch.bincount(state.terrain_levels.detach().cpu(), minlength=10).tolist()
        params_sha_before = _hash_algo_params(algo)

        # Verify direction mapping from real terrain height-field slope along +x for every (level, col)
        raw_t = getattr(state, "_terrain", None)
        assert raw_t is not None and getattr(raw_t, "height_field_raw", None) is not None, "Missing terrain height_field_raw"
        hf = np.asarray(raw_t.height_field_raw, dtype=np.float32)
        h_scale = float(getattr(raw_t, "horizontal_scale", 0.05))
        v_scale = float(getattr(raw_t, "vertical_scale", 0.005))
        bp = float(getattr(raw_t, "border_size", 0.0))
        t_origins = state._terrain_origins.detach().cpu().numpy()  # (num_rows, num_cols, 3)
        n_rows, n_cols = int(t_origins.shape[0]), int(t_origins.shape[1])
        ix0_g = np.clip(np.rint((t_origins[:, :, 0] + bp) / h_scale).astype(int), 0, hf.shape[0] - 1)
        ix1_g = np.clip(np.rint((t_origins[:, :, 0] + bp + 2.5) / h_scale).astype(int), 0, hf.shape[0] - 1)
        iy_g = np.clip(np.rint((t_origins[:, :, 1] + bp) / h_scale).astype(int), 0, hf.shape[1] - 1)
        dz_grid_np = (hf[ix1_g, iy_g] - hf[ix0_g, iy_g]) * v_scale
        dir_is_down_grid_np = dz_grid_np < 0.0
        dz_grid_t = torch.from_numpy(dz_grid_np).to(device=device, dtype=torch.float32)
        dir_is_down_grid_t = torch.from_numpy(dir_is_down_grid_np).to(device=device)
        t_origins_xy_t = state._terrain_origins[:, :, :2].to(device=device, dtype=torch.float32)
        dir_method = "height_field_slope_dz_at_2p5m_pre_reset"

        type_names = list(getattr(state, "_terrain_type_names", []))
        type_grid = state._terrain_type_grid.detach().cpu().numpy() if hasattr(state, "_terrain_type_grid") else None
        col_slope_table: Dict[str, Any] = {}
        for c in range(n_cols):
            dz_c = dz_grid_np[:, c]
            tname = None
            if type_grid is not None and type_names:
                tidx = int(type_grid[0, c])
                tname = type_names[tidx] if 0 <= tidx < len(type_names) else str(tidx)
            col_slope_table[str(c)] = {
                "terrain_type": tname,
                "levels_all_dz_neg": int((dz_c < 0.0).sum()),
                "levels_all_dz_zero": int((dz_c == 0.0).sum()),
                "levels_all_dz_pos": int((dz_c > 0.0).sum()),
                "levels_ge1_dz_neg": int((dz_c[1:] < 0.0).sum()),
                "levels_ge1_dz_pos": int((dz_c[1:] > 0.0).sum()),
                "dz_min_m": round(float(dz_c.min()), 4),
                "dz_max_m": round(float(dz_c.max()), 4),
                "level0_dz_m": round(float(dz_c[0]), 4),
            }
            if tname == "stairs_up":
                assert int((dz_c[1:] > 0.0).sum()) == len(dz_c) - 1, f"col {c} stairs_up level>=1 slope mismatch: {dz_c}"
            elif tname == "stairs_down":
                assert int((dz_c[1:] < 0.0).sum()) == len(dz_c) - 1, f"col {c} stairs_down level>=1 slope mismatch: {dz_c}"

        mix = cfg.terrain.terrain_term.terrain_config
        terrain_types_init = state._terrain_types.detach().cpu().numpy().astype(int)
        levels_init = state._terrain_levels.detach().cpu().numpy().astype(int)
        dir_is_down_init = dir_is_down_grid_np[levels_init, terrain_types_init]
        dir_col_cross = {
            str(int(c)): {
                "terrain_type": col_slope_table[str(int(c))]["terrain_type"],
                "count": int((terrain_types_init == c).sum()),
                "down_count": int(dir_is_down_init[terrain_types_init == c].sum()),
                "up_count": int((~dir_is_down_init[terrain_types_init == c]).sum()),
                "dz_min_m": col_slope_table[str(int(c))]["dz_min_m"],
                "dz_max_m": col_slope_table[str(int(c))]["dz_max_m"],
                "level0_dz_m": col_slope_table[str(int(c))]["level0_dz_m"],
            }
            for c in sorted(set(terrain_types_init.tolist()))
        }

        # Verify foot rigid-body indices are both ankle links
        feet_idx = env.feet_indices.to(device=device, dtype=torch.long)
        foot_body_names = [env.simulator._body_list[int(i)] for i in feet_idx.tolist()]
        assert len(feet_idx) == 2 and all("ankle" in nm.lower() for nm in foot_body_names), (
            f"Unexpected feet_indices={feet_idx.tolist()} names={foot_body_names}"
        )

        # Standalone Arm A & Arm B MultiAgentRewardManagers containing ONLY T and F (no side effects on stateful env terms!)
        r_tf = replace(cfg.reward, terms={k: cfg.reward.terms[k] for k in (tr.T, tr.F)})
        rm_a = MultiAgentRewardManager(r_tf, env, device)
        rm_b = MultiAgentRewardManager(r_tf, env, device)
        audit_a = tr.install_run3f_cost(env, "a", None, rm_override=rm_a)
        audit_b = tr.install_run3f_cost(env, "b", None, rm_override=rm_b)
        dt = float(env.dt)
        only_pos_rew = bool(env.reward_manager.cfg.only_positive_rewards)

        c_ids = env._dr_cohort_ids.detach().cpu()
        p_mass = env._cohort_pelvis_added_mass.detach().cpu()
        term = env.action_manager.get_term("joint_control")
        kp_s = term._kp_scale.detach().cpu()
        kd_s = term._kd_scale.detach().cpu()
        rfi_s = term._rfi_lim_scale.detach().cpu()
        d_s = term._substep_delay_steps.detach().cpu()
        lower_idx = [env.simulator.dof_names.index(nm) for nm in env.robot_config.lower_dof_names]
        lower_idx_t = torch.as_tensor(lower_idx, device=device, dtype=torch.long)
        limits_lower = env.torque_limits[lower_idx_t]

        # Reset EE telemetry before rollout
        es = getattr(env, "_r3c_ee_iter_stats", None)
        if es is not None:
            for k_es in ("steps", "masked_envs_total", "bad_F_dist_gt_2m_total", "tau_vs_root_max_Nm", "mask_remaining_max", "masked_F_max_N", "masked_obs_max_N", "unmasked_F_nonzero_hands", "unmasked_total_hands"):
                es[k_es] = 0 if "max" not in k_es else 0.0

        # Substep hooks for (a) live all-DOF PD/RFI torque residual capture and (b) ankle z / Fz capture
        dof_names_all = list(env.simulator.dof_names)
        n_dof = len(dof_names_all)
        tlim_cpu = env.torque_limits.detach().cpu().numpy().astype(np.float32)
        unique_limits = sorted(set(float(x) for x in tlim_cpu.tolist()))
        limit_groups = [
            (
                lim_val,
                [j for j, lv in enumerate(tlim_cpu.tolist()) if abs(float(lv) - lim_val) < 1e-4],
                [dof_names_all[j] for j, lv in enumerate(tlim_cpu.tolist()) if abs(float(lv) - lim_val) < 1e-4],
            )
            for lim_val in unique_limits
        ]
        assert str(env.robot_config.control.control_type) == "P", f"Unexpected control_type={env.robot_config.control.control_type}"
        assert bool(env.robot_config.control.clip_torques), "Expected clip_torques=True"

        rollout_active = [False]
        rfi_cap_active = [False]
        rfi_q_buf = torch.zeros(n, 10, n_dof, dtype=torch.float32, device=device)
        rfi_dq_buf = torch.zeros(n, 10, n_dof, dtype=torch.float32, device=device)
        rfi_kp_eff_buf = torch.zeros(n, 10, n_dof, dtype=torch.float32, device=device)
        rfi_kd_eff_buf = torch.zeros(n, 10, n_dof, dtype=torch.float32, device=device)
        rfi_scale_buf = torch.zeros(n, 10, n_dof, dtype=torch.float32, device=device)
        rfi_tlim_buf = torch.zeros(n, 10, n_dof, dtype=torch.float32, device=device)
        rfi_qtgt_buf = torch.zeros(n, 10, n_dof, dtype=torch.float32, device=device)
        rfi_tau_buf = torch.zeros(n, 10, n_dof, dtype=torch.float32, device=device)
        rfi_lim_seen: List[float] = []
        rfi_en_seen: List[bool] = []
        foot_z_sub = torch.zeros(n, 10, 2, dtype=torch.float32, device=device)
        foot_fz_sub = torch.zeros(n, 10, 2, dtype=torch.float32, device=device)

        orig_apply = term.apply_actions

        def _cap_apply():
            si = int(term._substep_idx)
            cap_now = rfi_cap_active[0] and si < 10
            if cap_now:
                rfi_q_buf[:, si] = env.simulator.dof_pos
                rfi_dq_buf[:, si] = env.simulator.dof_vel
                rfi_kp_eff_buf[:, si] = term._kp_scale * term.p_gains
                rfi_kd_eff_buf[:, si] = term._kd_scale * term.d_gains
                rfi_scale_buf[:, si] = term._rfi_lim_scale
                rfi_tlim_buf[:, si] = env.torque_limits.expand_as(term.torques)
                rfi_lim_seen.append(float(term._rfi_lim))
                rfi_en_seen.append(bool(term._randomize_torque_rfi))
            orig_apply()
            if cap_now:
                rfi_qtgt_buf[:, si] = term._actions_after_delay * term.action_scales + env.default_dof_pos
                rfi_tau_buf[:, si] = term.torques

        term.apply_actions = _cap_apply

        orig_sim_step2 = env.simulator.simulate_at_each_physics_step

        def _cap_sim_step():
            orig_sim_step2()
            if rollout_active[0]:
                env.simulator.gym.refresh_rigid_body_state_tensor(env.simulator.sim)
                idx_s = min(max(int(getattr(env, "_substep_ff_cursor", 1)) - 1, 0), 9)
                foot_z_sub[:, idx_s, :] = env.simulator._rigid_body_pos[:, feet_idx, 2]
                foot_fz_sub[:, idx_s, :] = env.simulator.contact_forces[:, feet_idx, 2]

        env.simulator.simulate_at_each_physics_step = _cap_sim_step

        # Non-invasive direct per-step T/F capture spies (avoids float32 _episode_sums cancellation)
        def _install_tf_spy(rm):
            cap: Dict[str, torch.Tensor] = {}
            orig: Dict[str, Any] = {}
            for tname in (tr.T, tr.F):
                assert tname not in rm._term_instances and tname in rm._term_funcs, (
                    f"Expected {tname} in _term_funcs (not _term_instances)"
                )
                w = float(rm.get_term_cfg(tname).weight)
                fn0 = rm._term_funcs[tname]
                orig[tname] = fn0

                def _spy(*a, _fn=fn0, _tn=tname, _w=w, _cap=cap, **kw):
                    raw = _fn(*a, **kw)
                    if rollout_active[0]:
                        _cap[_tn] = (raw * _w * dt).clone()
                    return raw

                rm._term_funcs[tname] = _spy

            def _restore():
                for tn, fn0 in orig.items():
                    rm._term_funcs[tn] = fn0

            return cap, _restore

        env_tf_cap, restore_env_tf = _install_tf_spy(env.reward_manager)
        rma_tf_cap, restore_rma_tf = _install_tf_spy(rm_a)
        rmb_tf_cap, restore_rmb_tf = _install_tf_spy(rm_b)

        # Pre-reset hook wrapping env._compute_reward (runs strictly BEFORE reset_envs_idx!)
        step_snap_box: List[Dict[str, Any]] = [{}]
        orig_compute_reward = env._compute_reward

        def _pre_reset_reward_hook():
            if not rollout_active[0]:
                return orig_compute_reward()
            env_tf_cap.clear()
            rma_tf_cap.clear()
            rmb_tf_cap.clear()

            res = orig_compute_reward()

            ff_cursor = int(getattr(env, "_substep_ff_cursor", -1))
            if ff_cursor != 10:
                raise RuntimeError(f"Expected pre-reset _substep_ff_cursor==10, got {ff_cursor}")

            rm_a.compute(dt)
            rm_b.compute(dt)

            assert tr.T in env_tf_cap and tr.F in env_tf_cap, "env T/F spy did not fire"
            assert tr.T in rma_tf_cap and tr.F in rma_tf_cap, "rm_a T/F spy did not fire"
            assert tr.T in rmb_tf_cap and tr.F in rmb_tf_cap, "rm_b T/F spy did not fire"

            snap: Dict[str, Any] = {
                "ff_cursor": ff_cursor,
                "env_lb": env.reward_manager.last_multi_agent_rewards["lower_body"].clone(),
                "env_ub": env.reward_manager.last_multi_agent_rewards["upper_body"].clone(),
                "env_step_T": env_tf_cap[tr.T],
                "env_step_F": env_tf_cap[tr.F],
                "la": rm_a.last_multi_agent_rewards["lower_body"].clone(),
                "lb": rm_b.last_multi_agent_rewards["lower_body"].clone(),
                "ua": rm_a.last_multi_agent_rewards["upper_body"].clone(),
                "ub": rm_b.last_multi_agent_rewards["upper_body"].clone(),
                "rma_step_T": rma_tf_cap[tr.T],
                "rma_step_F": rma_tf_cap[tr.F],
                "rmb_step_T": rmb_tf_cap[tr.T],
                "rmb_step_F": rmb_tf_cap[tr.F],
                "tau_l": term.torques_substep[:, :, lower_idx_t].clone(),
                "ff_n": env._substep_foot_force_norms.clone(),
                "foot_z_sub": foot_z_sub.clone(),
                "foot_fz_sub": foot_fz_sub.clone(),
                "root_x": env.simulator.robot_root_states[:, 0].clone(),
                "origin_xy": state.env_origins[:, :2].clone(),
                "level": state._terrain_levels.clone(),
                "ttype": state._terrain_types.clone(),
                "reset_buf": env.reset_buf.bool().clone(),
                "timeout_buf": env.time_out_buf.bool().clone(),
                "cmd": env.command_manager.commands.clone(),
                "cohort_id": env._dr_cohort_ids.clone(),
            }
            if rfi_cap_active[0]:
                snap["kp_s_live"] = term._kp_scale.clone()
                snap["kd_s_live"] = term._kd_scale.clone()
                snap["rfi_s_live"] = term._rfi_lim_scale.clone()
                snap["delay_live"] = term._substep_delay_steps.clone()
                snap["rfi_lim_vals"] = list(rfi_lim_seen)
                snap["rfi_en_vals"] = list(rfi_en_seen)
            step_snap_box[0] = snap
            return res

        env._compute_reward = _pre_reset_reward_hook

        def _compute_rfi_stats(snap: Dict[str, Any], reset_cnt_pre: torch.Tensor, subsets: Dict[str, torch.Tensor]) -> Dict[str, Any]:
            rfi_lim_vals = snap["rfi_lim_vals"]
            rfi_en_vals = snap["rfi_en_vals"]
            assert len(rfi_lim_vals) == 10, f"Expected 10 apply_actions captures, got {len(rfi_lim_vals)}"
            assert all(rfi_en_vals), f"Expected _randomize_torque_rfi=True on all 10 substeps, got {rfi_en_vals}"
            rfi_lim_val = float(rfi_lim_vals[0])
            assert all(abs(v - rfi_lim_val) < 1e-9 for v in rfi_lim_vals), f"Varying rfi_lim across substeps: {rfi_lim_vals}"
            assert abs(rfi_lim_val - 0.08) < 1e-6, f"Unexpected rfi_lim={rfi_lim_val}"

            raw_pd = rfi_kp_eff_buf * (rfi_qtgt_buf - rfi_q_buf) - rfi_kd_eff_buf * rfi_dq_buf
            pred_pd = torch.clamp(raw_pd, -rfi_tlim_buf, rfi_tlim_buf)
            resid = (rfi_tau_buf - pred_pd).abs()
            bound = rfi_tlim_buf * rfi_scale_buf * rfi_lim_val
            excess = resid - bound
            tol_nm = 1e-3
            nz_thr = 1e-4

            cid_t = snap["cohort_id"]
            out: Dict[str, Any] = {}
            for sub_name, sub_mask in subsets.items():
                sub_d: Dict[str, Any] = {}
                for cid, cname in ((0, "clean"), (1, "moderate"), (2, "harsh")):
                    m = (cid_t == cid) & sub_mask
                    cnt = int(m.sum().item())
                    if cnt == 0:
                        sub_d[cname] = {"count_envs": 0}
                        continue
                    rv = resid[m]
                    bv = bound[m]
                    ev = excess[m]
                    tot = int(rv.numel())
                    nz = int((rv > nz_thr).sum().item())
                    ex_gt = int((ev > tol_nm).sum().item())
                    by_lim: Dict[str, Any] = {}
                    for lim_val, j_idxs, j_names in limit_groups:
                        rj = rv[:, :, j_idxs]
                        bj = bv[:, :, j_idxs]
                        ej = ev[:, :, j_idxs]
                        tot_j = int(rj.numel())
                        nz_j = int((rj > nz_thr).sum().item())
                        ex_gt_j = int((ej > tol_nm).sum().item())
                        by_lim[f"{lim_val:g}Nm"] = {
                            "limit_nm": round(lim_val, 4),
                            "dof_names": j_names,
                            "theoretical_bound_nm": round(float(bj.max().item()), 6),
                            "max_abs_nm": round(float(rj.max().item()), 6),
                            "mean_abs_nm": round(float(rj.mean().item()), 6),
                            "max_excess_nm": round(float(ej.max().item()), 6),
                            "nonzero_count": nz_j,
                            "total_samples": tot_j,
                            "nonzero_frac": round(nz_j / max(1, tot_j), 6),
                            "excess_gt_tol_count": ex_gt_j,
                        }
                    sub_d[cname] = {
                        "count_envs": cnt,
                        "total_samples": tot,
                        "nonzero_count": nz,
                        "nonzero_frac": round(nz / max(1, tot), 6),
                        "max_abs_nm": round(float(rv.max().item()), 6),
                        "mean_abs_nm": round(float(rv.mean().item()), 6),
                        "p95_abs_nm": round(float(torch.quantile(rv.reshape(-1), 0.95).item()), 6),
                        "rfi_lim": rfi_lim_val,
                        "theoretical_max_bound_nm": round(float(bv.max().item()), 6),
                        "max_excess_over_bound_nm": round(float(ev.max().item()), 6),
                        "excess_gt_tol_count": ex_gt,
                        "tol_nm": tol_nm,
                        "nonzero_threshold_nm": nz_thr,
                        "kp_minmax": [round(float(snap["kp_s_live"][m].min().item()), 4), round(float(snap["kp_s_live"][m].max().item()), 4)],
                        "kd_minmax": [round(float(snap["kd_s_live"][m].min().item()), 4), round(float(snap["kd_s_live"][m].max().item()), 4)],
                        "rfi_scale_minmax": [round(float(snap["rfi_s_live"][m].min().item()), 4), round(float(snap["rfi_s_live"][m].max().item()), 4)],
                        "delay_500hz_ticks_set": sorted(set(int(x) for x in snap["delay_live"][m].detach().cpu().tolist())),
                        "reset_cnt_min": int(reset_cnt_pre[m].min().item()),
                        "reset_cnt_max": int(reset_cnt_pre[m].max().item()),
                        "by_joint_limit": by_lim,
                    }
                out[sub_name] = sub_d
            return out

        # Track origins, reset counts, action noise, and coverage counters
        x0 = env.simulator.robot_root_states[:, 0].clone()
        env_reset_count = torch.zeros(n, dtype=torch.int32, device=device)
        rfi_init_step = 10
        rfi_init_stats: Dict[str, Any] = {}
        rfi_post_reset_step: int | None = None
        rfi_post_reset_stats: Dict[str, Any] = {}
        act_noise_abs_sum = {k: 0.0 for k in algo.keys}
        act_noise_count = {k: 0 for k in algo.keys}

        cov = {
            (dname, cname): {
                "ticks": 0,
                "start_lt_1p2": 0,
                "stairs_1p2_3p5": 0,
                "low_speed_stairs_1p2_3p5": 0,
                "exit_ge_4p5": 0,
                "exit_ge_8p0": 0,
                "dur_hits": 0,
                "dur_sum": 0.0,
                "dur_start_hits": 0,
                "dur_stairs_hits": 0,
                "dur_exit_hits": 0,
                "low_step_post_hit_ticks": 0,
            }
            for dname in ("stairs_down", "stairs_up")
            for cname in ("clean", "moderate", "harsh")
        }
        rew_totals = {
            cname: {
                "ticks": 0,
                "a_t_sum": 0.0,
                "b_t_sum": 0.0,
                "env_t_sum": 0.0,
                "env_f_sum": 0.0,
                "env_lb_sum": 0.0,
                "env_ub_sum": 0.0,
            }
            for cname in ("clean", "moderate", "harsh")
        }

        # Actual lower-step first load-bearing trackers (strictly non-reset, 20ms = 10 x 2ms substeps)
        z_ring = torch.zeros(n, 10, 2, dtype=torch.float32, device=device)
        fz_ring = torch.zeros(n, 10, 2, dtype=torch.float32, device=device)
        fz_streak = torch.zeros(n, 2, dtype=torch.int32, device=device)
        init_load_z = torch.full((n,), float("nan"), dtype=torch.float32, device=device)
        ep_low_step_hit = torch.zeros(n, dtype=torch.bool, device=device)
        episodes_init_load_by_dir_cohort = {
            f"{dn}/{cn}": 0 for dn in ("stairs_down", "stairs_up") for cn in ("clean", "moderate", "harsh")
        }
        low_step_by_dir_cohort = {
            f"{dn}/{cn}": {"first_hits_all": 0, "first_hits_low_spd": 0, "first_hits_mid_high_4_9": 0, "first_hits_low_spd_mid_high_4_9": 0}
            for dn in ("stairs_down", "stairs_up")
            for cn in ("clean", "moderate", "harsh")
        }
        low_step_by_dir_tier = {
            f"{dn}/{tier}": {"first_hits_all": 0, "first_hits_low_spd": 0}
            for dn in ("stairs_down", "stairs_up")
            for tier in ("low_0_3", "mid_4_6", "high_7_9")
        }
        low_step_samp_quotas: Dict[str, int] = {}
        for cn in ("clean", "moderate", "harsh"):
            for sp in ("low", "hi"):
                for mh in ("mid_high", "low_lvl"):
                    low_step_samp_quotas[f"{cn}/{sp}/{mh}"] = 6 if mh == "mid_high" else 2
        low_step_samp_counts = {k: 0 for k in low_step_samp_quotas}
        low_step_samples_meta: List[Dict[str, Any]] = []
        low_step_z_windows: List[np.ndarray] = []
        low_step_fz_windows: List[np.ndarray] = []

        max_b_minus_a_err = 0.0
        max_full_lb_b_minus_a_err = 0.0
        max_env_vs_rma_T_err = 0.0
        max_env_vs_rma_F_err = 0.0
        max_env_vs_rmb_F_err = 0.0
        max_reset_tick_env_vs_rma_T_err = 0.0
        max_reset_tick_env_vs_rma_F_err = 0.0
        max_reset_tick_b_minus_a_err = 0.0
        max_reset_tick_full_lb_err = 0.0
        max_ub_diff = 0.0
        max_nonclean_diff = 0.0
        max_force_diff = 0.0
        max_origin_match_err = 0.0
        max_dx_nonreset_m = -1e9
        min_dx_nonreset_m = 1e9
        dz_zero_env_ticks = 0
        valid_nonreset_env_ticks = 0
        excluded_reset_env_ticks = 0
        nonfinite_count = 0
        resets_total = 0
        resets_timeout = 0
        resets_other = 0

        # Compact sparse sample buffers (up to 600 clean hit + 300 clean zero + 300 mod + 300 harsh + 200 reset_tick)
        samp_quotas = {"clean_hit": 600, "clean_zero": 300, "mod": 300, "harsh": 300, "reset_tick": 200}
        samp_lists: Dict[str, List[np.ndarray]] = {
            k: [] for k in (
                "torques_substep", "cohort_id", "direction_is_down", "dx",
                "env_lb_full", "arm_a_lb_full", "arm_b_lb_full",
                "env_step_T", "env_step_F",
                "arm_a_tf_lb", "arm_b_tf_lb", "arm_a_ub", "arm_b_ub",
                "foot_force_norms", "is_reset_tick",
            )
        }
        samp_counts = {k: 0 for k in samp_quotas}

        def _append_samples(bucket: str, idx_t: torch.Tensor, snap: Dict[str, Any], dir_dn_t: torch.Tensor, dx_cur: torch.Tensor, arm_a_lb_f: torch.Tensor, arm_b_lb_f: torch.Tensor) -> None:
            rem = samp_quotas[bucket] - samp_counts[bucket]
            if rem <= 0 or idx_t.numel() == 0:
                return
            take = idx_t[: min(rem, 4)]  # spread across ticks
            samp_lists["torques_substep"].append(snap["tau_l"][take].detach().cpu().numpy().astype(np.float32))
            samp_lists["cohort_id"].append(snap["cohort_id"][take].detach().cpu().numpy().astype(np.int8))
            samp_lists["direction_is_down"].append(dir_dn_t[take].detach().cpu().numpy().astype(bool))
            samp_lists["dx"].append(dx_cur[take].detach().cpu().numpy().astype(np.float32))
            samp_lists["env_lb_full"].append(snap["env_lb"][take].detach().cpu().numpy().astype(np.float32))
            samp_lists["arm_a_lb_full"].append(arm_a_lb_f[take].detach().cpu().numpy().astype(np.float32))
            samp_lists["arm_b_lb_full"].append(arm_b_lb_f[take].detach().cpu().numpy().astype(np.float32))
            samp_lists["env_step_T"].append(snap["env_step_T"][take].detach().cpu().numpy().astype(np.float32))
            samp_lists["env_step_F"].append(snap["env_step_F"][take].detach().cpu().numpy().astype(np.float32))
            samp_lists["arm_a_tf_lb"].append(snap["la"][take].detach().cpu().numpy().astype(np.float32))
            samp_lists["arm_b_tf_lb"].append(snap["lb"][take].detach().cpu().numpy().astype(np.float32))
            samp_lists["arm_a_ub"].append(snap["ua"][take].detach().cpu().numpy().astype(np.float32))
            samp_lists["arm_b_ub"].append(snap["ub"][take].detach().cpu().numpy().astype(np.float32))
            samp_lists["foot_force_norms"].append(snap["ff_n"][take].detach().cpu().numpy().astype(np.float32))
            samp_lists["is_reset_tick"].append(snap["reset_buf"][take].detach().cpu().numpy().astype(bool))
            samp_counts[bucket] += int(take.numel())

        cohort_names = ("clean", "moderate", "harsh")
        rollout_active[0] = True
        try:
            with torch.inference_mode():
                for st_i in range(steps):
                    want_post_rfi = False
                    if rfi_post_reset_step is None and st_i >= 250:
                        counts_pr = [int(((env._dr_cohort_ids == cid) & (env_reset_count >= 1)).sum().item()) for cid in (0, 1, 2)]
                        if min(counts_pr) >= 50 or st_i == steps - 2:
                            want_post_rfi = True
                            rfi_post_reset_step = st_i
                    if st_i == rfi_init_step or want_post_rfi:
                        rfi_lim_seen.clear()
                        rfi_en_seen.clear()
                        rfi_cap_active[0] = True

                    # Stochastic policy sampling matching PPO training rollout (ppo_ma.py:283)
                    acts_d = {}
                    for k_act in algo.keys:
                        a_in = torch.cat([obs_dict[ok] for ok in algo.actor_obs_keys[k_act]], dim=1)
                        acts_d[k_act] = algo.actors[k_act].act({"actor_obs": a_in})
                        diff_abs = (acts_d[k_act] - algo.actors[k_act].action_mean).abs()
                        act_noise_abs_sum[k_act] += float(diff_abs.sum().item())
                        act_noise_count[k_act] += int(diff_abs.numel())
                    a_full = algo._concat_actions(acts_d)

                    step_snap_box[0] = {}
                    obs_dict, _, dones, _ = env.step({"actions": a_full})
                    obs_dict = {k: v.to(device) for k, v in obs_dict.items()}
                    rfi_cap_active[0] = False

                    snap = step_snap_box[0]
                    assert snap and "env_lb" in snap, f"Pre-reset reward hook did not fire at step {st_i}"

                    if st_i == rfi_init_step:
                        rfi_init_stats = _compute_rfi_stats(
                            snap,
                            env_reset_count,
                            {
                                "all": torch.ones(n, dtype=torch.bool, device=device),
                                "never_reset": env_reset_count == 0,
                                "post_reset": env_reset_count >= 1,
                            },
                        )
                    elif want_post_rfi:
                        rfi_post_reset_stats = _compute_rfi_stats(
                            snap,
                            env_reset_count,
                            {
                                "all": torch.ones(n, dtype=torch.bool, device=device),
                                "never_reset": env_reset_count == 0,
                                "post_reset": env_reset_count >= 1,
                            },
                        )

                    # Check nonfinite (post-step)
                    if (
                        not torch.isfinite(env.simulator.robot_root_states).all()
                        or not torch.isfinite(env.simulator.dof_pos).all()
                        or not torch.isfinite(env.simulator.dof_vel).all()
                    ):
                        nonfinite_count += 1

                    # Pre-reset reward parity tied directly into real env full lower_body reward
                    tau_l = snap["tau_l"]
                    cid_t = snap["cohort_id"]
                    clean_m = cid_t == 0
                    mod_m = cid_t == 1
                    harsh_m = cid_t == 2
                    reset_m = snap["reset_buf"]
                    valid_m = ~reset_m

                    dur_c = duration_cost(tau_l, limits_lower)
                    exp_diff = -1.0 * dur_c * clean_m.to(dur_c.dtype) * dt

                    la = snap["la"]
                    lb = snap["lb"]
                    ua = snap["ua"]
                    ub = snap["ub"]
                    env_lb = snap["env_lb"]
                    env_ub = snap["env_ub"]
                    arm_a_lb_full = env_lb
                    arm_b_lb_full = env_lb + (lb - la)

                    t_err = (snap["env_step_T"] - snap["rma_step_T"]).abs()
                    f_a_err = (snap["env_step_F"] - snap["rma_step_F"]).abs()
                    f_b_err = (snap["env_step_F"] - snap["rmb_step_F"]).abs()
                    ba_err = ((lb - la) - exp_diff).abs()
                    full_ba_err = ((arm_b_lb_full - arm_a_lb_full) - exp_diff).abs()

                    max_env_vs_rma_T_err = max(max_env_vs_rma_T_err, float(t_err.max().item()))
                    max_env_vs_rma_F_err = max(max_env_vs_rma_F_err, float(f_a_err.max().item()))
                    max_env_vs_rmb_F_err = max(max_env_vs_rmb_F_err, float(f_b_err.max().item()))
                    max_b_minus_a_err = max(max_b_minus_a_err, float(ba_err.max().item()))
                    max_full_lb_b_minus_a_err = max(max_full_lb_b_minus_a_err, float(full_ba_err.max().item()))
                    max_ub_diff = max(max_ub_diff, float((ub - ua).abs().max().item()))
                    max_nonclean_diff = max(max_nonclean_diff, float((lb[~clean_m] - la[~clean_m]).abs().max().item()))
                    max_force_diff = max(max_force_diff, float((snap["rmb_step_F"] - snap["rma_step_F"]).abs().max().item()))
                    if reset_m.any():
                        max_reset_tick_env_vs_rma_T_err = max(max_reset_tick_env_vs_rma_T_err, float(t_err[reset_m].max().item()))
                        max_reset_tick_env_vs_rma_F_err = max(max_reset_tick_env_vs_rma_F_err, float(f_a_err[reset_m].max().item()))
                        max_reset_tick_b_minus_a_err = max(max_reset_tick_b_minus_a_err, float(ba_err[reset_m].max().item()))
                        max_reset_tick_full_lb_err = max(max_reset_tick_full_lb_err, float(full_ba_err[reset_m].max().item()))

                    for cid, cname in enumerate(cohort_names):
                        cm = cid_t == cid
                        rt = rew_totals[cname]
                        rt["ticks"] += int(cm.sum().item())
                        rt["a_t_sum"] += float(la[cm].sum().item())
                        rt["b_t_sum"] += float(lb[cm].sum().item())
                        rt["env_t_sum"] += float(snap["env_step_T"][cm].sum().item())
                        rt["env_f_sum"] += float(snap["env_step_F"][cm].sum().item())
                        rt["env_lb_sum"] += float(env_lb[cm].sum().item())
                        rt["env_ub_sum"] += float(env_ub[cm].sum().item())

                    # Pre-reset origin match, real slope direction, and non-reset dx coverage
                    lvl_t = snap["level"]
                    tt_t = snap["ttype"]
                    o_err = (snap["origin_xy"] - t_origins_xy_t[lvl_t, tt_t]).abs().max().item()
                    max_origin_match_err = max(max_origin_match_err, float(o_err))
                    dz_cur = dz_grid_t[lvl_t, tt_t]
                    dir_dn_t = dir_is_down_grid_t[lvl_t, tt_t]
                    dz_zero_env_ticks += int((dz_cur == 0.0).sum().item())

                    dx_cur = snap["root_x"] - x0
                    cmd = snap["cmd"]
                    moving = cmd[:, 4] > 0.5
                    low_spd = moving & (cmd[:, 0] <= 0.45)

                    n_reset_tick = int(reset_m.sum().item())
                    n_valid_tick = int(valid_m.sum().item())
                    excluded_reset_env_ticks += n_reset_tick
                    valid_nonreset_env_ticks += n_valid_tick
                    if valid_m.any():
                        max_dx_nonreset_m = max(max_dx_nonreset_m, float(dx_cur[valid_m].max().item()))
                        min_dx_nonreset_m = min(min_dx_nonreset_m, float(dx_cur[valid_m].min().item()))

                    s_lt12 = valid_m & (dx_cur < 1.2)
                    s_st = valid_m & (dx_cur >= 1.2) & (dx_cur < 3.5)
                    s_ex = valid_m & (dx_cur >= 4.5)
                    s_ex8 = valid_m & (dx_cur >= 8.0)
                    dur_hit = valid_m & (dur_c > 0.0)

                    # Actual lower-step first load-bearing detection (strictly on valid non-reset ticks, 20ms = 10 consecutive 2ms substeps)
                    fz_sub = snap["foot_z_sub"]
                    ffz_sub = snap["foot_fz_sub"]
                    for s_idx in range(10):
                        z_s = fz_sub[:, s_idx, :]
                        fz_s = ffz_sub[:, s_idx, :]
                        z_ring = torch.roll(z_ring, shifts=-1, dims=1)
                        fz_ring = torch.roll(fz_ring, shifts=-1, dims=1)
                        z_ring[:, 9, :] = z_s
                        fz_ring[:, 9, :] = fz_s
                        fz_streak = torch.where(fz_s > 100.0, fz_streak + 1, torch.zeros_like(fz_streak))
                        cont20 = fz_streak >= 10

                        # Initial load-bearing ankle height per episode (first 20ms continuous Fz > 100N)
                        need_init = valid_m & torch.isnan(init_load_z) & cont20.any(dim=1)
                        if need_init.any():
                            ni_idx = torch.nonzero(need_init, as_tuple=False).squeeze(-1)
                            c_ni = cont20[ni_idx].float()
                            z_mean_ni = z_ring[ni_idx].mean(dim=1)  # (K, 2)
                            init_z_ni = (z_mean_ni * c_ni).sum(dim=1) / c_ni.sum(dim=1).clamp_min(1.0)
                            init_load_z[ni_idx] = init_z_ni
                            for is_dn, dname in ((True, "stairs_down"), (False, "stairs_up")):
                                dm_ni = dir_dn_t[ni_idx] == is_dn
                                for cid, cname in enumerate(cohort_names):
                                    episodes_init_load_by_dir_cohort[f"{dname}/{cname}"] += int((dm_ni & (cid_t[ni_idx] == cid)).sum().item())

                        # Lower-step first load-bearing: same foot Fz > 100N AND ankle_z <= init_load_z - 0.14m across ALL 10 substeps (20ms)
                        cand = valid_m & (~torch.isnan(init_load_z)) & (~ep_low_step_hit) & cont20.any(dim=1)
                        if cand.any():
                            win_fz_min = fz_ring[cand].min(dim=1).values
                            win_z_max = z_ring[cand].max(dim=1).values
                            iz_cand = init_load_z[cand].unsqueeze(1)
                            low_foot_c = cont20[cand] & (win_fz_min > 100.0) & (win_z_max <= iz_cand - 0.14)
                            hit_any_c = low_foot_c.any(dim=1)
                            if hit_any_c.any():
                                cand_idx = torch.nonzero(cand, as_tuple=False).squeeze(-1)
                                hit_idx = cand_idx[hit_any_c]
                                hit_feet = low_foot_c[hit_any_c]
                                ep_low_step_hit[hit_idx] = True

                                h_dn = dir_dn_t[hit_idx]
                                h_cid = cid_t[hit_idx]
                                h_lvl = lvl_t[hit_idx]
                                h_ls = low_spd[hit_idx]
                                h_mh = h_lvl >= 4

                                for is_dn, dname in ((True, "stairs_down"), (False, "stairs_up")):
                                    dm_h = h_dn == is_dn
                                    for cid, cname in enumerate(cohort_names):
                                        cm_h = dm_h & (h_cid == cid)
                                        if cm_h.any():
                                            d_dc = low_step_by_dir_cohort[f"{dname}/{cname}"]
                                            d_dc["first_hits_all"] += int(cm_h.sum().item())
                                            d_dc["first_hits_low_spd"] += int((cm_h & h_ls).sum().item())
                                            d_dc["first_hits_mid_high_4_9"] += int((cm_h & h_mh).sum().item())
                                            d_dc["first_hits_low_spd_mid_high_4_9"] += int((cm_h & h_ls & h_mh).sum().item())
                                    for tier, tm_h in (
                                        ("low_0_3", dm_h & (h_lvl <= 3)),
                                        ("mid_4_6", dm_h & (h_lvl >= 4) & (h_lvl <= 6)),
                                        ("high_7_9", dm_h & (h_lvl >= 7)),
                                    ):
                                        if tm_h.any():
                                            d_dt = low_step_by_dir_tier[f"{dname}/{tier}"]
                                            d_dt["first_hits_all"] += int(tm_h.sum().item())
                                            d_dt["first_hits_low_spd"] += int((tm_h & h_ls).sum().item())

                                # Save verifiable stairs_down first-load-bearing event windows
                                dn_pos = torch.nonzero(h_dn, as_tuple=False).squeeze(-1)
                                for p_i in dn_pos.tolist():
                                    if len(low_step_samples_meta) >= 64:
                                        break
                                    ei = int(hit_idx[p_i].item())
                                    cname = cohort_names[int(h_cid[p_i].item())]
                                    sp_tag = "low" if bool(h_ls[p_i].item()) else "hi"
                                    mh_tag = "mid_high" if int(h_lvl[p_i].item()) >= 4 else "low_lvl"
                                    bkey = f"{cname}/{sp_tag}/{mh_tag}"
                                    if low_step_samp_counts[bkey] >= low_step_samp_quotas[bkey]:
                                        continue
                                    fi = 0 if bool(hit_feet[p_i, 0].item()) else 1
                                    zw = z_ring[ei, :, fi].detach().cpu().numpy().astype(np.float32)
                                    fzw = fz_ring[ei, :, fi].detach().cpu().numpy().astype(np.float32)
                                    iz_v = float(init_load_z[ei].item())
                                    low_step_samples_meta.append({
                                        "env_id": ei,
                                        "step": st_i,
                                        "substep": s_idx,
                                        "foot": foot_body_names[fi],
                                        "cohort": cname,
                                        "level": int(h_lvl[p_i].item()),
                                        "vx_cmd": round(float(cmd[ei, 0].item()), 4),
                                        "dx_m": round(float(dx_cur[ei].item()), 4),
                                        "init_load_z_m": round(iz_v, 4),
                                        "win_z_max_m": round(float(zw.max()), 4),
                                        "win_z_min_m": round(float(zw.min()), 4),
                                        "dz_drop_m": round(float(zw.max() - iz_v), 4),
                                        "win_fz_min_n": round(float(fzw.min()), 2),
                                        "win_fz_mean_n": round(float(fzw.mean()), 2),
                                    })
                                    low_step_z_windows.append(zw)
                                    low_step_fz_windows.append(fzw)
                                    low_step_samp_counts[bkey] += 1

                    for is_dn, dname in ((True, "stairs_down"), (False, "stairs_up")):
                        dm = valid_m & (dir_dn_t == is_dn)
                        for cid, cname in enumerate(cohort_names):
                            m = dm & (cid_t == cid)
                            if not m.any():
                                continue
                            cv = cov[(dname, cname)]
                            cv["ticks"] += int(m.sum().item())
                            cv["start_lt_1p2"] += int((m & s_lt12).sum().item())
                            cv["stairs_1p2_3p5"] += int((m & s_st).sum().item())
                            cv["low_speed_stairs_1p2_3p5"] += int((m & s_st & low_spd).sum().item())
                            cv["exit_ge_4p5"] += int((m & s_ex).sum().item())
                            cv["exit_ge_8p0"] += int((m & s_ex8).sum().item())
                            cv["dur_hits"] += int((m & dur_hit).sum().item())
                            cv["dur_sum"] += float(dur_c[m].sum().item())
                            cv["dur_start_hits"] += int((m & s_lt12 & dur_hit).sum().item())
                            cv["dur_stairs_hits"] += int((m & s_st & dur_hit).sum().item())
                            cv["dur_exit_hits"] += int((m & s_ex & dur_hit).sum().item())
                            cv["low_step_post_hit_ticks"] += int((m & ep_low_step_hit).sum().item())

                    # Sparse samples (incl. reset_tick bucket)
                    if st_i >= 5 and st_i % 5 == 0:
                        _append_samples("clean_hit", torch.nonzero(valid_m & clean_m & dur_hit, as_tuple=False).squeeze(-1), snap, dir_dn_t, dx_cur, arm_a_lb_full, arm_b_lb_full)
                        _append_samples("clean_zero", torch.nonzero(valid_m & clean_m & (~dur_hit), as_tuple=False).squeeze(-1), snap, dir_dn_t, dx_cur, arm_a_lb_full, arm_b_lb_full)
                        _append_samples("mod", torch.nonzero(valid_m & mod_m, as_tuple=False).squeeze(-1), snap, dir_dn_t, dx_cur, arm_a_lb_full, arm_b_lb_full)
                        _append_samples("harsh", torch.nonzero(valid_m & harsh_m, as_tuple=False).squeeze(-1), snap, dir_dn_t, dx_cur, arm_a_lb_full, arm_b_lb_full)
                    if reset_m.any():
                        _append_samples("reset_tick", torch.nonzero(reset_m, as_tuple=False).squeeze(-1), snap, dir_dn_t, dx_cur, arm_a_lb_full, arm_b_lb_full)

                    # NOW handle post-reset episode state using actual dones / post-reset root_states
                    d_bool = dones.bool()
                    if d_bool.any():
                        n_d = int(d_bool.sum().item())
                        n_to = int((d_bool & snap["timeout_buf"]).sum().item())
                        resets_total += n_d
                        resets_timeout += n_to
                        resets_other += n_d - n_to
                        x0[d_bool] = env.simulator.robot_root_states[d_bool, 0]
                        env_reset_count[d_bool] += 1
                        z_ring[d_bool] = 0.0
                        fz_ring[d_bool] = 0.0
                        fz_streak[d_bool] = 0
                        init_load_z[d_bool] = float("nan")
                        ep_low_step_hit[d_bool] = False

                    if st_i % 100 == 0 or st_i == steps - 1:
                        print(json.dumps({"preflight_step": st_i, "elapsed_s": round(time.time() - start, 1), "resets_total": resets_total}), flush=True)
        finally:
            rollout_active[0] = False
            env._compute_reward = orig_compute_reward
            env.simulator.simulate_at_each_physics_step = orig_sim_step2
            term.apply_actions = orig_apply
            restore_env_tf()
            restore_rma_tf()
            restore_rmb_tf()

        params_sha_after = _hash_algo_params(algo)
        print(
            "RUN3F_PREFLIGHT_DIAG "
            + json.dumps({
                "max_origin_match_err_m": max_origin_match_err,
                "max_dx_nonreset_m": round(max_dx_nonreset_m, 4),
                "min_dx_nonreset_m": round(min_dx_nonreset_m, 4),
                "max_env_vs_rma_T_err": max_env_vs_rma_T_err,
                "max_env_vs_rma_F_err": max_env_vs_rma_F_err,
                "max_env_vs_rmb_F_err": max_env_vs_rmb_F_err,
                "max_reset_tick_env_vs_rma_T_err": max_reset_tick_env_vs_rma_T_err,
                "max_reset_tick_env_vs_rma_F_err": max_reset_tick_env_vs_rma_F_err,
                "max_b_minus_a_err": max_b_minus_a_err,
                "max_full_lb_b_minus_a_err": max_full_lb_b_minus_a_err,
                "max_reset_tick_b_minus_a_err": max_reset_tick_b_minus_a_err,
                "max_reset_tick_full_lb_err": max_reset_tick_full_lb_err,
                "max_ub_diff": max_ub_diff,
                "max_nonclean_diff": max_nonclean_diff,
                "max_force_diff": max_force_diff,
                "low_step_dn_hits": {k: v for k, v in low_step_by_dir_cohort.items() if k.startswith("stairs_down/")},
                "rfi_post_reset_step": rfi_post_reset_step,
            }),
            flush=True,
        )
        assert params_sha_after == params_sha_before, "Actor/critic params changed during frozen rollout!"
        assert nonfinite_count == 0, f"Nonfinite states seen: {nonfinite_count}"
        assert max_origin_match_err < 1e-4, f"Origin mismatch vs terrain_origins: {max_origin_match_err}"
        assert max_dx_nonreset_m < 15.0, f"Unexpected non-reset dx jump: {max_dx_nonreset_m}"
        assert max_env_vs_rma_T_err < 1e-6, f"env vs rm_a T err: {max_env_vs_rma_T_err}"
        assert max_env_vs_rma_F_err < 1e-6, f"env vs rm_a F err: {max_env_vs_rma_F_err}"
        assert max_env_vs_rmb_F_err < 1e-6, f"env vs rm_b F err: {max_env_vs_rmb_F_err}"
        assert max_reset_tick_env_vs_rma_T_err < 1e-6, f"reset-tick env vs rm_a T err: {max_reset_tick_env_vs_rma_T_err}"
        assert max_reset_tick_env_vs_rma_F_err < 1e-6, f"reset-tick env vs rm_a F err: {max_reset_tick_env_vs_rma_F_err}"
        assert max_b_minus_a_err < 1e-5, max_b_minus_a_err
        assert max_full_lb_b_minus_a_err < 1e-5, max_full_lb_b_minus_a_err
        assert max_reset_tick_b_minus_a_err < 1e-5, max_reset_tick_b_minus_a_err
        assert max_reset_tick_full_lb_err < 1e-5, max_reset_tick_full_lb_err
        assert max_ub_diff == 0.0, max_ub_diff
        assert max_nonclean_diff == 0.0, max_nonclean_diff
        assert max_force_diff == 0.0, max_force_diff

        act_noise_mean = {k: round(act_noise_abs_sum[k] / max(1, act_noise_count[k]), 6) for k in algo.keys}
        for k, v in act_noise_mean.items():
            assert v > 1e-3, f"Expected stochastic act() noise > 1e-3 for {k}, got {v}"

        # Verify live RFI residual upper bound (all 29 DOFs + every joint-limit group) on BOTH init and post-reset steps
        def _assert_rfi_block(tag: str, block: Dict[str, Any]) -> None:
            for sub_name, sub_d in block.items():
                for cname in cohort_names:
                    cs = sub_d[cname]
                    if cs["count_envs"] == 0:
                        continue
                    assert cs["excess_gt_tol_count"] == 0 and cs["max_excess_over_bound_nm"] <= 1e-3, (
                        f"RFI bound exceeded at {tag}/{sub_name}/{cname}: {cs}"
                    )
                    for lkey, lj in cs["by_joint_limit"].items():
                        assert lj["excess_gt_tol_count"] == 0 and lj["max_excess_nm"] <= 1e-3, (
                            f"RFI bound exceeded at {tag}/{sub_name}/{cname}/{lkey}: {lj}"
                        )
                if sub_d["clean"]["count_envs"] > 0:
                    assert sub_d["clean"]["max_abs_nm"] < 1e-3 and sub_d["clean"]["nonzero_count"] == 0, (
                        f"Clean RFI nonzero at {tag}/{sub_name}: {sub_d['clean']}"
                    )
                if sub_d["moderate"]["count_envs"] > 0:
                    assert sub_d["moderate"]["nonzero_frac"] > 0.90 and sub_d["moderate"]["mean_abs_nm"] > 0.2, (
                        f"Moderate RFI unexpected at {tag}/{sub_name}: {sub_d['moderate']}"
                    )
                if sub_d["harsh"]["count_envs"] > 0:
                    assert sub_d["harsh"]["nonzero_frac"] > 0.90, f"Harsh RFI nonzero_frac low at {tag}/{sub_name}: {sub_d['harsh']}"
                    if sub_d["moderate"]["count_envs"] > 0:
                        assert sub_d["harsh"]["mean_abs_nm"] > sub_d["moderate"]["mean_abs_nm"], (
                            f"Harsh <= Moderate RFI at {tag}/{sub_name}"
                        )

        _assert_rfi_block(f"init_step{rfi_init_step}", rfi_init_stats)
        _assert_rfi_block(f"post_reset_step{rfi_post_reset_step}", rfi_post_reset_stats)
        init_rfi_all = rfi_init_stats["all"]
        post_rfi = rfi_post_reset_stats["post_reset"]
        for cname in cohort_names:
            assert post_rfi[cname]["count_envs"] > 0, f"No post-reset envs in cohort {cname}: {rfi_post_reset_stats}"

        audit_a_res = audit_a(steps)
        audit_b_res = audit_b(steps)

        level_hist_end = torch.bincount(state.terrain_levels.detach().cpu(), minlength=10).tolist()

        # Save sparse samples (incl. reset_tick & low_step verifiable windows) and independently recompute on CPU
        samp_np = {k: np.concatenate(v, axis=0) for k, v in samp_lists.items()}
        samp_np["torque_limits"] = limits_lower.detach().cpu().numpy().astype(np.float32)
        samp_np["dt"] = np.asarray(dt, dtype=np.float32)
        if low_step_samples_meta:
            samp_np["low_step_env_id"] = np.asarray([m["env_id"] for m in low_step_samples_meta], dtype=np.int32)
            samp_np["low_step_step"] = np.asarray([m["step"] for m in low_step_samples_meta], dtype=np.int32)
            samp_np["low_step_substep"] = np.asarray([m["substep"] for m in low_step_samples_meta], dtype=np.int32)
            samp_np["low_step_level"] = np.asarray([m["level"] for m in low_step_samples_meta], dtype=np.int32)
            samp_np["low_step_vx_cmd"] = np.asarray([m["vx_cmd"] for m in low_step_samples_meta], dtype=np.float32)
            samp_np["low_step_dx_m"] = np.asarray([m["dx_m"] for m in low_step_samples_meta], dtype=np.float32)
            samp_np["low_step_init_load_z_m"] = np.asarray([m["init_load_z_m"] for m in low_step_samples_meta], dtype=np.float32)
            samp_np["low_step_cohort"] = np.asarray([m["cohort"] for m in low_step_samples_meta])
            samp_np["low_step_foot"] = np.asarray([m["foot"] for m in low_step_samples_meta])
            samp_np["low_step_foot_z_window"] = np.stack(low_step_z_windows, axis=0)
            samp_np["low_step_foot_fz_window"] = np.stack(low_step_fz_windows, axis=0)
        samp_path = out_dir / "frozen_rollout_samples.npz"
        np.savez_compressed(samp_path, **samp_np)

        # Independent CPU recomputation check on saved samples (incl. full env lower_body tie & reset_tick)
        r_chk = np.abs(samp_np["torques_substep"].astype(np.float64)) / samp_np["torque_limits"].astype(np.float64)
        dur_chk = np.clip((r_chk - 0.85) / 0.10, 0.0, 1.0).mean(axis=1).sum(axis=1)
        is_c = samp_np["cohort_id"] == 0
        exp_delta_cpu = -1.0 * dur_chk * is_c.astype(np.float64) * float(samp_np["dt"])
        got_delta_tf_cpu = (samp_np["arm_b_tf_lb"] - samp_np["arm_a_tf_lb"]).astype(np.float64)
        got_delta_full_cpu = (samp_np["arm_b_lb_full"] - samp_np["arm_a_lb_full"]).astype(np.float64)
        recomp_err = float(np.max(np.abs(got_delta_tf_cpu - exp_delta_cpu)))
        recomp_full_err = float(np.max(np.abs(got_delta_full_cpu - exp_delta_cpu)))
        recomp_env_a_eq = float(np.max(np.abs((samp_np["env_lb_full"] - samp_np["arm_a_lb_full"]).astype(np.float64))))
        assert recomp_err < 1e-5, f"CPU TF recomputation error too high: {recomp_err}"
        assert recomp_full_err < 1e-5, f"CPU full LB recomputation error too high: {recomp_full_err}"
        assert recomp_env_a_eq == 0.0, f"env_lb_full != arm_a_lb_full: {recomp_env_a_eq}"

        cohort_stats = {}
        for cid, cname in enumerate(cohort_names):
            m = c_ids == cid
            cohort_stats[cname] = {
                "count": int(m.sum().item()),
                "pelvis_added_mass_mean_kg": round(float(p_mass[m].mean().item()), 4),
                "kp_minmax": [round(float(kp_s[m].min().item()), 4), round(float(kp_s[m].max().item()), 4)],
                "kd_minmax": [round(float(kd_s[m].min().item()), 4), round(float(kd_s[m].max().item()), 4)],
                "rfi_scale_minmax": [round(float(rfi_s[m].min().item()), 4), round(float(rfi_s[m].max().item()), 4)],
                "delay_500hz_ticks_set": sorted(set(int(x) for x in d_s[m].tolist())),
                "rfi_torque_residual_init_step10": init_rfi_all[cname],
                "rfi_torque_residual_post_reset": post_rfi[cname],
            }

        cov_out = {}
        for (dname, cname), cv in cov.items():
            tk = max(1, cv["ticks"])
            cov_out[f"{dname}/{cname}"] = {
                "valid_nonreset_env_ticks": cv["ticks"],
                "start_lt_1p2_frac": round(cv["start_lt_1p2"] / tk, 5),
                "stairs_1p2_3p5_frac": round(cv["stairs_1p2_3p5"] / tk, 5),
                "low_speed_stairs_1p2_3p5_frac": round(cv["low_speed_stairs_1p2_3p5"] / tk, 5),
                "exit_ge_4p5_frac": round(cv["exit_ge_4p5"] / tk, 5),
                "exit_ge_8p0_frac": round(cv["exit_ge_8p0"] / tk, 5),
                "dur_active_frac": round(cv["dur_hits"] / tk, 5),
                "dur_mean_cost": round(cv["dur_sum"] / tk, 5),
                "dur_start_hits": cv["dur_start_hits"],
                "dur_stairs_hits": cv["dur_stairs_hits"],
                "dur_exit_hits": cv["dur_exit_hits"],
                "low_step_post_hit_ticks": cv["low_step_post_hit_ticks"],
                "low_step_post_hit_frac": round(cv["low_step_post_hit_ticks"] / tk, 5),
            }

        rew_out = {}
        for cname, rt in rew_totals.items():
            tk = max(1, rt["ticks"])
            rew_out[cname] = {
                "env_ticks": rt["ticks"],
                "arm_a_TF_scaled_step_mean": round(rt["a_t_sum"] / tk, 6),
                "arm_b_TF_scaled_step_mean": round(rt["b_t_sum"] / tk, 6),
                "env_T_scaled_step_mean": round(rt["env_t_sum"] / tk, 6),
                "env_F_scaled_step_mean": round(rt["env_f_sum"] / tk, 6),
                "arm_b_minus_a_step_mean": round((rt["b_t_sum"] - rt["a_t_sum"]) / tk, 6),
                "env_lower_body_step_mean": round(rt["env_lb_sum"] / tk, 6),
                "env_lower_body_arm_b_step_mean": round((rt["env_lb_sum"] + rt["b_t_sum"] - rt["a_t_sum"]) / tk, 6),
                "env_upper_body_step_mean": round(rt["env_ub_sum"] / tk, 6),
            }

        ee_audit = {
            "reset_all_calls": len(getattr(env, "_r3c_ee_reset_all_records", [])),
            "bad_F_dist_gt_2m_total": int(es.get("bad_F_dist_gt_2m_total", 0)) if es else None,
            "masked_envs_total": int(es.get("masked_envs_total", 0)) if es else None,
            "masked_F_max_N": float(es.get("masked_F_max_N", 0.0)) if es else None,
            "masked_obs_max_N": float(es.get("masked_obs_max_N", 0.0)) if es else None,
            "mask_remaining_max": int(es.get("mask_remaining_max", 0)) if es else None,
        }
        assert ee_audit["bad_F_dist_gt_2m_total"] == 0, ee_audit
        assert ee_audit["masked_F_max_N"] == 0.0 and ee_audit["masked_obs_max_N"] == 0.0, ee_audit

        summary = {
            "status": "GPU_FROZEN_PREFLIGHT_PASS",
            "start_checkpoint": tr.BASE_CKPT,
            "start_checkpoint_sha256": tr.EXPECTED_BASE_SHA256,
            "params_sha_before": params_sha_before,
            "params_sha_after": params_sha_after,
            "optimizer_updates": 0,
            "action_mode": "stochastic_act_train_match",
            "action_noise_abs_mean": act_noise_mean,
            "foot_body_names": foot_body_names,
            "only_positive_rewards": only_pos_rew,
            "only_positive_rewards_note": "In MultiAgentRewardManager.compute, only_positive_rewards clips _reward_buf only; _ma_bufs (last_multi_agent_rewards) is an unclipped linear sum.",
            "num_envs": n,
            "steps": steps,
            "env_ticks_total": n * steps,
            "valid_nonreset_env_ticks": valid_nonreset_env_ticks,
            "excluded_reset_env_ticks": excluded_reset_env_ticks,
            "min_dx_nonreset_m": round(min_dx_nonreset_m, 4),
            "max_dx_nonreset_m": round(max_dx_nonreset_m, 4),
            "max_origin_match_err_m": max_origin_match_err,
            "dz_zero_env_ticks": dz_zero_env_ticks,
            "dt_s": dt,
            "elapsed_s": round(time.time() - start, 2),
            "direction_labeling_method": dir_method,
            "terrain_col_cross_check": dir_col_cross,
            "terrain_mix": {k: float(v) for k, v in mix.items()},
            "terrain_level_hist_step0": level_hist_init,
            "terrain_level_hist_step_end": level_hist_end,
            "resets_total": resets_total,
            "resets_timeout": resets_timeout,
            "resets_other_early": resets_other,
            "nonfinite_count": nonfinite_count,
            "ee_reset_mask_audit": ee_audit,
            "dr_cohort_alpha": float(env._dr_cohort_alpha),
            "rfi_verification": {
                "init_step": rfi_init_step,
                "init_stats": rfi_init_stats,
                "post_reset_step": rfi_post_reset_step,
                "post_reset_stats": rfi_post_reset_stats,
            },
            "cohort_stats": cohort_stats,
            "reward_parity_checks": {
                "hook_timing": "pre_reset_inside_env_compute_reward",
                "tf_capture_method": "direct_term_func_output_times_weight_times_dt",
                "max_env_vs_rma_T_err": max_env_vs_rma_T_err,
                "max_env_vs_rma_F_err": max_env_vs_rma_F_err,
                "max_env_vs_rmb_F_err": max_env_vs_rmb_F_err,
                "max_b_minus_a_vs_formula_err": max_b_minus_a_err,
                "max_full_lb_b_minus_a_vs_formula_err": max_full_lb_b_minus_a_err,
                "max_reset_tick_env_vs_rma_T_err": max_reset_tick_env_vs_rma_T_err,
                "max_reset_tick_env_vs_rma_F_err": max_reset_tick_env_vs_rma_F_err,
                "max_reset_tick_b_minus_a_vs_formula_err": max_reset_tick_b_minus_a_err,
                "max_reset_tick_full_lb_b_minus_a_err": max_reset_tick_full_lb_err,
                "max_upper_body_diff": max_ub_diff,
                "max_nonclean_lower_diff": max_nonclean_diff,
                "max_force_term_diff": max_force_diff,
                "cpu_sparse_recomp_tf_max_err": recomp_err,
                "cpu_sparse_recomp_full_lb_max_err": recomp_full_err,
                "cpu_sparse_env_eq_arm_a_max_err": recomp_env_a_eq,
            },
            "reward_by_cohort": rew_out,
            "coverage_by_direction_cohort": cov_out,
            "low_step_load_bearing": {
                "criterion": "same ankle rigid body z <= init_load_z - 0.14m AND Fz > 100N continuously for 10 consecutive 2ms substeps (20ms), excluding reset ticks",
                "episodes_with_init_load_by_dir_cohort": episodes_init_load_by_dir_cohort,
                "by_direction_cohort": low_step_by_dir_cohort,
                "by_direction_level_tier": low_step_by_dir_tier,
                "saved_stairs_down_sample_count": len(low_step_samples_meta),
                "saved_stairs_down_sample_buckets": low_step_samp_counts,
                "sample_events_preview": low_step_samples_meta[:15],
            },
            "audit_a": audit_a_res,
            "audit_b": audit_b_res,
            "sparse_samples_path": str(samp_path),
            "sparse_samples_count": int(len(samp_np["cohort_id"])),
            "sparse_samples_buckets": samp_counts,
            "sparse_samples_size_bytes": int(samp_path.stat().st_size),
        }
        sum_p = out_dir / "frozen_rollout_summary.json"
        sum_p.write_text(json.dumps(summary, indent=2) + "\n")
        # Clean empty algo log dir if created
        tmp_log = out_dir / "_tmp_algo_log"
        if tmp_log.is_dir() and not any(tmp_log.iterdir()):
            tmp_log.rmdir()
        print("GPU_FROZEN_PREFLIGHT_PASS", sum_p, flush=True)
        return summary
    finally:
        env.simulator.gym.destroy_sim(env.simulator.sim)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out-dir", type=Path, required=True)
    ap.add_argument("--cpu-only", action="store_true")
    ap.add_argument("--gpu-rollout", action="store_true")
    ap.add_argument("--steps", type=int, default=500)
    args = ap.parse_args()
    if args.cpu_only:
        run_cpu_preflight(args.out_dir)
    if args.gpu_rollout:
        run_gpu_rollout(args.out_dir, steps=args.steps)
    if not args.cpu_only and not args.gpu_rollout:
        ap.error("Specify --cpu-only and/or --gpu-rollout")


if __name__ == "__main__":
    main()
