"""Isolated Run 3F diagnostic rollout recorder.

Reuses frozen eval_teacher_dr_stress.py for exact checkpoint validation,
schedule generation, experiment configuration, deterministic RFI/delay/obs-noise
hooks, and realized_env_sha256 auditing. Never modifies formal scripts,
checkpoints, or existing evaluation outputs.
"""
from __future__ import annotations

import argparse
import copy
import hashlib
import json
import math
from pathlib import Path
import sys
import time
import types
from typing import Any, Dict, List

import numpy as np

SCRIPTS_DIR = Path("/data/g1_stairs_work/sim2real_dr_20261215/scripts")
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))

import eval_teacher_dr_stress as ev  # noqa: E402


def _parse_delay_overrides(spec: str) -> Dict[int, int]:
    out: Dict[int, int] = {}
    if not spec.strip():
        return out
    for tok in spec.split(","):
        tok = tok.strip()
        if not tok:
            continue
        eid_s, ms_s = tok.split(":", 1)
        out[int(eid_s)] = int(ms_s)
    return out


def _parse_env_list(spec: str) -> List[int]:
    if not spec.strip():
        return []
    return sorted({int(x.strip()) for x in spec.split(",") if x.strip()})


def run_worker(args: argparse.Namespace) -> None:
    import isaacgym  # noqa: F401
    import torch
    from holosoma.agents.modules.module_utils import setup_ppo_actor_module
    from holosoma.utils.rotations import quat_rotate_inverse
    from holosoma.utils.sim_utils import setup_simulation_environment

    start = time.time()
    ckpt_path = Path(args.ckpt).resolve()
    ckpt, ckpt_sha256, ckpt_iter = ev.validate_checkpoint_cpu(ckpt_path)

    regime = str(args.regime)
    n_envs = 16 if regime == "clean" else 24
    seconds = 20.0
    delay_overrides_ms = _parse_delay_overrides(args.override_delay_env_ms)
    trace_envs = _parse_env_list(args.save_env_traces)

    if args.rfi_override_zero and regime != "harsh":
        raise ValueError("--rfi-override-zero is only valid for --regime harsh")
    if delay_overrides_ms and regime != "harsh":
        raise ValueError("--override-delay-env-ms is only valid for --regime harsh")
    if args.rfi_override_zero and delay_overrides_ms:
        raise ValueError("Do not combine --rfi-override-zero and --override-delay-env-ms in one run")

    schedule = ev.build_regime_schedule(regime, n_envs, seconds, args.seed)
    cfg = ev.configure_experiment(
        ckpt,
        terrain=args.terrain,
        schedule=schedule,
        seconds=seconds,
        seed=args.seed,
    )

    delay_ticks_500hz = [int(round(int(d) * 5.0 / (ev.SIM_DT_S * 1000.0))) for d in schedule["delay_substeps"]]
    active_step_ref = [-1]
    obs_step_tag_ref = [-1]
    obs_domain_ref = [0]
    obs_call_idx_ref = [0]
    rfi_audit_state = ev.install_deterministic_eval_hooks(
        delay_substeps_per_env=delay_ticks_500hz,
        rfi_noise_np=schedule["rfi_noise"],
        active_step_ref=active_step_ref,
        obs_step_tag_ref=obs_step_tag_ref,
        obs_call_idx_ref=obs_call_idx_ref,
        seed=int(args.seed),
        obs_domain_ref=obs_domain_ref,
    )

    torch.manual_seed(args.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(args.seed)

    env, device, _ = setup_simulation_environment(cfg, args.device)
    sim = env.simulator
    try:
        term = env.action_manager.get_term("joint_control")
        assert abs(float(env.dt) - 0.02) < 1e-6
        assert abs(float(env.sim_dt) - ev.SIM_DT_S) < 1e-6

        state = env.terrain_manager.get_state("locomotion_terrain")
        n = int(schedule["num_envs"])
        state._terrain_levels[:] = torch.tensor(schedule["levels"], device=device, dtype=torch.long)
        state._terrain_types[:] = torch.tensor(schedule["cols"], device=device, dtype=torch.long)
        state.refresh_env_origins()

        for eptr, actor in zip(sim.envs, sim.robot_handles):
            props = sim.gym.get_actor_rigid_shape_properties(eptr, actor)
            for prop in props:
                prop.friction = 1.0
            sim.gym.set_actor_rigid_shape_properties(eptr, actor, props)

        pelvis_idx = sim._body_list.index(ev.HARSH_ADDED_MASS_BODY)
        n_bodies = int(sim.num_bodies)
        true_body_masses = np.zeros((n, n_bodies), dtype=np.float32)
        for ei, (eptr, actor) in enumerate(zip(sim.envs, sim.robot_handles)):
            rb_props = sim.gym.get_actor_rigid_body_properties(eptr, actor)
            assert len(rb_props) == n_bodies, f"{len(rb_props)} != {n_bodies}"
            for bi, p in enumerate(rb_props):
                true_body_masses[ei, bi] = float(p.mass)
        true_total_mass = true_body_masses.sum(axis=1).astype(np.float32)
        p_masses = [float(true_body_masses[ei, pelvis_idx]) for ei in range(n)]

        env.set_is_evaluating()
        vx_tensor = torch.tensor(schedule["vx_list"], dtype=torch.float32, device=device)

        def set_command() -> None:
            cmd = env.command_manager.commands
            cmd.zero_()
            cmd[:, 0] = vx_tensor
            cmd[:, 4] = 1.0

        orig_compute_obs = env._compute_observations

        def locked_compute_obs(*cb_args, **cb_kwargs):
            set_command()
            return orig_compute_obs(*cb_args, **cb_kwargs)

        env._compute_observations = locked_compute_obs

        active_step_ref[0] = -1
        obs_step_tag_ref[0] = -1
        obs_domain_ref[0] = 0
        obs_call_idx_ref[0] = 0
        set_command()
        env.reset_all()
        set_command()
        assert rfi_audit_state["warmup_rfi_enabled_violations"] == 0
        assert rfi_audit_state["applied_substeps"] == 0

        if getattr(term, "_substep_history", None) is not None:
            term._substep_history.zero_()

        kp_t = torch.as_tensor(schedule["kp_scale"], dtype=term._kp_scale.dtype, device=term._kp_scale.device)
        kd_t = torch.as_tensor(schedule["kd_scale"], dtype=term._kd_scale.dtype, device=term._kd_scale.device)
        if term._kp_scale.shape[0] != n:
            term._kp_scale = kp_t.clone()
            term._kd_scale = kd_t.clone()
        else:
            term._kp_scale.copy_(kp_t)
            term._kd_scale.copy_(kd_t)
        if term._rfi_lim_scale.shape[0] != n:
            term._rfi_lim_scale = torch.ones_like(kp_t)
        else:
            term._rfi_lim_scale.fill_(1.0)

        obs_step_tag_ref[0] = -2
        obs_domain_ref[0] = 0
        obs_call_idx_ref[0] = 0
        env._compute_observations()
        obs = env.obs_buf_dict

        if regime == "harsh":
            term.configure_torque_rfi(enabled=True, rfi_lim=float(schedule["rfi_lim"]))
        else:
            term.configure_torque_rfi(enabled=False, rfi_lim=0.0)

        actors = {}
        actor_cfg = {}
        for key, nact in (("lower_body", 15), ("upper_body", 14)):
            acfg = getattr(cfg.algo.config.module_dict, "actor_" + key)
            actor_cfg[key] = acfg
            histories = {k: cfg.observation.groups[k].history_length for k in acfg.input_dim}
            actor = setup_ppo_actor_module(
                env.observation_manager.get_obs_dims(),
                acfg,
                nact,
                0.8 if key == "lower_body" else 0.6,
                device,
                histories,
            )
            actor.load_state_dict(ckpt["actor_model_state_dict"][key], strict=True)
            actors[key] = actor.eval()

        dof_names = list(sim.dof_names)
        leg_idx = torch.tensor([dof_names.index(nm) for nm in ev.LEG_DOF_NAMES], dtype=torch.long, device=device)
        hip_knee_idx = torch.tensor([dof_names.index(nm) for nm in ev.HIP_KNEE_DOF_NAMES], dtype=torch.long, device=device)
        ankle_idx = torch.tensor([dof_names.index(nm) for nm in ev.ANKLE_DOF_NAMES], dtype=torch.long, device=device)
        lower_names = list(cfg.robot.lower_dof_names)
        lower_idx = torch.tensor([dof_names.index(nm) for nm in lower_names], dtype=torch.long, device=device)
        n_lower = len(lower_names)
        knee_names = ["left_knee_joint", "right_knee_joint"]
        knee_idx_list = [dof_names.index(nm) for nm in knee_names]
        lower_tau_lim = env.torque_limits[lower_idx]  # (15,)
        lower_tau_lim_np = lower_tau_lim.detach().cpu().numpy().astype(np.float32)

        feet_idx = env.feet_indices
        dt = float(env.dt)
        decimation = int(round(dt / float(env.sim_dt)))
        steps = int(round(seconds / dt))

        # Replicate realized_env_sha256 audit verbatim
        terrain_h = hashlib.sha256()
        raw_t = getattr(state, "_terrain", None)
        hf_raw = getattr(raw_t, "height_field_raw", None) if raw_t is not None else None
        if hf_raw is not None:
            terrain_h.update(np.ascontiguousarray(hf_raw, dtype=np.float32).tobytes())
        mesh_obj = getattr(raw_t, "mesh", None) if raw_t is not None else None
        if mesh_obj is not None and getattr(mesh_obj, "vertices", None) is not None:
            terrain_h.update(np.ascontiguousarray(mesh_obj.vertices, dtype=np.float32).tobytes())
        if mesh_obj is not None and getattr(mesh_obj, "faces", None) is not None:
            terrain_h.update(np.ascontiguousarray(mesh_obj.faces, dtype=np.int64).tobytes())
        terrain_h.update(np.ascontiguousarray(state.env_origins.detach().cpu().numpy(), dtype=np.float32).tobytes())

        init_h = hashlib.sha256()
        init_h.update(np.ascontiguousarray(sim.robot_root_states.detach().cpu().numpy(), dtype=np.float32).tobytes())
        init_h.update(np.ascontiguousarray(sim.dof_pos.detach().cpu().numpy(), dtype=np.float32).tobytes())
        init_h.update(np.ascontiguousarray(sim.dof_vel.detach().cpu().numpy(), dtype=np.float32).tobytes())
        init_h.update(np.ascontiguousarray(obs["actor_state_obs"].detach().cpu().numpy(), dtype=np.float32).tobytes())

        pelvis_mass_arr = np.asarray(p_masses, dtype=np.float32)
        delay_pre_np = term._substep_delay_steps.detach().cpu().numpy().astype(np.int64).copy()
        obs_noise_spec = {
            gname: {
                "enable_noise": bool(gcfg.enable_noise),
                "terms": {
                    tname: round(float(tcfg.noise), 6)
                    for tname, tcfg in gcfg.terms.items()
                    if float(tcfg.noise) > 0.0
                },
            }
            for gname, gcfg in cfg.observation.groups.items()
            if "actor" in gname
        }
        loco_resolved = cfg.command.setup_terms["locomotion_command"].params
        realized_env_audit_pre = {
            "terrain": str(args.terrain),
            "regime": regime,
            "seed": int(args.seed),
            "sim_fps": int(round(1.0 / float(env.sim_dt))),
            "control_decimation": int(decimation),
            "sim_dt_s": round(float(env.sim_dt), 6),
            "env_dt_s": round(float(env.dt), 6),
            "num_envs": int(n),
            "warmup_protocol": "reset_all_10substeps_zero_action_rfi_off_fifo_zeroed",
            "warmup_substeps_executed": int(rfi_audit_state["warmup_substep_calls"]),
            "terrain_geometry_sha256": terrain_h.hexdigest(),
            "initial_state_sha256": init_h.hexdigest(),
            "kp_scale_sha256": hashlib.sha256(np.ascontiguousarray(term._kp_scale.detach().cpu().numpy(), dtype=np.float32).tobytes()).hexdigest(),
            "kd_scale_sha256": hashlib.sha256(np.ascontiguousarray(term._kd_scale.detach().cpu().numpy(), dtype=np.float32).tobytes()).hexdigest(),
            "delay_500hz_ticks_sha256": hashlib.sha256(delay_pre_np.tobytes()).hexdigest(),
            "pelvis_mass_sha256": hashlib.sha256(pelvis_mass_arr.tobytes()).hexdigest(),
            "rfi_lim_realized": round(float(term._rfi_lim), 6),
            "rfi_enabled_realized": bool(term._randomize_torque_rfi),
            "rfi_noise_sha256": schedule["rfi_noise_sha256"],
            "command_canonical": {
                "stand_prob": float(loco_resolved.get("stand_prob", 0.0)),
                "falcon_stance_resample": bool(loco_resolved.get("falcon_stance_resample", False)),
                "heading_p_gain": float(loco_resolved.get("heading_p_gain", 0.0)),
                "lin_vel_x": [float(x) for x in loco_resolved["command_ranges"]["lin_vel_x"]],
            },
            "obs_noise_spec": obs_noise_spec,
            "obs_noise_mode": "isolated_torch_generator_per_step_domain_and_call_idx",
        }
        realized_env_sha256_pre = hashlib.sha256(
            json.dumps(realized_env_audit_pre, sort_keys=True, separators=(",", ":")).encode("utf-8")
        ).hexdigest()

        # Verify against formal v2.1 reference JSON before any intervention
        ref_doc = json.loads(args.ref_eval_json.read_text())
        ref_reg = ref_doc["terrains"][args.terrain]["checkpoints"][args.ref_label]["regimes"][regime]
        assert realized_env_sha256_pre == ref_reg["realized_env_sha256"], (
            f"realized_env_sha256 mismatch: {realized_env_sha256_pre} != {ref_reg['realized_env_sha256']}"
        )
        assert schedule["schedule_sha256"] == ref_reg["schedule_sha256"], "schedule_sha256 mismatch"
        assert ckpt_sha256 == ref_reg["checkpoint_sha256"], "checkpoint_sha256 mismatch"
        assert schedule["rfi_noise_sha256"] == ref_reg["realized_env_audit"]["rfi_noise_sha256"], "rfi_noise_sha256 mismatch"

        # Apply isolated single-factor intervention if requested
        realized_env_audit_post = copy.deepcopy(realized_env_audit_pre)
        if args.rfi_override_zero:
            term.configure_torque_rfi(enabled=False, rfi_lim=0.0)
            realized_env_audit_post["rfi_lim_realized"] = round(float(term._rfi_lim), 6)
            realized_env_audit_post["rfi_enabled_realized"] = bool(term._randomize_torque_rfi)
            assert realized_env_audit_post["rfi_lim_realized"] == 0.0
            assert realized_env_audit_post["rfi_enabled_realized"] is False

        if delay_overrides_ms:
            for eid, ms in sorted(delay_overrides_ms.items()):
                assert 0 <= eid < n, f"env id {eid} out of range [0, {n})"
                ticks_new = int(round(ms / (ev.SIM_DT_S * 1000.0)))
                assert 0 <= ticks_new < term._substep_history.shape[1], (
                    f"override ticks {ticks_new} exceeds history buffer {term._substep_history.shape[1]}"
                )
                term._substep_delay_steps[eid] = ticks_new
            delay_post_tmp = term._substep_delay_steps.detach().cpu().numpy().astype(np.int64).copy()
            changed_eids = [int(i) for i in np.flatnonzero(delay_post_tmp != delay_pre_np)]
            assert sorted(changed_eids) == sorted(delay_overrides_ms.keys()), (changed_eids, delay_overrides_ms)
            realized_env_audit_post["delay_500hz_ticks_sha256"] = hashlib.sha256(delay_post_tmp.tobytes()).hexdigest()

        delay_post_np = term._substep_delay_steps.detach().cpu().numpy().astype(np.int64).copy()
        realized_env_sha256_post = hashlib.sha256(
            json.dumps(realized_env_audit_post, sort_keys=True, separators=(",", ":")).encode("utf-8")
        ).hexdigest()
        audit_diff_keys = sorted(
            k for k in realized_env_audit_pre if realized_env_audit_pre[k] != realized_env_audit_post[k]
        )
        if args.rfi_override_zero:
            assert audit_diff_keys == ["rfi_enabled_realized", "rfi_lim_realized"], audit_diff_keys
        elif delay_overrides_ms:
            assert audit_diff_keys == ["delay_500hz_ticks_sha256"], audit_diff_keys
        else:
            assert audit_diff_keys == [], audit_diff_keys

        # Precompute effective PD gains on lower joints (N, 15)
        kp_eff_lower = (term._kp_scale * term.p_gains)[:, lower_idx].detach().cpu().numpy().astype(np.float32)
        kd_eff_lower = (term._kd_scale * term.d_gains)[:, lower_idx].detach().cpu().numpy().astype(np.float32)
        kp_eff_lower_t = (term._kp_scale * term.p_gains)[:, lower_idx].clone()
        kd_eff_lower_t = (term._kd_scale * term.d_gains)[:, lower_idx].clone()

        # Allocate compact per-2ms arrays
        foot_fnorm_sub = np.zeros((n, steps, decimation, 2), dtype=np.float32)
        foot_fz_sub = np.zeros((n, steps, decimation, 2), dtype=np.float32)
        foot_z_sub = np.zeros((n, steps, decimation, 2), dtype=np.float32)
        knee_q_sub = np.zeros((n, steps, decimation, 2), dtype=np.float32)
        total_pz_sub = np.zeros((n, steps, decimation), dtype=np.float32)

        sat_hits_by_env_joint = np.zeros((n, n_lower), dtype=np.int64)
        hard_hits_by_env_joint = np.zeros((n, n_lower), dtype=np.int64)
        sat_samples_by_env = np.zeros(n, dtype=np.int64)

        # Sparse saturation event lists
        ev_env: List[np.ndarray] = []
        ev_step: List[np.ndarray] = []
        ev_sub: List[np.ndarray] = []
        ev_j: List[np.ndarray] = []
        ev_tau: List[np.ndarray] = []
        ev_qtgt: List[np.ndarray] = []
        ev_q: List[np.ndarray] = []
        ev_dq: List[np.ndarray] = []
        ev_lfz: List[np.ndarray] = []
        ev_rfz: List[np.ndarray] = []
        ev_dx: List[np.ndarray] = []

        # Per-tick arrays
        alive_pre = np.zeros((n, steps), dtype=bool)
        alive_post = np.zeros((n, steps), dtype=bool)
        reset_occurred = np.zeros((n, steps), dtype=bool)
        push_applied = np.zeros((n, steps), dtype=bool)
        push_dv = np.zeros((n, steps, 3), dtype=np.float32)
        root_h = np.zeros((n, steps), dtype=np.float32)
        root_vx = np.zeros((n, steps), dtype=np.float32)
        root_dx = np.zeros((n, steps), dtype=np.float32)
        root_y = np.zeros((n, steps), dtype=np.float32)

        # Per-env Gate 1 stats
        env_counts = np.zeros(n, dtype=np.int64)
        env_nonfinite = np.zeros(n, dtype=np.int64)
        env_min_h = np.full(n, np.inf, dtype=np.float64)
        env_max_limit = np.zeros(n, dtype=np.float64)
        env_final_dx = np.zeros(n, dtype=np.float64)
        env_max_lateral = np.zeros(n, dtype=np.float64)
        env_hk_max = np.zeros(n, dtype=np.float64)
        env_cur_ankle_gt16 = np.zeros((n, len(ev.ANKLE_DOF_NAMES)), dtype=np.int64)
        env_max_ankle_gt16 = np.zeros((n, len(ev.ANKLE_DOF_NAMES)), dtype=np.int64)
        env_dq_legs_samples: List[List[np.ndarray]] = [[] for _ in range(n)]
        env_ff_sub_samples: List[List[np.ndarray]] = [[] for _ in range(n)]

        # Optional per-tick traces for selected envs (e.g. 5, 7)
        trace_env_set = [e for e in trace_envs if 0 <= e < n]
        trace_data: Dict[str, np.ndarray] = {}
        if trace_env_set:
            nt = len(trace_env_set)
            trace_data = {
                "trace_env_ids": np.asarray(trace_env_set, dtype=np.int32),
                "trace_q_lower": np.zeros((nt, steps, n_lower), dtype=np.float32),
                "trace_q_tgt_lower": np.zeros((nt, steps, n_lower), dtype=np.float32),
                "trace_dq_lower": np.zeros((nt, steps, n_lower), dtype=np.float32),
                "trace_tau_lower_abs_max": np.zeros((nt, steps, n_lower), dtype=np.float32),
                "trace_foot_z_min": np.zeros((nt, steps, 2), dtype=np.float32),
                "trace_foot_fz_mean": np.zeros((nt, steps, 2), dtype=np.float32),
                "trace_foot_fz_max": np.zeros((nt, steps, 2), dtype=np.float32),
                "trace_first50_act_undelayed": np.zeros((nt, 50, n_lower), dtype=np.float32),
                "trace_first50_act_delayed": np.zeros((nt, 50, n_lower), dtype=np.float32),
            }

        mass_t = torch.from_numpy(true_body_masses).to(device=device, dtype=torch.float32)
        x0 = sim.robot_root_states[:, 0].detach().cpu().numpy().copy()
        y0 = sim.robot_root_states[:, 1].detach().cpu().numpy().copy()
        live = np.ones(n, dtype=bool)
        pd_reconstruct_max_err_nm = 0.0
        tau_in_vs_substep_max_err_nm = 0.0

        active_substep_capture = [False]
        substep_cursor = [0]
        cur_step_fnorm = torch.zeros(n, decimation, 2, dtype=torch.float32, device=device)
        cur_step_fz = torch.zeros(n, decimation, 2, dtype=torch.float32, device=device)
        cur_step_foot_z = torch.zeros(n, decimation, 2, dtype=torch.float32, device=device)
        cur_step_knee_q = torch.zeros(n, decimation, 2, dtype=torch.float32, device=device)
        cur_step_pz = torch.zeros(n, decimation, dtype=torch.float32, device=device)
        cur_step_q_tgt = torch.zeros(n, decimation, n_lower, dtype=torch.float32, device=device)
        cur_step_q_in = torch.zeros(n, decimation, n_lower, dtype=torch.float32, device=device)
        cur_step_dq_in = torch.zeros(n, decimation, n_lower, dtype=torch.float32, device=device)
        cur_step_tau_in = torch.zeros(n, decimation, n_lower, dtype=torch.float32, device=device)

        current_step = [0]
        orig_inst_apply = term.apply_actions

        def capture_apply():
            sub_i = int(term._substep_idx)
            idx_c = min(sub_i, decimation - 1)
            if active_substep_capture[0]:
                # Exact PD inputs right before _compute_torques runs
                cur_step_q_in[:, idx_c, :] = sim.dof_pos[:, lower_idx]
                cur_step_dq_in[:, idx_c, :] = sim.dof_vel[:, lower_idx]
            orig_inst_apply()
            if active_substep_capture[0]:
                cur_step_q_tgt[:, idx_c, :] = (
                    term._actions_after_delay * term.action_scales + env.default_dof_pos
                )[:, lower_idx]
                cur_step_tau_in[:, idx_c, :] = term.torques[:, lower_idx]
                if trace_env_set and current_step[0] < 5:
                    g_sub = current_step[0] * decimation + sub_i
                    if g_sub < 50:
                        u_np = term._substep_target[:, lower_idx].detach().cpu().numpy()
                        d_np = term._actions_after_delay[:, lower_idx].detach().cpu().numpy()
                        for ti, eid in enumerate(trace_env_set):
                            trace_data["trace_first50_act_undelayed"][ti, g_sub] = u_np[eid]
                            trace_data["trace_first50_act_delayed"][ti, g_sub] = d_np[eid]

        term.apply_actions = capture_apply

        original_physics = sim.simulate_at_each_physics_step

        def capture_substep_physics(this):
            original_physics()
            if active_substep_capture[0]:
                this.gym.refresh_net_contact_force_tensor(this.sim)
                this.gym.refresh_rigid_body_state_tensor(this.sim)
                idx = min(substep_cursor[0], decimation - 1)
                f_feet = this.contact_forces[:, feet_idx, :]
                cur_step_fnorm[:, idx, :] = torch.norm(f_feet, dim=-1)
                cur_step_fz[:, idx, :] = f_feet[:, :, 2]
                if getattr(this, "_rigid_body_pos", None) is not None:
                    cur_step_foot_z[:, idx, :] = this._rigid_body_pos[:, feet_idx, 2]
                else:
                    cur_step_foot_z[:, idx, :] = this._rigid_body_state[:, feet_idx, 2]
                cur_step_knee_q[:, idx, :] = this.dof_pos[:, knee_idx_list]
                cur_step_pz[:, idx] = torch.einsum("eb,eb->e", mass_t, this._rigid_body_vel[:, :, 2])
                substep_cursor[0] += 1

        sim.simulate_at_each_physics_step = types.MethodType(capture_substep_physics, sim)

        pushes = copy.deepcopy(schedule["pushes"])
        push_by_step: Dict[int, List[Dict[str, Any]]] = {}
        for ev_p in pushes:
            push_by_step.setdefault(int(ev_p["step"]), []).append(ev_p)

        original_check = env._check_termination

        def check_and_capture(this):
            nonlocal pd_reconstruct_max_err_nm, tau_in_vs_substep_max_err_nm
            original_check()
            s_idx = current_step[0]
            root = sim.robot_root_states
            q_cur, dq_cur = sim.dof_pos, sim.dof_vel
            limits = sim.hard_dof_pos_limits
            violation = torch.maximum(limits[:, 0] - q_cur, q_cur - limits[:, 1]).clamp_min(0.0).amax(1)
            finite = (
                torch.isfinite(root).all(1)
                & torch.isfinite(q_cur).all(1)
                & torch.isfinite(dq_cur).all(1)
                & torch.isfinite(this.obs_buf_dict["actor_state_obs"]).all(1)
            )
            ok = finite.detach().cpu().numpy().astype(bool)
            root_np = root.detach().cpu().numpy()
            vel = quat_rotate_inverse(root[:, 3:7], root[:, 7:10], w_last=True)
            hv = state.base_heights.reshape(-1).detach().cpu().numpy()
            vx_actual = vel[:, 0].detach().cpu().numpy()
            lim_np = violation.detach().cpu().numpy()
            reset_buf_np = this.reset_buf.detach().cpu().numpy().astype(bool)
            timed = this.time_out_buf.detach().cpu().numpy().astype(bool)

            fn_np = cur_step_fnorm.detach().cpu().numpy()
            fz_np = cur_step_fz.detach().cpu().numpy()
            fzz_np = cur_step_foot_z.detach().cpu().numpy()
            kq_np = cur_step_knee_q.detach().cpu().numpy()
            pz_np = cur_step_pz.detach().cpu().numpy()

            foot_fnorm_sub[:, s_idx] = fn_np
            foot_fz_sub[:, s_idx] = fz_np
            foot_z_sub[:, s_idx] = fzz_np
            knee_q_sub[:, s_idx] = kq_np
            total_pz_sub[:, s_idx] = pz_np

            dx_np = root_np[:, 0] - x0
            dy_np = root_np[:, 1] - y0
            root_h[:, s_idx] = hv
            root_vx[:, s_idx] = vx_actual
            root_dx[:, s_idx] = dx_np
            root_y[:, s_idx] = dy_np
            reset_occurred[:, s_idx] = reset_buf_np

            tau_sub_t = cur_step_tau_in
            q_sub_t = cur_step_q_in
            dq_sub_t = cur_step_dq_in
            q_tgt_sub_t = cur_step_q_tgt
            tau_diff_m = float((tau_sub_t - term.torques_substep[:, :, lower_idx]).abs().max().item())
            if tau_diff_m > tau_in_vs_substep_max_err_nm:
                tau_in_vs_substep_max_err_nm = tau_diff_m
            tau_lim_v = lower_tau_lim.view(1, 1, -1)
            sat_mask_t = tau_sub_t.abs() >= 0.95 * tau_lim_v
            hard_mask_t = tau_sub_t.abs() >= 0.999 * tau_lim_v

            if (regime == "clean") or args.rfi_override_zero:
                raw_pd = kp_eff_lower_t.unsqueeze(1) * (q_tgt_sub_t - q_sub_t) - kd_eff_lower_t.unsqueeze(1) * dq_sub_t
                pred_pd = torch.clamp(raw_pd, -tau_lim_v, tau_lim_v)
                live_t = torch.from_numpy(live & ok).to(device=device)
                if live_t.any():
                    err_m = float((pred_pd[live_t] - tau_sub_t[live_t]).abs().max().item())
                    if err_m > pd_reconstruct_max_err_nm:
                        pd_reconstruct_max_err_nm = err_m

            tau_sub_np = tau_sub_t.detach().cpu().numpy()
            q_sub_np = q_sub_t.detach().cpu().numpy()
            dq_sub_np = dq_sub_t.detach().cpu().numpy()
            q_tgt_np = q_tgt_sub_t.detach().cpu().numpy()
            sat_np = sat_mask_t.detach().cpu().numpy()
            hard_np = hard_mask_t.detach().cpu().numpy()
            dq_legs_np = term.dof_vel_substep[:, :, leg_idx].abs().detach().cpu().numpy()
            dq_hk_max_np = term.dof_vel_substep[:, :, hip_knee_idx].abs().amax(dim=(1, 2)).detach().cpu().numpy()
            dq_ank_np = term.dof_vel_substep[:, :, ankle_idx].abs().detach().cpu().numpy()

            live_pre_np = live.copy()
            live_ok_ids = np.flatnonzero(live_pre_np & ok)
            for eid in live_ok_ids:
                env_counts[eid] += 1
                env_min_h[eid] = min(env_min_h[eid], float(hv[eid]))
                env_max_limit[eid] = max(env_max_limit[eid], float(lim_np[eid]))
                env_final_dx[eid] = float(dx_np[eid])
                env_max_lateral[eid] = max(env_max_lateral[eid], float(abs(dy_np[eid])))
                env_hk_max[eid] = max(env_hk_max[eid], float(dq_hk_max_np[eid]))
                env_dq_legs_samples[eid].append(dq_legs_np[eid].reshape(-1))
                env_ff_sub_samples[eid].append(fn_np[eid].reshape(-1))
                for sub_i in range(decimation):
                    exc = dq_ank_np[eid, sub_i] > ev.ANKLE_GT16_LIMIT_RAD_S
                    env_cur_ankle_gt16[eid] = np.where(exc, env_cur_ankle_gt16[eid] + 1, 0)
                    env_max_ankle_gt16[eid] = np.maximum(env_max_ankle_gt16[eid], env_cur_ankle_gt16[eid])
                sat_hits_by_env_joint[eid] += sat_np[eid].sum(axis=0)
                hard_hits_by_env_joint[eid] += hard_np[eid].sum(axis=0)
                sat_samples_by_env[eid] += decimation * n_lower

                if sat_np[eid].any():
                    sub_ids, j_ids = np.nonzero(sat_np[eid])
                    m_cnt = len(sub_ids)
                    ev_env.append(np.full(m_cnt, eid, dtype=np.int16))
                    ev_step.append(np.full(m_cnt, s_idx, dtype=np.int16))
                    ev_sub.append(sub_ids.astype(np.int8))
                    ev_j.append(j_ids.astype(np.int8))
                    ev_tau.append(tau_sub_np[eid, sub_ids, j_ids].astype(np.float32))
                    ev_qtgt.append(q_tgt_np[eid, sub_ids, j_ids].astype(np.float32))
                    ev_q.append(q_sub_np[eid, sub_ids, j_ids].astype(np.float32))
                    ev_dq.append(dq_sub_np[eid, sub_ids, j_ids].astype(np.float32))
                    ev_lfz.append(fz_np[eid, sub_ids, 0].astype(np.float32))
                    ev_rfz.append(fz_np[eid, sub_ids, 1].astype(np.float32))
                    ev_dx.append(np.full(m_cnt, float(dx_np[eid]), dtype=np.float32))

            for eid in np.flatnonzero(live_pre_np & (~ok)):
                env_nonfinite[eid] += 1

            if trace_env_set:
                for ti, eid in enumerate(trace_env_set):
                    trace_data["trace_q_lower"][ti, s_idx] = q_sub_np[eid, -1]
                    trace_data["trace_q_tgt_lower"][ti, s_idx] = q_tgt_np[eid, -1]
                    trace_data["trace_dq_lower"][ti, s_idx] = dq_sub_np[eid, -1]
                    trace_data["trace_tau_lower_abs_max"][ti, s_idx] = np.abs(tau_sub_np[eid]).max(axis=0)
                    trace_data["trace_foot_z_min"][ti, s_idx] = fzz_np[eid].min(axis=0)
                    trace_data["trace_foot_fz_mean"][ti, s_idx] = fz_np[eid].mean(axis=0)
                    trace_data["trace_foot_fz_max"][ti, s_idx] = fz_np[eid].max(axis=0)

            bad = reset_buf_np | timed
            live[:] &= ok & (~bad)
            alive_post[:, s_idx] = live.copy()

        env._check_termination = types.MethodType(check_and_capture, env)

        with torch.inference_mode():
            for step in range(steps):
                current_step[0] = step
                active_step_ref[0] = step
                obs_step_tag_ref[0] = step
                obs_domain_ref[0] = 0
                obs_call_idx_ref[0] = 0
                alive_pre[:, step] = live.copy()

                step_pushes = push_by_step.get(step)
                if step_pushes:
                    pushed_eids = []
                    for ev_p in step_pushes:
                        eid = ev_p["env"]
                        if live[eid]:
                            dv = torch.tensor(ev_p["delta_v"], dtype=sim.robot_root_states.dtype, device=device)
                            sim.robot_root_states[eid, 7:10] += dv
                            pushed_eids.append(eid)
                            push_applied[eid, step] = True
                            push_dv[eid, step] = np.asarray(ev_p["delta_v"], dtype=np.float32)
                    if pushed_eids:
                        sim.set_actor_root_state_tensor_robots(
                            torch.tensor(pushed_eids, dtype=torch.long, device=device),
                            sim.robot_root_states,
                        )

                set_command()
                acts = []
                for key in ("lower_body", "upper_body"):
                    packed = torch.cat([obs[k] for k in actor_cfg[key].input_dim], dim=1)
                    acts.append(actors[key].act_inference({"actor_obs": packed}))
                action = torch.cat(acts, dim=1)
                substep_cursor[0] = 0
                active_substep_capture[0] = True
                try:
                    obs, _, _, _ = env.step({"actions": action})
                finally:
                    active_substep_capture[0] = False
                assert substep_cursor[0] == decimation, (step, substep_cursor[0], decimation)

                if step % 250 == 0 or step == steps - 1:
                    print(
                        json.dumps({
                            "label": args.label,
                            "terrain": args.terrain,
                            "regime": regime,
                            "rfi0": bool(args.rfi_override_zero),
                            "delay_ovr": delay_overrides_ms,
                            "step": step,
                            "alive": int(live.sum()),
                            "elapsed_s": round(time.time() - start, 1),
                        }),
                        flush=True,
                    )

        # Post-rollout audit assertions
        expected_reg_calls = int(ref_reg["rfi_applied_audit"]["obs_noise_regular_calls"])
        assert rfi_audit_state["obs_noise_regular_calls"] == expected_reg_calls, (
            rfi_audit_state["obs_noise_regular_calls"],
            expected_reg_calls,
        )
        assert rfi_audit_state["warmup_rfi_enabled_violations"] == 0, rfi_audit_state
        assert rfi_audit_state["order_errors"] == 0, rfi_audit_state
        assert rfi_audit_state["substep_calls_total"] == 10010, rfi_audit_state

        if (regime == "harsh") and (not args.rfi_override_zero):
            assert rfi_audit_state["applied_substeps"] == 10000, rfi_audit_state
            assert rfi_audit_state["applied_slice_sha256"].hexdigest() == rfi_audit_state["expected_rfi_noise_sha256"]
        else:
            assert rfi_audit_state["applied_substeps"] == 0, rfi_audit_state
            assert rfi_audit_state["applied_delta_abs_max"] == 0.0, rfi_audit_state

        if ((regime == "clean") or args.rfi_override_zero) and pd_reconstruct_max_err_nm > 0.05:
            raise AssertionError(f"PD reconstruction error too large: {pd_reconstruct_max_err_nm} Nm")
        assert tau_in_vs_substep_max_err_nm < 1e-5, f"tau_in != torques_substep: {tau_in_vs_substep_max_err_nm}"

        # Independent FIFO verification on first 50 substeps (5 control ticks) for trace envs
        delay_fifo_check: Dict[str, Any] = {}
        if trace_env_set:
            for ti, eid in enumerate(trace_env_set):
                u_seq = trace_data["trace_first50_act_undelayed"][ti]
                d_seq = trace_data["trace_first50_act_delayed"][ti]
                k_d = int(delay_post_np[eid])
                u_nz = np.flatnonzero(np.max(np.abs(u_seq), axis=1) > 1e-7)
                d_nz = np.flatnonzero(np.max(np.abs(d_seq), axis=1) > 1e-7)
                recon = np.zeros_like(d_seq)
                if k_d < len(u_seq):
                    recon[k_d:] = u_seq[: len(u_seq) - k_d]
                fifo_err = float(np.max(np.abs(d_seq - recon)))
                assert fifo_err < 1e-6, f"FIFO mismatch env {eid} delay={k_d}: err={fifo_err}"
                delay_fifo_check[str(eid)] = {
                    "delay_ticks_pre": int(delay_pre_np[eid]),
                    "delay_ticks_post": k_d,
                    "first_nonzero_undelayed_substep": int(u_nz[0]) if u_nz.size > 0 else None,
                    "first_nonzero_delayed_substep": int(d_nz[0]) if d_nz.size > 0 else None,
                    "fifo_first50_max_err": fifo_err,
                }

        # Exact Gate 1 summary parity
        flat_ff_sub = np.concatenate([np.concatenate(s) for s in env_ff_sub_samples if s])
        diag_f_sub_p95 = float(np.quantile(flat_ff_sub, 0.95))
        ref_f_sub_p95 = float(ref_reg["foot_contact_force_substep_p95_exact_n"])
        diff_ff = abs(diag_f_sub_p95 - ref_f_sub_p95)
        diag_sat_hits = int(sat_hits_by_env_joint.sum())
        diag_sat_samples = int(sat_samples_by_env.sum())
        ref_sat_hits = int(ref_reg["lower_torque_sat_hits"])
        ref_sat_samples = int(ref_reg["lower_torque_sat_samples"])

        tol_rad = math.radians(10.0)
        episode_summaries = []
        diag_passed = 0
        for eid in range(n):
            survived = bool(live[eid] and env_counts[eid] >= steps)
            goal_dist = float(schedule["goal_distances"][eid])
            behavior = bool(
                survived
                and env_final_dx[eid] >= goal_dist
                and env_max_lateral[eid] <= 3.5
                and env_min_h[eid] >= 0.35
            )
            quality = bool(env_nonfinite[eid] == 0 and env_max_limit[eid] <= tol_rad)
            passed = bool(behavior and quality)
            if passed:
                diag_passed += 1
            reason = ev.classify_failure(
                passed=passed,
                survived=survived,
                nonfinite_count=int(env_nonfinite[eid]),
                min_h=float(env_min_h[eid]),
                max_excess_rad=float(env_max_limit[eid]),
                tol_rad=tol_rad,
                final_dx=float(env_final_dx[eid]),
                goal_dist=goal_dist,
                max_lateral=float(env_max_lateral[eid]),
            )
            ff_e = np.concatenate(env_ff_sub_samples[eid]) if env_ff_sub_samples[eid] else np.zeros(1, dtype=np.float32)
            episode_summaries.append({
                "episode": int(eid),
                "survived": survived,
                "passed": passed,
                "failure_reason": reason,
                "distance_m": round(float(env_final_dx[eid]), 4),
                "goal_distance_m": round(goal_dist, 4),
                "max_lateral_m": round(float(env_max_lateral[eid]), 4),
                "min_base_height_m": round(float(env_min_h[eid]), 4),
                "max_joint_limit_excess_deg": round(math.degrees(float(env_max_limit[eid])), 4),
                "nonfinite_steps": int(env_nonfinite[eid]),
                "vx_cmd": float(schedule["vx_list"][eid]),
                "level": int(schedule["levels"][eid]),
                "col": int(schedule["cols"][eid]),
                "delay_pre_ms": int(delay_pre_np[eid] * 2),
                "delay_post_ms": int(delay_post_np[eid] * 2),
                "sat_hits": int(sat_hits_by_env_joint[eid].sum()),
                "hard_hits": int(hard_hits_by_env_joint[eid].sum()),
                "sat_samples": int(sat_samples_by_env[eid]),
                "hk_max_rad_s": round(float(env_hk_max[eid]), 4),
                "ankle_max_consec_gt16_ms": float(env_max_ankle_gt16[eid].max() * 2),
                "foot_p95_n": round(float(np.quantile(ff_e, 0.95)), 4),
            })

        is_unintervened = (not args.rfi_override_zero) and (not delay_overrides_ms)
        if is_unintervened:
            print(
                f"REPRO_CHECK {args.terrain}/{regime}/{args.label}: "
                f"pass={diag_passed}/{ref_reg['passed']} "
                f"sat={diag_sat_hits}/{ref_sat_hits} "
                f"p95={diag_f_sub_p95:.4f}/{ref_f_sub_p95:.4f} (|diff|={diff_ff:.4f} N) "
                f"pd_err={pd_reconstruct_max_err_nm:.6f} Nm",
                flush=True,
            )
            assert diff_ff <= 1.0, f"f_sub_p95 drift > 1.0 N: {diag_f_sub_p95} vs {ref_f_sub_p95}"
        else:
            print(
                f"INTERVENTION {args.terrain}/{regime}/{args.label} "
                f"rfi0={bool(args.rfi_override_zero)} delay_ovr={delay_overrides_ms}: "
                f"pass={diag_passed}/{ref_reg['passed']} "
                f"sat={diag_sat_hits}/{ref_sat_hits} "
                f"p95={diag_f_sub_p95:.4f}/{ref_f_sub_p95:.4f} (delta={diag_f_sub_p95 - ref_f_sub_p95:+.4f} N)",
                flush=True,
            )

        def _cat(lst: List[np.ndarray], dtype) -> np.ndarray:
            return np.concatenate(lst, axis=0) if lst else np.zeros(0, dtype=dtype)

        npz_path = Path(args.out_prefix + ".npz")
        meta_path = Path(args.out_prefix + ".json")
        npz_path.parent.mkdir(parents=True, exist_ok=True)

        save_dict: Dict[str, Any] = {
            "foot_fnorm_sub": foot_fnorm_sub,
            "foot_fz_sub": foot_fz_sub,
            "foot_z_sub": foot_z_sub,
            "knee_q_sub": knee_q_sub,
            "total_pz_sub": total_pz_sub,
            "sat_hits_by_env_joint": sat_hits_by_env_joint,
            "hard_hits_by_env_joint": hard_hits_by_env_joint,
            "sat_samples_by_env": sat_samples_by_env,
            "sat_ev_env": _cat(ev_env, np.int16),
            "sat_ev_step": _cat(ev_step, np.int16),
            "sat_ev_sub": _cat(ev_sub, np.int8),
            "sat_ev_joint": _cat(ev_j, np.int8),
            "sat_ev_tau": _cat(ev_tau, np.float32),
            "sat_ev_q_tgt": _cat(ev_qtgt, np.float32),
            "sat_ev_q": _cat(ev_q, np.float32),
            "sat_ev_dq": _cat(ev_dq, np.float32),
            "sat_ev_left_fz": _cat(ev_lfz, np.float32),
            "sat_ev_right_fz": _cat(ev_rfz, np.float32),
            "sat_ev_dx": _cat(ev_dx, np.float32),
            "alive_pre": alive_pre,
            "alive_post": alive_post,
            "reset_occurred": reset_occurred,
            "push_applied": push_applied,
            "push_dv": push_dv,
            "root_h": root_h,
            "root_vx": root_vx,
            "root_dx": root_dx,
            "root_y": root_y,
            "levels": np.asarray(schedule["levels"], dtype=np.int32),
            "cols": np.asarray(schedule["cols"], dtype=np.int32),
            "vx_cmd": np.asarray(schedule["vx_list"], dtype=np.float32),
            "goal_distances": np.asarray(schedule["goal_distances"], dtype=np.float32),
            "delay_500hz_ticks_pre": delay_pre_np.astype(np.int32),
            "delay_500hz_ticks_post": delay_post_np.astype(np.int32),
            "kp_scale": term._kp_scale.detach().cpu().numpy().astype(np.float32),
            "kd_scale": term._kd_scale.detach().cpu().numpy().astype(np.float32),
            "kp_eff_lower": kp_eff_lower,
            "kd_eff_lower": kd_eff_lower,
            "pelvis_mass": pelvis_mass_arr,
            "true_total_mass": true_total_mass,
            "lower_dof_names": np.asarray(lower_names),
            "torque_limits_lower": lower_tau_lim_np,
        }
        save_dict.update(trace_data)
        np.savez_compressed(npz_path, **save_dict)

        meta = {
            "label": args.label,
            "ref_label": args.ref_label,
            "terrain": args.terrain,
            "regime": regime,
            "seed": int(args.seed),
            "ckpt_path": str(ckpt_path),
            "ckpt_sha256": ckpt_sha256,
            "ckpt_iter": int(ckpt_iter),
            "diagnostic_only_not_for_gate1_acceptance": True,
            "rfi_override_zero": bool(args.rfi_override_zero),
            "override_delay_env_ms": delay_overrides_ms,
            "schedule_sha256": schedule["schedule_sha256"],
            "reference_eval_json": str(args.ref_eval_json),
            "reference_eval_json_sha256": hashlib.sha256(args.ref_eval_json.read_bytes()).hexdigest(),
            "scheduled_rfi_noise_sha256": schedule["rfi_noise_sha256"],
            "realized_env_sha256_pre": realized_env_sha256_pre,
            "realized_env_sha256_post": realized_env_sha256_post,
            "audit_diff_keys": audit_diff_keys,
            "delay_500hz_ticks_pre": delay_pre_np.tolist(),
            "delay_500hz_ticks_post": delay_post_np.tolist(),
            "pd_reconstruct_max_err_nm": float(pd_reconstruct_max_err_nm),
            "tau_in_vs_substep_max_err_nm": float(tau_in_vs_substep_max_err_nm),
            "delay_fifo_check": delay_fifo_check,
            "lower_dof_names": lower_names,
            "knee_dof_names": knee_names,
            "ref_passed": int(ref_reg["passed"]),
            "diag_passed": int(diag_passed),
            "ref_sat_hits": ref_sat_hits,
            "diag_sat_hits": diag_sat_hits,
            "ref_sat_samples": ref_sat_samples,
            "diag_sat_samples": diag_sat_samples,
            "ref_f_sub_p95_exact_n": ref_f_sub_p95,
            "diag_f_sub_p95_exact_n": diag_f_sub_p95,
            "rfi_audit_summary": {
                "substep_calls_total": int(rfi_audit_state["substep_calls_total"]),
                "warmup_substep_calls": int(rfi_audit_state["warmup_substep_calls"]),
                "warmup_rfi_enabled_violations": int(rfi_audit_state["warmup_rfi_enabled_violations"]),
                "applied_substeps": int(rfi_audit_state["applied_substeps"]),
                "applied_delta_abs_max": float(rfi_audit_state["applied_delta_abs_max"]),
                "applied_delta_abs_sum": float(rfi_audit_state["applied_delta_abs_sum"]),
                "order_errors": int(rfi_audit_state["order_errors"]),
                "applied_slice_sha256": rfi_audit_state["applied_slice_sha256"].hexdigest(),
                "expected_rfi_noise_sha256": rfi_audit_state["expected_rfi_noise_sha256"],
                "obs_noise_regular_calls": int(rfi_audit_state["obs_noise_regular_calls"]),
                "obs_noise_final_calls": int(rfi_audit_state["obs_noise_final_calls"]),
            },
            "episode_summaries": episode_summaries,
            "npz_path": str(npz_path),
            "npz_size_bytes": int(npz_path.stat().st_size),
            "elapsed_s": round(time.time() - start, 2),
        }
        meta_path.write_text(json.dumps(meta, indent=2) + "\n")
        print(f"SAVED {npz_path} ({meta['npz_size_bytes']} bytes, {meta['elapsed_s']}s)", flush=True)
    finally:
        env.simulator.gym.destroy_sim(env.simulator.sim)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--terrain", required=True, choices=["stairs_down", "stairs_up"])
    parser.add_argument("--regime", required=True, choices=["clean", "harsh"])
    parser.add_argument("--label", required=True)
    parser.add_argument("--ckpt", required=True)
    parser.add_argument("--ref-eval-json", required=True, type=Path)
    parser.add_argument("--ref-label", required=True)
    parser.add_argument("--out-prefix", required=True)
    parser.add_argument("--seed", type=int, choices=[20261215], default=20261215)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--rfi-override-zero", action="store_true")
    parser.add_argument("--override-delay-env-ms", default="")
    parser.add_argument("--save-env-traces", default="")
    args = parser.parse_args()
    if any(Path(args.out_prefix + s).exists() for s in (".npz", ".json")):
        parser.error(f"output already exists: {args.out_prefix}")
    run_worker(args)


if __name__ == "__main__":
    main()
