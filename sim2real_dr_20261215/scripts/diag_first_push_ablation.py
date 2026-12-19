"""Stage 1 isolated first-push removal ablation on frozen r3b_nonfoot_100 and r3b_ctrl_100.

Runs harsh (n=24, 20s, seed=20261215) in isolated --worker subprocesses, comparing:
- orig: unmodified scheduled pushes
- no_first_push: ONLY the first scheduled push on target_env has applied_delta_v = [0,0,0],
  while preserving the exact same pushed_eids list/order and set_actor_root_state_tensor_robots call,
  identical exogenous DR/RFI/obs-noise/subsequent pushes, and closed-loop policy rollout.

Verifies exact pre-push trajectory identity (step < target_step) on unrounded float32 tensors and
deletes temporary worker .npz/.json files immediately after merging into one compact report JSON.
"""
from __future__ import annotations

import argparse
import copy
import hashlib
import json
import math
from pathlib import Path
import subprocess
import sys
import time
import types
from typing import Any, Dict, List

import numpy as np

SCRIPTS_DIR = Path("/data/g1_stairs_work/sim2real_dr_20261215/scripts")
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))

import eval_teacher_dr_stress as ev  # noqa: E402

OUT_DIR_DEFAULT = Path("/data/g1_stairs_work/sim2real_dr_20261215/evals/diag_per_link_contacts_20261217")
CKPT_NONFOOT = "/data/g1_stairs_work/sim2real_dr_20261215/teachers/sim2real_dr_20261215/20261217_014508-joint_stairs_dr_run3b_nonfoot-locomotion/model_75296.pt"
CKPT_CTRL = "/data/g1_stairs_work/sim2real_dr_20261215/teachers/sim2real_dr_20261215/20261217_012716-joint_stairs_dr_run3b_ctrl-locomotion/model_75296.pt"

CASES = [
    ("r3b_nonfoot_100", CKPT_NONFOOT, "stairs_down", 13, 133),
    ("r3b_nonfoot_100", CKPT_NONFOOT, "stairs_up", 22, 132),
    ("r3b_ctrl_100", CKPT_CTRL, "stairs_down", 13, 133),
    ("r3b_ctrl_100", CKPT_CTRL, "stairs_up", 22, 132),
]

DT_SUB = 0.002
WIN_SUBSTEPS = 10


def _sliding_sum_2d(arr: np.ndarray, w: int = WIN_SUBSTEPS) -> np.ndarray:
    if arr.shape[0] < w:
        return np.zeros((0, arr.shape[1]), dtype=np.float64)
    csum = np.concatenate((np.zeros((1, arr.shape[1]), dtype=np.float64), np.cumsum(arr, axis=0, dtype=np.float64)), axis=0)
    return csum[w:] - csum[:-w]


def _resolve_local_dof_indices(dof_names: List[str]) -> Dict[str, Any]:
    leg_idx: List[int] = []
    hip_knee_idx: List[int] = []
    ankle_idx: List[int] = []
    lower_idx: List[int] = []
    knee_idx: List[int] = []
    for i, name in enumerate(dof_names):
        if any(tok in name for tok in ("hip", "knee", "ankle")):
            lower_idx.append(i)
        if any(tok in name for tok in ("hip", "knee")):
            leg_idx.append(i)
            hip_knee_idx.append(i)
        if "knee" in name:
            knee_idx.append(i)
        if "ankle" in name:
            ankle_idx.append(i)
            leg_idx.append(i)
    left_knee_local = leg_idx.index(dof_names.index("left_knee_joint"))
    right_knee_local = leg_idx.index(dof_names.index("right_knee_joint"))
    return {
        "leg_idx": leg_idx,
        "hip_knee_idx": hip_knee_idx,
        "ankle_idx": ankle_idx,
        "lower_idx": lower_idx,
        "knee_idx": knee_idx,
        "left_knee_local": left_knee_local,
        "right_knee_local": right_knee_local,
    }


def run_worker(args: argparse.Namespace) -> None:
    import isaacgym  # noqa: F401
    import torch
    from holosoma.agents.modules.module_utils import setup_ppo_actor_module
    from holosoma.utils.rotations import quat_rotate_inverse
    from holosoma.utils.sim_utils import setup_simulation_environment

    start = time.time()
    ckpt_path = Path(args.ckpt).resolve()
    ckpt, ckpt_sha256, ckpt_iter = ev.validate_checkpoint_cpu(ckpt_path)

    regime = "harsh"
    n_envs = 24
    seconds = 20.0
    schedule = ev.build_regime_schedule(regime, n_envs, seconds, args.seed)
    target_env = int(args.target_env)

    target_pushes = [p for p in schedule["pushes"] if int(p["env"]) == target_env]
    assert target_pushes, f"No pushes scheduled for target_env={target_env}"
    first_push_step = min(int(p["step"]) for p in target_pushes)
    if args.expected_first_push_step >= 0:
        assert first_push_step == int(args.expected_first_push_step), (
            f"Expected first_push_step={args.expected_first_push_step} for {args.terrain}#{target_env}, got {first_push_step}"
        )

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
        body_names = list(sim._body_list)
        n_bodies = int(sim.num_bodies)
        p_masses = []
        for eptr, actor in zip(sim.envs, sim.robot_handles):
            rb_props = sim.gym.get_actor_rigid_body_properties(eptr, actor)
            p_masses.append(float(rb_props[pelvis_idx].mass))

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

        term.configure_torque_rfi(enabled=True, rfi_lim=float(schedule["rfi_lim"]))

        feet_idx = env.feet_indices
        feet_list = [int(i) for i in feet_idx.tolist()]
        nonfoot_list = [i for i in range(n_bodies) if i not in set(feet_list)]
        nonfoot_names = [body_names[i] for i in nonfoot_list]
        nonfoot_idx_t = torch.tensor(nonfoot_list, dtype=torch.long, device=device)

        dof_names = list(env.robot_config.dof_names)
        idx_map = _resolve_local_dof_indices(dof_names)
        leg_idx = idx_map["leg_idx"]
        hip_knee_idx = idx_map["hip_knee_idx"]
        ankle_idx = idx_map["ankle_idx"]
        lower_idx = idx_map["lower_idx"]
        knee_idx = idx_map["knee_idx"]
        left_knee_local = idx_map["left_knee_local"]
        right_knee_local = idx_map["right_knee_local"]
        lower_tau_lim = torch.as_tensor(env.robot_config.dof_effort_limit_list, device=device, dtype=torch.float32)[lower_idx]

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

        dt = float(env.dt)
        decimation = int(round(dt / float(env.sim_dt)))
        steps = int(round(seconds / dt))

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
        delay_realized = term._substep_delay_steps.detach().cpu().numpy().astype(np.int64)
        realized_env_audit: Dict[str, Any] = {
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
            "delay_500hz_ticks_sha256": hashlib.sha256(delay_realized.tobytes()).hexdigest(),
            "pelvis_mass_sha256": hashlib.sha256(pelvis_mass_arr.tobytes()).hexdigest(),
            "rfi_lim_realized": round(float(term._rfi_lim), 6),
            "rfi_enabled_realized": bool(term._randomize_torque_rfi),
            "rfi_noise_sha256": schedule["rfi_noise_sha256"],
        }

        n_dofs = int(sim.dof_pos.shape[1])
        n_act = int(env.dim_actions)
        pre_root_states = np.zeros((n, steps, 13), dtype=np.float32)
        pre_dof_pos = np.zeros((n, steps, n_dofs), dtype=np.float32)
        pre_dof_vel = np.zeros((n, steps, n_dofs), dtype=np.float32)
        actions_seq = np.zeros((n, steps, n_act), dtype=np.float32)
        nonfoot_norm = np.zeros((n, steps, decimation, len(nonfoot_list)), dtype=np.float32)
        foot_norm = np.zeros((n, steps, decimation, 2), dtype=np.float32)
        alive_post = np.zeros((n, steps), dtype=bool)
        root_h = np.zeros((n, steps), dtype=np.float32)
        root_dx = np.zeros((n, steps), dtype=np.float32)

        live = np.ones(n, dtype=bool)
        termination = ["survived"] * n
        x0 = sim.robot_root_states[:, 0].detach().cpu().numpy().copy()
        y0 = sim.robot_root_states[:, 1].detach().cpu().numpy().copy()
        max_dx_arr = np.zeros(n, dtype=np.float64)
        max_hk_arr = np.zeros(n, dtype=np.float64)
        max_ankle_arr = np.zeros(n, dtype=np.float64)
        max_knee_arr = np.zeros(n, dtype=np.float64)
        env_tau_sat_hits = np.zeros(n, dtype=np.int64)
        env_tau_samples = np.zeros(n, dtype=np.int64)
        env_foot_forces_substep_samples: List[List[np.ndarray]] = [[] for _ in range(n)]

        target_trace: List[Dict[str, Any]] = []
        term_capture: Dict[str, Any] = {}

        tm = env.termination_manager
        orig_tm_check = tm.check

        def audited_tm_check(this_tm):
            res_f, to_f = orig_tm_check()
            per_term = {}
            for tname, tcfg in zip(this_tm._term_names, this_tm._term_cfgs):
                if tname in this_tm._term_instances:
                    tval = this_tm._term_instances[tname](this_tm.env, **tcfg.params)
                else:
                    tval = this_tm._term_funcs[tname](this_tm.env, **tcfg.params)
                per_term[str(tname)] = tval.detach().cpu().numpy().astype(bool)
            term_capture.clear()
            term_capture.update(per_term)
            return res_f, to_f

        tm.check = types.MethodType(audited_tm_check, tm)

        active_substep_capture = [False]
        substep_cursor = [0]
        cur_nf_norm = torch.zeros(n, decimation, len(nonfoot_list), dtype=torch.float32, device=device)
        cur_foot_norm = torch.zeros(n, decimation, 2, dtype=torch.float32, device=device)
        cur_foot_fz = torch.zeros(n, decimation, 2, dtype=torch.float32, device=device)

        original_physics = sim.simulate_at_each_physics_step

        def capture_substep_physics(this):
            original_physics()
            if active_substep_capture[0]:
                this.gym.refresh_net_contact_force_tensor(this.sim)
                idx = min(substep_cursor[0], decimation - 1)
                cf_all = this.contact_forces
                cur_nf_norm[:, idx, :] = torch.norm(cf_all[:, nonfoot_idx_t, :], dim=-1)
                fvec = cf_all[:, feet_idx, :]
                cur_foot_norm[:, idx, :] = torch.norm(fvec, dim=-1)
                cur_foot_fz[:, idx, :] = fvec[:, :, 2]
                substep_cursor[0] += 1

        sim.simulate_at_each_physics_step = types.MethodType(capture_substep_physics, sim)

        pushes = copy.deepcopy(schedule["pushes"])
        push_by_step: Dict[int, List[Dict[str, Any]]] = {}
        for ev_p in pushes:
            push_by_step.setdefault(int(ev_p["step"]), []).append(ev_p)

        push_log: List[Dict[str, Any]] = []
        current_step = [0]
        original_check = env._check_termination

        def check_and_capture(this):
            original_check()
            s_idx = current_step[0]
            assert substep_cursor[0] == decimation, f"Missing substeps at step {s_idx}: {substep_cursor[0]}"
            root = sim.robot_root_states
            q_cur, dq_cur = sim.dof_pos, sim.dof_vel
            vel = quat_rotate_inverse(root[:, 3:7], root[:, 7:10], w_last=True)
            finite = (
                torch.isfinite(root).all(1)
                & torch.isfinite(q_cur).all(1)
                & torch.isfinite(dq_cur).all(1)
                & torch.isfinite(this.obs_buf_dict["actor_state_obs"]).all(1)
            )
            ok = finite.detach().cpu().numpy().astype(bool)
            root_np = root.detach().cpu().numpy()
            hv = state.base_heights.reshape(-1).detach().cpu().numpy()
            reset_buf_np = this.reset_buf.detach().cpu().numpy().astype(bool)
            timed = this.time_out_buf.detach().cpu().numpy().astype(bool)
            bad = reset_buf_np | timed

            nf_norm_np = cur_nf_norm.detach().cpu().numpy()
            foot_norm_np = cur_foot_norm.detach().cpu().numpy()
            foot_fz_np = cur_foot_fz.detach().cpu().numpy()

            nonfoot_norm[:, s_idx] = nf_norm_np
            foot_norm[:, s_idx] = foot_norm_np
            root_h[:, s_idx] = hv
            root_dx[:, s_idx] = root_np[:, 0] - x0

            dq_hk_sub_max = term.dof_vel_substep[:, :, hip_knee_idx].abs().amax(dim=(1, 2)).detach().cpu().numpy()
            dq_ankle_sub = term.dof_vel_substep[:, :, ankle_idx].abs().detach().cpu().numpy()
            dq_legs_sub = term.dof_vel_substep[:, :, leg_idx].abs().detach().cpu().numpy()
            knee_sub_max = term.dof_vel_substep[:, :, knee_idx].abs().amax(dim=(1, 2)).detach().cpu().numpy()
            tau_lower_abs = term.torques_substep[:, :, lower_idx].abs()
            tau_sat_mask = tau_lower_abs >= 0.95 * lower_tau_lim
            tau_ratio_sub = tau_lower_abs / lower_tau_lim
            tau_sat_per_env = tau_sat_mask.sum(dim=(1, 2)).detach().cpu().numpy()
            tau_cnt_per_env = int(tau_lower_abs.shape[1] * tau_lower_abs.shape[2])

            for eid in np.flatnonzero(live):
                if ok[eid]:
                    max_dx_arr[eid] = max(max_dx_arr[eid], float(root_np[eid, 0] - x0[eid]))
                    max_hk_arr[eid] = max(max_hk_arr[eid], float(dq_hk_sub_max[eid]))
                    max_ankle_arr[eid] = max(max_ankle_arr[eid], float(dq_ankle_sub[eid].max()))
                    max_knee_arr[eid] = max(max_knee_arr[eid], float(knee_sub_max[eid]))
                    env_tau_sat_hits[eid] += int(tau_sat_per_env[eid])
                    env_tau_samples[eid] += tau_cnt_per_env
                    env_foot_forces_substep_samples[eid].append(foot_norm_np[eid].reshape(-1))

                if eid == target_env:
                    q_r = root_np[eid, 3:7]
                    yaw_r = math.atan2(2.0 * (q_r[3] * q_r[2] + q_r[0] * q_r[1]), 1.0 - 2.0 * (q_r[1] * q_r[1] + q_r[2] * q_r[2]))
                    ang_body = quat_rotate_inverse(root[eid : eid + 1, 3:7], root[eid : eid + 1, 10:13], w_last=True)[0].detach().cpu().numpy()
                    nf_e = nf_norm_np[eid]
                    nf_peak_val = float(nf_e.max())
                    nf_peak_b = int(np.unravel_index(int(np.argmax(nf_e)), nf_e.shape)[1])
                    rfi_step_env = rfi_audit_state["applied_per_env_last"].get(s_idx)
                    target_trace.append({
                        "step": int(s_idx),
                        "time_s": round(float((s_idx + 1) * dt), 3),
                        "alive_after_step": bool((not bad[eid]) and ok[eid]),
                        "dx": round(float(root_np[eid, 0] - x0[eid]), 5),
                        "dy": round(float(root_np[eid, 1] - y0[eid]), 5),
                        "z": round(float(root_np[eid, 2]), 5),
                        "yaw_rad": round(float(yaw_r), 5),
                        "vx": round(float(vel[eid, 0].item()), 5),
                        "vy": round(float(vel[eid, 1].item()), 5),
                        "wz": round(float(ang_body[2]), 5),
                        "base_h": round(float(hv[eid]), 5),
                        "hip_knee_dq_max_substep": round(float(dq_hk_sub_max[eid]), 4),
                        "knee_L_dq_max_substep": round(float(dq_legs_sub[eid, :, left_knee_local].max()), 4),
                        "knee_R_dq_max_substep": round(float(dq_legs_sub[eid, :, right_knee_local].max()), 4),
                        "ankle_dq_max_substep": round(float(dq_ankle_sub[eid].max()), 4),
                        "tau_sat_hits_in_step": int(tau_sat_per_env[eid]),
                        "tau_sat_max_ratio_substep": round(float(tau_ratio_sub[eid].max().item()), 4),
                        "foot_fz_L_substep_max": round(float(foot_fz_np[eid, :, 0].max()), 2),
                        "foot_fz_R_substep_max": round(float(foot_fz_np[eid, :, 1].max()), 2),
                        "foot_fnorm_substep_max": round(float(foot_norm_np[eid].max()), 2),
                        "nonfoot_peak_N": round(nf_peak_val, 2),
                        "nonfoot_peak_body": nonfoot_names[nf_peak_b],
                        "nonfoot_sum_Ns_in_tick": round(float(nf_e.sum() * DT_SUB), 4),
                        "rfi_applied_abs_mean_nm": round(float(rfi_step_env[eid]), 5) if rfi_step_env is not None else 0.0,
                        "gravity_flag": bool(term_capture.get("gravity", np.zeros(n, dtype=bool))[eid]),
                        "low_height_flag": bool(term_capture.get("low_height", np.zeros(n, dtype=bool))[eid]),
                        "timeout_flag": bool(timed[eid]),
                        "reset_buf_flag": bool(reset_buf_np[eid]),
                    })

            for eid in np.flatnonzero(live & bad):
                if not ok[eid]:
                    termination[eid] = "non_finite"
                elif timed[eid]:
                    termination[eid] = "timeout"
                elif bool(term_capture.get("gravity", np.zeros(n, dtype=bool))[eid]):
                    termination[eid] = "gravity"
                elif bool(term_capture.get("low_height", np.zeros(n, dtype=bool))[eid]):
                    termination[eid] = "low_height"
                else:
                    termination[eid] = "native_termination"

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

                pre_root_states[:, step, :] = sim.robot_root_states.detach().cpu().numpy()
                pre_dof_pos[:, step, :] = sim.dof_pos.detach().cpu().numpy()
                pre_dof_vel[:, step, :] = sim.dof_vel.detach().cpu().numpy()

                set_command()
                acts = []
                for key in ("lower_body", "upper_body"):
                    packed = torch.cat([obs[k] for k in actor_cfg[key].input_dim], dim=1)
                    acts.append(actors[key].act_inference({"actor_obs": packed}))
                action = torch.cat(acts, dim=1)
                actions_seq[:, step, :] = action.detach().cpu().numpy()

                step_pushes = push_by_step.get(step)
                if step_pushes:
                    pushed_eids: List[int] = []
                    step_ev_records: List[Dict[str, Any]] = []
                    for ev_p in step_pushes:
                        eid = int(ev_p["env"])
                        if live[eid]:
                            planned_dv = [float(x) for x in ev_p["delta_v"]]
                            if args.variant == "no_first_push" and eid == target_env and step == first_push_step:
                                applied_dv = [0.0, 0.0, 0.0]
                            else:
                                applied_dv = list(planned_dv)
                            dv = torch.tensor(applied_dv, dtype=sim.robot_root_states.dtype, device=device)
                            sim.robot_root_states[eid, 7:10] += dv
                            pushed_eids.append(eid)
                            step_ev_records.append({
                                "env": eid,
                                "step": int(step),
                                "time_s": float(ev_p["time_s"]),
                                "planned_delta_v": planned_dv,
                                "applied_delta_v": applied_dv,
                                "live_at_push": True,
                            })
                        elif eid == target_env:
                            step_ev_records.append({
                                "env": eid,
                                "step": int(step),
                                "time_s": float(ev_p["time_s"]),
                                "planned_delta_v": [float(x) for x in ev_p["delta_v"]],
                                "applied_delta_v": None,
                                "live_at_push": False,
                            })
                    if pushed_eids:
                        sim.set_actor_root_state_tensor_robots(
                            torch.tensor(pushed_eids, dtype=torch.long, device=device),
                            sim.robot_root_states,
                        )
                    for rec_p in step_ev_records:
                        rec_p["pushed_eids_order"] = list(pushed_eids)
                        rec_p["set_actor_called"] = bool(len(pushed_eids) > 0)
                        if rec_p["env"] == target_env or step == first_push_step:
                            push_log.append(rec_p)

                substep_cursor[0] = 0
                active_substep_capture[0] = True
                try:
                    obs, _, _, _ = env.step({"actions": action})
                finally:
                    active_substep_capture[0] = False

        bad_t = np.flatnonzero(~alive_post[target_env])
        term_step_t = int(bad_t[0]) if bad_t.size > 0 else None
        valid_steps_t = (term_step_t + 1) if term_step_t is not None else steps
        valid_sub_t = valid_steps_t * decimation
        nf_t = nonfoot_norm[target_env, :valid_steps_t].reshape(valid_sub_t, len(nonfoot_list)).astype(np.float64)
        nf_20ms_t = _sliding_sum_2d(nf_t, WIN_SUBSTEPS) * DT_SUB
        max_20ms_t = float(nf_20ms_t.max()) if nf_20ms_t.size > 0 else 0.0
        if nf_20ms_t.size > 0:
            ws_idx, wb_idx = np.unravel_index(int(np.argmax(nf_20ms_t)), nf_20ms_t.shape)
            max_20ms_body_t = nonfoot_names[int(wb_idx)]
            max_20ms_step_t = int(ws_idx // decimation)
        else:
            max_20ms_body_t = ""
            max_20ms_step_t = 0

        over_5ns_envs = 0
        over_10ns_envs = 0
        all_env_max_20ms = 0.0
        for e in range(n):
            b_e = np.flatnonzero(~alive_post[e])
            vs_e = (int(b_e[0]) + 1) if b_e.size > 0 else steps
            nf_e = nonfoot_norm[e, :vs_e].reshape(vs_e * decimation, len(nonfoot_list)).astype(np.float64)
            w_e = _sliding_sum_2d(nf_e, WIN_SUBSTEPS) * DT_SUB
            m_e = float(w_e.max()) if w_e.size > 0 else 0.0
            all_env_max_20ms = max(all_env_max_20ms, m_e)
            if m_e > 5.0:
                over_5ns_envs += 1
            if m_e > 10.0:
                over_10ns_envs += 1

        realized_env_audit["obs_noise_regular_calls"] = int(rfi_audit_state["obs_noise_regular_calls"])
        realized_env_audit["obs_noise_final_calls"] = int(rfi_audit_state["obs_noise_final_calls"])
        realized_env_audit["rfi_applied_substeps"] = int(rfi_audit_state["applied_substeps"])
        realized_env_audit["rfi_order_errors"] = int(rfi_audit_state["order_errors"])
        realized_env_audit["rfi_applied_slice_sha256"] = rfi_audit_state["applied_slice_sha256"].hexdigest()
        realized_env_audit["warmup_rfi_enabled_violations"] = int(rfi_audit_state["warmup_rfi_enabled_violations"])

        out_prefix = Path(args.out_prefix)
        out_prefix.parent.mkdir(parents=True, exist_ok=True)
        npz_path = Path(str(out_prefix) + ".npz")
        meta_path = Path(str(out_prefix) + ".json")

        np.savez(
            npz_path,
            pre_root_states=pre_root_states,
            pre_dof_pos=pre_dof_pos,
            pre_dof_vel=pre_dof_vel,
            actions_seq=actions_seq,
            nonfoot_norm=nonfoot_norm,
            foot_norm=foot_norm,
        )

        flat_ff_sub = np.concatenate([np.concatenate(s) for s in env_foot_forces_substep_samples])
        target_summary = {
            "env": target_env,
            "level": int(schedule["levels"][target_env]),
            "vx_cmd": float(schedule["vx_list"][target_env]),
            "first_push_step": int(first_push_step),
            "first_push_time_s": round(float(first_push_step * dt), 3),
            "survived_20s": bool(termination[target_env] == "survived"),
            "termination": termination[target_env],
            "term_step": term_step_t,
            "term_time_s": round(float((term_step_t + 1) * dt), 3) if term_step_t is not None else None,
            "max_dx_m": round(float(max_dx_arr[target_env]), 4),
            "max_hip_knee_dq": round(float(max_hk_arr[target_env]), 4),
            "max_knee_dq": round(float(max_knee_arr[target_env]), 4),
            "max_ankle_dq": round(float(max_ankle_arr[target_env]), 4),
            "tau_sat_ratio": round(float(env_tau_sat_hits[target_env] / max(1, env_tau_samples[target_env])), 6),
            "nonfoot_max_20ms_Ns": round(max_20ms_t, 4),
            "nonfoot_max_20ms_body": max_20ms_body_t,
            "nonfoot_max_20ms_step": int(max_20ms_step_t),
        }

        meta = {
            "label": args.label,
            "terrain": args.terrain,
            "variant": args.variant,
            "target_env": target_env,
            "first_push_step": int(first_push_step),
            "ckpt_path": str(ckpt_path),
            "ckpt_sha256": ckpt_sha256,
            "schedule_sha256": schedule["schedule_sha256"],
            "realized_env_audit": realized_env_audit,
            "target_summary": target_summary,
            "all_24_summary": {
                "alive_end": int(alive_post[:, -1].sum()),
                "terminated_envs": [{"env": e, "reason": termination[e]} for e in range(n) if termination[e] != "survived"],
                "foot_force_substep_p95_n": round(float(np.quantile(flat_ff_sub, 0.95)), 4),
                "nonfoot_over_5Ns_envs": int(over_5ns_envs),
                "nonfoot_over_10Ns_envs": int(over_10ns_envs),
                "nonfoot_max_20ms_Ns": round(all_env_max_20ms, 4),
            },
            "push_log": push_log,
            "target_trace": target_trace,
            "npz_path": str(npz_path),
            "elapsed_s": round(time.time() - start, 1),
        }
        meta_path.write_text(json.dumps(meta, indent=2))
        print(f"WORKER_DONE[{args.label}/{args.terrain}#{target_env}/{args.variant}]: {json.dumps(target_summary)}", flush=True)
    finally:
        env.simulator.gym.destroy_sim(env.simulator.sim)


def _compare_pair(orig_meta: Dict[str, Any], nofp_meta: Dict[str, Any]) -> Dict[str, Any]:
    t_step = int(orig_meta["first_push_step"])
    t_env = int(orig_meta["target_env"])

    fp_mismatches = {}
    for k in set(orig_meta["realized_env_audit"].keys()) | set(nofp_meta["realized_env_audit"].keys()):
        if orig_meta["realized_env_audit"].get(k) != nofp_meta["realized_env_audit"].get(k):
            fp_mismatches[k] = {
                "orig": orig_meta["realized_env_audit"].get(k),
                "no_first_push": nofp_meta["realized_env_audit"].get(k),
            }
    sched_match = orig_meta["schedule_sha256"] == nofp_meta["schedule_sha256"]
    ckpt_match = orig_meta["ckpt_sha256"] == nofp_meta["ckpt_sha256"]

    npz_o = np.load(orig_meta["npz_path"])
    npz_n = np.load(nofp_meta["npz_path"])
    prefix_max_abs_diff_target_env: Dict[str, float] = {}
    prefix_max_abs_diff_all24: Dict[str, float] = {}
    for key in ("pre_root_states", "pre_dof_pos", "pre_dof_vel", "actions_seq", "nonfoot_norm", "foot_norm"):
        a = npz_o[key][:, :t_step]
        b = npz_n[key][:, :t_step]
        prefix_max_abs_diff_all24[key] = float(np.max(np.abs(a - b)))
        prefix_max_abs_diff_target_env[key] = float(np.max(np.abs(a[t_env] - b[t_env])))

    at_push_pre_max_abs_diff = {}
    for key in ("pre_root_states", "pre_dof_pos", "pre_dof_vel", "actions_seq"):
        at_push_pre_max_abs_diff[key] = float(np.max(np.abs(npz_o[key][:, t_step] - npz_n[key][:, t_step])))

    first_post_div_step = None
    for s in range(t_step, npz_o["pre_root_states"].shape[1]):
        if np.max(np.abs(npz_o["actions_seq"][t_env, s] - npz_n["actions_seq"][t_env, s])) > 0.0:
            first_post_div_step = int(s)
            break

    max_pref = max(
        max(prefix_max_abs_diff_all24.values()),
        max(at_push_pre_max_abs_diff.values()),
    )
    comparable = bool(sched_match and ckpt_match and len(fp_mismatches) == 0 and max_pref == 0.0)
    return {
        "comparable": comparable,
        "schedule_sha256_match": sched_match,
        "ckpt_sha256_match": ckpt_match,
        "realized_env_audit_mismatches": fp_mismatches,
        "prefix_steps_checked": f"0..{t_step - 1} (step < {t_step}) + pre-push step {t_step}",
        "prefix_max_abs_diff_target_env": prefix_max_abs_diff_target_env,
        "prefix_max_abs_diff_all24": prefix_max_abs_diff_all24,
        "at_push_step_pre_push_max_abs_diff_all24": at_push_pre_max_abs_diff,
        "first_post_push_action_divergence_step_target_env": first_post_div_step,
        "orig_target_summary": orig_meta["target_summary"],
        "no_first_push_target_summary": nofp_meta["target_summary"],
        "orig_all_24_summary": orig_meta["all_24_summary"],
        "no_first_push_all_24_summary": nofp_meta["all_24_summary"],
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--worker", action="store_true")
    parser.add_argument("--label", default="")
    parser.add_argument("--ckpt", default="")
    parser.add_argument("--terrain", default="stairs_down", choices=["stairs_down", "stairs_up"])
    parser.add_argument("--target-env", type=int, default=13)
    parser.add_argument("--expected-first-push-step", type=int, default=-1)
    parser.add_argument("--variant", default="orig", choices=["orig", "no_first_push"])
    parser.add_argument("--out-prefix", default="")
    parser.add_argument("--out-json", default=str(OUT_DIR_DEFAULT / "first_push_ablation_r3b.json"))
    parser.add_argument("--seed", type=int, default=20261215)
    parser.add_argument("--device", default="cuda:0")
    args = parser.parse_args()

    if args.worker:
        run_worker(args)
        return

    out_json = Path(args.out_json)
    out_dir = out_json.parent
    out_dir.mkdir(parents=True, exist_ok=True)
    if out_json.is_file():
        report = json.loads(out_json.read_text())
    else:
        report = {
            "seed": int(args.seed),
            "regime": "harsh",
            "num_envs": 24,
            "seconds": 20.0,
            "cases": {},
        }

    for label, ckpt_p, terrain, target_env, exp_step in CASES:
        case_key = f"{label}__{terrain}_env{target_env}"
        if case_key in report["cases"]:
            print(f"SKIP_EXISTING[{case_key}]", flush=True)
            continue
        pair_meta: Dict[str, Any] = {}
        tmp_paths: List[Path] = []
        for variant in ("orig", "no_first_push"):
            prefix = out_dir / f"_tmp_fp_{case_key}_{variant}"
            cmd = [
                sys.executable,
                "-B",
                __file__,
                "--worker",
                "--label",
                label,
                "--ckpt",
                ckpt_p,
                "--terrain",
                terrain,
                "--target-env",
                str(target_env),
                "--expected-first-push-step",
                str(exp_step),
                "--variant",
                variant,
                "--out-prefix",
                str(prefix),
                "--seed",
                str(args.seed),
                "--device",
                args.device,
            ]
            subprocess.run(cmd, check=True)
            meta_p = Path(str(prefix) + ".json")
            npz_p = Path(str(prefix) + ".npz")
            tmp_paths.extend([meta_p, npz_p])
            pair_meta[variant] = json.loads(meta_p.read_text())

        comp = _compare_pair(pair_meta["orig"], pair_meta["no_first_push"])
        for v in ("orig", "no_first_push"):
            pair_meta[v].pop("npz_path", None)
        report["cases"][case_key] = {
            "comparison": comp,
            "orig": pair_meta["orig"],
            "no_first_push": pair_meta["no_first_push"],
        }
        for tp in tmp_paths:
            if tp.exists():
                tp.unlink()
        print(f"CASE_COMPARISON[{case_key}]: {json.dumps(comp)}", flush=True)
        out_json.write_text(json.dumps(report, indent=2))

    all_comp = all(v["comparison"]["comparable"] for v in report["cases"].values())
    report["all_comparable"] = bool(all_comp)
    out_json.write_text(json.dumps(report, indent=2))
    print(f"STAGE1_COMPLETE all_comparable={all_comp} -> {out_json}", flush=True)


if __name__ == "__main__":
    main()
