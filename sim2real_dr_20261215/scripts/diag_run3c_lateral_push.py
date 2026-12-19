"""Run3C Harsh downstairs diagnostic of the first push's lateral component.

The original 24-env schedule and two independent single-env interventions run
in isolated processes. An intervention writes zero only for delta_v[y] on that
env's first scheduled push. Unrounded traces and audits are retained.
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
import xml.etree.ElementTree as ET
from typing import Any, Dict, List

import numpy as np

SCRIPTS_DIR = Path("/data/g1_stairs_work/sim2real_dr_20261215/scripts")
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))

import eval_teacher_dr_stress as ev  # noqa: E402

TARGETS = (5, 6)
FIRST_PUSH_STEP = {5: 184, 6: 177}
VARIANTS = {"orig": None, "no_y_env5": 5, "no_y_env6": 6}
LABEL = "r3c_ee_on_100"
TERRAIN = "stairs_down"


DT_SUB = 0.002


def _resolve_local_dof_indices(dof_names: List[str]) -> Dict[str, Any]:
    leg_idx: List[int] = []
    hip_knee_idx: List[int] = []
    ankle_idx: List[int] = []
    lower_idx: List[int] = []
    for i, name in enumerate(dof_names):
        if any(tok in name for tok in ("hip", "knee", "ankle")):
            lower_idx.append(i)
        if any(tok in name for tok in ("hip", "knee")):
            leg_idx.append(i)
            hip_knee_idx.append(i)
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
        "left_knee_local": left_knee_local,
        "right_knee_local": right_knee_local,
    }


def foot_collision_spheres(urdf: Path, foot_names: List[str]) -> tuple[np.ndarray, np.ndarray]:
    document = ET.parse(urdf).getroot()
    centers, radii = [], []
    for name in foot_names:
        link = document.find(f"./link[@name='{name}']")
        if link is None:
            raise ValueError(f"Foot link {name} missing from {urdf}")
        collisions = link.findall("collision")
        if not collisions or any(col.find("geometry/sphere") is None for col in collisions):
            raise ValueError(f"Unexpected foot collision geometry for {name} in {urdf}")
        centers.append([list(map(float, col.find("origin").attrib["xyz"].split())) for col in collisions])
        radii.append([float(col.find("geometry/sphere").attrib["radius"]) for col in collisions])
    return np.asarray(centers, dtype=np.float32), np.asarray(radii, dtype=np.float32)


def rotate_xyzw(q: np.ndarray, v: np.ndarray) -> np.ndarray:
    twice_cross = 2.0 * np.cross(q[..., :3], v)
    return v + q[..., 3:4] * twice_cross + np.cross(q[..., :3], twice_cross)


def foot_candidate_kinematics(foot_state, centers, radii, local_com, terrain):
    # Rigid state exposes body origin/quaternion and COM-linear/angular velocities.
    # Sphere lower poles are geometric candidates, not solver-reported contacts.
    q = foot_state[..., 3:7]
    pos = foot_state[..., :3]
    world_com = pos + rotate_xyzw(q, local_com[:, None, None])
    candidate = pos[..., None, :] + rotate_xyzw(q[..., None, :], centers)
    candidate[..., 2] -= radii
    omega = foot_state[..., None, 10:13]
    velocity = foot_state[..., None, 7:10] + np.cross(omega, candidate - world_com[..., None, :])

    # Use the canonical runtime world-XY to raw-heightfield mapping. A transect
    # across seven x cells captures the local edge, without claiming an exact
    # collision triangle, contact point or normal from the PhysX solver.
    grid = np.trunc((candidate[..., :2] + terrain.border_size) / terrain.horizontal_scale).astype(np.int64)
    hf = terrain.height_field_raw
    ix = np.clip(grid[..., 0, None] + np.arange(-3, 4), 0, hf.shape[0] - 1)
    iy = np.clip(grid[..., 1, None] + np.arange(2), 0, hf.shape[1] - 1)
    neighbor_z = hf[ix[..., :, None], iy[..., None, :]].astype(np.float32) * terrain.vertical_scale
    return candidate, velocity, grid, neighbor_z


def run_worker(args: argparse.Namespace) -> None:
    import isaacgym  # noqa: F401
    import torch
    from holosoma.agents.modules.module_utils import setup_ppo_actor_module
    from holosoma.utils.module_utils import get_holosoma_root
    from holosoma.utils.rotations import quat_rotate_inverse
    from holosoma.utils.sim_utils import setup_simulation_environment

    start = time.time()
    ckpt_path = Path(args.ckpt).resolve()
    ckpt, ckpt_sha256, ckpt_iter = ev.validate_checkpoint_cpu(ckpt_path)

    regime = "harsh"
    n_envs = 24
    seconds = 20.0
    schedule = ev.build_regime_schedule(regime, n_envs, seconds, args.seed)
    target_env = VARIANTS[args.variant]
    for eid, expected in FIRST_PUSH_STEP.items():
        assert min(int(p["step"]) for p in schedule["pushes"] if int(p["env"]) == eid) == expected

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
            "command_canonical": {
                "stand_prob": float(loco_resolved.get("stand_prob", 0.0)),
                "falcon_stance_resample": bool(loco_resolved.get("falcon_stance_resample", False)),
                "heading_p_gain": float(loco_resolved.get("heading_p_gain", 0.0)),
                "lin_vel_x": [float(x) for x in loco_resolved["command_ranges"]["lin_vel_x"]],
            },
            "obs_noise_spec": obs_noise_spec,
            "obs_noise_mode": "isolated_torch_generator_per_step_domain_and_call_idx",
        }
        ref = json.loads(args.ref_eval_json.read_text())["terrains"][TERRAIN]["checkpoints"][LABEL]["regimes"][regime]
        realized_env_sha256 = hashlib.sha256(
            json.dumps(realized_env_audit, sort_keys=True, separators=(",", ":")).encode("utf-8")
        ).hexdigest()
        assert realized_env_sha256 == ref["realized_env_sha256"]
        assert schedule["schedule_sha256"] == ref["schedule_sha256"]
        assert ckpt_sha256 == ref["checkpoint_sha256"]


        n_dofs = int(sim.dof_pos.shape[1])
        n_act = int(env.dim_actions)
        pre_root_states = np.zeros((n, steps, 13), dtype=np.float32)
        pre_dof_pos = np.zeros((n, steps, n_dofs), dtype=np.float32)
        pre_dof_vel = np.zeros((n, steps, n_dofs), dtype=np.float32)
        actions_seq = np.zeros((n, steps, n_act), dtype=np.float32)
        pre_actor_input_sha256 = np.zeros((steps, 32), dtype=np.uint8)
        foot_xyz = np.zeros((n, steps, decimation, 2, 3), dtype=np.float32)
        foot_state = np.zeros((len(TARGETS), steps, decimation, 2, 13), dtype=np.float32)
        target_indices = torch.tensor(TARGETS, dtype=torch.long, device=device)
        model_asset = sim.robot_config.asset
        asset_root = model_asset.asset_root.replace("@holosoma", get_holosoma_root())
        urdf = Path(asset_root) / model_asset.urdf_file
        foot_names = [body_names[i] for i in feet_list]
        sphere_centers, sphere_radii = foot_collision_spheres(urdf, foot_names)
        foot_com = []
        for eid in TARGETS:
            props = sim.gym.get_actor_rigid_body_properties(sim.envs[eid], sim.robot_handles[eid])
            foot_com.append([[props[i].com.x, props[i].com.y, props[i].com.z] for i in feet_list])
        foot_com = np.asarray(foot_com, dtype=np.float32)
        nonfoot_norm = np.zeros((n, steps, decimation, len(nonfoot_list)), dtype=np.float32)
        foot_norm = np.zeros((n, steps, decimation, 2), dtype=np.float32)
        alive_post = np.zeros((n, steps), dtype=bool)
        root_h = np.zeros((n, steps), dtype=np.float32)
        root_dx = np.zeros((n, steps), dtype=np.float32)

        live = np.ones(n, dtype=bool)
        termination = ["survived"] * n
        x0 = sim.robot_root_states[:, 0].detach().cpu().numpy().copy()
        y0 = sim.robot_root_states[:, 1].detach().cpu().numpy().copy()
        target_trace: Dict[int, List[Dict[str, Any]]] = {eid: [] for eid in TARGETS}

        active_substep_capture = [False]
        substep_cursor = [0]
        cur_nf_norm = torch.zeros(n, decimation, len(nonfoot_list), dtype=torch.float32, device=device)
        cur_foot_norm = torch.zeros(n, decimation, 2, dtype=torch.float32, device=device)
        cur_foot_xyz = torch.zeros(n, decimation, 2, 3, dtype=torch.float32, device=device)
        cur_foot_state = torch.zeros(len(TARGETS), decimation, 2, 13, dtype=torch.float32, device=device)

        original_physics = sim.simulate_at_each_physics_step

        def capture_substep_physics(this):
            original_physics()
            if active_substep_capture[0]:
                this.gym.refresh_net_contact_force_tensor(this.sim)
                this.gym.refresh_rigid_body_state_tensor(this.sim)
                idx = min(substep_cursor[0], decimation - 1)
                cf_all = this.contact_forces
                cur_nf_norm[:, idx, :] = torch.norm(cf_all[:, nonfoot_idx_t, :], dim=-1)
                fvec = cf_all[:, feet_idx, :]
                cur_foot_norm[:, idx, :] = torch.norm(fvec, dim=-1)
                cur_foot_xyz[:, idx] = fvec
                cur_foot_state[:, idx] = this._rigid_body_state_reshaped[target_indices[:, None], feet_idx[None, :]]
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
            xyz = cur_foot_xyz.detach().cpu().numpy()
            foot_fz_np = xyz[..., 2]
            foot_xyz[:, s_idx] = xyz
            foot_state[:, s_idx] = cur_foot_state.detach().cpu().numpy()

            nonfoot_norm[:, s_idx] = nf_norm_np
            foot_norm[:, s_idx] = foot_norm_np
            root_h[:, s_idx] = hv
            root_dx[:, s_idx] = root_np[:, 0] - x0

            dq_hk_sub_max = term.dof_vel_substep[:, :, hip_knee_idx].abs().amax(dim=(1, 2)).detach().cpu().numpy()
            dq_ankle_sub = term.dof_vel_substep[:, :, ankle_idx].abs().detach().cpu().numpy()
            dq_legs_sub = term.dof_vel_substep[:, :, leg_idx].abs().detach().cpu().numpy()
            tau_lower_abs = term.torques_substep[:, :, lower_idx].abs()
            tau_sat_mask = tau_lower_abs >= 0.95 * lower_tau_lim
            tau_ratio_sub = tau_lower_abs / lower_tau_lim
            tau_sat_per_env = tau_sat_mask.sum(dim=(1, 2)).detach().cpu().numpy()
            for eid in (eid for eid in TARGETS if live[eid]):
                q_r = root_np[eid, 3:7]
                yaw_r = math.atan2(2.0 * (q_r[3] * q_r[2] + q_r[0] * q_r[1]), 1.0 - 2.0 * (q_r[1] * q_r[1] + q_r[2] * q_r[2]))
                ang_body = quat_rotate_inverse(root[eid : eid + 1, 3:7], root[eid : eid + 1, 10:13], w_last=True)[0].detach().cpu().numpy()
                nf_e = nf_norm_np[eid]
                nf_peak_val = float(nf_e.max())
                nf_peak_b = int(np.unravel_index(int(np.argmax(nf_e)), nf_e.shape)[1])
                rfi_step_env = rfi_audit_state["applied_per_env_last"].get(s_idx)
                target_trace[eid].append({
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
                    "timeout_flag": bool(timed[eid]),
                    "reset_buf_flag": bool(reset_buf_np[eid]),
                })

            for eid in np.flatnonzero(live & (bad | ~ok)):
                if not ok[eid]:
                    termination[eid] = "non_finite"
                elif timed[eid]:
                    termination[eid] = "timeout"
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

                step_pushes = push_by_step.get(step, [])
                push_records = []
                pushed_eids = []
                for ev_p in step_pushes:
                    eid = int(ev_p["env"])
                    planned = np.asarray(ev_p["delta_v"], dtype=np.float32)
                    event = {
                        "env": eid,
                        "step": step,
                        "time_s": float(ev_p["time_s"]),
                        "planned_delta_v": planned.tolist(),
                        "live_at_push": bool(live[eid]),
                    }
                    if live[eid]:
                        dv = planned.copy()
                        if eid == target_env and step == FIRST_PUSH_STEP[eid]:
                            dv[1] = 0.0
                        before = sim.robot_root_states[eid, 7:10].detach().cpu().numpy().copy()
                        sim.robot_root_states[eid, 7:10] += torch.as_tensor(dv, device=device)
                        after = sim.robot_root_states[eid, 7:10].detach().cpu().numpy().copy()
                        assert np.array_equal(after, before + dv), (eid, step, before, dv, after)
                        pushed_eids.append(eid)
                        event.update(
                            commanded_delta_v=dv.tolist(), root_velocity_before=before.tolist(),
                            root_velocity_written=after.tolist(), actual_delta_v_f32=(after - before).tolist(),
                        )
                    push_records.append(event)
                if pushed_eids:
                    sim.set_actor_root_state_tensor_robots(
                        torch.tensor(pushed_eids, dtype=torch.long, device=device),
                        sim.robot_root_states,
                    )
                    for event in push_records:
                        if event["live_at_push"]:
                            eid = event["env"]
                            staged = sim.robot_root_states[eid, 7:10].detach().cpu().numpy()
                            assert staged.tolist() == event["root_velocity_written"], (eid, step)
                            event["setter_root_velocity_f32"] = staged.tolist()
                for event in push_records:
                    event["pushed_eids_order"] = pushed_eids
                    push_log.append(event)

                set_command()
                acts = []
                input_hasher = hashlib.sha256()
                for key in ("lower_body", "upper_body"):
                    packed = torch.cat([obs[k] for k in actor_cfg[key].input_dim], dim=1)
                    input_hasher.update(np.ascontiguousarray(packed.detach().cpu().numpy()).tobytes())
                    acts.append(actors[key].act_inference({"actor_obs": packed}))
                pre_actor_input_sha256[step] = np.frombuffer(input_hasher.digest(), dtype=np.uint8)
                action = torch.cat(acts, dim=1)
                actions_seq[:, step, :] = action.detach().cpu().numpy()

                substep_cursor[0] = 0
                active_substep_capture[0] = True
                try:
                    obs, _, _, _ = env.step({"actions": action})
                finally:
                    active_substep_capture[0] = False

        assert rfi_audit_state["substep_calls_total"] == 10010
        assert rfi_audit_state["applied_substeps"] == 10000
        assert rfi_audit_state["applied_slice_sha256"].hexdigest() == schedule["rfi_noise_sha256"]
        assert rfi_audit_state["order_errors"] == 0
        assert rfi_audit_state["obs_noise_regular_calls"] == 8016
        assert rfi_audit_state["warmup_rfi_enabled_violations"] == 0
        assert len(push_log) == len(schedule["pushes"])
        if target_env is not None:
            first = next(p for p in push_log if p["env"] == target_env and p["step"] == FIRST_PUSH_STEP[target_env])
            if first["live_at_push"]:
                assert first["actual_delta_v_f32"][1] == 0.0

        realized_env_audit.update(
            obs_noise_regular_calls=int(rfi_audit_state["obs_noise_regular_calls"]),
            obs_noise_final_calls=int(rfi_audit_state["obs_noise_final_calls"]),
            rfi_applied_substeps=int(rfi_audit_state["applied_substeps"]),
            rfi_order_errors=int(rfi_audit_state["order_errors"]),
            rfi_applied_slice_sha256=rfi_audit_state["applied_slice_sha256"].hexdigest(),
            warmup_rfi_enabled_violations=int(rfi_audit_state["warmup_rfi_enabled_violations"]),
        )

        summaries = {}
        for eid in TARGETS:
            hit = np.flatnonzero((root_dx[eid] >= 1.2) & alive_post[eid])
            summaries[eid] = {
                "env": eid,
                "survived_20s": bool(alive_post[eid, -1]),
                "termination": termination[eid],
                "first_dx_1p2_s": float((hit[0] + 1) * 0.02) if hit.size else None,
                "dx_at_4s_m": float(root_dx[eid, 199]),
                "dx_at_10s_m": float(root_dx[eid, 499]),
                "forward_4_to_10s_m": float(root_dx[eid, 499] - root_dx[eid, 199]),
                "final_dx_m": float(root_dx[eid, -1]) if alive_post[eid, -1] else None,
                "last_alive_dx_m": float(root_dx[eid, np.flatnonzero(alive_post[eid])[-1]]) if alive_post[eid].any() else None,
            }

        candidate_pos, candidate_vel, candidate_cell, neighbor_z = foot_candidate_kinematics(
            foot_state, sphere_centers, sphere_radii, foot_com, raw_t
        )
        out_prefix = Path(args.out_prefix)
        out_prefix.parent.mkdir(parents=True, exist_ok=True)
        npz_path = Path(str(out_prefix) + ".npz")
        meta_path = Path(str(out_prefix) + ".json")
        np.savez_compressed(
            npz_path,
            pre_root_states=pre_root_states,
            pre_dof_pos=pre_dof_pos,
            pre_dof_vel=pre_dof_vel,
            pre_actor_input_sha256=pre_actor_input_sha256,
            actions_seq=actions_seq,
            nonfoot_norm=nonfoot_norm,
            foot_norm=foot_norm,
            foot_xyz=foot_xyz,
            foot_state=foot_state,
            sphere_candidate_world_xyz=candidate_pos,
            sphere_candidate_world_vxyz=candidate_vel,
            sphere_candidate_terrain_cell_xy=candidate_cell,
            sphere_candidate_terrain_neighbor_z=neighbor_z,
            collision_sphere_centers_link_m=sphere_centers,
            collision_sphere_radii_m=sphere_radii,
            foot_com_link_xyz_m=foot_com,
            alive_post=alive_post,
            root_h=root_h,
            root_dx=root_dx,
            target_envs=np.asarray(TARGETS),
        )
        meta = {
            "label": LABEL,
            "terrain": TERRAIN,
            "regime": regime,
            "variant": args.variant,
            "intervened_env": target_env,
            "first_push_steps": FIRST_PUSH_STEP,
            "ckpt_path": str(ckpt_path),
            "ckpt_sha256": ckpt_sha256,
            "schedule_sha256": schedule["schedule_sha256"],
            "realized_env_sha256_before_rollout": realized_env_sha256,
            "realized_env_audit": realized_env_audit,
            "reference_eval_json_sha256": hashlib.sha256(args.ref_eval_json.read_bytes()).hexdigest(),
            "target_summaries": summaries,
            "target_traces": target_trace,
            "push_log": push_log,
            "foot_geometry": {
                "foot_names": foot_names,
                "urdf_path": str(urdf),
                "urdf_sha256": hashlib.sha256(urdf.read_bytes()).hexdigest(),
                "kinematics": "world link origin + xyzw quaternion, COM linear and world angular velocity",
                "candidate": "lowest point of each collision sphere along world z; actual contact point/normal unavailable",
                "terrain_neighbor": "raw heightfield at x cell offsets -3 through +3 and y offsets 0,+1; not a triangle cast",
                "horizontal_scale_m": float(raw_t.horizontal_scale),
                "vertical_scale_m": float(raw_t.vertical_scale),
                "border_size_m": float(raw_t.border_size),
                "contact_velocity_use": "select using same-substep foot_xyz and geometric clearance; four candidate points per foot",
            },
            "npz_path": str(npz_path),
            "npz_size_bytes": npz_path.stat().st_size,
            "elapsed_s": time.time() - start,
        }
        meta_path.write_text(json.dumps(meta, indent=2))
        print(f"WORKER_DONE {args.variant} {json.dumps(summaries)}", flush=True)
    finally:
        env.simulator.gym.destroy_sim(env.simulator.sim)


def compare_pair(original, altered, env_id):
    step = FIRST_PUSH_STEP[env_id]
    audit_keys = set(original["realized_env_audit"]) | set(altered["realized_env_audit"])
    mismatch = {
        k: [original["realized_env_audit"].get(k), altered["realized_env_audit"].get(k)]
        for k in sorted(audit_keys)
        if original["realized_env_audit"].get(k) != altered["realized_env_audit"].get(k)
    }
    static_identical = all(original[k] == altered[k] for k in (
        "schedule_sha256", "ckpt_sha256", "reference_eval_json_sha256",
    ))
    with np.load(original["npz_path"]) as orig, np.load(altered["npz_path"]) as alt:
        prefix_max = {}
        for k in ("pre_root_states", "pre_dof_pos", "pre_dof_vel", "actions_seq", "nonfoot_norm", "foot_norm", "foot_xyz"):
            end = step + 1 if k in ("pre_root_states", "pre_dof_pos", "pre_dof_vel", "actions_seq") else step
            prefix_max[k] = float(np.max(np.abs(orig[k][:, :end] - alt[k][:, :end])))
        prefix_obs = bool(np.array_equal(orig["pre_actor_input_sha256"][:step+1], alt["pre_actor_input_sha256"][:step+1]))
        orig_xyz, alt_xyz = orig["foot_xyz"][:, :step], alt["foot_xyz"][:, :step]
        norm64_max = float(np.max(np.abs(
            np.linalg.norm(orig_xyz.astype(np.float64), axis=-1) - np.linalg.norm(alt_xyz.astype(np.float64), axis=-1)
        )))
        divergence = np.flatnonzero(np.any(orig["actions_seq"][env_id] != alt["actions_seq"][env_id], axis=1))
    push_original = {(p["step"], p["env"]): p for p in original["push_log"]}
    push_altered = {(p["step"], p["env"]): p for p in altered["push_log"]}
    assert push_original.keys() == push_altered.keys()
    first = (step, env_id)
    early_push_audit_mismatches = []
    for event_id, u in push_original.items():
        v = push_altered[event_id]
        assert u["planned_delta_v"] == v["planned_delta_v"]
        if v["live_at_push"]:
            expect = v["planned_delta_v"].copy()
            if event_id == first:
                expect[1] = 0.0
            assert v["commanded_delta_v"] == expect
        if event_id[0] <= step:
            same_before = u.get("root_velocity_before") == v.get("root_velocity_before")
            same_write = u.get("setter_root_velocity_f32") == v.get("setter_root_velocity_f32")
            if event_id == first and u["live_at_push"] and v["live_at_push"]:
                same_write = all(
                    u["setter_root_velocity_f32"][axis] == v["setter_root_velocity_f32"][axis]
                    for axis in (0, 2)
                )
            if (u["live_at_push"] != v["live_at_push"] or u["pushed_eids_order"] != v["pushed_eids_order"]
                or not same_before or not same_write):
                early_push_audit_mismatches.append(event_id)

    comparable = (
        static_identical and not mismatch and not early_push_audit_mismatches and prefix_obs
        and push_altered[first]["live_at_push"] and all(x == 0.0 for x in prefix_max.values())
    )
    o = original["target_summaries"][str(env_id)]
    a = altered["target_summaries"][str(env_id)]
    reproduced = (
        o["survived_20s"] and o["final_dx_m"] < 4.8
        and (o["first_dx_1p2_s"] is None or o["first_dx_1p2_s"] >= 8.0)
        and o["forward_4_to_10s_m"] < 1.0
    )
    outcome_meets = (
        a["survived_20s"] and a["first_dx_1p2_s"] is not None
        and a["first_dx_1p2_s"] < 8.0 and a["forward_4_to_10s_m"] >= 1.0
    )
    return {
        "env": env_id, "through_pre_push_step": step,
        "static_hashes_match": static_identical,
        "full_realized_audit_mismatches": mismatch,
        "early_push_audit_mismatches": early_push_audit_mismatches,
        "exact_actor_input_prefix_match": prefix_obs,
        "max_abs_prefix_diff_all24": prefix_max,
        "max_abs_prefix_foot_norm_diff_float64_recomputed": norm64_max,
        "first_action_divergence_step_in_target": int(divergence[0]) if divergence.size else None,
        "original_target_event": push_original[first], "altered_target_event": push_altered[first],
        "original_stall_reproduced": reproduced,
        "altered_outcome_meets_dx_thresholds": outcome_meets,
        "comparable_strict": comparable,
        "verdict": ("incomparable" if not comparable else "original_stall_not_reproduced" if not reproduced
                    else "supported_in_this_case" if outcome_meets else "not_supported_in_this_case"),
        "original": o, "altered": a,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--ckpt", required=True)
    parser.add_argument("--ref-eval-json", required=True, type=Path)
    parser.add_argument("--seed", type=int, default=20261215, choices=[20261215])
    parser.add_argument("--device", default="cuda:0")
    sub = parser.add_subparsers(dest="command", required=True)
    run = sub.add_parser("run")
    run.add_argument("--variant", required=True, choices=tuple(VARIANTS))
    run.add_argument("--out-prefix", required=True)
    compare = sub.add_parser("compare")
    compare.add_argument("--out-dir", required=True, type=Path)
    args = parser.parse_args()
    args.terrain = TERRAIN
    args.label = LABEL
    if args.command == "run":
        if any(Path(args.out_prefix + suffix).exists() for suffix in (".npz", ".json")):
            parser.error(f"output already exists: {args.out_prefix}")
        run_worker(args)
        return
    output = args.out_dir / "comparison.json"
    meta = {v: json.loads((args.out_dir / f"{v}.json").read_text()) for v in VARIANTS}
    comparisons = [compare_pair(meta["orig"], meta[f"no_y_env{eid}"], eid) for eid in TARGETS]
    report = {
        "preregistered": {"first_dx_1p2_before_s": 8.0, "forward_4_to_10s_at_least_m": 1.0},
        "both_cases_support_hypothesis": all(x["verdict"] == "supported_in_this_case" for x in comparisons),
        "comparisons": comparisons,
    }
    with output.open("x") as stream:
        json.dump(report, stream, indent=2)
    print(f"SAVED {output}: {[(v['env'], v['verdict']) for v in comparisons]}", flush=True)


if __name__ == "__main__":
    main()
