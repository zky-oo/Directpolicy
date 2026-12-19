"""Closed-loop multi-skill DirectPolicy evaluator + delay ladder + Suite R-36 + standing probe."""
from __future__ import annotations

import argparse
from collections import deque
from dataclasses import replace
import json
import math
from pathlib import Path
import subprocess
import sys
import time
import types

for _p in (
    '/data/g1_stairs_work/multiskill_20261206/scripts',
    '/data/g1_stairs_work/g1_waist_d455_20261201',
    '/data/g1_stairs_work/g1_waist_heightmap_20261201',
    '/data/g1_stairs_work/ref_runtime/reference/teacher_screening',
    '/data/g1_stairs_work/ref_runtime/reference/teacher_recording_v2',
    '/data/g1_stairs_work/ref_runtime',
    '/data/g1_stairs_work/ref_runtime/thirdparty/holosoma/src/holosoma',
):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import screen_teachers as core  # IsaacGym before torch
import numpy as np
import torch

from wave2_presets import install_wave2_terrains
from waist_camera import CAMERA, CAMERA_POSE_SHA, HFOV, mask_d455, patch_d455_depth_bank
from recording_math import URDFFK, ContactVelocityEstimator, quaternion_matrix, rotate
from recording_sensors import Contacts
from collect_multiskill_depth import assign_exclusive_tiles, build_flat_schedule, build_obstacle_schedule, flat_qualified
from pointmap_student_runtime import OnlineSparsePointMaps, PointMapStudentAdapter, run_standing_probe

REPO = Path('/data/g1_stairs_work/ref_runtime')
REF_POSE_JSON = Path('/data/g1_stairs_work/g1_reference_continuity_20261121/reference_pose.json')
STAND_JSON = Path('/data/g1_stairs_work/g1_waist_d455_20261201/forward_stand_command.json')
URDF_PATH = REPO / 'thirdparty/holosoma/src/holosoma/holosoma/data/robots/g1/g1_29dof_rev_1_0.urdf'
TEACHER_REF = Path('/data/g1_stairs_work/multiskill_20261206/teachers/accepted/stairs_up.pt')


def npcopy(v):
    return v.detach().cpu().numpy().copy()


RATE_LIMIT_RAD = 0.030
ARM_CLAMP_RAD = 0.20


def install_eval_delay() -> None:
    """Install 500 Hz substep delay + per-2ms 0.030 rad slew-rate limiter matching hardware/paper harness."""
    from holosoma.managers.action.terms.joint_control import JointPositionActionTerm

    orig_process = getattr(JointPositionActionTerm, '_orig_process_actions', JointPositionActionTerm.process_actions)
    orig_apply = getattr(JointPositionActionTerm, '_orig_apply_actions', JointPositionActionTerm.apply_actions)
    JointPositionActionTerm._orig_process_actions = orig_process
    JointPositionActionTerm._orig_apply_actions = orig_apply

    def delayed_process(self, actions):
        orig_process(self, actions)
        if hasattr(self, '_paper_harness'):
            self.paper_desired = self.env.default_dof_pos + self._actions_after_delay * self.action_scales

    def delayed_apply(self):
        h = getattr(self, '_paper_harness', None)
        if h is not None and hasattr(self, 'paper_desired'):
            h['delay_line'].append(self.paper_desired)
            delayed = h['delay_line'].popleft()
            desired = torch.clamp(delayed, h['lower'], h['upper'])
            h['sent'].add_(torch.clamp(desired - h['sent'], -RATE_LIMIT_RAD, RATE_LIMIT_RAD))
            self._actions_after_delay.copy_((h['sent'] - self.env.default_dof_pos) / self.action_scales)
        orig_apply(self)

    JointPositionActionTerm.process_actions = delayed_process
    JointPositionActionTerm.apply_actions = delayed_apply


def eval_worker(args: argparse.Namespace) -> dict:
    install_wave2_terrains()
    install_eval_delay()
    patch_d455_depth_bank()
    from recording_sensors import DepthBank

    ckpt_ref = torch.load(TEACHER_REF, map_location='cpu', weights_only=True)
    is_flat = args.terrain == 'flat'
    n = int(args.num_envs)
    exact_levels = [int(x) for x in args.levels.split(',')] if args.levels else []
    if is_flat:
        level_pool = [0]
    elif exact_levels:
        level_pool = sorted(set(exact_levels))
    elif args.terrain == 'stepping_stones_columns':
        level_pool = [1, 2, 3, 4, 5, 6]
    elif args.terrain == 'stairs_up_r36':
        level_pool = [4, 5, 6, 7]
    else:
        level_pool = [2, 4, 6, 8]

    effective_terrain = 'stairs_up' if args.terrain in ('flat', 'stairs_up_r36') else args.terrain
    seconds = args.seconds if args.seconds is not None else (10.5 if is_flat else (15.0 if 'low_platforms' in effective_terrain or effective_terrain == 'stepping_stones_columns' else 14.0))
    goal_dist = args.goal_distance if args.goal_distance is not None else (0.0 if is_flat else (2.5 if effective_terrain in ('stepping_stones_columns', 'stairs_up') else 3.0))

    if is_flat:
        levels = [0] * n
        cols = [0] * n
        num_cols = 1
    elif len(exact_levels) == n:
        levels = exact_levels
        seen = {}
        cols = []
        for lv in exact_levels:
            cols.append(seen.get(lv, 0))
            seen[lv] = seen.get(lv, 0) + 1
        num_cols = max(seen.values())
    else:
        levels, cols, num_cols = assign_exclusive_tiles(n, level_pool, args.seed)

    ns = argparse.Namespace(
        repo=REPO,
        terrain=effective_terrain,
        num_envs=n,
        seed=args.seed,
        seconds=seconds,
        vx=args.vx,
        friction_static=args.static,
        friction_dynamic=args.dynamic,
    )
    cfg = core.add_clean_camera(core.configure(ckpt_ref, ns))
    tt = cfg.terrain.terrain_term
    if is_flat:
        from holosoma.config_types.terrain import MeshType
        new_tt = replace(tt, mesh_type=MeshType.PLANE, curriculum=False, terrain_config={}, max_init_terrain_level=0)
    else:
        overrides = dict(num_rows=10, num_cols=num_cols, terrain_config={effective_terrain: 1.0})
        if effective_terrain == 'gap':
            overrides.update(gap_size_max=0.60, gap_depth_range=[0.4, 1.0], raw_base_height_terrain_mask=['gap'])
        elif effective_terrain in ('low_platforms', 'low_platforms_single'):
            overrides.update(spacing_size=1.0, raw_base_height_terrain_mask=[])
            overrides['spawn'] = replace(tt.spawn, xy_offset_range=0.20, xy_offset_terrain_mask=[])
        elif effective_terrain == 'stepping_stones_columns':
            overrides['spawn'] = replace(tt.spawn, xy_offset_range=0.05, xy_offset_terrain_mask=[])
        new_tt = replace(tt, **overrides)

    from rpl_training.config_values.camera import _g1_dynamic_meshes
    cam_term = cfg.camera.terms['warp_depth']
    params = dict(cam_term.params)
    poses = dict(params['poses'])
    poses['front_depth'] = replace(
        poses['front_depth'],
        camera_body_link=CAMERA['body_link'],
        camera_offset=CAMERA['xyz_m'],
        camera_rotation=CAMERA['rpy_deg'],
    )
    params.update(
        poses=poses,
        dynamic_meshes=dict(_g1_dynamic_meshes),
        ray_cast_width=240,
        ray_cast_height=135,
        pose_randomization={'enable': False},
        fov_randomization={'enable': False},
    )
    from rpl_training.config_values.randomization import g1_29dof_falcon_hm_randomization as base_dr
    dr_setup = dict(cfg.randomization.setup_terms)
    if args.torso_mass_kg != 0.0:
        m_term = base_dr.setup_terms['mass_randomizer']
        dr_setup['mass_randomizer'] = replace(
            m_term,
            params={
                **m_term.params,
                'enable_link_mass': False,
                'enable_base_mass': True,
                'added_mass_range': [float(args.torso_mass_kg), float(args.torso_mass_kg)],
                'base_mass_body_name': None,
            },
        )
    if args.com_x_m != 0.0:
        c_term = base_dr.setup_terms['randomize_base_com_startup']
        dr_setup['randomize_base_com_startup'] = replace(
            c_term,
            params={
                **c_term.params,
                'enabled': True,
                'base_com_range': {'x': [float(args.com_x_m), float(args.com_x_m)], 'y': [0.0, 0.0], 'z': [0.0, 0.0]},
            },
        )
    dr_cfg = replace(cfg.randomization, setup_terms=dr_setup)

    engine = replace(cfg.simulator.config.sim, fps=500, control_decimation=10)
    cfg = replace(
        cfg,
        simulator=replace(cfg.simulator, config=replace(cfg.simulator.config, sim=engine)),
        terrain=replace(cfg.terrain, terrain_term=new_tt),
        camera=replace(cfg.camera, terms={'warp_depth': replace(cam_term, params=params)}),
        randomization=dr_cfg,
    )
    if args.terrain == 'stairs_up_r36':
        from eval_foothold_suite import uphill_config
        cfg = uphill_config(cfg, replace)

    from holosoma.utils.sim_utils import setup_simulation_environment, setup_simulator_imports
    setup_simulator_imports(cfg)
    import warp as wp
    from holosoma.managers.camera.terms.warp_depth import WarpDepthCamera
    from holosoma.simulator.isaacgym.isaacgym import IsaacGym
    from holosoma.utils.rotations import quat_apply, quat_mul

    camera_init = WarpDepthCamera.__init__
    camera_setup = WarpDepthCamera.setup

    class CameraEnvProxy:
        device = 'cuda:0'

        def __init__(self, env):
            self.real = env

        def __getattr__(self, key):
            return getattr(self.real, key)

    def gpu_camera_init(this, config, env):
        camera_init(this, config, CameraEnvProxy(env))

    def gpu_camera_setup(this):
        camera_setup(this)
        mesh = this.env.terrain_manager.get_state('locomotion_terrain').terrain.mesh
        points = wp.array(np.asarray(mesh.vertices, dtype=np.float32), dtype=wp.vec3, device='cuda:0')
        indices = wp.array(np.asarray(mesh.faces, dtype=np.int32).reshape(-1), dtype=wp.int32, device='cuda:0')
        this._terrain_wp_mesh = wp.Mesh(points=points, indices=indices)
        this._terrain_mesh_id = this._terrain_wp_mesh.id

    def gpu_camera_step(this):
        sim = this.env.simulator
        positions = sim._rigid_body_pos.to('cuda:0')
        quaternions = sim._rigid_body_rot.to('cuda:0')
        for s, index in enumerate(this._body_indices):
            this._global_pos[:, s] = quat_apply(quaternions[:, index], this._local_pos_list[s], w_last=True) + positions[:, index]
            local = quat_mul(this._local_quat_list[s], this._frame_quat, w_last=True)
            this._global_quat[:, s] = quat_mul(quaternions[:, index], local, w_last=True)
        if this._use_dynamic_meshes:
            this._dyna_body_pos[:] = positions[:, this._dyna_body_idx_tensor]
            this._dyna_body_quat[:] = quaternions[:, this._dyna_body_idx_tensor]

    WarpDepthCamera.__init__ = gpu_camera_init
    WarpDepthCamera.setup = gpu_camera_setup
    WarpDepthCamera.step = gpu_camera_step

    parse_original = IsaacGym._parse_sim_params
    setup_original = IsaacGym.setup

    def parse(this):
        p = parse_original(this)
        p.use_gpu_pipeline = False
        p.physx.use_gpu = True
        return p

    def setup(this):
        this.sim_device = 'cuda:0'
        setup_original(this)
        this.sim_device = 'cpu'

    IsaacGym._parse_sim_params = parse
    IsaacGym.setup = setup

    env, _, _ = setup_simulation_environment(cfg, 'cpu')
    sim = env.simulator
    term, = env.action_manager._term_instances.values()
    assert [sim.dof_names[i] for i in (4, 10)] == ['left_ankle_pitch_joint', 'right_ankle_pitch_joint']
    term.p_gains[[4, 10]] = 45.0
    assert abs(float(env.dt) - 0.02) < 1e-6 and abs(float(env.sim_dt) - 0.002) < 1e-6
    assert np.allclose(npcopy(term._kp_scale), 1.0) and np.allclose(npcopy(term._kd_scale), 1.0)
    term._kp_scale[:] = float(args.kp_scale)
    term._kd_scale[:] = float(args.kd_scale)

    terrain = env.terrain_manager.get_state('locomotion_terrain')
    if is_flat:
        grid_cols = max(1, math.ceil(math.sqrt(n)))
        origins = np.zeros((n, 3), dtype=np.float32)
        for i in range(n):
            origins[i, 0] = (i % grid_cols) * 8.0
            origins[i, 1] = (i // grid_cols) * 8.0
        terrain._env_origins[:] = torch.as_tensor(origins, dtype=torch.float32)
        terrain._sync_simulator_env_origins()
    else:
        terrain._terrain_levels[:] = torch.tensor(levels)
        terrain._terrain_types[:] = torch.tensor(cols)
        terrain.refresh_env_origins()

    for eptr, actor in zip(sim.envs, sim.robot_handles):
        props = sim.gym.get_actor_rigid_shape_properties(eptr, actor)
        for prop in props:
            prop.friction = float(args.static)
        sim.gym.set_actor_rigid_shape_properties(eptr, actor, props)

    dt = float(env.dt)
    steps = round(seconds / dt)
    if is_flat:
        schedule = build_flat_schedule(n, steps, dt, args.seed)
    elif args.terrain == 'stairs_up_r36':
        schedule = np.zeros((steps, n, 5), dtype=np.float32)
        schedule[:20, :, 3] = 1.0
        schedule[20:, :, 0] = float(args.vx)
    else:
        schedule = build_obstacle_schedule(n, steps, dt, [args.vx], args.seed, stand_lead_s=0.6)

    ref_upper = np.asarray(json.loads(REF_POSE_JSON.read_text())['pose_rad'], dtype=np.float32)
    stand_q = np.asarray(json.loads(STAND_JSON.read_text())['stand_q'], dtype=np.float32)
    stand = stand_q.copy()
    stand[15:] = ref_upper

    env.set_is_evaluating()
    env.command_manager.commands.zero_()
    env.reset_all()
    if args.terrain == 'stairs_up_r36':
        from eval_foothold_suite import FootholdMetrics
        FootholdMetrics().spawn(terrain, sim)
    sim.robot_root_states[:, 3:7] = torch.tensor([0.0, 0.0, 0.0, 1.0], dtype=sim.robot_root_states.dtype, device=sim.robot_root_states.device)
    sim.robot_root_states[:, 7:13] = 0.0
    sim.set_actor_root_state_tensor_robots()
    sim.dof_pos[:] = torch.as_tensor(stand, dtype=sim.dof_pos.dtype, device=sim.dof_pos.device)
    sim.dof_vel.zero_()
    sim.set_dof_state_tensor_robots()
    sim.refresh_sim_tensors()

    camera = env.camera_manager.get_state('warp_depth')
    baseline_m = np.full(n, 0.095, dtype=np.float32)
    bank = DepthBank(n, args.seed + 19000, augment=args.noisy_depth)
    online = OnlineSparsePointMaps(n, dt=dt)
    student = PointMapStudentAdapter(
        args.checkpoint,
        online,
        count=n,
        device='cuda:0',
        cfg_mode=args.cfg_mode,
        cfg_scale=(1.0 if args.cfg_mode == 'off' else args.cfg_scale),
        det_z0=True,
        default_upper_reference=ref_upper,
        use_fusion=(not args.no_fuse),
        seed=args.seed + 11,
    )

    active = [False]
    tick = [0]
    phase = [0]

    def capture(when: float) -> None:
        camera.step()
        torch.cuda.synchronize()
        camera.capture()
        wp.synchronize_device('cuda:0')
        fov = np.full(n, math.radians(HFOV))
        masked = mask_d455(npcopy(camera.depth_buffer[:, 0]), baseline_m=baseline_m)
        bank.add(masked, when, npcopy(camera._global_pos[:, 0]), npcopy(camera._global_quat[:, 0]), fov, np.ones(n, dtype=bool))
        if when > 0.0 and args.extra_vis_delay > 0.0:
            for d_item in bank.data:
                if len(d_item['depth_available_time']) > 0:
                    d_item['depth_available_time'][-1] += float(args.extra_vis_delay)

    def render_manager(this):
        this.camera_rendered = False
        camera.camera_rendered = False
        if not active[0]:
            return
        phase[0] += 30
        if phase[0] >= round(1 / dt):
            phase[0] -= round(1 / dt)
            capture((tick[0] + 1) * dt)

    env.camera_manager.render_cameras = types.MethodType(render_manager, env.camera_manager)

    fk = URDFFK(URDF_PATH, sim.dof_names)
    contacts = Contacts(sim, fk)
    estimator = ContactVelocityEstimator(n)
    limits = npcopy(sim.hard_dof_pos_limits)
    defaults = npcopy(env.default_dof_pos)
    if defaults.shape[0] == 1:
        defaults = np.repeat(defaults, n, axis=0)
    scales = npcopy(term.action_scales)
    last_target = np.repeat(stand[None], n, axis=0).astype(np.float32)
    delay_ticks = (5 * int(args.delay_substeps) + 1) // 2
    h_lower = torch.as_tensor(limits[:, 0] + 0.025, dtype=torch.float32, device=term.env.device)
    h_upper = torch.as_tensor(limits[:, 1] - 0.025, dtype=torch.float32, device=term.env.device)
    ref_t = torch.as_tensor(ref_upper, dtype=torch.float32, device=term.env.device)
    h_lower[15:] = torch.maximum(h_lower[15:], ref_t - ARM_CLAMP_RAD)
    h_upper[15:] = torch.minimum(h_upper[15:], ref_t + ARM_CLAMP_RAD)
    h_standing = torch.as_tensor(stand, dtype=torch.float32, device=term.env.device).expand(n, -1).clone()
    term._paper_harness = dict(
        lower=h_lower,
        upper=h_upper,
        sent=h_standing.clone(),
        delay_line=deque([h_standing.clone()] * delay_ticks),
    )
    first_response = [None]

    initial = npcopy(sim.robot_root_states)
    x0, y0, z0 = initial[:, 0].copy(), initial[:, 1].copy(), initial[:, 2].copy()
    live = np.ones(n, dtype=bool)
    goal_reached = np.zeros(n, dtype=bool)
    last_dz = np.zeros(n)
    maximum = np.zeros(n)
    min_height = np.full(n, 1e6)
    distance = np.zeros(n)
    counts = np.zeros(n, int)
    se = np.zeros(n)
    knee_max_dq = np.zeros(n)
    max_knee_rad = np.zeros(n)
    max_knee_tau = np.zeros(n)
    max_foot_pitch_deg = np.zeros(n)
    min_vz = np.full(n, 1e6)
    odom_prev_true = np.zeros((n, 3), dtype=np.float64)
    odom_drifted = np.zeros((n, 3), dtype=np.float64)
    odom_rw = np.zeros((n, 3), dtype=np.float64)
    odom_inited = np.zeros(n, dtype=bool)
    odom_rng = np.random.default_rng(args.seed + 999)
    feet_idx = [int(x) for x in env.feet_indices.tolist()]
    post = {}
    flat_hist = [{'command': [], 'root_pos': [], 'root_rot': [], 'post_root_pos': [], 'post_root_rot': []} for _ in range(n)]

    original_physics = sim.simulate_at_each_physics_step

    def physics(this):
        original_physics()
        if active[0]:
            q = npcopy(this.dof_pos)
            excess = np.maximum(limits[:, 0] - q, q - limits[:, 1]).clip(0).max(1)
            maximum[live] = np.maximum(maximum[live], excess[live])

    sim.simulate_at_each_physics_step = types.MethodType(physics, sim)
    original_check = env._check_termination

    def check(this):
        original_check()
        if not active[0]:
            return
        post['root'] = npcopy(sim.robot_root_states)
        post['bad'] = npcopy(this.reset_buf).astype(bool)
        post['height'] = npcopy(terrain.base_heights).reshape(-1)
        progress = post['root'][:, 0] - x0
        lateral = post['root'][:, 1] - y0
        goal_reached[:] |= live & (progress >= goal_dist) & (np.abs(lateral) <= 3.5)
        R = quaternion_matrix(post['root'][:, 3:7])
        vel = rotate(R.swapaxes(-1, -2), post['root'][:, 7:10])
        counts[live] += 1
        se[live] += (vel[live, 0] - schedule[min(tick[0], steps - 1), live, 0]) ** 2
        min_height[live] = np.minimum(min_height[live], post['height'][live])
        distance[live] = progress[live]
        last_dz[live] = post['root'][live, 2] - z0[live]
        if tick[0] >= 10:
            q_now = npcopy(sim.dof_pos)
            kdq = np.abs(npcopy(sim.dof_vel)[:, [3, 9]]).max(1)
            knee_max_dq[live] = np.maximum(knee_max_dq[live], kdq[live])
            kr = q_now[:, [3, 9]].max(1)
            max_knee_rad[live] = np.maximum(max_knee_rad[live], kr[live])
            ktau = np.abs(npcopy(term.torques)[:, [3, 9]]).max(1)
            max_knee_tau[live] = np.maximum(max_knee_tau[live], ktau[live])
            min_vz[live] = np.minimum(min_vz[live], vel[live, 2])
            frot = npcopy(sim._rigid_body_rot)[:, feet_idx, :]
            fqx, fqy, fqz, fqw = frot[..., 0], frot[..., 1], frot[..., 2], frot[..., 3]
            fp_deg = np.degrees(np.arcsin(np.clip(2.0 * (fqw * fqy - fqz * fqx), -1.0, 1.0)))
            cforces = npcopy(sim.contact_forces)[:, feet_idx, 2]
            in_st = np.abs(cforces) > 10.0
            fp_st = np.where(in_st, np.abs(fp_deg), 0.0).max(1)
            max_foot_pitch_deg[live] = np.maximum(max_foot_pitch_deg[live], fp_st[live])
        live[:] &= ~post['bad']

    env._check_termination = types.MethodType(check, env)
    capture(0.0)
    active[0] = True

    try:
        with torch.inference_mode():
            for step in range(steps):
                tick[0] = step
                when = step * dt
                root = npcopy(sim.robot_root_states)
                q = npcopy(sim.dof_pos)
                dq = npcopy(sim.dof_vel)
                R = quaternion_matrix(root[:, 3:7])
                angular = rotate(R.swapaxes(-1, -2), root[:, 10:13])
                gravity = rotate(R.swapaxes(-1, -2), np.broadcast_to([0.0, 0.0, -1.0], (n, 3)))
                kin = fk.compute(q, dq)
                _, contact_points, _ = contacts.read()
                velocity, velocity_valid, _ = estimator.update(kin, angular, contact_points)
                vel_in = np.where(velocity_valid[:, None], velocity, 0.0)
                footpos, footvel = [], []
                for side in ('left', 'right'):
                    name = side + '_ankle_roll_link'
                    pos, vel = fk.point(kin, name, fk.sole_offsets[side])
                    footpos.append(pos)
                    footvel.append(vel)
                footpos = np.stack(footpos, axis=1)
                footvel = np.stack(footvel, axis=1)
                hands = np.stack([kin[0][side + '_wrist_yaw_link'] for side in ('left', 'right')], axis=1)
                state114 = np.concatenate([q, dq, gravity, vel_in, angular, last_target, footpos.reshape(n, 6), footvel.reshape(n, 6), hands.reshape(n, 6)], axis=1).astype(np.float32)

                for eid in range(n):
                    online.record_pose(eid, step, root[eid, 3:7], q[eid], footpos[eid], footvel[eid])
                    if (abs(args.odom_xy_scale - 1.0) > 1e-6 or args.odom_z_drift > 0.0) and step in online.pose_history[eid]:
                        tp = online.pose_history[eid][step]
                        true_p = tp[0]
                        if not odom_inited[eid]:
                            odom_prev_true[eid] = true_p.copy()
                            odom_drifted[eid] = true_p.copy()
                            odom_inited[eid] = True
                        else:
                            dpos = true_p - odom_prev_true[eid]
                            odom_prev_true[eid] = true_p.copy()
                            dpos[0] *= float(args.odom_xy_scale)
                            dpos[1] *= float(args.odom_xy_scale)
                            sig = np.array([0.015, 0.015, float(args.odom_z_drift)], dtype=np.float64)
                            odom_rw[eid] = 0.96 * odom_rw[eid] + math.sqrt(1.0 - 0.96 * 0.96) * sig * odom_rng.standard_normal(3)
                            odom_drifted[eid] += dpos + odom_rw[eid] * dt
                        dp_t = odom_drifted[eid].copy()
                        online.trackers[eid].pos_o[:] = dp_t
                        online.pose_history[eid][step] = (dp_t, tp[1], tp[2], tp[3], tp[4])
                    online.update(eid, bank.data[eid], when)

                cmd5 = schedule[step]
                cmd_in = cmd5[:, :3].copy()
                if (not is_flat) and (first_response[0] is None or (step - first_response[0]) * dt <= 0.4):
                    cmd_in[:] = 0.0
                st_raw = student.step(state114, np.zeros(n, dtype=bool), bank, when, defaults, scales, cmd_in, upper_reference=np.tile(ref_upper, (n, 1))).numpy()
                if student.ready and first_response[0] is None:
                    first_response[0] = step
                alpha = min(1.0, (step - first_response[0]) * dt / 0.4) if first_response[0] is not None else 0.0
                raw = defaults + np.clip(st_raw, -100, 100) * scales
                target = stand[None, :] + alpha * (raw - stand[None, :])
                target[:, 15:] = np.clip(target[:, 15:], ref_upper[None, :] - ARM_CLAMP_RAD, ref_upper[None, :] + ARM_CLAMP_RAD)
                target = np.clip(target, limits[:, 0] + 0.025, limits[:, 1] - 0.025)
                raw_exec = np.clip((target - defaults) / scales, -100, 100).astype(np.float32)
                env.step({'actions': torch.as_tensor(raw_exec, dtype=torch.float32)})
                last_target = npcopy(term._paper_harness['sent']) if getattr(args, 'legacy_sent_last_target', False) else target.astype(np.float32).copy()

                if is_flat:
                    for eid in range(n):
                        flat_hist[eid]['command'].append(cmd5[eid].copy())
                        flat_hist[eid]['root_pos'].append(root[eid, :3].copy())
                        flat_hist[eid]['root_rot'].append(root[eid, 3:7].copy())
                        flat_hist[eid]['post_root_pos'].append(post['root'][eid, :3].copy())
                        flat_hist[eid]['post_root_rot'].append(post['root'][eid, 3:7].copy())
                if not live.any():
                    break

        rows = []
        for eid in range(n):
            survived = bool(live[eid] and counts[eid] == steps)
            if is_flat:
                fh = {k: np.asarray(v) for k, v in flat_hist[eid].items()}
                passed = bool(survived and len(fh['command']) == steps and flat_qualified(fh, dt))
            elif args.terrain == 'stairs_up_r36':
                passed = bool(survived and (last_dz[eid] >= 0.80 or (goal_reached[eid] and min_height[eid] >= 0.35)))
            else:
                passed = bool(survived and goal_reached[eid] and min_height[eid] >= 0.35 and maximum[eid] <= math.radians(10.0))
            rows.append(dict(
                env=eid,
                level=levels[eid],
                survived=survived,
                passed=passed,
                dx_m=round(float(distance[eid]), 2),
                min_h=round(float(min_height[eid]), 3),
                excess_deg=round(math.degrees(float(maximum[eid])), 2),
                knee_max_dq=round(float(knee_max_dq[eid]), 2),
                max_knee_rad=round(float(max_knee_rad[eid]), 3),
                max_knee_tau_Nm=round(float(max_knee_tau[eid]), 1),
                max_abs_foot_pitch_deg=round(float(max_foot_pitch_deg[eid]), 1),
                min_vz=round(float(min_vz[eid]), 3),
            ))
        out = dict(
            terrain=args.terrain,
            delay_ms=args.delay_substeps * 5,
            vx=args.vx,
            episodes=n,
            survived=sum(r['survived'] for r in rows),
            passed=sum(r['passed'] for r in rows),
            pass_rate=round(sum(r['passed'] for r in rows) / n, 4),
            vx_rmse=round(float(math.sqrt(se.sum() / max(1, counts.sum()))), 4),
            max_excess_deg=max(r['excess_deg'] for r in rows),
            knee_max_dq=max(r['knee_max_dq'] for r in rows),
            max_knee_rad=max(r['max_knee_rad'] for r in rows),
            max_knee_tau_Nm=max(r['max_knee_tau_Nm'] for r in rows),
            max_abs_foot_pitch_deg=max(r['max_abs_foot_pitch_deg'] for r in rows),
            min_vz=min(r['min_vz'] for r in rows),
            median_dx_m=round(float(np.median([r['dx_m'] for r in rows])), 2),
            stress_cfg=dict(
                kp_scale=args.kp_scale, kd_scale=args.kd_scale,
                torso_mass_kg=args.torso_mass_kg, com_x_m=args.com_x_m,
                extra_vis_delay=args.extra_vis_delay, odom_xy_scale=args.odom_xy_scale,
                odom_z_drift=args.odom_z_drift, friction_static=args.static,
            ),
            rows=rows,
        )
        return out
    finally:
        sim.gym.destroy_sim(sim.sim)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument('--checkpoint', type=Path, required=True)
    ap.add_argument('--output', type=Path, required=True)
    ap.add_argument('--terrain', default='all')
    ap.add_argument('--delay-substeps', type=int, default=4)
    ap.add_argument('--num-envs', type=int, default=16)
    ap.add_argument('--levels', default='')
    ap.add_argument('--vx', type=float, default=0.50)
    ap.add_argument('--seconds', type=float)
    ap.add_argument('--goal-distance', type=float)
    ap.add_argument('--static', type=float, default=1.2)
    ap.add_argument('--dynamic', type=float, default=1.0)
    ap.add_argument('--seed', type=int, default=20261206)
    ap.add_argument('--cfg-mode', type=str, default='cfg_step2', choices=('cfg_step2', 'off'))
    ap.add_argument('--cfg-scale', type=float, default=1.25)
    ap.add_argument('--no-fuse', action='store_true')
    ap.add_argument('--noisy-depth', action='store_true')
    ap.add_argument('--probe-h5', type=Path)
    ap.add_argument('--suite-r36', action='store_true')
    ap.add_argument('--r36-shard', default='', help='Optional shard i/k for 12 R36 batches, e.g. 0/3')
    ap.add_argument('--legacy-sent-last-target', action='store_true')
    ap.add_argument('--kp-scale', type=float, default=0.85)
    ap.add_argument('--kd-scale', type=float, default=1.0)
    ap.add_argument('--torso-mass-kg', type=float, default=2.5)
    ap.add_argument('--com-x-m', type=float, default=0.025)
    ap.add_argument('--extra-vis-delay', type=float, default=0.030)
    ap.add_argument('--odom-xy-scale', type=float, default=1.15)
    ap.add_argument('--odom-z-drift', type=float, default=0.020)
    ap.add_argument('--worker', action='store_true')
    args = ap.parse_args()

    args.output.mkdir(parents=True, exist_ok=True)
    if args.worker:
        res = eval_worker(args)
        (args.output / 'result.json').write_text(json.dumps(res, indent=2) + '\n')
        print(json.dumps({k: v for k, v in res.items() if k != 'rows'}), flush=True)
        return

    terrains = (
        []
        if args.terrain in ('none', '')
        else (['stairs_up', 'stairs_down', 'slopes', 'stepping_stones_columns', 'gap', 'low_platforms_single', 'low_platforms', 'flat']
              if args.terrain == 'all'
              else args.terrain.split(','))
    )
    summary_path = args.output / 'eval_summary.json'
    summary = json.loads(summary_path.read_text()) if (summary_path.is_file() and args.terrain in ('none', '')) else {}
    if args.probe_h5 and args.probe_h5.is_file():
        summary['standing_probe'] = run_standing_probe(args.checkpoint, args.probe_h5, 'cuda:0', (1.0 if args.cfg_mode == 'off' else args.cfg_scale), cfg_mode=args.cfg_mode)
        print('STANDING_PROBE:', json.dumps(summary['standing_probe']), flush=True)

    for i, t in enumerate(terrains):
        sub = args.output / f'{t}_d{args.delay_substeps}'
        cmd = [
            sys.executable, __file__, '--worker',
            '--checkpoint', str(args.checkpoint),
            '--output', str(sub),
            '--terrain', t,
            '--delay-substeps', str(args.delay_substeps),
            '--num-envs', str(args.num_envs),
            '--vx', str(0.45 if t in ('stepping_stones_columns', 'stairs_up_r36') else args.vx),
            '--seed', str(args.seed + i * 100),
            '--cfg-mode', str(args.cfg_mode),
            '--cfg-scale', str(1.0 if args.cfg_mode == 'off' else args.cfg_scale),
            '--static', str(args.static),
            '--dynamic', str(args.dynamic),
            '--kp-scale', str(args.kp_scale),
            '--kd-scale', str(args.kd_scale),
            '--torso-mass-kg', str(args.torso_mass_kg),
            '--com-x-m', str(args.com_x_m),
            '--extra-vis-delay', str(args.extra_vis_delay),
            '--odom-xy-scale', str(args.odom_xy_scale),
            '--odom-z-drift', str(args.odom_z_drift),
        ]
        if args.levels:
            cmd += ['--levels', args.levels]
        if args.seconds is not None:
            cmd += ['--seconds', str(args.seconds)]
        if args.goal_distance is not None:
            cmd += ['--goal-distance', str(args.goal_distance)]
        if args.noisy_depth:
            cmd.append('--noisy-depth')
        if args.no_fuse:
            cmd.append('--no-fuse')
        if args.legacy_sent_last_target:
            cmd.append('--legacy-sent-last-target')
        subprocess.run(cmd, check=True)
        summary[f'{t}_d{args.delay_substeps}'] = json.loads((sub / 'result.json').read_text())

    if args.suite_r36:
        r36_specs = []
        for idx, rseed in enumerate(range(501, 513)):
            lv = '4,5,6' if idx % 2 == 0 else '5,6,7'
            vx_val = 0.45 if idx < 6 else 0.50
            r36_specs.append((idx, f'b{idx:02d}_s{rseed}', vx_val, lv, rseed))
        if args.r36_shard:
            si, sk = (int(x) for x in args.r36_shard.split('/'))
            run_specs = [sp for sp in r36_specs if sp[0] % sk == si]
        else:
            run_specs = r36_specs
        for _, tag, vx_val, r36_levels, rseed in run_specs:
            sub = args.output / f'suite_r36_{tag}_d{args.delay_substeps}'
            cmd = [
                sys.executable, __file__, '--worker',
                '--checkpoint', str(args.checkpoint),
                '--output', str(sub),
                '--terrain', 'stairs_up_r36',
                '--delay-substeps', str(args.delay_substeps),
                '--num-envs', '3',
                '--levels', r36_levels,
                '--vx', str(vx_val),
                '--seconds', '14.0',
                '--goal-distance', '2.5',
                '--seed', str(rseed),
                '--cfg-mode', str(args.cfg_mode),
                '--cfg-scale', str(1.0 if args.cfg_mode == 'off' else args.cfg_scale),
            ]
            if args.noisy_depth:
                cmd.append('--noisy-depth')
            if args.no_fuse:
                cmd.append('--no-fuse')
            if args.legacy_sent_last_target:
                cmd.append('--legacy-sent-last-target')
            subprocess.run(cmd, check=True)
        parts = []
        for _, tag, _, _, _ in r36_specs:
            rf = args.output / f'suite_r36_{tag}_d{args.delay_substeps}' / 'result.json'
            if rf.is_file():
                res = json.loads(rf.read_text())
                res['tag'] = tag
                parts.append(res)
        if len(parts) == 12:
            all_rows = [r for p in parts for r in p['rows']]
            total_eps = len(all_rows)
            summary[f'suite_r36_d{args.delay_substeps}'] = dict(
                terrain='suite_r36',
                delay_ms=args.delay_substeps * 5,
                episodes=total_eps,
                survived=sum(r['survived'] for r in all_rows),
                passed=sum(r['passed'] for r in all_rows),
                pass_rate=round(sum(r['passed'] for r in all_rows) / total_eps, 4),
                vx_rmse=round(math.sqrt(sum(p['vx_rmse'] ** 2 for p in parts) / len(parts)), 4),
                max_excess_deg=max(r['excess_deg'] for r in all_rows),
                knee_max_dq=max(r['knee_max_dq'] for r in all_rows),
                batches={p['tag']: {k: v for k, v in p.items() if k != 'rows'} for p in parts},
                rows=all_rows,
            )

    (args.output / 'eval_summary.json').write_text(json.dumps(summary, indent=2) + '\n')
    compact = {k: ({kk: vv for kk, vv in v.items() if kk != 'rows'} if isinstance(v, dict) else v) for k, v in summary.items()}
    print('EVAL_SUMMARY:', json.dumps(compact, indent=2), flush=True)


if __name__ == '__main__':
    main()
