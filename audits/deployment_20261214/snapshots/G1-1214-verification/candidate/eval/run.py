"""Closed-loop multi-skill DirectPolicy evaluator comparing pointmap odometry estimators."""
from __future__ import annotations

import argparse
from collections import deque
import ctypes
from dataclasses import replace
import json
import math
from pathlib import Path
import sys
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
from waist_camera import CAMERA, HFOV, mask_d455, patch_d455_depth_bank
from recording_math import URDFFK, ContactVelocityEstimator, quaternion_matrix, rotate
from recording_sensors import Contacts
from collect_multiskill_depth import assign_exclusive_tiles, build_flat_schedule, build_obstacle_schedule, flat_qualified
from pointmap_student_runtime import OnlineSparsePointMaps, PointMapStudentAdapter
import importlib.util
import pointmap_student_runtime as pm_runtime
spec=importlib.util.spec_from_file_location('patched_tracker',Path(__file__).with_name('pointmap_sparse.py'))
candidate=importlib.util.module_from_spec(spec)
spec.loader.exec_module(candidate)
pm_runtime.SparsePointMapTracker=candidate.SparsePointMapTracker
assert OnlineSparsePointMaps(1).trackers[0].__class__ is candidate.SparsePointMapTracker
print('using candidate',candidate.__file__,flush=True)


REPO = Path('/data/g1_stairs_work/ref_runtime')
REF_POSE_JSON = Path('/data/g1_stairs_work/g1_reference_continuity_20261121/reference_pose.json')
STAND_JSON = Path('/data/g1_stairs_work/g1_waist_d455_20261201/forward_stand_command.json')
URDF_PATH = REPO / 'thirdparty/holosoma/src/holosoma/holosoma/data/robots/g1/g1_29dof_rev_1_0.urdf'
TEACHER_REF = Path('/data/g1_stairs_work/multiskill_20261206/teachers/accepted/stairs_up.pt')
LIB_PATH = Path('/tmp/zky_eskf/libeskf_eval.so')

RATE_LIMIT_RAD = 0.030
ARM_CLAMP_RAD = 0.20

VARIANT_MAP = {
    'current': 0,
    'b2_c10': 1,
    'b3_only': 2,
    'b3_c10': 3,
    'b3_geom_c10': 4,
    'b3_soft_c10': 5,
}


def npcopy(v):
    return v.detach().cpu().numpy().copy()


def load_eskf_lib():
    lib = ctypes.CDLL(str(LIB_PATH))
    dp = ctypes.POINTER(ctypes.c_double)
    fp = ctypes.POINTER(ctypes.c_float)
    ip = ctypes.POINTER(ctypes.c_int)
    lib.eskf_create.argtypes = [ctypes.c_int, ctypes.c_int]
    lib.eskf_create.restype = ctypes.c_void_p
    lib.eskf_reset.argtypes = [ctypes.c_void_p, ctypes.c_int, dp, dp]
    lib.eskf_reset.restype = None
    lib.eskf_step_batch.argtypes = [ctypes.c_void_p, ctypes.c_int, dp, dp, dp, dp, dp, fp, ctypes.c_double]
    lib.eskf_step_batch.restype = None
    lib.eskf_consume_odom.argtypes = [ctypes.c_void_p, ctypes.c_int, dp, dp]
    lib.eskf_consume_odom.restype = None
    lib.eskf_get_stats.argtypes = [ctypes.c_void_p, ctypes.c_int, dp, ip, ip, ip]
    lib.eskf_get_stats.restype = None
    lib.eskf_destroy.argtypes = [ctypes.c_void_p]
    lib.eskf_destroy.restype = None
    return lib


def install_eval_delay() -> None:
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
    else:
        level_pool = [2, 4, 6, 8]

    effective_terrain = 'stairs_up' if is_flat else args.terrain
    seconds = args.seconds if args.seconds is not None else (
        10.5 if is_flat else (15.0 if 'low_platforms' in effective_terrain or effective_terrain == 'stepping_stones_columns' else 14.0)
    )
    goal_dist = args.goal_distance if args.goal_distance is not None else (
        0.0 if is_flat else (2.5 if effective_terrain in ('stepping_stones_columns', 'stairs_up') else 3.0)
    )

    if is_flat:
        levels, cols, num_cols = [0] * n, [0] * n, 1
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
    engine = replace(cfg.simulator.config.sim, fps=500, control_decimation=10)
    cfg = replace(
        cfg,
        simulator=replace(cfg.simulator, config=replace(cfg.simulator.config, sim=engine)),
        terrain=replace(cfg.terrain, terrain_term=new_tt),
        camera=replace(cfg.camera, terms={'warp_depth': replace(cam_term, params=params)}),
    )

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
    sim_dt = float(env.sim_dt)
    steps = round(seconds / dt)
    if is_flat:
        schedule = build_flat_schedule(n, steps, dt, args.seed)
    else:
        schedule = build_obstacle_schedule(n, steps, dt, [args.vx], args.seed, stand_lead_s=0.6)

    ref_upper = np.asarray(json.loads(REF_POSE_JSON.read_text())['pose_rad'], dtype=np.float32)
    stand_q = np.asarray(json.loads(STAND_JSON.read_text())['stand_q'], dtype=np.float32)
    stand = stand_q.copy()
    stand[15:] = ref_upper

    env.set_is_evaluating()
    env.command_manager.commands.zero_()
    env.reset_all()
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

    # Setup ESKF C++ library if not stance mode
    use_eskf = args.odom_mode != 'stance'
    eskf_lib = load_eskf_lib() if use_eskf else None
    eskf_handle = eskf_lib.eskf_create(n, VARIANT_MAP[args.odom_mode]) if use_eskf else None
    imu_rng = np.random.default_rng(args.seed + 77777)
    a_sig = 0.35 if args.imu_noise_level == 'noisy' else 0.15
    g_sig = 0.02 if args.imu_noise_level == 'noisy' else 0.01
    true_bias = np.array([0.04, -0.03, 0.05], dtype=np.float64)
    g_vec = np.array([0.0, 0.0, 9.80665], dtype=np.float64)

    prev_vel_w = np.zeros((n, 3), dtype=np.float64)
    last_fc4 = np.full((n, 4), 200.0, dtype=np.float32)

    if use_eskf:
        q0_wxyz = np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float64)
        for eid in range(n):
            a0 = g_vec + true_bias + imu_rng.normal(0.0, a_sig, 3)
            eskf_lib.eskf_reset(
                eskf_handle, eid,
                q0_wxyz.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
                a0.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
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
    post = {}
    flat_hist = [{'command': [], 'root_pos': [], 'root_rot': [], 'post_root_pos': [], 'post_root_rot': []} for _ in range(n)]

    # Closed-loop odom & contact diagnostics
    est_pos_hist = np.zeros((steps, n, 3), dtype=np.float64)
    gt_pos_hist = np.zeros((steps, n, 3), dtype=np.float64)
    gt_yaw_hist = np.zeros((steps, n), dtype=np.float64)
    live_hist = np.zeros((steps, n), dtype=bool)
    fc4_hist = np.zeros((steps, n, 4), dtype=np.float32)
    max_age_hist = np.zeros((steps, n), dtype=np.float32)

    original_physics = sim.simulate_at_each_physics_step

    def physics(this):
        original_physics()
        if active[0]:
            q = npcopy(this.dof_pos)
            excess = np.maximum(limits[:, 0] - q, q - limits[:, 1]).clip(0).max(1)
            maximum[live] = np.maximum(maximum[live], excess[live])
            if use_eskf:
                this.gym.refresh_actor_root_state_tensor(this.sim)
                rs = npcopy(this.robot_root_states)
                q_xyzw = rs[:, 3:7].astype(np.float64)
                R_wb = quaternion_matrix(q_xyzw).astype(np.float64)
                q_wxyz = np.ascontiguousarray(np.concatenate([q_xyzw[:, 3:4], q_xyzw[:, 0:3]], axis=1))
                vel_w = rs[:, 7:10].astype(np.float64)
                a_w = (vel_w - prev_vel_w) / sim_dt
                prev_vel_w[:] = vel_w
                omega_w = rs[:, 10:13].astype(np.float64)
                omega_b = np.ascontiguousarray(rotate(R_wb.swapaxes(-1, -2), omega_w) + imu_rng.normal(0.0, g_sig, (n, 3)))
                a_imu_b = np.ascontiguousarray(rotate(R_wb.swapaxes(-1, -2), a_w + g_vec[None, :]) + true_bias[None, :] + imu_rng.normal(0.0, a_sig, (n, 3)))
                q12 = np.ascontiguousarray(q[:, :12].astype(np.float64))
                dq12 = np.ascontiguousarray(npcopy(this.dof_vel)[:, :12].astype(np.float64))
                eskf_lib.eskf_step_batch(
                    eskf_handle, n,
                    q_wxyz.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
                    omega_b.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
                    a_imu_b.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
                    q12.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
                    dq12.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
                    last_fc4.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
                    sim_dt,
                )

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
            kdq = np.abs(npcopy(sim.dof_vel)[:, [3, 9]]).max(1)
            knee_max_dq[live] = np.maximum(knee_max_dq[live], kdq[live])
        live[:] &= ~post['bad']

    env._check_termination = types.MethodType(check, env)
    capture(0.0)
    active[0] = True

    dp_buf = np.zeros(3, dtype=np.float64)
    dyaw_buf = ctypes.c_double(0.0)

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
                fc4, contact_points, _ = contacts.read()
                if step > 0:
                    last_fc4[:] = fc4
                fc4_hist[step] = last_fc4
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
                    if not use_eskf:
                        online.record_pose(eid, step, root[eid, 3:7], q[eid], footpos[eid], footvel[eid])
                    else:
                        eskf_lib.eskf_consume_odom(
                            eskf_handle, eid,
                            dp_buf.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
                            ctypes.byref(dyaw_buf),
                        )
                        hist = online.pose_history[eid]
                        hist[step] = online.trackers[eid].record_pose(
                            footpos[eid], footvel[eid], root[eid, 3:7], q[eid],
                            external_odom=(float(dyaw_buf.value), dp_buf.copy()),
                        )
                        if len(hist) > 250:
                            del hist[next(iter(hist))]
                    online.update(eid, bank.data[eid], when)
                    est_pos_hist[step, eid] = online.trackers[eid].pos_o.copy()
                    gt_pos_hist[step, eid] = root[eid, :3]
                    gt_yaw_hist[step, eid] = math.atan2(R[eid, 1, 0], R[eid, 0, 0])
                    max_age_hist[step, eid] = float(np.max(online.ages[eid]))
                    live_hist[step, eid] = bool(live[eid])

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
                last_target = target.astype(np.float32).copy()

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
        all_xy_err, all_z_err, all_ages = [], [], []
        td_fwd_errs, td_z_errs = [], []
        max_rej_list, acc_total_sum, acc_nocontact_sum, edge_sw_sum = [], 0, 0, 0

        for eid in range(n):
            survived = bool(live[eid] and counts[eid] == steps)
            if is_flat:
                fh = {k: np.asarray(v) for k, v in flat_hist[eid].items()}
                passed = bool(survived and len(fh['command']) == steps and flat_qualified(fh, dt))
            else:
                passed = bool(survived and goal_reached[eid] and min_height[eid] >= 0.35 and maximum[eid] <= math.radians(10.0))

            valid_idx = np.where(live_hist[:, eid])[0]
            last_v = int(valid_idx[-1]) if len(valid_idx) else 0
            all_ages.extend(max_age_hist[:last_v + 1, eid].tolist())
            xy_rmse_e = z_rmse_e = xy_max_e = z_max_e = 0.0
            if last_v >= 45:
                d_est = est_pos_hist[45:last_v + 1, eid] - est_pos_hist[:last_v + 1 - 45, eid]
                d_gt = gt_pos_hist[45:last_v + 1, eid] - gt_pos_hist[:last_v + 1 - 45, eid]
                err = d_est - d_gt
                exy = np.hypot(err[:, 0], err[:, 1]) * 100.0
                ez = np.abs(err[:, 2]) * 100.0
                xy_rmse_e = float(np.sqrt(np.mean(exy ** 2)))
                z_rmse_e = float(np.sqrt(np.mean(ez ** 2)))
                xy_max_e = float(np.max(exy))
                z_max_e = float(np.max(ez))
                all_xy_err.extend(exy.tolist())
                all_z_err.extend(ez.tolist())

                # Touchdown signed forward & Z error (t > 1.1 s)
                for s_idx in range(55, last_v + 1):
                    fL_prev = max(fc4_hist[s_idx - 1, eid, 0], fc4_hist[s_idx - 1, eid, 1])
                    fL_cur  = max(fc4_hist[s_idx, eid, 0], fc4_hist[s_idx, eid, 1])
                    fR_prev = max(fc4_hist[s_idx - 1, eid, 2], fc4_hist[s_idx - 1, eid, 3])
                    fR_cur  = max(fc4_hist[s_idx, eid, 2], fc4_hist[s_idx, eid, 3])
                    if (fL_prev < 10.0 and fL_cur >= 10.0) or (fR_prev < 10.0 and fR_cur >= 10.0):
                        e_vec = (est_pos_hist[s_idx, eid] - est_pos_hist[s_idx - 45, eid]) - (gt_pos_hist[s_idx, eid] - gt_pos_hist[s_idx - 45, eid])
                        yw = gt_yaw_hist[s_idx, eid]
                        efwd = (math.cos(yw) * e_vec[0] + math.sin(yw) * e_vec[1]) * 100.0
                        td_fwd_errs.append(float(efwd))
                        td_z_errs.append(float(e_vec[2] * 100.0))

            mrej = 0.0
            if use_eskf:
                mr = ctypes.c_double(0.0)
                at = ctypes.c_int(0); anc = ctypes.c_int(0); esw = ctypes.c_int(0)
                eskf_lib.eskf_get_stats(eskf_handle, eid, ctypes.byref(mr), ctypes.byref(at), ctypes.byref(anc), ctypes.byref(esw))
                mrej = float(mr.value)
                acc_total_sum += int(at.value)
                acc_nocontact_sum += int(anc.value)
                edge_sw_sum += int(esw.value)
            max_rej_list.append(mrej)

            rows.append(dict(
                env=eid,
                level=int(levels[eid]),
                survived=survived,
                passed=passed,
                fell=bool(not survived),
                limit_fail=bool(survived and not passed and maximum[eid] > math.radians(10.0)),
                misstep_or_short=bool(survived and not passed and maximum[eid] <= math.radians(10.0)),
                dx_m=round(float(distance[eid]), 2),
                min_h=round(float(min_height[eid]), 3),
                excess_deg=round(math.degrees(float(maximum[eid])), 2),
                xy_rmse_cm=round(xy_rmse_e, 2),
                z_rmse_cm=round(z_rmse_e, 2),
                xy_max_cm=round(xy_max_e, 2),
                z_max_cm=round(z_max_e, 2),
                max_rej_ms=round(mrej, 1),
            ))

        out = dict(
            terrain=args.terrain,
            odom_mode=args.odom_mode,
            imu_noise_level=args.imu_noise_level,
            episodes=n,
            survived=sum(r['survived'] for r in rows),
            passed=sum(r['passed'] for r in rows),
            pass_rate=round(sum(r['passed'] for r in rows) / n, 4),
            fell=sum(r['fell'] for r in rows),
            limit_fail=sum(r['limit_fail'] for r in rows),
            misstep_or_short=sum(r['misstep_or_short'] for r in rows),
            vx_rmse=round(float(math.sqrt(se.sum() / max(1, counts.sum()))), 4),
            max_excess_deg=max(r['excess_deg'] for r in rows),
            median_dx_m=round(float(np.median([r['dx_m'] for r in rows])), 2),
            odom_xy_rmse_cm=round(float(np.sqrt(np.mean(np.square(all_xy_err)))) if all_xy_err else 0.0, 2),
            odom_xy_max_cm=round(float(np.max(all_xy_err)) if all_xy_err else 0.0, 2),
            odom_z_rmse_cm=round(float(np.sqrt(np.mean(np.square(all_z_err)))) if all_z_err else 0.0, 2),
            odom_z_max_cm=round(float(np.max(all_z_err)) if all_z_err else 0.0, 2),
            td_count=len(td_fwd_errs),
            td_fwd_mean_cm=round(float(np.mean(td_fwd_errs)) if td_fwd_errs else 0.0, 2),
            td_fwd_p95abs_cm=round(float(np.percentile(np.abs(td_fwd_errs), 95)) if td_fwd_errs else 0.0, 2),
            td_z_mean_cm=round(float(np.mean(td_z_errs)) if td_z_errs else 0.0, 2),
            td_z_p95abs_cm=round(float(np.percentile(np.abs(td_z_errs), 95)) if td_z_errs else 0.0, 2),
            keyframe_age_p50_s=round(float(np.percentile(all_ages, 50)) if all_ages else 0.0, 3),
            keyframe_age_p95_s=round(float(np.percentile(all_ages, 95)) if all_ages else 0.0, 3),
            max_rej_ms=round(float(max(max_rej_list)) if max_rej_list else 0.0, 1),
            nocontact_pct=round(100.0 * acc_nocontact_sum / acc_total_sum, 2) if acc_total_sum > 0 else 0.0,
            edge_switches_per_ep=round(edge_sw_sum / n, 1),
            rows=rows,
        )
        return out
    finally:
        if eskf_handle is not None:
            eskf_lib.eskf_destroy(eskf_handle)
        sim.gym.destroy_sim(sim.sim)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument('--checkpoint', type=Path, required=True)
    ap.add_argument('--output', type=Path, required=True)
    ap.add_argument('--terrain', required=True)
    ap.add_argument('--odom-mode', required=True, choices=('stance', *VARIANT_MAP.keys()))
    ap.add_argument('--imu-noise-level', default='normal', choices=('normal', 'noisy'))
    ap.add_argument('--delay-substeps', type=int, default=4)
    ap.add_argument('--num-envs', type=int, default=16)
    ap.add_argument('--levels', default='')
    ap.add_argument('--vx', type=float, default=0.50)
    ap.add_argument('--seconds', type=float)
    ap.add_argument('--goal-distance', type=float)
    ap.add_argument('--static', type=float, default=1.2)
    ap.add_argument('--dynamic', type=float, default=1.0)
    ap.add_argument('--seed', type=int, default=20261206)
    ap.add_argument('--cfg-mode', type=str, default='off', choices=('cfg_step2', 'off'))
    ap.add_argument('--cfg-scale', type=float, default=1.0)
    ap.add_argument('--no-fuse', action='store_true')
    ap.add_argument('--noisy-depth', action='store_true')
    args = ap.parse_args()

    args.output.mkdir(parents=True, exist_ok=True)
    res = eval_worker(args)
    (args.output / 'result.json').write_text(json.dumps(res, indent=2, default=lambda x: int(x) if hasattr(x, 'item') and isinstance(x.item(), int) else float(x)) + '\n')
    print(json.dumps({k: v for k, v in res.items() if k != 'rows'}, default=lambda x: int(x) if hasattr(x, 'item') and isinstance(x.item(), int) else float(x)), flush=True)


if __name__ == '__main__':
    main()
