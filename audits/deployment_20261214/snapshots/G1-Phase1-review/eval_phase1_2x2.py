"""Phase 1 zero-training 2x2 paired closed-loop evaluator (isolated in /tmp/zky_phase1_2x2).

Fixed factors:
  - R5 student_final.pt, det_z0=True, cfg_mode=off, cfg_scale=1.0, noisy_depth=True
  - delay_substeps=4 (20 ms), original 64-frame pointmap_sparse.py cache
  - odom_mode=current (ImuLegESKF::kBaseline), imu_noise_level=normal
  - Forced uniform vx=0.55 m/s (NO +/-0.04 jitter), 0.6s stand lead + 0.2s ramp, 14.0s episode

2x2 cells (--cell A|B|C|D):
  A: yaw=0,             control=sim     (2ms slew=0.030 all 29 joints + clip_torques, sent stays at slew target)
  B: yaw=0,             control=onboard (2ms C++ pos-center projection: legs/waist slew=0.030, arms=0.014,
                                         rate=clamp(desired,sent+/-slew),
                                         sent=clamp(clamp(rate, q+kd*dq/kp +/- eff/kp), hard_lo, hard_hi),
                                         desired written back to last_target)
  C: yaw=recorded ZOH,  control=sim     (synthetic stress test: walk_prev1.npz 178.621-180.836s ZOH applied at turn_onset_s)
  D: yaw=recorded ZOH,  control=onboard
"""
from __future__ import annotations

import argparse
from collections import deque
import ctypes
from dataclasses import replace
import hashlib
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
from collect_multiskill_depth import assign_exclusive_tiles
from pointmap_student_runtime import OnlineSparsePointMaps, PointMapStudentAdapter

REPO = Path('/data/g1_stairs_work/ref_runtime')
REF_POSE_JSON = Path('/data/g1_stairs_work/g1_reference_continuity_20261121/reference_pose.json')
STAND_JSON = Path('/data/g1_stairs_work/g1_waist_d455_20261201/forward_stand_command.json')
URDF_PATH = REPO / 'thirdparty/holosoma/src/holosoma/holosoma/data/robots/g1/g1_29dof_rev_1_0.urdf'
TEACHER_REF = Path('/data/g1_stairs_work/multiskill_20261206/teachers/accepted/stairs_up.pt')
LIB_PATH = Path('/tmp/zky_eskf/libeskf_eval.so')
YAW_PROFILE_PATH = Path('/tmp/zky_phase1_2x2/yaw_profile_1786_1808.json')

RATE_LIMIT_RAD = 0.030
ARM_SLEW_2MS_ONBOARD = 0.014  # C++ State_Diffusion.cpp: 0.007 rad/1ms * 2
ARM_CLAMP_RAD = 0.20

CELL_SPEC = {
    'A': ('straight', 'sim'),
    'B': ('straight', 'onboard'),
    'C': ('turn_zoh', 'sim'),
    'D': ('turn_zoh', 'onboard'),
}


def npcopy(v):
    return v.detach().cpu().numpy().copy()


def contact_label(f_l: float, f_r: float) -> str:
    cl = f_l >= 10.0
    cr = f_r >= 10.0
    if cl and cr:
        return 'both'
    if cl:
        return 'L'
    if cr:
        return 'R'
    return 'none'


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


def build_phase1_schedule(
    n: int,
    steps: int,
    hz: int,
    vx: float,
    turn_mode: str,
    turn_onset_s: float,
    yaw_sign: float,
) -> tuple[np.ndarray, dict]:
    """Forced identical vx=0.55 across all envs with 0.6s stand lead + 0.2s ramp + optional ZOH yaw."""
    assert hz == 50
    sched = np.zeros((steps, n, 5), dtype=np.float32)
    lead = round(0.60 * hz)  # 30 ticks
    ramp = round(0.20 * hz)  # 10 ticks
    sched[:lead, :, 3] = 1.0
    sched[lead:min(steps, lead + ramp), :, 0] = (vx * np.linspace(0.2, 1.0, min(ramp, max(1, steps - lead))))[:, None]
    if lead + ramp < steps:
        sched[lead + ramp:, :, 0] = vx

    yaw_steps = []
    if turn_mode == 'turn_zoh':
        prof = json.loads(YAW_PROFILE_PATH.read_text())
        pairs = np.asarray(prof['zoh_t_rel_s_and_wz'], dtype=np.float64)
        t_rel = pairs[:, 0]
        wz_arr = pairs[:, 1] * float(yaw_sign)
        dur = float(prof['duration_s'])
        for step in range(steps):
            when = step / float(hz)
            if (turn_onset_s - 1e-9) <= when <= (turn_onset_s + dur + 1e-9):
                u = max(0.0, when - turn_onset_s)
                idx = int(np.searchsorted(t_rel, u + 1e-9, side='right')) - 1
                idx = max(0, min(idx, len(wz_arr) - 1))
                sched[step, :, 2] = float(wz_arr[idx])
                yaw_steps.append(step)

    meta = dict(
        yaw_active_ticks=len(yaw_steps),
        first_yaw_step=yaw_steps[0] if yaw_steps else None,
        last_yaw_step=yaw_steps[-1] if yaw_steps else None,
        yaw_first_wz_rad_s=round(float(sched[yaw_steps[0], 0, 2]), 5) if yaw_steps else 0.0,
        yaw_last_wz_rad_s=round(float(sched[yaw_steps[-1], 0, 2]), 5) if yaw_steps else 0.0,
    )
    return sched, meta


def install_phase1_action_harness(control_mode: str, uniform_arm_slew: bool) -> None:
    from holosoma.managers.action.terms.joint_control import JointPositionActionTerm

    orig_process = getattr(JointPositionActionTerm, '_orig_process_actions', JointPositionActionTerm.process_actions)
    orig_apply = getattr(JointPositionActionTerm, '_orig_apply_actions', JointPositionActionTerm.apply_actions)
    JointPositionActionTerm._orig_process_actions = orig_process
    JointPositionActionTerm._orig_apply_actions = orig_apply

    def delayed_process(self, actions):
        orig_process(self, actions)
        if hasattr(self, '_phase1_harness'):
            self.paper_desired = self.env.default_dof_pos + self._actions_after_delay * self.action_scales

    def delayed_apply(self):
        h = getattr(self, '_phase1_harness', None)
        if h is not None and hasattr(self, 'paper_desired'):
            h['delay_line'].append(self.paper_desired)
            delayed = h['delay_line'].popleft()
            desired = torch.clamp(delayed, h['desired_lower'], h['desired_upper'])
            slew_vec = h['slew_vec']
            rate = h['sent'] + torch.clamp(desired - h['sent'], -slew_vec, slew_vec)

            q_cur = self.env.simulator.dof_pos
            dq_cur = self.env.simulator.dof_vel
            tau_pd_desired = self._kp_scale * self.p_gains * (desired - q_cur) - self._kd_scale * self.d_gains * dq_cur

            if control_mode == 'onboard':
                kp_eff = self._kp_scale * self.p_gains
                kd_eff = self._kd_scale * self.d_gains
                center = q_cur + kd_eff * dq_cur / kp_eff
                margin = self.env.torque_limits / kp_eff
                lo_proj = center - margin
                hi_proj = center + margin
                proj_clamped = (rate < lo_proj) | (rate > hi_proj)
                # Review fix #1: final clamp uses hard_lower/hard_upper (limits +/- 0.025) without arm ref+/-0.20
                sent = torch.clamp(torch.clamp(rate, lo_proj, hi_proj), h['hard_lower'], h['hard_upper'])
            else:
                proj_clamped = torch.zeros_like(rate, dtype=torch.bool)
                sent = rate

            h['sent'].copy_(sent)
            self._actions_after_delay.copy_((sent - self.env.default_dof_pos) / self.action_scales)
            orig_apply(self)

            hook = h.get('substep_cb')
            if hook is not None:
                hook(desired, sent, self.torques, tau_pd_desired, proj_clamped)
            return
        orig_apply(self)

    JointPositionActionTerm.process_actions = delayed_process
    JointPositionActionTerm.apply_actions = delayed_apply


def install_termination_observer(env) -> tuple[dict[str, np.ndarray], list[tuple[str, bool]]]:
    """Wrap termination manager callables/instances read-only to capture exact reset reasons without changing outputs."""
    tm = env.termination_manager
    last_flags: dict[str, np.ndarray] = {}
    term_meta: list[tuple[str, bool]] = []

    for term_name, term_cfg in zip(tm._term_names, tm._term_cfgs):
        term_meta.append((str(term_name), bool(term_cfg.is_timeout)))
        if term_name in tm._term_instances:
            orig_inst = tm._term_instances[term_name]

            class _ObsInstance:
                def __init__(self, inner, name):
                    self._inner = inner
                    self._name = name

                def __call__(self, *a, **kw):
                    res = self._inner(*a, **kw)
                    last_flags[self._name] = res.detach().cpu().numpy().astype(bool).copy()
                    return res

                def reset(self, *a, **kw):
                    return self._inner.reset(*a, **kw)

                def __getattr__(self, attr):
                    return getattr(self._inner, attr)

            tm._term_instances[term_name] = _ObsInstance(orig_inst, term_name)
        elif term_name in tm._term_funcs:
            orig_fn = tm._term_funcs[term_name]

            def _make_obs(fn, name):
                def _obs(*a, **kw):
                    res = fn(*a, **kw)
                    last_flags[name] = res.detach().cpu().numpy().astype(bool).copy()
                    return res
                return _obs

            tm._term_funcs[term_name] = _make_obs(orig_fn, term_name)

    return last_flags, term_meta


def eval_worker(args: argparse.Namespace) -> dict:
    turn_mode, control_mode = CELL_SPEC[args.cell]
    install_wave2_terrains()
    install_phase1_action_harness(control_mode, args.uniform_arm_slew)
    patch_d455_depth_bank()
    from recording_sensors import DepthBank

    ckpt_ref = torch.load(TEACHER_REF, map_location='cpu', weights_only=True)
    n = int(args.num_envs)
    exact_levels = [int(x) for x in args.levels.split(',')] if args.levels else []
    if exact_levels:
        assert len(exact_levels) == n
        levels = exact_levels
        seen = {}
        cols = []
        for lv in exact_levels:
            cols.append(seen.get(lv, 0))
            seen[lv] = seen.get(lv, 0) + 1
        num_cols = max(seen.values())
    else:
        level_pool = [2, 4, 6, 8]
        levels, cols, num_cols = assign_exclusive_tiles(n, level_pool, args.seed)

    effective_terrain = args.terrain
    seconds = float(args.seconds)
    goal_dist = 2.5 if effective_terrain == 'stairs_up' else 3.0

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
    overrides = dict(num_rows=10, num_cols=num_cols, terrain_config={effective_terrain: 1.0})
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
    assert [sim.dof_names[i] for i in (3, 4, 5, 9, 10, 11)] == [
        'left_knee_joint', 'left_ankle_pitch_joint', 'left_ankle_roll_joint',
        'right_knee_joint', 'right_ankle_pitch_joint', 'right_ankle_roll_joint',
    ]
    term.p_gains[[4, 10]] = 45.0
    assert abs(float(env.dt) - 0.02) < 1e-6 and abs(float(env.sim_dt) - 0.002) < 1e-6
    assert np.allclose(npcopy(term._kp_scale), 1.0) and np.allclose(npcopy(term._kd_scale), 1.0)

    terrain = env.terrain_manager.get_state('locomotion_terrain')
    terrain._terrain_levels[:] = torch.tensor(levels)
    terrain._terrain_types[:] = torch.tensor(cols)
    terrain.refresh_env_origins()

    mesh = terrain.terrain.mesh
    mesh_h = hashlib.sha256()
    mesh_h.update(np.ascontiguousarray(mesh.vertices, dtype=np.float32).tobytes())
    mesh_h.update(np.ascontiguousarray(mesh.faces, dtype=np.int32).tobytes())
    terrain_mesh_sha256 = mesh_h.hexdigest()

    # Heightfield ground clearance using terrain.terrain._height_field_raw & _cfg, self-checked against env_origins[:, 2]
    t_obj = terrain.terrain
    t_cfg = getattr(t_obj, '_cfg', getattr(t_obj, 'cfg', None))
    hf_raw = getattr(t_obj, '_height_field_raw', getattr(t_obj, 'height_field_raw', None))
    hf_hscale = getattr(t_obj, '_horizontal_scale', getattr(t_cfg, 'horizontal_scale', None) if t_cfg is not None else None)
    hf_vscale = getattr(t_obj, '_vertical_scale', getattr(t_cfg, 'vertical_scale', None) if t_cfg is not None else None)
    hf_border = getattr(t_obj, '_border_size', getattr(t_cfg, 'border_size', 0.0) if t_cfg is not None else 0.0)
    hf_axis_mode = 'unavailable'
    has_hf = False
    hf_origin_max_err = None

    def _query_hf(wx: np.ndarray, wy: np.ndarray, swap: bool) -> np.ndarray:
        assert hf_raw is not None and hf_hscale is not None and hf_vscale is not None
        ix = np.clip(np.rint((wx + float(hf_border)) / float(hf_hscale)).astype(np.int64), 0, hf_raw.shape[0 if not swap else 1] - 1)
        iy = np.clip(np.rint((wy + float(hf_border)) / float(hf_hscale)).astype(np.int64), 0, hf_raw.shape[1 if not swap else 0] - 1)
        return (hf_raw[iy, ix] if swap else hf_raw[ix, iy]).astype(np.float64) * float(hf_vscale)

    if hf_raw is not None and hf_hscale is not None and hf_vscale is not None:
        origins_chk = npcopy(terrain.env_origins)
        err_xy = float(np.max(np.abs(_query_hf(origins_chk[:, 0], origins_chk[:, 1], False) - origins_chk[:, 2])))
        err_yx = float(np.max(np.abs(_query_hf(origins_chk[:, 0], origins_chk[:, 1], True) - origins_chk[:, 2])))
        if err_xy <= err_yx and err_xy < 0.02:
            has_hf = True
            hf_axis_mode = 'xy'
            hf_origin_max_err = round(err_xy, 5)
        elif err_yx < 0.02:
            has_hf = True
            hf_axis_mode = 'yx'
            hf_origin_max_err = round(err_yx, 5)
        else:
            hf_origin_max_err = round(min(err_xy, err_yx), 5)

    def query_ground_z_batch(wx: np.ndarray, wy: np.ndarray) -> np.ndarray | None:
        if not has_hf:
            return None
        return _query_hf(wx, wy, hf_axis_mode == 'yx')

    for eptr, actor in zip(sim.envs, sim.robot_handles):
        props = sim.gym.get_actor_rigid_shape_properties(eptr, actor)
        for prop in props:
            prop.friction = float(args.static)
        sim.gym.set_actor_rigid_shape_properties(eptr, actor, props)

    dt = float(env.dt)
    sim_dt = float(env.sim_dt)
    hz = round(1.0 / dt)
    assert hz == 50
    steps = round(seconds * hz)
    schedule, sched_meta = build_phase1_schedule(
        n, steps, hz, float(args.vx), turn_mode, float(args.turn_onset_s), float(args.yaw_sign)
    )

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

    last_term_flags, term_meta = install_termination_observer(env)

    camera = env.camera_manager.get_state('warp_depth')
    baseline_m = np.full(n, 0.095, dtype=np.float32)
    bank = DepthBank(n, args.seed + 19000, augment=True)
    online = OnlineSparsePointMaps(n, dt=1.0 / hz)
    student = PointMapStudentAdapter(
        args.checkpoint,
        online,
        count=n,
        device='cuda:0',
        cfg_mode='off',
        cfg_scale=1.0,
        det_z0=True,
        default_upper_reference=ref_upper,
        use_fusion=True,
        seed=args.seed + 11,
    )

    eskf_lib = load_eskf_lib()
    eskf_handle = eskf_lib.eskf_create(n, 0)
    imu_rng = np.random.default_rng(args.seed + 77777)
    a_sig, g_sig = 0.15, 0.01
    true_bias = np.array([0.04, -0.03, 0.05], dtype=np.float64)
    g_vec = np.array([0.0, 0.0, 9.80665], dtype=np.float64)
    prev_vel_w = np.zeros((n, 3), dtype=np.float64)
    last_fc4 = np.full((n, 4), 200.0, dtype=np.float32)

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
    sub_in_tick = [0]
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
        if phase[0] >= hz:
            phase[0] -= hz
            capture((tick[0] + 1) / float(hz))

    env.camera_manager.render_cameras = types.MethodType(render_manager, env.camera_manager)

    fk = URDFFK(URDF_PATH, sim.dof_names)
    contacts = Contacts(sim, fk)
    estimator = ContactVelocityEstimator(n)
    limits = npcopy(sim.hard_dof_pos_limits)
    torque_limits_np = npcopy(env.torque_limits)
    p_gains_np = npcopy(term.p_gains)
    d_gains_np = npcopy(term.d_gains)
    defaults = npcopy(env.default_dof_pos)
    if defaults.shape[0] == 1:
        defaults = np.repeat(defaults, n, axis=0)
    scales = npcopy(term.action_scales)
    last_target = np.repeat(stand[None], n, axis=0).astype(np.float32)

    delay_ticks = (5 * 4 + 1) // 2  # d4 -> 10 substeps (20 ms)
    hard_lower = torch.as_tensor(limits[:, 0] + 0.025, dtype=torch.float32, device=term.env.device)
    hard_upper = torch.as_tensor(limits[:, 1] - 0.025, dtype=torch.float32, device=term.env.device)
    desired_lower = hard_lower.clone()
    desired_upper = hard_upper.clone()
    ref_t = torch.as_tensor(ref_upper, dtype=torch.float32, device=term.env.device)
    desired_lower[15:] = torch.maximum(desired_lower[15:], ref_t - ARM_CLAMP_RAD)
    desired_upper[15:] = torch.minimum(desired_upper[15:], ref_t + ARM_CLAMP_RAD)
    slew_vec = torch.full((29,), RATE_LIMIT_RAD, dtype=torch.float32, device=term.env.device)
    if control_mode == 'onboard' and not args.uniform_arm_slew:
        slew_vec[15:] = ARM_SLEW_2MS_ONBOARD
    h_standing = torch.as_tensor(stand, dtype=torch.float32, device=term.env.device).expand(n, -1).clone()

    initial = npcopy(sim.robot_root_states)
    origins_np = npcopy(terrain.env_origins)
    x0, y0, z0 = initial[:, 0].copy(), initial[:, 1].copy(), initial[:, 2].copy()
    ox, oy = origins_np[:, 0].copy(), origins_np[:, 1].copy()

    live = np.ones(n, dtype=bool)
    goal_reached = np.zeros(n, dtype=bool)
    first_goal_time = np.full(n, -1.0, dtype=np.float64)
    first_oob_time = np.full(n, -1.0, dtype=np.float64)
    corridor_exit_time = np.full(n, -1.0, dtype=np.float64)
    termination_time = np.full(n, -1.0, dtype=np.float64)
    reset_reasons: list[list[str]] = [[] for _ in range(n)]
    timeout_reasons: list[list[str]] = [[] for _ in range(n)]

    maximum_excess = np.zeros(n)
    min_height = np.full(n, 1e6)
    max_lat_y = np.zeros(n)
    max_abs_roll_deg = np.zeros(n)
    max_abs_pitch_deg = np.zeros(n)
    first_roll15_time = np.full(n, -1.0, dtype=np.float64)
    first_roll15_in_tile = np.zeros(n, dtype=bool)
    last_dx = np.zeros(n)
    last_dz = np.zeros(n)
    last_yaw_deg = np.zeros(n)
    counts = np.zeros(n, int)
    in_tile_counts = np.zeros(n, int)
    se = np.zeros(n)
    post = {}

    pre_turn_step = round(1.50 * hz)
    pre_turn_ckpt = [None] * n

    # 500 Hz substep telemetry
    track_joints = [3, 4, 5, 9, 10, 11]  # 0:L_knee, 1:L_ankP, 2:L_ankR, 3:R_knee, 4:R_ankP, 5:R_ankR
    tau_peak = np.zeros((n, 6), dtype=np.float64)
    tau_proxy_peak = np.zeros((n, 6), dtype=np.float64)
    contig95_cur = np.zeros((n, 6), dtype=np.int32)
    contig95_max = np.zeros((n, 6), dtype=np.int32)
    in_tile_contig95_cur = np.zeros((n, 6), dtype=np.int32)
    in_tile_contig95_max = np.zeros((n, 6), dtype=np.int32)
    sat95_total = np.zeros((n, 6), dtype=np.int32)
    sat100_total = np.zeros((n, 6), dtype=np.int32)
    proj_clamp_cnt = np.zeros((n, 29), dtype=np.int32)
    diff_max_rad = np.zeros((n, 29), dtype=np.float64)
    diff_sq_sum = np.zeros((n, 29), dtype=np.float64)
    substeps_live = np.zeros(n, dtype=np.int32)
    substeps_in_tile = np.zeros(n, dtype=np.int32)

    # First >=95% torque >= 100ms (50 contiguous 2ms substeps) onset & contact snapshot
    cur_run_onset_sub = np.full((n, 6), -1, dtype=np.int32)
    cur_run_onset_contact = [['none'] * 6 for _ in range(n)]
    first_knee_ev = [None] * n
    first_ankle_ev = [None] * n

    # 50 Hz contact, clearance & ESKF odom telemetry
    est_pos_hist = np.zeros((steps, n, 3), dtype=np.float64)
    gt_pos_hist = np.zeros((steps, n, 3), dtype=np.float64)
    live_hist = np.zeros((steps, n), dtype=bool)
    contact_ticks = np.zeros((n, 2), dtype=np.int32)
    nocontact_both_ticks = np.zeros(n, dtype=np.int32)
    in_tile_contact_ticks = np.zeros((n, 2), dtype=np.int32)
    in_tile_nocontact_both_ticks = np.zeros(n, dtype=np.int32)
    swing_clear_min = np.full((n, 2), 1e6, dtype=np.float64)
    swing_samples = np.zeros((n, 2), dtype=np.int32)
    frozen_max_rej_ms = np.zeros(n, dtype=np.float64)

    def substep_cb(desired_t, sent_t, tau_app_t, tau_pd_t, proj_clamped_t):
        if not active[0]:
            return
        s_local = sub_in_tick[0]
        sub_in_tick[0] += 1
        if not live.any():
            return
        sub_global = tick[0] * 10 + s_local
        m = live
        m_tile = live & (first_oob_time < 0)
        substeps_live[m] += 1
        substeps_in_tile[m_tile] += 1

        tau_np = npcopy(tau_app_t)
        proxy_np = npcopy(tau_pd_t)
        diff_np = npcopy(sent_t - desired_t)
        pc_np = npcopy(proj_clamped_t)
        abs_diff = np.abs(diff_np)
        diff_max_rad[m] = np.maximum(diff_max_rad[m], abs_diff[m])
        diff_sq_sum[m] += (diff_np[m] ** 2)
        proj_clamp_cnt[m] += pc_np[m].astype(np.int32)

        fL_cur = np.maximum(last_fc4[:, 0], last_fc4[:, 1])
        fR_cur = np.maximum(last_fc4[:, 2], last_fc4[:, 3])

        for k_idx, j_id in enumerate(track_joints):
            lim = float(torque_limits_np[j_id])
            at_k = np.abs(tau_np[:, j_id])
            ap_k = np.abs(proxy_np[:, j_id])
            tau_peak[m, k_idx] = np.maximum(tau_peak[m, k_idx], at_k[m])
            tau_proxy_peak[m, k_idx] = np.maximum(tau_proxy_peak[m, k_idx], ap_k[m])
            hit95 = (at_k >= 0.95 * lim) & m
            hit100 = (at_k >= 0.999 * lim) & m
            sat95_total[hit95, k_idx] += 1
            sat100_total[hit100, k_idx] += 1

            prev_c = contig95_cur[:, k_idx].copy()
            contig95_cur[hit95, k_idx] += 1
            contig95_cur[~hit95 & m, k_idx] = 0
            contig95_max[m, k_idx] = np.maximum(contig95_max[m, k_idx], contig95_cur[m, k_idx])

            hit95_tile = hit95 & m_tile
            in_tile_contig95_cur[hit95_tile, k_idx] += 1
            in_tile_contig95_cur[~hit95_tile & m_tile, k_idx] = 0
            in_tile_contig95_max[m_tile, k_idx] = np.maximum(in_tile_contig95_max[m_tile, k_idx], in_tile_contig95_cur[m_tile, k_idx])

            if k_idx in (0, 1, 3, 4):
                started = hit95 & (prev_c == 0)
                if started.any():
                    for eid in np.flatnonzero(started):
                        cur_run_onset_sub[eid, k_idx] = sub_global
                        cur_run_onset_contact[eid][k_idx] = contact_label(float(fL_cur[eid]), float(fR_cur[eid]))
                reached50 = hit95 & (contig95_cur[:, k_idx] == 50)
                if reached50.any():
                    is_knee = k_idx in (0, 3)
                    side_ch = 'L' if k_idx in (0, 1) else 'R'
                    target_list = first_knee_ev if is_knee else first_ankle_ev
                    for eid in np.flatnonzero(reached50):
                        onset_s = round(int(cur_run_onset_sub[eid, k_idx]) / 500.0, 3)
                        hit_s = round((sub_global + 1) / 500.0, 3)
                        c_hit = contact_label(float(fL_cur[eid]), float(fR_cur[eid]))
                        ev = target_list[eid]
                        if ev is None:
                            target_list[eid] = dict(
                                onset_s=onset_s,
                                hit_s=hit_s,
                                side=side_ch,
                                contact_onset=cur_run_onset_contact[eid][k_idx],
                                contact_hit=c_hit,
                                in_tile_at_onset=bool(first_oob_time[eid] < 0),
                            )
                        elif ev['hit_s'] == hit_s and side_ch not in ev['side']:
                            ev['side'] = 'LR'

    term._phase1_harness = dict(
        hard_lower=hard_lower,
        hard_upper=hard_upper,
        desired_lower=desired_lower,
        desired_upper=desired_upper,
        slew_vec=slew_vec,
        sent=h_standing.clone(),
        delay_line=deque([h_standing.clone()] * delay_ticks),
        substep_cb=substep_cb,
    )
    first_response = [None]

    original_physics = sim.simulate_at_each_physics_step

    def physics(this):
        original_physics()
        if active[0] and live.any():
            q = npcopy(this.dof_pos)
            excess = np.maximum(limits[:, 0] - q, q - limits[:, 1]).clip(0).max(1)
            maximum_excess[live] = np.maximum(maximum_excess[live], excess[live])
            this.gym.refresh_actor_root_state_tensor(this.sim)
            rs = npcopy(this.robot_root_states)
            q_xyzw = rs[:, 3:7].astype(np.float64)
            R_wb = quaternion_matrix(q_xyzw).astype(np.float64)

            roll_deg = np.degrees(np.arctan2(R_wb[:, 2, 1], R_wb[:, 2, 2]))
            hit_r15 = live & (first_roll15_time < 0) & (np.abs(roll_deg) >= 15.0)
            if hit_r15.any():
                s_idx = max(0, sub_in_tick[0] - 1)
                t_sub = round((tick[0] * 10 + s_idx + 1) / 500.0, 3)
                first_roll15_time[hit_r15] = t_sub
                first_roll15_in_tile[hit_r15] = (first_oob_time[hit_r15] < 0)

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
        t_cur = (tick[0] + 1) / float(hz)
        rx, ry, rz = post['root'][:, 0], post['root'][:, 1], post['root'][:, 2]
        progress = rx - x0
        lateral = ry - y0
        tile_dx = np.abs(rx - ox)
        tile_dy = np.abs(ry - oy)
        oob_mask = (tile_dx >= 4.0) | (tile_dy >= 4.0)
        corr_mask = oob_mask | (np.abs(lateral) > 3.5)

        newly_goal = live & (~goal_reached) & (progress >= goal_dist) & (np.abs(lateral) <= 3.5)
        goal_reached[newly_goal] = True
        first_goal_time[newly_goal] = t_cur

        newly_oob = live & (first_oob_time < 0) & oob_mask
        first_oob_time[newly_oob] = t_cur

        newly_corr = live & (corridor_exit_time < 0) & corr_mask
        corridor_exit_time[newly_corr] = t_cur

        R = quaternion_matrix(post['root'][:, 3:7])
        roll = np.degrees(np.arctan2(R[:, 2, 1], R[:, 2, 2]))
        pitch = np.degrees(np.arcsin(np.clip(-R[:, 2, 0], -1.0, 1.0)))
        yaw = np.degrees(np.arctan2(R[:, 1, 0], R[:, 0, 0]))
        vel = rotate(R.swapaxes(-1, -2), post['root'][:, 7:10])

        counts[live] += 1
        se[live] += (vel[live, 0] - schedule[min(tick[0], steps - 1), live, 0]) ** 2
        min_height[live] = np.minimum(min_height[live], post['height'][live])
        max_lat_y[live] = np.maximum(max_lat_y[live], np.abs(lateral[live]))
        max_abs_roll_deg[live] = np.maximum(max_abs_roll_deg[live], np.abs(roll[live]))
        max_abs_pitch_deg[live] = np.maximum(max_abs_pitch_deg[live], np.abs(pitch[live]))
        last_dx[live] = progress[live]
        last_dz[live] = rz[live] - z0[live]
        last_yaw_deg[live] = yaw[live]

        newly_dead = live & post['bad']
        if newly_dead.any():
            termination_time[newly_dead] = t_cur
            for eid in np.flatnonzero(newly_dead):
                mr = ctypes.c_double(0.0); at = ctypes.c_int(0); anc = ctypes.c_int(0); esw = ctypes.c_int(0)
                eskf_lib.eskf_get_stats(eskf_handle, int(eid), ctypes.byref(mr), ctypes.byref(at), ctypes.byref(anc), ctypes.byref(esw))
                frozen_max_rej_ms[eid] = float(mr.value)
                reset_reasons[eid] = [tname for tname, is_to in term_meta if (not is_to) and last_term_flags.get(tname, np.zeros(n, bool))[eid]]
                timeout_reasons[eid] = [tname for tname, is_to in term_meta if is_to and last_term_flags.get(tname, np.zeros(n, bool))[eid]]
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
                sub_in_tick[0] = 0
                when = step / float(hz)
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

                if step == pre_turn_step:
                    for eid in range(n):
                        h_pt = hashlib.sha256()
                        h_pt.update(q[eid].astype(np.float32).tobytes())
                        h_pt.update(dq[eid].astype(np.float32).tobytes())
                        h_pt.update(root[eid, :7].astype(np.float32).tobytes())
                        pre_turn_ckpt[eid] = dict(
                            live=bool(live[eid]),
                            dx=round(float(root[eid, 0] - x0[eid]), 5),
                            dy=round(float(root[eid, 1] - y0[eid]), 5),
                            dz=round(float(root[eid, 2] - z0[eid]), 5),
                            yaw_deg=round(math.degrees(math.atan2(R[eid, 1, 0], R[eid, 0, 0])), 4),
                            sha256=h_pt.hexdigest()[:16],
                        )

                fL = np.maximum(last_fc4[:, 0], last_fc4[:, 1])
                fR = np.maximum(last_fc4[:, 2], last_fc4[:, 3])
                for eid in np.flatnonzero(live):
                    cL = fL[eid] >= 10.0
                    cR = fR[eid] >= 10.0
                    if cL: contact_ticks[eid, 0] += 1
                    if cR: contact_ticks[eid, 1] += 1
                    if not cL and not cR: nocontact_both_ticks[eid] += 1
                    if first_oob_time[eid] < 0:
                        in_tile_counts[eid] += 1
                        if cL: in_tile_contact_ticks[eid, 0] += 1
                        if cR: in_tile_contact_ticks[eid, 1] += 1
                        if not cL and not cR: in_tile_nocontact_both_ticks[eid] += 1

                if has_hf:
                    for side_i in (0, 1):
                        sole_w = root[:, :3] + np.einsum('nij,nj->ni', R, footpos[:, side_i])
                        gz = query_ground_z_batch(sole_w[:, 0], sole_w[:, 1])
                        clr = sole_w[:, 2] - gz
                        f_side = fL if side_i == 0 else fR
                        swing_m = live & (f_side < 10.0) & (step >= 10)
                        swing_clear_min[swing_m, side_i] = np.minimum(swing_clear_min[swing_m, side_i], clr[swing_m])
                        swing_samples[swing_m, side_i] += 1

                for eid in range(n):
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
                    live_hist[step, eid] = bool(live[eid])

                cmd5 = schedule[step]
                cmd_in = cmd5[:, :3].copy()
                if first_response[0] is None or ((step - first_response[0]) / float(hz)) <= 0.4:
                    cmd_in[:] = 0.0
                st_raw = student.step(state114, np.zeros(n, dtype=bool), bank, when, defaults, scales, cmd_in, upper_reference=np.tile(ref_upper, (n, 1))).numpy()
                if student.ready and first_response[0] is None:
                    first_response[0] = step
                alpha = min(1.0, ((step - first_response[0]) / float(hz)) / 0.4) if first_response[0] is not None else 0.0
                raw = defaults + np.clip(st_raw, -100, 100) * scales
                target = stand[None, :] + alpha * (raw - stand[None, :])
                target[:, 15:] = np.clip(target[:, 15:], ref_upper[None, :] - ARM_CLAMP_RAD, ref_upper[None, :] + ARM_CLAMP_RAD)
                target = np.clip(target, limits[:, 0] + 0.025, limits[:, 1] - 0.025)
                raw_exec = np.clip((target - defaults) / scales, -100, 100).astype(np.float32)
                env.step({'actions': torch.as_tensor(raw_exec, dtype=torch.float32)})
                last_target = target.astype(np.float32).copy()

                if not live.any():
                    break

        for eid in np.flatnonzero(live):
            mr = ctypes.c_double(0.0); at = ctypes.c_int(0); anc = ctypes.c_int(0); esw = ctypes.c_int(0)
            eskf_lib.eskf_get_stats(eskf_handle, int(eid), ctypes.byref(mr), ctypes.byref(at), ctypes.byref(anc), ctypes.byref(esw))
            frozen_max_rej_ms[eid] = float(mr.value)

        rows = []
        all_xy_err, all_z_err = [], []
        for eid in range(n):
            survived = bool(live[eid] and counts[eid] == steps)
            passed = bool(survived and goal_reached[eid] and min_height[eid] >= 0.35 and maximum_excess[eid] <= math.radians(10.0))
            fell = bool(not survived)
            oob_t = float(first_oob_time[eid]) if first_oob_time[eid] >= 0 else None
            corr_t = float(corridor_exit_time[eid]) if corridor_exit_time[eid] >= 0 else None
            term_t = float(termination_time[eid]) if termination_time[eid] >= 0 else None
            goal_t = float(first_goal_time[eid]) if first_goal_time[eid] >= 0 else None
            fell_after_tile_exit = bool(fell and oob_t is not None and (term_t is None or oob_t <= term_t))
            fell_in_tile = bool(fell and not fell_after_tile_exit)

            if passed:
                status = 'pass'
            elif fell_in_tile:
                status = 'fell_in_tile'
            elif fell_after_tile_exit:
                status = 'fell_after_tile_exit'
            elif survived and maximum_excess[eid] > math.radians(10.0):
                status = 'limit_fail'
            elif survived and corr_t is not None:
                status = 'corridor_exit_short'
            else:
                status = 'timeout_short'

            valid_idx = np.where(live_hist[:, eid])[0]
            last_v = int(valid_idx[-1]) if len(valid_idx) else 0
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

            sub_n = max(1, int(substeps_live[eid]))
            leg_diff_max = float(diff_max_rad[eid, :12].max())
            leg_diff_rms = float(math.sqrt(diff_sq_sum[eid, :12].sum() / (sub_n * 12)))
            live_steps_e = max(1, len(valid_idx))
            kev = first_knee_ev[eid]
            aev = first_ankle_ev[eid]

            rows.append(dict(
                env=eid,
                level=int(levels[eid]),
                col=int(cols[eid]),
                origin_xyz=[round(float(ox[eid]), 4), round(float(oy[eid]), 4), round(float(terrain.env_origins[eid, 2].item()), 4)],
                spawn_xyz=[round(float(x0[eid]), 4), round(float(y0[eid]), 4), round(float(z0[eid]), 4)],
                pre_turn_1_5s=pre_turn_ckpt[eid],
                passed=int(passed),
                survived=int(survived),
                status=status,
                reset_reasons=reset_reasons[eid],
                timeout_reasons=timeout_reasons[eid],
                fell=int(fell),
                fell_in_tile=int(fell_in_tile),
                fell_after_tile_exit=int(fell_after_tile_exit),
                goal_reached=int(goal_reached[eid]),
                first_goal_time_s=round(goal_t, 3) if goal_t is not None else None,
                first_oob_time_s=round(oob_t, 3) if oob_t is not None else None,
                corridor_exit_time_s=round(corr_t, 3) if corr_t is not None else None,
                termination_time_s=round(term_t, 3) if term_t is not None else None,
                first_roll15_time_s=round(float(first_roll15_time[eid]), 3) if first_roll15_time[eid] >= 0 else None,
                first_roll15_in_tile=bool(first_roll15_in_tile[eid]) if first_roll15_time[eid] >= 0 else None,
                first_knee_95_100ms=kev,
                first_ankle_p_95_100ms=aev,
                dx_m=round(float(last_dx[eid]), 3),
                dz_m=round(float(last_dz[eid]), 3),
                max_lateral_y_m=round(float(max_lat_y[eid]), 3),
                final_yaw_deg=round(float(last_yaw_deg[eid]), 2),
                max_abs_roll_deg=round(float(max_abs_roll_deg[eid]), 2),
                max_abs_pitch_deg=round(float(max_abs_pitch_deg[eid]), 2),
                min_height_m=round(float(min_height[eid]), 3),
                excess_deg=round(math.degrees(float(maximum_excess[eid])), 2),
                substeps_live=int(substeps_live[eid]),
                substeps_in_tile=int(substeps_in_tile[eid]),
                live_ticks=int(counts[eid]),
                in_tile_live_ticks=int(in_tile_counts[eid]),
                knee_L_peak_Nm=round(float(tau_peak[eid, 0]), 2),
                knee_R_peak_Nm=round(float(tau_peak[eid, 3]), 2),
                knee_L_95_contig_ms=int(contig95_max[eid, 0] * 2),
                knee_R_95_contig_ms=int(contig95_max[eid, 3] * 2),
                knee_max_contig_95_ms=int(max(contig95_max[eid, 0], contig95_max[eid, 3]) * 2),
                in_tile_knee_L_95_contig_ms=int(in_tile_contig95_max[eid, 0] * 2),
                in_tile_knee_R_95_contig_ms=int(in_tile_contig95_max[eid, 3] * 2),
                in_tile_knee_max_contig_95_ms=int(max(in_tile_contig95_max[eid, 0], in_tile_contig95_max[eid, 3]) * 2),
                knee_sat100_ms=int((sat100_total[eid, 0] + sat100_total[eid, 3]) * 2),
                knee_proxy_peak_Nm=round(float(max(tau_proxy_peak[eid, 0], tau_proxy_peak[eid, 3])), 2),
                ankle_p_L_peak_Nm=round(float(tau_peak[eid, 1]), 2),
                ankle_p_R_peak_Nm=round(float(tau_peak[eid, 4]), 2),
                ankle_p_L_95_contig_ms=int(contig95_max[eid, 1] * 2),
                ankle_p_R_95_contig_ms=int(contig95_max[eid, 4] * 2),
                ankle_p_max_contig_95_ms=int(max(contig95_max[eid, 1], contig95_max[eid, 4]) * 2),
                in_tile_ankle_p_L_95_contig_ms=int(in_tile_contig95_max[eid, 1] * 2),
                in_tile_ankle_p_R_95_contig_ms=int(in_tile_contig95_max[eid, 4] * 2),
                in_tile_ankle_p_max_contig_95_ms=int(max(in_tile_contig95_max[eid, 1], in_tile_contig95_max[eid, 4]) * 2),
                ankle_p_sat100_ms=int((sat100_total[eid, 1] + sat100_total[eid, 4]) * 2),
                ankle_p_proxy_peak_Nm=round(float(max(tau_proxy_peak[eid, 1], tau_proxy_peak[eid, 4])), 2),
                center_clamp_substeps_legs=int(proj_clamp_cnt[eid, :12].sum()),
                center_clamp_substeps_knee=int(proj_clamp_cnt[eid, 3] + proj_clamp_cnt[eid, 9]),
                center_clamp_substeps_ankle_p=int(proj_clamp_cnt[eid, 4] + proj_clamp_cnt[eid, 10]),
                lowcmd_minus_desired_legs_max_rad=round(leg_diff_max, 4),
                lowcmd_minus_desired_legs_rms_rad=round(leg_diff_rms, 5),
                lowcmd_minus_desired_knee_max_rad=round(float(max(diff_max_rad[eid, 3], diff_max_rad[eid, 9])), 4),
                lowcmd_minus_desired_ankle_p_max_rad=round(float(max(diff_max_rad[eid, 4], diff_max_rad[eid, 10])), 4),
                contact_L_ticks=int(contact_ticks[eid, 0]),
                contact_R_ticks=int(contact_ticks[eid, 1]),
                both_nocontact_ticks=int(nocontact_both_ticks[eid]),
                in_tile_contact_L_ticks=int(in_tile_contact_ticks[eid, 0]),
                in_tile_contact_R_ticks=int(in_tile_contact_ticks[eid, 1]),
                in_tile_both_nocontact_ticks=int(in_tile_nocontact_both_ticks[eid]),
                contact_L_pct=round(100.0 * contact_ticks[eid, 0] / live_steps_e, 1),
                contact_R_pct=round(100.0 * contact_ticks[eid, 1] / live_steps_e, 1),
                both_nocontact_pct=round(100.0 * nocontact_both_ticks[eid] / live_steps_e, 1),
                min_swing_clearance_m=round(float(min(swing_clear_min[eid])), 4) if (has_hf and swing_samples[eid].sum() > 0) else None,
                xy_rmse_cm=round(xy_rmse_e, 2),
                z_rmse_cm=round(z_rmse_e, 2),
                xy_max_cm=round(xy_max_e, 2),
                z_max_cm=round(z_max_e, 2),
                max_rej_ms=round(float(frozen_max_rej_ms[eid]), 1),
            ))

        status_counts = {}
        for r in rows:
            status_counts[r['status']] = status_counts.get(r['status'], 0) + 1

        out = dict(
            phase='phase1_2x2_v2',
            synthetic_turn_stress_test=bool(turn_mode == 'turn_zoh'),
            cell=args.cell,
            turn_mode=turn_mode,
            control_mode=control_mode,
            uniform_arm_slew=bool(args.uniform_arm_slew),
            terrain=args.terrain,
            seed=args.seed,
            vx=float(args.vx),
            turn_onset_s=float(args.turn_onset_s),
            yaw_sign=float(args.yaw_sign),
            seconds=seconds,
            goal_dist=goal_dist,
            substep_dt_s=sim_dt,
            schedule_meta=sched_meta,
            note_sim_vs_hw=(
                "onboard runs at 500Hz (2ms) matching sim_dt with legs/waist slew=0.030 (0.015*2) "
                "and arms slew=0.014 (0.007*2), center=q+kd*dq/kp +/- eff/kp, desired_ written to last_target, "
                "and final onboard clamp uses hard+/-0.025 without arm ref+/-0.20"
            ),
            terrain_mesh_sha256=terrain_mesh_sha256,
            clearance_source=f'_height_field_raw:{hf_axis_mode}' if has_hf else 'unavailable',
            hf_origin_max_err_m=hf_origin_max_err,
            termination_terms=[name for name, _ in term_meta],
            p_gains_legs=p_gains_np[:12].tolist(),
            d_gains_legs=d_gains_np[:12].tolist(),
            torque_limits_legs=torque_limits_np[:12].tolist(),
            episodes=n,
            passed=sum(r['passed'] for r in rows),
            survived=sum(r['survived'] for r in rows),
            fell=sum(r['fell'] for r in rows),
            fell_in_tile=sum(r['fell_in_tile'] for r in rows),
            fell_after_tile_exit=sum(r['fell_after_tile_exit'] for r in rows),
            status_counts=status_counts,
            median_dx_m=round(float(np.median([r['dx_m'] for r in rows])), 3),
            max_abs_roll_deg=round(float(max(r['max_abs_roll_deg'] for r in rows)), 2),
            knee_max_contig_95_ms=max(r['knee_max_contig_95_ms'] for r in rows),
            ankle_p_max_contig_95_ms=max(r['ankle_p_max_contig_95_ms'] for r in rows),
            in_tile_knee_max_contig_95_ms=max(r['in_tile_knee_max_contig_95_ms'] for r in rows),
            in_tile_ankle_p_max_contig_95_ms=max(r['in_tile_ankle_p_max_contig_95_ms'] for r in rows),
            odom_xy_rmse_cm=round(float(np.sqrt(np.mean(np.square(all_xy_err)))) if all_xy_err else 0.0, 2),
            odom_z_rmse_cm=round(float(np.sqrt(np.mean(np.square(all_z_err)))) if all_z_err else 0.0, 2),
            rows=rows,
        )
        return out
    finally:
        if eskf_handle is not None:
            eskf_lib.eskf_destroy(eskf_handle)
        sim.gym.destroy_sim(sim.sim)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument('--checkpoint', type=Path, default=Path('/data/g1_stairs_work/multiskill_20261206/dp_final_r5_distill/student_final.pt'))
    ap.add_argument('--output', type=Path, required=True)
    ap.add_argument('--terrain', required=True, choices=('stairs_up', 'stairs_down'))
    ap.add_argument('--cell', required=True, choices=('A', 'B', 'C', 'D'))
    ap.add_argument('--num-envs', type=int, default=8)
    ap.add_argument('--levels', default='')
    ap.add_argument('--vx', type=float, default=0.55)
    ap.add_argument('--turn-onset-s', type=float, default=2.0)
    ap.add_argument('--yaw-sign', type=float, default=1.0)
    ap.add_argument('--seconds', type=float, default=14.0)
    ap.add_argument('--static', type=float, default=1.2)
    ap.add_argument('--dynamic', type=float, default=1.0)
    ap.add_argument('--seed', type=int, default=20261206)
    ap.add_argument('--uniform-arm-slew', action='store_true')
    args = ap.parse_args()

    args.output.mkdir(parents=True, exist_ok=True)
    res = eval_worker(args)
    (args.output / 'result.json').write_text(json.dumps(res, indent=2) + '\n')
    print(json.dumps({k: v for k, v in res.items() if k != 'rows'}), flush=True)


if __name__ == '__main__':
    main()
