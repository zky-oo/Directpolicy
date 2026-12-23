"""Stage B: Sim2Real-Hardened All-Terrain Windowed Teacher-Recovery DAgger collector (R6).

Reuses accepted teachers & frozen R5 student strictly read-only. Adds:
  - Delay 20..30 ms (k_substeps in {4,5,6} at sim_dt=0.005s), matching real inf+ctrl latency
  - Mild R5 PD DR (default kp 0.95..1.04, kd 0.95..1.06)
  - Teacher-matched mass/CoM/friction DR: link_mass U(0.9,1.2), pelvis U(-1,3)kg, torso CoM xyz, friction U(0.4,1.1)
  - PredActor-style external horizontal push impulses (default 0.30 m/s; 0.18 m/s on stepping stones)
  - Anti-lock teacher recovery trigger (base_h<0.56, tilt>13 deg, or single-foot lead>0.22m for >=0.8s)
  - 100% HDF5 schema compatible with dagger_io.validate_dagger_episode & MultiSkillPointMapDataset.
"""
from __future__ import annotations

import argparse
from collections import deque
from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
import hashlib
import json
import math
from pathlib import Path
import shutil
import sys
import time
import types

for _p in (
    '/data/g1_stairs_work/multiskill_20261206/scripts',
    '/data/g1_stairs_work/g1_waist_d455_20261201',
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
from recording_math import URDFFK, ContactVelocityEstimator, quaternion_matrix, rotate, rotation_6d
from recording_sensors import Contacts, DEPTH_REASON_NAMES
import recording_io
from dagger_io import validate_dagger_episode
from collect_multiskill_depth import assign_exclusive_tiles, build_obstacle_schedule, npcopy
from pointmap_student_runtime import OnlineSparsePointMaps, PointMapStudentAdapter

REPO = Path('/data/g1_stairs_work/ref_runtime')
REF_POSE_JSON = Path('/data/g1_stairs_work/g1_reference_continuity_20261121/reference_pose.json')
ACCEPTED_DIR = Path('/data/g1_stairs_work/multiskill_20261206/teachers/accepted')
URDF_PATH = REPO / 'thirdparty/holosoma/src/holosoma/holosoma/data/robots/g1/g1_29dof_rev_1_0.urdf'
MAPPING_PATH = REPO / 'teacher_screening/body_joint_mapping.json'

TERRAIN_CHOICES = ('stairs_up', 'stairs_down', 'slopes', 'stepping_stones_columns', 'gap', 'low_platforms', 'low_platforms_single')


def install_r6_delay_dr(k_substeps: int) -> None:
    """Install 5ms-substep delay supporting k in {4,5,6,7,8} (20..40 ms) without touching collect_multiskill_depth.py."""
    k = int(k_substeps)
    if k not in (4, 5, 6, 7, 8):
        raise ValueError(f'r6 delay_substeps must be in {{4,5,6,7,8}}, got {k}')
    from holosoma.managers.action.terms.joint_control import JointPositionActionTerm

    orig_process = getattr(JointPositionActionTerm, '_orig_process_actions', JointPositionActionTerm.process_actions)
    orig_apply = getattr(JointPositionActionTerm, '_orig_apply_actions', JointPositionActionTerm.apply_actions)
    JointPositionActionTerm._orig_process_actions = orig_process
    JointPositionActionTerm._orig_apply_actions = orig_apply

    def delayed_process(self, actions):
        orig_process(self, actions)
        self._substep_target = self._actions_after_delay.clone()
        if not hasattr(self, '_substep_delay_line'):
            self._substep_delay_line = deque([self._substep_target] * k)
            self.delayed_target_substep = self.dof_pos_substep.clone()

    def delayed_apply(self):
        if hasattr(self, '_substep_delay_line'):
            self._substep_delay_line.append(self._substep_target)
            self._actions_after_delay.copy_(self._substep_delay_line.popleft())
            self.delayed_target_substep[:, self._substep_idx] = (
                self.env.default_dof_pos + self._actions_after_delay * self.action_scales
            )
        orig_apply(self)

    JointPositionActionTerm.process_actions = delayed_process
    JointPositionActionTerm.apply_actions = delayed_apply


def apply_teacher_mass_com_dr(
    sim, link_scales: np.ndarray, pelvis_added_masses: np.ndarray, com_xyz: np.ndarray
) -> None:
    from isaacgym import gymapi

    pelvis_idx = sim._body_list.index('pelvis')
    torso_idx = sim._body_list.index('torso_link')

    def _scale_inertia(body, ratio: float) -> None:
        mat = gymapi.Mat33()
        mat.x = gymapi.Vec3(float(body.inertia.x.x) * ratio, float(body.inertia.x.y) * ratio, float(body.inertia.x.z) * ratio)
        mat.y = gymapi.Vec3(float(body.inertia.y.x) * ratio, float(body.inertia.y.y) * ratio, float(body.inertia.y.z) * ratio)
        mat.z = gymapi.Vec3(float(body.inertia.z.x) * ratio, float(body.inertia.z.y) * ratio, float(body.inertia.z.z) * ratio)
        body.inertia = mat

    for eptr, actor, lscale, dm, dcom in zip(sim.envs, sim.robot_handles, link_scales, pelvis_added_masses, com_xyz):
        props = sim.gym.get_actor_rigid_body_properties(eptr, actor)
        ls = float(lscale)
        for body in props:
            body.mass *= ls
            _scale_inertia(body, ls)
        pbody = props[pelvis_idx]
        m_old = float(pbody.mass)
        m_new = max(0.5, m_old + float(dm))
        ratio = m_new / m_old
        pbody.mass = m_new
        _scale_inertia(pbody, ratio)
        tbody = props[torso_idx]
        c = tbody.com
        tbody.com = gymapi.Vec3(float(c.x) + float(dcom[0]), float(c.y) + float(dcom[1]), float(c.z) + float(dcom[2]))
        sim.gym.set_actor_rigid_body_properties(eptr, actor, props, recomputeInertia=False)

def build_r6b_stairs_schedule(
    n: int, steps: int, dt: float, vx_choices: list[float], seed: int, stand_lead_s: float = 0.3
) -> tuple[np.ndarray, list[str], list[float]]:
    rng = np.random.default_rng(seed + 2026)
    sched = np.zeros((steps, n, 5), dtype=np.float32)
    profiles: list[str] = []
    target_vxs: list[float] = []
    lead = max(0, round(stand_lead_s / dt))
    ramp = max(2, round(0.20 / dt))
    turn_vxs = [0.30, 0.40, 0.45]
    for eid in range(n):
        mod = eid % 3
        v_idx = (eid // 3) % 3
        if mod == 0:
            prof = 'straight'
            vx = float(vx_choices[v_idx % len(vx_choices)])
            sched[lead:, eid, 0] = vx
            r_end = min(steps, lead + ramp)
            sched[lead:r_end, eid, 0] = vx * np.linspace(0.2, 1.0, max(1, r_end - lead))
        elif mod == 1:
            prof = 'stop_go'
            vx = float(vx_choices[v_idx % len(vx_choices)])
            walk1 = round(float(rng.uniform(3.5, 4.5)) / dt)
            stop_dur = round(float(rng.uniform(1.2, 1.6)) / dt)
            s_stop = min(steps, lead + walk1)
            s_res = min(steps, s_stop + stop_dur)
            sched[lead:s_stop, eid, 0] = vx
            r_end1 = min(s_stop, lead + ramp)
            sched[lead:r_end1, eid, 0] = vx * np.linspace(0.2, 1.0, max(1, r_end1 - lead))
            if s_res < steps:
                sched[s_res:, eid, 0] = vx
                r_end2 = min(steps, s_res + ramp)
                sched[s_res:r_end2, eid, 0] = vx * np.linspace(0.2, 1.0, max(1, r_end2 - s_res))
        else:
            prof = 'gentle_turn'
            vx = float(turn_vxs[v_idx % len(turn_vxs)])
            sched[lead:, eid, 0] = vx
            r_end = min(steps, lead + ramp)
            sched[lead:r_end, eid, 0] = vx * np.linspace(0.2, 1.0, max(1, r_end - lead))
            sign0 = 1.0 if ((eid // 3) % 2 == 0) else -1.0
            t1 = lead + round(float(rng.uniform(2.0, 2.8)) / dt)
            d1 = round(float(rng.uniform(1.8, 2.4)) / dt)
            t2 = min(steps, t1 + d1 + round(float(rng.uniform(1.2, 1.8)) / dt))
            d2 = round(float(rng.uniform(1.8, 2.4)) / dt)
            y1 = sign0 * float(rng.uniform(0.15, 0.28))
            y2 = -sign0 * float(rng.uniform(0.15, 0.28))
            if t1 < steps:
                sched[t1:min(steps, t1 + d1), eid, 2] = y1
            if t2 < steps:
                sched[t2:min(steps, t2 + d2), eid, 2] = y2
        # channel 3 is STAND flag: 0.0 = walking, 1.0 = standing (matches collect_multiskill_depth.py:726-727)
        active_cmd = (np.abs(sched[:, eid, 0]) > 1e-3) | (np.abs(sched[:, eid, 1]) > 1e-3) | (np.abs(sched[:, eid, 2]) > 1e-3)
        sched[:, eid, 3] = (~active_cmd).astype(np.float32)
        assert np.all(sched[:, eid, 3][active_cmd] == 0.0), f'env {eid}: stand must be 0 when walking'
        assert np.all(sched[:, eid, 3][~active_cmd] == 1.0), f'env {eid}: stand must be 1 when standing'
        profiles.append(prof)
        target_vxs.append(vx)
    return sched, profiles, target_vxs



def main() -> None:
    recording_io.validate_episode = validate_dagger_episode
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--terrain', choices=TERRAIN_CHOICES, required=True)
    ap.add_argument('--student-ckpt', type=Path, required=True)
    ap.add_argument('--teacher-ckpt', type=Path)
    ap.add_argument('--output', type=Path, required=True)
    ap.add_argument('--seed', type=int, required=True)
    ap.add_argument('--split', choices=('train', 'val'), default='train')
    ap.add_argument('--num-envs', type=int, default=32)
    ap.add_argument('--levels', default='')
    ap.add_argument('--seconds', type=float, default=14.0)
    ap.add_argument('--delay-substeps', type=int, choices=(4, 5, 6), default=5)
    ap.add_argument('--static-range', default='0.40,1.10')
    ap.add_argument('--dynamic', type=float, default=0.80)
    ap.add_argument('--kp-range', default='0.95,1.04')
    ap.add_argument('--kd-range', default='0.95,1.06')
    ap.add_argument('--link-mass-range', default='0.90,1.20')
    ap.add_argument('--pelvis-mass-range', default='-1.0,3.0')
    ap.add_argument('--com-xyz-range', default='0.025,0.05,0.05')
    ap.add_argument('--push-vel', type=float, default=0.30)
    ap.add_argument('--push-interval', default='3.0,5.0')
    ap.add_argument('--cfg-mode', choices=('cfg_step2', 'off'), default='off')
    ap.add_argument('--cfg-scale', type=float, default=1.0)
    ap.add_argument('--min-student-frac', type=float, default=0.03)
    args = ap.parse_args()

    if shutil.disk_usage('/data/g1_stairs_work').free < 10.0 * 2**30:
        raise RuntimeError('Disk reserve violation')
    if args.output.exists() and any(args.output.iterdir()):
        raise FileExistsError(args.output)
    args.output.mkdir(parents=True, exist_ok=True)
    started = time.time()

    t_key = 'low_platforms' if args.terrain in ('low_platforms', 'low_platforms_single') else args.terrain
    teacher_path = (args.teacher_ckpt or (ACCEPTED_DIR / f'{t_key}.pt')).resolve()

    install_wave2_terrains()
    install_r6_delay_dr(args.delay_substeps)
    patch_d455_depth_bank()
    from recording_sensors import DepthBank

    ckpt = torch.load(teacher_path, map_location='cpu', weights_only=True)
    n = int(args.num_envs)
    if args.levels:
        level_pool = sorted({int(x) for x in args.levels.split(',')})
    elif args.terrain == 'stepping_stones_columns':
        level_pool = [1, 2, 3, 4, 5, 6]
    elif args.terrain in ('gap', 'low_platforms', 'low_platforms_single'):
        level_pool = [2, 3, 4, 5, 6, 7, 8, 9]
    else:
        level_pool = [2, 3, 4, 5, 6, 7, 8]
    levels, cols, num_cols = assign_exclusive_tiles(n, level_pool, args.seed)
    vx_choices = [0.40, 0.50, 0.60] if args.terrain in ('gap', 'low_platforms', 'low_platforms_single') else [0.35, 0.45, 0.55]

    fr_lo, fr_hi = [float(x) for x in args.static_range.split(',')]
    ns = argparse.Namespace(repo=REPO, terrain=args.terrain, num_envs=n, seed=args.seed, seconds=args.seconds, vx=vx_choices[0], friction_static=0.5 * (fr_lo + fr_hi), friction_dynamic=args.dynamic)
    cfg = core.add_clean_camera(core.configure(ckpt, ns))
    tt = cfg.terrain.terrain_term
    overrides = dict(num_rows=10, num_cols=num_cols, terrain_config={args.terrain: 1.0})
    if args.terrain == 'gap':
        overrides.update(gap_size_max=0.60, gap_depth_range=[0.4, 1.0], raw_base_height_terrain_mask=['gap'])
    elif args.terrain in ('low_platforms', 'low_platforms_single'):
        overrides.update(spacing_size=1.0, raw_base_height_terrain_mask=[])
        overrides['spawn'] = replace(tt.spawn, xy_offset_range=0.20, xy_offset_terrain_mask=[])
    elif args.terrain == 'stepping_stones_columns':
        overrides['spawn'] = replace(tt.spawn, xy_offset_range=0.05, xy_offset_terrain_mask=[])
    new_tt = replace(tt, **overrides)

    from rpl_training.config_values.camera import _g1_dynamic_meshes
    cam_term = cfg.camera.terms['warp_depth']
    params = dict(cam_term.params)
    poses = dict(params['poses'])
    poses['front_depth'] = replace(poses['front_depth'], camera_body_link=CAMERA['body_link'], camera_offset=CAMERA['xyz_m'], camera_rotation=CAMERA['rpy_deg'])
    params.update(
        poses=poses,
        dynamic_meshes=dict(_g1_dynamic_meshes),
        ray_cast_width=240,
        ray_cast_height=135,
        pose_randomization={'enable': True, 'translation_min': [-0.010] * 3, 'translation_max': [0.010] * 3, 'rotation_min_deg': [-1.5] * 3, 'rotation_max_deg': [1.5] * 3},
        fov_randomization={'enable': False},
    )
    cfg = replace(cfg, terrain=replace(cfg.terrain, terrain_term=new_tt), camera=replace(cfg.camera, terms={'warp_depth': replace(cam_term, params=params)}))

    from holosoma.utils.sim_utils import setup_simulation_environment, setup_simulator_imports
    setup_simulator_imports(cfg)
    import warp as wp
    from holosoma.managers.camera.terms.warp_depth import WarpDepthCamera
    from holosoma.simulator.isaacgym.isaacgym import IsaacGym
    from holosoma.utils.rotations import quat_apply, quat_mul
    from holosoma.agents.modules.module_utils import setup_ppo_actor_module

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
    term.p_gains[[4, 10]] = 45.0

    rng_dr = np.random.default_rng(args.seed + 777)
    kp_lo, kp_hi = [float(x) for x in args.kp_range.split(',')]
    kd_lo, kd_hi = [float(x) for x in args.kd_range.split(',')]
    lm_lo, lm_hi = [float(x) for x in args.link_mass_range.split(',')]
    pm_lo, pm_hi = [float(x) for x in args.pelvis_mass_range.split(',')]
    cx_r, cy_r, cz_r = [float(x) for x in args.com_xyz_range.split(',')]
    kp_scale_all = rng_dr.uniform(kp_lo, kp_hi, size=(n, 29)).astype(np.float32)
    kd_scale_all = rng_dr.uniform(kd_lo, kd_hi, size=(n, 29)).astype(np.float32)
    link_scale_all = rng_dr.uniform(lm_lo, lm_hi, size=n).astype(np.float32)
    pelvis_dm_all = rng_dr.uniform(pm_lo, pm_hi, size=n).astype(np.float32)
    com_xyz_all = np.stack([
        rng_dr.uniform(-cx_r, cx_r, size=n),
        rng_dr.uniform(-cy_r, cy_r, size=n),
        rng_dr.uniform(-cz_r, cz_r, size=n),
    ], axis=1).astype(np.float32)
    fric_all = rng_dr.uniform(fr_lo, fr_hi, size=n).astype(np.float32)
    if term._kp_scale.shape[0] == 1:
        term._kp_scale = term._kp_scale.expand(n, -1).clone()
    if term._kd_scale.shape[0] == 1:
        term._kd_scale = term._kd_scale.expand(n, -1).clone()
    term._kp_scale.copy_(torch.as_tensor(kp_scale_all, dtype=term._kp_scale.dtype, device=term._kp_scale.device))
    term._kd_scale.copy_(torch.as_tensor(kd_scale_all, dtype=term._kd_scale.dtype, device=term._kd_scale.device))

    terrain = env.terrain_manager.get_state('locomotion_terrain')
    geom_hash = hashlib.sha256()
    geom_hash.update(np.asarray(terrain.terrain.mesh.vertices, dtype=np.float32).tobytes())
    geom_hash.update(np.asarray(terrain.terrain.mesh.faces, dtype=np.int32).tobytes())
    terrain._terrain_levels[:] = torch.tensor(levels)
    terrain._terrain_types[:] = torch.tensor(cols)
    terrain.refresh_env_origins()

    for eptr, actor, fr in zip(sim.envs, sim.robot_handles, fric_all):
        props = sim.gym.get_actor_rigid_shape_properties(eptr, actor)
        for prop in props:
            prop.friction = float(fr)
        sim.gym.set_actor_rigid_shape_properties(eptr, actor, props)
    apply_teacher_mass_com_dr(sim, link_scale_all, pelvis_dm_all, com_xyz_all)

    dt = float(env.dt)
    steps = round(args.seconds / dt)
    schedule, cmd_profiles, cmd_target_vxs = build_r6b_stairs_schedule(n, steps, dt, vx_choices, args.seed, stand_lead_s=0.3)
    ref_upper = np.asarray(json.loads(REF_POSE_JSON.read_text())['pose_rad'], dtype=np.float32)

    orig_compute_obs = env._compute_observations
    active = [False]
    tick = [0]

    def set_commands(step_idx: int) -> None:
        cmd = env.command_manager.commands
        cmd.zero_()
        s = min(step_idx, steps - 1)
        cmd[:, :3] = torch.as_tensor(schedule[s, :, :3], dtype=cmd.dtype, device=cmd.device)
        stand_col = schedule[s, :, 3]
        active_col = (np.abs(schedule[s, :, 0]) > 1e-3) | (np.abs(schedule[s, :, 1]) > 1e-3) | (np.abs(schedule[s, :, 2]) > 1e-3)
        assert np.all(stand_col[active_col] == 0.0) and np.all(stand_col[~active_col] == 1.0)
        cmd[:, 4] = torch.as_tensor(1.0 - stand_col, dtype=cmd.dtype, device=cmd.device)
        assert bool((cmd[active_col, 4] == 1.0).all().item()) if active_col.any() else True
        assert bool((cmd[~active_col, 4] == 0.0).all().item()) if (~active_col).any() else True

    def locked_compute(*a, **kw):
        env.ref_upper_dof_pos.copy_(torch.as_tensor(ref_upper, device=env.ref_upper_dof_pos.device))
        set_commands(min(tick[0] + 1, steps - 1) if active[0] else 0)
        return orig_compute_obs(*a, **kw)

    env._compute_observations = locked_compute
    env.set_is_evaluating()
    set_commands(0)
    env.reset_all()
    sim.dof_pos[:, 15:29] = torch.as_tensor(ref_upper, dtype=sim.dof_pos.dtype, device=sim.dof_pos.device)
    sim.dof_vel.zero_()
    sim.set_dof_state_tensor_robots()
    set_commands(0)
    env._compute_observations()
    obs = env.obs_buf_dict
    sim.refresh_sim_tensors()

    camera = env.camera_manager.get_state('warp_depth')
    baseline_m = np.random.default_rng(args.seed + 455).uniform(0.085, 0.110, size=n).astype(np.float32)
    bank = DepthBank(n, args.seed + 9000, rectangular_occlusion=False)
    student_bank = DepthBank(n, args.seed + 19000, augment=False)
    st_noise_rng = np.random.default_rng(args.seed + 17001)
    online = OnlineSparsePointMaps(n, dt=dt)
    student = PointMapStudentAdapter(
        args.student_ckpt, online, count=n, device='cuda:0', cfg_mode=args.cfg_mode, cfg_scale=args.cfg_scale, det_z0=True, default_upper_reference=ref_upper, seed=args.seed + 33
    )

    live = np.ones(n, dtype=bool)
    phase = [0]

    def capture(when: float) -> None:
        camera.step()
        torch.cuda.synchronize()
        camera.capture()
        wp.synchronize_device('cuda:0')
        fov = np.full(n, math.radians(HFOV))
        raw_d = npcopy(camera.depth_buffer[:, 0])
        st_d = mask_d455(raw_d, baseline_m=0.095)
        st_d += st_noise_rng.normal(size=st_d.shape).astype(np.float32) * st_noise_rng.uniform(0.003, 0.005, n)[:, None, None] * (st_d > 0.1)
        pos_w, quat_w = npcopy(camera._global_pos[:, 0]), npcopy(camera._global_quat[:, 0])
        student_bank.add(st_d, when, pos_w, quat_w, fov, live)
        bank.add(mask_d455(raw_d, baseline_m=baseline_m), when, pos_w, quat_w, fov, live)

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
    mapping = json.loads(MAPPING_PATH.read_text())
    body_indices = [sim.body_names.index(name) for name in mapping['future_body_order']]
    body_com_offsets = np.stack([fk.com_offsets[name] for name in mapping['future_body_order']])

    actors, actor_cfg = {}, {}
    for key, dim in (('lower_body', 15), ('upper_body', 14)):
        acfg = getattr(cfg.algo.config.module_dict, 'actor_' + key)
        actor_cfg[key] = acfg
        histories = {k: cfg.observation.groups[k].history_length for k in acfg.input_dim}
        actor = setup_ppo_actor_module(env.observation_manager.get_obs_dims(), acfg, dim, 0.8 if dim == 15 else 0.6, 'cpu', histories)
        actor.load_state_dict(ckpt['actor_model_state_dict'][key], strict=True)
        actors[key] = actor.eval()

    limits = npcopy(sim.hard_dof_pos_limits)
    defaults = npcopy(env.default_dof_pos)
    if defaults.shape[0] == 1:
        defaults = np.repeat(defaults, n, axis=0)
    scales = npcopy(term.action_scales)
    last_target = defaults.copy()
    initial = npcopy(sim.robot_root_states)
    x0, y0 = initial[:, 0].copy(), initial[:, 1].copy()
    goal_dist = 2.5 if args.terrain == 'stepping_stones_columns' else 3.0
    goal_reached = np.zeros(n, dtype=bool)
    maximum = np.zeros(n)
    step_max = np.zeros(n)
    min_height = np.full(n, 1e6)
    distance = np.zeros(n)
    terminated = np.zeros(n, bool)
    post = {}
    samples = [{} for _ in range(n)]

    dagger_rng = np.random.default_rng(args.seed + 5150)
    dagger_mode = ['teacher'] * n
    dagger_rem = [20] * n
    signed_lead_timer = np.zeros(n, dtype=np.int32)
    prev_signed_dx = np.zeros(n, dtype=np.float32)
    walk_cmd_run = np.zeros(n, dtype=np.int32)
    low_prog_timer = np.zeros(n, dtype=np.int32)
    xy_hist = np.zeros((steps + 1, n, 2), dtype=np.float32)
    legacy_abs22_run = np.zeros(n, dtype=np.int32)
    legacy_max_abs22_run = np.zeros(n, dtype=np.int32)
    legacy_abs22_40tick_hits = np.zeros(n, dtype=np.int32)
    prev_use_student = np.zeros(n, dtype=bool)
    trigger_events = [[] for _ in range(n)]

    original_physics = sim.simulate_at_each_physics_step

    def physics(this):
        original_physics()
        if active[0]:
            q = npcopy(this.dof_pos)
            excess = np.maximum(limits[:, 0] - q, q - limits[:, 1]).clip(0).max(1)
            step_max[live] = np.maximum(step_max[live], excess[live])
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
        post['physics_q_pre'] = npcopy(term.dof_pos_substep)
        post['physics_dq_pre'] = npcopy(term.dof_vel_substep)
        post['physics_tau_applied'] = npcopy(term.torques_substep)
        post['physics_q_target_applied'] = npcopy(term.delayed_target_substep)
        progress = post['root'][:, 0] - x0
        lateral = post['root'][:, 1] - y0
        goal_reached[:] |= live & (progress >= goal_dist) & (np.abs(lateral) <= 3.5)
        min_height[live] = np.minimum(min_height[live], post['height'][live])
        distance[live] = progress[live]
        terminated[live] |= post['bad'][live]
        live[:] &= ~post['bad']

    env._check_termination = types.MethodType(check, env)
    capture(0.0)
    active[0] = True

    push_rng = np.random.default_rng(args.seed + 8888)
    push_min_s, push_max_s = [float(x) for x in args.push_interval.split(',')]
    next_push_step = push_rng.integers(round(1.5 / dt), round((1.5 + push_max_s) / dt), size=n)
    push_count = np.zeros(n, dtype=np.int32)

    try:
        with torch.inference_mode():
            for step in range(steps):
                tick[0] = step
                if args.push_vel > 0.0:
                    due = np.flatnonzero(live & (step >= next_push_step))
                    if len(due) > 0:
                        pmax = args.push_vel * (0.6 if args.terrain == 'stepping_stones_columns' else 1.0)
                        dv = push_rng.uniform(-pmax, pmax, size=(len(due), 2)).astype(np.float32)
                        due_t = torch.as_tensor(due, dtype=torch.long, device=sim.robot_root_states.device)
                        sim.robot_root_states[due_t, 7:9] += torch.as_tensor(dv, dtype=sim.robot_root_states.dtype, device=sim.robot_root_states.device)
                        sim.set_actor_root_state_tensor_robots(due_t, sim.robot_root_states)
                        push_count[due] += 1
                        next_push_step[due] = step + push_rng.integers(round(push_min_s / dt), round(push_max_s / dt) + 1, size=len(due))
                when = step * dt
                was_live = live.copy()
                step_max[:] = 0.0
                root = npcopy(sim.robot_root_states)
                q = npcopy(sim.dof_pos)
                dq = npcopy(sim.dof_vel)
                R = quaternion_matrix(root[:, 3:7])
                angular = rotate(R.swapaxes(-1, -2), root[:, 10:13])
                gravity = rotate(R.swapaxes(-1, -2), np.broadcast_to([0.0, 0.0, -1.0], (n, 3)))
                body_rot = npcopy(sim._rigid_body_rot[:, body_indices])
                body_native_vel = npcopy(sim._rigid_body_vel[:, body_indices])
                body_omega = npcopy(sim._rigid_body_ang_vel[:, body_indices])
                body_velocity = body_native_vel - np.cross(body_omega, rotate(quaternion_matrix(body_rot), body_com_offsets[None]))
                kin = fk.compute(q, dq)
                force4, contact_points, _ = contacts.read()
                velocity, velocity_valid, _ = estimator.update(kin, angular, contact_points)
                vel_in = np.where(velocity_valid[:, None], velocity, 0.0)
                footpos, footvel, footrot = [], [], []
                for side in ('left', 'right'):
                    name = side + '_ankle_roll_link'
                    pos, vel = fk.point(kin, name, fk.sole_offsets[side])
                    footpos.append(pos)
                    footvel.append(vel)
                    footrot.append(R @ kin[1][name])
                footpos = np.stack(footpos, axis=1)
                footvel = np.stack(footvel, axis=1)
                footrot = np.stack(footrot, axis=1)
                hands = np.stack([kin[0][side + '_wrist_yaw_link'] for side in ('left', 'right')], axis=1)
                state114 = np.concatenate([q, dq, gravity, vel_in, angular, last_target, footpos.reshape(n, 6), footvel.reshape(n, 6), hands.reshape(n, 6)], axis=1).astype(np.float32)

                # Track signed same-side lead, 1s continuous-walk low-progress risk warnings, and legacy |dx|>0.22 separately
                cmd_now = schedule[step]
                xy_hist[step] = root[:, :2]
                signed_dx = footpos[:, 1, 0] - footpos[:, 0, 0]  # + right ahead, - left ahead (body heading frame)
                same_side = (prev_signed_dx == 0.0) | ((signed_dx * prev_signed_dx) > 0.0)
                signed_cond = was_live & (cmd_now[:, 0] > 0.15) & (np.abs(signed_dx) > 0.16) & same_side
                signed_lead_timer = np.where(signed_cond, signed_lead_timer + 1, 0)
                prev_signed_dx = np.where(was_live & (np.abs(signed_dx) > 0.02), signed_dx, prev_signed_dx)

                # Require FULL 1.0s (50 ticks) of continuous forward walking cmd > 0.20 so stop-go never false-triggers
                walk_cmd_run = np.where(was_live & (cmd_now[:, 0] > 0.20), walk_cmd_run + 1, 0)
                if step >= 50:
                    dxy_1s = root[:, :2] - xy_hist[step - 50]
                    hvec = R[:, :2, 0]
                    hnorm = np.maximum(np.linalg.norm(hvec, axis=1, keepdims=True), 1e-6)
                    prog_1s = np.sum(dxy_1s * (hvec / hnorm), axis=1)
                    lp_cond = was_live & (walk_cmd_run >= 50) & (prog_1s < 0.12)
                    low_prog_timer = np.where(lp_cond, low_prog_timer + 1, 0)
                else:
                    low_prog_timer[:] = 0

                # Legacy |signed_dx|>0.22 statistic (NOT used as trigger; never relabeled as lock)
                abs22_cond = was_live & (np.abs(signed_dx) > 0.22)
                legacy_abs22_run = np.where(abs22_cond, legacy_abs22_run + 1, 0)
                legacy_max_abs22_run = np.maximum(legacy_max_abs22_run, legacy_abs22_run)
                legacy_abs22_40tick_hits += (legacy_abs22_run == 40).astype(np.int32)

                for eid in np.flatnonzero(was_live):
                    online.record_pose(eid, step, root[eid, 3:7], q[eid], footpos[eid], footvel[eid])
                    online.update(eid, student_bank.data[eid], when)

                actions = []
                for key in ('lower_body', 'upper_body'):
                    packed = torch.cat([obs[k] for k in actor_cfg[key].input_dim], dim=1)
                    actions.append(actors[key].act_inference({'actor_obs': packed}))
                t_raw = npcopy(torch.cat(actions, dim=1))
                t_target = defaults + np.clip(t_raw, -100, 100) * scales

                cmd5 = schedule[step]
                st_raw = student.step(state114, np.zeros(n, dtype=bool), student_bank, when, defaults, scales, cmd5[:, :3], upper_reference=np.tile(ref_upper, (n, 1))).numpy()
                st_target = defaults + np.clip(st_raw, -100, 100) * scales
                if not student.ready:
                    st_target[:, 15:] = ref_upper
                st_target[:, 15:] = np.clip(st_target[:, 15:], ref_upper[None, :] - 0.15, ref_upper[None, :] + 0.15)
                st_target = np.clip(st_target, limits[:, 0], limits[:, 1])
                st_target = np.clip(st_target, q - 0.78, q + 0.78)
                st_raw_c = np.clip((st_target - defaults) / scales, -100, 100).astype(np.float32)

                base_h = npcopy(terrain.base_heights).reshape(-1)
                tilt_deg = np.degrees(np.arccos(np.clip(-gravity[:, 2], -1.0, 1.0)))
                use_student = np.zeros(n, dtype=bool)
                for eid in range(n):
                    if not was_live[eid]:
                        continue
                    if step < 20 or not student.ready:
                        dagger_mode[eid] = 'teacher'
                        use_student[eid] = False
                    else:
                        reason = None
                        if base_h[eid] < 0.56:
                            reason = 'hard_base_h'
                        elif tilt_deg[eid] > 13.0:
                            reason = 'hard_tilt'
                        elif signed_lead_timer[eid] >= 25:
                            reason = 'risk_warning_signed_lead'
                        elif low_prog_timer[eid] >= 25:
                            reason = 'risk_warning_low_progress'

                        mode_before = dagger_mode[eid]
                        prev_st = bool(prev_use_student[eid])
                        if reason is not None and mode_before == 'student':
                            dagger_mode[eid] = 'teacher'
                            dagger_rem[eid] = int(dagger_rng.integers(65, 85))
                            signed_lead_timer[eid] = 0
                            low_prog_timer[eid] = 0
                            trigger_events[eid].append(dict(step=int(step), reason=reason, prev_was_student=prev_st, event_kind='from_student'))
                        elif reason is not None and dagger_rem[eid] <= 0:
                            dagger_mode[eid] = 'teacher'
                            dagger_rem[eid] = int(dagger_rng.integers(65, 85))
                            signed_lead_timer[eid] = 0
                            low_prog_timer[eid] = 0
                            trigger_events[eid].append(dict(step=int(step), reason=reason, prev_was_student=prev_st, event_kind='teacher_renewal'))
                        elif dagger_rem[eid] <= 0:
                            if mode_before == 'teacher':
                                dagger_mode[eid] = 'student'
                                dagger_rem[eid] = int(dagger_rng.integers(45, 95))
                            else:
                                dagger_mode[eid] = 'teacher'
                                dagger_rem[eid] = int(dagger_rng.integers(65, 85))
                                trigger_events[eid].append(dict(step=int(step), reason='scheduled', prev_was_student=prev_st, event_kind='from_student'))
                        use_student[eid] = (dagger_mode[eid] == 'student')
                        dagger_rem[eid] -= 1

                exec_target = np.where(use_student[:, None], st_target, t_target)
                exec_raw = np.where(use_student[:, None], st_raw_c, t_raw)
                frame = dict(
                    time=np.full(n, when, np.float32),
                    state=state114,
                    command=cmd5,
                    action=t_target,
                    action_mean=t_target,
                    q_target=t_target,
                    executed_action=exec_target.astype(np.float32),
                    student_executed=use_student.astype(np.uint8),
                    joint_pos=q,
                    joint_vel=dq,
                    base_lin_vel_valid=velocity_valid.astype(np.uint8),
                    body_pos=npcopy(sim._rigid_body_pos[:, body_indices]),
                    body_rot=body_rot,
                    body_lin_vel=body_velocity,
                    root_pos=root[:, :3],
                    root_rot=root[:, 3:7],
                    root_ang_vel=root[:, 10:13],
                    foot_contact=(force4 > 10.0).astype(np.uint8),
                    foot_contact_force4=force4,
                    foot_sole_pos=footpos,
                    foot_sole_rot=rotation_6d(footrot),
                    height_scan=npcopy(obs['perception_obs']).reshape(n, 16, 10),
                    ref_upper_dof=np.tile(ref_upper, (n, 1)),
                )
                for eid in np.flatnonzero(was_live):
                    indices, ages, _ = bank.select(eid, when)
                    for k, v in frame.items():
                        samples[eid].setdefault(k, []).append(v[eid].copy())
                    samples[eid].setdefault('depth_selected_indices', []).append(indices)
                    samples[eid].setdefault('depth_selected_age', []).append(ages)

                obs, _, _, _ = env.step({'actions': torch.as_tensor(exec_raw, dtype=torch.float32)})
                for eid in np.flatnonzero(was_live):
                    for k in ('physics_q_pre', 'physics_dq_pre', 'physics_tau_applied', 'physics_q_target_applied'):
                        samples[eid].setdefault(k, []).append(post[k][eid].copy())
                    samples[eid].setdefault('joint_limit_excess_physics', []).append(np.float32(step_max[eid]))
                prev_use_student = use_student.copy()
                last_target = exec_target.copy()
                if not live.any():
                    break

        jobs = []
        kp = npcopy(term.p_gains)
        kd = npcopy(term.d_gains)
        effort_limits = npcopy(env.torque_limits)
        metadata = dict(
            schema='dagger_r6b_stairs_down_v2',
            source_group='r6b_stairs_down',
            terrain_geometry_sha256=geom_hash.hexdigest(),
            camera_pose_sha256=CAMERA_POSE_SHA,
            teacher_ckpt=str(teacher_path),
            student_ckpt=str(args.student_ckpt),
            joint_names=json.dumps(list(sim.dof_names)),
            hard_joint_limits=json.dumps(limits.tolist()),
            delay_substeps=int(args.delay_substeps),
            action_delay_ms=int(args.delay_substeps * 5),
            kp_range=args.kp_range,
            kd_range=args.kd_range,
            link_mass_range=args.link_mass_range,
            pelvis_mass_range=args.pelvis_mass_range,
            com_xyz_range=args.com_xyz_range,
            static_range=args.static_range,
            dynamic_friction=float(args.dynamic),
            push_vel=float(args.push_vel),
            push_interval=args.push_interval,
            reason_names=json.dumps(DEPTH_REASON_NAMES),
        )
        for eid in range(n):
            a = {k: np.asarray(v) for k, v in samples[eid].items()}
            length = len(a.get('time', []))
            success = bool((not terminated[eid]) and goal_reached[eid] and min_height[eid] >= 0.35 and maximum[eid] <= math.radians(10.0))
            if not success or length < 35:
                continue
            kp_eff = kp * kp_scale_all[eid]
            kd_eff = kd * kd_scale_all[eid]
            unclipped = kp_eff[None, None, :] * (a['physics_q_target_applied'] - a['physics_q_pre']) - kd_eff[None, None, :] * a['physics_dq_pre']
            assert np.allclose(np.clip(unclipped, -effort_limits, effort_limits), a['physics_tau_applied'], atol=5e-4)
            framevalid = (a['depth_selected_indices'] >= 0).all(1) & (a['joint_limit_excess_physics'] <= math.radians(10.0))
            teacher_exec = (a['student_executed'] == 0)
            window = np.zeros(length, dtype=bool)
            for t in range(9, max(9, length - 20)):
                if teacher_exec[t : t + 20].all() and framevalid[t : t + 20].all():
                    window[t] = True
            if int(window.sum()) == 0 or float(a['student_executed'].mean()) < args.min_student_frac:
                continue
            a['train_window_valid'] = window.astype(np.uint8)
            ep_from_st = {}
            ep_renew = {}
            ep_from_st_post_valid = {}
            for ev in trigger_events[eid]:
                rsn = ev['reason']
                t_trig = ev['step']
                if ev['event_kind'] == 'from_student':
                    ep_from_st[rsn] = ep_from_st.get(rsn, 0) + 1
                    if t_trig < length:
                        w_cnt = int(window[t_trig:min(length, t_trig + 80)].sum())
                        ep_from_st_post_valid[rsn] = ep_from_st_post_valid.get(rsn, 0) + w_cnt
                else:
                    ep_renew[rsn] = ep_renew.get(rsn, 0) + 1
            nonzero_vyaw_frac = float((np.abs(a['command'][:, 2]) > 1e-3).mean())
            info = dict(
                metadata,
                episode_id=f'{args.output.name}_env{eid:03d}',
                terrain_type=args.terrain,
                terrain_level=int(levels[eid]),
                terrain_seed=int(args.seed),
                split=args.split,
                length=length,
                success=True,
                distance_m=float(distance[eid]),
                joint_limit_excess_rad=float(maximum[eid]),
                route_goal_reached=bool(goal_reached[eid]),
                actual_torque_saturation_fraction=float((np.abs(unclipped) > effort_limits).mean()),
                student_executed_fraction=float(a['student_executed'].mean()),
                friction_static=float(fric_all[eid]),
                friction_dynamic=float(args.dynamic),
                link_mass_scale=float(link_scale_all[eid]),
                pelvis_added_mass_kg=float(pelvis_dm_all[eid]),
                com_offset_xyz=json.dumps(com_xyz_all[eid].tolist()),
                push_count=int(push_count[eid]),
                kp_scale_mean=float(kp_scale_all[eid, :12].mean()),
                cmd_profile=cmd_profiles[eid],
                cmd_target_vx=float(cmd_target_vxs[eid]),
                nonzero_vyaw_frac=nonzero_vyaw_frac,
                legacy_max_abs22_run=int(legacy_max_abs22_run[eid]),
                legacy_abs22_40tick_hits=int(legacy_abs22_40tick_hits[eid]),
                trigger_events_json=json.dumps(trigger_events[eid]),
                from_student_triggers_json=json.dumps(ep_from_st),
                teacher_renewals_json=json.dumps(ep_renew),
                from_student_post_valid_windows_json=json.dumps(ep_from_st_post_valid),
            )
            info = {k: (v.tolist() if isinstance(v, np.ndarray) else v) for k, v in info.items()}
            jobs.append((args.output / f'episode_{eid:03d}.h5', a, bank.data[eid], info))

        def _write(job):
            path, arrays, depth_d, info = job
            rec = recording_io.save_episode(path, arrays, depth_d, info)
            import h5py
            with h5py.File(path, 'r') as f:
                assert np.all(f['depth'][:][f['depth_valid'][:] == 0] == 2000)
                assert f.attrs['camera_pose_sha256'] == CAMERA_POSE_SHA
            return rec

        with ThreadPoolExecutor(max_workers=4) as pool:
            receipts = list(pool.map(_write, jobs))
        from collections import Counter
        import h5py
        from_st_qual = Counter()
        renew_qual = Counter()
        from_st_post_valid = Counter()
        qual_profiles = Counter()
        prof_vx_all = {}
        prof_vx_qual = {}
        qual_vyaw_fracs = []
        qual_eids = {int(Path(r['path']).stem.split('_')[-1]) for r in receipts}
        for eid in range(n):
            k = f'{cmd_profiles[eid]}@{cmd_target_vxs[eid]:.2f}'
            prof_vx_all[k] = prof_vx_all.get(k, 0) + 1
            if eid in qual_eids:
                prof_vx_qual[k] = prof_vx_qual.get(k, 0) + 1
                qual_profiles[cmd_profiles[eid]] += 1
        for r in receipts:
            eid = int(Path(r['path']).stem.split('_')[-1])
            ep_a = samples[eid]
            if 'command' in ep_a:
                cmd_arr = np.asarray(ep_a['command'])
                qual_vyaw_fracs.append(float((np.abs(cmd_arr[:, 2]) > 1e-3).mean()))
            with h5py.File(r['path'], 'r') as f:
                fs = json.loads(str(f.attrs['from_student_triggers_json']))
                rn = json.loads(str(f.attrs['teacher_renewals_json']))
                pv = json.loads(str(f.attrs['from_student_post_valid_windows_json']))
            for k, v in fs.items():
                from_st_qual[k] += int(v)
            for k, v in rn.items():
                renew_qual[k] += int(v)
            for k, v in pv.items():
                from_st_post_valid[k] += int(v)
        summary = dict(
            terrain=args.terrain, seed=args.seed, qualified=len(receipts), num_envs=n,
            stand_flag_semantics='0=walking,1=standing (verified in schedule + runtime cmd[:,4]=1-stand)',
            cmd_profiles_all=dict(Counter(cmd_profiles)),
            cmd_profiles_qualified=dict(qual_profiles),
            cmd_profile_vx_all=dict(sorted(prof_vx_all.items())),
            cmd_profile_vx_qualified=dict(sorted(prof_vx_qual.items())),
            qualified_mean_nonzero_vyaw_frac=round(float(np.mean(qual_vyaw_fracs)) if qual_vyaw_fracs else 0.0, 4),
            legacy_max_abs22_run_all=int(legacy_max_abs22_run.max()),
            legacy_abs22_40tick_hits_all=int(legacy_abs22_40tick_hits.sum()),
            legacy_abs22_40tick_hits_qualified=int(sum(legacy_abs22_40tick_hits[e] for e in qual_eids)),
            from_student_triggers_qualified=dict(from_st_qual),
            teacher_renewals_qualified=dict(renew_qual),
            from_student_post_valid_windows_by_reason=dict(from_st_post_valid),
            survived=int((~terminated).sum()),
            train_windows=sum(x['train_windows'] for x in receipts),
            delay_substeps=int(args.delay_substeps),
            action_delay_ms=int(args.delay_substeps * 5),
            kp_range=args.kp_range,
            kd_range=args.kd_range,
            link_mass_range=args.link_mass_range,
            pelvis_mass_range=args.pelvis_mass_range,
            com_xyz_range=args.com_xyz_range,
            static_range=args.static_range,
            push_vel=float(args.push_vel),
            push_interval=args.push_interval,
            elapsed_s=round(time.time() - started, 1),
            files=receipts,
        )
        core.write_json(args.output / 'recording_summary.json', summary)
        print('DAGGER_R6B_V2_OK', json.dumps({k: v for k, v in summary.items() if k != 'files'}), flush=True)
    finally:
        sim.gym.destroy_sim(sim.sim)


if __name__ == '__main__':
    main()
