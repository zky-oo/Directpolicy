"""Stage 2 Wide-DR Windowed Teacher-Recovery DAgger collector (anti-P0-1, anti-P0-2, lt_fixed, delay {4,6,8})."""
from __future__ import annotations

import argparse
import bisect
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

import numpy as np

for _p in (
    "/data/g1_stairs_work/sim2real_dr_20261215/scripts",
    "/data/g1_stairs_work/multiskill_20261206/scripts",
    "/data/g1_stairs_work/g1_waist_heightmap_20261201/plan_b_pointmap",
    "/data/g1_stairs_work/g1_waist_heightmap_20261201",
    "/data/g1_stairs_work/g1_waist_d455_20261201",
    "/data/g1_stairs_work/ref_runtime/reference/teacher_screening",
    "/data/g1_stairs_work/ref_runtime/reference/teacher_recording_v2",
    "/data/g1_stairs_work/ref_runtime",
    "/data/g1_stairs_work/ref_runtime/thirdparty/holosoma/src/holosoma",
):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from dr_keyframe_utils import (
    KEYFRAME_DIST_M,
    KEYFRAME_MAX_AGE_S,
    KEYFRAME_TIME_S,
    POINTMAP_SHAPE,
    compute_episode_sparse_keyframes,
    heading_rotation_np,
    select_sparse_indices_max_age,
)

REPO = Path("/data/g1_stairs_work/ref_runtime")
REF_POSE_JSON = Path("/data/g1_stairs_work/g1_reference_continuity_20261121/reference_pose.json")
DR_TEACHERS_DIR = Path("/data/g1_stairs_work/sim2real_dr_20261215/teachers")
ACCEPTED_DIR = Path("/data/g1_stairs_work/multiskill_20261206/teachers/accepted")
URDF_PATH = REPO / "thirdparty/holosoma/src/holosoma/holosoma/data/robots/g1/g1_29dof_rev_1_0.urdf"
MAPPING_PATH = REPO / "teacher_screening/body_joint_mapping.json"

TERRAIN_CHOICES = ("stairs_up", "stairs_down", "slopes", "stepping_stones_columns", "gap", "low_platforms", "low_platforms_single")


def __getattr__(name: str):
    if name in ("BoundedSparsePointMapTracker", "NoisyOdomOnlineSparsePointMaps"):
        import dr_odom_utils
        return getattr(dr_odom_utils, name)
    raise AttributeError(name)


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--terrain", choices=TERRAIN_CHOICES, required=True)
    ap.add_argument("--student-ckpt", type=Path, required=True)
    ap.add_argument("--teacher-ckpt", type=Path)
    ap.add_argument("--expected-teacher-sha256", default="")
    ap.add_argument("--allow-accepted-replay", action="store_true")
    ap.add_argument("--output", type=Path, required=True)
    ap.add_argument("--seed", type=int, required=True)
    ap.add_argument("--split", choices=("train", "val"), default="train")
    ap.add_argument("--num-envs", type=int, default=32)
    ap.add_argument("--levels", default="")
    ap.add_argument("--seconds", type=float, default=14.0)
    ap.add_argument("--vx-range", default="0.35,0.55")
    ap.add_argument("--vx-list", default="")
    ap.add_argument("--stand-lead-s", type=float, default=0.4)
    ap.add_argument("--delay-substeps", type=int, choices=(4, 6, 8), default=4, help="Legacy 200 Hz substep delay count (5 ms/step -> 20/30/40 ms; converted to runtime sim_dt)")
    ap.add_argument("--action-delay-ms", type=float, default=None, help="Explicit target action delay in ms (converted via runtime sim_dt; overrides --delay-substeps)")
    ap.add_argument("--static", type=float, default=1.0)
    ap.add_argument("--dynamic", type=float, default=0.92)
    ap.add_argument("--kp-range", default="0.78,1.08")
    ap.add_argument("--kd-range", default="0.85,1.20")
    ap.add_argument("--odom-xy-scale-range", default="0.92,1.08")
    ap.add_argument("--odom-rw-sigma", default="0.015,0.015,0.025")
    ap.add_argument("--push", action="store_true")
    ap.add_argument("--cfg-mode", choices=("cfg_step2", "off"), default="off")
    ap.add_argument("--cfg-scale", type=float, default=1.0)
    return ap


def main() -> None:
    args = build_parser().parse_args()

    # Defer IsaacGym / CUDA / Holosoma imports until after CLI parsing so --help is 100% CPU-safe.
    import screen_teachers as core  # IsaacGym before torch
    import torch
    from wave2_presets import install_wave2_terrains
    from waist_camera import CAMERA, CAMERA_POSE_SHA, HFOV, mask_d455, patch_d455_depth_bank
    from recording_math import URDFFK, ContactVelocityEstimator, quaternion_matrix, rotate, rotation_6d
    from recording_sensors import Contacts, DEPTH_REASON_NAMES
    from dr_recording_io import SCHEMA_VERSION_V2_1, save_episode_compat
    from collect_dr_depth import (
        assign_exclusive_tiles,
        build_dr_obstacle_schedule,
        install_substep_delay_dr,
        resolve_delay_substeps,
        resolve_teacher_checkpoint,
    )
    from dr_odom_utils import BoundedSparsePointMapTracker, NoisyOdomOnlineSparsePointMaps
    from pointmap_student_runtime import PointMapStudentAdapter

    def npcopy(v):
        return v.detach().cpu().numpy().copy()

    if shutil.disk_usage("/data/g1_stairs_work").free < 10.0 * 2**30:
        raise RuntimeError("Disk reserve violation")
    if args.output.exists() and any(args.output.iterdir()):
        raise FileExistsError(args.output)
    args.output.mkdir(parents=True, exist_ok=True)
    started = time.time()

    teacher_path = resolve_teacher_checkpoint(
        args.terrain,
        args.teacher_ckpt,
        expected_sha256=args.expected_teacher_sha256,
        allow_accepted_replay=args.allow_accepted_replay,
    )
    student_ckpt_path = args.student_ckpt.resolve()
    assert student_ckpt_path.is_file(), f"Missing student checkpoint: {student_ckpt_path}"
    teacher_sha256 = hashlib.sha256(teacher_path.read_bytes()).hexdigest()
    student_sha256 = hashlib.sha256(student_ckpt_path.read_bytes()).hexdigest()

    install_wave2_terrains()
    patch_d455_depth_bank()
    from recording_sensors import DepthBank

    ckpt = torch.load(teacher_path, map_location="cpu", weights_only=True)
    n = int(args.num_envs)
    if args.levels:
        level_pool = sorted({int(x) for x in args.levels.split(",")})
    elif args.terrain == "stepping_stones_columns":
        level_pool = [1, 2, 3, 4, 5, 6]
    elif args.terrain in ("gap", "low_platforms", "low_platforms_single"):
        level_pool = [2, 3, 4, 5, 6, 7, 8, 9]
    else:
        level_pool = [2, 3, 4, 5, 6, 7, 8]
    levels, cols, num_cols = assign_exclusive_tiles(n, level_pool, args.seed)

    vx_lo, vx_hi = [float(x) for x in args.vx_range.split(",")]
    assert 0.20 <= vx_lo <= vx_hi <= 0.80, f"Invalid vx_range: {args.vx_range}"
    vx_choices = [float(x) for x in args.vx_list.split(",") if x.strip()] if args.vx_list else None

    ns = argparse.Namespace(
        repo=REPO,
        terrain=args.terrain,
        num_envs=n,
        seed=args.seed,
        seconds=args.seconds,
        vx=0.5 * (vx_lo + vx_hi),
        friction_static=args.static,
        friction_dynamic=args.dynamic,
    )
    cfg = core.add_clean_camera(core.configure(ckpt, ns))
    sim_fps = float(cfg.simulator.config.sim.fps)
    sim_dt_cfg = 1.0 / sim_fps
    delay_k_actual, actual_delay_ms, target_delay_ms = resolve_delay_substeps(
        args.action_delay_ms, args.delay_substeps, sim_dt_cfg
    )
    install_substep_delay_dr(delay_k_actual, sim_dt=sim_dt_cfg, target_ms=target_delay_ms)
    tt = cfg.terrain.terrain_term
    overrides = dict(num_rows=10, num_cols=num_cols, terrain_config={args.terrain: 1.0})
    if args.terrain == "gap":
        overrides.update(gap_size_max=0.60, gap_depth_range=[0.4, 1.0], raw_base_height_terrain_mask=["gap"])
    elif args.terrain in ("low_platforms", "low_platforms_single"):
        overrides.update(spacing_size=1.0, raw_base_height_terrain_mask=[])
        overrides["spawn"] = replace(tt.spawn, xy_offset_range=0.20, xy_offset_terrain_mask=[])
    elif args.terrain == "stepping_stones_columns":
        overrides["spawn"] = replace(tt.spawn, xy_offset_range=0.05, xy_offset_terrain_mask=[])
    new_tt = replace(tt, **overrides)

    from rpl_training.config_values.camera import _g1_dynamic_meshes
    cam_term = cfg.camera.terms["warp_depth"]
    params = dict(cam_term.params)
    poses = dict(params["poses"])
    poses["front_depth"] = replace(poses["front_depth"], camera_body_link=CAMERA["body_link"], camera_offset=CAMERA["xyz_m"], camera_rotation=CAMERA["rpy_deg"])
    params.update(
        poses=poses,
        dynamic_meshes=dict(_g1_dynamic_meshes),
        ray_cast_width=240,
        ray_cast_height=135,
        pose_randomization={"enable": True, "translation_min": [-0.010] * 3, "translation_max": [0.010] * 3, "rotation_min_deg": [-1.5] * 3, "rotation_max_deg": [1.5] * 3},
        fov_randomization={"enable": False},
    )
    cfg = replace(cfg, terrain=replace(cfg.terrain, terrain_term=new_tt), camera=replace(cfg.camera, terms={"warp_depth": replace(cam_term, params=params)}))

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
        device = "cuda:0"

        def __init__(self, env):
            self.real = env

        def __getattr__(self, key):
            return getattr(self.real, key)

    def gpu_camera_init(this, config, env):
        camera_init(this, config, CameraEnvProxy(env))

    def gpu_camera_setup(this):
        camera_setup(this)
        mesh = this.env.terrain_manager.get_state("locomotion_terrain").terrain.mesh
        points = wp.array(np.asarray(mesh.vertices, dtype=np.float32), dtype=wp.vec3, device="cuda:0")
        indices = wp.array(np.asarray(mesh.faces, dtype=np.int32).reshape(-1), dtype=wp.int32, device="cuda:0")
        this._terrain_wp_mesh = wp.Mesh(points=points, indices=indices)
        this._terrain_mesh_id = this._terrain_wp_mesh.id

    def gpu_camera_step(this):
        sim = this.env.simulator
        positions = sim._rigid_body_pos.to("cuda:0")
        quaternions = sim._rigid_body_rot.to("cuda:0")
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
        this.sim_device = "cuda:0"
        setup_original(this)
        this.sim_device = "cpu"

    IsaacGym._parse_sim_params = parse
    IsaacGym.setup = setup

    env, _, _ = setup_simulation_environment(cfg, "cpu")
    sim = env.simulator
    term, = env.action_manager._term_instances.values()
    assert abs(float(env.sim_dt) - sim_dt_cfg) < 1e-9, (env.sim_dt, sim_dt_cfg)
    substeps_per_tick = int(term.torques_substep.shape[1])
    assert abs(float(env.dt) - substeps_per_tick * float(env.sim_dt)) < 1e-6, (env.dt, substeps_per_tick, env.sim_dt)
    term.p_gains[[4, 10]] = 45.0

    kp_lo, kp_hi = [float(x) for x in args.kp_range.split(",")]
    kd_lo, kd_hi = [float(x) for x in args.kd_range.split(",")]
    assert 0.50 <= kp_lo <= kp_hi and 0.50 <= kd_lo <= kd_hi
    rng_dr = np.random.default_rng(args.seed + 777)
    kp_scale_all = rng_dr.uniform(kp_lo, kp_hi, size=(n, 29)).astype(np.float32)
    kd_scale_all = rng_dr.uniform(kd_lo, kd_hi, size=(n, 29)).astype(np.float32)
    if term._kp_scale.shape[0] == 1:
        term._kp_scale = term._kp_scale.expand(n, -1).clone()
    if term._kd_scale.shape[0] == 1:
        term._kd_scale = term._kd_scale.expand(n, -1).clone()
    term._kp_scale.copy_(torch.as_tensor(kp_scale_all, dtype=term._kp_scale.dtype, device=term._kp_scale.device))
    term._kd_scale.copy_(torch.as_tensor(kd_scale_all, dtype=term._kd_scale.dtype, device=term._kd_scale.device))

    terrain = env.terrain_manager.get_state("locomotion_terrain")
    geom_hash = hashlib.sha256()
    geom_hash.update(np.asarray(terrain.terrain.mesh.vertices, dtype=np.float32).tobytes())
    geom_hash.update(np.asarray(terrain.terrain.mesh.faces, dtype=np.int32).tobytes())
    terrain._terrain_levels[:] = torch.tensor(levels)
    terrain._terrain_types[:] = torch.tensor(cols)
    terrain.refresh_env_origins()

    for eptr, actor in zip(sim.envs, sim.robot_handles):
        props = sim.gym.get_actor_rigid_shape_properties(eptr, actor)
        for prop in props:
            prop.friction = float(args.static)
        sim.gym.set_actor_rigid_shape_properties(eptr, actor, props)

    dt = float(env.dt)
    steps = round(args.seconds / dt)
    schedule = build_dr_obstacle_schedule(
        n, steps, dt, vx_range=(vx_lo, vx_hi), vx_choices=vx_choices, seed=args.seed, stand_lead_s=args.stand_lead_s
    )
    ref_upper = np.asarray(json.loads(REF_POSE_JSON.read_text())["pose_rad"], dtype=np.float32)

    orig_compute_obs = env._compute_observations
    active, tick = [False], [0]

    def set_commands(step_idx: int) -> None:
        cmd = env.command_manager.commands
        cmd.zero_()
        s = min(step_idx, steps - 1)
        cmd[:, :3] = torch.as_tensor(schedule[s, :, :3], dtype=cmd.dtype, device=cmd.device)
        cmd[:, 4] = torch.as_tensor(1.0 - schedule[s, :, 3], dtype=cmd.dtype, device=cmd.device)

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

    camera = env.camera_manager.get_state("warp_depth")
    baseline_m = np.random.default_rng(args.seed + 455).uniform(0.085, 0.110, size=n).astype(np.float32)
    bank = DepthBank(n, args.seed + 9000, rectangular_occlusion=False)
    student_bank = DepthBank(n, args.seed + 19000, augment=False)
    st_noise_rng = np.random.default_rng(args.seed + 17001)

    oxy_lo, oxy_hi = [float(x) for x in args.odom_xy_scale_range.split(",")]
    orw_sig = tuple(float(x) for x in args.odom_rw_sigma.split(","))
    assert len(orw_sig) == 3
    online = NoisyOdomOnlineSparsePointMaps(
        n,
        dt=dt,
        xy_scale_range=(oxy_lo, oxy_hi),
        rw_sigma=orw_sig,
        seed=args.seed + 8801,
        max_age_s=KEYFRAME_MAX_AGE_S,
    )
    student = PointMapStudentAdapter(
        args.student_ckpt,
        online,
        count=n,
        device="cuda:0",
        cfg_mode=args.cfg_mode,
        cfg_scale=args.cfg_scale,
        det_z0=True,
        default_upper_reference=ref_upper,
        seed=args.seed + 33,
    )

    live = np.ones(n, dtype=bool)
    phase = [0]

    def capture(when: float) -> None:
        camera.step()
        torch.cuda.synchronize()
        camera.capture()
        wp.synchronize_device("cuda:0")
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
    body_indices = [sim.body_names.index(name) for name in mapping["future_body_order"]]
    body_com_offsets = np.stack([fk.com_offsets[name] for name in mapping["future_body_order"]])
    feet = [sim.body_names.index(side + "_ankle_roll_link") for side in ("left", "right")]

    actors, actor_cfg = {}, {}
    for key, dim in (("lower_body", 15), ("upper_body", 14)):
        acfg = getattr(cfg.algo.config.module_dict, "actor_" + key)
        actor_cfg[key] = acfg
        histories = {k: cfg.observation.groups[k].history_length for k in acfg.input_dim}
        actor = setup_ppo_actor_module(env.observation_manager.get_obs_dims(), acfg, dim, 0.8 if dim == 15 else 0.6, "cpu", histories)
        actor.load_state_dict(ckpt["actor_model_state_dict"][key], strict=True)
        actors[key] = actor.eval()

    limits = npcopy(sim.hard_dof_pos_limits)
    defaults = npcopy(env.default_dof_pos)
    if defaults.shape[0] == 1:
        defaults = np.repeat(defaults, n, axis=0)
    scales = npcopy(term.action_scales)
    last_target = defaults.copy()
    initial = npcopy(sim.robot_root_states)
    x0, y0 = initial[:, 0].copy(), initial[:, 1].copy()
    goal_dist = 2.5 if args.terrain == "stepping_stones_columns" else 3.0
    goal_reached = np.zeros(n, dtype=bool)
    maximum = np.zeros(n)
    step_max = np.zeros(n)
    min_height = np.full(n, 1e6)
    distance = np.zeros(n)
    terminated = np.zeros(n, bool)
    post = {}
    samples = [{} for _ in range(n)]

    dagger_rng = np.random.default_rng(args.seed + 5150)
    dagger_mode = ["teacher"] * n
    dagger_rem = [20] * n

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
        post["root"] = npcopy(sim.robot_root_states)
        post["bad"] = npcopy(this.reset_buf).astype(bool)
        post["height"] = npcopy(terrain.base_heights).reshape(-1)
        post["physics_q_pre"] = npcopy(term.dof_pos_substep)
        post["physics_dq_pre"] = npcopy(term.dof_vel_substep)
        post["physics_tau_applied"] = npcopy(term.torques_substep)
        post["physics_q_target_applied"] = npcopy(term.delayed_target_substep)
        progress = post["root"][:, 0] - x0
        lateral = post["root"][:, 1] - y0
        goal_reached[:] |= live & (progress >= goal_dist) & (np.abs(lateral) <= 3.5)
        min_height[live] = np.minimum(min_height[live], post["height"][live])
        distance[live] = progress[live]
        terminated[live] |= post["bad"][live]
        live[:] &= ~post["bad"]

    env._check_termination = types.MethodType(check, env)

    pushes = []
    rng_push = np.random.default_rng(args.seed + 404)
    if args.push and args.terrain != "stepping_stones_columns":
        for eid in rng_push.permutation(n)[: round(0.35 * n)]:
            when_p = float(rng_push.uniform(3.0, 5.0))
            for _ in range(int(rng_push.integers(1, 3))):
                if when_p > args.seconds - 2.5:
                    break
                ang = float(rng_push.uniform(-math.pi, math.pi))
                mag = float(rng_push.uniform(0.45, 1.10))
                pushes.append(dict(env=int(eid), step=round(when_p / dt), delta_v=[mag * math.cos(ang), mag * math.sin(ang), 0.0], applied=False))
                when_p += float(rng_push.uniform(2.5, 6.0))

    capture(0.0)
    if hasattr(term, "_substep_delay_line"):
        delattr(term, "_substep_delay_line")
    active[0] = True
    kp = npcopy(term.p_gains)
    kd = npcopy(term.d_gains)
    effort_limits = npcopy(env.torque_limits)
    metadata = dict(
        schema_version=SCHEMA_VERSION_V2_1,
        stage="sim2real_dr_dagger_stage2",
        state_dim=114,
        action_dim=29,
        joint_names=list(sim.dof_names),
        body_names=mapping["future_body_order"],
        control_dt=dt,
        physics_dt=float(env.sim_dt),
        depth_rate_hz=30,
        depth_delay_s=1 / 30,
        depth_units="millimetres",
        depth_array_order="time,height54,width96",
        last_action_semantics="previous desired absolute PD target rad (lt_fixed)",
        lt_fixed=True,
        keyframe_max_age_s=list(KEYFRAME_MAX_AGE_S),
        keyframe_age_semantics="capture_span checked against KEYFRAME_MAX_AGE_S; consumption_age recorded unclipped",
        vx_range=[vx_lo, vx_hi],
        kp_range=[kp_lo, kp_hi],
        kd_range=[kd_lo, kd_hi],
        odom_non_recursive=True,
        odom_xy_scale_range=[oxy_lo, oxy_hi],
        odom_rw_sigma=list(orw_sig),
        default_joint_pos=defaults[0],
        action_scales=scales,
        hard_joint_limits=limits,
        pd_kp=kp,
        pd_kd=kd,
        effort_limits_Nm=effort_limits,
        physics_substeps_per_control_step=int(substeps_per_tick),
        physics_array_layout=f"control_time,substep{substeps_per_tick},joint29",
        fifo_init_semantics="prefill_with_first_recorded_desired_action",
        delay_substeps=int(delay_k_actual),
        action_delay_s=float(actual_delay_ms / 1000.0),
        action_delay_ms=float(actual_delay_ms),
        action_delay_target_ms=float(target_delay_ms),
        action_delay_legacy_200hz_substeps=(None if args.action_delay_ms is not None else int(args.delay_substeps)),
        future_state_offset_steps=1,
        depth_reason_names=DEPTH_REASON_NAMES,
        camera_pose_sha256=CAMERA_POSE_SHA,
        d455_fov_mask=True,
        clean_depth_bank=True,
        ref_locked=True,
        dagger_recovery=True,
        capture_recipe=f"sim2real_dr_dagger_{args.terrain}",
        cfg_mode=str(args.cfg_mode),
        cfg_scale=float(args.cfg_scale),
        det_z0=True,
        student_checkpoint=str(student_ckpt_path),
        student_ckpt_sha256=student_sha256,
        teacher_checkpoint=str(teacher_path),
        teacher_ckpt_sha256=teacher_sha256,
        terrain_geometry_sha256=geom_hash.hexdigest(),
    )

    try:
        with torch.inference_mode():
            for step in range(steps):
                tick[0] = step
                when = step * dt
                was_live = live.copy()
                step_max[:] = 0.0
                set_commands(step)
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
                force4, contact_points, contact_count = contacts.read()
                velocity, velocity_valid, _ = estimator.update(kin, angular, contact_points)
                vel_in = np.where(velocity_valid[:, None], velocity, 0.0)
                footpos, footvel, footrot = [], [], []
                for side in ("left", "right"):
                    name = side + "_ankle_roll_link"
                    pos, vel = fk.point(kin, name, fk.sole_offsets[side])
                    footpos.append(pos)
                    footvel.append(vel)
                    footrot.append(R @ kin[1][name])
                footpos = np.stack(footpos, axis=1)
                footvel = np.stack(footvel, axis=1)
                footrot = np.stack(footrot, axis=1)
                hands = np.stack([kin[0][side + "_wrist_yaw_link"] for side in ("left", "right")], axis=1)
                state114 = np.concatenate([q, dq, gravity, vel_in, angular, last_target, footpos.reshape(n, 6), footvel.reshape(n, 6), hands.reshape(n, 6)], axis=1).astype(np.float32)

                for eid in np.flatnonzero(was_live):
                    online.record_pose(eid, step, root[eid, 3:7], q[eid], footpos[eid], footvel[eid])
                    online.update(eid, student_bank.data[eid], when)
                    snap = getattr(online.trackers[eid], "last_clock_snapshot", None)
                    if snap and snap.get("selected_frame_ids") is not None:
                        c_ids = np.asarray(snap["selected_frame_ids"], dtype=np.int64)
                        c_span = np.asarray(snap["capture_span_s"], dtype=np.float32)
                        c_age = np.asarray(snap["consumption_age_s"], dtype=np.float32)
                        c_tlat = np.float32(snap["latest_transport_latency_s"])
                    else:
                        c_ids = np.full(4, -1, dtype=np.int64)
                        c_span = np.full(4, -1.0, dtype=np.float32)
                        c_age = np.full(4, -1.0, dtype=np.float32)
                        c_tlat = np.float32(-1.0)
                    samples[eid].setdefault("student_consumed_keyframe_indices", []).append(c_ids)
                    samples[eid].setdefault("student_consumed_capture_span_s", []).append(c_span)
                    samples[eid].setdefault("student_consumed_consumption_age_s", []).append(c_age)
                    samples[eid].setdefault("student_consumed_transport_latency_s", []).append(c_tlat)

                actions = []
                for key in ("lower_body", "upper_body"):
                    packed = torch.cat([obs[k] for k in actor_cfg[key].input_dim], dim=1)
                    actions.append(actors[key].act_inference({"actor_obs": packed}))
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
                        dagger_mode[eid] = "teacher"
                        use_student[eid] = False
                    else:
                        unsafe = base_h[eid] < 0.54 or tilt_deg[eid] > 14.0
                        if unsafe and (dagger_mode[eid] == "student" or dagger_rem[eid] <= 0):
                            dagger_mode[eid] = "teacher"
                            dagger_rem[eid] = int(dagger_rng.integers(70, 82))
                        elif dagger_rem[eid] <= 0:
                            if dagger_mode[eid] == "teacher":
                                dagger_mode[eid] = "student"
                                dagger_rem[eid] = int(dagger_rng.integers(45, 91))
                            else:
                                dagger_mode[eid] = "teacher"
                                dagger_rem[eid] = int(dagger_rng.integers(70, 82))
                        use_student[eid] = (dagger_mode[eid] == "student")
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
                    height_scan=npcopy(obs["perception_obs"]).reshape(n, 16, 10),
                    ref_upper_dof=np.tile(ref_upper, (n, 1)),
                )
                for eid in np.flatnonzero(was_live):
                    indices, ages, _ = bank.select(eid, when)
                    for k, v in frame.items():
                        samples[eid].setdefault(k, []).append(v[eid].copy())
                    samples[eid].setdefault("depth_selected_indices", []).append(indices)
                    samples[eid].setdefault("depth_selected_age", []).append(ages)

                for ev in pushes:
                    eid = ev["env"]
                    if step == ev["step"] and was_live[eid]:
                        sim.robot_root_states[eid, 7:10] += torch.tensor(ev["delta_v"])
                        sim.set_actor_root_state_tensor_robots(torch.tensor([eid]), sim.robot_root_states[eid : eid + 1])
                        ev["applied"] = True

                obs, _, _, _ = env.step({"actions": torch.as_tensor(exec_raw, dtype=torch.float32)})
                for eid in np.flatnonzero(was_live):
                    for k in ("physics_q_pre", "physics_dq_pre", "physics_tau_applied", "physics_q_target_applied"):
                        samples[eid].setdefault(k, []).append(post[k][eid].copy())
                    samples[eid].setdefault("joint_limit_excess_physics", []).append(np.float32(step_max[eid]))
                # lt_fixed: desired executed PD target (before substep delay)
                last_target = exec_target.copy()
                if not live.any():
                    break

        jobs = []
        for eid in range(n):
            length = len(samples[eid].get("state", []))
            if length < 35:
                continue
            a = {k: np.asarray(v) for k, v in samples[eid].items()}
            success = bool(live[eid] and length == steps and goal_reached[eid] and min_height[eid] >= 0.35 and maximum[eid] <= math.radians(10.0))
            if not success:
                continue
            kp_eff = kp * kp_scale_all[eid]
            kd_eff = kd * kd_scale_all[eid]
            unclipped = kp_eff[None, None, :] * (a["physics_q_target_applied"] - a["physics_q_pre"]) - kd_eff[None, None, :] * a["physics_dq_pre"]
            assert np.allclose(np.clip(unclipped, -effort_limits, effort_limits), a["physics_tau_applied"], atol=5e-4)
            a["physics_tau_saturated"] = (np.abs(unclipped) > effort_limits).astype(np.uint8)
            framevalid = (a["depth_selected_indices"] >= 0).all(1) & (a["joint_limit_excess_physics"] <= math.radians(10.0))
            teacher_exec = a["student_executed"] == 0
            window = np.zeros(length, dtype=bool)
            for t in range(9, max(9, length - 20)):
                if teacher_exec[t : t + 20].all() and framevalid[t : t + 20].all():
                    window[t] = True
            if int(window.sum()) == 0 or float(a["student_executed"].mean()) < 0.05:
                continue
            a["train_window_valid"] = window.astype(np.uint8)
            sparse_audit = compute_episode_sparse_keyframes(
                a["root_pos"],
                a["time"],
                bank.data[eid]["depth_time"],
                bank.data[eid]["depth_available_time"],
                dt,
                KEYFRAME_MAX_AGE_S,
            )
            clocks_ep = sparse_audit["clocks"]
            a["sparse_keyframe_indices"] = sparse_audit["selected"].astype(np.int64)
            a["sparse_capture_span_s"] = clocks_ep["capture_span_s"].astype(np.float32)
            a["sparse_consumption_age_s"] = clocks_ep["consumption_age_s"].astype(np.float32)
            a["sparse_latest_transport_latency_s"] = clocks_ep["latest_transport_latency_s"].astype(np.float32)
            valid_sp = (sparse_audit["selected"] >= 0).all(axis=1)
            max_kf_capture_span_obs = float(clocks_ep["capture_span_s"][valid_sp].max()) if np.any(valid_sp) else 0.0
            max_kf_consumption_obs = float(clocks_ep["consumption_age_s"][valid_sp].max()) if np.any(valid_sp) else 0.0
            max_latest_trans_lat_obs = float(clocks_ep["latest_transport_latency_s"][valid_sp].max()) if np.any(valid_sp) else 0.0
            max_latest_cons_age_obs = float(clocks_ep["latest_consumption_age_s"][valid_sp].max()) if np.any(valid_sp) else 0.0
            kf_age_violations = int(sparse_audit["capture_span_violations"])
            cons_ids = a.get("student_consumed_keyframe_indices")
            if cons_ids is not None and len(cons_ids) == len(a["sparse_keyframe_indices"]):
                both_valid = (a["sparse_keyframe_indices"] >= 0).all(axis=1) & (cons_ids >= 0).all(axis=1)
                st_clean_mismatch_ticks = int(np.sum(np.any(a["sparse_keyframe_indices"][both_valid] != cons_ids[both_valid], axis=1)))
                st_clean_mismatch_frac = float(st_clean_mismatch_ticks / max(1, int(both_valid.sum())))
            else:
                st_clean_mismatch_ticks = 0
                st_clean_mismatch_frac = 0.0

            info = dict(
                metadata,
                episode_id=f"{args.output.name}_env{eid:03d}",
                terrain_type=args.terrain,
                terrain_level=int(levels[eid]),
                terrain_seed=int(args.seed),
                split=args.split,
                length=length,
                success=True,
                distance_m=float(distance[eid]),
                joint_limit_excess_rad=float(maximum[eid]),
                route_goal_reached=bool(goal_reached[eid]),
                kp_scale=kp_scale_all[eid],
                kd_scale=kd_scale_all[eid],
                pd_kp_effective=kp_eff,
                pd_kd_effective=kd_eff,
                actual_torque_saturation_fraction=float(a["physics_tau_saturated"].mean()),
                student_executed_fraction=float(a["student_executed"].mean()),
                friction_static=args.static,
                friction_dynamic=args.dynamic,
                max_keyframe_capture_span_s_observed=max_kf_capture_span_obs,
                max_latest_frame_transport_latency_s=max_latest_trans_lat_obs,
                max_latest_frame_consumption_age_s=max_latest_cons_age_obs,
                max_keyframe_consumption_age_s_observed=max_kf_consumption_obs,
                keyframe_capture_span_violations=kf_age_violations,
                max_keyframe_age_s_observed=max_kf_consumption_obs,
                keyframe_age_violations=kf_age_violations,
                student_vs_clean_keyframe_mismatch_ticks=st_clean_mismatch_ticks,
                student_vs_clean_keyframe_mismatch_frac=st_clean_mismatch_frac,
            )
            info = {k: (v.tolist() if isinstance(v, np.ndarray) else v) for k, v in info.items()}
            jobs.append((args.output / f"episode_{eid:03d}.h5", a, bank.data[eid], info))

        def _extra_check(ep_path: Path) -> None:
            import h5py
            with h5py.File(ep_path, "r") as f:
                assert np.all(f["depth"][:][f["depth_valid"][:] == 0] == 2000)
                assert f.attrs["camera_pose_sha256"] == CAMERA_POSE_SHA

        def _write(job):
            path, arrays, depth_d, info = job
            return save_episode_compat(path, arrays, depth_d, info, dagger=True, extra_validator=_extra_check)

        with ThreadPoolExecutor(max_workers=4) as pool:
            receipts = list(pool.map(_write, jobs))
        summary = dict(
            terrain=args.terrain,
            split=args.split,
            seed=args.seed,
            physics_dt=float(env.sim_dt),
            control_dt=dt,
            physics_substeps_per_control_step=int(substeps_per_tick),
            delay_substeps=int(delay_k_actual),
            action_delay_ms=float(actual_delay_ms),
            action_delay_target_ms=float(target_delay_ms),
            cfg_mode=str(args.cfg_mode),
            cfg_scale=float(args.cfg_scale),
            det_z0=True,
            lt_fixed=True,
            keyframe_max_age_s=list(KEYFRAME_MAX_AGE_S),
            max_keyframe_capture_span_s_observed=max((float(j[3]["max_keyframe_capture_span_s_observed"]) for j in jobs), default=0.0),
            max_latest_frame_transport_latency_s=max((float(j[3]["max_latest_frame_transport_latency_s"]) for j in jobs), default=0.0),
            max_latest_frame_consumption_age_s=max((float(j[3]["max_latest_frame_consumption_age_s"]) for j in jobs), default=0.0),
            max_keyframe_consumption_age_s_observed=max((float(j[3]["max_keyframe_consumption_age_s_observed"]) for j in jobs), default=0.0),
            keyframe_capture_span_violations=sum(int(j[3]["keyframe_capture_span_violations"]) for j in jobs),
            student_vs_clean_keyframe_mismatch_ticks=sum(int(j[3]["student_vs_clean_keyframe_mismatch_ticks"]) for j in jobs),
            teacher_checkpoint=str(teacher_path),
            teacher_ckpt_sha256=teacher_sha256,
            student_checkpoint=str(student_ckpt_path),
            student_ckpt_sha256=student_sha256,
            qualified=len(receipts),
            num_envs=n,
            train_windows=sum(x["train_windows"] for x in receipts),
            elapsed_s=round(time.time() - started, 1),
            files=receipts,
        )
        core.write_json(args.output / "recording_summary.json", summary)
        print("DAGGER_OK", json.dumps({k: v for k, v in summary.items() if k != "files"}), flush=True)
    finally:
        sim.gym.destroy_sim(sim.sim)


if __name__ == "__main__":
    main()
