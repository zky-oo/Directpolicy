"""R6D 500 Hz / 2 ms Onboard-Aligned All-Terrain DAgger Collector (deploy_vy0 incremental v2).

Independent derived copy of ``collect_r6e_fix.py`` for strict vy=0 incremental
collection. Control chain / student / 7 teachers / DR / safety-recovery / axis
isolation / H5 schema are intentionally unchanged; schedule generation is
switched to ``build_deploy_vy0_schedule`` and saved H5 files additionally
persist ``terminated`` (bool), ``planned_steps`` (int), and
``schedule_family='deploy_vy0'``.

Key alignment fixes over legacy R6/R6B 200 Hz collectors:
  - 500 Hz physics (sim_dt=0.002), 50 Hz policy (control_decimation=10), 10 substeps/tick
  - Exact onboard_r2.py delay queue (delay_ticks=(5*d+1)//2), 2 ms slew (0.030/0.014),
    and project_pd_target() position-space effort/limit projection
  - NO q +/- 0.78 clamp on student! Both student & teacher executed_action (desired_
    history written into state[1:, 67:96]) are clamped to [h_lower, h_upper]
    (hard limits inset 0.025 + arm clamp ref_upper +/- 0.20), BEFORE slew/PD projection
  - Pre-create GPU PhysX foot-only L/R friction injection via r6d_friction.py
    (get/set_asset_rigid_shape_properties inside _process_rigid_shape_props BEFORE create_actor)
    with matched ground static >= dynamic and BOTH post-create and post-reset readbacks
  - 25% nominal (eid % 4 == 0) + 75% broad bounded DR
  - Independent staggered teacher takeover for dense full-4-tick student -> 20-tick teacher windows
  - Saves full (T, 10, 29) substep arrays & per-joint audit metadata validated by r6d_io.py
"""

from __future__ import annotations

import argparse
from collections import Counter, deque
from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
import hashlib
import json
import math
from pathlib import Path
import sys
import time
import types

for _p in (
    "/data/g1_stairs_work/r6_allterrain_20261219/r6e_fix/scripts",
    "/data/g1_stairs_work/r6_allterrain_20261219/r6e/scripts",
    "/data/g1_stairs_work/r6_allterrain_20261219/r6d/scripts",
    "/data/g1_stairs_work/r6_allterrain_20261219/r6b/scripts",
    "/data/g1_stairs_work/il_r2_20261215/scripts",
    "/data/g1_stairs_work/multiskill_20261206/scripts",
    "/data/g1_stairs_work/g1_waist_d455_20261201",
    "/data/g1_stairs_work/ref_runtime/reference/teacher_screening",
    "/data/g1_stairs_work/ref_runtime/reference/teacher_recording_v2",
    "/data/g1_stairs_work/ref_runtime",
    "/data/g1_stairs_work/ref_runtime/thirdparty/holosoma/src/holosoma",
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
from collect_multiskill_depth import (
    assign_exclusive_tiles,
    body_motion,
    build_flat_schedule,
    build_obstacle_schedule,
    flat_qualified,
    npcopy,
)
from collect_r6b_stairs_down import apply_teacher_mass_com_dr, build_r6b_stairs_schedule
from pointmap_student_runtime import OnlineSparsePointMaps, PointMapStudentAdapter
from onboard_r2 import install_onboard_eval_delay
from r6d_friction import (
    INJECTION_MODE,
    precreate_foot_friction_hook,
    verify_precreate_and_postreset,
)
from r6e_io import save_and_validate_r6e_episode
from r6e_fix_monitor import BodyFrameAxisMonitor, signed_lead_allowed_mask
from r6e_fix_recovery import (
    audit_teacher_pre_vs_post_clamp,
    build_local_recovery_window_mask,
    enrich_trigger_events_with_recovery,
    isolate_unqualified_teacher_axis_windows,
)
from r6e_fix_schedules import build_counterfactual_vy_schedule, build_paired_cmd_response_schedule
from r6e_fix_schedules_vy0 import build_deploy_vy0_schedule, summarize_schedule_coverage

REPO = Path("/data/g1_stairs_work/ref_runtime")
REF_POSE_JSON = Path("/data/g1_stairs_work/g1_reference_continuity_20261121/reference_pose.json")
ACCEPTED_DIR = Path("/data/g1_stairs_work/multiskill_20261206/teachers/accepted")
URDF_PATH = REPO / "thirdparty/holosoma/src/holosoma/holosoma/data/robots/g1/g1_29dof_rev_1_0.urdf"
MAPPING_PATH = REPO / "teacher_screening/body_joint_mapping.json"
DEFAULT_STUDENT_CKPT = Path("/data/g1_stairs_work/r6_allterrain_20261219/r6c_r1/train/student_final.pt")

ARM_CLAMP_RAD = 0.20
TERRAIN_CHOICES = (
    "stairs_down",
    "stairs_up",
    "slopes",
    "gap",
    "low_platforms",
    "stepping_stones_columns",
    "flat",
)


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _teacher_path_for(terrain: str, override: Path | None) -> Path:
    if override is not None:
        return override.resolve()
    if terrain == "flat":
        return (ACCEPTED_DIR / "stairs_up.pt").resolve()
    if terrain == "low_platforms":
        v3 = ACCEPTED_DIR / "low_platforms_v3.pt"
        return v3.resolve() if v3.exists() else (ACCEPTED_DIR / "low_platforms.pt").resolve()
    return (ACCEPTED_DIR / f"{terrain}.pt").resolve()


def _build_schedule(
    terrain: str, n: int, steps: int, dt: float, vx_choices: list[float], seed: int
) -> tuple[np.ndarray, list[str], list[float]]:
    return build_deploy_vy0_schedule(terrain, n, steps, dt, vx_choices, seed, stand_lead_s=0.3)

def _sample_dr_params(
    n: int,
    seed: int,
    *,
    kp_lo: float,
    kp_hi: float,
    kd_lo: float,
    kd_hi: float,
    lm_lo: float,
    lm_hi: float,
    pm_lo: float,
    pm_hi: float,
    cx_r: float,
    cy_r: float,
    cz_r: float,
    mu_lo: float,
    mu_hi: float,
    nominal_frac_every: int = 4,
) -> dict[str, np.ndarray]:
    rng = np.random.default_rng(seed + 777)
    is_nominal = np.asarray([(eid % nominal_frac_every) == 0 for eid in range(n)], dtype=bool)
    kp_scale = rng.uniform(kp_lo, kp_hi, size=(n, 29)).astype(np.float32)
    kd_scale = rng.uniform(kd_lo, kd_hi, size=(n, 29)).astype(np.float32)
    link_scale = rng.uniform(lm_lo, lm_hi, size=n).astype(np.float32)
    pelvis_dm = rng.uniform(pm_lo, pm_hi, size=n).astype(np.float32)
    com_xyz = np.stack([
        rng.uniform(-cx_r, cx_r, size=n),
        rng.uniform(-cy_r, cy_r, size=n),
        rng.uniform(-cz_r, cz_r, size=n),
    ], axis=1).astype(np.float32)
    mu_left = rng.uniform(mu_lo, mu_hi, size=n).astype(np.float32)
    mu_right = rng.uniform(mu_lo, mu_hi, size=n).astype(np.float32)

    # Exact 25% nominal cohort (eid % 4 == 0)
    kp_scale[is_nominal] = 1.0
    kd_scale[is_nominal] = 1.0
    link_scale[is_nominal] = 1.0
    pelvis_dm[is_nominal] = 0.0
    com_xyz[is_nominal] = 0.0
    mu_left[is_nominal] = 1.0
    mu_right[is_nominal] = 1.0

    return {
        "is_nominal": is_nominal,
        "kp_scale": kp_scale,
        "kd_scale": kd_scale,
        "link_scale": link_scale,
        "pelvis_dm": pelvis_dm,
        "com_xyz": com_xyz,
        "mu_left": mu_left,
        "mu_right": mu_right,
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--terrain", choices=TERRAIN_CHOICES, required=True)
    ap.add_argument("--output", type=Path, required=True)
    ap.add_argument("--student-ckpt", type=Path, default=DEFAULT_STUDENT_CKPT)
    ap.add_argument("--teacher-ckpt", type=Path, default=None)
    ap.add_argument("--num-envs", type=int, default=32)
    ap.add_argument("--seed", type=int, required=True)
    ap.add_argument("--seconds", type=float, default=None)
    ap.add_argument("--levels", type=str, default=None)
    ap.add_argument("--delay-substeps", type=int, default=5, choices=(4, 5, 6))
    ap.add_argument("--ground-static", type=float, required=True)
    ap.add_argument("--ground-dynamic", type=float, required=True)
    ap.add_argument("--foot-mu-range", type=str, default="0.45,1.15")
    ap.add_argument("--kp-range", type=str, default="0.95,1.04")
    ap.add_argument("--kd-range", type=str, default="0.95,1.06")
    ap.add_argument("--link-mass-range", type=str, default="0.9,1.2")
    ap.add_argument("--pelvis-mass-range", type=str, default="-1.0,3.0")
    ap.add_argument("--com-xyz-range", type=str, default="0.025,0.05,0.05")
    ap.add_argument("--push-vel", type=float, default=None)
    ap.add_argument("--push-interval", type=str, default="3.0,5.0")
    ap.add_argument("--cfg-mode", type=str, default="off")
    ap.add_argument("--cfg-scale", type=float, default=1.0)
    ap.add_argument("--min-student-frac", type=float, default=0.10)
    ap.add_argument("--split", type=str, default="train")
    ap.add_argument("--schedule-mode", choices=("legacy_r6d", "r6e_mixed"), default="r6e_mixed")
    ap.add_argument("--keep-local-recovery-from-failed", action="store_true")
    ap.add_argument("--source-group-prefix", type=str, default="r6e_fix")
    ap.add_argument("--actor-mode", choices=("dagger", "teacher_only", "student_only"), default="dagger")
    ap.add_argument("--schedule-kind", choices=("deploy_vy0", "paired_panel", "cf_vy_pos", "cf_vy_zero", "cf_vy_neg"), default="deploy_vy0")
    ap.add_argument("--diag-json", type=Path, default=None)
    args = ap.parse_args()

    assert args.ground_static + 1e-9 >= args.ground_dynamic > 0.0, (
        f"Require ground_static >= ground_dynamic > 0, got {args.ground_static}, {args.ground_dynamic}"
    )
    if args.output.exists() and any(args.output.iterdir()):
        raise FileExistsError(f"Output directory is not empty: {args.output}")
    args.output.mkdir(parents=True, exist_ok=True)
    started = time.time()

    is_flat = args.terrain == "flat"
    if args.seconds is None:
        args.seconds = 10.5 if is_flat else (
            15.0 if args.terrain in ("low_platforms", "stepping_stones_columns") else 14.0
        )
    if args.push_vel is None:
        args.push_vel = 0.20 if is_flat else (0.15 if args.terrain == "stepping_stones_columns" else 0.25)

    goal_dist = 0.0 if is_flat else (2.5 if args.terrain == "stepping_stones_columns" else 3.0)
    delay_ticks = (5 * int(args.delay_substeps) + 1) // 2
    action_delay_ms = int(delay_ticks * 2)

    teacher_path = _teacher_path_for(args.terrain, args.teacher_ckpt)
    student_ckpt_path = args.student_ckpt.resolve()
    student_sha = _sha256_file(student_ckpt_path)
    teacher_sha = _sha256_file(teacher_path)

    install_wave2_terrains()
    ckpt = torch.load(teacher_path, map_location="cpu", weights_only=True)
    n = int(args.num_envs)
    if args.levels:
        level_pool = sorted({int(x) for x in args.levels.split(",")})
    elif is_flat:
        level_pool = [0]
    elif args.terrain == "stepping_stones_columns":
        level_pool = [1, 2, 3, 4, 5, 6]
    else:
        level_pool = [2, 3, 4, 5, 6, 7, 8, 9]

    if is_flat:
        levels = [0] * n
        cols = [0] * n
        num_cols = 1
    else:
        levels, cols, num_cols = assign_exclusive_tiles(n, level_pool, args.seed)

    if args.terrain == "stairs_up":
        vx_choices = [0.35, 0.45, 0.55, 0.65]
    elif args.terrain == "stairs_down":
        vx_choices = [0.35, 0.45, 0.55, 0.60]
    elif args.terrain == "stepping_stones_columns":
        vx_choices = [0.35, 0.45, 0.55]
    elif args.terrain in ("gap", "low_platforms"):
        vx_choices = [0.40, 0.50, 0.60]
    else:
        vx_choices = [0.35, 0.50, 0.65]

    kp_lo, kp_hi = [float(x) for x in args.kp_range.split(",")]
    kd_lo, kd_hi = [float(x) for x in args.kd_range.split(",")]
    lm_lo, lm_hi = [float(x) for x in args.link_mass_range.split(",")]
    pm_lo, pm_hi = [float(x) for x in args.pelvis_mass_range.split(",")]
    cx_r, cy_r, cz_r = [float(x) for x in args.com_xyz_range.split(",")]
    mu_lo, mu_hi = [float(x) for x in args.foot_mu_range.split(",")]
    dr = _sample_dr_params(
        n, args.seed,
        kp_lo=kp_lo, kp_hi=kp_hi, kd_lo=kd_lo, kd_hi=kd_hi,
        lm_lo=lm_lo, lm_hi=lm_hi, pm_lo=pm_lo, pm_hi=pm_hi,
        cx_r=cx_r, cy_r=cy_r, cz_r=cz_r, mu_lo=mu_lo, mu_hi=mu_hi,
    )

    ns = argparse.Namespace(
        repo=REPO,
        terrain="stairs_up" if is_flat else args.terrain,
        num_envs=n,
        seed=args.seed,
        seconds=args.seconds,
        vx=vx_choices[0],
        friction_static=args.ground_static,
        friction_dynamic=args.ground_dynamic,
    )
    cfg = core.add_clean_camera(core.configure(ckpt, ns))
    tt = cfg.terrain.terrain_term
    if is_flat:
        from holosoma.config_types.terrain import MeshType
        new_tt = replace(
            tt,
            mesh_type=MeshType.PLANE,
            curriculum=False,
            terrain_config={},
            max_init_terrain_level=0,
            static_friction=float(args.ground_static),
            dynamic_friction=float(args.ground_dynamic),
        )
    else:
        overrides = dict(
            num_rows=10,
            num_cols=num_cols,
            terrain_config={args.terrain: 1.0},
            static_friction=float(args.ground_static),
            dynamic_friction=float(args.ground_dynamic),
        )
        if args.terrain == "gap":
            overrides.update(gap_size_max=0.60, gap_depth_range=[0.4, 1.0], raw_base_height_terrain_mask=["gap"])
        elif args.terrain == "low_platforms":
            overrides.update(spacing_size=1.0, raw_base_height_terrain_mask=[])
            overrides["spawn"] = replace(tt.spawn, xy_offset_range=0.20, xy_offset_terrain_mask=[])
        elif args.terrain == "stepping_stones_columns":
            overrides["spawn"] = replace(tt.spawn, xy_offset_range=0.05, xy_offset_terrain_mask=[])
        new_tt = replace(tt, **overrides)

    from rpl_training.config_values.camera import _g1_dynamic_meshes
    cam_term = cfg.camera.terms["warp_depth"]
    params = dict(cam_term.params)
    poses = dict(params["poses"])
    poses["front_depth"] = replace(
        poses["front_depth"],
        camera_body_link=CAMERA["body_link"],
        camera_offset=CAMERA["xyz_m"],
        camera_rotation=CAMERA["rpy_deg"],
    )
    params.update(
        poses=poses,
        dynamic_meshes=dict(_g1_dynamic_meshes),
        ray_cast_width=240,
        ray_cast_height=135,
        pose_randomization={
            "enable": True,
            "translation_min": [-0.010] * 3,
            "translation_max": [0.010] * 3,
            "rotation_min_deg": [-1.5] * 3,
            "rotation_max_deg": [1.5] * 3,
        },
        fov_randomization={"enable": False},
    )
    # 500 Hz physics / 50 Hz policy (exact onboard_r2.py alignment)
    cfg = replace(
        cfg,
        simulator=replace(
            cfg.simulator,
            config=replace(
                cfg.simulator.config,
                sim=replace(cfg.simulator.config.sim, fps=500, control_decimation=10),
            ),
        ),
        terrain=replace(cfg.terrain, terrain_term=new_tt),
        camera=replace(cfg.camera, terms={"warp_depth": replace(cam_term, params=params)}),
    )

    from holosoma.utils.sim_utils import setup_simulation_environment, setup_simulator_imports
    setup_simulator_imports(cfg)
    import warp as wp
    from holosoma.managers.camera.terms.warp_depth import WarpDepthCamera
    from holosoma.managers.action.terms.joint_control import JointPositionActionTerm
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
        ts = this.env.terrain_manager.get_state("locomotion_terrain")
        mesh = getattr(getattr(ts, "terrain", None), "mesh", None)
        if mesh is None:
            # Plane ground mesh for Warp depth ray-cast on flat terrain
            verts = np.array([[-100.0, -100.0, 0.0], [100.0, -100.0, 0.0], [100.0, 100.0, 0.0], [-100.0, 100.0, 0.0]], dtype=np.float32)
            faces = np.array([0, 1, 2, 0, 2, 3], dtype=np.int32)
        else:
            verts = np.asarray(mesh.vertices, dtype=np.float32)
            faces = np.asarray(mesh.faces, dtype=np.int32).reshape(-1)
        points = wp.array(verts, dtype=wp.vec3, device="cuda:0")
        indices = wp.array(faces, dtype=wp.int32, device="cuda:0")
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
        assert this.device == "cpu" and this.sim_params.physx.use_gpu
        this.sim_device = "cpu"

    IsaacGym._parse_sim_params = parse
    IsaacGym.setup = setup

    # Install exact onboard_r2.py 500 Hz / 2 ms delay + slew + project_pd_target harness
    install_onboard_eval_delay()

    # Pre-create GPU PhysX foot-only L/R friction injection BEFORE create_envs()
    with precreate_foot_friction_hook(IsaacGym, dr["mu_left"], dr["mu_right"]) as hook_state:
        env, _, _ = setup_simulation_environment(cfg, "cpu")

    sim = env.simulator
    term, = env.action_manager._term_instances.values()
    assert abs(float(env.sim_dt) - 0.002) < 1e-6, f"Expected 2 ms sim_dt, got {env.sim_dt}"
    assert abs(float(env.dt) - 0.020) < 1e-6, f"Expected 20 ms control_dt, got {env.dt}"
    assert [sim.dof_names[i] for i in (4, 10)] == ["left_ankle_pitch_joint", "right_ankle_pitch_joint"]
    term.p_gains[[4, 10]] = 45.0

    # Verify post-create (before reset_all) friction readback
    post_create_fric = verify_precreate_and_postreset(
        sim, hook_state, env=env,
        ground_static=args.ground_static, ground_dynamic=args.ground_dynamic,
    )

    if term._kp_scale.shape[0] == 1:
        term._kp_scale = term._kp_scale.expand(n, -1).clone()
    if term._kd_scale.shape[0] == 1:
        term._kd_scale = term._kd_scale.expand(n, -1).clone()
    term._kp_scale.copy_(torch.as_tensor(dr["kp_scale"], dtype=term._kp_scale.dtype, device=term._kp_scale.device))
    term._kd_scale.copy_(torch.as_tensor(dr["kd_scale"], dtype=term._kd_scale.dtype, device=term._kd_scale.device))

    terrain = env.terrain_manager.get_state("locomotion_terrain")
    geom_hash = hashlib.sha256()
    tmesh = getattr(getattr(terrain, "terrain", None), "mesh", None)
    if tmesh is not None:
        geom_hash.update(np.asarray(tmesh.vertices, dtype=np.float32).tobytes())
        geom_hash.update(np.asarray(tmesh.faces, dtype=np.int32).tobytes())
    else:
        geom_hash.update(b"holosoma_plane_flat_r6d")

    plane_mesh_xy_bounds = None
    if not is_flat:
        terrain._terrain_levels[:] = torch.tensor(levels)
        terrain._terrain_types[:] = torch.tensor(cols)
        terrain.refresh_env_origins()
    else:
        grid_cols = max(1, math.ceil(math.sqrt(n)))
        grid_rows = max(1, math.ceil(n / grid_cols))
        origins = np.zeros((n, 3), dtype=np.float32)
        for eid in range(n):
            origins[eid, 0] = float(eid % grid_cols) * 8.0
            origins[eid, 1] = float(eid // grid_cols) * 8.0
        if tmesh is not None:
            vxy = np.asarray(tmesh.vertices, dtype=np.float32)[:, :2]
            xmin, ymin = float(vxy[:, 0].min()), float(vxy[:, 1].min())
            xmax, ymax = float(vxy[:, 0].max()), float(vxy[:, 1].max())
        else:
            xmin, xmax, ymin, ymax = -100.0, 100.0, -100.0, 100.0
        plane_mesh_xy_bounds = [xmin, xmax, ymin, ymax]
        # Shift 8m grid to mesh center if [0, max] would approach mesh edge
        if (origins[:, 0].max() > xmax - 4.0) or (origins[:, 1].max() > ymax - 4.0) or (origins[:, 0].min() < xmin + 4.0) or (origins[:, 1].min() < ymin + 4.0):
            cx = 0.5 * (xmin + xmax)
            cy = 0.5 * (ymin + ymax)
            origins[:, 0] += cx - 0.5 * (grid_cols - 1) * 8.0
            origins[:, 1] += cy - 0.5 * (grid_rows - 1) * 8.0
        assert (
            origins[:, 0].min() >= xmin + 4.0
            and origins[:, 0].max() <= xmax - 4.0
            and origins[:, 1].min() >= ymin + 4.0
            and origins[:, 1].max() <= ymax - 4.0
        ), f"Flat 8m grid outside mesh bounds {plane_mesh_xy_bounds}: x=[{origins[:,0].min()},{origins[:,0].max()}], y=[{origins[:,1].min()},{origins[:,1].max()}]"
        terrain._env_origins[:] = torch.as_tensor(origins, dtype=terrain._env_origins.dtype, device=terrain._env_origins.device)
        terrain._sync_simulator_env_origins()

    apply_teacher_mass_com_dr(sim, dr["link_scale"], dr["pelvis_dm"], dr["com_xyz"])

    dt = float(env.dt)
    steps = round(args.seconds / dt)
    if args.schedule_kind == "deploy_vy0":
        schedule, cmd_profiles, cmd_target_vxs = _build_schedule(args.terrain, n, steps, dt, vx_choices, args.seed)
    elif args.schedule_kind == "paired_panel":
        schedule, cmd_profiles = build_paired_cmd_response_schedule(n, steps, dt, args.seed)
        cmd_target_vxs = [float(np.max(np.abs(schedule[:, eid, 0]))) for eid in range(n)]
    elif args.schedule_kind.startswith("cf_vy_"):
        vy_mode = args.schedule_kind[len("cf_vy_"):]
        schedule, cmd_profiles = build_counterfactual_vy_schedule(n, steps, dt, args.seed, vy_mode)
        cmd_target_vxs = [float(np.max(np.abs(schedule[:, eid, 0]))) for eid in range(n)]
    else:
        raise ValueError(f"Unsupported schedule_kind: {args.schedule_kind!r}")
    # Startup invariants for the strict vy=0 family: vy==0 for all terrains;
    # gap / stepping_stones_columns also require vyaw==0 (teacher non-responsive).
    if args.schedule_kind == "deploy_vy0":
        assert np.all(np.asarray(schedule)[:, :, 1] == 0.0), "deploy_vy0: schedule vy must be exactly 0 everywhere"
        if args.terrain in ("gap", "stepping_stones_columns"):
            assert np.all(np.asarray(schedule)[:, :, 2] == 0.0), (
                f"deploy_vy0: {args.terrain} schedule vyaw must be exactly 0 everywhere"
            )
    sched_coverage = summarize_schedule_coverage(schedule, cmd_profiles, dt)
    ref_upper = np.asarray(json.loads(REF_POSE_JSON.read_text())["pose_rad"], dtype=np.float32)
    limits = npcopy(sim.hard_dof_pos_limits)
    defaults = npcopy(env.default_dof_pos)
    if defaults.shape[0] == 1:
        defaults = np.repeat(defaults, n, axis=0)

    # Exact harness bounds (eval_multiskill_dp.py:349-353 + State_Diffusion.cpp:363,517-523)
    h_lower_np = (limits[:, 0] + 0.025).astype(np.float32)
    h_upper_np = (limits[:, 1] - 0.025).astype(np.float32)
    pd_proj_lower_np = h_lower_np.copy()
    pd_proj_upper_np = h_upper_np.copy()
    h_lower_np[15:] = np.maximum(h_lower_np[15:], ref_upper - ARM_CLAMP_RAD)
    h_upper_np[15:] = np.minimum(h_upper_np[15:], ref_upper + ARM_CLAMP_RAD)
    slew_2ms_np = np.full(29, 0.030, dtype=np.float32)
    slew_2ms_np[15:] = 0.014

    h_lower_t = torch.as_tensor(h_lower_np, dtype=torch.float32, device=term.env.device)
    h_upper_t = torch.as_tensor(h_upper_np, dtype=torch.float32, device=term.env.device)
    init_sent_np = np.clip(defaults[0], h_lower_np, h_upper_np).astype(np.float32)
    h_init = torch.as_tensor(init_sent_np, dtype=torch.float32, device=term.env.device).unsqueeze(0).expand(n, -1).clone()

    # Exact 10-substep buffers captured inside onboard_r2.py delayed_apply
    sub_delayed = np.zeros((n, 10, 29), dtype=np.float32)
    sub_rate = np.zeros((n, 10, 29), dtype=np.float32)
    sub_sent = np.zeros((n, 10, 29), dtype=np.float32)
    sub_q_pre = np.zeros((n, 10, 29), dtype=np.float32)
    sub_dq_pre = np.zeros((n, 10, 29), dtype=np.float32)
    sub_tau = np.zeros((n, 10, 29), dtype=np.float32)
    active = [False]
    tick = [0]

    def substep_cb(idx, desired, rate, sent, tau):
        if not active[0]:
            return
        sub_delayed[:, idx] = npcopy(desired)
        sub_rate[:, idx] = npcopy(rate)
        sub_sent[:, idx] = npcopy(sent)
        sub_q_pre[:, idx] = npcopy(sim.dof_pos)
        sub_dq_pre[:, idx] = npcopy(sim.dof_vel)
        sub_tau[:, idx] = npcopy(tau)

    term._paper_harness = dict(
        lower=h_lower_t,
        upper=h_upper_t,
        sent=h_init.clone(),
        delay_line=deque([h_init.clone()] * delay_ticks),
        substep_cb=substep_cb,
    )

    stand_bad = [0]
    orig_compute_obs = env._compute_observations

    def set_commands(step_idx: int) -> None:
        cmd = env.command_manager.commands
        cmd.zero_()
        s = min(step_idx, steps - 1)
        cmd[:, :3] = torch.as_tensor(schedule[s, :, :3], dtype=cmd.dtype, device=cmd.device)
        expected_walk = 1.0 - schedule[s, :, 3]
        cmd[:, 4] = torch.as_tensor(expected_walk, dtype=cmd.dtype, device=cmd.device)
        # Runtime assertion on walk/stand channel convention
        cmd_walk = npcopy(cmd[:, 4])
        if not np.allclose(cmd_walk, expected_walk, atol=1e-6):
            stand_bad[0] += 1

    def locked_compute(*a, **kw):
        env.ref_upper_dof_pos.copy_(torch.as_tensor(ref_upper, device=env.ref_upper_dof_pos.device))
        set_commands(min(tick[0] + 1, steps - 1) if active[0] else 0)
        return orig_compute_obs(*a, **kw)

    env._compute_observations = locked_compute
    env.set_is_evaluating()
    set_commands(0)
    env.reset_all()

    # Verify post-reset friction readback matches pre-create records identically
    post_reset_fric = verify_precreate_and_postreset(
        sim, hook_state, env=env,
        ground_static=args.ground_static, ground_dynamic=args.ground_dynamic,
    )
    assert post_reset_fric["readback"]["left_readback"] == post_create_fric["readback"]["left_readback"]
    assert post_reset_fric["readback"]["right_readback"] == post_create_fric["readback"]["right_readback"]
    assert post_reset_fric["readback"]["non_foot_max_diff"] == 0.0

    # Reset paper harness sent/delay queue cleanly after reset_all
    term._paper_harness["sent"].copy_(h_init)
    term._paper_harness["delay_line"] = deque([h_init.clone()] * delay_ticks)

    sim.dof_pos[:, 15:29] = torch.as_tensor(ref_upper, dtype=sim.dof_pos.dtype, device=sim.dof_pos.device)
    sim.dof_vel.zero_()
    sim.set_dof_state_tensor_robots()
    set_commands(0)
    env._compute_observations()
    obs = env.obs_buf_dict
    sim.refresh_sim_tensors()
    _init_state_sha256 = hashlib.sha256(np.concatenate([
        npcopy(sim.robot_root_states).reshape(-1),
        npcopy(sim.dof_pos).reshape(-1),
        npcopy(sim.dof_vel).reshape(-1),
    ]).tobytes()).hexdigest()

    # Depth banks (noisy student bank + clean teacher bank matching eval/R6B)
    patch_d455_depth_bank()
    from recording_sensors import DepthBank
    camera = env.camera_manager.get_state("warp_depth")
    baseline_m = np.random.default_rng(args.seed + 455).uniform(0.085, 0.110, size=n).astype(np.float32)
    bank = DepthBank(n, args.seed + 9000, rectangular_occlusion=False)
    student_bank = DepthBank(n, args.seed + 19000, augment=False)
    st_noise_rng = np.random.default_rng(args.seed + 17001)
    online = OnlineSparsePointMaps(n, dt=dt)
    student = PointMapStudentAdapter(
        student_ckpt_path, online, count=n, device="cuda:0",
        cfg_mode=args.cfg_mode, cfg_scale=args.cfg_scale, det_z0=True,
        default_upper_reference=ref_upper, seed=args.seed + 33,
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

    actors, actor_cfg = {}, {}
    for key, dim in (("lower_body", 15), ("upper_body", 14)):
        acfg = getattr(cfg.algo.config.module_dict, "actor_" + key)
        actor_cfg[key] = acfg
        histories = {k: cfg.observation.groups[k].history_length for k in acfg.input_dim}
        actor = setup_ppo_actor_module(env.observation_manager.get_obs_dims(), acfg, dim, 0.8 if dim == 15 else 0.6, "cpu", histories)
        actor.load_state_dict(ckpt["actor_model_state_dict"][key], strict=True)
        actors[key] = actor.eval()

    scales = npcopy(term.action_scales)
    last_target = np.repeat(init_sent_np[None, :], n, axis=0).astype(np.float32)
    initial = npcopy(sim.robot_root_states)
    x0, y0 = initial[:, 0].copy(), initial[:, 1].copy()
    goal_reached = np.zeros(n, dtype=bool)
    maximum = np.zeros(n)
    step_max = np.zeros(n)
    min_height = np.full(n, 1e6)
    distance = np.zeros(n)
    terminated = np.zeros(n, bool)
    post = {}
    samples = [{} for _ in range(n)]

    # Independent staggered takeover schedule:
    #   12 ticks teacher startup -> staggered first student run 28 + int((eid/n)*84)
    #   then cycles student U(38,68) -> teacher U(28,38)
    dagger_rng = np.random.default_rng(args.seed + 5150)
    dagger_mode = ["teacher"] * n
    dagger_rem = [12] * n
    first_student_done = [False] * n
    signed_lead_timer = np.zeros(n, dtype=np.int32)
    prev_signed_dx = np.zeros(n, dtype=np.float32)
    walk_cmd_run = np.zeros(n, dtype=np.int32)
    low_prog_timer = np.zeros(n, dtype=np.int32)
    low_prog_fast_timer = np.zeros(n, dtype=np.int32)
    axis_monitor = BodyFrameAxisMonitor(n, dt=dt, window_ticks=30, hold_ticks=15, wrong_dir_hold_ticks=10, min_ratio=0.30)
    r6e_short_long_counts = [0, 0]
    xy_hist = np.zeros((steps + 1, n, 2), dtype=np.float32)
    legacy_abs22_run = np.zeros(n, dtype=np.int32)
    legacy_max_abs22_run = np.zeros(n, dtype=np.int32)
    legacy_abs22_40tick_hits = np.zeros(n, dtype=np.int32)
    prev_use_student = np.zeros(n, dtype=bool)
    trigger_events = [[] for _ in range(n)]
    student_ready_step = [None]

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
        progress = post["root"][:, 0] - x0
        lateral = post["root"][:, 1] - y0
        if not is_flat:
            goal_reached[:] |= live & (progress >= goal_dist) & (np.abs(lateral) <= 3.5)
        else:
            goal_reached[:] = True
        min_height[live] = np.minimum(min_height[live], post["height"][live])
        distance[live] = progress[live]
        terminated[live] |= post["bad"][live]
        live[:] &= ~post["bad"]

    env._check_termination = types.MethodType(check, env)
    capture(0.0)
    active[0] = True

    push_rng = np.random.default_rng(args.seed + 8888)
    push_min_s, push_max_s = [float(x) for x in args.push_interval.split(",")]
    next_push_step = push_rng.integers(round(1.5 / dt), round((1.5 + push_max_s) / dt), size=n)
    push_count = np.zeros(n, dtype=np.int32)

    try:
        with torch.inference_mode():
            for step in range(steps):
                tick[0] = step
                cmd_now = schedule[step]
                if args.push_vel > 0.0:
                    due = np.flatnonzero(live & (~dr["is_nominal"]) & (step >= next_push_step))
                    if is_flat:
                        # Push flat only while actively walking
                        due = due[cmd_now[due, 3] < 0.5]
                    if len(due) > 0:
                        dv = push_rng.uniform(-args.push_vel, args.push_vel, size=(len(due), 2)).astype(np.float32)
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
                state114 = np.concatenate(
                    [q, dq, gravity, vel_in, angular, last_target, footpos.reshape(n, 6), footvel.reshape(n, 6), hands.reshape(n, 6)],
                    axis=1,
                ).astype(np.float32)

                # Signed same-side lead, 1s continuous-walk low-progress warning, and legacy |dx|>0.22 stats
                xy_hist[step] = root[:, :2]
                signed_dx = footpos[:, 1, 0] - footpos[:, 0, 0]
                same_side = (prev_signed_dx == 0.0) | ((signed_dx * prev_signed_dx) > 0.0)
                signed_cond = was_live & signed_lead_allowed_mask(cmd_now) & (np.abs(signed_dx) > 0.16) & same_side
                signed_lead_timer = np.where(signed_cond, signed_lead_timer + 1, 0)
                prev_signed_dx = np.where(was_live & (np.abs(signed_dx) > 0.02), signed_dx, prev_signed_dx)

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
                if step >= 30:
                    dxy_06s = root[:, :2] - xy_hist[step - 30]
                    hvec_f = R[:, :2, 0]
                    hnorm_f = np.maximum(np.linalg.norm(hvec_f, axis=1, keepdims=True), 1e-6)
                    prog_06s = np.sum(dxy_06s * (hvec_f / hnorm_f), axis=1)
                    lp_fast_cond = was_live & (walk_cmd_run >= 30) & (prog_06s < 0.08)
                    low_prog_fast_timer = np.where(lp_fast_cond, low_prog_fast_timer + 1, 0)
                else:
                    low_prog_fast_timer[:] = 0

                axis_triggers = axis_monitor.update(root[:, :2], root[:, 3:7], cmd_now, was_live)
                abs22_cond = was_live & (np.abs(signed_dx) > 0.22)
                legacy_abs22_run = np.where(abs22_cond, legacy_abs22_run + 1, 0)
                legacy_max_abs22_run = np.maximum(legacy_max_abs22_run, legacy_abs22_run)
                legacy_abs22_40tick_hits += (legacy_abs22_run == 40).astype(np.int32)

                for eid in np.flatnonzero(was_live):
                    online.record_pose(eid, step, root[eid, 3:7], q[eid], footpos[eid], footvel[eid])
                    online.update(eid, student_bank.data[eid], when)

                # Teacher policy action (training label, clipped to hard joint limits)
                actions = []
                for key in ("lower_body", "upper_body"):
                    packed = torch.cat([obs[k] for k in actor_cfg[key].input_dim], dim=1)
                    actions.append(actors[key].act_inference({"actor_obs": packed}))
                t_raw = npcopy(torch.cat(actions, dim=1))
                t_target = np.clip(defaults + np.clip(t_raw, -100, 100) * scales, limits[:, 0], limits[:, 1]).astype(np.float32)
                t_exec_target = np.clip(t_target, h_lower_np[None, :], h_upper_np[None, :]).astype(np.float32)

                # Student policy action: NO q +/- 0.78 clamp! Aligned with eval_multiskill_dp.py & State_Diffusion.cpp
                st_raw = student.step(
                    state114, np.zeros(n, dtype=bool), student_bank, when,
                    defaults, scales, cmd_now[:, :3],
                    upper_reference=np.tile(ref_upper, (n, 1)),
                ).numpy()
                st_target = (defaults + np.clip(st_raw, -100, 100) * scales).astype(np.float32)
                if student.ready and student_ready_step[0] is None:
                    student_ready_step[0] = int(step)
                if not student.ready:
                    st_target[:, 15:] = ref_upper
                st_exec_target = np.clip(st_target, h_lower_np[None, :], h_upper_np[None, :]).astype(np.float32)

                base_h = npcopy(terrain.base_heights).reshape(-1)
                tilt_deg = np.degrees(np.arccos(np.clip(-gravity[:, 2], -1.0, 1.0)))
                use_student = np.zeros(n, dtype=bool)
                for eid in range(n):
                    if not was_live[eid]:
                        continue
                    if step < 12 or not student.ready:
                        dagger_mode[eid] = "teacher"
                        use_student[eid] = False
                        continue
                    reason = None
                    reason_meta = {}
                    if (not is_flat) and base_h[eid] < 0.56:
                        reason = "hard_base_h"
                    elif tilt_deg[eid] > 13.0:
                        reason = "hard_tilt"
                    elif signed_lead_timer[eid] >= 25:
                        reason = "risk_warning_signed_lead"
                    elif axis_triggers[eid] is not None:
                        reason_meta = dict(axis_triggers[eid])
                        reason = str(reason_meta.pop("reason"))

                    mode_before = dagger_mode[eid]
                    prev_st = bool(prev_use_student[eid])
                    if reason is not None and mode_before == "student":
                        dagger_mode[eid] = "teacher"
                        dagger_rem[eid] = int(dagger_rng.integers(28, 39))
                        signed_lead_timer[eid] = 0
                        low_prog_timer[eid] = 0
                        low_prog_fast_timer[eid] = 0
                        axis_monitor.reset_env_timers(eid)
                        trigger_events[eid].append(dict(step=int(step), reason=reason, prev_was_student=prev_st, event_kind="from_student", **reason_meta))
                    elif reason is not None and dagger_rem[eid] <= 0:
                        dagger_mode[eid] = "teacher"
                        dagger_rem[eid] = int(dagger_rng.integers(28, 39))
                        signed_lead_timer[eid] = 0
                        low_prog_timer[eid] = 0
                        low_prog_fast_timer[eid] = 0
                        axis_monitor.reset_env_timers(eid)
                        trigger_events[eid].append(dict(step=int(step), reason=reason, prev_was_student=prev_st, event_kind="teacher_renewal", **reason_meta))
                    elif dagger_rem[eid] <= 0:
                        if mode_before == "teacher":
                            dagger_mode[eid] = "student"
                            if not first_student_done[eid]:
                                first_student_done[eid] = True
                                dagger_rem[eid] = 28 + int((eid / n) * 84)
                            else:
                                if args.schedule_mode == "r6e_mixed":
                                    if dagger_rng.random() < 0.35:
                                        dagger_rem[eid] = int(dagger_rng.integers(35, 66))
                                        r6e_short_long_counts[0] += 1
                                    else:
                                        dagger_rem[eid] = int(dagger_rng.integers(95, 166))
                                        r6e_short_long_counts[1] += 1
                                else:
                                    dagger_rem[eid] = int(dagger_rng.integers(38, 69))
                                    r6e_short_long_counts[0] += 1
                        else:
                            dagger_mode[eid] = "teacher"
                            dagger_rem[eid] = int(dagger_rng.integers(28, 39))
                            trigger_events[eid].append(dict(step=int(step), reason="scheduled", prev_was_student=prev_st, event_kind="from_student"))
                    use_student[eid] = (dagger_mode[eid] == "student")
                    dagger_rem[eid] -= 1

                if args.actor_mode == "teacher_only":
                    use_student[:] = False
                elif args.actor_mode == "student_only":
                    use_student[:] = was_live & student.ready
                # Executed desired_ target (after h_lower/h_upper inset clamp, BEFORE slew & PD projection)
                exec_target = np.where(use_student[:, None], st_exec_target, t_exec_target).astype(np.float32)
                exec_raw = np.clip((exec_target - defaults) / scales, -100, 100).astype(np.float32)

                frame = dict(
                    time=np.full(n, when, np.float32),
                    state=state114,
                    command=cmd_now,
                    action=t_target,
                    action_mean=t_target,
                    q_target=t_target,
                    executed_action=exec_target,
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
                    _r6e_base_h=base_h.astype(np.float32),
                    _r6e_tilt_deg=tilt_deg.astype(np.float32),
                    _r6e_signed_dx=signed_dx.astype(np.float32),
                )
                for eid in np.flatnonzero(was_live):
                    indices, ages, _ = bank.select(eid, when)
                    for k, v in frame.items():
                        samples[eid].setdefault(k, []).append(v[eid].copy())
                    samples[eid].setdefault("depth_selected_indices", []).append(indices)
                    samples[eid].setdefault("depth_selected_age", []).append(ages)

                actual_cmd_now = npcopy(env.command_manager.commands[:, :3]).astype(np.float32) if args.diag_json is not None else None
                obs, _, _, _ = env.step({"actions": torch.as_tensor(exec_raw, dtype=torch.float32)})
                for eid in np.flatnonzero(was_live):
                    if actual_cmd_now is not None:
                        samples[eid].setdefault("actual_command", []).append(actual_cmd_now[eid].copy())
                    samples[eid].setdefault("substep_delayed_clamped", []).append(sub_delayed[eid].copy())
                    samples[eid].setdefault("substep_rate_target", []).append(sub_rate[eid].copy())
                    samples[eid].setdefault("substep_sent_target", []).append(sub_sent[eid].copy())
                    samples[eid].setdefault("physics_q_pre", []).append(sub_q_pre[eid].copy())
                    samples[eid].setdefault("physics_dq_pre", []).append(sub_dq_pre[eid].copy())
                    samples[eid].setdefault("physics_tau_applied", []).append(sub_tau[eid].copy())
                    samples[eid].setdefault("joint_limit_excess_physics", []).append(np.float32(step_max[eid]))
                    if is_flat or args.diag_json is not None:
                        samples[eid].setdefault("post_root_pos", []).append(post["root"][eid, :3].copy())
                        samples[eid].setdefault("post_root_rot", []).append(post["root"][eid, 3:7].copy())

                prev_use_student = use_student.copy()
                # desired_ written into last_target across BOTH student & teacher segments
                last_target = exec_target.copy()
                if not live.any():
                    break

        kp_base = npcopy(term.p_gains)
        kd_base = npcopy(term.d_gains)
        effort_limits = npcopy(env.torque_limits)
        pr_rb = post_reset_fric["readback"]
        pc_rb = post_create_fric["readback"]

        if args.diag_json is not None:
            sched_vx_sha = hashlib.sha256(np.ascontiguousarray(schedule[:, :, 0], dtype=np.float32).tobytes()).hexdigest()
            sched_vyaw_sha = hashlib.sha256(np.ascontiguousarray(schedule[:, :, 2], dtype=np.float32).tobytes()).hexdigest()
            diag_rows = []
            tot_st_ticks = 0
            tot_te_ticks = 0
            max_cmd_diff_all = 0.0
            for eid in range(n):
                a = {k: np.asarray(v) for k, v in samples[eid].items()}
                length = len(a.get("time", []))
                se = np.asarray(a["student_executed"], dtype=bool) if length > 0 else np.zeros(0, dtype=bool)
                st_t = int(se.sum())
                te_t = int(length - st_t)
                tot_st_ticks += st_t
                tot_te_ticks += te_t
                st_frac = float(st_t / length) if length > 0 else 0.0
                if length > 0:
                    act_cmd3 = np.asarray(a["actual_command"], dtype=np.float32)
                    sch_cmd3 = np.asarray(schedule[:length, eid, :3], dtype=np.float32)
                    cmd_diff = float(np.max(np.abs(act_cmd3 - sch_cmd3)))
                    max_cmd_diff_all = max(max_cmd_diff_all, cmd_diff)
                    act_min_vy = float(np.min(act_cmd3[:, 1]))
                    act_max_vy = float(np.max(act_cmd3[:, 1]))
                    act_mean_vx = float(np.mean(act_cmd3[:, 0]))
                    act_mean_vy = float(np.mean(act_cmd3[:, 1]))
                    act_mean_vyaw = float(np.mean(act_cmd3[:, 2]))
                else:
                    cmd_diff = 0.0
                    act_min_vy = act_max_vy = act_mean_vx = act_mean_vy = act_mean_vyaw = 0.0
                env_vx_sha = hashlib.sha256(np.ascontiguousarray(schedule[:, eid, 0], dtype=np.float32).tobytes()).hexdigest()
                env_vyaw_sha = hashlib.sha256(np.ascontiguousarray(schedule[:, eid, 2], dtype=np.float32).tobytes()).hexdigest()
                segs = []
                body_dx = body_dy = body_dyaw = 0.0
                if length >= 2:
                    disp = body_motion(a)
                    body_dx = float(disp[:, 0].sum())
                    body_dy = float(disp[:, 1].sum())
                    body_dyaw = float(disp[:, 2].sum())
                    cmd3 = a["command"][:, :3]
                    vel3 = disp / dt
                    for ax_i, ax_name in ((0, "vx"), (1, "vy"), (2, "vyaw")):
                        sgn = np.sign(cmd3[:, ax_i])
                        ch = np.flatnonzero(np.diff(np.r_[0.0, sgn, 0.0]))
                        for lo_s, hi_s in zip(ch[:-1], ch[1:]):
                            if sgn[lo_s] == 0.0:
                                continue
                            req_v = float(cmd3[lo_s:hi_s, ax_i].sum() * dt)
                            act_v = float(disp[lo_s:hi_s, ax_i].sum())
                            if abs(req_v) < 0.08:
                                continue
                            segs.append({
                                "axis": ax_name, "lo": int(lo_s), "hi": int(hi_s),
                                "req": round(req_v, 4), "act": round(act_v, 4),
                                "ratio": round(act_v / req_v, 4),
                                "sign_ok": bool(act_v * req_v > 0.0),
                                "pass_35": bool(act_v * req_v > 0.0 and abs(act_v) >= 0.35 * abs(req_v)),
                                "vel_mae": round(float(np.mean(np.abs(vel3[lo_s:hi_s, ax_i] - cmd3[lo_s:hi_s, ax_i]))), 4),
                            })
                fq = bool((not terminated[eid]) and length >= steps and flat_qualified(a, dt)) if is_flat else None
                diag_rows.append({
                    "env": int(eid), "profile": cmd_profiles[eid], "survived": bool(not terminated[eid]),
                    "ticks": int(length), "flat_qualified": fq,
                    "student_ticks": st_t,
                    "teacher_ticks": te_t,
                    "student_executed_frac": round(st_frac, 6),
                    "actual_cmd_matches_schedule": bool(length > 0 and cmd_diff < 1e-5),
                    "actual_cmd_max_abs_diff": round(cmd_diff, 8),
                    "actual_cmd_min_vy": round(act_min_vy, 6),
                    "actual_cmd_max_vy": round(act_max_vy, 6),
                    "actual_cmd_mean_vx": round(act_mean_vx, 6),
                    "actual_cmd_mean_vy": round(act_mean_vy, 6),
                    "actual_cmd_mean_vyaw": round(act_mean_vyaw, 6),
                    "sched_vx_sha256": env_vx_sha,
                    "sched_vyaw_sha256": env_vyaw_sha,
                    "actual_body_dx": round(body_dx, 5),
                    "actual_body_dy": round(body_dy, 5),
                    "actual_body_dyaw": round(body_dyaw, 5),
                    "dx_m": round(float(distance[eid]), 3),
                    "min_h": round(float(min_height[eid]), 3),
                    "max_excess_deg": round(float(math.degrees(maximum[eid])), 2),
                    "segments": segs,
                })
            tot_ticks_all = tot_st_ticks + tot_te_ticks
            diag_out = {
                "status": "ACTOR_CMD_DIAG_OK",
                "actor_mode": args.actor_mode,
                "terrain": args.terrain,
                "seed": int(args.seed),
                "num_envs": int(n),
                "row_count": int(len(diag_rows)),
                "schedule_kind": args.schedule_kind,
                "schedule_family": ("deploy_vy0" if args.schedule_kind == "deploy_vy0" else str(args.schedule_kind)),
                "planned_steps": int(steps),
                "schedule_coverage": sched_coverage,
                "init_state_sha256": _init_state_sha256,
                "student_sha256": student_sha,
                "teacher_sha256": teacher_sha,
                "sched_vx_sha256": sched_vx_sha,
                "sched_vyaw_sha256": sched_vyaw_sha,
                "actual_student_ticks_total": int(tot_st_ticks),
                "actual_teacher_ticks_total": int(tot_te_ticks),
                "student_executed_frac": round(float(tot_st_ticks / tot_ticks_all), 6) if tot_ticks_all > 0 else 0.0,
                "actual_cmd_matches_schedule": bool(tot_ticks_all > 0 and max_cmd_diff_all < 1e-5),
                "actual_cmd_max_abs_diff": round(max_cmd_diff_all, 8),
                "ground_static_readback": float(post_reset_fric["readback"]["terrain_static_friction"]),
                "ground_dynamic_readback": float(post_reset_fric["readback"]["terrain_dynamic_friction"]),
                "non_foot_max_diff": float(post_reset_fric["readback"]["non_foot_max_diff"]),
                "survived_count": int(np.sum(~terminated)),
                "rows": diag_rows,
            }
            args.diag_json.parent.mkdir(parents=True, exist_ok=True)
            args.diag_json.write_text(json.dumps(diag_out, indent=2) + "\n")
            print(json.dumps({k: diag_out[k] for k in ("status", "actor_mode", "terrain", "init_state_sha256", "survived_count")}), flush=True)
            return

        jobs = []
        skipped_reasons = Counter()
        prefilter_audit = {
            "total_envs": int(n),
            "full_pass_envs": 0,
            "failed_envs": 0,
            "from_student_triggers": Counter(),
            "teacher_renewals": Counter(),
            "scheduled_handoffs_total": 0,
            "scheduled_tracking_ok_total": 0,
            "non_scheduled_triggers_total": 0,
            "non_scheduled_phys_recovered_total": 0,
            "non_scheduled_phys_recovered_by_reason": Counter(),
            "timer_return_total": 0,
            "local_recovery_saved_envs": 0,
            "local_recovery_windows": 0,
            "local_filter_reasons": Counter(),
        }
        def _new_axis_iso_acc():
            return {
                "episodes": 0,
                "pre_isolation_valid_20t_windows": 0,
                "post_isolation_valid_20t_windows": 0,
                "isolated_any_axis_20t_windows": 0,
                "axes": {
                    ax: {
                        "whole_cmd_segments_total": 0,
                        "pure_teacher_subsegments_total": 0,
                        "pure_teacher_subsegments_eval": 0,
                        "pure_teacher_subsegments_pass": 0,
                        "pure_teacher_subsegments_fail": 0,
                        "candidate_20t_windows_active": 0,
                        "qualified_20t_windows_active": 0,
                        "isolated_20t_windows_active": 0,
                    }
                    for ax in ("vy", "vyaw")
                },
            }

        def _accum_axis_iso(acc, iso_aud):
            acc["episodes"] += 1
            for k in ("pre_isolation_valid_20t_windows", "post_isolation_valid_20t_windows", "isolated_any_axis_20t_windows"):
                acc[k] += int(iso_aud[k])
            for ax in ("vy", "vyaw"):
                for k, v in iso_aud["axes"][ax].items():
                    acc["axes"][ax][k] += int(v)

        def _finalize_axis_iso(acc):
            out = dict(acc)
            pre = int(out["pre_isolation_valid_20t_windows"])
            post = int(out["post_isolation_valid_20t_windows"])
            out["retention_rate"] = round(post / pre, 4) if pre > 0 else 1.0
            return out

        prefilter_axis_iso = _new_axis_iso_acc()
        postfilter_axis_iso = _new_axis_iso_acc()
        postfilter_audit = {
            "saved_episodes": 0,
            "full_pass_episodes": 0,
            "failed_local_recovery_episodes": 0,
            "from_student_triggers": Counter(),
            "scheduled_handoffs_total": 0,
            "non_scheduled_triggers_total": 0,
            "non_scheduled_phys_recovered_total": 0,
            "non_scheduled_phys_recovered_by_reason": Counter(),
            "timer_return_total": 0,
            "non_scheduled_full4_anchors": 0,
            "scheduled_full4_anchors": 0,
            "clamp_teacher_valid_ticks": 0,
            "clamp_leg_diff_gt_1e5_ticks": 0,
            "clamp_waist_diff_gt_1e5_ticks": 0,
            "clamp_arm_diff_gt_1e5_ticks": 0,
            "clamp_leg_max_diff_rad": 0.0,
        }
        for eid in range(n):
            a = {k: np.asarray(v) for k, v in samples[eid].items()}
            length = len(a.get("time", []))
            if length < 35:
                skipped_reasons["too_short"] += 1
                continue
            bh_arr = a.pop("_r6e_base_h")
            tl_arr = a.pop("_r6e_tilt_deg")
            sdx_arr = a.pop("_r6e_signed_dx")
            a["audit_base_h"] = np.asarray(bh_arr, dtype=np.float32)
            a["audit_tilt_deg"] = np.asarray(tl_arr, dtype=np.float32)
            a["audit_signed_dx"] = np.asarray(sdx_arr, dtype=np.float32)
            se = a["student_executed"].astype(bool)
            enriched_events = enrich_trigger_events_with_recovery(
                trigger_events[eid],
                student_executed=se,
                base_h=bh_arr,
                tilt_deg=tl_arr,
                root_xy=a["root_pos"][:, :2],
                root_rot_xyzw=a["root_rot"],
                command=a["command"],
                signed_dx=sdx_arr,
                dt=dt,
            )
            for ev in enriched_events:
                rsn = str(ev["reason"])
                if ev["event_kind"] == "from_student":
                    prefilter_audit["from_student_triggers"][rsn] += 1
                    if ev.get("is_scheduled"):
                        prefilter_audit["scheduled_handoffs_total"] += 1
                        if ev.get("scheduled_tracking_ok"):
                            prefilter_audit["scheduled_tracking_ok_total"] += 1
                    else:
                        prefilter_audit["non_scheduled_triggers_total"] += 1
                        if ev.get("physically_recovered"):
                            prefilter_audit["non_scheduled_phys_recovered_total"] += 1
                            prefilter_audit["non_scheduled_phys_recovered_by_reason"][rsn] += 1
                    if ev.get("timer_returned_to_student"):
                        prefilter_audit["timer_return_total"] += 1
                else:
                    prefilter_audit["teacher_renewals"][rsn] += 1

            if is_flat:
                ok_task = (not terminated[eid]) and flat_qualified(a, dt) and maximum[eid] <= math.radians(10.0)
                a.pop("post_root_pos", None)
                a.pop("post_root_rot", None)
            else:
                ok_task = (not terminated[eid]) and goal_reached[eid] and min_height[eid] >= 0.35 and maximum[eid] <= math.radians(10.0)

            framevalid = (a["depth_selected_indices"] >= 0).all(1) & (a["joint_limit_excess_physics"] <= math.radians(10.0))
            teacher_exec = ~se
            episode_outcome = "full_pass"
            if ok_task:
                prefilter_audit["full_pass_envs"] += 1
                window = np.zeros(length, dtype=bool)
                for t in range(9, max(9, length - 20)):
                    if teacher_exec[t : t + 20].all() and framevalid[t : t + 20].all():
                        window[t] = True
                if int(window.sum()) == 0:
                    skipped_reasons["no_valid_teacher_window"] += 1
                    continue
                st_frac = float(se.mean())
                if st_frac < args.min_student_frac:
                    skipped_reasons["low_student_frac"] += 1
                    continue
            else:
                prefilter_audit["failed_envs"] += 1
                if not args.keep_local_recovery_from_failed:
                    skipped_reasons["task_or_safety_fail"] += 1
                    continue
                window, l_rsn = build_local_recovery_window_mask(
                    length,
                    terminated=bool(terminated[eid]),
                    student_executed=se,
                    framevalid=framevalid,
                    enriched_events=enriched_events,
                    base_h=bh_arr,
                    tilt_deg=tl_arr,
                    joint_limit_excess_physics=a["joint_limit_excess_physics"],
                )
                for lk, lv in l_rsn.items():
                    prefilter_audit["local_filter_reasons"][lk] += int(lv)
                if int(window.sum()) == 0:
                    skipped_reasons["failed_no_safe_local_recovery"] += 1
                    continue
                st_frac = float(se.mean())
                if st_frac < args.min_student_frac:
                    skipped_reasons["low_student_frac"] += 1
                    continue
                episode_outcome = "failed_local_recovery"
                prefilter_audit["local_recovery_saved_envs"] += 1
                prefilter_audit["local_recovery_windows"] += int(window.sum())

            window, _iso_masks, ep_iso_audit = isolate_unqualified_teacher_axis_windows(
                window,
                student_executed=se,
                root_xy=a["root_pos"][:, :2],
                root_rot_xyzw=a["root_rot"],
                command=a["command"],
                dt=dt,
            )
            _accum_axis_iso(prefilter_axis_iso, ep_iso_audit)
            if int(window.sum()) == 0:
                skipped_reasons["no_valid_teacher_window_after_axis_isolation"] += 1
                continue
            _accum_axis_iso(postfilter_axis_iso, ep_iso_audit)
            a["train_window_valid"] = window.astype(np.uint8)
            clamp_audit = audit_teacher_pre_vs_post_clamp(a["action"], a["executed_action"], se, window)

            ep_from_st = Counter()
            ep_renew = Counter()
            ep_post_valid = Counter()
            ep_recovered = 0
            ep_timer_ret = 0
            ep_from_st_total = 0
            ep_ns_f4_set = set()
            ep_sch_f4_set = set()
            for ev_out in enriched_events:
                rsn = str(ev_out["reason"])
                if ev_out["event_kind"] == "from_student":
                    t_trig = int(ev_out["step"])
                    t_end = int(ev_out.get("teacher_seg_end_step", length))
                    w_cnt = int(window[t_trig:t_end].sum()) if t_trig < length else 0
                    ev_out["post_valid_teacher_windows_until_student_reentry"] = w_cnt
                    ep_from_st[rsn] += 1
                    ep_post_valid[rsn] += w_cnt
                    ep_from_st_total += 1
                    postfilter_audit["from_student_triggers"][rsn] += 1
                    if ev_out.get("is_scheduled"):
                        postfilter_audit["scheduled_handoffs_total"] += 1
                        if t_trig >= 4 and window[t_trig] and se[t_trig - 4 : t_trig].all():
                            ep_sch_f4_set.add(t_trig)
                    else:
                        postfilter_audit["non_scheduled_triggers_total"] += 1
                        if ev_out.get("physically_recovered"):
                            ep_recovered += 1
                            postfilter_audit["non_scheduled_phys_recovered_total"] += 1
                            postfilter_audit["non_scheduled_phys_recovered_by_reason"][rsn] += 1
                            if t_trig >= 4 and window[t_trig] and se[t_trig - 4 : t_trig].all():
                                ep_ns_f4_set.add(t_trig)
                    if ev_out.get("timer_returned_to_student"):
                        ep_timer_ret += 1
                        postfilter_audit["timer_return_total"] += 1
                else:
                    ep_renew[rsn] += 1

            postfilter_audit["saved_episodes"] += 1
            if episode_outcome == "full_pass":
                postfilter_audit["full_pass_episodes"] += 1
            else:
                postfilter_audit["failed_local_recovery_episodes"] += 1
            postfilter_audit["non_scheduled_full4_anchors"] += len(ep_ns_f4_set)
            postfilter_audit["scheduled_full4_anchors"] += len(ep_sch_f4_set)
            postfilter_audit["clamp_teacher_valid_ticks"] += clamp_audit["teacher_valid_ticks"]
            postfilter_audit["clamp_leg_diff_gt_1e5_ticks"] += clamp_audit["leg_diff_gt_1e5_ticks"]
            postfilter_audit["clamp_waist_diff_gt_1e5_ticks"] += clamp_audit["waist_diff_gt_1e5_ticks"]
            postfilter_audit["clamp_arm_diff_gt_1e5_ticks"] += clamp_audit["arm_diff_gt_1e5_ticks"]
            postfilter_audit["clamp_leg_max_diff_rad"] = max(postfilter_audit["clamp_leg_max_diff_rad"], clamp_audit["leg_max_diff_rad"])

            kp_eff = (kp_base * dr["kp_scale"][eid]).astype(np.float32)
            kd_eff = (kd_base * dr["kd_scale"][eid]).astype(np.float32)
            nonzero_vyaw_frac = float((np.abs(a["command"][:, 2]) > 1e-3).mean())
            info = dict(
                schema="dagger_r6e_500hz_v1",
                schedule_family=("deploy_vy0" if args.schedule_kind == "deploy_vy0" else str(args.schedule_kind)),
                terminated=bool(terminated[eid]),
                planned_steps=int(steps),
                source_group=f"{args.source_group_prefix}_{args.terrain}",
                episode_outcome=episode_outcome,
                schedule_mode=args.schedule_mode,
                from_student_phys_recovered_count=int(ep_recovered),
                from_student_timer_return_count=int(ep_timer_ret),
                clamp_teacher_valid_ticks=int(clamp_audit["teacher_valid_ticks"]),
                clamp_leg_diff_gt_1e5_ticks=int(clamp_audit["leg_diff_gt_1e5_ticks"]),
                clamp_waist_diff_gt_1e5_ticks=int(clamp_audit["waist_diff_gt_1e5_ticks"]),
                clamp_arm_diff_gt_1e5_ticks=int(clamp_audit["arm_diff_gt_1e5_ticks"]),
                clamp_leg_max_diff_rad=float(clamp_audit["leg_max_diff_rad"]),
                episode_id=f"{args.output.name}_env{eid:03d}",
                terrain_type=args.terrain,
                terrain_level=int(levels[eid]),
                terrain_seed=int(args.seed),
                terrain_geometry_sha256=geom_hash.hexdigest(),
                camera_pose_sha256=CAMERA_POSE_SHA,
                teacher_ckpt=str(teacher_path),
                teacher_sha256=teacher_sha,
                student_ckpt=str(student_ckpt_path),
                student_sha256=student_sha,
                split=args.split,
                length=length,
                success=bool(episode_outcome == 'full_pass'),
                distance_m=float(distance[eid]),
                joint_limit_excess_rad=float(maximum[eid]),
                route_goal_reached=bool(goal_reached[eid]),
                student_executed_fraction=st_frac,
                is_nominal=bool(dr["is_nominal"][eid]),
                sim_dt=float(env.sim_dt),
                control_dt=float(env.dt),
                delay_substeps=int(args.delay_substeps),
                delay_ticks=int(delay_ticks),
                action_delay_ms=int(action_delay_ms),
                student_q_pm_078_clamp=False,
                cfg_mode=args.cfg_mode,
                cfg_scale=float(args.cfg_scale),
                joint_names=json.dumps(list(sim.dof_names)),
                kp_eff=json.dumps(kp_eff.tolist()),
                kd_eff=json.dumps(kd_eff.tolist()),
                effort_limits=json.dumps(effort_limits.tolist()),
                hard_joint_limits=json.dumps(limits.tolist()),
                harness_lower=json.dumps(h_lower_np.tolist()),
                harness_upper=json.dumps(h_upper_np.tolist()),
                pd_proj_lower=json.dumps(pd_proj_lower_np.tolist()),
                pd_proj_upper=json.dumps(pd_proj_upper_np.tolist()),
                slew_limit_2ms=json.dumps(slew_2ms_np.tolist()),
                init_sent=json.dumps(init_sent_np.tolist()),
                kp_range=args.kp_range,
                kd_range=args.kd_range,
                link_mass_range=args.link_mass_range,
                pelvis_mass_range=args.pelvis_mass_range,
                com_xyz_range=args.com_xyz_range,
                foot_mu_range=args.foot_mu_range,
                push_vel=float(args.push_vel),
                push_interval=args.push_interval,
                push_count=int(push_count[eid]),
                link_mass_scale=float(dr["link_scale"][eid]),
                pelvis_added_mass_kg=float(dr["pelvis_dm"][eid]),
                com_offset_xyz=json.dumps(dr["com_xyz"][eid].tolist()),
                kp_scale_mean=float(dr["kp_scale"][eid, :12].mean()),
                kd_scale_mean=float(dr["kd_scale"][eid, :12].mean()),
                friction_injection_mode=INJECTION_MODE,
                foot_friction_precreate_left=float(post_create_fric["precreate_left"][eid]),
                foot_friction_precreate_right=float(post_create_fric["precreate_right"][eid]),
                foot_friction_postcreate_left=float(pc_rb["left_readback"][eid]),
                foot_friction_postcreate_right=float(pc_rb["right_readback"][eid]),
                foot_friction_left=float(pr_rb["left_readback"][eid]),
                foot_friction_right=float(pr_rb["right_readback"][eid]),
                ground_static_friction=float(pr_rb["terrain_static_friction"]),
                ground_dynamic_friction=float(pr_rb["terrain_dynamic_friction"]),
                non_foot_max_diff=float(pr_rb["non_foot_max_diff"]),
                cmd_profile=cmd_profiles[eid],
                cmd_target_vx=float(cmd_target_vxs[eid]),
                nonzero_vyaw_frac=nonzero_vyaw_frac,
                legacy_max_abs22_run=int(legacy_max_abs22_run[eid]),
                legacy_abs22_40tick_hits=int(legacy_abs22_40tick_hits[eid]),
                trigger_events_json=json.dumps(enriched_events),
                from_student_triggers_json=json.dumps(dict(ep_from_st)),
                teacher_renewals_json=json.dumps(dict(ep_renew)),
                from_student_post_valid_windows_json=json.dumps(dict(ep_post_valid)),
                from_student_recovered_count=int(ep_recovered),
                from_student_total_count=int(ep_from_st_total),
                pre_isolation_valid_20t_windows=int(ep_iso_audit["pre_isolation_valid_20t_windows"]),
                post_isolation_valid_20t_windows=int(ep_iso_audit["post_isolation_valid_20t_windows"]),
                isolated_vy_20t_windows=int(ep_iso_audit["axes"]["vy"]["isolated_20t_windows_active"]),
                isolated_vyaw_20t_windows=int(ep_iso_audit["axes"]["vyaw"]["isolated_20t_windows_active"]),
                teacher_axis_isolation_json=json.dumps(ep_iso_audit),
                stand_bad=int(stand_bad[0]),
                reason_names=json.dumps(DEPTH_REASON_NAMES),
            )
            jobs.append((args.output / f"episode_{eid:03d}.h5", a, bank.data[eid], info))

        def _write(job):
            path, arrays, depth_d, info = job
            return save_and_validate_r6e_episode(path, arrays, depth_d, info)

        with ThreadPoolExecutor(max_workers=4) as pool:
            receipts = list(pool.map(_write, jobs))

        full_pass_receipts = [r for r in receipts if r.get("episode_outcome") == "full_pass"]
        failed_local_receipts = [r for r in receipts if r.get("episode_outcome") == "failed_local_recovery"]
        total_win = sum(r["train_windows"] for r in receipts)
        total_full4 = sum(r["full4_student_anchors"] for r in receipts)
        total_any4 = sum(r["any4_student_anchors"] for r in receipts)
        total_bytes = sum(r["bytes"] for r in receipts)
        summary = {
            "batch": args.output.name,
            "terrain": args.terrain,
            "seed": int(args.seed),
            "split": args.split,
            "num_envs": n,
            "levels": level_pool,
            "survived": int(np.sum(~terminated)),
            "saved_episodes": len(receipts),
            "full_pass_qualified": len(full_pass_receipts),
            "failed_local_recovery_saved": len(failed_local_receipts),
            "qualified": len(full_pass_receipts),
            "nominal_qualified": sum(1 for r in full_pass_receipts if r["is_nominal"]),
            "dr_qualified": sum(1 for r in full_pass_receipts if not r["is_nominal"]),
            "nominal_saved": sum(1 for r in receipts if r["is_nominal"]),
            "dr_saved": sum(1 for r in receipts if not r["is_nominal"]),
            "schedule_mode": args.schedule_mode,
            "schedule_family": ("deploy_vy0" if args.schedule_kind == "deploy_vy0" else str(args.schedule_kind)),
            "planned_steps": int(steps),
            "keep_local_recovery_from_failed": bool(args.keep_local_recovery_from_failed),
            "student_short_long_segments": {"short": int(r6e_short_long_counts[0]), "long": int(r6e_short_long_counts[1])},
            "schedule_coverage": sched_coverage,
            "prefilter_profile_counts": dict(Counter(cmd_profiles)),
            "prefilter_audit": {k: (dict(v) if isinstance(v, Counter) else v) for k, v in prefilter_audit.items()},
            "postfilter_audit": {k: (dict(v) if isinstance(v, Counter) else v) for k, v in postfilter_audit.items()},
            "teacher_axis_isolation_audit": {
                "prefilter_candidate_episodes": _finalize_axis_iso(prefilter_axis_iso),
                "postfilter_saved_episodes": _finalize_axis_iso(postfilter_axis_iso),
            },
            "skipped_reasons": dict(skipped_reasons),
            "student_ckpt": str(student_ckpt_path),
            "student_sha256": student_sha,
            "teacher_ckpt": str(teacher_path),
            "teacher_sha256": teacher_sha,
            "sim_dt": float(env.sim_dt),
            "control_dt": float(env.dt),
            "delay_substeps": int(args.delay_substeps),
            "delay_ticks": int(delay_ticks),
            "action_delay_ms": int(action_delay_ms),
            "student_q_pm_078_clamp": False,
            "friction_injection_mode": INJECTION_MODE,
            "ground_static_readback": float(pr_rb["terrain_static_friction"]),
            "ground_dynamic_readback": float(pr_rb["terrain_dynamic_friction"]),
            "non_foot_max_diff": float(pr_rb["non_foot_max_diff"]),
            "precreate_left": post_create_fric["precreate_left"],
            "post_reset_left": pr_rb["left_readback"],
            "precreate_right": post_create_fric["precreate_right"],
            "post_reset_right": pr_rb["right_readback"],
            "stand_bad": int(stand_bad[0]),
            "plane_mesh_xy_bounds": plane_mesh_xy_bounds,
            "student_ready_step": student_ready_step[0],
            "min_depth_valid_frac": float(min((r["depth_valid_fraction"] for r in receipts), default=0.0)),
            "total_train_windows": int(total_win),
            "total_full4_student_anchors": int(total_full4),
            "total_any4_student_anchors": int(total_any4),
            "full4_frac_of_windows": (float(total_full4) / total_win) if total_win else 0.0,
            "mean_student_exec_frac": float(np.mean([r["student_executed_fraction"] for r in receipts])) if receipts else 0.0,
            "max_hist_err": float(max((r["hist_err"] for r in receipts), default=0.0)),
            "max_exec_bound_err": float(max((r["exec_bound_err"] for r in receipts), default=0.0)),
            "max_pd_err": float(max((r["pd_err"] for r in receipts), default=0.0)),
            "max_rate_err": float(max((r["rate_err"] for r in receipts), default=0.0)),
            "max_slew_proj_err": float(max((r["slew_proj_err"] for r in receipts), default=0.0)),
            "total_bytes": int(total_bytes),
            "elapsed_s": round(time.time() - started, 2),
            "episodes": receipts,
        }
        (args.output / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
        print(json.dumps({k: summary[k] for k in (
            "batch", "terrain", "survived", "saved_episodes", "full_pass_qualified", "failed_local_recovery_saved", "qualified", "nominal_qualified", "dr_qualified",
            "delay_ticks", "action_delay_ms", "ground_static_readback", "ground_dynamic_readback",
            "non_foot_max_diff", "stand_bad", "student_ready_step", "min_depth_valid_frac", "plane_mesh_xy_bounds", "total_train_windows", "total_full4_student_anchors",
            "total_any4_student_anchors", "mean_student_exec_frac", "max_hist_err", "max_pd_err",
            "max_slew_proj_err", "total_bytes", "elapsed_s", "skipped_reasons",
        )}), flush=True)
    finally:
        active[0] = False
        sim.simulate_at_each_physics_step = original_physics
        env._check_termination = original_check
        env._compute_observations = orig_compute_obs


if __name__ == "__main__":
    main()
