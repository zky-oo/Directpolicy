"""Record 50 Hz physics traces + cropped local terrain mesh for stepping_stones_columns d4/d6 videos."""
from __future__ import annotations

import argparse
from collections import deque
from dataclasses import replace
import json
import math
from pathlib import Path
import sys
import types

for _p in (
    "/data/g1_stairs_work/multiskill_20261206/scripts",
    "/data/g1_stairs_work/g1_waist_d455_20261201",
    "/data/g1_stairs_work/g1_waist_heightmap_20261201",
    "/data/g1_stairs_work/ref_runtime/reference/teacher_screening",
    "/data/g1_stairs_work/ref_runtime/reference/teacher_recording_v2",
    "/data/g1_stairs_work/ref_runtime",
    "/data/g1_stairs_work/ref_runtime/thirdparty/holosoma/src/holosoma",
):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import screen_teachers as core  # noqa: E402
import numpy as np
import torch

from collect_multiskill_depth import assign_exclusive_tiles, build_obstacle_schedule
from eval_multiskill_dp import ARM_CLAMP_RAD, REF_POSE_JSON, REPO, STAND_JSON, TEACHER_REF, URDF_PATH, install_eval_delay, npcopy
from pointmap_student_runtime import OnlineSparsePointMaps, PointMapStudentAdapter
from recording_math import ContactVelocityEstimator, URDFFK, quaternion_matrix, rotate
from recording_sensors import Contacts
from waist_camera import CAMERA, HFOV, mask_d455, patch_d455_depth_bank
from wave2_presets import install_wave2_terrains


def extract_local_mesh(mesh_obj, origin: np.ndarray):
    verts = np.asarray(mesh_obj.vertices, dtype=np.float32)
    faces = np.asarray(mesh_obj.faces, dtype=np.int32)
    ox, oy = float(origin[0]), float(origin[1])
    v_mask = (
        (verts[:, 0] >= ox - 2.5)
        & (verts[:, 0] <= ox + 10.5)
        & (verts[:, 1] >= oy - 4.0)
        & (verts[:, 1] <= oy + 4.0)
    )
    f_mask = v_mask[faces].any(axis=1)
    sel_faces = faces[f_mask]
    used_v, inv = np.unique(sel_faces.reshape(-1), return_inverse=True)
    local_verts = (verts[used_v] - origin[None, :]).astype(np.float32)
    local_faces = inv.reshape(-1, 3).astype(np.int32)
    return local_verts, local_faces


def record_one_delay(ckpt: Path, delay_substeps: int, out_dir: Path, seed: int = 20261506, vx: float = 0.45) -> dict:
    install_wave2_terrains()
    install_eval_delay()
    patch_d455_depth_bank()
    from recording_sensors import DepthBank

    ckpt_ref = torch.load(TEACHER_REF, map_location="cpu", weights_only=True)
    n = 16
    seconds = 15.0
    goal_dist = 2.5
    level_pool = [1, 2, 3, 4, 5, 6]
    levels, cols, num_cols = assign_exclusive_tiles(n, level_pool, seed)

    ns = argparse.Namespace(
        repo=REPO,
        terrain="stepping_stones_columns",
        num_envs=n,
        seed=seed,
        seconds=seconds,
        vx=vx,
        friction_static=1.2,
        friction_dynamic=1.0,
    )
    cfg = core.add_clean_camera(core.configure(ckpt_ref, ns))
    tt = cfg.terrain.terrain_term
    new_tt = replace(
        tt,
        num_rows=10,
        num_cols=num_cols,
        terrain_config={"stepping_stones_columns": 1.0},
        spawn=replace(tt.spawn, xy_offset_range=0.05, xy_offset_terrain_mask=[]),
    )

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
        pose_randomization={"enable": False},
        fov_randomization={"enable": False},
    )
    engine = replace(cfg.simulator.config.sim, fps=500, control_decimation=10)
    cfg = replace(
        cfg,
        simulator=replace(cfg.simulator, config=replace(cfg.simulator.config, sim=engine)),
        terrain=replace(cfg.terrain, terrain_term=new_tt),
        camera=replace(cfg.camera, terms={"warp_depth": replace(cam_term, params=params)}),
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
    term.p_gains[[4, 10]] = 45.0

    terrain = env.terrain_manager.get_state("locomotion_terrain")
    terrain._terrain_levels[:] = torch.tensor(levels)
    terrain._terrain_types[:] = torch.tensor(cols)
    terrain.refresh_env_origins()
    origins = npcopy(terrain.env_origins)

    for eptr, actor in zip(sim.envs, sim.robot_handles):
        props = sim.gym.get_actor_rigid_shape_properties(eptr, actor)
        for prop in props:
            prop.friction = 1.2
        sim.gym.set_actor_rigid_shape_properties(eptr, actor, props)

    dt = float(env.dt)
    steps = round(seconds / dt)
    schedule = build_obstacle_schedule(n, steps, dt, [vx], seed, stand_lead_s=0.6)

    ref_upper = np.asarray(json.loads(REF_POSE_JSON.read_text())["pose_rad"], dtype=np.float32)
    stand_q = np.asarray(json.loads(STAND_JSON.read_text())["stand_q"], dtype=np.float32)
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

    camera = env.camera_manager.get_state("warp_depth")
    baseline_m = np.full(n, 0.095, dtype=np.float32)
    bank = DepthBank(n, seed + 19000, augment=True)
    online = OnlineSparsePointMaps(n, dt=dt)
    student = PointMapStudentAdapter(
        ckpt,
        online,
        count=n,
        device="cuda:0",
        cfg_mode="off",
        cfg_scale=1.0,
        det_z0=True,
        default_upper_reference=ref_upper,
        use_fusion=True,
        seed=seed + 11,
    )

    active = [False]
    tick = [0]
    phase = [0]

    def capture(when: float) -> None:
        camera.step()
        torch.cuda.synchronize()
        camera.capture()
        wp.synchronize_device("cuda:0")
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
    delay_ticks = (5 * int(delay_substeps) + 1) // 2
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
    x0, y0 = initial[:, 0].copy(), initial[:, 1].copy()
    live = np.ones(n, dtype=bool)
    goal_reached = np.zeros(n, dtype=bool)
    maximum = np.zeros(n)
    min_height = np.full(n, 1e6)
    distance = np.zeros(n)
    counts = np.zeros(n, int)
    knee_max_dq = np.zeros(n)
    post = {}

    rec_root = np.zeros((steps + 1, n, 13), dtype=np.float32)
    rec_q = np.zeros((steps + 1, n, len(sim.dof_names)), dtype=np.float32)
    rec_kdq = np.zeros((steps + 1, n), dtype=np.float32)
    rec_h = np.zeros((steps + 1, n), dtype=np.float32)
    rec_alive = np.zeros((steps + 1, n), dtype=bool)
    rec_root[0] = npcopy(sim.robot_root_states)
    rec_q[0] = npcopy(sim.dof_pos)
    rec_h[0] = rec_root[0, :, 2]
    rec_alive[0] = True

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
        post["root"] = npcopy(sim.robot_root_states)
        post["q"] = npcopy(sim.dof_pos)
        post["bad"] = npcopy(this.reset_buf).astype(bool)
        post["height"] = npcopy(terrain.base_heights).reshape(-1)
        progress = post["root"][:, 0] - x0
        lateral = post["root"][:, 1] - y0
        goal_reached[:] |= live & (progress >= goal_dist) & (np.abs(lateral) <= 3.5)
        counts[live] += 1
        min_height[live] = np.minimum(min_height[live], post["height"][live])
        distance[live] = progress[live]
        kdq = np.abs(npcopy(sim.dof_vel)[:, [3, 9]]).max(1)
        if tick[0] >= 10:
            knee_max_dq[live] = np.maximum(knee_max_dq[live], kdq[live])

        s_idx = tick[0] + 1
        rec_root[s_idx] = post["root"]
        rec_q[s_idx] = post["q"]
        rec_kdq[s_idx] = kdq
        rec_h[s_idx] = post["height"]
        live[:] &= ~post["bad"]
        rec_alive[s_idx] = live.copy()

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
                for side in ("left", "right"):
                    name = side + "_ankle_roll_link"
                    pos, vel = fk.point(kin, name, fk.sole_offsets[side])
                    footpos.append(pos)
                    footvel.append(vel)
                footpos = np.stack(footpos, axis=1)
                footvel = np.stack(footvel, axis=1)
                hands = np.stack([kin[0][side + "_wrist_yaw_link"] for side in ("left", "right")], axis=1)
                state114 = np.concatenate([q, dq, gravity, vel_in, angular, last_target, footpos.reshape(n, 6), footvel.reshape(n, 6), hands.reshape(n, 6)], axis=1).astype(np.float32)
                for eid in range(n):
                    online.record_pose(eid, step, root[eid, 3:7], q[eid], footpos[eid], footvel[eid])
                    online.update(eid, bank.data[eid], when)
                cmd5 = schedule[step]
                cmd_in = cmd5[:, :3].copy()
                if first_response[0] is None or (step - first_response[0]) * dt <= 0.4:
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
                env.step({"actions": torch.as_tensor(raw_exec, dtype=torch.float32)})
                last_target = npcopy(term._paper_harness["sent"])
                if not live.any():
                    break

        rows = []
        for eid in range(n):
            survived = bool(live[eid] and counts[eid] == steps)
            passed = bool(survived and goal_reached[eid] and min_height[eid] >= 0.35 and maximum[eid] <= math.radians(10.0))
            rows.append(dict(
                env=eid,
                level=int(levels[eid]),
                survived=survived,
                passed=passed,
                dx_m=round(float(distance[eid]), 2),
                min_h=round(float(min_height[eid]), 3),
                knee_max_dq=round(float(knee_max_dq[eid]), 2),
                end_step=int(counts[eid]),
            ))

        succ = [r for r in rows if r["passed"]]
        fail = [r for r in rows if not r["passed"]]
        assert succ and fail, f"Need both success and fail at d{delay_substeps}, got {len(succ)}/{len(fail)}"
        succ_pick = max(succ, key=lambda r: (r["level"], r["dx_m"]))
        fail_pick = max(fail, key=lambda r: (1 if 2.0 <= r["dx_m"] <= 4.5 else 0, r["dx_m"] if r["dx_m"] <= 4.5 else 2.0))

        out_dir.mkdir(parents=True, exist_ok=True)
        mesh_obj = terrain.terrain.mesh
        saved = {}
        for kind, pick in (("success", succ_pick), ("fail", fail_pick)):
            eid = int(pick["env"])
            end_s = int(pick["end_step"])
            lv, lf = extract_local_mesh(mesh_obj, origins[eid])
            npz_path = out_dir / f"stones_d{delay_substeps}_{kind}.npz"
            np.savez_compressed(
                npz_path,
                time=(np.arange(end_s + 1, dtype=np.float32) * dt),
                root=rec_root[: end_s + 1, eid],
                q=rec_q[: end_s + 1, eid],
                kdq=rec_kdq[: end_s + 1, eid],
                height=rec_h[: end_s + 1, eid],
                alive=rec_alive[: end_s + 1, eid],
                origin=origins[eid].astype(np.float32),
                vertices=lv,
                faces=lf,
                joint_names=np.asarray(sim.dof_names),
                meta_json=json.dumps({**pick, "delay_substeps": delay_substeps, "delay_ms": delay_substeps * 5, "kind": kind}),
            )
            saved[kind] = {**pick, "npz": str(npz_path)}
            print(f"SAVED {npz_path}: {pick}", flush=True)
        return saved
    finally:
        sim.gym.destroy_sim(sim.sim)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--checkpoint", type=Path, required=True)
    ap.add_argument("--out-dir", type=Path, required=True)
    ap.add_argument("--delay-substeps", type=int, required=True, choices=(4, 6))
    args = ap.parse_args()
    record_one_delay(args.checkpoint, args.delay_substeps, args.out_dir)


if __name__ == "__main__":
    main()
