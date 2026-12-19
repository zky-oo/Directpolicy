"""First-principles Isaac Gym PhysX contact-force & momentum calibration.

Verifies with exact holosoma PhysX settings (500 Hz, dt=0.002, GPU pipeline):
1. rigid_body_state_tensor lin_vel convention (COM velocity vs body-origin velocity),
   explicitly confirming non-zero COM offset acceptance by PhysX.
2. Static rest, drop impact vertical impulse closure, and horizontal slide impulse
   closure across (plane, trimesh_face, trimesh_seam @ 0.05m) for 3 geometries:
   - box (0.20 x 0.08 x 0.04 m)
   - sphere_5mm (r = 0.005 m)
   - foot_4sphere (exact G1 ankle_roll_link 4 x 5mm sphere arrangement)
"""
from __future__ import annotations

import json
from pathlib import Path

from isaacgym import gymapi, gymtorch  # noqa: E402
import numpy as np
import torch

OUT_DIR = Path("/data/g1_stairs_work/sim2real_dr_20261215/evals/diag_foot_force_20261217")
URDF_PATH = OUT_DIR / "g1_foot_4sphere_test.urdf"
REPORT_PATH = OUT_DIR / "physx_calibration_report.json"

DT = 0.002
G = 9.81
MASS_KG = 35.841  # G1 nominal 33.341 kg + 2.5 kg harsh pelvis mass

FOOT_URDF = f"""<?xml version="1.0"?>
<robot name="g1_foot_4sphere">
  <link name="foot_link">
    <inertial>
      <origin xyz="0 0 0" rpy="0 0 0"/>
      <mass value="{MASS_KG}"/>
      <inertia ixx="0.15" ixy="0" ixz="0" iyy="0.25" iyz="0" izz="0.20"/>
    </inertial>
    <collision><origin xyz="-0.05 0.025 -0.03" rpy="0 0 0"/><geometry><sphere radius="0.005"/></geometry></collision>
    <collision><origin xyz="-0.05 -0.025 -0.03" rpy="0 0 0"/><geometry><sphere radius="0.005"/></geometry></collision>
    <collision><origin xyz="0.12 0.03 -0.03" rpy="0 0 0"/><geometry><sphere radius="0.005"/></geometry></collision>
    <collision><origin xyz="0.12 -0.03 -0.03" rpy="0 0 0"/><geometry><sphere radius="0.005"/></geometry></collision>
  </link>
</robot>
"""


def make_sim_params() -> gymapi.SimParams:
    p = gymapi.SimParams()
    p.dt = DT
    p.substeps = 1
    p.up_axis = gymapi.UP_AXIS_Z
    p.gravity = gymapi.Vec3(0.0, 0.0, -G)
    p.use_gpu_pipeline = True
    p.physx.use_gpu = True
    p.physx.solver_type = 1
    p.physx.num_position_iterations = 4
    p.physx.num_velocity_iterations = 0
    p.physx.num_threads = 4
    p.physx.bounce_threshold_velocity = 0.5
    p.physx.contact_offset = 0.01
    p.physx.rest_offset = 0.0
    p.physx.max_depenetration_velocity = 1.0
    p.physx.contact_collection = gymapi.ContactCollection.CC_ALL_SUBSTEPS
    p.physx.default_buffer_size_multiplier = 5.0
    return p


def build_trimesh_face():
    verts = np.array(
        [[-10.0, -10.0, 0.0], [20.0, -10.0, 0.0], [20.0, 20.0, 0.0], [-10.0, 20.0, 0.0]],
        dtype=np.float32,
    )
    tris = np.array([[0, 1, 2], [0, 2, 3]], dtype=np.uint32)
    return verts, tris


def build_trimesh_seam(step_m: float = 0.05, lo_m: float = -2.0, hi_m: float = 8.0):
    # Coplanar z=0 grid at 0.05m resolution matching G1 terrain grid, covering [-2, 8] x [-2, 8]
    n = int(round((hi_m - lo_m) / step_m)) + 1
    coords = np.linspace(lo_m, hi_m, n, dtype=np.float32)
    gx, gy = np.meshgrid(coords, coords, indexing="ij")
    verts = np.stack([gx.ravel(), gy.ravel(), np.zeros_like(gx).ravel()], axis=-1).astype(np.float32)
    tris = []
    for i in range(n - 1):
        for j in range(n - 1):
            v00 = i * n + j
            v10 = (i + 1) * n + j
            v01 = i * n + (j + 1)
            v11 = (i + 1) * n + (j + 1)
            tris.append([v00, v10, v11])
            tris.append([v00, v11, v01])
    return verts, np.asarray(tris, dtype=np.uint32)


def run_com_convention_test() -> dict:
    gym = gymapi.acquire_gym()
    sim = gym.create_sim(0, -1, gymapi.SIM_PHYSX, make_sim_params())
    assert sim is not None
    opts = gymapi.AssetOptions()
    opts.fix_base_link = False
    asset = gym.create_box(sim, 0.20, 0.08, 0.04, opts)
    env = gym.create_env(sim, gymapi.Vec3(-2, -2, -2), gymapi.Vec3(2, 2, 2), 1)
    pose = gymapi.Transform()
    pose.p = gymapi.Vec3(0.0, 0.0, 5.0)
    actor = gym.create_actor(env, asset, pose, "com_test", 0, 0)

    rb_props = gym.get_actor_rigid_body_properties(env, actor)
    rb_props[0].mass = MASS_KG
    rb_props[0].com = gymapi.Vec3(0.10, 0.0, 0.05)
    rb_props[0].inertia.x = gymapi.Vec3(0.20, 0.0, 0.0)
    rb_props[0].inertia.y = gymapi.Vec3(0.0, 0.30, 0.0)
    rb_props[0].inertia.z = gymapi.Vec3(0.0, 0.0, 0.25)
    gym.set_actor_rigid_body_properties(env, actor, rb_props, False)
    rb_check = gym.get_actor_rigid_body_properties(env, actor)
    accepted_com = [float(rb_check[0].com.x), float(rb_check[0].com.y), float(rb_check[0].com.z)]

    gym.prepare_sim(sim)
    rb_raw = gym.acquire_rigid_body_state_tensor(sim)
    root_raw = gym.acquire_actor_root_state_tensor(sim)
    rb_t = gymtorch.wrap_tensor(rb_raw)
    root_t = gymtorch.wrap_tensor(root_raw)

    root_t.zero_()
    root_t[0, 2] = 5.0
    root_t[0, 6] = 1.0
    root_t[0, 11] = 5.0
    gym.set_actor_root_state_tensor(sim, gymtorch.unwrap_tensor(root_t))

    com_local = torch.tensor(accepted_com, device=rb_t.device, dtype=torch.float32)

    def quat_rot(q: torch.Tensor, v: torch.Tensor) -> torch.Tensor:
        qvec = q[:3]
        qw = q[3]
        t = 2.0 * torch.cross(qvec, v, dim=0)
        return v + qw * t + torch.cross(qvec, t, dim=0)

    v_raw_seq = []
    v_corr_seq = []
    for _ in range(51):
        gym.simulate(sim)
        gym.fetch_results(sim, True)
        gym.refresh_rigid_body_state_tensor(sim)
        r = rb_t[0]
        v_raw = r[7:10].clone()
        w = r[10:13].clone()
        q = r[3:7].clone()
        v_corr = v_raw + torch.cross(w, quat_rot(q, com_local), dim=0)
        v_raw_seq.append(v_raw.detach().cpu().numpy())
        v_corr_seq.append(v_corr.detach().cpu().numpy())

    v_raw_arr = np.asarray(v_raw_seq)
    v_corr_arr = np.asarray(v_corr_seq)
    t_arr = np.arange(len(v_raw_arr), dtype=np.float64) * DT
    raw_dx = float(np.max(np.abs(v_raw_arr[:, 0] - v_raw_arr[0, 0])))
    raw_dz = float(np.max(np.abs((v_raw_arr[:, 2] - v_raw_arr[0, 2]) + G * t_arr)))
    corr_dx = float(np.max(np.abs(v_corr_arr[:, 0] - v_corr_arr[0, 0])))
    corr_dz = float(np.max(np.abs((v_corr_arr[:, 2] - v_corr_arr[0, 2]) + G * t_arr)))
    gym.destroy_sim(sim)
    return {
        "accepted_com": accepted_com,
        "raw_max_err_vx": raw_dx,
        "raw_max_err_vz": raw_dz,
        "origin_plus_w_x_r_max_err_vx": corr_dx,
        "origin_plus_w_x_r_max_err_vz": corr_dz,
        "rb_lin_vel_is_com_vel": bool(raw_dz < 1e-4 and raw_dx < 1e-4),
    }


def make_asset(gym, sim, geom: str):
    opts = gymapi.AssetOptions()
    opts.fix_base_link = False
    if geom == "box":
        return gym.create_box(sim, 0.20, 0.08, 0.04, opts), 0.020
    if geom == "sphere_5mm":
        return gym.create_sphere(sim, 0.005, opts), 0.005
    if geom == "foot_4sphere":
        URDF_PATH.write_text(FOOT_URDF)
        return gym.load_asset(sim, str(URDF_PATH.parent), URDF_PATH.name, opts), 0.035
    raise ValueError(geom)


def run_surface_suite(geom: str, surface: str) -> dict:
    gym = gymapi.acquire_gym()
    sim = gym.create_sim(0, -1, gymapi.SIM_PHYSX, make_sim_params())
    assert sim is not None

    if surface == "plane":
        pp = gymapi.PlaneParams()
        pp.normal = gymapi.Vec3(0.0, 0.0, 1.0)
        pp.static_friction = 1.0
        pp.dynamic_friction = 1.0
        pp.restitution = 0.0
        gym.add_ground(sim, pp)
    elif surface == "trimesh_face":
        verts, tris = build_trimesh_face()
        tm = gymapi.TriangleMeshParams()
        tm.nb_vertices = verts.shape[0]
        tm.nb_triangles = tris.shape[0]
        tm.static_friction = 1.0
        tm.dynamic_friction = 1.0
        tm.restitution = 0.0
        gym.add_triangle_mesh(sim, verts.flatten("C"), tris.flatten("C"), tm)
    elif surface == "trimesh_seam":
        verts, tris = build_trimesh_seam(step_m=0.05, lo_m=-2.0, hi_m=8.0)
        tm = gymapi.TriangleMeshParams()
        tm.nb_vertices = verts.shape[0]
        tm.nb_triangles = tris.shape[0]
        tm.static_friction = 1.0
        tm.dynamic_friction = 1.0
        tm.restitution = 0.0
        gym.add_triangle_mesh(sim, verts.flatten("C"), tris.flatten("C"), tm)
    else:
        raise ValueError(surface)

    asset, z_rest = make_asset(gym, sim, geom)

    envs = []
    origins = []
    masses = []
    for e_idx in range(3):
        env = gym.create_env(sim, gymapi.Vec3(-1.5, -1.5, -1), gymapi.Vec3(1.5, 1.5, 5), 2)
        orig = gym.get_env_origin(env)
        origins.append([float(orig.x), float(orig.y), float(orig.z)])
        pose = gymapi.Transform()
        pose.p = gymapi.Vec3(0.0, 0.0, z_rest + (0.15 if e_idx == 1 else 0.0005))
        actor = gym.create_actor(env, asset, pose, f"a_{e_idx}", e_idx, 0)

        rb_props = gym.get_actor_rigid_body_properties(env, actor)
        rb_props[0].mass = MASS_KG
        rb_props[0].inertia.x = gymapi.Vec3(0.15, 0.0, 0.0)
        rb_props[0].inertia.y = gymapi.Vec3(0.0, 0.25, 0.0)
        rb_props[0].inertia.z = gymapi.Vec3(0.0, 0.0, 0.20)
        gym.set_actor_rigid_body_properties(env, actor, rb_props, True)

        sh_props = gym.get_actor_rigid_shape_properties(env, actor)
        for sp in sh_props:
            sp.friction = 1.0
            sp.restitution = 0.0
        gym.set_actor_rigid_shape_properties(env, actor, sh_props)

        rb_after = gym.get_actor_rigid_body_properties(env, actor)
        masses.append(float(sum(p.mass for p in rb_after)))
        envs.append(env)

    gym.prepare_sim(sim)
    root_t = gymtorch.wrap_tensor(gym.acquire_actor_root_state_tensor(sim))
    rb_t = gymtorch.wrap_tensor(gym.acquire_rigid_body_state_tensor(sim))
    cf_t = gymtorch.wrap_tensor(gym.acquire_net_contact_force_tensor(sim))

    # Settle env 0 (static) & env 2 (slider) for 0.5s while holding env 1 at h=0.15m
    for _ in range(250):
        gym.refresh_actor_root_state_tensor(sim)
        root_t[1, 0:3] = torch.tensor([0.0, 0.0, z_rest + 0.15], device=root_t.device)
        root_t[1, 3:7] = torch.tensor([0.0, 0.0, 0.0, 1.0], device=root_t.device)
        root_t[1, 7:13] = 0.0
        gym.set_actor_root_state_tensor(sim, gymtorch.unwrap_tensor(root_t))
        gym.simulate(sim)
        gym.fetch_results(sim, True)

    # Set env 2 horizontal slide vx0 = 2.5 m/s across >= 6 triangle seams (0.316m / 0.05m)
    gym.refresh_actor_root_state_tensor(sim)
    root_t[2, 0] = 0.0
    root_t[2, 1] = 0.0
    root_t[2, 2] = z_rest
    root_t[2, 3:7] = torch.tensor([0.0, 0.0, 0.0, 1.0], device=root_t.device)
    root_t[2, 7:13] = torch.tensor([2.5, 0.0, 0.0, 0.0, 0.0, 0.0], device=root_t.device)
    gym.set_actor_root_state_tensor(sim, gymtorch.unwrap_tensor(root_t))

    gym.refresh_rigid_body_state_tensor(sim)
    v_init = rb_t[:, 7:10].detach().cpu().numpy().copy()
    x_init = rb_t[:, 0:3].detach().cpu().numpy().copy()

    n_steps = 1000
    f_seq = np.zeros((n_steps, 3, 3), dtype=np.float64)
    v_seq = np.zeros((n_steps + 1, 3, 3), dtype=np.float64)
    x_seq = np.zeros((n_steps + 1, 3, 3), dtype=np.float64)
    v_seq[0] = v_init
    x_seq[0] = x_init

    for k in range(n_steps):
        gym.simulate(sim)
        gym.fetch_results(sim, True)
        gym.refresh_net_contact_force_tensor(sim)
        gym.refresh_rigid_body_state_tensor(sim)
        f_seq[k] = cf_t.detach().cpu().numpy()
        v_seq[k + 1] = rb_t[:, 7:10].detach().cpu().numpy()
        x_seq[k + 1] = rb_t[:, 0:3].detach().cpu().numpy()

    gym.destroy_sim(sim)

    m0, m1, m2 = masses
    mg0, mg1, mg2 = m0 * G, m1 * G, m2 * G

    fz0 = f_seq[:, 0, 2]
    lhs0_z = float(np.sum(fz0) * DT)
    rhs0_z = float(m0 * (v_seq[-1, 0, 2] - v_seq[0, 0, 2]) + mg0 * (n_steps * DT))
    test_a = {
        "mass_kg": m0,
        "fz_mean_over_mg": float(np.mean(fz0) / mg0),
        "fz_std_n": float(np.std(fz0)),
        "fz_min_n": float(np.min(fz0)),
        "fz_p95_n": float(np.quantile(fz0, 0.95)),
        "fz_max_n": float(np.max(fz0)),
        "zero_drop_frac_lt1N": float(np.mean(fz0 < 1.0)),
        "half_drop_frac_lt0p5mg": float(np.mean(fz0 < 0.5 * mg0)),
        "impulse_ratio_z": float(lhs0_z / max(rhs0_z, 1e-9)),
    }

    nb = 500
    fz1 = f_seq[:nb, 1, 2]
    lhs1_z = float(np.sum(fz1) * DT)
    rhs1_z = float(m1 * (v_seq[nb, 1, 2] - v_seq[0, 1, 2]) + mg1 * (nb * DT))
    in_c1 = np.nonzero(fz1 > 1.0)[0]
    first_c1 = int(in_c1[0]) if len(in_c1) > 0 else nb
    post_c1 = fz1[first_c1:] if first_c1 < nb else np.array([])
    assert first_c1 < 200, f"{geom}/{surface} drop failed to make contact: first_c1={first_c1}"
    test_b = {
        "mass_kg": m1,
        "first_contact_step": first_c1,
        "peak_fz_n": float(np.max(fz1)),
        "lhs_z_Ns": lhs1_z,
        "rhs_z_Ns": rhs1_z,
        "impulse_ratio_z": float(lhs1_z / max(rhs1_z, 1e-9)),
        "rel_err_z": float((lhs1_z - rhs1_z) / max(rhs1_z, 1e-9)),
        "post_touch_zero_drop_frac_lt1N": float(np.mean(post_c1 < 1.0)) if post_c1.size else None,
        "post_touch_half_drop_frac": float(np.mean(post_c1 < 0.5 * mg1)) if post_c1.size else None,
        "settled_fz_over_mg": float(np.mean(fz1[-150:]) / mg1),
    }

    nc = 250
    fx2 = f_seq[:nc, 2, 0]
    fz2 = f_seq[:nc, 2, 2]
    lhs2_x = float(np.sum(fx2) * DT)
    rhs2_x = float(m2 * (v_seq[nc, 2, 0] - v_seq[0, 2, 0]))
    lhs2_z = float(np.sum(fz2) * DT)
    rhs2_z = float(m2 * (v_seq[nc, 2, 2] - v_seq[0, 2, 2]) + mg2 * (nc * DT))
    moving_k = np.nonzero(v_seq[:nc, 2, 0] > 0.05)[0]
    k_stop = int(moving_k[-1]) + 1 if len(moving_k) else nc
    assert abs(v_seq[nc, 2, 0]) < 0.05 and x_seq[nc, 2, 0] - x_seq[0, 2, 0] < 0.5, f"{geom}/{surface} slide did not decelerate: {v_seq[nc,2,0]}"
    test_c = {
        "mass_kg": m2,
        "vx0": float(v_seq[0, 2, 0]),
        "vx_end": float(v_seq[nc, 2, 0]),
        "slide_dist_m": float(x_seq[nc, 2, 0] - x_seq[0, 2, 0]),
        "moving_steps": k_stop,
        "lhs_x_Ns": lhs2_x,
        "rhs_x_Ns": rhs2_x,
        "impulse_ratio_x": float(lhs2_x / rhs2_x) if abs(rhs2_x) > 1e-6 else None,
        "lhs_z_Ns": lhs2_z,
        "rhs_z_Ns": rhs2_z,
        "impulse_ratio_z": float(lhs2_z / max(rhs2_z, 1e-9)),
        "moving_zero_drop_frac_lt1N": float(np.mean(fz2[:k_stop] < 1.0)),
        "moving_half_drop_frac": float(np.mean(fz2[:k_stop] < 0.5 * mg2)),
        "moving_fz_mean_over_mg": float(np.mean(fz2[:k_stop]) / mg2),
        "moving_fz_max_over_mg": float(np.max(fz2[:k_stop]) / mg2),
        "all_zero_drop_frac_lt1N": float(np.mean(fz2 < 1.0)),
    }

    return {"env_origins": origins, "static_rest": test_a, "drop_impact": test_b, "slide": test_c}


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    com_check = run_com_convention_test()
    print("COM_CHECK:", json.dumps(com_check, indent=2))
    assert com_check["rb_lin_vel_is_com_vel"], com_check

    suite = {}
    for geom in ("box", "sphere_5mm", "foot_4sphere"):
        suite[geom] = {}
        for surface in ("plane", "trimesh_face", "trimesh_seam"):
            res = run_surface_suite(geom, surface)
            suite[geom][surface] = res
            a, b, c = res["static_rest"], res["drop_impact"], res["slide"]
            print(
                f"{geom:13s} | {surface:12s} | origins={res['env_origins']} | "
                f"rest={a['fz_mean_over_mg']:.5f} drop={a['zero_drop_frac_lt1N']:.3f} | "
                f"impact_z={b['impulse_ratio_z']:.5f} post_drop={b['post_touch_zero_drop_frac_lt1N']:.3f} | "
                f"slide_z={c['impulse_ratio_z']:.5f} slide_x={c['impulse_ratio_x']:.2e} "
                f"mov_drop={c['moving_zero_drop_frac_lt1N']:.3f} dist={c['slide_dist_m']:.3f}m"
            )

    REPORT_PATH.write_text(json.dumps({"com_convention_test": com_check, "calibration_suite": suite}, indent=2))
    print("SAVED:", REPORT_PATH)


if __name__ == "__main__":
    main()
