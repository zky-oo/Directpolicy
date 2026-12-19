"""Gate B0 geometry unit tests for stateless 3D point-map projection (CPU-only)."""
import json
import math
import sys
import time
from pathlib import Path

import h5py
import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
from pointmap_3d import (
    DEFAULT_CAMERA,
    camera_pose_np,
    depth_to_pointmap_np,
    depth_to_pointmap_torch,
    heading_rotation_np,
)


def _quat_from_rpy(roll, pitch, yaw):
    cr, sr = math.cos(roll * 0.5), math.sin(roll * 0.5)
    cp, sp = math.cos(pitch * 0.5), math.sin(pitch * 0.5)
    cy, sy = math.cos(yaw * 0.5), math.sin(yaw * 0.5)
    w = cr * cp * cy + sr * sp * sy
    x = sr * cp * cy - cr * sp * sy
    y = cr * sp * cy + sr * cp * sy
    z = cr * cp * sy - sr * sp * cy
    return np.array([x, y, z, w], dtype=np.float64)


def _synthetic_intrinsics():
    return np.array([
        [39.280552, 0.0, 47.7],
        [0.0, 39.280552, 26.7],
        [0.0, 0.0, 1.0],
    ], dtype=np.float32)


def _raycast_stair(K, quat_xyzw, q_29, pelvis_z=0.75, riser_x=None, riser_h=0.15):
    """Exact raycast against flat floor z=0 or step at x=riser_x with height riser_h."""
    h, w = 54, 96
    fx, fy, cx, cy = float(K[0, 0]), float(K[1, 1]), float(K[0, 2]), float(K[1, 2])
    rows, cols = np.indices((h, w), dtype=np.float64)
    rays_cam = np.stack((np.ones_like(rows), (cx - cols) / fx, (cy - rows) / fy), axis=-1)
    p_cam_h, r_cam_h, r_h = camera_pose_np(quat_xyzw, q_29)
    p_cam_w = np.array([0.0, 0.0, pelvis_z], dtype=np.float64) + p_cam_h.astype(np.float64)
    rays_w = rays_cam @ r_cam_h.astype(np.float64).T

    depth = np.full((h, w), 2.5, dtype=np.float32)
    valid = np.zeros((h, w), dtype=bool)
    dz = rays_w[..., 2]
    dx = rays_w[..., 0]

    # Intersect z = 0
    down = dz < -1e-6
    t0 = np.where(down, -p_cam_w[2] / np.where(down, dz, -1.0), -1.0)
    x0 = p_cam_w[0] + t0 * dx

    if riser_x is None:
        hit = down & (t0 > 0.15) & (t0 < 2.15)
        depth[hit] = t0[hit].astype(np.float32)
        valid[hit] = True
    else:
        # Intersect z = riser_h (tread) and x = riser_x (riser face)
        t_tread = np.where(down, (riser_h - p_cam_w[2]) / np.where(down, dz, -1.0), -1.0)
        x_tread = p_cam_w[0] + t_tread * dx

        fwd = dx > 1e-6
        t_riser = np.where(fwd, (riser_x - p_cam_w[0]) / np.where(fwd, dx, 1.0), -1.0)
        z_riser = p_cam_w[2] + t_riser * dz

        t_best = np.full((h, w), np.inf, dtype=np.float64)
        # Floor hit before riser_x
        m_floor = down & (t0 > 0.15) & (x0 < riser_x)
        t_best = np.where(m_floor & (t0 < t_best), t0, t_best)
        # Tread hit at x >= riser_x
        m_tread = down & (t_tread > 0.15) & (x_tread >= riser_x)
        t_best = np.where(m_tread & (t_tread < t_best), t_tread, t_best)
        # Riser vertical face hit with 0 <= z <= riser_h
        m_riser = fwd & (t_riser > 0.15) & (z_riser >= 0.0) & (z_riser <= riser_h)
        t_best = np.where(m_riser & (t_riser < t_best), t_riser, t_best)

        hit = np.isfinite(t_best) & (t_best < 2.15)
        depth[hit] = t_best[hit].astype(np.float32)
        valid[hit] = True

    # Soles resting on world z=0 in pelvis body frame
    sole_w = np.array([[0.0, 0.10, -pelvis_z], [0.0, -0.10, -pelvis_z]], dtype=np.float64)
    sole_b = sole_w @ r_h.astype(np.float64)
    return depth, valid, sole_b.astype(np.float32)


def test_flat_floor():
    K = _synthetic_intrinsics()
    quat = _quat_from_rpy(0.0, 0.0, 0.35)
    q_29 = np.zeros(29, dtype=np.float32)
    depth, valid, sole_b = _raycast_stair(K, quat, q_29, pelvis_z=0.75, riser_x=None)
    pm = depth_to_pointmap_np(depth, valid, K, sole_b, quat, q_29)
    assert pm.shape == (4, 54, 96) and pm.dtype == np.float32
    m = pm[3] > 0.5
    assert m.sum() > 500
    max_err = float(np.max(np.abs(pm[2, m])))
    assert max_err < 1e-4, "Flat floor Z_h_rel max_err={}".format(max_err)
    assert np.all(pm[:3, ~m] == 0.0)
    print("PASS flat_floor: valid_px={} max_z_err={:.2e} m".format(int(m.sum()), max_err))


def test_stair_riser():
    K = _synthetic_intrinsics()
    quat = _quat_from_rpy(0.0, 0.0, 0.0)
    q_29 = np.zeros(29, dtype=np.float32)
    depth, valid, sole_b = _raycast_stair(K, quat, q_29, pelvis_z=0.75, riser_x=0.90, riser_h=0.15)
    pm = depth_to_pointmap_np(depth, valid, K, sole_b, quat, q_29)
    m = pm[3] > 0.5
    x_h, z_rel = pm[0, m], pm[2, m]
    # Floor pixels (x < 0.895) and tread pixels (x > 0.905)
    floor_m = x_h < 0.895
    tread_m = x_h > 0.905
    assert floor_m.sum() > 100 and tread_m.sum() > 100
    floor_err = float(np.max(np.abs(z_rel[floor_m] - 0.0)))
    tread_err = float(np.max(np.abs(z_rel[tread_m] - 0.150)))
    tread_min_x = float(x_h[tread_m].min())
    assert floor_err < 1e-3, "Floor err {}".format(floor_err)
    assert tread_err < 1e-3, "Tread err {}".format(tread_err)
    assert 0.90 <= tread_min_x < 0.98, "Tread starts at {}".format(tread_min_x)
    print("PASS stair_riser: floor_err={:.2e} m, tread_err={:.2e} m, tread_start_x={:.4f} m".format(
        floor_err, tread_err, tread_min_x))


def test_pitch_invariance():
    K = _synthetic_intrinsics()
    q_29 = np.zeros(29, dtype=np.float32)
    q_29[12:15] = [0.05, -0.03, 0.08]
    errs = {}
    for deg in (-10.0, 0.0, 10.0):
        quat = _quat_from_rpy(0.02, math.radians(deg), 0.75)
        depth, valid, sole_b = _raycast_stair(K, quat, q_29, pelvis_z=0.75, riser_x=0.90, riser_h=0.15)
        pm = depth_to_pointmap_np(depth, valid, K, sole_b, quat, q_29)
        m = pm[3] > 0.5
        x_h, z_rel = pm[0, m], pm[2, m]
        # Exact ground-truth world elevation at (x_h, y_h)
        # Note riser face at x_h == 0.90 has 0 <= z <= 0.15
        floor_m = x_h < 0.899
        tread_m = x_h > 0.901
        err_f = float(np.max(np.abs(z_rel[floor_m] - 0.0)))
        err_t = float(np.max(np.abs(z_rel[tread_m] - 0.15)))
        max_err = max(err_f, err_t)
        assert max_err < 1e-3, "Pitch {} deg err {}".format(deg, max_err)
        errs[deg] = max_err
    print("PASS pitch_invariance (-10, 0, +10 deg): max_err={}".format(
        {k: round(v, 7) for k, v in errs.items()}))


def test_real_episode_and_torch_parity():
    ep = Path("/var/tmp/g1_waist_heightmap_20261201/far_stairs_83001/episode_001.h5")
    with h5py.File(ep, "r") as f:
        t = f["time"][:]
        dt = f["depth_time"][:]
        n_frames = 16
        k_idx = np.linspace(10, len(dt) - 10, n_frames, dtype=int)
        depths = f["depth"][k_idx].astype(np.float32) * 0.001
        valids = f["depth_valid"][k_idx]
        Ks = f["depth_intrinsics"][k_idx]
        cidx = np.rint(dt[k_idx] / 0.02).astype(int)
        quats = f["root_rot"][cidx]
        q29s = f["joint_pos"][cidx]
        soles = f["foot_sole_pos"][cidx]

    np_maps = np.stack([
        depth_to_pointmap_np(depths[i], valids[i], Ks[i], soles[i], quats[i], q29s[i])
        for i in range(n_frames)
    ], axis=0)
    assert np.isfinite(np_maps).all()
    assert np_maps[:, 3].sum() > 1000 * n_frames

    # PyTorch batched check (B=4, T=4, H, W)
    B, T = 4, 4
    d_t = torch.from_numpy(depths.reshape(B, T, 54, 96))
    v_t = torch.from_numpy(valids.reshape(B, T, 54, 96))
    k_t = torch.from_numpy(Ks.reshape(B, T, 3, 3))
    s_t = torch.from_numpy(soles.reshape(B, T, 2, 3))
    q_t = torch.from_numpy(quats.reshape(B, T, 4))
    j_t = torch.from_numpy(q29s.reshape(B, T, 29))

    th_maps = depth_to_pointmap_torch(d_t, v_t, k_t, s_t, q_t, j_t).numpy().reshape(n_frames, 4, 54, 96)
    max_diff = float(np.max(np.abs(np_maps - th_maps)))
    assert max_diff < 1e-5, "NumPy vs Torch max_diff={}".format(max_diff)

    # Also test intrinsics_shape scaling & q_29=None parity
    np_none = depth_to_pointmap_np(depths[0], valids[0], Ks[0], soles[0], quats[0], None)
    th_none = depth_to_pointmap_torch(
        torch.from_numpy(depths[0]), torch.from_numpy(valids[0]),
        torch.from_numpy(Ks[0]), torch.from_numpy(soles[0]),
        torch.from_numpy(quats[0]), None
    ).numpy()
    assert float(np.max(np.abs(np_none - th_none))) < 1e-5

    # Benchmark CPU latency per frame (depth_to_pointmap_np)
    # Warmup
    for _ in range(20):
        depth_to_pointmap_np(depths[0], valids[0], Ks[0], soles[0], quats[0], q29s[0])
    iters = 500
    t0 = time.perf_counter()
    for i in range(iters):
        idx = i % n_frames
        depth_to_pointmap_np(depths[idx], valids[idx], Ks[idx], soles[idx], quats[idx], q29s[idx])
    cpu_ms = (time.perf_counter() - t0) * 1000.0 / iters
    assert cpu_ms < 0.35, "CPU latency too slow: {:.3f} ms".format(cpu_ms)
    print("PASS real_episode_and_torch_parity: max_diff={:.2e}, cpu_ms={:.4f} ms/frame".format(
        max_diff, cpu_ms))


if __name__ == "__main__":
    test_flat_floor()
    test_stair_riser()
    test_pitch_invariance()
    test_real_episode_and_torch_parity()
    print("GATE_B0_PASS")
