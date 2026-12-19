"""Stateless gravity-aligned 3D point-map projection for the waist D455 depth camera.

Projects each depth frame independently into the pelvis-origin heading frame:
  channels: [X_h, Y_h, Z_h_rel, valid] with shape (4, H, W) float32,
where Z_h_rel = Z_h - min(sole_h[0, 2], sole_h[1, 2]).
Zero odometry, zero cross-frame fusion, 100% stateless per frame.
"""
import json
import math
from functools import lru_cache
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F

DEFAULT_CAMERA = "/var/tmp/g1_waist_d455_20261201/camera_waist_d455.json"
IMAGE_SHAPE = (54, 96)
POINTMAP_SHAPE = (4, 54, 96)
MIN_DEPTH_M = 0.10
MAX_DEPTH_M = 2.20
TORSO_OFFSET = (-0.0039635, 0.0, 0.044)


def _rotation_np(axis, angle):
    c, s = math.cos(angle), math.sin(angle)
    if axis == 0:
        return np.array(((1.0, 0.0, 0.0), (0.0, c, -s), (0.0, s, c)), dtype=np.float64)
    if axis == 1:
        return np.array(((c, 0.0, s), (0.0, 1.0, 0.0), (-s, 0.0, c)), dtype=np.float64)
    if axis == 2:
        return np.array(((c, -s, 0.0), (s, c, 0.0), (0.0, 0.0, 1.0)), dtype=np.float64)
    raise ValueError("Invalid axis: {}".format(axis))


@lru_cache(maxsize=8)
def load_camera_extrinsics(camera=DEFAULT_CAMERA):
    """Load camera mount extrinsics (xyz_m, R_cam_torso) cached by path."""
    if isinstance(camera, dict):
        data = camera
    else:
        data = json.loads(Path(camera).read_text())
    cam_xyz = np.asarray(data["xyz_m"], dtype=np.float64)
    r, p, y = np.deg2rad(np.asarray(data["rpy_deg"], dtype=np.float64))
    cam_rot = _rotation_np(2, y) @ _rotation_np(1, p) @ _rotation_np(0, r)
    return cam_xyz, cam_rot


def heading_rotation_np(quat_xyzw):
    """Return (yaw, R_h) mapping pelvis body frame into pelvis heading frame."""
    x, y, z, w = np.asarray(quat_xyzw, dtype=np.float64)
    norm = math.sqrt(x * x + y * y + z * z + w * w)
    if not math.isfinite(norm) or norm == 0.0:
        raise ValueError("Invalid pelvis quaternion")
    x, y, z, w = x / norm, y / norm, z / norm, w / norm
    rotation = np.array((
        (1.0 - 2.0 * (y * y + z * z), 2.0 * (x * y - z * w), 2.0 * (x * z + y * w)),
        (2.0 * (x * y + z * w), 1.0 - 2.0 * (x * x + z * z), 2.0 * (y * z - x * w)),
        (2.0 * (x * z - y * w), 2.0 * (y * z + x * w), 1.0 - 2.0 * (x * x + y * y)),
    ), dtype=np.float64)
    yaw = math.atan2(rotation[1, 0], rotation[0, 0])
    return yaw, _rotation_np(2, -yaw) @ rotation


def torso_fk_np(q_29):
    """Return (torso_pos_b, torso_rot_b) from 29-DOF joint positions or 3 waist angles."""
    if q_29 is None:
        return np.array(TORSO_OFFSET, dtype=np.float64), np.eye(3, dtype=np.float64)
    q_arr = np.asarray(q_29, dtype=np.float64)
    if q_arr.shape[-1] == 3:
        yaw, roll, pitch = q_arr[0], q_arr[1], q_arr[2]
    else:
        yaw, roll, pitch = q_arr[12], q_arr[13], q_arr[14]
    first = _rotation_np(2, float(yaw))
    torso_p = first @ np.array(TORSO_OFFSET, dtype=np.float64)
    torso_r = first @ _rotation_np(0, float(roll)) @ _rotation_np(1, float(pitch))
    return torso_p, torso_r


def camera_pose_np(quat_xyzw, q_29=None, camera=DEFAULT_CAMERA):
    """Compute stateless heading-frame camera pose (p_cam_h, R_cam_h, R_h)."""
    _, r_h = heading_rotation_np(quat_xyzw)
    torso_p, torso_r = torso_fk_np(q_29)
    cam_xyz, cam_rot = load_camera_extrinsics(camera if not isinstance(camera, dict) else DEFAULT_CAMERA)
    if isinstance(camera, dict):
        cam_xyz = np.asarray(camera["xyz_m"], dtype=np.float64)
        r, p, y = np.deg2rad(np.asarray(camera["rpy_deg"], dtype=np.float64))
        cam_rot = _rotation_np(2, y) @ _rotation_np(1, p) @ _rotation_np(0, r)
    p_cam_h = r_h @ (torso_p + torso_r @ cam_xyz)
    r_cam_h = r_h @ torso_r @ cam_rot
    return p_cam_h.astype(np.float32), r_cam_h.astype(np.float32), r_h.astype(np.float32)


@lru_cache(maxsize=16)
def _rays_np(shape, fx, fy, cx, cy):
    rows, columns = np.indices(shape, dtype=np.float32)
    return np.stack((np.ones_like(rows), (cx - columns) / fx, (cy - rows) / fy), axis=-1)


def filter_valid_np(depth, valid):
    """Reject invalid borders and depth discontinuities in a 3x3 window (matches local_heightmap)."""
    valid_b = np.asarray(valid, dtype=bool) & np.isfinite(depth)
    height, width = depth.shape
    filtered = np.zeros_like(valid_b)
    if height < 3 or width < 3:
        return filtered
    center = depth[1:-1, 1:-1]
    dmin = center.copy()
    dmax = center.copy()
    interior = valid_b[1:-1, 1:-1].copy()
    for row, col in ((0, 0), (0, 1), (0, 2), (1, 0), (1, 2), (2, 0), (2, 1), (2, 2)):
        window = np.s_[row:row + height - 2, col:col + width - 2]
        interior &= valid_b[window]
        np.minimum(dmin, depth[window], out=dmin)
        np.maximum(dmax, depth[window], out=dmax)
    filtered[1:-1, 1:-1] = interior & (dmin > 0.38) & ((dmax - dmin) < 0.22)
    return filtered


def _parse_intrinsics_np(K, shape, intrinsics_shape=None):
    k_arr = np.asarray(K, dtype=np.float64)
    if k_arr.shape == (3, 3):
        fx, fy, cx, cy = float(k_arr[0, 0]), float(k_arr[1, 1]), float(k_arr[0, 2]), float(k_arr[1, 2])
    else:
        fx, fy, cx, cy = float(k_arr[0]), float(k_arr[1]), float(k_arr[2]), float(k_arr[3])
    if intrinsics_shape is not None:
        sy = shape[0] / float(intrinsics_shape[0])
        sx = shape[1] / float(intrinsics_shape[1])
        fx, fy = fx * sx, fy * sy
        cx, cy = (cx + 0.5) * sx - 0.5, (cy + 0.5) * sy - 0.5
    return fx, fy, cx, cy


def depth_to_pointmap_np(depth_m, valid, K, sole_pos_b, quat_xyzw, q_29=None,
                         camera=DEFAULT_CAMERA, intrinsics_shape=None):
    """Project a single depth frame to stateless heading-aligned (4, H, W) [X_h, Y_h, Z_h_rel, valid]."""
    depth = np.asarray(depth_m, dtype=np.float32)
    h, w = depth.shape
    fx, fy, cx, cy = _parse_intrinsics_np(K, (h, w), intrinsics_shape)
    p_cam_h, r_cam_h, r_h = camera_pose_np(quat_xyzw, q_29, camera=camera)

    sole_b = np.asarray(sole_pos_b, dtype=np.float32).reshape(2, 3)
    sole_h = sole_b @ r_h.T
    z_floor_ref = float(min(sole_h[0, 2], sole_h[1, 2]))

    rays = _rays_np((h, w), fx, fy, cx, cy)
    # Transform rays into heading frame first: (H, W, 3) @ (3, 3)
    rays_h = rays @ r_cam_h.T
    pts_h = depth[..., None] * rays_h + p_cam_h

    x_h = pts_h[..., 0]
    y_h = pts_h[..., 1]
    z_h = pts_h[..., 2]

    mask = filter_valid_np(depth, valid)
    mask &= (depth > MIN_DEPTH_M) & (depth < MAX_DEPTH_M)
    self_body = (x_h < 0.45) & (np.abs(y_h) < 0.26) & (z_h > -0.38)
    mask &= ~self_body

    out = np.zeros((4, h, w), dtype=np.float32)
    out[0] = np.where(mask, x_h, 0.0)
    out[1] = np.where(mask, y_h, 0.0)
    out[2] = np.where(mask, z_h - z_floor_ref, 0.0)
    out[3] = mask.astype(np.float32)
    return out


# ---------------------------------------------------------------------------
# Batched PyTorch implementation (supports arbitrary leading dims: (B, ...) )
# ---------------------------------------------------------------------------

_PIXEL_GRID_CACHE = {}


def _pixel_grid_torch(h, w, device, dtype):
    key = (h, w, str(device), str(dtype))
    cached = _PIXEL_GRID_CACHE.get(key)
    if cached is not None:
        return cached
    rows = torch.arange(h, device=device, dtype=dtype)[:, None].expand(h, w)
    cols = torch.arange(w, device=device, dtype=dtype)[None, :].expand(h, w)
    _PIXEL_GRID_CACHE[key] = (rows, cols)
    return rows, cols


def _rot_x_torch(angle):
    c, s = torch.cos(angle), torch.sin(angle)
    one = torch.ones_like(c)
    zero = torch.zeros_like(c)
    return torch.stack((
        torch.stack((one, zero, zero), dim=-1),
        torch.stack((zero, c, -s), dim=-1),
        torch.stack((zero, s, c), dim=-1),
    ), dim=-2)


def _rot_y_torch(angle):
    c, s = torch.cos(angle), torch.sin(angle)
    one = torch.ones_like(c)
    zero = torch.zeros_like(c)
    return torch.stack((
        torch.stack((c, zero, s), dim=-1),
        torch.stack((zero, one, zero), dim=-1),
        torch.stack((-s, zero, c), dim=-1),
    ), dim=-2)


def _rot_z_torch(angle):
    c, s = torch.cos(angle), torch.sin(angle)
    one = torch.ones_like(c)
    zero = torch.zeros_like(c)
    return torch.stack((
        torch.stack((c, -s, zero), dim=-1),
        torch.stack((s, c, zero), dim=-1),
        torch.stack((zero, zero, one), dim=-1),
    ), dim=-2)


def heading_rotation_torch(quat_xyzw):
    """Batched (..., 4) xyzw -> (yaw (...), R_h (..., 3, 3))."""
    q = quat_xyzw.to(torch.float32)
    norm = torch.linalg.norm(q, dim=-1, keepdim=True).clamp_min(1e-12)
    q = q / norm
    x, y, z, w = q.unbind(-1)
    r00 = 1.0 - 2.0 * (y * y + z * z)
    r01 = 2.0 * (x * y - z * w)
    r02 = 2.0 * (x * z + y * w)
    r10 = 2.0 * (x * y + z * w)
    r11 = 1.0 - 2.0 * (x * x + z * z)
    r12 = 2.0 * (y * z - x * w)
    r20 = 2.0 * (x * z - y * w)
    r21 = 2.0 * (y * z + x * w)
    r22 = 1.0 - 2.0 * (x * x + y * y)
    rot = torch.stack((
        torch.stack((r00, r01, r02), dim=-1),
        torch.stack((r10, r11, r12), dim=-1),
        torch.stack((r20, r21, r22), dim=-1),
    ), dim=-2)
    yaw = torch.atan2(r10, r00)
    r_h = _rot_z_torch(-yaw) @ rot
    return yaw, r_h


def torso_fk_torch(torso_pos_r_or_q, batch_shape, device, dtype=torch.float32):
    """Resolve torso (pos_b, rot_b) from None, (pos, rot) tuple, q_29, or waist_q3."""
    if torso_pos_r_or_q is None:
        pos = torch.tensor(TORSO_OFFSET, device=device, dtype=dtype).expand(*batch_shape, 3)
        rot = torch.eye(3, device=device, dtype=dtype).expand(*batch_shape, 3, 3)
        return pos, rot
    if isinstance(torso_pos_r_or_q, (tuple, list)) and len(torso_pos_r_or_q) == 2:
        pos, rot = torso_pos_r_or_q
        return pos.to(device=device, dtype=dtype), rot.to(device=device, dtype=dtype)
    q = torso_pos_r_or_q.to(device=device, dtype=dtype)
    if q.shape[-1] == 3:
        yaw, roll, pitch = q[..., 0], q[..., 1], q[..., 2]
    else:
        yaw, roll, pitch = q[..., 12], q[..., 13], q[..., 14]
    first = _rot_z_torch(yaw)
    offset = torch.tensor(TORSO_OFFSET, device=device, dtype=dtype)
    pos = first @ offset
    rot = first @ _rot_x_torch(roll) @ _rot_y_torch(pitch)
    return pos, rot


def filter_valid_torch(depth, valid):
    """Vectorized 3x3 discontinuity and border filter matching filter_valid_np."""
    batch_shape = depth.shape[:-2]
    h, w = depth.shape[-2:]
    finite = torch.isfinite(depth)
    valid_b = valid.bool() & finite
    if h < 3 or w < 3:
        return torch.zeros_like(valid_b)
    d_flat = depth.reshape(-1, 1, h, w)
    v_flat = valid_b.reshape(-1, 1, h, w)
    safe_d = torch.where(finite.reshape(-1, 1, h, w), d_flat, torch.zeros_like(d_flat))
    dmax = F.max_pool2d(safe_d, 3, stride=1, padding=0)
    dmin = -F.max_pool2d(-safe_d, 3, stride=1, padding=0)
    all_valid = (-F.max_pool2d(-v_flat.to(torch.float32), 3, stride=1, padding=0)) > 0.5
    interior = all_valid & (dmin > 0.38) & ((dmax - dmin) < 0.22)
    filtered = torch.zeros_like(v_flat)
    filtered[:, :, 1:-1, 1:-1] = interior
    return filtered.reshape(*batch_shape, h, w)


def depth_to_pointmap_torch(depth_m, valid, K, sole_pos_b, quat_xyzw,
                            torso_pos_r_or_q=None, camera=DEFAULT_CAMERA,
                            intrinsics_shape=None):
    """Batched PyTorch projection: (..., H, W) -> (..., 4, H, W) float32 [X_h, Y_h, Z_h_rel, valid]."""
    depth = depth_m.to(torch.float32)
    device = depth.device
    batch_shape = depth.shape[:-2]
    h, w = depth.shape[-2:]

    _, r_h = heading_rotation_torch(quat_xyzw.to(device=device, dtype=torch.float32))
    torso_p, torso_r = torso_fk_torch(torso_pos_r_or_q, batch_shape, device, torch.float32)

    if isinstance(camera, dict):
        cam_xyz_np = np.asarray(camera["xyz_m"], dtype=np.float32)
        r, p, y = np.deg2rad(np.asarray(camera["rpy_deg"], dtype=np.float64))
        cam_rot_np = (_rotation_np(2, y) @ _rotation_np(1, p) @ _rotation_np(0, r)).astype(np.float32)
    else:
        c_xyz, c_rot = load_camera_extrinsics(camera)
        cam_xyz_np = c_xyz.astype(np.float32)
        cam_rot_np = c_rot.astype(np.float32)

    cam_xyz = torch.as_tensor(cam_xyz_np, device=device, dtype=torch.float32)
    cam_rot = torch.as_tensor(cam_rot_np, device=device, dtype=torch.float32)

    # p_cam_h: (..., 3), r_cam_h: (..., 3, 3)
    p_cam_b = torso_p + torch.einsum("...ij,j->...i", torso_r, cam_xyz)
    p_cam_h = torch.einsum("...ij,...j->...i", r_h, p_cam_b)
    r_cam_h = r_h @ torso_r @ cam_rot

    sole_b = sole_pos_b.to(device=device, dtype=torch.float32).reshape(*batch_shape, 2, 3)
    sole_h = torch.einsum("...ij,...fj->...fi", r_h, sole_b)
    z_floor_ref = torch.minimum(sole_h[..., 0, 2], sole_h[..., 1, 2])  # (...)

    k_t = torch.as_tensor(K, device=device, dtype=torch.float32)
    if k_t.shape[-2:] == (3, 3):
        fx = k_t[..., 0, 0]
        fy = k_t[..., 1, 1]
        cx = k_t[..., 0, 2]
        cy = k_t[..., 1, 2]
    else:
        fx, fy, cx, cy = k_t[..., 0], k_t[..., 1], k_t[..., 2], k_t[..., 3]
    if intrinsics_shape is not None:
        sy = h / float(intrinsics_shape[0])
        sx = w / float(intrinsics_shape[1])
        fx, fy = fx * sx, fy * sy
        cx, cy = (cx + 0.5) * sx - 0.5, (cy + 0.5) * sy - 0.5

    # Expand intrinsics to (*batch_shape, 1, 1)
    while fx.ndim < len(batch_shape):
        fx = fx.unsqueeze(0)
        fy = fy.unsqueeze(0)
        cx = cx.unsqueeze(0)
        cy = cy.unsqueeze(0)
    fx = fx[..., None, None]
    fy = fy[..., None, None]
    cx = cx[..., None, None]
    cy = cy[..., None, None]

    rows, cols = _pixel_grid_torch(h, w, device, torch.float32)
    ray_x = torch.ones((h, w), device=device, dtype=torch.float32).expand(*batch_shape, h, w)
    ray_y = (cx - cols) / fx
    ray_z = (cy - rows) / fy
    rays = torch.stack((ray_x, ray_y, ray_z), dim=-1)  # (..., H, W, 3)

    rays_h = torch.einsum("...hwj,...ij->...hwi", rays, r_cam_h)
    pts_h = depth.unsqueeze(-1) * rays_h + p_cam_h[..., None, None, :]

    x_h = pts_h[..., 0]
    y_h = pts_h[..., 1]
    z_h = pts_h[..., 2]

    mask = filter_valid_torch(depth, valid.to(device=device))
    mask = mask & (depth > MIN_DEPTH_M) & (depth < MAX_DEPTH_M)
    self_body = (x_h < 0.45) & (y_h.abs() < 0.26) & (z_h > -0.38)
    mask = mask & ~self_body

    zero = torch.zeros_like(x_h)
    z_rel = z_h - z_floor_ref[..., None, None]
    out = torch.stack((
        torch.where(mask, x_h, zero),
        torch.where(mask, y_h, zero),
        torch.where(mask, z_rel, zero),
        mask.to(torch.float32),
    ), dim=-3)
    return out
