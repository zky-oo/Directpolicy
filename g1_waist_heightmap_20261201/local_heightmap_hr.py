"""Onboard-only 2.5 cm high-resolution local terrain mapping with zero-blur stationary hold."""
import json
import math
from functools import lru_cache
from pathlib import Path

import numpy as np

from local_heightmap import StanceFootOdometry, _rotation, filter_valid, heading_rotation, torso_fk

X_MIN, X_MAX, NX = -0.20, 1.40, 64
Y_MIN, Y_MAX, NY = -0.40, 0.40, 32
DX = DY = 0.025
x_edges = np.linspace(X_MIN, X_MAX, NX + 1)
y_edges = np.linspace(Y_MIN, Y_MAX, NY + 1)
x_centers = (x_edges[:-1] + x_edges[1:]) / 2
y_centers = (y_edges[:-1] + y_edges[1:]) / 2
_GRID_X, _GRID_Y = (a.ravel().astype(np.float32)
                     for a in np.meshgrid(x_centers, y_centers, indexing="ij"))
_DEFAULT_CAMERA = "/var/tmp/g1_waist_d455_20261201/camera_waist_d455.json"
MAX_AGE = 1.5
HOLD_EPS_M = 0.001
HOLD_TURN_RAD = 0.002
MOTION_SPEED_REF = 0.50


def terrain_mask(x, y, z):
    return ((x >= 0.30) & (x < X_MAX) & (y >= Y_MIN) & (y < Y_MAX)
            & (z >= -1.25) & (z <= 0.25)
            & ~((x < 0.45) & (np.abs(y) < 0.26) & (z > -0.38)))


@lru_cache(maxsize=8)
def _rays(shape, fx, fy, cx, cy):
    rows, columns = np.indices(shape, dtype=np.float32)
    return np.stack((np.ones_like(rows), (cx - columns) / fx, (cy - rows) / fy),
                    axis=-1).reshape(-1, 3)


def rasterize(depth_m, valid, K, p_cam_h, R_cam_h, intrinsics_shape=None):
    depth = np.asarray(depth_m, dtype=np.float32)
    K = np.asarray(K)
    fx, fy, cx, cy = (K[0, 0], K[1, 1], K[0, 2], K[1, 2]) if K.shape == (3, 3) else K
    if intrinsics_shape is not None:
        sy, sx = np.array(depth.shape) / intrinsics_shape
        fx, fy, cx, cy = fx * sx, fy * sy, (cx + 0.5) * sx - 0.5, (cy + 0.5) * sy - 0.5
    mask = filter_valid(depth, valid).ravel()
    flat = depth.ravel()
    pixels = np.flatnonzero(mask & np.isfinite(flat) & (flat > 0))
    points = (flat[pixels, None] * _rays(depth.shape, fx, fy, cx, cy)[pixels]
              ) @ np.asarray(R_cam_h, dtype=np.float32).T
    points += np.asarray(p_cam_h, dtype=np.float32)
    x, y, z = points.T
    keep = terrain_mask(x, y, z)
    ix = np.clip(((x[keep] - X_MIN) / DX).astype(np.intp), 0, NX - 1)
    iy = np.clip(((y[keep] - Y_MIN) / DY).astype(np.intp), 0, NY - 1)
    ids = ix * NY + iy
    z = z[keep]
    if not len(ids):
        return ids, z
    order = np.lexsort((z, ids))
    cells, starts, counts = np.unique(ids[order], return_index=True, return_counts=True)
    lower = starts + (counts - 1) // 2
    upper = starts + counts // 2
    return cells, 0.5 * (z[order[lower]] + z[order[upper]])


class LocalHeightmapTrackerHR:
    def __init__(self, dt=0.02, camera_path=_DEFAULT_CAMERA):
        if dt <= 0:
            raise ValueError("dt must be positive")
        self.dt = dt
        camera = json.loads(Path(camera_path).read_text())
        self.cam_xyz = np.asarray(camera["xyz_m"])
        r, p, y = np.deg2rad(camera["rpy_deg"])
        self.cam_rotation = _rotation(2, y) @ _rotation(1, p) @ _rotation(0, r)
        self.odometry = StanceFootOdometry(dt)
        self.reset()

    def reset(self):
        self.odometry.reset()
        self.z = np.zeros(NX * NY, dtype=np.float32)
        self.valid = self.z.copy()
        self.age = np.full_like(self.z, MAX_AGE)
        self.has_depth = False
        self.last_stamp = None

    def camera_pose(self, rotation, q_29):
        if q_29 is None:
            q_29 = np.zeros(29)
        torso_p, torso_r = torso_fk(q_29)
        return rotation @ (torso_p + torso_r @ self.cam_xyz), rotation @ torso_r @ self.cam_rotation

    def _warp(self, turn, delta, dt_eff):
        c, s = math.cos(turn), math.sin(turn)
        x, y = _GRID_X + delta[0], _GRID_Y + delta[1]
        u = (c * x - s * y - x_centers[0]) / DX
        v = (s * x + c * y - y_centers[0]) / DY
        ix, iy = np.floor(u).astype(np.intp), np.floor(v).astype(np.intp)
        dx, dy = u - ix.astype(np.float32), v - iy.astype(np.float32)
        mass = np.zeros_like(self.valid)
        z = np.zeros_like(mass)
        age = np.zeros_like(mass)
        for i, j, weight in ((ix, iy, (1 - dx) * (1 - dy)), (ix + 1, iy, dx * (1 - dy)),
                             (ix, iy + 1, (1 - dx) * dy), (ix + 1, iy + 1, dx * dy)):
            inside = (i >= 0) & (i < NX) & (j >= 0) & (j < NY)
            idx = np.clip(i * NY + j, 0, NX * NY - 1)
            w = self.valid[idx] * weight * inside
            mass += w
            z += w * self.z[idx]
            age += w * self.age[idx]
        denom = np.maximum(mass, 1e-12)
        decay = math.exp(-dt_eff / MAX_AGE)
        self.age = age / denom + dt_eff
        self.valid = mass * decay
        keep = (self.age <= MAX_AGE + 1e-6) & (self.valid >= 0.05)
        self.valid[~keep] = 0.0
        self.age[~keep] = MAX_AGE
        self.z = np.where(keep, z / denom - delta[2], 0.0)

    def update(self, sole_pos_b, sole_vel_b, quat_xyzw, q_29=None,
               depth_m=None, valid=None, K=None, depth_is_new=False,
               depth_stamp=None, intrinsics_shape=None):
        """Advance one tick with 2.5 cm grid and zero-blur stationary hold."""
        yaw, rotation = heading_rotation(quat_xyzw)
        sole_h = np.asarray(sole_pos_b, dtype=np.float64) @ rotation.T
        z_floor_ref = float(min(sole_h[0, 2], sole_h[1, 2]))
        turn, d_est = self.odometry.update(yaw, rotation, sole_pos_b, sole_vel_b)
        ds = math.sqrt(d_est[0] * d_est[0] + d_est[1] * d_est[1] + d_est[2] * d_est[2])
        if self.has_depth:
            if ds >= HOLD_EPS_M or abs(turn) >= HOLD_TURN_RAD:
                dt_eff = min(self.dt, max(ds, abs(turn) * 0.25) / MOTION_SPEED_REF)
                self._warp(turn, d_est, dt_eff)
        out = np.zeros((4, NX * NY), dtype=np.float32)
        if (depth_m is not None and (depth_is_new or not self.has_depth)
                and (depth_stamp is None or depth_stamp != self.last_stamp)):
            p, r = self.camera_pose(rotation, q_29)
            cells, live_z = rasterize(depth_m, valid, K, p, r, intrinsics_shape)
            prior = self.z[cells]
            blend = (self.valid[cells] > 0) & (np.abs(live_z - prior) < 0.06)
            self.z[cells] = np.where(blend, 0.7 * live_z + 0.3 * prior, live_z)
            self.valid[cells] = 1.0
            self.age[cells] = 0.0
            out[3, cells] = 1.0
            self.has_depth = True
            self.last_stamp = depth_stamp
        out[0] = np.where(self.valid > 0, np.clip(self.z - z_floor_ref, -0.60, 0.80), 0.0)
        out[1] = self.valid
        out[2] = np.minimum(self.age / MAX_AGE, 1.0)
        return out.reshape(4, NX, NY)
