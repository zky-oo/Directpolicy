"""Onboard-only local terrain mapping. IMU input convention is XYZW."""
import json
import math
from functools import lru_cache
from pathlib import Path

import numpy as np

X_MIN, X_MAX, NX = -.20, 1.80, 40
Y_MIN, Y_MAX, NY = -.60, .60, 24
DX = DY = .05
x_edges = np.linspace(X_MIN, X_MAX, NX + 1)
y_edges = np.linspace(Y_MIN, Y_MAX, NY + 1)
x_centers = (x_edges[:-1] + x_edges[1:]) / 2
y_centers = (y_edges[:-1] + y_edges[1:]) / 2
_GRID_X, _GRID_Y = (a.ravel().astype(np.float32)
                     for a in np.meshgrid(x_centers, y_centers, indexing="ij"))
_DEFAULT_CAMERA = "/var/tmp/g1_waist_d455_20261201/camera_waist_d455.json"
MAX_AGE = 1.5


def _rotation(axis, angle):
    c, s = math.cos(angle), math.sin(angle)
    return np.array((
        ((1, 0, 0), (0, c, -s), (0, s, c)),
        ((c, 0, s), (0, 1, 0), (-s, 0, c)),
        ((c, -s, 0), (s, c, 0), (0, 0, 1)),
    )[axis])


def heading_rotation(quat_xyzw):
    x, y, z, w = np.asarray(quat_xyzw, dtype=np.float64)
    norm = math.sqrt(x*x + y*y + z*z + w*w)
    if not math.isfinite(norm) or norm == 0:
        raise ValueError("Invalid pelvis quaternion")
    x, y, z, w = x/norm, y/norm, z/norm, w/norm
    rotation = np.array(((1-2*(y*y+z*z), 2*(x*y-z*w), 2*(x*z+y*w)),
                         (2*(x*y+z*w), 1-2*(x*x+z*z), 2*(y*z-x*w)),
                         (2*(x*z-y*w), 2*(y*z+x*w), 1-2*(x*x+y*y))))
    yaw = math.atan2(rotation[1, 0], rotation[0, 0])
    return yaw, _rotation(2, -yaw) @ rotation


def torso_fk(q_29):
    yaw, roll, pitch = q_29[12:15]
    first = _rotation(2, yaw)
    return first @ (-.0039635, 0., .044), first @ _rotation(0, roll) @ _rotation(1, pitch)


class StanceFootOdometry:
    def reset(self):
        self.yaw = self.sole = None
        self.delta = np.zeros(3)

    def __init__(self, dt):
        self.reset()

    def update(self, yaw, rotation, sole_pos_b, sole_vel_b):
        sole = np.asarray(sole_pos_b) @ rotation.T
        turn = 0.0
        d_est = np.zeros(3)
        if self.sole is not None:
            turn = math.remainder(yaw - self.yaw, 2 * math.pi)
            offsets = self.sole @ _rotation(2, turn) - sole
            diff = offsets - self.delta[None, :]
            xy_pen = diff[:, 0]**2 + diff[:, 1]**2
            z_pen = 4.0 * diff[:, 2]**2
            low_pen = 0.0004 * (sole[:, 2] - sole[:, 2].min())**2
            lift_pen = 4.0 * np.maximum(0.0, -offsets[:, 2] - 0.006)**2
            score = xy_pen + z_pen + low_pen + lift_pen
            best = score.min()
            weights = np.exp(-np.clip((score - best) / (0.003**2), 0.0, 50.0))
            d_est = (weights @ offsets) / (weights.sum() + 1e-12)
            if best > 0.012**2:
                d_est = 0.5 * self.delta + 0.5 * d_est
            d_est[0] = min(0.04, max(-0.04, float(d_est[0])))
            d_est[1] = min(0.04, max(-0.04, float(d_est[1])))
            d_est[2] = min(0.02, max(-0.02, float(d_est[2])))
            self.delta = 0.7 * d_est + 0.3 * self.delta
        self.yaw, self.sole = yaw, sole
        return turn, d_est


def terrain_mask(x, y, z):
    return ((x >= .30) & (x < X_MAX) & (y >= Y_MIN) & (y < Y_MAX)
            & (z >= -1.25) & (z <= .25)
            & ~((x < .45) & (np.abs(y) < .26) & (z > -.38)))


@lru_cache(maxsize=8)
def _rays(shape, fx, fy, cx, cy):
    rows, columns = np.indices(shape, dtype=np.float32)
    # Rows of FLU ray directions indexed by the original image pixel.
    return np.stack((np.ones_like(rows), (cx-columns)/fx, (cy-rows)/fy),
                    axis=-1).reshape(-1, 3)


def filter_valid(depth, valid):
    """Reject invalid borders and depth discontinuities in a 3x3 window."""
    valid = np.asarray(valid, dtype=bool) & np.isfinite(depth)
    height, width = depth.shape
    filtered = np.zeros_like(valid)
    if height < 3 or width < 3:
        return filtered
    center = depth[1:-1, 1:-1]
    dmin, dmax = center.copy(), center.copy()
    interior = valid[1:-1, 1:-1].copy()
    for row, col in ((0, 0), (0, 1), (0, 2), (1, 0), (1, 2),
                     (2, 0), (2, 1), (2, 2)):
        window = np.s_[row:row + height - 2, col:col + width - 2]
        interior &= valid[window]
        np.minimum(dmin, depth[window], out=dmin)
        np.maximum(dmax, depth[window], out=dmax)
    filtered[1:-1, 1:-1] = interior & (dmin > 0.38) & ((dmax - dmin) < 0.22)
    return filtered


def rasterize(depth_m, valid, K, p_cam_h, R_cam_h, intrinsics_shape=None):
    depth = np.asarray(depth_m, dtype=np.float32)
    K = np.asarray(K)
    fx, fy, cx, cy = (K[0, 0], K[1, 1], K[0, 2], K[1, 2]) if K.shape == (3, 3) else K
    if intrinsics_shape is not None:
        sy, sx = np.array(depth.shape) / intrinsics_shape
        fx, fy, cx, cy = fx*sx, fy*sy, (cx+.5)*sx-.5, (cy+.5)*sy-.5
    mask = filter_valid(depth, valid).ravel()
    flat = depth.ravel()
    pixels = np.flatnonzero(mask & np.isfinite(flat) & (flat > 0))
    points = (flat[pixels, None] * _rays(depth.shape, fx, fy, cx, cy)[pixels]
              ) @ np.asarray(R_cam_h, dtype=np.float32).T
    points += np.asarray(p_cam_h, dtype=np.float32)
    x, y, z = points.T
    keep = terrain_mask(x, y, z)
    ids = ((x[keep]-X_MIN)/DX).astype(np.intp)*NY + ((y[keep]-Y_MIN)/DY).astype(np.intp)
    z = z[keep]
    if not len(ids):
        return ids, z
    order = np.lexsort((z, ids))
    cells, starts, counts = np.unique(ids[order], return_index=True, return_counts=True)
    lower = starts + (counts - 1) // 2
    upper = starts + counts // 2
    return cells, .5 * (z[order[lower]] + z[order[upper]])


class LocalHeightmapTracker:
    def __init__(self, dt=.02, camera_path=_DEFAULT_CAMERA):
        if dt <= 0:
            raise ValueError("dt must be positive")
        self.dt = dt
        self.decay = math.exp(-dt / MAX_AGE)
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

    def _warp(self, turn, delta):
        c, s = math.cos(turn), math.sin(turn)
        x, y = _GRID_X + delta[0], _GRID_Y + delta[1]
        u = (c*x - s*y - x_centers[0]) / DX
        v = (s*x + c*y - y_centers[0]) / DY
        ix, iy = np.floor(u).astype(np.intp), np.floor(v).astype(np.intp)
        dx, dy = u - ix.astype(np.float32), v - iy.astype(np.float32)
        mass = np.zeros_like(self.valid)
        z = np.zeros_like(mass)
        age = np.zeros_like(mass)
        for i, j, weight in ((ix, iy, (1-dx)*(1-dy)), (ix+1, iy, dx*(1-dy)),
                             (ix, iy+1, (1-dx)*dy), (ix+1, iy+1, dx*dy)):
            inside = (i >= 0) & (i < NX) & (j >= 0) & (j < NY)
            idx = np.clip(i*NY+j, 0, NX*NY-1)
            w = self.valid[idx] * weight * inside
            mass += w
            z += w * self.z[idx]
            age += w * self.age[idx]
        denom = np.maximum(mass, 1e-12)
        self.age = age / denom + self.dt
        self.valid = mass * self.decay
        keep = (self.age <= MAX_AGE + 1e-6) & (self.valid >= .05)
        self.valid[~keep] = 0
        self.age[~keep] = MAX_AGE
        self.z = np.where(keep, z / denom - delta[2], 0.)

    def update(self, sole_pos_b, sole_vel_b, quat_xyzw, q_29=None,
               depth_m=None, valid=None, K=None, depth_is_new=False,
               depth_stamp=None, intrinsics_shape=None):
        """Advance one tick. Pass a unique capture stamp to guard against stale frames."""
        yaw, rotation = heading_rotation(quat_xyzw)
        sole_h = np.asarray(sole_pos_b, dtype=np.float64) @ rotation.T
        z_floor_ref = float(min(sole_h[0, 2], sole_h[1, 2]))
        turn, d_est = self.odometry.update(yaw, rotation, sole_pos_b, sole_vel_b)
        if self.has_depth:
            self._warp(turn, d_est)
        out = np.zeros((4, NX * NY), dtype=np.float32)
        if (depth_m is not None and (depth_is_new or not self.has_depth)
                and (depth_stamp is None or depth_stamp != self.last_stamp)):
            p, r = self.camera_pose(rotation, q_29)
            cells, live_z = rasterize(depth_m, valid, K, p, r, intrinsics_shape)
            prior = self.z[cells]
            blend = (self.valid[cells] > 0) & (np.abs(live_z-prior) < .06)
            self.z[cells] = np.where(blend, .7*live_z + .3*prior, live_z)
            self.valid[cells] = 1.
            self.age[cells] = 0.
            out[3, cells] = 1.
            self.has_depth = True
            self.last_stamp = depth_stamp
        out[0] = np.where(self.valid > 0, np.clip(self.z - z_floor_ref, -.60, .80), 0.)
        out[1] = self.valid
        out[2] = np.minimum(self.age / MAX_AGE, 1.)
        return out.reshape(4, NX, NY)
