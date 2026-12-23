"""Causal distance keyframes and capture-to-current heading alignment."""
import math

import numpy as np

from local_heightmap import StanceFootOdometry
from pointmap_3d import (
    POINTMAP_SHAPE, depth_to_pointmap_np, depth_to_pointmap_torch,
    heading_rotation_np, heading_rotation_torch,
)

KEYFRAME_DIST_M = (0.54, 0.36, 0.18, 0.0)
KEYFRAME_TIME_S = (0.90, 0.60, 0.30, 0.0)


def select_sparse_indices(cum_dist, depth_time, latest):
    """Return four causal indices with chronological ordering at mode transitions."""
    distance = np.asarray(cum_dist)[:latest + 1]
    times = np.asarray(depth_time)[:latest + 1]
    indices = np.empty(4, dtype=np.int64)
    indices[3] = latest
    for slot in (2, 1, 0):
        limit = distance[latest] - KEYFRAME_DIST_M[slot]
        if limit + 1e-9 >= distance[0]:
            index = np.searchsorted(distance, limit + 1e-9, side="right") - 1
        else:
            limit = times[latest] - KEYFRAME_TIME_S[slot]
            index = np.searchsorted(times, limit + 1e-9, side="right") - 1
        # A pause near episode start can make the time fallback newer than
        # the next distance-selected slot. Cap it at that slot.
        indices[slot] = max(0, min(index, indices[slot + 1]))
    return indices


def project_capture_np(depth, valid, intrinsics, quat, joints):
    return depth_to_pointmap_np(depth, valid, intrinsics, np.zeros((2, 3)), quat, joints)


def project_capture_torch(depth, valid, intrinsics, quat, joints):
    sole = quat.new_zeros((*quat.shape[:-1], 2, 3))
    return depth_to_pointmap_torch(depth, valid, intrinsics, sole, quat, joints)


def align_np(frames, cap_pos, cap_yaw, pos, yaw, floor):
    delta = np.remainder(cap_yaw - yaw + np.pi, 2 * np.pi) - np.pi
    c = np.cos(delta).astype(np.float32)[..., None, None]
    s = np.sin(delta).astype(np.float32)[..., None, None]
    dx, dy, dz = np.moveaxis(np.asarray(cap_pos - pos, dtype=np.float32), -1, 0)
    cy, sy = math.cos(yaw), math.sin(yaw)
    x, y, z, valid = np.moveaxis(frames, -3, 0)
    xt = c * x - s * y + (cy * dx + sy * dy)[..., None, None]
    yt = s * x + c * y + (-sy * dx + cy * dy)[..., None, None]
    zt = z + (dz - floor)[..., None, None]
    keep = ((valid > 0) & (xt >= -0.40) & (xt <= 2.20) &
            (np.abs(yt) <= 1.20) & (zt >= -0.80) & (zt <= 0.80))
    out = np.stack((xt, yt, zt, keep), axis=-3)
    np.copyto(out[..., :3, :, :], 0, where=~keep[..., None, :, :])
    return out


def align_torch(frames, cap_pos, cap_yaw, pos, yaw, floor, drift=None):
    import torch

    delta = cap_yaw - yaw[..., None]
    dx, dy, dz = (cap_pos - pos[..., None, :]).unbind(-1)
    cy, sy = yaw.cos()[..., None], yaw.sin()[..., None]
    tx, ty = cy * dx + sy * dy, -sy * dx + cy * dy
    if drift is not None:
        ex, ey, ez, eyaw = drift.unbind(-1)
        tx, ty, dz, delta = tx + ex, ty + ey, dz + ez, delta + eyaw
    delta = torch.remainder(delta + math.pi, 2 * math.pi) - math.pi
    c, s = delta.cos()[..., None, None], delta.sin()[..., None, None]
    x, y, z, valid = frames.unbind(-3)
    xt = c * x - s * y + tx[..., None, None]
    yt = s * x + c * y + ty[..., None, None]
    zt = z + (dz - floor[..., None])[..., None, None]
    keep = ((valid > 0) & (xt >= -0.40) & (xt <= 2.20) &
            (yt.abs() <= 1.20) & (zt >= -0.80) & (zt <= 0.80))
    return torch.stack((
        torch.where(keep, xt, 0.0), torch.where(keep, yt, 0.0),
        torch.where(keep, zt, 0.0), keep.to(frames.dtype),
    ), dim=-3)


class SparsePointMapTracker:
    def __init__(self, dt=0.02):
        self.odom = StanceFootOdometry(dt=dt)
        self.pos_o = np.zeros(3)
        self.yaw_o = self.cum_dist = self.floor = 0.0
        self.keyframes = []
        self.selected = None

    def record_pose(self, sole_pos_b, sole_vel_b, root_rot, joint_pos, external_odom=None):
        yaw, rotation = heading_rotation_np(root_rot)
        odom = self.odom.update(yaw, rotation, sole_pos_b, sole_vel_b)
        turn, (dx, dy, dz) = odom if external_odom is None else external_odom
        self.yaw_o = math.remainder(self.yaw_o + turn, 2 * math.pi)
        c, s = math.cos(self.yaw_o), math.sin(self.yaw_o)
        self.pos_o += (c * dx - s * dy, s * dx + c * dy, dz)
        distance = math.hypot(dx, dy)
        if distance > 0.001:
            self.cum_dist += distance
        self.floor = (sole_pos_b @ rotation[2]).min()
        return (self.pos_o.copy(), self.yaw_o, self.cum_dist, root_rot.copy(), joint_pos.copy())

    def add_depth(self, captured, depth, valid, intrinsics, pose):
        pos, yaw, distance, quat, joints = pose
        frame = project_capture_np(depth, valid, intrinsics, quat, joints)
        latest = (captured, distance, pos, yaw, frame)
        if self.keyframes:
            last_time, last_dist = self.keyframes[-1][:2]
            if distance - last_dist >= 0.03 - 1e-9 or captured - last_time >= 0.08 - 1e-9:
                self.keyframes.append(latest)
        else:
            self.keyframes.append(latest)
        # Travel is nondecreasing. If the second frame already covers the
        # furthest distance target, the oldest cannot be selected again.
        if (len(self.keyframes) > 64 and
                self.keyframes[1][1] <= distance - KEYFRAME_DIST_M[0] + 1e-9):
            del self.keyframes[0]
        elif len(self.keyframes) > 64:
            # Keep all 12 recent samples. Older samples with redundant travel
            # coordinates go first, preserving the distance coverage during pauses.
            frames = self.keyframes
            oldest_eligible = len(frames) - 12
            drop = min(
                range(1, oldest_eligible),
                key=lambda i: min(frames[i][1] - frames[i - 1][1],
                                  frames[i + 1][1] - frames[i][1]),
            )
            del frames[drop]

        frames = self.keyframes
        if frames[-1] is not latest:
            frames = frames + [latest]
        times, distances, *_ = zip(*frames)
        idx = select_sparse_indices(distances, times, len(frames) - 1)
        times, _, pos, yaw, cached = zip(*(frames[i] for i in idx))
        self.selected = (np.asarray(times), np.asarray(pos), np.asarray(yaw), np.stack(cached))

    def observe(self, when):
        if self.selected is None:
            return np.zeros((4, *POINTMAP_SHAPE), dtype=np.float32), np.zeros(4, dtype=np.float32)
        times, pos, yaw, cached = self.selected
        maps = align_np(cached, pos, yaw, self.pos_o, self.yaw_o, self.floor)
        ages = np.clip(when - times, 0.0, 1.5).astype(np.float32)
        return maps, ages
