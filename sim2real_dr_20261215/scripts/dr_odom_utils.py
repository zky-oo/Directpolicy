"""Bounded-age sparse pointmap tracker and non-recursive noisy odometry wrapper."""
from __future__ import annotations

import bisect
import math
import sys

import numpy as np

for _p in (
    "/data/g1_stairs_work/sim2real_dr_20261215/scripts",
    "/data/g1_stairs_work/g1_waist_heightmap_20261201/plan_b_pointmap",
    "/data/g1_stairs_work/g1_waist_heightmap_20261201",
):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from dr_keyframe_utils import (
    KEYFRAME_MAX_AGE_S,
    POINTMAP_SHAPE,
    SparseKeyframeHistoryBuffer,
    compute_keyframe_ages,
    heading_rotation_np,
    select_latest_available_index,
    select_sparse_indices_max_age,
)
from local_heightmap import StanceFootOdometry
from pointmap_sparse import SparsePointMapTracker


class BoundedSparsePointMapTracker(SparsePointMapTracker):
    """SparsePointMapTracker sharing SparseKeyframeHistoryBuffer and decomposed clocks."""

    def __init__(self, dt: float = 0.02, max_age_s: tuple[float, float, float, float] = KEYFRAME_MAX_AGE_S):
        super().__init__(dt=dt)
        self.max_age_s = tuple(float(x) for x in max_age_s)
        self._history_buf = SparseKeyframeHistoryBuffer(max_age_s=self.max_age_s)
        self._frame_seq = 0
        self.last_selected_frame_ids = None
        self.last_clock_snapshot = None

    def add_depth(self, captured, depth, valid, intrinsics, pose, available_time=None, frame_id=None):
        from pointmap_sparse import project_capture_np

        pos, yaw, distance, quat, joints = pose
        frame = project_capture_np(depth, valid, intrinsics, quat, joints)
        fid = self._frame_seq if frame_id is None else int(frame_id)
        self._frame_seq = max(self._frame_seq + 1, fid + 1)
        avail_t = float(captured if available_time is None else available_time)

        sel = self._history_buf.add(fid, float(captured), float(distance), avail_t, payload=(pos, yaw, frame))
        self.keyframes = self._history_buf.entries
        self.last_selected_frame_ids = self._history_buf.last_selected_frame_ids.copy()
        times_s = np.asarray([fr[1] for fr in sel], dtype=np.float64)
        pos_s = np.asarray([fr[4][0] for fr in sel])
        yaw_s = np.asarray([fr[4][1] for fr in sel])
        cached_s = np.stack([fr[4][2] for fr in sel])
        self._selected_avail = np.asarray([fr[3] for fr in sel], dtype=np.float64)
        self.selected = (times_s, pos_s, yaw_s, cached_s)

    def observe(self, when):
        if self.selected is None:
            return np.zeros((4, *POINTMAP_SHAPE), dtype=np.float32), np.zeros(4, dtype=np.float32)
        from pointmap_sparse import align_np

        times, pos, yaw, cached = self.selected
        maps = align_np(cached, pos, yaw, self.pos_o, self.yaw_o, self.floor)
        avails_s = getattr(self, "_selected_avail", times)
        clocks = compute_keyframe_ages(
            float(when),
            times,
            avails_s,
            np.arange(4, dtype=np.int64),
            self.max_age_s,
        )
        self.last_clock_snapshot = {
            "selected_frame_ids": None if self.last_selected_frame_ids is None else self.last_selected_frame_ids.tolist(),
            "capture_span_s": clocks["capture_span_s"].tolist(),
            "latest_transport_latency_s": float(clocks["latest_transport_latency_s"]),
            "latest_consumption_age_s": float(clocks["latest_consumption_age_s"]),
            "consumption_age_s": clocks["consumption_age_s"].tolist(),
            "model_depth_age_s": clocks["model_depth_age_s"].tolist(),
        }
        return maps, clocks["model_depth_age_s"]


class NoisyOdomOnlineSparsePointMaps:
    """Online sparse point-map bank with isolated non-recursive body-frame odometry noise (anti-P0-2)."""

    def __init__(
        self,
        count: int,
        dt: float = 0.02,
        *,
        xy_scale_range: tuple[float, float] = (0.92, 1.08),
        z_scale_range: tuple[float, float] = (0.95, 1.05),
        rw_sigma: tuple[float, float, float] = (0.015, 0.015, 0.025),
        seed: int = 8801,
        max_age_s: tuple[float, float, float, float] = KEYFRAME_MAX_AGE_S,
    ):
        self.count = int(count)
        self.dt = float(dt)
        self.rng = np.random.default_rng(seed)
        self.clean_odoms = [StanceFootOdometry(dt=dt) for _ in range(self.count)]
        self.trackers = [BoundedSparsePointMapTracker(dt=dt, max_age_s=max_age_s) for _ in range(self.count)]
        self.pose_history = [{} for _ in range(self.count)]
        self.maps = [np.zeros((4, 4, 54, 96), dtype=np.float32) for _ in range(self.count)]
        self.ages = [np.zeros(4, dtype=np.float32) for _ in range(self.count)]
        self.last_latest = [-1] * self.count

        x_lo, x_hi = float(xy_scale_range[0]), float(xy_scale_range[1])
        z_lo, z_hi = float(z_scale_range[0]), float(z_scale_range[1])
        self.scale_xy = self.rng.uniform(x_lo, x_hi, size=(self.count, 2)).astype(np.float64)
        self.scale_z = self.rng.uniform(z_lo, z_hi, size=self.count).astype(np.float64)
        self.rw_sigma = np.asarray(rw_sigma, dtype=np.float64)
        self.rw_active = bool(np.any(self.rw_sigma > 0.0))
        self.rw_vel = np.zeros((self.count, 3), dtype=np.float64)

    def reset_env(self, eid: int) -> None:
        self.clean_odoms[eid].reset()
        self.trackers[eid] = BoundedSparsePointMapTracker(dt=self.dt, max_age_s=self.trackers[eid].max_age_s)
        self.pose_history[eid].clear()
        self.maps[eid].fill(0.0)
        self.ages[eid].fill(0.0)
        self.last_latest[eid] = -1
        self.rw_vel[eid].fill(0.0)

    def record_pose(self, eid: int, tick: int, root_rot, joint_pos, sole_pos_b, sole_vel_b, *, external_clean_odom=None) -> tuple:
        yaw, rotation = heading_rotation_np(root_rot)
        if external_clean_odom is None:
            turn_clean, d_clean = self.clean_odoms[eid].update(yaw, rotation, sole_pos_b, sole_vel_b)
        else:
            turn_clean, d_clean = external_clean_odom

        d_noisy = np.asarray(d_clean, dtype=np.float64).copy()
        d_noisy[0] *= self.scale_xy[eid, 0]
        d_noisy[1] *= self.scale_xy[eid, 1]
        d_noisy[2] *= self.scale_z[eid]
        if self.rw_active:
            self.rw_vel[eid] = (
                0.96 * self.rw_vel[eid]
                + math.sqrt(1.0 - 0.96 * 0.96) * self.rw_sigma * self.rng.standard_normal(3)
            )
            d_noisy += self.rw_vel[eid] * self.dt

        pose = self.trackers[eid].record_pose(
            sole_pos_b,
            sole_vel_b,
            root_rot,
            joint_pos,
            external_odom=(float(turn_clean), d_noisy),
        )
        hist = self.pose_history[eid]
        hist[tick] = pose
        if len(hist) > 250:
            del hist[next(iter(hist))]
        return pose

    def update(self, eid: int, record: dict, when: float) -> None:
        tracker = self.trackers[eid]
        if record is not None and len(record["depth_available_time"]) > 0:
            capture_times = record["depth_time"]
            avail_times = record["depth_available_time"]
            latest = select_latest_available_index(capture_times, avail_times, float(when))
            if latest > self.last_latest[eid]:
                captured = float(capture_times[latest])
                cap_tick = int(round(captured / self.dt))
                pose = self.pose_history[eid].get(cap_tick)
                if pose is None or abs(captured - cap_tick * self.dt) > 1e-6 or captured > when + 1e-7:
                    raise RuntimeError(f"Missing causal capture pose: env={eid} tick={cap_tick} time={captured}")
                tracker.add_depth(
                    captured,
                    np.asarray(record["depth"][latest], dtype=np.float32) * 0.001,
                    record["depth_valid"][latest],
                    record["depth_intrinsics"][latest],
                    pose,
                    available_time=float(avail_times[latest]),
                    frame_id=int(latest),
                )
                self.last_latest[eid] = latest
        self.maps[eid], self.ages[eid] = tracker.observe(when)
