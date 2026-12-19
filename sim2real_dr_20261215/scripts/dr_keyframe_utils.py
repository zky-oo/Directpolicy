"""Pure-NumPy keyframe selection, unified clock decomposition, and heading utilities."""
from __future__ import annotations

import math
from typing import Dict, Tuple

import numpy as np

KEYFRAME_DIST_M: Tuple[float, float, float, float] = (0.54, 0.36, 0.18, 0.0)
KEYFRAME_TIME_S: Tuple[float, float, float, float] = (0.90, 0.60, 0.30, 0.0)
KEYFRAME_MAX_AGE_S: Tuple[float, float, float, float] = (1.50, 1.00, 0.50, 0.0)
KEYFRAME_MIN_DIST_STEP_M: float = 0.03
KEYFRAME_MIN_TIME_STEP_S: float = 0.08
KEYFRAME_MAX_BUFFER: int = 64
KEYFRAME_KEEP_RECENT: int = 12
POINTMAP_SHAPE: Tuple[int, int, int] = (4, 54, 96)


def _rotation_np(axis: int, angle: float) -> np.ndarray:
    c, s = math.cos(angle), math.sin(angle)
    if axis == 0:
        return np.array(((1.0, 0.0, 0.0), (0.0, c, -s), (0.0, s, c)), dtype=np.float64)
    if axis == 1:
        return np.array(((c, 0.0, s), (0.0, 1.0, 0.0), (-s, 0.0, c)), dtype=np.float64)
    if axis == 2:
        return np.array(((c, -s, 0.0), (s, c, 0.0), (0.0, 0.0, 1.0)), dtype=np.float64)
    raise ValueError(f"Invalid axis: {axis}")


def heading_rotation_np(quat_xyzw) -> Tuple[float, np.ndarray]:
    """Return (yaw, R_h) mapping pelvis body frame into pelvis heading frame."""
    x, y, z, w = np.asarray(quat_xyzw, dtype=np.float64)
    norm = math.sqrt(x * x + y * y + z * z + w * w)
    if not math.isfinite(norm) or norm == 0.0:
        raise ValueError("Invalid pelvis quaternion")
    x, y, z, w = x / norm, y / norm, z / norm, w / norm
    rotation = np.array(
        (
            (1.0 - 2.0 * (y * y + z * z), 2.0 * (x * y - z * w), 2.0 * (x * z + y * w)),
            (2.0 * (x * y + z * w), 1.0 - 2.0 * (x * x + z * z), 2.0 * (y * z - x * w)),
            (2.0 * (x * z - y * w), 2.0 * (y * z + x * w), 1.0 - 2.0 * (x * x + y * y)),
        ),
        dtype=np.float64,
    )
    yaw = math.atan2(rotation[1, 0], rotation[0, 0])
    return yaw, _rotation_np(2, -yaw) @ rotation


def select_sparse_indices_max_age(
    cum_dist,
    depth_time,
    latest: int,
    max_age_s: Tuple[float, float, float, float] = KEYFRAME_MAX_AGE_S,
) -> np.ndarray:
    """Select 4 causal sparse keyframe indices bounded by KEYFRAME_MAX_AGE_S."""
    distance = np.asarray(cum_dist)[: latest + 1]
    times = np.asarray(depth_time)[: latest + 1]
    indices = np.empty(4, dtype=np.int64)
    indices[3] = latest
    for slot in (2, 1, 0):
        limit = distance[latest] - KEYFRAME_DIST_M[slot]
        if limit + 1e-9 >= distance[0]:
            index = int(np.searchsorted(distance, limit + 1e-9, side="right") - 1)
        else:
            t_limit = times[latest] - KEYFRAME_TIME_S[slot]
            index = int(np.searchsorted(times, t_limit + 1e-9, side="right") - 1)
        min_time = times[latest] - float(max_age_s[slot]) - 1e-9
        min_idx = int(np.searchsorted(times, min_time, side="left"))
        index = max(index, min_idx)
        indices[slot] = max(0, min(index, int(indices[slot + 1])))
    return indices


def select_latest_available_index(depth_time, depth_available_time, when_s, eps: float = 1e-7):
    """Return latest causal frame index i where depth_time[i] <= when_s and depth_available_time[i] <= when_s."""
    times = np.asarray(depth_time, dtype=np.float64)
    avail = np.asarray(depth_available_time, dtype=np.float64)
    scalar = np.ndim(when_s) == 0
    if len(times) == 0 or len(avail) == 0:
        return -1 if scalar else np.full(np.asarray(when_s).shape, -1, dtype=np.int64)
    if len(times) != len(avail):
        raise ValueError(f"depth_time length {len(times)} != depth_available_time length {len(avail)}")
    when_arr = np.asarray(when_s, dtype=np.float64)
    by_avail = np.searchsorted(avail, when_arr + eps, side="right")
    by_cap = np.searchsorted(times, when_arr + eps, side="right")
    latest = np.minimum(by_avail, by_cap) - 1
    if scalar:
        return int(latest)
    return latest.astype(np.int64)


def compute_keyframe_ages(
    when_s,
    depth_time,
    depth_available_time,
    selected_indices,
    max_age_s: Tuple[float, float, float, float] = KEYFRAME_MAX_AGE_S,
) -> Dict[str, np.ndarray]:
    """Decompose keyframe clocks into capture span, transport latency, and true consumption age.

    Capture span is measured relative to the latest acquired available keyframe (`times[sel[:, 3]]`),
    which matches `select_sparse_indices_max_age`'s bound `KEYFRAME_MAX_AGE_S`.
    Consumption age is measured relative to control consumption time `when_s`.
    """
    times = np.asarray(depth_time, dtype=np.float64)
    avail = np.asarray(depth_available_time, dtype=np.float64)
    sel = np.asarray(selected_indices, dtype=np.int64)
    scalar = sel.ndim == 1
    if scalar:
        sel_2d = sel[None, :]
        when_arr = np.array([float(when_s)], dtype=np.float64)
    else:
        sel_2d = sel
        when_arr = np.asarray(when_s, dtype=np.float64).reshape(-1)
    n = sel_2d.shape[0]
    if sel_2d.shape[1] != 4 or len(when_arr) != n:
        raise ValueError(f"Shape mismatch: when={when_arr.shape}, selected={sel_2d.shape}")

    capture_span = np.full((n, 4), -1.0, dtype=np.float64)
    consumption_age = np.full((n, 4), -1.0, dtype=np.float64)
    model_depth_age = np.zeros((n, 4), dtype=np.float32)
    latest_transport_lat = np.full((n,), -1.0, dtype=np.float64)
    latest_consumption_age = np.full((n,), -1.0, dtype=np.float64)

    valid = (sel_2d >= 0).all(axis=1)
    if np.any(valid):
        sel_v = sel_2d[valid]
        latest_idx = sel_v[:, 3]
        t_latest = times[latest_idx]
        t_avail_latest = avail[latest_idx]
        t_sel = times[sel_v]
        w_v = when_arr[valid]

        span_v = np.maximum(0.0, t_latest[:, None] - t_sel)
        cons_v = np.maximum(0.0, w_v[:, None] - t_sel)
        lat_trans_v = np.maximum(0.0, t_avail_latest - t_latest)
        lat_cons_v = np.maximum(0.0, w_v - t_latest)

        capture_span[valid] = span_v
        consumption_age[valid] = cons_v
        model_depth_age[valid] = np.clip(cons_v, 0.0, float(max_age_s[0])).astype(np.float32)
        latest_transport_lat[valid] = lat_trans_v
        latest_consumption_age[valid] = lat_cons_v

    if scalar:
        return {
            "capture_span_s": capture_span[0],
            "latest_transport_latency_s": float(latest_transport_lat[0]),
            "latest_consumption_age_s": float(latest_consumption_age[0]),
            "consumption_age_s": consumption_age[0],
            "model_depth_age_s": model_depth_age[0],
        }
    return {
        "capture_span_s": capture_span,
        "latest_transport_latency_s": latest_transport_lat,
        "latest_consumption_age_s": latest_consumption_age,
        "consumption_age_s": consumption_age,
        "model_depth_age_s": model_depth_age,
    }


def check_capture_span_within_limit(
    capture_span_s,
    max_age_s: Tuple[float, float, float, float] = KEYFRAME_MAX_AGE_S,
    atol: float = 1e-5,
) -> bool:
    span = np.asarray(capture_span_s, dtype=np.float64)
    limits = np.asarray(max_age_s, dtype=np.float64)
    if span.ndim == 1:
        if np.any(span < 0.0):
            return True
        return bool(np.all(span <= limits + atol))
    valid = (span >= 0.0).all(axis=1)
    if not np.any(valid):
        return True
    return bool(np.all(span[valid] <= limits[None, :] + atol))


class SparseKeyframeHistoryBuffer:
    """Single source of truth for bounded keyframe retention and 4-slot selection across online/offline paths."""

    def __init__(
        self,
        max_age_s: Tuple[float, float, float, float] = KEYFRAME_MAX_AGE_S,
        *,
        min_dist_step_m: float = KEYFRAME_MIN_DIST_STEP_M,
        min_time_step_s: float = KEYFRAME_MIN_TIME_STEP_S,
        max_buffer: int = KEYFRAME_MAX_BUFFER,
        keep_recent: int = KEYFRAME_KEEP_RECENT,
    ) -> None:
        self.max_age_s = tuple(float(x) for x in max_age_s)
        self.min_dist_step_m = float(min_dist_step_m)
        self.min_time_step_s = float(min_time_step_s)
        self.max_buffer = int(max_buffer)
        self.keep_recent = int(keep_recent)
        self.entries: list[tuple] = []
        self.last_selected_entries: list[tuple] | None = None
        self.last_selected_frame_ids: np.ndarray | None = None

    def add(self, frame_id: int, captured: float, distance: float, available_time: float | None = None, payload=None):
        cap_f = float(captured)
        dist_f = float(distance)
        avail_f = cap_f if available_time is None else float(available_time)
        latest = (int(frame_id), cap_f, dist_f, avail_f, payload)
        if self.entries:
            last_time = self.entries[-1][1]
            last_dist = self.entries[-1][2]
            if (dist_f - last_dist >= self.min_dist_step_m - 1e-9) or (cap_f - last_time >= self.min_time_step_s - 1e-9):
                self.entries.append(latest)
        else:
            self.entries.append(latest)

        if len(self.entries) > self.max_buffer:
            oldest_eligible = len(self.entries) - self.keep_recent
            drop = min(
                range(1, oldest_eligible),
                key=lambda i: min(
                    self.entries[i][2] - self.entries[i - 1][2],
                    self.entries[i + 1][2] - self.entries[i][2],
                ),
            )
            del self.entries[drop]

        frames = self.entries if self.entries[-1] is latest else (self.entries + [latest])
        times = [fr[1] for fr in frames]
        distances = [fr[2] for fr in frames]
        idx = select_sparse_indices_max_age(distances, times, len(frames) - 1, self.max_age_s)
        sel = [frames[int(i)] for i in idx]
        self.last_selected_entries = sel
        self.last_selected_frame_ids = np.asarray([fr[0] for fr in sel], dtype=np.int64)
        return sel


def compute_episode_sparse_keyframes(
    root_pos,
    time_arr,
    depth_time,
    depth_available_time,
    control_dt: float,
    max_age_s: Tuple[float, float, float, float] = KEYFRAME_MAX_AGE_S,
    *,
    anchors=None,
    use_online_history_buffer: bool = True,
):
    """Canonical causal sparse-keyframe selection + decomposed clocks shared identically across online/offline stages.

    When `anchors` is provided, the stateful history buffer is stepped over the full `time_arr` episode
    timeline first and then sliced to `anchors` so compression/eviction state matches online execution tick-for-tick.
    """
    root_xy = np.asarray(root_pos, dtype=np.float64)[:, :2]
    cum_dist = np.r_[0.0, np.cumsum(np.linalg.norm(np.diff(root_xy, axis=0), axis=1))]
    times = np.asarray(depth_time, dtype=np.float64)
    avail = np.asarray(depth_available_time, dtype=np.float64)
    when_full = np.asarray(time_arr, dtype=np.float64)

    if len(times) == 0:
        selected_full = np.full((len(when_full), 4), -1, dtype=np.int64)
        cap_ticks = np.empty(0, dtype=np.int64)
    else:
        cap_ticks = np.clip(np.rint(times / float(control_dt)).astype(np.int64), 0, len(cum_dist) - 1)
        depth_dist = cum_dist[cap_ticks]
        latest = select_latest_available_index(times, avail, when_full)
        selected_full = np.full((len(when_full), 4), -1, dtype=np.int64)
        if use_online_history_buffer:
            buf = SparseKeyframeHistoryBuffer(max_age_s=max_age_s)
            last_latest = -1
            for tick_i, lat_val in enumerate(latest):
                lat_i = int(lat_val)
                if lat_i < 0:
                    continue
                if lat_i > last_latest:
                    buf.add(lat_i, float(times[lat_i]), float(depth_dist[lat_i]), float(avail[lat_i]))
                    last_latest = lat_i
                selected_full[tick_i] = buf.last_selected_frame_ids
        else:
            for idx in np.unique(latest):
                if idx < 0:
                    continue
                selected_full[latest == idx] = select_sparse_indices_max_age(depth_dist, times, int(idx), max_age_s)

    if anchors is not None:
        anc = np.asarray(anchors, dtype=np.int64)
        selected = selected_full[anc]
        when = when_full[anc]
    else:
        selected = selected_full
        when = when_full

    clocks = compute_keyframe_ages(when, times, avail, selected, max_age_s=max_age_s)
    max_arr = np.asarray(max_age_s, dtype=np.float64)
    span = clocks["capture_span_s"]
    valid_rows = (selected >= 0).all(axis=1)
    violations = int(np.sum(np.any(span[valid_rows] > max_arr[None, :] + 1e-5, axis=1))) if np.any(valid_rows) else 0
    return {
        "selected": selected,
        "cap_ticks": cap_ticks,
        "distance": cum_dist,
        "clocks": clocks,
        "capture_span_violations": violations,
    }
