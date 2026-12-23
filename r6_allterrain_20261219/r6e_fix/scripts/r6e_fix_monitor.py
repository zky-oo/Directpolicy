"""Body-frame per-axis (vx, vy, vyaw) direction & progress monitor (pure NumPy, zero isaacgym)."""

from __future__ import annotations

from typing import Any

import numpy as np

AXIS_NAMES = ("vx", "vy", "vyaw")


def yaw_from_quat_xyzw(q: np.ndarray) -> np.ndarray:
    x, y, z, w = q[:, 0], q[:, 1], q[:, 2], q[:, 3]
    return np.arctan2(2.0 * (w * z + x * y), 1.0 - 2.0 * (y * y + z * z))


def body_step_delta(
    prev_xy: np.ndarray,
    prev_rot_xyzw: np.ndarray,
    cur_xy: np.ndarray,
    cur_rot_xyzw: np.ndarray,
) -> np.ndarray:
    """Mid-yaw body-frame step displacement (dx_b, dy_b, dyaw) of shape (n, 3)."""
    y0 = yaw_from_quat_xyzw(np.asarray(prev_rot_xyzw, dtype=np.float64))
    y1 = yaw_from_quat_xyzw(np.asarray(cur_rot_xyzw, dtype=np.float64))
    dyaw = (y1 - y0 + np.pi) % (2.0 * np.pi) - np.pi
    mid = y0 + 0.5 * dyaw
    dxy = np.asarray(cur_xy, dtype=np.float64) - np.asarray(prev_xy, dtype=np.float64)
    c, s = np.cos(mid), np.sin(mid)
    out = np.zeros((len(dxy), 3), dtype=np.float64)
    out[:, 0] = c * dxy[:, 0] + s * dxy[:, 1]
    out[:, 1] = -s * dxy[:, 0] + c * dxy[:, 1]
    out[:, 2] = dyaw
    return out


def signed_lead_allowed_mask(cmd_now: np.ndarray) -> np.ndarray:
    """Allow forward signed-lead warning ONLY when forward-dominant (prevents lateral sidestep false alarms)."""
    c = np.asarray(cmd_now, dtype=np.float64)
    return (c[:, 0] > 0.15) & (np.abs(c[:, 1]) < 0.08)


class BodyFrameAxisMonitor:
    """Independent body-frame tracker for (vx, vy, vyaw) preventing cross-axis & pause/flip false triggers."""

    def __init__(
        self,
        num_envs: int,
        *,
        dt: float = 0.02,
        window_ticks: int = 30,
        hold_ticks: int = 15,
        wrong_dir_hold_ticks: int = 10,
        min_ratio: float = 0.30,
        active_thresh: tuple[float, float, float] = (0.15, 0.08, 0.15),
        wrong_dir_tol: tuple[float, float, float] = (0.02, 0.02, 0.02),
    ) -> None:
        self.n = int(num_envs)
        self.dt = float(dt)
        self.window_ticks = int(window_ticks)
        self.hold_ticks = int(hold_ticks)
        self.wrong_dir_hold_ticks = int(wrong_dir_hold_ticks)
        self.min_ratio = float(min_ratio)
        self.active_thresh = tuple(float(x) for x in active_thresh)
        self.wrong_dir_tol = tuple(float(x) for x in wrong_dir_tol)

        self.prev_xy: np.ndarray | None = None
        self.prev_rot: np.ndarray | None = None
        self.disp_hist: list[np.ndarray] = []
        self.cmd_hist: list[np.ndarray] = []

        self.axis_cmd_sign = np.zeros((self.n, 3), dtype=np.int8)
        self.axis_cmd_run = np.zeros((self.n, 3), dtype=np.int32)
        self.low_prog_timer = np.zeros((self.n, 3), dtype=np.int32)
        self.wrong_dir_timer = np.zeros((self.n, 3), dtype=np.int32)

    def reset_env_timers(self, eid: int) -> None:
        self.low_prog_timer[eid, :] = 0
        self.wrong_dir_timer[eid, :] = 0

    def update(
        self,
        root_xy: np.ndarray,
        root_rot_xyzw: np.ndarray,
        cmd_now: np.ndarray,
        live_mask: np.ndarray,
    ) -> list[dict[str, Any] | None]:
        """Advance monitor by 1 tick; return per-env trigger dict (or None)."""
        rxy = np.asarray(root_xy, dtype=np.float64)
        rrot = np.asarray(root_rot_xyzw, dtype=np.float64)
        cmd = np.asarray(cmd_now[:, :3], dtype=np.float64)
        live = np.asarray(live_mask, dtype=bool)

        if self.prev_xy is None or self.prev_rot is None:
            d_step = np.zeros((self.n, 3), dtype=np.float64)
        else:
            d_step = body_step_delta(self.prev_xy, self.prev_rot, rxy, rrot)
        self.prev_xy = rxy.copy()
        self.prev_rot = rrot.copy()

        self.disp_hist.append(d_step)
        self.cmd_hist.append(cmd.copy())
        if len(self.disp_hist) > self.window_ticks:
            self.disp_hist.pop(0)
            self.cmd_hist.pop(0)

        # Update continuous same-sign active-command streaks per axis (reset on pause OR sign flip!)
        for ax in (0, 1, 2):
            c_ax = cmd[:, ax]
            active = live & (np.abs(c_ax) >= self.active_thresh[ax])
            sgn = np.where(active, np.where(c_ax > 0.0, 1, -1), 0).astype(np.int8)
            same = active & (sgn == self.axis_cmd_sign[:, ax])
            self.axis_cmd_run[:, ax] = np.where(same, self.axis_cmd_run[:, ax] + 1, np.where(active, 1, 0))
            self.axis_cmd_sign[:, ax] = sgn
            # Reset fault timers immediately whenever axis goes inactive or flips sign
            reset_t = ~same
            self.low_prog_timer[reset_t, ax] = 0
            self.wrong_dir_timer[reset_t, ax] = 0

        triggers: list[dict[str, Any] | None] = [None] * self.n
        if len(self.disp_hist) < self.window_ticks:
            return triggers

        disp_sum = np.sum(np.stack(self.disp_hist, axis=0), axis=0)  # (n, 3)
        req_sum = np.sum(np.stack(self.cmd_hist, axis=0), axis=0) * self.dt  # (n, 3)

        for ax in (0, 1, 2):
            ready = live & (self.axis_cmd_run[:, ax] >= self.window_ticks)
            req = req_sum[:, ax]
            act = disp_sum[:, ax]
            wrong_dir = ready & (np.abs(req) > 1e-6) & ((act * req) <= 0.0) & (np.abs(act) >= self.wrong_dir_tol[ax])
            low_prog = ready & (np.abs(req) > 1e-6) & (((act * req) <= 0.0) | (np.abs(act) < self.min_ratio * np.abs(req)))
            self.wrong_dir_timer[:, ax] = np.where(wrong_dir, self.wrong_dir_timer[:, ax] + 1, 0)
            self.low_prog_timer[:, ax] = np.where(low_prog, self.low_prog_timer[:, ax] + 1, 0)

        for eid in range(self.n):
            if not live[eid]:
                continue
            # Prioritize wrong_dir over low_progress; pick axis with largest active deficit
            best_wd = None
            best_lp = None
            for ax in (0, 1, 2):
                req_v = float(req_sum[eid, ax])
                act_v = float(disp_sum[eid, ax])
                ratio_v = (act_v / req_v) if abs(req_v) > 1e-9 else 0.0
                if self.wrong_dir_timer[eid, ax] >= self.wrong_dir_hold_ticks:
                    cand = (
                        ratio_v,
                        {
                            "reason": f"risk_warning_wrong_dir_{AXIS_NAMES[ax]}",
                            "trigger_axis": AXIS_NAMES[ax],
                            "trigger_fault": "wrong_dir",
                            "req_ax": round(req_v, 4),
                            "act_ax": round(act_v, 4),
                            "ratio_ax": round(ratio_v, 4),
                            "cmd_at_trigger": [round(float(x), 4) for x in cmd[eid]],
                        },
                    )
                    if best_wd is None or cand[0] < best_wd[0]:
                        best_wd = cand
                elif self.low_prog_timer[eid, ax] >= self.hold_ticks:
                    cand = (
                        ratio_v,
                        {
                            "reason": f"risk_warning_low_progress_{AXIS_NAMES[ax]}",
                            "trigger_axis": AXIS_NAMES[ax],
                            "trigger_fault": "low_progress",
                            "req_ax": round(req_v, 4),
                            "act_ax": round(act_v, 4),
                            "ratio_ax": round(ratio_v, 4),
                            "cmd_at_trigger": [round(float(x), 4) for x in cmd[eid]],
                        },
                    )
                    if best_lp is None or cand[0] < best_lp[0]:
                        best_lp = cand
            if best_wd is not None:
                triggers[eid] = best_wd[1]
            elif best_lp is not None:
                triggers[eid] = best_lp[1]

        return triggers
