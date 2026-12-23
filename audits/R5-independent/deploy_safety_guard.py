"""Path 1: Deterministic runtime safety monitor detecting single-foot crouch lock, deep crouch, and yaw drift.

Zero training, pure causal step-by-step state machine. Tested offline on 12/14 G1 replay ZIP.
"""
from __future__ import annotations
import io
import json
import sys
import zipfile
from dataclasses import dataclass
from pathlib import Path
import numpy as np

ZIP_PATH = Path("G1-1214-replay.zip")


@dataclass
class GuardConfig:
    lock_lead_m: float = 0.14
    lock_cp_min: float = 0.50
    lock_dur_s: float = 1.50
    crouch_knee_rad: float = 1.55
    crouch_dur_s: float = 2.00
    yaw_drift_deg: float = 38.0
    yaw_win_s: float = 4.00
    cmd_wz_zero_tol: float = 0.03


class DeploymentSafetyGuard:
    """Strictly causal 50 Hz monitor triggering smooth velocity-ramp / FixStand before spin-out or fall."""

    def __init__(self, cfg: GuardConfig = GuardConfig()):
        self.cfg = cfg
        self.reset()

    def reset(self) -> None:
        self.lock_timer = 0.0
        self.crouch_timer = 0.0
        self.yaw_buf: list[tuple[float, float, float]] = []  # (t, yaw_unwrapped_deg, abs_cmd_wz)
        self.last_t: float | None = None
        self.triggered_reason: str | None = None
        self.triggered_t: float | None = None

    def update(self, t: float, foot_dx_m: float, cp_l: float, cp_r: float, knee_l: float, knee_r: float,
               yaw_deg_unwrap: float, cmd_vx: float, cmd_wz: float) -> str | None:
        if self.triggered_reason is not None:
            return self.triggered_reason
        dt = 0.02 if self.last_t is None else max(0.0, min(0.05, t - self.last_t))
        self.last_t = t
        moving = abs(cmd_vx) >= 0.15

        # 1. Single-foot crouch lock (e.g., right foot ahead > 14 cm & bearing contact > 0.50)
        r_lock = (foot_dx_m < -self.cfg.lock_lead_m) and (cp_r > self.cfg.lock_cp_min) and (cp_l < 0.35)
        l_lock = (foot_dx_m > self.cfg.lock_lead_m) and (cp_l > self.cfg.lock_cp_min) and (cp_r < 0.35)
        if moving and (r_lock or l_lock):
            self.lock_timer += dt
        else:
            self.lock_timer = max(0.0, self.lock_timer - 2.0 * dt)
        if self.lock_timer >= self.cfg.lock_dur_s:
            self.triggered_reason = f"single_foot_lock_{'R' if r_lock else 'L'}"
            self.triggered_t = t
            return self.triggered_reason

        # 2. Sustained deep bilateral crouch (both knees > 1.55 rad while walking)
        if moving and (min(knee_l, knee_r) > self.cfg.crouch_knee_rad):
            self.crouch_timer += dt
        else:
            self.crouch_timer = max(0.0, self.crouch_timer - 2.0 * dt)
        if self.crouch_timer >= self.cfg.crouch_dur_s:
            self.triggered_reason = "sustained_deep_crouch"
            self.triggered_t = t
            return self.triggered_reason

        # 3. Uncommanded straight-line yaw drift (|dyaw| > 38 deg over <= 4.0 s while cmd_wz ~= 0)
        self.yaw_buf.append((t, yaw_deg_unwrap, abs(cmd_wz)))
        while self.yaw_buf and (t - self.yaw_buf[0][0]) > self.cfg.yaw_win_s:
            self.yaw_buf.pop(0)
        if moving and len(self.yaw_buf) >= 50 and (t - self.yaw_buf[0][0]) >= self.cfg.yaw_win_s * 0.75:
            if max(wz for _, _, wz in self.yaw_buf) <= self.cfg.cmd_wz_zero_tol:
                dy = abs(yaw_deg_unwrap - self.yaw_buf[0][1])
                if dy >= self.cfg.yaw_drift_deg:
                    self.triggered_reason = f"uncommanded_yaw_drift_{dy:.1f}deg"
                    self.triggered_t = t
                    return self.triggered_reason
        return None


def _eval_replay() -> None:
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    # Reuse feet_real.py kinematics directly via compact numpy FK
    def rot(j, u):
        A = np.tile(np.eye(3), (len(u), 1, 1))
        b, c = (j + 1) % 3, (j + 2) % 3
        A[:, b, b] = A[:, c, c] = np.cos(u)
        A[:, c, b] = np.sin(u)
        A[:, b, c] = -np.sin(u)
        return A

    def foot_dx(q, quat):
        qn = quat / np.clip(np.linalg.norm(quat, axis=1, keepdims=True), 1e-12, None)
        w, x, y, z = qn.T
        roll = np.arctan2(2 * (w * x + y * z), 1 - 2 * (x * x + y * y))
        pitch = np.arcsin(np.clip(2 * (w * y - x * z), -1.0, 1.0))
        R = rot(1, pitch) @ rot(0, roll)
        feet = []
        for foot, s in enumerate((1, -1)):
            xyz = [[0, s * .064452, -.1027], [0, s * .052, -.030465], [.025001, 0, -.12412], [-.078273, s * .0021489, -.17734], [0, -s * 9.4445e-5, -.30001], [0, 0, -.017558]]
            r = R.copy()
            pos = np.zeros((len(q), 3))
            for i, (off, p, ax) in enumerate(zip(xyz, [0, -.1749, 0, .1749, 0, 0], [1, 0, 2, 1, 1, 0])):
                pos += r @ off
                r = r @ rot(1, np.full(len(q), p)) @ rot(ax, q[:, 6 * foot + i])
            feet.append(pos + r @ [.035, 0, -.035])
        return feet[0][:, 0] - feet[1][:, 0]

    results = {}
    with zipfile.ZipFile(ZIP_PATH) as z:
        for fn in ("walk_prev1.npz", "walk_prev2.npz", "latest_walk_20261124.npz"):
            a = dict(np.load(io.BytesIO(z.read(fn))))
            t = (a["source_ns"].astype("i8") - int(a["session_ns"])) / 1e9
            dx = foot_dx(a["measured"].astype(float), a["pelvis_quaternion_wxyz"].astype(float))
            w, x, y, zz = a["pelvis_quaternion_wxyz"].astype(float).T
            yaw = np.degrees(np.unwrap(np.arctan2(2 * (w * zz + x * y), 1 - 2 * (y * y + zz * zz))))
            g = DeploymentSafetyGuard()
            hits = []
            # Report first trigger on normal window vs whole log
            for i in range(len(t)):
                r = g.update(float(t[i]), float(dx[i]), float(a["odom_contact_prob"][i, 0]), float(a["odom_contact_prob"][i, 1]),
                             float(a["measured"][i, 3]), float(a["measured"][i, 9]), float(yaw[i]),
                             float(a["command"][i, 0]), float(a["command"][i, 2]))
                if r is not None:
                    hits.append(dict(t=round(float(t[i]), 3), reason=r))
                    break
            results[fn] = dict(t_span=[round(float(t[0]), 2), round(float(t[-1]), 2)], triggered=hits)
    print(json.dumps(results, indent=2))


if __name__ == "__main__":
    _eval_replay()
