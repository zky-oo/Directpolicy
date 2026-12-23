"""Strict physical teacher-recovery verification, per-window local-fragment filtering, and clamp audit.

Core invariants:
  1. Scheduled timer handoffs NEVER count as physical recovery (`physically_recovered=False`,
     `is_scheduled=True`, tracked separately) and NEVER yield local windows in failed episodes.
  2. Non-scheduled physical recovery requires concrete per-window evidence:
       - stable height/tilt inside every accepted 20-tick window [t, t+20),
       - ALL active command axes (vx, vy, vyaw) genuinely tracked in both the full 20-tick
         window [t, t+20) AND its second half [t+10, t+20) (prevents collecting stalled tails
         or straight-only motion under diagonal commands!),
       - for risk_warning_signed_lead: sustained foot alternation (|signed_dx| <= 0.12 for
         >= 10 ticks OR opposite-side lead |signed_dx| >= 0.05 for >= 5 ticks — rejects
         single-frame -0.001 jitter!).
  3. Timer expiration returning control to the student NEVER counts as physical recovery.
"""

from __future__ import annotations

import math
from typing import Any

import numpy as np


def _yaw_from_quat_xyzw(q: np.ndarray) -> np.ndarray:
    x, y, z, w = q[:, 0], q[:, 1], q[:, 2], q[:, 3]
    return np.arctan2(2.0 * (w * z + x * y), 1.0 - 2.0 * (y * y + z * z))


def _body_step_deltas(root_xy: np.ndarray, root_rot_xyzw: np.ndarray) -> np.ndarray:
    """Per-step (dx_b, dy_b, dyaw) matching collect_multiskill_depth.body_motion mid-yaw frame.

    Returns array of shape (T, 3) where row k is motion from k -> k+1 (last row is 0).
    """
    T = len(root_xy)
    out = np.zeros((T, 3), dtype=np.float64)
    if T < 2:
        return out
    yaw = _yaw_from_quat_xyzw(np.asarray(root_rot_xyzw, dtype=np.float64))
    dyaw = (yaw[1:] - yaw[:-1] + np.pi) % (2.0 * np.pi) - np.pi
    mid = yaw[:-1] + 0.5 * dyaw
    dxy = np.asarray(root_xy[1:], dtype=np.float64) - np.asarray(root_xy[:-1], dtype=np.float64)
    c, s = np.cos(mid), np.sin(mid)
    out[:-1, 0] = c * dxy[:, 0] + s * dxy[:, 1]
    out[:-1, 1] = -s * dxy[:, 0] + c * dxy[:, 1]
    out[:-1, 2] = dyaw
    return out


def _has_true_run(mask: np.ndarray, min_len: int) -> bool:
    if min_len <= 0:
        return True
    run = 0
    for v in mask:
        if v:
            run += 1
            if run >= min_len:
                return True
        else:
            run = 0
    return False


def _check_all_active_axes_tracking(
    disp_3: np.ndarray,
    cmd_3: np.ndarray,
    dt: float,
    *,
    min_ratio: float = 0.45,
    min_req_lin: float = 0.04,
    min_req_yaw: float = 0.04,
    min_cmd_rate: float = 0.05,
) -> tuple[bool, int, dict[str, Any]]:
    """Require EVERY active axis among (vx, vy, vyaw) to match direction & magnitude."""
    n_active = 0
    all_ok = True
    details: dict[str, Any] = {}
    axis_names = ("vx", "vy", "vyaw")
    thresholds = (min_req_lin, min_req_lin, min_req_yaw)
    for ax in (0, 1, 2):
        c_ax = cmd_3[:, ax]
        req = float(np.sum(c_ax) * dt)
        act = float(np.sum(disp_3[:, ax]))
        active = (abs(req) >= thresholds[ax]) or (float(np.max(np.abs(c_ax))) >= min_cmd_rate and abs(req) >= 0.5 * thresholds[ax])
        if not active:
            continue
        n_active += 1
        ratio = act / req if abs(req) > 1e-9 else 0.0
        ok = bool(act * req > 0.0 and abs(act) >= min_ratio * abs(req))
        if not ok:
            all_ok = False
        details[axis_names[ax]] = {"req": round(req, 4), "act": round(act, 4), "ratio": round(ratio, 4), "ok": ok}
    return bool(all_ok), n_active, details


def _signed_lead_sustained_recovery(sdx: np.ndarray) -> tuple[bool, int | None]:
    """Return (recovered, first_tick_offset) requiring sustained alternation, rejecting single-frame jitter."""
    if len(sdx) == 0:
        return False, None
    sdx0 = float(sdx[0])
    # Condition A: |signed_dx| <= 0.12 m continuously for >= 10 ticks (0.20 s)
    small = np.abs(sdx) <= 0.12
    # Condition B: genuine opposite-side lead (>= 0.05 m opposite sign) continuously for >= 5 ticks (0.10 s)
    if abs(sdx0) > 0.02:
        opp = (sdx * sdx0 < 0.0) & (np.abs(sdx) >= 0.05)
    else:
        opp = np.zeros(len(sdx), dtype=bool)
    r_small = 0
    r_opp = 0
    for i in range(len(sdx)):
        r_small = (r_small + 1) if small[i] else 0
        r_opp = (r_opp + 1) if opp[i] else 0
        if r_small >= 10:
            return True, max(0, i - 9)
        if r_opp >= 5:
            return True, max(0, i - 4)
    return False, None


def evaluate_teacher_recovery(
    reason: str,
    t_trig: int,
    t_end: int,
    *,
    base_h: np.ndarray,
    tilt_deg: np.ndarray,
    root_xy: np.ndarray,
    root_rot_xyzw: np.ndarray,
    command: np.ndarray,
    signed_dx: np.ndarray,
    dt: float = 0.02,
) -> dict[str, Any]:
    """Verify ACTUAL physical recovery & exact valid 20-tick window starts inside [t_trig, t_end)."""
    T = len(base_h)
    lo = max(0, int(t_trig))
    hi = min(T, int(t_end))
    rsn = str(reason)
    is_scheduled = (rsn == "scheduled")
    if hi <= lo:
        return {
            "is_scheduled": is_scheduled,
            "physically_recovered": False,
            "scheduled_tracking_ok": False,
            "valid_recovery_window_starts": [],
            "seg_len": 0,
            "check_detail": {"reason": "empty_segment"},
        }

    bh = np.asarray(base_h[lo:hi], dtype=np.float64)
    tl = np.asarray(tilt_deg[lo:hi], dtype=np.float64)
    cmd = np.asarray(command[lo:hi, :3], dtype=np.float64)
    sdx = np.asarray(signed_dx[lo:hi], dtype=np.float64)
    step_d = _body_step_deltas(root_xy, root_rot_xyzw)[lo:hi]
    seg_len = int(hi - lo)

    seg_ok, seg_n_active, seg_axes = _check_all_active_axes_tracking(step_d, cmd, dt, min_ratio=0.45)
    stable_60_10 = (bh >= 0.60) & (tl <= 10.0)
    stable_62_10 = (bh >= 0.62) & (tl <= 10.0)
    stable_60_9 = (bh >= 0.60) & (tl <= 9.0)

    # Check if segment has active command anywhere
    has_active_cmd = bool(np.max(np.abs(cmd)) >= 0.05)

    # Scheduled handoffs are tracked SEPARATELY, NEVER labeled physically_recovered,
    # and NEVER contribute failed-episode local recovery windows.
    if is_scheduled:
        sched_ok = bool(has_active_cmd and seg_n_active > 0 and seg_ok and _has_true_run(stable_60_10, 10))
        return {
            "is_scheduled": True,
            "physically_recovered": False,
            "scheduled_tracking_ok": sched_ok,
            "valid_recovery_window_starts": [],
            "seg_len": seg_len,
            "check_detail": {
                "rule": "scheduled_excluded_from_failed_recovery",
                "has_active_cmd": has_active_cmd,
                "seg_n_active_axes": seg_n_active,
                "seg_axes": seg_axes,
                "min_base_h": round(float(bh.min()), 4),
                "max_tilt_deg": round(float(tl.max()), 3),
            },
        }

    # Compute consecutive same-side lead run (|sdx| > 0.16 m) to catch relapses after initial alternation
    same_side_run = np.zeros(seg_len, dtype=np.int32)
    _prev_s = 0.0
    _cur_r = 0
    for _k in range(seg_len):
        _v = float(sdx[_k])
        if abs(_v) > 0.16:
            if _prev_s == 0.0 or (_v * _prev_s > 0.0):
                _cur_r += 1
            else:
                _cur_r = 1
            _prev_s = _v
        else:
            _cur_r = 0
            if abs(_v) > 0.02:
                _prev_s = _v
        same_side_run[_k] = _cur_r

    # For non-scheduled triggers, compute exact per-window valid starts [t, t+20)
    # where local stability AND ALL active command axes hold in both full 20t and tail 10t.
    valid_starts: list[int] = []
    relapse_rejected = 0
    if seg_len >= 20:
        for off in range(0, seg_len - 20 + 1):
            w_bh = bh[off : off + 20]
            w_tl = tl[off : off + 20]
            if not (float(w_bh.min()) >= 0.60 and float(w_tl.max()) <= 10.0):
                continue
            w_cmd = cmd[off : off + 20]
            w_disp = step_d[off : off + 20]
            w_has_cmd = bool(np.max(np.abs(w_cmd)) >= 0.05)
            if w_has_cmd:
                f_ok, f_n, _ = _check_all_active_axes_tracking(w_disp, w_cmd, dt, min_ratio=0.45)
                if f_n == 0 or not f_ok:
                    continue
                # Second half [t+10, t+20) must ALSO track (cuts off stalled/relapsed tails cleanly!)
                h_ok, h_n, _ = _check_all_active_axes_tracking(
                    w_disp[10:], w_cmd[10:], dt, min_ratio=0.40, min_req_lin=0.02, min_req_yaw=0.02
                )
                if h_n > 0 and not h_ok:
                    continue
            else:
                # Stationary command inside risk warning cannot satisfy progress/lead recovery
                if rsn in ("risk_warning_low_progress", "risk_warning_signed_lead"):
                    continue
                # For standing height/tilt recovery, check no runaway drift
                if float(np.linalg.norm(w_disp[:, :2].sum(axis=0))) > 0.20:
                    continue
            if rsn == "risk_warning_signed_lead" and int(same_side_run[off : off + 20].max()) >= 25:
                relapse_rejected += 1
                continue
            valid_starts.append(int(lo + off))

    # Trigger-specific global condition + filter starts appropriately
    lead_ok, lead_off = _signed_lead_sustained_recovery(sdx)
    if rsn == "hard_base_h":
        ok = bool(_has_true_run(stable_62_10, 10) and len(valid_starts) > 0)
        rule = "base_h>=0.62 & tilt<=10deg (>=10t) & per-window all-axis tracking"
    elif rsn == "hard_tilt":
        ok = bool(_has_true_run(stable_60_9, 10) and len(valid_starts) > 0)
        rule = "tilt<=9deg & base_h>=0.60 (>=10t) & per-window all-axis tracking"
    elif rsn == "risk_warning_low_progress":
        # Total forward/active-axis progress inside segment
        lin_disp = float(np.linalg.norm(step_d[:, :2].sum(axis=0)))
        yaw_disp = float(abs(step_d[:, 2].sum()))
        moved_enough = (lin_disp >= 0.20) or (yaw_disp >= 0.15)
        ok = bool(has_active_cmd and seg_n_active > 0 and moved_enough and _has_true_run(stable_60_10, 10) and len(valid_starts) > 0)
        rule = "active_cmd & moved(>=0.20m|0.15rad) & per-window full+tail all-axis tracking"
    elif rsn == "risk_warning_signed_lead":
        ok = bool(has_active_cmd and seg_n_active > 0 and lead_ok and _has_true_run(stable_60_10, 10) and len(valid_starts) > 0)
        rule = "sustained_alternation(|dx|<=0.12 10t or opp>=0.05 5t) & active_cmd per-window tracking"
    else:
        ok = bool(has_active_cmd and seg_n_active > 0 and seg_ok and _has_true_run(stable_60_10, 10) and len(valid_starts) > 0)
        rule = "other_non_scheduled: active_cmd & all-axis tracking & stable_60_10"

    if not ok:
        valid_starts = []

    return {
        "is_scheduled": False,
        "physically_recovered": bool(ok),
        "scheduled_tracking_ok": False,
        "valid_recovery_window_starts": valid_starts,
        "seg_len": seg_len,
        "check_detail": {
            "rule": rule,
            "has_active_cmd": has_active_cmd,
            "seg_n_active_axes": seg_n_active,
            "seg_axes": seg_axes,
            "seg_fwd_disp_m": round(float(step_d[:, 0].sum()), 4),
            "seg_lat_disp_m": round(float(step_d[:, 1].sum()), 4),
            "seg_yaw_disp_rad": round(float(step_d[:, 2].sum()), 4),
            "min_base_h": round(float(bh.min()), 4),
            "max_tilt_deg": round(float(tl.max()), 3),
            "lead_sustained_ok": bool(lead_ok),
            "lead_recovery_offset": lead_off,
            "signed_lead_relapse_rejected_windows": int(relapse_rejected),
            "valid_window_count": len(valid_starts),
        },
    }


def enrich_trigger_events_with_recovery(
    trigger_events: list[dict[str, Any]],
    *,
    student_executed: np.ndarray,
    base_h: np.ndarray,
    tilt_deg: np.ndarray,
    root_xy: np.ndarray,
    root_rot_xyzw: np.ndarray,
    command: np.ndarray,
    signed_dx: np.ndarray,
    dt: float = 0.02,
) -> list[dict[str, Any]]:
    """Annotate every from_student event with strict physical recovery (scheduled separated)."""
    se = np.asarray(student_executed, dtype=bool)
    T = len(se)
    enriched = []
    for ev in trigger_events:
        out = dict(ev)
        if ev.get("event_kind") == "from_student":
            t_trig = int(ev["step"])
            reentry = None
            if t_trig < T:
                for k in range(t_trig, T):
                    if se[k]:
                        reentry = k
                        break
            t_end = reentry if reentry is not None else T
            rec = evaluate_teacher_recovery(
                str(ev.get("reason", "scheduled")),
                t_trig,
                t_end,
                base_h=base_h,
                tilt_deg=tilt_deg,
                root_xy=root_xy,
                root_rot_xyzw=root_rot_xyzw,
                command=command,
                signed_dx=signed_dx,
                dt=dt,
            )
            out["student_reentry_step"] = reentry
            out["timer_returned_to_student"] = bool(reentry is not None)
            out["is_scheduled"] = bool(rec["is_scheduled"])
            out["physically_recovered"] = bool(rec["physically_recovered"])
            out["scheduled_tracking_ok"] = bool(rec["scheduled_tracking_ok"])
            out["valid_recovery_window_starts"] = rec["valid_recovery_window_starts"]
            out["teacher_seg_end_step"] = int(t_end)
            out["recovery_check"] = rec["check_detail"]
        enriched.append(out)
    return enriched


def build_local_recovery_window_mask(
    length: int,
    *,
    terminated: bool,
    student_executed: np.ndarray,
    framevalid: np.ndarray,
    enriched_events: list[dict[str, Any]],
    base_h: np.ndarray,
    tilt_deg: np.ndarray,
    joint_limit_excess_physics: np.ndarray,
    min_h_thresh: float = 0.50,
    max_tilt_deg: float = 11.0,
    max_excess_rad: float = math.radians(8.0),
    tail_margin_ticks: int = 50,
) -> tuple[np.ndarray, dict[str, int]]:
    """For failed episodes, keep ONLY locally safe 20-tick windows in valid_recovery_window_starts.

    Scheduled events are STRICTLY excluded.
    """
    T = int(length)
    se = np.asarray(student_executed, dtype=bool)
    fv = np.asarray(framevalid, dtype=bool)
    bh = np.asarray(base_h, dtype=np.float64)
    tl = np.asarray(tilt_deg, dtype=np.float64)
    ex = np.asarray(joint_limit_excess_physics, dtype=np.float64)

    mask = np.zeros(T, dtype=bool)
    reasons = {
        "excluded_scheduled": 0,
        "outside_valid_recovery_windows": 0,
        "non_teacher_or_invalid_depth": 0,
        "tail_margin_if_terminated": 0,
        "local_safety_fail": 0,
        "accepted_local_windows": 0,
    }

    allowed_starts: set[int] = set()
    for ev in enriched_events:
        if ev.get("event_kind") != "from_student":
            continue
        if ev.get("is_scheduled") or str(ev.get("reason", "")) == "scheduled":
            reasons["excluded_scheduled"] += 1
            continue
        if ev.get("physically_recovered") is not True:
            continue
        for t0 in ev.get("valid_recovery_window_starts", []):
            allowed_starts.add(int(t0))

    if not allowed_starts:
        return mask, reasons

    max_end = (T - tail_margin_ticks) if terminated else T
    teacher_exec = ~se

    for t in range(9, max(9, T - 20)):
        if t not in allowed_starts:
            reasons["outside_valid_recovery_windows"] += 1
            continue
        if not (teacher_exec[t : t + 20].all() and fv[t : t + 20].all()):
            reasons["non_teacher_or_invalid_depth"] += 1
            continue
        safety_hi = min(T, t + 30)
        if terminated and safety_hi > max_end:
            reasons["tail_margin_if_terminated"] += 1
            continue
        local_safe = (
            float(bh[t:safety_hi].min()) >= min_h_thresh
            and float(tl[t:safety_hi].max()) <= max_tilt_deg
            and float(ex[t:safety_hi].max()) <= max_excess_rad
        )
        if not local_safe:
            reasons["local_safety_fail"] += 1
            continue
        mask[t] = True
        reasons["accepted_local_windows"] += 1

    return mask, reasons


def audit_teacher_pre_vs_post_clamp(
    action: np.ndarray,
    executed_action: np.ndarray,
    student_executed: np.ndarray,
    train_window_valid: np.ndarray,
    *,
    diff_thresh: float = 1e-5,
) -> dict[str, Any]:
    """Compare pre-inset-clamp teacher label (`action`) vs post-inset-clamp `executed_action`."""
    act = np.asarray(action, dtype=np.float64)
    exe = np.asarray(executed_action, dtype=np.float64)
    se = np.asarray(student_executed, dtype=bool)
    tw = np.flatnonzero(np.asarray(train_window_valid, dtype=bool))
    T = len(act)
    cov = np.zeros(T, dtype=bool)
    for t in tw:
        cov[t : min(T, t + 20)] = True
    cov &= (~se)
    n_ticks = int(cov.sum())
    if n_ticks == 0:
        return {
            "teacher_valid_ticks": 0,
            "leg_diff_gt_1e5_ticks": 0,
            "waist_diff_gt_1e5_ticks": 0,
            "arm_diff_gt_1e5_ticks": 0,
            "leg_max_diff_rad": 0.0,
            "leg_p99_diff_rad": 0.0,
            "arm_max_diff_rad": 0.0,
        }
    d = np.abs(act[cov] - exe[cov])
    d_leg = d[:, :12].max(axis=1)
    d_waist = d[:, 12:15].max(axis=1)
    d_arm = d[:, 15:29].max(axis=1)
    return {
        "teacher_valid_ticks": n_ticks,
        "leg_diff_gt_1e5_ticks": int(np.sum(d_leg > diff_thresh)),
        "waist_diff_gt_1e5_ticks": int(np.sum(d_waist > diff_thresh)),
        "arm_diff_gt_1e5_ticks": int(np.sum(d_arm > diff_thresh)),
        "leg_max_diff_rad": round(float(d_leg.max()), 6),
        "leg_p99_diff_rad": round(float(np.percentile(d_leg, 99)), 6),
        "arm_max_diff_rad": round(float(d_arm.max()), 6),
    }
