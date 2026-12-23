"""Recovery verification and pure-teacher unqualified-axis window isolation for r6e_fix.

1. For axis-specific warnings (risk_warning_low_progress_{vx,vy,vyaw},
   risk_warning_wrong_dir_{vx,vy,vyaw}), evaluates directly against command
   integrals + small distinguishable motion floors (NO legacy 0.20m/0.15rad/0.12m
   floors that wrongly reject perfectly-tracked 28/32/38-tick pure vy/vyaw).
   Reuses r6e/scripts/r6e_recovery.py read-only for all other warning types.
2. `isolate_unqualified_teacher_axis_windows(...)` audits candidate 20-tick
   pure-teacher windows (`teacher_exec[t:t+20].all()`) and pure-teacher
   subsegments (`~student_executed` intersected with same-sign active command),
   so student-executed turns/sidesteps are NEVER attributed to the teacher.
   Masks out ONLY windows with unqualified active vy/vyaw supervision while
   preserving valuable vy=0 forward/turn/recovery windows and reporting full
   20-tick window + whole-segment + pure-teacher-subsegment denominators.
"""

from __future__ import annotations

from pathlib import Path
import sys
from typing import Any

import numpy as np

R6E_SCRIPTS = Path("/data/g1_stairs_work/r6_allterrain_20261219/r6e/scripts")
if str(R6E_SCRIPTS) not in sys.path:
    sys.path.insert(0, str(R6E_SCRIPTS))

import r6e_recovery as _base

audit_teacher_pre_vs_post_clamp = _base.audit_teacher_pre_vs_post_clamp
build_local_recovery_window_mask = _base.build_local_recovery_window_mask


def _is_axis_warning(reason: str) -> tuple[bool, str | None]:
    for prefix in ("risk_warning_low_progress_", "risk_warning_wrong_dir_"):
        if reason.startswith(prefix):
            ax = reason[len(prefix) :]
            if ax in ("vx", "vy", "vyaw"):
                return True, ax
    return False, None


def _signed_spans(active_sign: np.ndarray) -> list[tuple[int, int]]:
    """Return contiguous [lo, hi) spans where active_sign is constant and non-zero."""
    T = len(active_sign)
    spans: list[tuple[int, int]] = []
    i = 0
    while i < T:
        s = int(active_sign[i])
        if s == 0:
            i += 1
            continue
        j = i + 1
        while j < T and int(active_sign[j]) == s:
            j += 1
        spans.append((i, j))
        i = j
    return spans


def isolate_unqualified_teacher_axis_windows(
    window: np.ndarray,
    *,
    student_executed: np.ndarray,
    root_xy: np.ndarray,
    root_rot_xyzw: np.ndarray,
    command: np.ndarray,
    dt: float = 0.02,
    window_len: int = 20,
    min_ratio: float = 0.35,
) -> tuple[np.ndarray, dict[str, np.ndarray], dict[str, Any]]:
    """Isolate 20-tick pure-teacher windows whose active vy or vyaw is untracked by the teacher.

    Strictly intersects active command segments with `teacher_exec = ~student_executed`
    so motion during student execution (e.g. turns or drift) is NEVER attributed to the
    teacher. Preserves all valid vy=0/vyaw=0 forward and recovery windows.
    """
    win_in = np.asarray(window, dtype=bool).copy()
    se = np.asarray(student_executed, dtype=bool)
    teacher_exec = ~se
    T = len(win_in)
    cmd = np.asarray(command[:, :3], dtype=np.float64)
    step_d = _base._body_step_deltas(root_xy, root_rot_xyzw)

    clean_window = win_in.copy()
    isolated_masks: dict[str, np.ndarray] = {}
    axis_specs = (
        # (axis_name, col_idx, rate_thresh, min_seg_req, min_win_req, min_win_act)
        ("vy", 1, 0.05, 0.05, 0.025, 0.015),
        ("vyaw", 2, 0.10, 0.08, 0.030, 0.015),
    )

    cand_starts = np.flatnonzero(win_in)
    pre_valid_cnt = int(len(cand_starts))
    axis_audits: dict[str, dict[str, Any]] = {}

    for ax_name, ax_idx, rate_th, min_seg_req, min_win_req, min_win_act in axis_specs:
        c_ax = cmd[:, ax_idx]
        active = np.abs(c_ax) > rate_th
        cmd_sign = np.where(active, np.where(c_ax > 0.0, 1, -1), 0)
        whole_cmd_spans = _signed_spans(cmd_sign)

        # Pure-teacher subsegments: strictly teacher_exec & active & same sign
        # Also note step_d[k] is motion k -> k+1, so last tick T-1 has no forward step.
        te_step_mask = teacher_exec.copy()
        if T > 0:
            te_step_mask[T - 1] = False
        te_sign = np.where(te_step_mask, cmd_sign, 0)
        te_spans = _signed_spans(te_sign)

        te_sub_eval = 0
        te_sub_pass = 0
        te_sub_fail = 0
        bad_te_tick = np.zeros(T, dtype=bool)
        for lo, hi in te_spans:
            seg_req = float(np.sum(c_ax[lo:hi]) * dt)
            seg_act = float(np.sum(step_d[lo:hi, ax_idx]))
            if abs(seg_req) >= min_seg_req:
                te_sub_eval += 1
                ok_seg = bool(seg_act * seg_req > 0.0 and abs(seg_act) >= min_ratio * abs(seg_req))
                if ok_seg:
                    te_sub_pass += 1
                else:
                    te_sub_fail += 1
                    bad_te_tick[lo:hi] = True

        iso_mask = np.zeros(T, dtype=bool)
        cand_active_wins = 0
        qual_active_wins = 0
        iso_active_wins = 0

        for t_np in cand_starts:
            t = int(t_np)
            t_end = t + window_len
            if t_end > T:
                continue
            # Candidate train windows must already be pure-teacher over [t, t+20)
            if not bool(teacher_exec[t:t_end].all()):
                continue
            if not bool(active[t:t_end].any()):
                continue
            cand_active_wins += 1
            w_req = float(np.sum(c_ax[t:t_end]) * dt)
            w_act = float(np.sum(step_d[t:t_end, ax_idx]))
            bad_overlap = bool(bad_te_tick[t:t_end].any())
            win_ok = True
            if bad_overlap:
                win_ok = False
            elif abs(w_req) >= min_win_req:
                win_ok = bool(w_act * w_req > 0.0 and abs(w_act) >= max(min_win_act, min_ratio * abs(w_req)))
            elif abs(w_req) >= 0.01:
                win_ok = bool(w_act * w_req > 0.0)

            if win_ok:
                qual_active_wins += 1
            else:
                iso_active_wins += 1
                iso_mask[t] = True
                clean_window[t] = False

        isolated_masks[ax_name] = iso_mask
        axis_audits[ax_name] = {
            "whole_cmd_segments_total": int(len(whole_cmd_spans)),
            "pure_teacher_subsegments_total": int(len(te_spans)),
            "pure_teacher_subsegments_eval": int(te_sub_eval),
            "pure_teacher_subsegments_pass": int(te_sub_pass),
            "pure_teacher_subsegments_fail": int(te_sub_fail),
            "candidate_20t_windows_active": int(cand_active_wins),
            "qualified_20t_windows_active": int(qual_active_wins),
            "isolated_20t_windows_active": int(iso_active_wins),
        }

    post_valid_cnt = int(clean_window.sum())
    iso_any_cnt = int(pre_valid_cnt - post_valid_cnt)
    audit = {
        "pre_isolation_valid_20t_windows": pre_valid_cnt,
        "post_isolation_valid_20t_windows": post_valid_cnt,
        "isolated_any_axis_20t_windows": iso_any_cnt,
        "retention_rate": round(post_valid_cnt / pre_valid_cnt, 4) if pre_valid_cnt > 0 else 1.0,
        "axes": axis_audits,
    }
    return clean_window, isolated_masks, audit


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
    rsn = str(reason)
    is_ax, ax_name = _is_axis_warning(rsn)
    if not is_ax:
        return _base.evaluate_teacher_recovery(
            rsn, t_trig, t_end,
            base_h=base_h, tilt_deg=tilt_deg, root_xy=root_xy,
            root_rot_xyzw=root_rot_xyzw, command=command, signed_dx=signed_dx, dt=dt,
        )

    assert ax_name is not None
    ax_idx = {"vx": 0, "vy": 1, "vyaw": 2}[ax_name]
    T = len(base_h)
    lo = max(0, int(t_trig))
    hi = min(T, int(t_end))
    if hi <= lo:
        return {
            "is_scheduled": False,
            "physically_recovered": False,
            "scheduled_tracking_ok": False,
            "valid_recovery_window_starts": [],
            "seg_len": 0,
            "check_detail": {"reason": "empty_segment", "faulted_axis": ax_name, "faulted_axis_ok": False},
        }

    bh = np.asarray(base_h[lo:hi], dtype=np.float64)
    tl = np.asarray(tilt_deg[lo:hi], dtype=np.float64)
    cmd = np.asarray(command[lo:hi, :3], dtype=np.float64)
    step_d = _base._body_step_deltas(root_xy, root_rot_xyzw)[lo:hi]
    seg_len = int(hi - lo)
    has_active_cmd = bool(np.max(np.abs(cmd)) >= 0.05)
    stable_10t = _base._has_true_run((bh >= 0.60) & (tl <= 10.0), 10)

    # Command-integral per-window validation (NO absolute 0.20m/0.15rad/0.12m legacy floors!)
    valid_starts: list[int] = []
    if seg_len >= 20 and has_active_cmd:
        for off in range(0, seg_len - 20 + 1):
            w_bh = bh[off : off + 20]
            w_tl = tl[off : off + 20]
            if not (float(w_bh.min()) >= 0.60 and float(w_tl.max()) <= 10.0):
                continue
            w_cmd = cmd[off : off + 20]
            w_disp = step_d[off : off + 20]
            if float(np.max(np.abs(w_cmd))) < 0.05:
                continue
            f_ok, f_n, _ = _base._check_all_active_axes_tracking(
                w_disp, w_cmd, dt, min_ratio=0.45, min_req_lin=0.03, min_req_yaw=0.03
            )
            if f_n == 0 or not f_ok:
                continue
            h_ok, h_n, _ = _base._check_all_active_axes_tracking(
                w_disp[10:], w_cmd[10:], dt, min_ratio=0.45, min_req_lin=0.010, min_req_yaw=0.010
            )
            if h_n > 0 and not h_ok:
                continue
            w_req_ax = float(np.sum(w_cmd[:, ax_idx]) * dt)
            w_act_ax = float(np.sum(w_disp[:, ax_idx]))
            if abs(w_req_ax) < 0.025:
                continue
            if not (w_act_ax * w_req_ax > 0.0 and abs(w_act_ax) >= max(0.015, 0.45 * abs(w_req_ax))):
                continue
            valid_starts.append(int(lo + off))

    seg_req_ax = float(np.sum(cmd[:, ax_idx]) * dt)
    seg_act_ax = float(np.sum(step_d[:, ax_idx]))
    ax_seg_ok = bool(
        abs(seg_req_ax) >= 0.035
        and seg_act_ax * seg_req_ax > 0.0
        and abs(seg_act_ax) >= max(0.025, 0.45 * abs(seg_req_ax))
    )
    ok = bool(has_active_cmd and stable_10t and ax_seg_ok and len(valid_starts) > 0)
    if not ok:
        valid_starts = []

    return {
        "is_scheduled": False,
        "physically_recovered": ok,
        "scheduled_tracking_ok": False,
        "valid_recovery_window_starts": valid_starts,
        "seg_len": seg_len,
        "check_detail": {
            "rule": f"cmd_integral_per_axis_{ax_name}_recovery & all-active-axis full+tail tracking",
            "faulted_axis": ax_name,
            "faulted_axis_seg_req": round(seg_req_ax, 4),
            "faulted_axis_seg_act": round(seg_act_ax, 4),
            "faulted_axis_ok": bool(ax_seg_ok and len(valid_starts) > 0),
            "has_active_cmd": has_active_cmd,
            "stable_10t": bool(stable_10t),
            "min_base_h": round(float(bh.min()), 4),
            "max_tilt_deg": round(float(tl.max()), 3),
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
    se = np.asarray(student_executed, dtype=bool)
    T = len(se)
    enriched: list[dict[str, Any]] = []
    for ev in trigger_events:
        out = dict(ev)
        if ev.get("event_kind") == "from_student":
            t_trig = int(ev["step"])
            t_end = T
            reentry = None
            for k in range(t_trig + 1, T):
                if se[k]:
                    t_end = k
                    reentry = k
                    break
            rec = evaluate_teacher_recovery(
                str(ev.get("reason", "")), t_trig, t_end,
                base_h=base_h, tilt_deg=tilt_deg, root_xy=root_xy,
                root_rot_xyzw=root_rot_xyzw, command=command, signed_dx=signed_dx, dt=dt,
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
