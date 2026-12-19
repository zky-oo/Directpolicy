"""Core R5 utilities: schedule generation, causal handback selector, 4-layer delay-tail audit, heading & lateral risk."""
from __future__ import annotations

from pathlib import Path
import sys
from typing import Any

import numpy as np

R5_SCRIPTS = Path(__file__).resolve().parent
R4_SCRIPTS = Path('/data/g1_stairs_work/il_r4_20261215/scripts')
R3_SCRIPTS = Path('/data/g1_stairs_work/il_r3_20261215/scripts')
R2_SCRIPTS = Path('/data/g1_stairs_work/il_r2_20261215/scripts')
for _p in (R2_SCRIPTS, R3_SCRIPTS, R4_SCRIPTS, R5_SCRIPTS):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

from audit_il2_substeps import LOAD_JOINTS, audit_effective_substep_window
from collect_il2_windows import (
    CONTROL_DT,
    FOUR_TICK_KNEE_EXTENSION_RAD,
    MAX_OBS_ABS_DQ_RAD_S,
    SATURATION_SUBSTEPS,
    SUBSTEPS,
    longest_run,
)

# Frozen causal handback rule constants (CAUSAL_HANDBACK_V1)
CAUSAL_H_MIN = 20
CAUSAL_H_MAX = 100
CAUSAL_FORCE_THRESHOLD_N = 10.0
CAUSAL_TILT_MAX_DEG = 15.0
CAUSAL_ANGVEL_MAX_RAD_S = 2.0
CAUSAL_DQ_MAX_RAD_S = 18.0
CAUSAL_LAT_VEL_MEAN_MAX = 0.30
CAUSAL_FWD_VEL_MEAN_MIN = 0.10
CAUSAL_PRIOR_TAU_TICKS = 3
CAUSAL_VEL_DWELL_TICKS = 5

# Frozen turning command constants matching real 12/14 trial segment
TURN_VX = 0.55
TURN_VYAW = 0.30
TURN_START_S = 3.60
TURN_END_S = 6.10
TURN_RAMP_S = 0.16
STAND_LEAD_S = 0.60
STARTUP_RAMP_S = 0.20

# Delay ticks at 50 Hz for delay_substeps=8 (20 physics substeps = 2 control ticks = 40 ms)
DEFAULT_D50 = 2


def wrap_angle_rad(angle: np.ndarray | float) -> np.ndarray | float:
    return (np.asarray(angle) + np.pi) % (2.0 * np.pi) - np.pi


def quat_to_yaw(q_xyzw: np.ndarray) -> np.ndarray:
    x, y, z, w = q_xyzw[..., 0], q_xyzw[..., 1], q_xyzw[..., 2], q_xyzw[..., 3]
    return np.arctan2(2.0 * (w * z + x * y), 1.0 - 2.0 * (y * y + z * z))


def heading_vel_from_root(root_slice: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Rotate world xy linear velocity `[..., 7:9]` into horizontal heading frame `(v_fwd, v_lat)`."""
    yaw = quat_to_yaw(root_slice[..., 3:7])
    vx_w, vy_w = root_slice[..., 7], root_slice[..., 8]
    c, s = np.cos(yaw), np.sin(yaw)
    v_fwd = c * vx_w + s * vy_w
    v_lat = -s * vx_w + c * vy_w
    return v_fwd, v_lat


def build_r5_schedule(mode: str, n: int, steps: int, dt: float) -> tuple[np.ndarray, dict[str, Any]]:
    """Build deterministic command schedule `[steps, n, 5]` preserving startup ramp and optional finite turn."""
    if mode not in ('straight_vx055_yaw0', 'turn_vx055_yaw030'):
        raise ValueError(f'Unsupported R5 schedule mode: {mode!r}')

    sched = np.zeros((steps, n, 5), dtype=np.float32)
    lead = max(0, round(STAND_LEAD_S / dt))
    ramp = max(2, round(STARTUP_RAMP_S / dt))
    sched[lead:, :, 0] = TURN_VX
    if lead > 0:
        sched[:lead, :, 3] = 1.0
    rlen = min(ramp, max(1, steps - lead))
    sched[lead : lead + rlen, :, 0] = TURN_VX * np.linspace(0.2, 1.0, rlen)[:, None]

    t_start = round(TURN_START_S / dt)
    t_end = min(steps, round(TURN_END_S / dt))
    t_ramp = max(1, round(TURN_RAMP_S / dt))
    if mode == 'turn_vx055_yaw030' and t_end > t_start:
        prof = np.zeros((steps,), dtype=np.float32)
        in_len = min(t_ramp, t_end - t_start)
        prof[t_start : t_start + in_len] = TURN_VYAW * np.linspace(1.0 / in_len, 1.0, in_len)
        plat_start = t_start + in_len
        out_len = min(t_ramp, max(0, t_end - plat_start))
        plat_end = t_end - out_len
        if plat_end > plat_start:
            prof[plat_start:plat_end] = TURN_VYAW
        if out_len > 0:
            # Linear ramp down toward 0 on the final tick before returning to straight walking
            prof[plat_end:t_end] = TURN_VYAW * np.linspace((out_len - 1) / out_len, 0.0, out_len)
        sched[:, :, 2] = prof[:, None]

    vyaw_1d = sched[:, 0, 2]
    meta = {
        'schedule_mode': mode,
        'dt': float(dt),
        'steps': int(steps),
        'stand_lead_ticks': int(lead),
        'startup_ramp_ticks': int(rlen),
        'vx_steady': float(TURN_VX),
        'turn_vyaw_peak': float(vyaw_1d.max()),
        'turn_window_ticks': [int(t_start), int(t_end)],
        'turn_ramp_ticks': int(t_ramp),
        'yaw_gt_0p25_duration_s': round(float(np.sum(vyaw_1d > 0.25) * dt), 4),
        'yaw_integral_rad': round(float(np.sum(vyaw_1d) * dt), 4),
    }
    return sched, meta


def verify_schedule_alignment(trace_or_npz: Any, expected_sched: np.ndarray, atol: float = 1e-5) -> dict[str, Any]:
    """Verify teacher `command` matches schedule across all live ticks & `student_command` matches after startup zeroing."""
    cmd = np.asarray(trace_or_npz['command'], dtype=np.float32)
    scmd = np.asarray(trace_or_npz['student_command'], dtype=np.float32)
    live = np.asarray(trace_or_npz['live'], dtype=bool)
    alpha = np.asarray(trace_or_npz['student_alpha'], dtype=np.float64)
    max_cmd_diff = float(np.abs(cmd[:, :, :4][live] - expected_sched[:, :, :4][live]).max()) if live.any() else 0.0
    # During startup (alpha < 1.0 / <= 0.4s first_response blend), eval_multiskill_dp explicitly zeroes `cmd_in[:] = 0.0`.
    # Check both startup zeroing (where alpha < 1.0 -> scmd == 0) and full steady-state parity once alpha == 1.0!
    startup_mask = live & (alpha[:, None] < 1.0 - 1e-6)
    steady_mask = live & (alpha[:, None] >= 1.0 - 1e-6)
    # Note: on exact tick where alpha transitions to 1.0 (`(step - first_response)*dt == 0.4`), `<= 0.4` still zeroes 1 tick!
    if steady_mask.any():
        first_steady_t = int(np.flatnonzero(alpha >= 1.0 - 1e-6)[0])
        if np.allclose(scmd[first_steady_t], 0.0, atol=atol):
            steady_mask[first_steady_t, :] = False
            startup_mask[first_steady_t, :] = live[first_steady_t, :]
    max_startup_scmd = float(np.abs(scmd[startup_mask]).max()) if startup_mask.any() else 0.0
    max_steady_scmd_diff = float(np.abs(scmd[steady_mask] - expected_sched[:, :, :3][steady_mask]).max()) if steady_mask.any() else 0.0
    return {
        'ok': bool(max_cmd_diff <= atol and max_startup_scmd <= atol and max_steady_scmd_diff <= atol),
        'max_command_diff': round(max_cmd_diff, 7),
        'max_startup_student_command_nonzero': round(max_startup_scmd, 7),
        'max_steady_student_command_diff': round(max_steady_scmd_diff, 7),
    }


def select_causal_handback_r5(
    source: Any,
    eid: int,
    start_tick: int,
    h_min: int = CAUSAL_H_MIN,
    h_max: int = CAUSAL_H_MAX,
) -> dict[str, Any]:
    """Evaluate frozen CAUSAL_HANDBACK_V1 sequentially over t in [s+h_min, min(n_live-1, s+h_max)].

    Strict causality: uses only step-start observations `<= t` (`live`, `foot_force4`, `gravity`, `root`, `dq`)
    and 500 Hz `tau` strictly up to `t - 1` (`tau[t-3 : t]`). Never peeks at end-of-tick `reset[t]` or `> t`.
    Uses `root` offline ground truth (explicitly declared; never fed to student).
    """
    live = np.asarray(source['live'][:, eid], dtype=bool)
    n_live = int(np.flatnonzero(~live)[0]) if (~live).any() else int(len(live))

    ff4 = np.asarray(source['foot_force4'][:, eid], dtype=np.float32)
    grav = np.asarray(source['gravity'][:, eid], dtype=np.float64)
    root = np.asarray(source['root'][:, eid], dtype=np.float64)
    dq = np.asarray(source['dq'][:, eid], dtype=np.float32)
    limits = np.asarray(source['torque_limits'], dtype=np.float32).squeeze()[list(LOAD_JOINTS)]
    tau_ratio = np.abs(
        np.asarray(source['tau'][:, eid], dtype=np.float32)[:, :, list(LOAD_JOINTS)] / limits[None, None, :]
    )

    sup = ff4.reshape(-1, 2, 2).max(axis=-1) > CAUSAL_FORCE_THRESHOLD_N
    tilt_deg = np.degrees(np.arccos(np.clip(-grav[:, 2], -1.0, 1.0)))
    angvel_norm = np.linalg.norm(root[:, 10:13], axis=-1)
    v_fwd, v_lat = heading_vel_from_root(root)
    dq_abs_max = np.abs(dq).max(axis=-1)

    t_lo = int(start_tick) + int(h_min)
    t_hi = min(n_live - 1, int(start_tick) + int(h_max))
    selected_t: int | None = None
    last_fail_reasons: list[str] = []

    for t in range(max(CAUSAL_VEL_DWELL_TICKS - 1, t_lo), t_hi + 1):
        reasons: list[str] = []
        if not bool(live[t - 4 : t + 1].all()):
            reasons.append('not_live_dwell5')
        if not bool(np.all(sup[t - 4 : t + 1, 0] | sup[t - 4 : t + 1, 1])):
            reasons.append('double_airborne_in_last5')
        if not bool((sup[t - 1, 0] and sup[t, 0]) or (sup[t - 1, 1] and sup[t, 1])):
            reasons.append('no_same_foot_stable_2ticks')
        if float(tilt_deg[t - 4 : t + 1].max()) > CAUSAL_TILT_MAX_DEG:
            reasons.append('tilt_max5_gt_15deg')
        if float(angvel_norm[t - 4 : t + 1].max()) > CAUSAL_ANGVEL_MAX_RAD_S:
            reasons.append('angvel_max5_gt_2rads')
        if float(dq_abs_max[t - 4 : t + 1].max()) > CAUSAL_DQ_MAX_RAD_S:
            reasons.append('dq_max5_gt_18')
        if abs(float(v_lat[t - 4 : t + 1].mean())) > CAUSAL_LAT_VEL_MEAN_MAX:
            reasons.append('v_lat_mean5_gt_0p30')
        if float(v_fwd[t - 4 : t + 1].mean()) <= CAUSAL_FWD_VEL_MEAN_MIN:
            reasons.append('v_fwd_mean5_le_0p10')
        prior_tau = tau_ratio[t - CAUSAL_PRIOR_TAU_TICKS : t].reshape(-1, len(LOAD_JOINTS))
        if int(longest_run(prior_tau >= 0.95).max()) >= SATURATION_SUBSTEPS:
            reasons.append('prior3ticks_sat95_ge_20ms')

        if not reasons:
            selected_t = int(t)
            break
        last_fail_reasons = reasons

    if selected_t is None:
        return {
            'env': int(eid),
            'start_tick': int(start_tick),
            'selected_t_hb': None,
            'H': None,
            'handback_timed_out': True,
            'live_ticks_in_teacher_run': int(n_live),
            'search_window': [t_lo, int(start_tick) + int(h_max)],
            'pose_at_hb': None,
            'last_candidate_fail_reasons': last_fail_reasons,
        }

    prior_tau = tau_ratio[selected_t - CAUSAL_PRIOR_TAU_TICKS : selected_t].reshape(-1, len(LOAD_JOINTS))
    return {
        'env': int(eid),
        'start_tick': int(start_tick),
        'selected_t_hb': int(selected_t),
        'H': int(selected_t - int(start_tick)),
        'handback_timed_out': False,
        'live_ticks_in_teacher_run': int(n_live),
        'search_window': [t_lo, int(start_tick) + int(h_max)],
        'pose_at_hb': {
            'support_foot_2ticks': [bool(sup[selected_t - 1, 0] and sup[selected_t, 0]), bool(sup[selected_t - 1, 1] and sup[selected_t, 1])],
            'tilt_max5_deg': round(float(tilt_deg[selected_t - 4 : selected_t + 1].max()), 4),
            'angvel_max5_rad_s': round(float(angvel_norm[selected_t - 4 : selected_t + 1].max()), 4),
            'dq_max5_50hz_rad_s': round(float(dq_abs_max[selected_t - 4 : selected_t + 1].max()), 4),
            'v_fwd_mean5_m_s': round(float(v_fwd[selected_t - 4 : selected_t + 1].mean()), 4),
            'v_lat_mean5_m_s': round(float(v_lat[selected_t - 4 : selected_t + 1].mean()), 4),
            'prior3ticks_max_sat95_run': int(longest_run(prior_tau >= 0.95).max()),
        },
        'last_candidate_fail_reasons': [],
    }


def compute_heading_tracking(source: Any, eid: int) -> dict[str, Any]:
    """Evaluate command heading alignment (so commanded +0.30 rad/s turn is not conflated with instability)."""
    live = np.asarray(source['live'][:, eid], dtype=bool)
    n_live = int(np.flatnonzero(~live)[0]) if (~live).any() else int(len(live))
    dt = float(source['dt'])
    root = np.asarray(source['root'][:n_live, eid], dtype=np.float64)
    cmd = np.asarray(source['command'][:n_live, eid], dtype=np.float64)
    yaw0 = float(quat_to_yaw(root[0:1, 3:7])[0])
    actual_rel_yaw = np.unwrap(quat_to_yaw(root[:, 3:7]) - yaw0)
    cmd_vyaw = cmd[:, 2]
    desired_rel_yaw = np.concatenate(([0.0], np.cumsum(cmd_vyaw[:-1] * dt)))
    yaw_err = wrap_angle_rad(actual_rel_yaw - desired_rel_yaw)
    actual_wz = root[:, 12]
    vyaw_rmse = float(np.sqrt(np.mean((actual_wz - cmd_vyaw) ** 2)))
    return {
        'live_ticks': int(n_live),
        'desired_turn_total_rad': round(float(np.sum(cmd_vyaw) * dt), 4),
        'actual_rel_yaw_end_deg': round(float(np.degrees(actual_rel_yaw[-1])), 2),
        'desired_rel_yaw_end_deg': round(float(np.degrees(desired_rel_yaw[-1])), 2),
        'final_yaw_err_deg': round(float(np.degrees(yaw_err[-1])), 2),
        'max_abs_yaw_err_deg': round(float(np.max(np.abs(np.degrees(yaw_err)))), 2),
        'vyaw_rmse_rad_s': round(vyaw_rmse, 4),
    }


def detect_lateral_risk_diag(
    source: Any,
    eid: int,
    risk_tick: int | None,
    threshold_m_s: float = 0.50,
    window: int = 10,
) -> dict[str, Any]:
    """Strict diagnostic-only causal trigger: 10-tick heading-frame rolling `|mean(v_lat)| > 0.50 m/s`."""
    live = np.asarray(source['live'][:, eid], dtype=bool)
    n_live = int(np.flatnonzero(~live)[0]) if (~live).any() else int(len(live))
    root = np.asarray(source['root'][:n_live, eid], dtype=np.float64)
    _, v_lat = heading_vel_from_root(root)
    first_flag: int | None = None
    max_vlat_mean10 = 0.0
    for t in range(window - 1, n_live):
        m10 = abs(float(np.mean(v_lat[t - window + 1 : t + 1])))
        max_vlat_mean10 = max(max_vlat_mean10, m10)
        if first_flag is None and m10 > threshold_m_s:
            first_flag = int(t)
    lead_vs_risk = (int(risk_tick) - first_flag) if (first_flag is not None and risk_tick is not None) else None
    return {
        'triggered': first_flag is not None,
        'first_flag_tick': first_flag,
        'risk_tick': risk_tick,
        'lead_ticks_vs_risk': lead_vs_risk,
        'max_abs_v_lat_mean10_m_s': round(max_vlat_mean10, 4),
    }


def _scan_substep_span(
    dq_sub_full: np.ndarray,
    tau_ratio_full: np.ndarray,
    sent_6: np.ndarray,
    rate_6: np.ndarray,
    load_names: list[str],
    sub_start: int,
    sub_end: int,
    dt_sub: float = 0.002,
) -> dict[str, Any] | None:
    if sub_end <= sub_start:
        return None
    dq_seg = dq_sub_full[sub_start:sub_end]
    tau_seg = tau_ratio_full[sub_start:sub_end]
    abs_dq = np.abs(dq_seg)
    flat_idx = int(np.argmax(abs_dq))
    loc_t, loc_j = divmod(flat_idx, abs_dq.shape[1])
    over18 = abs_dq > MAX_OBS_ABS_DQ_RAD_S
    over18_any = over18.any(axis=1)
    max_over18_run = int(longest_run(over18).max())
    sat_runs = longest_run(np.abs(tau_seg) >= 0.95)
    same_sign = np.maximum(longest_run(tau_seg >= 0.95), longest_run(tau_seg <= -0.95))
    d_sent = np.abs(sent_6[max(1, sub_start) : sub_end] - sent_6[max(0, sub_start - 1) : sub_end - 1])
    s_minus_r = np.abs(sent_6[sub_start:sub_end] - rate_6[sub_start:sub_end])
    return {
        'substep_range': [int(sub_start), int(sub_end)],
        'substep_count': int(sub_end - sub_start),
        'max_abs_dq_substep_rad_s': round(float(abs_dq[loc_t, loc_j]), 5),
        'peak_dq_joint': load_names[loc_j],
        'peak_dq_substep_idx': int(sub_start + loc_t),
        'substeps_dq_gt_18': int(over18_any.sum()),
        'max_consec_dq_gt_18_substeps': max_over18_run,
        'max_consec_dq_gt_18_ms': round(float(max_over18_run * dt_sub * 1000.0), 2),
        'max_sat95_run_substeps': int(sat_runs.max()),
        'max_sat95_run_ms': round(float(sat_runs.max() * dt_sub * 1000.0), 2),
        'sat95_run_per_joint_substeps': sat_runs.tolist(),
        'same_sign_sat95_max': int(same_sign.max()),
        'max_abs_delta_sent_rad': round(float(d_sent.max()), 6) if d_sent.size else 0.0,
        'max_abs_sent_minus_rate_rad': round(float(s_minus_r.max()), 6) if s_minus_r.size else 0.0,
    }


def audit_handback_full_r5(
    source: Any,
    eid: int,
    start_tick: int,
    return_after: int | None,
) -> dict[str, Any]:
    """Complete R5 delay-tail & post-handback audit separating 50Hz obs, 500Hz inst/sustained peaks, & post+20 ticks.

    - Full teacher+delay window: `[s, s + H + d50)` where `d50 = ceil(delay_ticks / 10)` (or `[s, sub_live)` if `H is None`).
    - Explicitly separates:
      1) `obs_50hz_dq_gt_18`: split into `pre_switch [s-9, s)`, `teacher_enqueue [s, s+H)`, and `delay_tail [s+H, s+H+d50)`.
      2) `full_takeover_and_delay_tail`: `[s*10, (s+H+d50)*10)` 500 Hz peak, duration `>18`, sustained `>=20ms` (`>=10` substeps) torque saturation.
      3) `delay_tail_only`: `[(s+H)*10, (s+H+d50)*10)` 500 Hz peak, duration `>18`, saturation.
      4) `post_handback_20ticks`: `[(s+H+d50)*10, (s+H+d50+20)*10)` standalone 20-tick post-handback stats (None if `H is None`).
    """
    live = np.asarray(source['live'][:, eid], dtype=bool)
    reset = np.asarray(source['reset'][:, eid], dtype=bool)
    n_live = int(np.flatnonzero(~live)[0]) if (~live).any() else int(len(live))
    sub_live_ticks = min(n_live, int(np.flatnonzero(reset[:n_live])[0])) if reset[:n_live].any() else n_live

    delay_t = int(source['delay_ticks'])
    d50 = (delay_t + SUBSTEPS - 1) // SUBSTEPS
    s = int(start_tick)

    jnames = [str(x) for x in source['joint_names']]
    load_idx = [int(x) for x in source['diagnostic_joints']]
    load_names = [jnames[i] for i in load_idx]
    dq_50 = np.asarray(source['dq'][:n_live, eid], dtype=np.float32)
    dq_sub = np.asarray(source['dq_substep'][:sub_live_ticks, eid], dtype=np.float32).reshape(-1, len(load_idx))

    limits = np.asarray(source['torque_limits'], dtype=np.float32).squeeze()[load_idx]
    tau_sel = np.asarray(source['tau'][:sub_live_ticks, eid], dtype=np.float32)[:, :, load_idx]
    tau_ratio = (tau_sel / limits[None, None, :]).reshape(-1, len(load_idx))

    sent_raw = np.asarray(source['sent_target'][:sub_live_ticks, eid], dtype=np.float32)
    rate_raw = np.asarray(source['rate_target'][:sub_live_ticks, eid], dtype=np.float32)
    sent_6 = (sent_raw[..., load_idx] if sent_raw.shape[-1] == 29 else sent_raw).reshape(-1, len(load_idx))
    rate_6 = (rate_raw[..., load_idx] if rate_raw.shape[-1] == 29 else rate_raw).reshape(-1, len(load_idx))

    sub_limit = sub_live_ticks * SUBSTEPS
    if return_after is None:
        # Timed out: continuous teacher through end of live trace
        hb_tick = n_live
        eff_hb_tick = sub_live_ticks
        tail_obs_end = n_live
        full_sub_end = sub_limit
    else:
        hb_tick = s + int(return_after)
        eff_hb_tick = hb_tick + d50
        tail_obs_end = min(n_live, eff_hb_tick)
        full_sub_end = min(sub_limit, eff_hb_tick * SUBSTEPS)

    # 1. 50 Hz observation |dq| > 18 split cleanly across pre_switch / teacher_enqueue / delay_tail (+ post20 separate)
    obs_pre, obs_enq, obs_tail, obs_post20 = [], [], [], []
    obs_50_max_in_full = 0.0
    for t in range(max(0, s - 9), tail_obs_end):
        row = np.abs(dq_50[t])
        obs_50_max_in_full = max(obs_50_max_in_full, float(row.max()))
        if np.any(row > MAX_OBS_ABS_DQ_RAD_S):
            for ji in np.flatnonzero(row > MAX_OBS_ABS_DQ_RAD_S).tolist():
                item = {'tick': int(t), 'joint': jnames[ji], 'dq_rad_s': round(float(dq_50[t, ji]), 4)}
                if t < s:
                    obs_pre.append(item)
                elif t < hb_tick:
                    obs_enq.append(item)
                else:
                    obs_tail.append(item)

    if return_after is not None:
        for t in range(eff_hb_tick, min(n_live, eff_hb_tick + 20)):
            row = np.abs(dq_50[t])
            if np.any(row > MAX_OBS_ABS_DQ_RAD_S):
                for ji in np.flatnonzero(row > MAX_OBS_ABS_DQ_RAD_S).tolist():
                    obs_post20.append({'tick': int(t), 'joint': jnames[ji], 'dq_rad_s': round(float(dq_50[t, ji]), 4)})

    # 2. Four-tick knee extension check across [max(0, s-4), tail_obs_end)
    tgt_knee = np.asarray(source['target'][:n_live, eid][:, [3, 9]], dtype=np.float32)
    rec_knee = tgt_knee[max(0, s - 4) : tail_obs_end]
    knee_ext = (
        np.maximum(0.0, (rec_knee[:-4] - rec_knee[4:]).max(axis=0, initial=0.0))
        if len(rec_knee) > 4
        else np.zeros((2,), dtype=np.float32)
    )

    # 3. Substep spans (500 Hz)
    s_sub = s * SUBSTEPS
    hb_sub = min(sub_limit, hb_tick * SUBSTEPS)
    span_full = _scan_substep_span(dq_sub, tau_ratio, sent_6, rate_6, load_names, s_sub, full_sub_end) if n_live > s else None
    span_tail = (
        _scan_substep_span(dq_sub, tau_ratio, sent_6, rate_6, load_names, hb_sub, full_sub_end)
        if (return_after is not None and sub_limit > hb_sub)
        else None
    )
    span_post20 = (
        _scan_substep_span(
            dq_sub, tau_ratio, sent_6, rate_6, load_names,
            eff_hb_tick * SUBSTEPS, min(sub_limit, (eff_hb_tick + 20) * SUBSTEPS),
        )
        if (return_after is not None and sub_limit > eff_hb_tick * SUBSTEPS)
        else None
    )

    # 4. Gate verdict for full takeover + delay tail
    gate_reasons: list[str] = []
    if n_live <= s or (return_after is not None and sub_limit < (hb_tick + d50) * SUBSTEPS and not reset[:n_live].any() and n_live < eff_hb_tick):
        pass
    if return_after is not None and n_live < eff_hb_tick:
        gate_reasons.append('incomplete_delay_tail_before_handback')
    if obs_pre or obs_enq:
        gate_reasons.append('implausible_joint_velocity_history_pre_or_teacher')
    if obs_tail:
        gate_reasons.append('delay_tail_50hz_dq_gt_18')
    if span_full is not None and span_full['max_sat95_run_substeps'] >= SATURATION_SUBSTEPS:
        gate_reasons.append('sustained_500hz_effort_saturation_ge_20ms')
    if float(np.max(knee_ext)) >= FOUR_TICK_KNEE_EXTENSION_RAD:
        gate_reasons.append('unphysical_knee_extension_spike')

    # Note: 500 Hz >18 instantaneous/sustained duration is reported explicitly alongside gate!
    return {
        'start_tick': s,
        'return_after': return_after,
        'd50_ticks': d50,
        'handback_tick': int(hb_tick) if return_after is not None else None,
        'effective_handback_tick': int(eff_hb_tick) if return_after is not None else None,
        'live_ticks': int(n_live),
        'sub_live_ticks': int(sub_live_ticks),
        'obs_50hz_max_abs_dq_in_full_window': round(obs_50_max_in_full, 4),
        'obs_50hz_gt_18': {
            'pre_switch': obs_pre,
            'teacher_enqueue': obs_enq,
            'delay_tail': obs_tail,
            'post_handback_20ticks': obs_post20,
        },
        'max_four_tick_knee_extension_rad': [round(float(x), 6) for x in knee_ext.tolist()],
        'full_takeover_and_delay_tail_500hz': span_full,
        'delay_tail_only_500hz': span_tail,
        'post_handback_20ticks_500hz': span_post20,
        'full_window_gate_ok': len(gate_reasons) == 0,
        'full_window_gate_rejections': gate_reasons,
    }
