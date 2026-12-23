#!/usr/bin/env python3
"""Read-only System Identification on 12/14 raw G1 DirectPolicy logs (G1-1214-replay.zip).

Strictly separates:
  (a) Clock/compute/depth/feedback transport timing
  (b) Policy desired (target / sent-alias) vs onboard projected lowcmd_q
  (c) lowcmd_q -> (q, dq, tau_est) response lag & effective ARX time constant,
      split by unsaturated low-load vs high-load/projected segments, cross-validated
      across segments and across independent logs.

NOTE: 12/14 logs come from g1_ctrl SHA 1ebf2397... (16:00 version). tau_est is motor-estimated
torque (NOT a ground-truth torque sensor). 12/15 evening binaries are offline/UNKNOWN.
"""
from __future__ import annotations

import csv
import hashlib
import io
import json
import math
from pathlib import Path
import struct
import zipfile
from typing import Any, Dict, List, Tuple

import numpy as np

ZIP_PATH = Path("G1-1214-replay.zip")
CLOCK_ZIP_PATH = Path("G1-1214-clock-verification.zip")
OUT_DIR = Path(__file__).resolve().parent.parent / "results"

JOINT_NAMES_12 = [
    "left_hip_pitch", "left_hip_roll", "left_hip_yaw", "left_knee", "left_ankle_pitch", "left_ankle_roll",
    "right_hip_pitch", "right_hip_roll", "right_hip_yaw", "right_knee", "right_ankle_pitch", "right_ankle_roll",
]
# G1 rev 1.0 software effort limits (Nm)
EFFORT_LIMITS_12 = np.array([88.0, 139.0, 88.0, 139.0, 35.0, 35.0, 88.0, 139.0, 88.0, 139.0, 35.0, 35.0], dtype=np.float64)
HARNESS_LOWER_12 = np.array([-2.5057, -0.4986, -2.7326, -0.062267, -0.84767, -0.2368, -2.5057, -2.9421, -2.7326, -0.062267, -0.84767, -0.2368], dtype=np.float64)
HARNESS_UPPER_12 = np.array([2.8548, 2.9421, 2.7326, 2.8548, 0.4986, 0.2368, 2.8548, 0.4986, 2.7326, 2.8548, 0.4986, 0.2368], dtype=np.float64)


def quat_to_rp_deg(q: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    qn = q / np.clip(np.linalg.norm(q, axis=1, keepdims=True), 1e-12, None)
    w, x, y, z = qn.T
    roll = np.degrees(np.arctan2(2.0 * (w * x + y * z), 1.0 - 2.0 * (x * x + y * y)))
    pitch = np.degrees(np.arcsin(np.clip(2.0 * (w * y - x * z), -1.0, 1.0)))
    return roll, pitch


def qstats(x: np.ndarray) -> Dict[str, float]:
    x = np.asarray(x, dtype=np.float64)
    x = x[np.isfinite(x)]
    if x.size == 0:
        return {"n": 0}
    p = np.percentile(x, [0, 50, 95, 99, 100])
    return {
        "n": int(x.size),
        "min": round(float(p[0]), 4),
        "p50": round(float(p[1]), 4),
        "p95": round(float(p[2]), 4),
        "p99": round(float(p[3]), 4),
        "max": round(float(p[4]), 4),
        "mean": round(float(x.mean()), 4),
    }


def parse_eskf_bin(raw: bytes) -> Tuple[Dict[str, Any], np.ndarray]:
    dt = np.dtype(list(zip(
        "ns d idx seq dt pr sh quat gyro acc q dq cmd pv ba pp sv sp pa sa pt pz sz".split(),
        "u8 u8 u4 u4 f4 f4 f4 4f 3f 3f 12f 12f 3f 3f 3f 3f 3f 3f 2u1 2u1 2u1 u1 u1".split(),
    )))
    magic, ver, size, start, count = struct.unpack("<8sIIQQ", raw[:32])
    assert magic == b"G1ESKF1K" and size == dt.itemsize == 252, (magic, ver, size, dt.itemsize)
    arr = np.frombuffer(raw[32:], dtype=dt)
    assert len(arr) == count, (len(arr), count)
    meta = {"ver": int(ver), "size": int(size), "session_ns": int(start), "count": int(count)}
    return meta, arr


def build_arx_window(
    u: np.ndarray, q: np.ndarray, dq: np.ndarray, t: np.ndarray,
    sent: np.ndarray, tau_est: np.ndarray, lim: float,
    past_only: bool = True, max_lag: int = 5,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, List[np.ndarray], np.ndarray]:
    """Unified contiguous 6-tick low-load window for fair lag comparison (separates lag=0 from causal lag>=1)."""
    dt = np.diff(t, prepend=np.nan)
    valid = (np.abs(tau_est) < 0.70 * lim) & (np.abs(sent - u) < 0.03)
    idx = np.arange(max_lag, len(t))
    ok = np.all([(dt[idx - k] >= 0.015) & (dt[idx - k] <= 0.030) for k in range(max_lag)], axis=0)
    ok &= np.all([valid[idx - k] for k in range(int(past_only), max_lag + 1)], axis=0)
    i = idx[ok]
    q_prev = q[i - 1]
    dqdt = dq[i - 1] * dt[i]
    delta = q[i] - q_prev
    u_lags = [u[i - lag] for lag in range(0, max_lag + 1)]
    return q_prev, dqdt, delta, u_lags, i


def _rmse(x: np.ndarray) -> float:
    return float(np.sqrt(np.mean(x * x)))


def fit_eval_delta_arx(tr, ev, max_lag: int = 5) -> Dict[str, Any]:
    """Fit q[k]-q[k-1] = a*q[k-1] + b*u[k-L] + c on identical contiguous window; separate lag0 vs causal lag 1..5."""
    x_tr, _, y_tr, u_tr, _ = tr
    x_ev, dqdt_ev, y_ev, u_ev, _ = ev
    if len(x_tr) < 40 or len(x_ev) < 20:
        return {"source_n": int(len(x_tr)), "test_n": int(len(x_ev)), "skipped": True}
    hold_rad = _rmse(y_ev)
    vel_rad = _rmse(y_ev - dqdt_ev)
    per_lag = {}
    causal_cands = []
    for lag in range(0, max_lag + 1):
        X = np.column_stack([x_tr, u_tr[lag], np.ones_like(x_tr)])
        coef, _, _, _ = np.linalg.lstsq(X, y_tr, rcond=None)
        tr_rmse = _rmse(y_tr - X @ coef)
        ev_pred = coef[0] * x_ev + coef[1] * u_ev[lag] + coef[2]
        ev_rmse = _rmse(y_ev - ev_pred)
        rec = {
            "lag_ticks": int(lag),
            "train_rmse_rad": round(tr_rmse, 6),
            "test_rmse_rad": round(ev_rmse, 6),
            "delta_skill_vs_hold": round(1.0 - (ev_rmse / max(hold_rad, 1e-12)) ** 2, 5),
        }
        per_lag[str(lag)] = rec
        if lag >= 1:
            causal_cands.append((tr_rmse, lag, ev_rmse))
    _, best_lag, best_ev = min(causal_cands)
    return {
        "source_n": int(len(x_tr)),
        "test_n": int(len(x_ev)),
        "causal_best_lag_ticks": int(best_lag),
        "causal_err_rad": round(best_ev, 6),
        "lag0_descriptive_err_rad": per_lag["0"]["test_rmse_rad"],
        "hold_rad": round(hold_rad, 6),
        "velocity_rad": round(vel_rad, 6),
        "delta_skill_vs_hold": round(1.0 - (best_ev / max(hold_rad, 1e-12)) ** 2, 5),
        "per_lag": per_lag,
    }


def fit_arx_1st_order(u: np.ndarray, y: np.ndarray, mask: np.ndarray, lag_steps: int, dt: float) -> Dict[str, Any] | None:
    """Fit y[k] - y[k-1] = a*y[k-1] + b*u[k-lag] + c on a caller-provided unified contiguous index mask."""
    idx = np.flatnonzero(mask)
    if idx.size < 40:
        return None
    X = np.column_stack([y[idx - 1], u[idx - lag_steps], np.ones(idx.size)])
    Y = y[idx] - y[idx - 1]
    coef, _, _, _ = np.linalg.lstsq(X, Y, rcond=None)
    resid = Y - X @ coef
    rmse = _rmse(resid)
    hold_rmse = _rmse(Y)
    a_abs = 1.0 + float(coef[0])
    b = float(coef[1])
    tau_ms = (-dt * 1000.0 / math.log(a_abs)) if (0.01 < a_abs < 0.999) else None
    dc_gain = (b / (1.0 - a_abs)) if abs(1.0 - a_abs) > 1e-4 else None
    return {
        "n": int(idx.size),
        "lag_steps": int(lag_steps),
        "lag_ms": round(lag_steps * dt * 1000.0, 2),
        "delta_skill_vs_hold": round(1.0 - (rmse / max(hold_rmse, 1e-12)) ** 2, 5),
        "a_delta": round(float(coef[0]), 5),
        "b": round(b, 5),
        "c": round(float(coef[2]), 5),
        "tau_eff_ms": round(tau_ms, 2) if tau_ms is not None else None,
        "dc_gain": round(dc_gain, 4) if dc_gain is not None else None,
        "rmse_rad": round(rmse, 6),
        "hold_rmse_rad": round(hold_rmse, 6),
        "_coef": coef.tolist(),
    }


def eval_arx(coef: List[float], u: np.ndarray, y: np.ndarray, mask: np.ndarray, lag_steps: int) -> Dict[str, Any] | None:
    idx = np.flatnonzero(mask)
    if idx.size < 20:
        return None
    X = np.column_stack([y[idx - 1], u[idx - lag_steps], np.ones(idx.size)])
    Y = y[idx] - y[idx - 1]
    rmse = _rmse(Y - X @ np.asarray(coef, dtype=np.float64))
    hold_rmse = _rmse(Y)
    return {"n": int(idx.size), "rmse_rad": round(rmse, 6), "hold_rmse_rad": round(hold_rmse, 6), "delta_skill_vs_hold": round(1.0 - (rmse / max(hold_rmse, 1e-12)) ** 2, 5)}


def best_arx_by_lag(u: np.ndarray, y: np.ndarray, mask: np.ndarray, dt: float, max_lag: int = 5) -> Dict[str, Any] | None:
    """Compare lags on the exact same contiguous window; exclude lag=0 from causal best."""
    n = len(y)
    uni = np.zeros(n, dtype=bool)
    if n > max_lag:
        idx = np.arange(max_lag, n)
        ok = np.ones(len(idx), dtype=bool)
        for k in range(0, max_lag + 1):
            ok &= mask[idx - k]
        uni[idx[ok]] = True
    best = None
    cands = []
    for lag in range(0, max_lag + 1):
        res = fit_arx_1st_order(u, y, uni, lag, dt)
        if res is None:
            continue
        cands.append({k: v for k, v in res.items() if k != "_coef"})
        if lag >= 1 and (best is None or res["rmse_rad"] < best["rmse_rad"]):
            best = res
    if best is None:
        return None
    return {"best": best, "lag0_descriptive": cands[0] if cands else None, "all_lags": cands}


def xcorr_lag_vel(u: np.ndarray, q: np.ndarray, dq: np.ndarray, mask: np.ndarray, dt: float, max_lag: int = 5) -> Dict[str, Any]:
    """Cross-correlation between (u[k-L] - q[k-L]) and dq[k] on the SAME contiguous window for all L=0..max_lag."""
    out = {}
    best_l, best_r = None, -2.0
    err = u - q
    if len(q) <= max_lag:
        return {"corrs": out, "best_lag_steps": None, "best_lag_ms": None, "best_corr": None, "n": 0}
    idx = np.arange(max_lag, len(q))
    v = np.ones(len(idx), dtype=bool)
    for k in range(0, max_lag + 1):
        v &= mask[idx - k]
    idx = idx[v]
    if idx.size < 30:
        return {"corrs": out, "best_lag_steps": None, "best_lag_ms": None, "best_corr": None, "n": int(idx.size)}
    d_k = dq[idx]
    for lag in range(0, max_lag + 1):
        e_l = err[idx - lag]
        if e_l.std() < 1e-6 or d_k.std() < 1e-6:
            continue
        r = float(np.corrcoef(e_l, d_k)[0, 1])
        out[f"lag_{lag}_{int(round(lag*dt*1000))}ms"] = round(r, 4)
        if lag >= 1 and r > best_r:
            best_r, best_l = r, lag
    return {"n": int(idx.size), "corrs": out, "best_lag_steps": best_l, "best_lag_ms": round(best_l * dt * 1000.0, 2) if best_l is not None else None, "best_corr": round(best_r, 4) if best_l is not None else None}


def analyze_segment(
    name: str,
    sl: np.ndarray,
    t: np.ndarray,
    target: np.ndarray,
    sent_alias: np.ndarray,
    fb: np.ndarray,
    cmd: np.ndarray,
    pos: np.ndarray,
    roll: np.ndarray,
    pitch: np.ndarray,
    gyro: np.ndarray,
    age_ms: np.ndarray,
    nis: np.ndarray,
) -> Dict[str, Any]:
    idx = np.flatnonzero(sl)
    if idx.size < 10:
        return {"n": int(idx.size), "skipped": True}
    ts = t[idx]
    dt_arr = np.diff(ts)
    dt_med = float(np.median(dt_arr))
    dz = float(pos[idx[-1], 2] - pos[idx[0], 2])
    dx_path = float(np.sum(np.linalg.norm(np.diff(pos[idx, :2], axis=0), axis=1)))
    if dz <= -0.15:
        vert_dir = "descending"
    elif dz >= 0.15:
        vert_dir = "ascending"
    else:
        vert_dir = "flat_or_short"

    # Mask consecutive ~20ms samples (no large time gaps) for ARX/xcorr
    contig = np.zeros(len(idx), dtype=bool)
    contig[1:] = (dt_arr >= 0.015) & (dt_arr <= 0.030)
    contig[0] = contig[1] if len(idx) > 1 else False

    joints: Dict[str, Any] = {}
    for j in range(12):
        jname = JOINT_NAMES_12[j]
        lim = float(EFFORT_LIMITS_12[j])
        q = fb[idx, j, 0].astype(np.float64)
        dq = fb[idx, j, 1].astype(np.float64)
        tau_est = fb[idx, j, 2].astype(np.float64)
        lowcmd_q = fb[idx, j, 3].astype(np.float64)
        kp = fb[idx, j, 4].astype(np.float64)
        kd = fb[idx, j, 5].astype(np.float64)
        des = sent_alias[idx, j].astype(np.float64)
        tgt = target[idx, j].astype(np.float64)

        des_minus_low = des - lowcmd_q
        tgt_minus_des = tgt - des
        tau_pd_nom = kp * (lowcmd_q - q) - kd * dq
        pd_resid = tau_est - tau_pd_nom
        tau_ratio = np.abs(tau_est) / lim

        # Nominal torque correlation & linear slope
        slope = None
        corr = None
        if tau_pd_nom.std() > 1e-4 and tau_est.std() > 1e-4:
            corr = float(np.corrcoef(tau_pd_nom, tau_est)[0, 1])
            slope = float(np.polyfit(tau_pd_nom, tau_est, 1)[0])

        # Split unsaturated low-load vs high-load/clipped
        unsat = contig & (tau_ratio < 0.70) & (np.abs(des_minus_low) < 0.03)
        hiload = contig & ((tau_ratio >= 0.85) | (np.abs(des_minus_low) >= 0.05))

        arx_unsat = best_arx_by_lag(lowcmd_q, q, unsat, dt_med, max_lag=5)
        arx_hi = best_arx_by_lag(lowcmd_q, q, hiload, dt_med, max_lag=5)
        xc_unsat = xcorr_lag_vel(lowcmd_q, q, dq, unsat, dt_med, max_lag=5)
        xc_hi = xcorr_lag_vel(lowcmd_q, q, dq, hiload, dt_med, max_lag=5)

        joints[jname] = {
            "effort_limit_nm": lim,
            "kp_set": sorted(set(round(float(x), 2) for x in np.unique(kp))),
            "kd_set": sorted(set(round(float(x), 2) for x in np.unique(kd))),
            "n_samples": int(len(idx)),
            "n_unsat": int(unsat.sum()),
            "n_hiload_or_clipped": int(hiload.sum()),
            "abs_target_minus_des_rad": qstats(np.abs(tgt_minus_des)),
            "abs_des_minus_lowcmd_rad": qstats(np.abs(des_minus_low)),
            "clip_gt_0p02rad_frac": round(float(np.mean(np.abs(des_minus_low) > 0.02)), 5),
            "clip_gt_0p05rad_frac": round(float(np.mean(np.abs(des_minus_low) > 0.05)), 5),
            "abs_lowcmd_minus_q_rad": qstats(np.abs(lowcmd_q - q)),
            "abs_des_minus_q_rad": qstats(np.abs(des - q)),
            "abs_lowcmd_minus_q_unsat_p95": round(float(np.percentile(np.abs(lowcmd_q[unsat] - q[unsat]), 95)), 4) if unsat.sum() >= 10 else None,
            "abs_lowcmd_minus_q_hiload_p95": round(float(np.percentile(np.abs(lowcmd_q[hiload] - q[hiload]), 95)), 4) if hiload.sum() >= 10 else None,
            "abs_tau_est_nm": qstats(np.abs(tau_est)),
            "tau_ge_95pct_count": int(np.sum(tau_ratio >= 0.95)),
            "tau_ge_100pct_count": int(np.sum(tau_ratio >= 1.00)),
            "tau_pd_nom_vs_est": {
                "corr": round(corr, 4) if corr is not None else None,
                "slope_est_over_nom": round(slope, 4) if slope is not None else None,
                "abs_resid_nm": qstats(np.abs(pd_resid)),
                "abs_resid_unsat_p95_nm": round(float(np.percentile(np.abs(pd_resid[unsat]), 95)), 3) if unsat.sum() >= 10 else None,
                "abs_resid_hiload_p95_nm": round(float(np.percentile(np.abs(pd_resid[hiload]), 95)), 3) if hiload.sum() >= 10 else None,
            },
            "xcorr_dq_vs_err_unsat": xc_unsat,
            "xcorr_dq_vs_err_hiload": xc_hi,
            "arx_unsat_best": {k: v for k, v in arx_unsat["best"].items() if k != "_coef"} if arx_unsat else None,
            "arx_unsat_coef": arx_unsat["best"]["_coef"] if arx_unsat else None,
            "arx_hiload_best": {k: v for k, v in arx_hi["best"].items() if k != "_coef"} if arx_hi else None,
        }

    return {
        "name": name,
        "t_start_s": round(float(ts[0]), 4),
        "t_end_s": round(float(ts[-1]), 4),
        "duration_s": round(float(ts[-1] - ts[0]), 4),
        "n_samples": int(len(idx)),
        "dt_ms": qstats(dt_arr * 1000.0),
        "dz_m": round(dz, 4),
        "xy_path_m": round(dx_path, 4),
        "verified_vertical_direction": vert_dir,
        "cmd_vx": qstats(cmd[idx, 0]),
        "cmd_wz": qstats(cmd[idx, 2]),
        "depth_age_ms": qstats(age_ms[idx]),
        "roll_deg": qstats(roll[idx]),
        "pitch_deg": qstats(pitch[idx]),
        "max_abs_gyro_rad_s": round(float(np.abs(gyro[idx]).max()), 4),
        "both_nis_gt25_frac": round(float(np.mean((nis[idx] > 25.0).all(axis=1))), 4),
        "joints": joints,
    }


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    report: Dict[str, Any] = {
        "source_zip": str(ZIP_PATH),
        "source_zip_sha256": hashlib.sha256(ZIP_PATH.read_bytes()).hexdigest(),
        "firmware_version_note": "12/14 16:00 old g1_ctrl (SHA prefix 1ebf2397...); NOT 12/15 evening binary (77654fd4...).",
        "board_1215_raw_status": "UNKNOWN / BOARD_OFFLINE (G1 Orin ssh timed out on 2026-12-19 18:53 CST).",
        "field_semantics": {
            "target": "Policy output target (rad), pre-alpha/pre-clamp.",
            "sent": "sent[k] == clip(target[k-1], HARNESS_LOWER_12, HARNESS_UPPER_12) — previous-tick angle-clamped desired (verified max err <= 1.2e-7 rad), pre-rate-limit/pre-torque-projection.",
            "motor_feedback": "Shape (N, 12, 6): [q, dq, tau_est, lowcmd_q, kp, kd]. tau_est is estimated motor torque, NOT a true torque sensor.",
            "lowcmd_q": "Post-1ms-rate-limit and post-torque-projection angle written to DDS lowcmd (State_Diffusion.cpp:357-358).",
        },
        "sent_prev_target_clip_check": {},
        "sha256_verified": {},
        "logs": {},
        "cross_validation": {},
    }

    event_rows: List[Dict[str, Any]] = []
    cached_arrays: Dict[str, Dict[str, Any]] = {}

    with zipfile.ZipFile(ZIP_PATH) as zf:
        events_txt = zf.read("events.txt").decode("utf-8", "replace")
        for line in events_txt.splitlines()[1:6]:
            sha_exp, fpath = line.split()
            fname = Path(fpath).name
            raw = zf.read(fname)
            sha_got = hashlib.sha256(raw).hexdigest()
            assert sha_got == sha_exp, f"SHA mismatch for {fname}: {sha_got} != {sha_exp}"
            report["sha256_verified"][fname] = sha_got

        # Parse logs
        for fname in ("walk_prev1.npz", "walk_prev2.npz", "latest_walk_20261124.npz"):
            raw = zf.read(fname)
            a = dict(np.load(io.BytesIO(raw), allow_pickle=True))
            s = int(a["session_ns"])
            t = (a["source_ns"].astype(np.int64) - s) * 1e-9
            age_ms = (a["source_ns"].astype(np.int64) - a["depth_ns"].astype(np.int64)) / 1e6
            fb = a["motor_feedback"].reshape(len(t), 12, 6).astype(np.float64)
            target = a["target"].astype(np.float64)
            sent = a["sent"].astype(np.float64)
            cmd = a["command"].astype(np.float64)
            pos = np.cumsum(a["odom_dp_h"].astype(np.float64), axis=0)
            roll, pitch = quat_to_rp_deg(a["pelvis_quaternion_wxyz"].astype(np.float64))
            gyro = a["pelvis_gyro_rad_s"].astype(np.float64)
            nis = a["odom_nis"].astype(np.float64)
            outs = a["output_timing_ns"].astype(np.int64)
            ins = a["input_timing_ns"].astype(np.int64)
            fb_ns = a["motor_feedback_ns"].astype(np.int64)
            inf_ms = (outs[:, 1] - outs[:, 0]) / 1e6
            fb_lag_ms = (fb_ns[:, 0] - a["source_ns"].astype(np.int64)) / 1e6
            fb_span_ms = (fb_ns[:, 1] - fb_ns[:, 0]) / 1e6

            # Check ESKF 1kHz match
            eskf_info = None
            eskf_name = f"eskf_1khz_{s}.bin"
            if eskf_name in zf.namelist():
                emeta, earr = parse_eskf_bin(zf.read(eskf_name))
                ebt = (earr["ns"].astype(np.int64) - s) * 1e-9
                eskf_info = {
                    "file": eskf_name,
                    "count": emeta["count"],
                    "t_span_s": [round(float(ebt[0]), 4), round(float(ebt[-1]), 4)],
                    "dt_ms": qstats(np.diff(ebt) * 1000.0),
                    "pp_dz_m": round(float(earr["pp"][-1, 2] - earr["pp"][0, 2]), 4),
                    "pp_end_m": [round(float(x), 4) for x in earr["pp"][-1]],
                    "sp_end_m": [round(float(x), 4) for x in earr["sp"][-1]],
                    "last_ctrl_depth_age_ms": round((int(earr["ns"][-1]) - int(earr["d"][-1])) / 1e6, 3),
                    "pa_both_rej_frac": round(float(np.mean(~earr["pa"].any(axis=1))), 5),
                    "sa_both_rej_frac": round(float(np.mean(~earr["sa"].any(axis=1))), 5),
                }

            # Verify overall direction
            dz_tot = float(pos[-1, 2] - pos[0, 2])
            log_entry: Dict[str, Any] = {
                "session_ns": s,
                "n_frames": int(len(t)),
                "t_span_s": [round(float(t[0]), 4), round(float(t[-1]), 4)],
                "odom_dz_m": round(dz_tot, 4),
                "odom_end_m": [round(float(x), 4) for x in pos[-1]],
                "odom_z_range_m": [round(float(pos[:, 2].min()), 4), round(float(pos[:, 2].max()), 4)],
                "motor_feedback_joint_ids": a["motor_feedback_joint_ids"].tolist(),
                "timing_transport": {
                    "depth_age_ms": qstats(age_ms),
                    "inf_ms": qstats(inf_ms),
                    "ctrl_dt_ms": qstats(np.diff(t) * 1000.0),
                    "fb_ns0_minus_source_ms": qstats(fb_lag_ms),
                    "fb_span_ms": qstats(fb_span_ms),
                },
                "eskf_1khz": eskf_info,
                "segments": {},
            }

            # Segment by verified walking context
            if fname == "walk_prev1.npz":
                segs = {
                    "flat_or_pre_stair_140_160s": (t >= 140.0) & (t < 160.0),
                    "straight_motion_160_178p6s": (t >= 160.0) & (t < 178.6) & (np.abs(cmd[:, 2]) < 0.05),
                    "turning_hiload_178p6_181p5s": (t >= 178.6) & (t < 181.5),
                    "all_window": np.ones(len(t), dtype=bool),
                }
            elif fname == "latest_walk_20261124.npz":
                segs = {
                    "pre_stair_0_10s": t < 10.0,
                    "active_up_10_17p5s": (t >= 10.0) & (t < 17.5),
                    "all_window": np.ones(len(t), dtype=bool),
                }
            else:
                segs = {"all_window": np.ones(len(t), dtype=bool)}

            for sname, smask in segs.items():
                log_entry["segments"][sname] = analyze_segment(
                    sname, smask, t, target, sent, fb, cmd, pos, roll, pitch, gyro, age_ms, nis
                )

            # Item (2): verify sent[k] == clip(target[k-1], HARNESS_LOWER_12, HARNESS_UPPER_12)
            raw_prev = target[:-1, :12]
            clipped_prev = np.clip(raw_prev, HARNESS_LOWER_12, HARNESS_UPPER_12)
            clip_err_all = np.max(np.abs(sent[1:, :12] - clipped_prev), axis=1)
            win_start = 169.5 if fname == "walk_prev1.npz" else (1.0 if fname == "latest_walk_20261124.npz" else float(t[0]))
            wmask = (t >= win_start)
            wmask_p = wmask[1:]
            ankle_clips = (np.abs(clipped_prev - raw_prev)[wmask_p] > 1e-5).sum(axis=0)
            any_ankle_clip_ticks = int((np.abs(clipped_prev - raw_prev)[wmask_p][:, [4, 5, 10, 11]] > 1e-5).any(axis=1).sum())
            report["sent_prev_target_clip_check"][fname] = {
                "window_start_s": win_start,
                "n_window_ticks": int(wmask.sum()),
                "n_pairs": int(wmask_p.sum()),
                "max_err_rad": float(clip_err_all[wmask_p].max()) if wmask_p.any() else None,
                "ankle_clip_ticks_any": any_ankle_clip_ticks,
                "clips_by_joint": {JOINT_NAMES_12[j]: int(ankle_clips[j]) for j in range(12)},
            }

            report["logs"][fname] = log_entry
            cached_arrays[fname] = dict(t=t, fb=fb, sent=sent, target=target, cmd=cmd, pos=pos, roll=roll, pitch=pitch, gyro=gyro, age_ms=age_ms, nis=nis)

            # Build concise causal event rows around key anomalies
            for j_check in (3, 4, 9, 10):  # L/R knee, L/R ankle_pitch
                lim = float(EFFORT_LIMITS_12[j_check])
                tau_r = np.abs(fb[:, j_check, 2]) / lim
                clip_gap = np.abs(sent[:, j_check] - fb[:, j_check, 3])
                err = np.abs(fb[:, j_check, 3] - fb[:, j_check, 0])
                hi_idx = np.flatnonzero((tau_r >= 0.95) | (clip_gap >= 0.15) | (np.abs(fb[:, j_check, 1]) > 14.0))
                if hi_idx.size > 0:
                    # First 3 and peak tau
                    picks = sorted(set(hi_idx[:3].tolist() + [int(np.argmax(tau_r)), int(np.argmax(clip_gap))]))
                    for k in picks:
                        event_rows.append({
                            "log": fname,
                            "t_s": round(float(t[k]), 4),
                            "joint": JOINT_NAMES_12[j_check],
                            "cmd_vx": round(float(cmd[k, 0]), 3),
                            "cmd_wz": round(float(cmd[k, 2]), 3),
                            "dz_from_start_m": round(float(pos[k, 2] - pos[0, 2]), 3),
                            "depth_age_ms": round(float(age_ms[k]), 2),
                            "both_nis_gt25": int((nis[k] > 25.0).all()),
                            "desired_rad": round(float(sent[k, j_check]), 4),
                            "lowcmd_q_rad": round(float(fb[k, j_check, 3]), 4),
                            "q_rad": round(float(fb[k, j_check, 0]), 4),
                            "dq_rad_s": round(float(fb[k, j_check, 1]), 3),
                            "tau_est_nm": round(float(fb[k, j_check, 2]), 2),
                            "tau_ratio": round(float(tau_r[k]), 3),
                            "des_minus_lowcmd_rad": round(float(sent[k, j_check] - fb[k, j_check, 3]), 4),
                            "lowcmd_minus_q_rad": round(float(fb[k, j_check, 3] - fb[k, j_check, 0]), 4),
                            "roll_deg": round(float(roll[k]), 2),
                            "pitch_deg": round(float(pitch[k]), 2),
                        })

            # Also check end-of-log timeline (last 8 frames) for walk_prev2 / latest_walk
            if fname in ("walk_prev2.npz", "latest_walk_20261124.npz"):
                for k in range(max(0, len(t) - 6), len(t)):
                    event_rows.append({
                        "log": fname,
                        "t_s": round(float(t[k]), 4),
                        "joint": "LOG_END",
                        "cmd_vx": round(float(cmd[k, 0]), 3),
                        "cmd_wz": round(float(cmd[k, 2]), 3),
                        "dz_from_start_m": round(float(pos[k, 2] - pos[0, 2]), 3),
                        "depth_age_ms": round(float(age_ms[k]), 2),
                        "both_nis_gt25": int((nis[k] > 25.0).all()),
                        "desired_rad": "",
                        "lowcmd_q_rad": "",
                        "q_rad": "",
                        "dq_rad_s": round(float(np.abs(fb[k, :, 1]).max()), 3),
                        "tau_est_nm": round(float(np.abs(fb[k, :, 2]).max()), 2),
                        "tau_ratio": "",
                        "des_minus_lowcmd_rad": round(float(np.abs(sent[k, :12] - fb[k, :, 3]).max()), 4),
                        "lowcmd_minus_q_rad": round(float(np.abs(fb[k, :, 3] - fb[k, :, 0]).max()), 4),
                        "roll_deg": round(float(roll[k]), 2),
                        "pitch_deg": round(float(pitch[k]), 2),
                    })

    # Cross-log ARX validation on unified 6-tick contiguous low-load window (lag=0 descriptive vs causal lag 1..5)
    c1 = cached_arrays["walk_prev1.npz"]
    c2 = cached_arrays["latest_walk_20261124.npz"]
    report["cross_validation"] = {"past_only_true": {}, "past_only_false": {}}
    for past_only in (True, False):
        key = "past_only_true" if past_only else "past_only_false"
        for j in (0, 1, 3, 4, 6, 7, 9, 10):
            jn = JOINT_NAMES_12[j]
            lim = float(EFFORT_LIMITS_12[j])
            w1 = build_arx_window(c1["fb"][:, j, 3], c1["fb"][:, j, 0], c1["fb"][:, j, 1], c1["t"], c1["sent"][:, j], c1["fb"][:, j, 2], lim, past_only=past_only)
            w2 = build_arx_window(c2["fb"][:, j, 3], c2["fb"][:, j, 0], c2["fb"][:, j, 1], c2["t"], c2["sent"][:, j], c2["fb"][:, j, 2], lim, past_only=past_only)
            report["cross_validation"][key][jn] = {
                "down_to_up": fit_eval_delta_arx(w1, w2),
                "up_to_down": fit_eval_delta_arx(w2, w1),
            }

    # Remove internal coef arrays before serializing JSON
    for log_v in report["logs"].values():
        for seg_v in log_v["segments"].values():
            for jv in seg_v.get("joints", {}).values():
                jv.pop("arx_unsat_coef", None)

    out_json = OUT_DIR / "real_1214_sysid.json"
    out_csv = OUT_DIR / "real_1214_events.csv"
    out_json.write_text(json.dumps(report, indent=2) + "\n")
    if event_rows:
        with out_csv.open("w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(event_rows[0].keys()))
            w.writeheader()
            w.writerows(event_rows)

    print("SYSID_REAL_1214_OK", out_json, out_csv)
    print("SHA256_VERIFIED:", json.dumps(report["sha256_verified"]))
    for fn, lv in report["logs"].items():
        print(f"\n=== {fn} | n={lv['n_frames']} t={lv['t_span_s']} odom_dz={lv['odom_dz_m']}m odom_z_range={lv['odom_z_range_m']} ===")
        tt = lv["timing_transport"]
        print(f"  depth_age_ms={tt['depth_age_ms']['p50']}/{tt['depth_age_ms']['p95']}/{tt['depth_age_ms']['max']} inf_ms={tt['inf_ms']['p50']}/{tt['inf_ms']['p95']}/{tt['inf_ms']['max']} ctrl_dt={tt['ctrl_dt_ms']['p50']}/{tt['ctrl_dt_ms']['p95']}/{tt['ctrl_dt_ms']['max']} fb_lag={tt['fb_ns0_minus_source_ms']['p50']}/{tt['fb_ns0_minus_source_ms']['p95']}/{tt['fb_ns0_minus_source_ms']['max']}")
        if lv["eskf_1khz"]:
            e = lv["eskf_1khz"]
            print(f"  ESKF 1kHz: count={e['count']} pp_dz={e['pp_dz_m']}m last_dAge={e['last_ctrl_depth_age_ms']}ms pa_rej={e['pa_both_rej_frac']} sa_rej={e['sa_both_rej_frac']}")
        for sn, sv in lv["segments"].items():
            if sv.get("skipped") or sn == "all_window":
                continue
            print(f"  seg [{sn}] t=[{sv['t_start_s']},{sv['t_end_s']}] dz={sv['dz_m']}m dir={sv['verified_vertical_direction']} cmd_vx_p50={sv['cmd_vx']['p50']} cmd_wz_max={sv['cmd_wz']['max']} roll=[{sv['roll_deg']['min']},{sv['roll_deg']['max']}] nis>25={sv['both_nis_gt25_frac']}")
            for jn in ("left_hip_pitch", "left_knee", "left_ankle_pitch", "right_hip_pitch", "right_knee", "right_ankle_pitch"):
                jv = sv["joints"][jn]
                au = jv["arx_unsat_best"] or {}
                ah = jv["arx_hiload_best"] or {}
                xu = jv["xcorr_dq_vs_err_unsat"]
                print(
                    f"    {jn:17s} nU={jv['n_unsat']:3d} nH={jv['n_hiload_or_clipped']:3d} clip>0.05={jv['clip_gt_0p05rad_frac']:.3f} "
                    f"err_p95(U/H)=({jv['abs_lowcmd_minus_q_unsat_p95']}/{jv['abs_lowcmd_minus_q_hiload_p95']}) "
                    f"tau_p95={jv['abs_tau_est_nm']['p95']:5.1f} tau>=95%={jv['tau_ge_95pct_count']:2d} "
                    f"pd_corr={jv['tau_pd_nom_vs_est']['corr']} slope={jv['tau_pd_nom_vs_est']['slope_est_over_nom']} "
                    f"xcU_lag={xu['best_lag_ms']}({xu['best_corr']}) arxU=(L={au.get('lag_ms')},tau={au.get('tau_eff_ms')},skill={au.get('delta_skill_vs_hold')})"
                )
    print("\n=== SENT[k] VS CLIP(TARGET[k-1]) CHECK ===")
    print(json.dumps(report["sent_prev_target_clip_check"]))
    print("\n=== CROSS-LOG UNIFIED CAUSAL ARX (past_only=True) ===")
    for jn, cv in report["cross_validation"]["past_only_true"].items():
        if jn in ("left_knee", "right_knee", "left_ankle_pitch", "right_ankle_pitch"):
            d2u, u2d = cv["down_to_up"], cv["up_to_down"]
            print(f"  {jn:17s} d->u(L={d2u.get('causal_best_lag_ticks')},arx={d2u.get('causal_err_rad')},hold={d2u.get('hold_rad')},vel={d2u.get('velocity_rad')}) | u->d(L={u2d.get('causal_best_lag_ticks')},arx={u2d.get('causal_err_rad')},hold={u2d.get('hold_rad')},vel={u2d.get('velocity_rad')})")


if __name__ == "__main__":
    main()
