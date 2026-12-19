#!/usr/bin/env python3
"""Read-only System ID & down-stair phase/load analysis on existing frozen R5 sim traces."""
from __future__ import annotations

import csv
import hashlib
import json
from pathlib import Path
from typing import Any, Dict, List

import sys
import numpy as np
sys.path.insert(0, '/data/g1_stairs_work/ref_runtime/reference/teacher_recording_v2')
from recording_math import URDFFK, quaternion_matrix
URDF_PATH = Path('/data/g1_stairs_work/ref_runtime/thirdparty/holosoma/src/holosoma/holosoma/data/robots/g1/g1_29dof_rev_1_0.urdf')

OUT_DIR = Path("/data/g1_stairs_work/sim2real_dr_20261215/r5_sysid_20261219/results")
TRACE_SPECS = [
    ("down_s101_vx050", Path("/data/g1_stairs_work/il_r4_20261215/dev/stairs_down_s61215101_d8/diagnose/trace.npz")),
    ("down_s102_vx050", Path("/data/g1_stairs_work/il_r4_20261215/dev/stairs_down_s61215102_d8/diagnose/trace.npz")),
    ("down_s102_vx055", Path("/data/g1_stairs_work/il_r5_20261215/straight_vx055_yaw0/dev/stairs_down_s61215102_d8/diagnose/trace.npz")),
    ("up_s103_vx050",   Path("/data/g1_stairs_work/il_r4_20261215/dev/stairs_up_s61215103_d8/diagnose/trace.npz")),
]
JOINT_12 = [
    "left_hip_pitch", "left_hip_roll", "left_hip_yaw", "left_knee", "left_ankle_pitch", "left_ankle_roll",
    "right_hip_pitch", "right_hip_roll", "right_hip_yaw", "right_knee", "right_ankle_pitch", "right_ankle_roll",
]
EFFORT_12 = np.array([88.0, 139.0, 88.0, 139.0, 35.0, 35.0, 88.0, 139.0, 88.0, 139.0, 35.0, 35.0], dtype=np.float64)


def quat_xyzw_to_rp_deg(q: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    qn = q / np.clip(np.linalg.norm(q, axis=-1, keepdims=True), 1e-12, None)
    x, y, z, w = qn[..., 0], qn[..., 1], qn[..., 2], qn[..., 3]
    roll = np.degrees(np.arctan2(2.0 * (w * x + y * z), 1.0 - 2.0 * (x * x + y * y)))
    pitch = np.degrees(np.arcsin(np.clip(2.0 * (w * y - z * x), -1.0, 1.0)))
    return roll, pitch


def xcorr_lag_vel(err: np.ndarray, dq: np.ndarray, mask: np.ndarray, dt: float, max_lag: int = 5) -> Dict[str, Any]:
    out = {}
    best_l, best_r = None, -2.0
    for lag in range(0, max_lag + 1):
        idx = np.arange(lag, len(err))
        v = mask[idx] & mask[idx - lag]
        idx = idx[v]
        if idx.size < 30:
            continue
        el, dk = err[idx - lag], dq[idx]
        if el.std() < 1e-6 or dk.std() < 1e-6:
            continue
        r = float(np.corrcoef(el, dk)[0, 1])
        out[f"lag_{lag}_{int(round(lag*dt*1000))}ms"] = round(r, 4)
        if r > best_r:
            best_r, best_l = r, lag
    return {
        "corrs": out,
        "best_lag_ms": round(best_l * dt * 1000.0, 2) if best_l is not None else None,
        "best_corr": round(best_r, 4) if best_l is not None else None,
    }


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    summary: Dict[str, Any] = {"batches": {}, "ep_rows_count": 0}
    ep_rows: List[Dict[str, Any]] = []

    for bname, tpath in TRACE_SPECS:
        rpath = tpath.parent / "result.json"
        res_json = json.loads(rpath.read_text()) if rpath.exists() else {}
        z = np.load(tpath, allow_pickle=True)
        T, N, _ = z["q"].shape
        dt = float(z["dt"])
        sim_dt = float(z["sim_dt"])
        delay_ms = int(z["delay_ticks"]) * sim_dt * 1000.0
        diag_j = [int(x) for x in z["diagnostic_joints"].tolist()]  # [3, 4, 5, 9, 10, 11]
        diag_map = {j: di for di, j in enumerate(diag_j)}

        q_step = z["q"][:, :, :12].astype(np.float64)
        dq_step = z["dq"][:, :, :12].astype(np.float64)
        tgt_all = z["target"][:, :, :12].astype(np.float64)
        # Substep arrays for diagnostic_joints (shape T, N, 10, 6)
        assert np.allclose(EFFORT_12, z["torque_limits"][:12], atol=1e-5)
        delayed_d = z["delayed_clamped"].astype(np.float64)
        sent_sub_d = z["sent_target"].astype(np.float64)
        q_sub_d = z["q_substep"].astype(np.float64)
        dq_sub_d = z["dq_substep"].astype(np.float64)
        tau_sub = z["tau"][:, :, :, :12].astype(np.float64)

        live = z["live"].astype(bool)
        live_t2 = live.copy()
        live_t2[:2, :] = False
        fifo_t2_max_abs_err = float(np.max(np.abs(delayed_d[:, :, -1, :][live_t2] - np.roll(tgt_all[:, :, diag_j], 2, axis=0)[live_t2])))
        root = z["root"].astype(np.float64)
        origins = z["origins"].astype(np.float64)
        levels = z["levels"].astype(int)
        cols = z["columns"].astype(int)
        feet_w = z["feet_world"].astype(np.float64)
        fc_cnt = z["foot_contact_count"].astype(int)
        kp12 = z["kp"][:12].astype(np.float64)
        kd12 = z["kd"][:12].astype(np.float64)
        roll, pitch = quat_xyzw_to_rp_deg(root[:, :, 3:7])
        dx = root[:, :, 0] - origins[None, :, 0]
        dy = root[:, :, 1] - origins[None, :, 1]
        dz = root[:, :, 2] - root[0:1, :, 2]
        live_dzs = [float(dz[np.flatnonzero(live[:, e])[-1], e]) for e in range(N) if live[:, e].any()]

        # Substep-aligned PD check for diagnostic joints (uses same-2ms sent_target, q_substep, dq_substep, tau)
        sysid_segs: Dict[str, Any] = {}
        for sname, smask_2d in (
            ("pre_stair_dx_lt_1p2", live & (dx < 1.2)),
            ("stair_dx_ge_1p2", live & (dx >= 1.2)),
            ("all_live", live),
        ):
            jd: Dict[str, Any] = {}
            for j in diag_j:
                di = diag_map[j]
                lim = float(EFFORT_12[j])
                m = smask_2d & live_t2
                if int(m.sum()) < 20:
                    continue
                # Use substep 0 (closest to step-start target) AND substep 9 (end of 20ms tick)
                low_j = sent_sub_d[:, :, -1, di][m]
                q_j = q_sub_d[:, :, -1, di][m]
                dq_j = dq_sub_d[:, :, -1, di][m]
                tau_j = tau_sub[:, :, -1, j][m]
                des_j = delayed_d[:, :, -1, di][m]
                pol_j = tgt_all[:, :, j][m]
                tau_sub_j = tau_sub[:, :, :, j][m]
                sent_all_sub = sent_sub_d[:, :, :, di][m]
                q_all_sub = q_sub_d[:, :, :, di][m]
                dq_all_sub = dq_sub_d[:, :, :, di][m]

                des_gap = np.abs(des_j - low_j)
                policy_gap = np.abs(pol_j - low_j)
                err_low = np.abs(low_j - q_j)
                tau_r = np.abs(tau_j) / lim
                unsat = (tau_r < 0.70) & (des_gap < 0.03)
                hiload = (tau_r >= 0.85) | (des_gap >= 0.05)

                # Exact 2ms PD formula check
                pd_2ms = np.clip(kp12[j] * (sent_all_sub - q_all_sub) - kd12[j] * dq_all_sub, -lim, lim)
                pd_2ms_err_max = float(np.max(np.abs(tau_sub_j - pd_2ms)))
                # Unclipped PD vs tau (comparable to real tau_est vs kp*(lowcmd_q-q)-kd*dq)
                pd_nom_end = kp12[j] * (low_j - q_j) - kd12[j] * dq_j
                pd_corr = float(np.corrcoef(pd_nom_end, tau_j)[0, 1]) if (pd_nom_end.std() > 1e-4 and tau_j.std() > 1e-4) else None

                # Multi-lag xcorr (50Hz grid, matching real motor_feedback)
                err_list, dq_list, mask_list = [], [], []
                for e in range(N):
                    idx = np.flatnonzero(live_t2[:, e])
                    if idx.size < 20:
                        continue
                    err_list.append(sent_sub_d[idx, e, -1, di] - q_sub_d[idx, e, -1, di])
                    dq_list.append(dq_sub_d[idx, e, -1, di])
                    em = smask_2d[idx, e] & ((np.abs(tau_sub[idx, e, -1, j]) / lim) < 0.70) & (np.abs(delayed_d[idx, e, -1, di] - sent_sub_d[idx, e, -1, di]) < 0.03)
                    mask_list.append(em)
                    err_list.append(np.zeros(6)); dq_list.append(np.zeros(6)); mask_list.append(np.zeros(6, dtype=bool))
                xc_u = xcorr_lag_vel(np.concatenate(err_list), np.concatenate(dq_list), np.concatenate(mask_list), dt, max_lag=5) if err_list else {}

                jd[JOINT_12[j]] = {
                    "n_ticks": int(m.sum()),
                    "n_unsat": int(unsat.sum()),
                    "n_hiload": int(hiload.sum()),
                    "kp": float(kp12[j]),
                    "kd": float(kd12[j]),
                    "clip_gt_0p05rad_frac": round(float(np.mean(des_gap > 0.05)), 5),
                    "policy_to_exec_gt_0p05rad_frac": round(float(np.mean(policy_gap > 0.05)), 5),
                    "policy_to_exec_p95_rad": round(float(np.percentile(policy_gap, 95)), 4),
                    "err_low_minus_q_unsat_p95": round(float(np.percentile(err_low[unsat], 95)), 4) if unsat.sum() >= 10 else None,
                    "err_low_minus_q_hiload_p95": round(float(np.percentile(err_low[hiload], 95)), 4) if hiload.sum() >= 10 else None,
                    "err_low_minus_q_all_p95": round(float(np.percentile(err_low, 95)), 4),
                    "tau_end_abs_p95": round(float(np.percentile(np.abs(tau_j), 95)), 2),
                    "tau_substep_ge95pct_hits": int(np.sum(np.abs(tau_sub_j) >= 0.95 * lim)),
                    "tau_substep_total": int(tau_sub_j.size),
                    "tau_pd_corr_end": round(pd_corr, 4) if pd_corr is not None else None,
                    "pd_2ms_exact_max_err_nm": round(pd_2ms_err_max, 5),
                    "xcorr_dq_vs_err_unsat": xc_u,
                }
            # Also report hip_pitch target-vs-q (no sent_target saved for hip in diagnose traces)
            for j in (0, 6):
                lim = float(EFFORT_12[j])
                m = smask_2d
                err_tgt = np.abs(tgt_all[:, :, j][m] - q_step[:, :, j][m])
                tau_sub_j = tau_sub[:, :, :, j][m]
                jd[JOINT_12[j] + "_target_only"] = {
                    "n_ticks": int(m.sum()),
                    "err_target_minus_q_all_p95": round(float(np.percentile(err_tgt, 95)), 4),
                    "tau_end_abs_p95": round(float(np.percentile(np.abs(tau_sub[:, :, -1, j][m]), 95)), 2),
                    "tau_substep_ge95pct_hits": int(np.sum(np.abs(tau_sub_j) >= 0.95 * lim)),
                    "tau_substep_total": int(tau_sub_j.size),
                }
            sysid_segs[sname] = jd

        # Per-episode stats (step-start i*dt, substep 2ms tau95, load-bearing >100N, URDF heel/toe)
        fk = URDFFK(URDF_PATH, z["joint_names"])
        R_all = quaternion_matrix(root[:, :, 3:7])
        load_2 = z["foot_force4"].astype(np.float64).reshape(T, N, 2, 2).sum(-1)
        p_rel = feet_w - origins[None, :, None, :]
        ground = p_rel[:, :, :, 2] - z["clearance"].astype(np.float64)
        n_pass_front = 0
        for e in range(N):
            lv = np.flatnonzero(live[:, e])
            if lv.size == 0:
                continue
            t_end = float((lv[-1] + 1) * dt)
            max_dx = float(dx[lv, e].max())
            end_dx = float(dx[lv[-1], e])
            end_dz = float(dz[lv[-1], e])
            max_lat = float(np.abs(dy[lv, e]).max())
            survived = bool(lv[-1] == T - 1 and not z["reset"][lv[-1], e])
            # Load-bearing lower foot entry (2 consecutive ticks, load>100N, ground<-0.035, sole_z<-0.03)
            lb_mask = (load_2[:, e] > 100.0) & (ground[:, e] < -0.035) & (p_rel[:, e, :, 2] < -0.03) & live[:, e, None]
            lb_evt = lb_mask[:-1] & lb_mask[1:]
            first_drop_i = int(np.argmax(lb_evt.any(axis=1))) if lb_evt.any() else None
            first_drop_t = round(first_drop_i * dt, 3) if first_drop_i is not None else None
            first_drop_foot = 'none'
            first_drop_dx = None
            heel_m = toe_m = ''
            if first_drop_i is not None:
                side = int(np.argmax(lb_evt[first_drop_i]))
                first_drop_foot = ('L', 'R')[side]
                first_drop_dx = round(float(dx[first_drop_i, e]), 3)
                fname_l = ('left', 'right')[side]
                link = fname_l + '_ankle_roll_link'
                kin = fk.compute(z["q"][first_drop_i:first_drop_i + 1, e], z["dq"][first_drop_i:first_drop_i + 1, e])
                proj = lambda off: fk.point(kin, link, np.array(off))[0][0] @ R_all[first_drop_i, e].T + root[first_drop_i, e, :3] - origins[e]
                cerr = float(np.max(np.abs(proj(fk.sole_offsets[fname_l]) - p_rel[first_drop_i, e, side])))
                assert cerr < 1e-4, f'FK sole_offset mismatch: {cerr}'
                heel_m = round(min(float(proj([-0.05, yy, -0.03])[0]) for yy in (-0.025, 0.025)), 5)
                toe_m = round(max(float(proj([0.12, yy, -0.03])[0]) for yy in (-0.03, 0.03)), 5)
            # Load-bearing stance phase immediately before first lower contact (NOT contact_count > 0)
            if first_drop_i is not None and first_drop_i > 0:
                cL = load_2[first_drop_i - 1, e, 0] > 100.0
                cR = load_2[first_drop_i - 1, e, 1] > 100.0
                phase_pre = 'DS' if (cL and cR) else ('L_stance' if cL else ('R_stance' if cR else 'low_load'))
            else:
                phase_pre = 'not_reached'
            tau_l = np.abs(tau_sub[lv, e, :, :12]) / EFFORT_12[None, None, :]
            knee_tau_max = float(np.max(np.abs(tau_sub[lv, e][:, :, [3, 9]])))
            ank_tau_max = float(np.max(np.abs(tau_sub[lv, e][:, :, [4, 10]])))
            hr_tau_max = float(np.max(np.abs(tau_sub[lv, e][:, :, [1, 7]])))
            # Substep 2ms timestamp for first knee/ankle >= 95% effort
            hi_flat = (tau_l[:, :, [3, 4, 9, 10]] >= 0.95).any(axis=2).reshape(-1)
            hi_sub_idx = np.flatnonzero(hi_flat)
            first_hi_t = round(float((int(lv[0]) * 10 + int(hi_sub_idx[0])) * sim_dt), 3) if hi_sub_idx.size else None
            max_consec_sub = 0
            for jj in (3, 4, 9, 10):
                b = (np.abs(tau_sub[lv, e, :, jj]).reshape(-1) >= 0.95 * EFFORT_12[jj]).astype(np.int8)
                if b.any():
                    d = np.diff(np.r_[0, b, 0])
                    lens = np.flatnonzero(d == -1) - np.flatnonzero(d == 1)
                    max_consec_sub = max(max_consec_sub, int(lens.max()))
            dq_max50 = float(np.abs(dq_step[lv, e, :12]).max())
            dq_max500_diag = float(np.abs(dq_sub_d[lv, e]).max())
            max_abs_roll = float(np.abs(roll[lv, e]).max())
            max_abs_pitch = float(np.abs(pitch[lv, e]).max())
            hi_roll_ticks = np.flatnonzero(np.abs(roll[lv, e]) > 15.0)
            # Step-start timestamp i * dt
            first_roll15_t = round(float(int(lv[hi_roll_ticks[0]]) * dt), 3) if hi_roll_ticks.size else None
            is_down = 'down' in bname
            ok = survived and (end_dx >= (3.0 if is_down else 2.5)) and (max_lat <= 3.5)
            if ok:
                n_pass_front += 1
            knee_err_p95 = float(np.percentile(np.abs(sent_sub_d[lv, e, -1][:, [0, 3]] - q_sub_d[lv, e, -1][:, [0, 3]]), 95))
            ank_err_p95 = float(np.percentile(np.abs(sent_sub_d[lv, e, -1][:, [1, 4]] - q_sub_d[lv, e, -1][:, [1, 4]]), 95))

            ep_rows.append({
                "batch": bname,
                "seed": int(z["seed"]),
                "env_id": e,
                "level": int(levels[e]),
                "col": int(cols[e]),
                "vx_cmd": round(float(z["command"][min(100, T - 1), e, 0]), 3),
                "survived": int(survived),
                "pass_end": int(ok),
                "t_end_s": round(t_end, 2),
                "end_dx_m": round(end_dx, 3),
                "max_dx_m": round(max_dx, 3),
                "end_dz_m": round(end_dz, 3),
                "max_lat_m": round(max_lat, 3),
                "reached_lower_100N": int(first_drop_i is not None),
                "t_first_drop_s": first_drop_t if first_drop_t is not None else "",
                "drop_dx_m": first_drop_dx if first_drop_dx is not None else "",
                "drop_foot": first_drop_foot,
                "heel_m": heel_m,
                "toe_m": toe_m,
                "phase_pre_drop": phase_pre,
                "knee_err_p95_rad": round(knee_err_p95, 4),
                "ank_err_p95_rad": round(ank_err_p95, 4),
                "knee_tau_max_nm": round(knee_tau_max, 2),
                "hip_roll_tau_max_nm": round(hr_tau_max, 2),
                "ank_tau_max_nm": round(ank_tau_max, 2),
                "max_consec_tau95_ms": round(max_consec_sub * sim_dt * 1000.0, 1),
                "first_tau95_s": first_hi_t if first_hi_t is not None else "",
                "first_roll15_s": first_roll15_t if first_roll15_t is not None else "",
                "max_abs_roll_deg": round(max_abs_roll, 2),
                "max_abs_pitch_deg": round(max_abs_pitch, 2),
                "dq_max_50hz_rad_s": round(dq_max50, 2),
                "dq_max_500hz_diag_rad_s": round(dq_max500_diag, 2),
            })

        summary["batches"][bname] = {
            "trace_path": str(tpath),
            "trace_sha256": hashlib.sha256(tpath.read_bytes()).hexdigest(),
            "seed": int(z["seed"]),
            "num_envs": N,
            "steps": T,
            "delay_ms": delay_ms,
            "onboard_flag": bool(z["onboard"]),
            "fifo_t2_max_abs_err": fifo_t2_max_abs_err,
            "live_t2_ticks": int(live_t2.sum()),
            "result_json_passed": res_json.get("passed"),
            "result_json_survived": res_json.get("survived"),
            "strict_end_pass": n_pass_front,
            "live_dz_median_m": round(float(np.median(live_dzs)), 3) if live_dzs else None,
            "sysid_segments": sysid_segs,
        }

    summary["ep_rows_count"] = len(ep_rows)
    out_json = OUT_DIR / "sim_reuse_r5_48ep.json"
    out_csv = OUT_DIR / "sim_reuse_r5_48ep.csv"
    out_json.write_text(json.dumps(summary, indent=2) + "\n")
    with out_csv.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(ep_rows[0].keys()))
        w.writeheader()
        w.writerows(ep_rows)

    print("SYSID_SIM_REUSE_OK", out_json, out_csv)
    for bname, bv in summary["batches"].items():
        print(f"\n=== {bname} | seed={bv['seed']} delay={bv['delay_ms']}ms onboard={bv['onboard_flag']} pass={bv['result_json_passed']}/{bv['num_envs']} strict={bv['strict_end_pass']}/{bv['num_envs']} med_dz={bv['live_dz_median_m']}m ===")
        for sn in ("pre_stair_dx_lt_1p2", "stair_dx_ge_1p2"):
            jd = bv["sysid_segments"][sn]
            if not jd:
                continue
            print(f"  [{sn}]")
            for jn in ("left_knee", "left_ankle_pitch", "right_knee", "right_ankle_pitch"):
                jv = jd[jn]
                xu = jv["xcorr_dq_vs_err_unsat"]
                print(
                    f"    {jn:17s} kp={jv['kp']:4.0f} kd={jv['kd']:.0f} clip>0.05={jv['clip_gt_0p05rad_frac']:.5f} pol>0.05={jv['policy_to_exec_gt_0p05rad_frac']:.5f} "
                    f"err_p95(U/H/A)=({jv['err_low_minus_q_unsat_p95']}/{jv['err_low_minus_q_hiload_p95']}/{jv['err_low_minus_q_all_p95']}) "
                    f"tau_p95={jv['tau_end_abs_p95']:5.1f} sat_sub={jv['tau_substep_ge95pct_hits']}/{jv['tau_substep_total']} "
                    f"pd_corr={jv['tau_pd_corr_end']} pd2ms_err={jv['pd_2ms_exact_max_err_nm']} xcU={xu.get('best_lag_ms')}({xu.get('best_corr')})"
                )
    print("\n=== DOWN-STAIR PHASE_PRE_DROP VS PASS (48 reused eps) ===")
    from collections import Counter
    dn = [r for r in ep_rows if r["batch"].startswith("down_")]
    c_all = Counter((r["phase_pre_drop"], r["pass_end"]) for r in dn)
    print("  (phase_pre_drop, pass_end):", sorted(c_all.items()))
    print("\n=== DOWN-STAIR FAILURES (from 48 reused episodes) ===")
    for r in dn:
        if not r["pass_end"]:
            print(" ", json.dumps(r))


if __name__ == "__main__":
    main()
