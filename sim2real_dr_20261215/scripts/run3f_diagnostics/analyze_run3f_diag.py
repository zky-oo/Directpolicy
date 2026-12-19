"""CPU-only analyzer for the Run 3F 3-part frozen diagnostic batch.

Reads compact .npz + .json outputs under evals/diag_run3f_20261219/ and produces
summary_run3f_diag.json plus concise terminal tables covering:
  - Audit & reproduction parity across all 33 runs
  - Exp 1 Clean saturation decomposition (joint x support phase x segment x PD mechanism)
  - Exp 1 + 2 Harsh foot force decomposition (segment x matched progress x contact/impact phase x knee angle x RFI slope)
  - Exp 3 #5/#7 delay 40->30 ms counterfactual & DR parameter comparison
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any, Dict, List, Tuple

import numpy as np

LABELS = ["baseline", "r3_200", "r3d_100", "r3e_50", "r3e_100"]
TERRAINS = ["stairs_down", "stairs_up"]
DELAY_LABELS = ["r3e_100", "r3e_50", "r3d_100"]
CONTACT_THR_N = 20.0
IMPACT_SUBSTEPS = 15  # 30 ms at 500 Hz
DT_CTRL = 0.02
DT_SUB = 0.002
G_ACC = 9.81
PUSH_EXCL_STEPS = 5  # exclude push tick +/- 5 ticks (100 ms)


def _load(prefix: Path) -> Tuple[Dict[str, Any], Dict[str, np.ndarray]]:
    meta = json.loads((Path(str(prefix) + ".json")).read_text())
    with np.load(Path(str(prefix) + ".npz"), allow_pickle=False) as z:
        npz = {k: z[k] for k in z.files}
    return meta, npz


def _segment_name(dx: float) -> str:
    if dx < 1.2:
        return "start_lt_1p2"
    if dx < 3.5:
        return "stairs_1p2_3p5"
    if dx < 4.5:
        return "trans_3p5_4p5"
    if dx < 8.0:
        return "exit_4p5_8p0"
    return "flat_ge_8p0"


def _joint_side(name: str) -> str:
    if name.startswith("left_"):
        return "left"
    if name.startswith("right_"):
        return "right"
    return "waist"


def _build_clean_mask(npz: Dict[str, np.ndarray]) -> np.ndarray:
    """Return (N, S) bool mask of live ticks excluding tick 0 and push +/- 5 ticks."""
    alive = npz["alive_pre"].astype(bool)
    n, s = alive.shape
    m = alive.copy()
    m[:, 0] = False
    pushes = npz["push_applied"].astype(bool)
    for eid in range(n):
        p_idx = np.flatnonzero(pushes[eid])
        for p in p_idx:
            lo = max(0, int(p) - PUSH_EXCL_STEPS)
            hi = min(s, int(p) + PUSH_EXCL_STEPS + 1)
            m[eid, lo:hi] = False
    return m


def _compute_impact_flags(foot_fz_sub: np.ndarray) -> np.ndarray:
    """Return (N, S, D, 2) bool: True for first 15 substeps after rising edge across 20 N."""
    n, s, d, _ = foot_fz_sub.shape
    flat = foot_fz_sub.reshape(n, s * d, 2) > CONTACT_THR_N
    impact = np.zeros_like(flat, dtype=bool)
    for eid in range(n):
        for fi in range(2):
            c = flat[eid, :, fi]
            rem = 0
            prev = False
            for t in range(len(c)):
                if c[t] and not prev:
                    rem = IMPACT_SUBSTEPS
                if c[t] and rem > 0:
                    impact[eid, t, fi] = True
                    rem -= 1
                elif not c[t]:
                    rem = 0
                prev = bool(c[t])
    return impact.reshape(n, s, d, 2)


def analyze_clean_saturation(out_dir: Path) -> Dict[str, Any]:
    res: Dict[str, Any] = {}
    for terrain in TERRAINS:
        t_res: Dict[str, Any] = {}
        base_hits = None
        for label in LABELS:
            meta, npz = _load(out_dir / f"clean_{terrain}_{label}")
            jnames = [str(x) for x in npz["lower_dof_names"].tolist()]
            tau_lim = npz["torque_limits_lower"].astype(np.float64)
            hits_by_j = npz["sat_hits_by_env_joint"].sum(axis=0).astype(int)
            hard_by_j = npz["hard_hits_by_env_joint"].sum(axis=0).astype(int)
            tot_hits = int(hits_by_j.sum())
            if label == "baseline":
                base_hits = tot_hits

            ev_env = npz["sat_ev_env"].astype(int)
            ev_j = npz["sat_ev_joint"].astype(int)
            ev_tau = npz["sat_ev_tau"].astype(np.float64)
            ev_qtgt = npz["sat_ev_q_tgt"].astype(np.float64)
            ev_q = npz["sat_ev_q"].astype(np.float64)
            ev_dq = npz["sat_ev_dq"].astype(np.float64)
            ev_lfz = npz["sat_ev_left_fz"].astype(np.float64)
            ev_rfz = npz["sat_ev_right_fz"].astype(np.float64)
            ev_dx = npz["sat_ev_dx"].astype(np.float64)
            kp_eff = npz["kp_eff_lower"].astype(np.float64)
            kd_eff = npz["kd_eff_lower"].astype(np.float64)

            phase_counts: Dict[str, int] = {}
            seg_counts: Dict[str, int] = {}
            joint_phase: Dict[str, Dict[str, int]] = {}
            mech: Dict[str, Any] = {}

            if len(ev_env) > 0:
                l_on = ev_lfz > CONTACT_THR_N
                r_on = ev_rfz > CONTACT_THR_N
                for i in range(len(ev_env)):
                    jn = jnames[ev_j[i]]
                    side = _joint_side(jn)
                    if l_on[i] and r_on[i]:
                        ph = "double_stance"
                    elif (not l_on[i]) and (not r_on[i]):
                        ph = "flight"
                    elif side == "waist":
                        ph = "single_stance"
                    elif (side == "left" and l_on[i]) or (side == "right" and r_on[i]):
                        ph = "own_foot_single_stance"
                    else:
                        ph = "own_foot_swing"
                    phase_counts[ph] = phase_counts.get(ph, 0) + 1
                    seg = _segment_name(float(ev_dx[i]))
                    seg_counts[seg] = seg_counts.get(seg, 0) + 1
                    jp = joint_phase.setdefault(jn, {})
                    jp[ph] = jp.get(ph, 0) + 1

                q_err = ev_qtgt - ev_q
                kp_vals = kp_eff[ev_env, ev_j]
                kd_vals = kd_eff[ev_env, ev_j]
                p_term = kp_vals * q_err
                d_term = -kd_vals * ev_dq
                t_lim = tau_lim[ev_j]
                same_p = np.sign(p_term) == np.sign(ev_tau)
                same_d = np.sign(d_term) == np.sign(ev_tau)
                p_dom = np.abs(p_term) > np.abs(d_term)
                mech = {
                    "abs_q_err_median_rad": round(float(np.median(np.abs(q_err))), 4),
                    "abs_q_err_p90_rad": round(float(np.quantile(np.abs(q_err), 0.90)), 4),
                    "abs_dq_median_rad_s": round(float(np.median(np.abs(ev_dq))), 4),
                    "abs_dq_p90_rad_s": round(float(np.quantile(np.abs(ev_dq), 0.90)), 4),
                    "abs_p_term_median_nm": round(float(np.median(np.abs(p_term))), 2),
                    "abs_d_term_median_nm": round(float(np.median(np.abs(d_term))), 2),
                    "p_over_taulim_median": round(float(np.median(np.abs(p_term) / t_lim)), 4),
                    "p_same_sign_frac": round(float(same_p.mean()), 4),
                    "d_same_sign_frac": round(float(same_d.mean()), 4),
                    "p_larger_abs_frac": round(float(p_dom.mean()), 4),
                }

                # Per-top-joint mechanism breakdown
                top_j_mech: Dict[str, Any] = {}
                for j_i in np.argsort(-hits_by_j)[:5]:
                    if hits_by_j[j_i] == 0:
                        continue
                    jm = ev_j == j_i
                    if jm.any():
                        top_j_mech[jnames[j_i]] = {
                            "hits": int(hits_by_j[j_i]),
                            "share_pct": round(100.0 * int(hits_by_j[j_i]) / max(1, tot_hits), 2),
                            "phases": joint_phase.get(jnames[j_i], {}),
                            "abs_q_err_med_rad": round(float(np.median(np.abs(q_err[jm]))), 4),
                            "abs_dq_med_rad_s": round(float(np.median(np.abs(ev_dq[jm]))), 4),
                            "p_term_med_nm": round(float(np.median(np.abs(p_term[jm]))), 2),
                            "d_term_med_nm": round(float(np.median(np.abs(d_term[jm]))), 2),
                            "p_dom_frac": round(float(p_dom[jm].mean()), 4),
                        }
            else:
                top_j_mech = {}

            t_res[label] = {
                "total_hits": tot_hits,
                "hard_hits": int(hard_by_j.sum()),
                "total_samples": int(npz["sat_samples_by_env"].sum()),
                "delta_vs_baseline": tot_hits - (base_hits if base_hits is not None else tot_hits),
                "pd_reconstruct_max_err_nm": meta["pd_reconstruct_max_err_nm"],
                "ref_sat_hits": meta["ref_sat_hits"],
                "by_joint": {jnames[i]: int(hits_by_j[i]) for i in range(len(jnames)) if hits_by_j[i] > 0},
                "by_phase": phase_counts,
                "by_segment": seg_counts,
                "mechanism_overall": mech,
                "top5_joints_detail": top_j_mech,
            }
        res[terrain] = t_res
    return res


def _rfi_slope_ols(
    u_rfi: np.ndarray,
    npz: Dict[str, np.ndarray],
    clean_mask: np.ndarray,
) -> Dict[str, Any]:
    """Same-substep causal and next-substep acausal placebo OLS slope of support-knee RFI -> Fz_mom and support foot Fz."""
    foot_fz = npz["foot_fz_sub"]  # (N, S, D, 2)
    total_pz = npz["total_pz_sub"]  # (N, S, D)
    masses = npz["true_total_mass"].astype(np.float64)  # (N,)
    root_dx = npz["root_dx"]
    knee_q = npz["knee_q_sub"]
    n, s, d, _ = foot_fz.shape

    # Resolve knee indices from lower_dof_names (matches first 15 DOFs of G1 29-DOF URDF)
    lower_names = [str(x) for x in npz["lower_dof_names"].tolist()]
    lk_idx = lower_names.index("left_knee_joint")
    rk_idx = lower_names.index("right_knee_joint")
    assert (lk_idx, rk_idx) == (3, 9), (lk_idx, rk_idx, lower_names)

    fz_mom = np.zeros((n, s, d), dtype=np.float64)
    pz_flat = total_pz.reshape(n, s * d).astype(np.float64)
    dpz = np.zeros_like(pz_flat)
    dpz[:, 1:] = (pz_flat[:, 1:] - pz_flat[:, :-1]) / DT_SUB
    fz_mom = (dpz + masses[:, None] * G_ACC).reshape(n, s, d)

    # Single stance mask (exactly one foot > 20 N)
    l_on = foot_fz[:, :, :, 0] > CONTACT_THR_N
    r_on = foot_fz[:, :, :, 1] > CONTACT_THR_N
    ss_l = l_on & (~r_on)
    ss_r = r_on & (~l_on)
    cm = clean_mask[:, :, None]  # (N, S, 1)

    # u_rfi is stored as (S * D, N, 29): transpose (env, time, dof) BEFORE reshaping to (N, S, D, 29)
    assert u_rfi.shape == (s * d, n, 29), f"Expected u_rfi shape {(s * d, n, 29)}, got {u_rfi.shape}"
    u_flat = np.ascontiguousarray(u_rfi).transpose(1, 0, 2).reshape(n, s, d, 29)

    # Acausal next-substep negative control (u[t+1] must NOT predict Fz[t], even with t-1 dynamical carryover)
    u_td = u_flat.reshape(n, s * d, 29)
    u_next_td = np.zeros_like(u_td)
    u_next_td[:, :-1, :] = u_td[:, 1:, :]
    u_next = u_next_td.reshape(n, s, d, 29)

    # Exclude substep 0 (no t-1 pz) and final substep (no t+1 u_next)
    valid_l = cm & ss_l
    valid_r = cm & ss_r
    valid_l[:, 0, 0] = False
    valid_r[:, 0, 0] = False
    valid_l[:, -1, -1] = False
    valid_r[:, -1, -1] = False

    def _fit_region(dx_lo: float, dx_hi: float) -> Dict[str, Any]:
        rm = (root_dx >= dx_lo) & (root_dx < dx_hi)
        ml = valid_l & rm[:, :, None]
        mr = valid_r & rm[:, :, None]
        u_vals = np.concatenate([u_flat[:, :, :, lk_idx][ml], u_flat[:, :, :, rk_idx][mr]])
        u_nxt_vals = np.concatenate([u_next[:, :, :, lk_idx][ml], u_next[:, :, :, rk_idx][mr]])
        fz_m_vals = np.concatenate([fz_mom[ml], fz_mom[mr]])
        fz_f_vals = np.concatenate([foot_fz[:, :, :, 0][ml], foot_fz[:, :, :, 1][mr]])
        kq_vals = np.concatenate([knee_q[:, :, :, 0][ml], knee_q[:, :, :, 1][mr]])
        if len(u_vals) < 100 or float(np.var(u_vals)) < 1e-12:
            return {"n_substeps": int(len(u_vals))}

        # Drop extreme momentum outliers (> 5000 N, e.g. reset edge)
        ok = np.abs(fz_m_vals) < 5000.0
        u_v, un_v, fm_v, ff_v, kq_v = u_vals[ok], u_nxt_vals[ok], fz_m_vals[ok], fz_f_vals[ok], kq_vals[ok]
        uc = u_v - u_v.mean()
        unc = un_v - un_v.mean()
        fm_c = fm_v - fm_v.mean()
        ff_c = ff_v - ff_v.mean()
        slope_mom = float(np.dot(uc, fm_c) / np.dot(uc, uc))
        slope_foot = float(np.dot(uc, ff_c) / np.dot(uc, uc))
        slope_next_mom = float(np.dot(unc, fm_c) / np.dot(unc, unc))
        slope_next_foot = float(np.dot(unc, ff_c) / np.dot(unc, unc))
        return {
            "n_substeps": int(len(u_v)),
            "support_knee_q_mean_rad": round(float(kq_v.mean()), 4),
            "support_knee_q_median_rad": round(float(np.median(kq_v)), 4),
            "slope_u_to_fz_mom_n": round(slope_mom, 2),
            "slope_u_to_foot_fz_n": round(slope_foot, 2),
            "slope_next_u_to_fz_mom_placebo_n": round(slope_next_mom, 2),
            "slope_next_u_to_foot_fz_placebo_n": round(slope_next_foot, 2),
        }

    return {
        "all": _fit_region(-1e9, 1e9),
        "stairs_1p2_3p5": _fit_region(1.2, 3.5),
        "exit_4p5_11": _fit_region(4.5, 11.0),
    }


def analyze_harsh_and_rfi(out_dir: Path) -> Dict[str, Any]:
    with np.load(out_dir / "scheduled_rfi_draws.npz", allow_pickle=False) as rz:
        rfi_draws = rz["rfi_noise"]
    res: Dict[str, Any] = {}

    for terrain in TERRAINS:
        t_res: Dict[str, Any] = {}
        on_data = {lb: _load(out_dir / f"harsh_{terrain}_{lb}_on") for lb in LABELS}
        off_data = {lb: _load(out_dir / f"harsh_{terrain}_{lb}_off") for lb in LABELS}
        base_on_m, base_on_z = on_data["baseline"]
        base_off_m, base_off_z = off_data["baseline"]

        base_on_cm = _build_clean_mask(base_on_z)
        base_off_cm = _build_clean_mask(base_off_z)

        for label in LABELS:
            on_m, on_z = on_data[label]
            off_m, off_z = off_data[label]
            on_cm = _build_clean_mask(on_z)
            off_cm = _build_clean_mask(off_z)

            # Pairwise episode P95 worse count vs baseline
            ep_worse_on = sum(
                1 for a, b in zip(on_m["episode_summaries"], base_on_m["episode_summaries"])
                if a["foot_p95_n"] > b["foot_p95_n"]
            )
            ep_worse_off = sum(
                1 for a, b in zip(off_m["episode_summaries"], base_off_m["episode_summaries"])
                if a["foot_p95_n"] > b["foot_p95_n"]
            )

            # Common-alive terrain segment P95 (cand vs baseline simultaneously alive & in same dx band)
            seg_cmp: Dict[str, Any] = {}
            for seg_name, lo, hi in (("stairs_1p2_3p5", 1.2, 3.5), ("trans_3p5_4p5", 3.5, 4.5), ("exit_4p5_11", 4.5, 11.0)):
                row: Dict[str, Any] = {}
                for mode_name, cz, ccm, bz, bcm in (
                    ("rfi_on", on_z, on_cm, base_on_z, base_on_cm),
                    ("rfi_off", off_z, off_cm, base_off_z, base_off_cm),
                ):
                    m_both = ccm & bcm & (cz["root_dx"] >= lo) & (cz["root_dx"] < hi) & (bz["root_dx"] >= lo) & (bz["root_dx"] < hi)
                    c_vals = cz["foot_fnorm_sub"][m_both].reshape(-1)
                    b_vals = bz["foot_fnorm_sub"][m_both].reshape(-1)
                    if len(c_vals) >= 100:
                        cp95 = float(np.quantile(c_vals, 0.95))
                        bp95 = float(np.quantile(b_vals, 0.95))
                        row[mode_name] = {
                            "ticks": int(m_both.sum()),
                            "cand_p95_n": round(cp95, 2),
                            "base_p95_n": round(bp95, 2),
                            "delta_n": round(cp95 - bp95, 2),
                        }
                    else:
                        row[mode_name] = {"ticks": int(m_both.sum())}
                seg_cmp[seg_name] = row

            # Contact & impact phase breakdown (RFI=ON and RFI=OFF, on own clean_mask)
            phase_out: Dict[str, Any] = {}
            for mode_name, z, cm in (("rfi_on", on_z, on_cm), ("rfi_off", off_z, off_cm)):
                fn = z["foot_fnorm_sub"]
                fz = z["foot_fz_sub"]
                imp = _compute_impact_flags(fz)
                l_c = fz[:, :, :, 0] > CONTACT_THR_N
                r_c = fz[:, :, :, 1] > CONTACT_THR_N
                ds = l_c & r_c
                ss_l = l_c & (~r_c)
                ss_r = r_c & (~l_c)
                cm3 = cm[:, :, None]

                # Per-foot labels
                ph_masks = {
                    "double_stance": cm3[:, :, :, None] & ds[:, :, :, None] & np.ones_like(fn, dtype=bool),
                    "single_stance_impact_30ms": cm3[:, :, :, None] & (
                        np.stack([ss_l & imp[:, :, :, 0], ss_r & imp[:, :, :, 1]], axis=-1)
                    ),
                    "single_stance_mid": cm3[:, :, :, None] & (
                        np.stack([ss_l & (~imp[:, :, :, 0]), ss_r & (~imp[:, :, :, 1])], axis=-1)
                    ),
                    "swing_or_flight": cm3[:, :, :, None] & (fz <= CONTACT_THR_N),
                }
                tot_foot_sub = int(cm.sum() * fn.shape[2] * 2)
                gt435_tot = int((fn[cm3[:, :, :, None] & np.ones_like(fn, dtype=bool)] > 435.0).sum())
                ph_stats: Dict[str, Any] = {}
                for pk, pm in ph_masks.items():
                    vals = fn[pm]
                    if len(vals) > 0:
                        ph_stats[pk] = {
                            "substep_share_pct": round(100.0 * len(vals) / max(1, tot_foot_sub), 2),
                            "gt435_share_pct": round(100.0 * int((vals > 435.0).sum()) / max(1, gt435_tot), 2),
                            "p95_n": round(float(np.quantile(vals, 0.95)), 2),
                            "mean_n": round(float(vals.mean()), 2),
                        }
                phase_out[mode_name] = ph_stats

            # Support knee angle & RFI slope (ON vs OFF check)
            rfi_on_slope = _rfi_slope_ols(rfi_draws, on_z, on_cm)
            rfi_off_slope = _rfi_slope_ols(rfi_draws, off_z, off_cm)

            t_res[label] = {
                "f_sub_p95_on_n": round(on_m["diag_f_sub_p95_exact_n"], 2),
                "f_sub_p95_off_n": round(off_m["diag_f_sub_p95_exact_n"], 2),
                "delta_on_vs_base_n": round(on_m["diag_f_sub_p95_exact_n"] - base_on_m["diag_f_sub_p95_exact_n"], 2),
                "delta_off_vs_base_n": round(off_m["diag_f_sub_p95_exact_n"] - base_off_m["diag_f_sub_p95_exact_n"], 2),
                "delta_off_minus_on_n": round(off_m["diag_f_sub_p95_exact_n"] - on_m["diag_f_sub_p95_exact_n"], 2),
                "ep_worse_vs_base_on": ep_worse_on,
                "ep_worse_vs_base_off": ep_worse_off,
                "matched_progress_segments": seg_cmp,
                "contact_phases": phase_out,
                "rfi_response_on": rfi_on_slope,
                "rfi_response_off_sanity": rfi_off_slope,
            }
        res[terrain] = t_res
    return res


def _env_motion_stats(npz: Dict[str, np.ndarray], eid: int) -> Dict[str, Any]:
    valid_steps = np.flatnonzero(npz["alive_pre"][eid].astype(bool))
    n_live = int(len(valid_steps))
    if n_live == 0:
        return {
            "live_ticks": 0,
            "live_duration_s": 0.0,
            "dx_1s_m": None,
            "dx_5s_m": None,
            "dx_final_m": None,
            "t_cross_0p3m_s": None,
            "t_cross_0p5m_s": None,
            "t_cross_1p0m_s": None,
            "ds_frac_first5s": None,
            "ds_frac_all": None,
            "max_consec_ds_first5s_s": None,
            "max_consec_ss_first5s_s": None,
            "max_consec_ds_all_s": None,
            "max_consec_ss_all_s": None,
        }

    dx_live = npz["root_dx"][eid, valid_steps]
    fz_live = npz["foot_fz_sub"][eid, valid_steps]  # (L, D, 2)
    l_on = fz_live[:, :, 0] > CONTACT_THR_N
    r_on = fz_live[:, :, 1] > CONTACT_THR_N
    ds_flat = (l_on & r_on).reshape(-1)
    ss_flat = (l_on ^ r_on).reshape(-1)

    def _first_time(thr: float):
        idx = np.flatnonzero(dx_live >= thr)
        return round(float((valid_steps[int(idx[0])] + 1) * DT_CTRL), 3) if idx.size > 0 else None

    def _max_run(arr: np.ndarray) -> float:
        best = cur = 0
        for v in arr:
            if v:
                cur += 1
                if cur > best:
                    best = cur
            else:
                cur = 0
        return round(best * DT_SUB, 3)

    first5 = min(250 * fz_live.shape[1], len(ds_flat))
    return {
        "live_ticks": n_live,
        "live_duration_s": round(n_live * DT_CTRL, 3),
        "dx_1s_m": round(float(dx_live[49]), 4) if n_live > 49 else round(float(dx_live[-1]), 4),
        "dx_5s_m": round(float(dx_live[249]), 4) if n_live > 249 else round(float(dx_live[-1]), 4),
        "dx_final_m": round(float(dx_live[-1]), 4),
        "t_cross_0p3m_s": _first_time(0.30),
        "t_cross_0p5m_s": _first_time(0.50),
        "t_cross_1p0m_s": _first_time(1.00),
        "ds_frac_first5s": round(float(ds_flat[:first5].mean()), 4),
        "ds_frac_all": round(float(ds_flat.mean()), 4),
        "max_consec_ds_first5s_s": _max_run(ds_flat[:first5]),
        "max_consec_ss_first5s_s": _max_run(ss_flat[:first5]),
        "max_consec_ds_all_s": _max_run(ds_flat),
        "max_consec_ss_all_s": _max_run(ss_flat),
    }


def analyze_delay_counterfactual(out_dir: Path) -> Dict[str, Any]:
    res: Dict[str, Any] = {"models": {}, "vx0p4_realized_dr_params": []}

    # Realized DR params table from r3e_100 harsh stairs_down (identical across models)
    ref_m, ref_z = _load(out_dir / "harsh_stairs_down_r3e_100_on")
    vx04_ids = [i for i in range(len(ref_z["vx_cmd"])) if abs(float(ref_z["vx_cmd"][i]) - 0.4) < 1e-4]
    for eid in vx04_ids:
        kp_leg = ref_z["kp_scale"][eid, :12]
        kd_leg = ref_z["kd_scale"][eid, :12]
        push_steps = np.flatnonzero(ref_z["push_applied"][eid])
        res["vx0p4_realized_dr_params"].append({
            "env": int(eid),
            "level": int(ref_z["levels"][eid]),
            "col": int(ref_z["cols"][eid]),
            "delay_ms": int(ref_z["delay_500hz_ticks_pre"][eid] * 2),
            "pelvis_mass_kg": round(float(ref_z["pelvis_mass"][eid]), 4),
            "true_total_mass_kg": round(float(ref_z["true_total_mass"][eid]), 4),
            "leg_kp_mean": round(float(kp_leg.mean()), 4),
            "leg_kp_min": round(float(kp_leg.min()), 4),
            "leg_kp_max": round(float(kp_leg.max()), 4),
            "leg_kd_mean": round(float(kd_leg.mean()), 4),
            "leg_kd_min": round(float(kd_leg.min()), 4),
            "leg_kd_max": round(float(kd_leg.max()), 4),
            "first_push_time_s": round(float((push_steps[0] + 1) * DT_CTRL), 3) if push_steps.size > 0 else None,
        })

    for label in DELAY_LABELS:
        m40, z40 = _load(out_dir / f"harsh_stairs_down_{label}_on")
        m30, z30 = _load(out_dir / f"harsh_stairs_down_{label}_delay30_5_7")
        other_ids = [i for i in range(24) if i not in (5, 7)]
        other_max_dx_diff = float(np.max(np.abs(z30["root_dx"][other_ids] - z40["root_dx"][other_ids])))
        other_pass_diff = sum(
            1 for i in other_ids if m30["episode_summaries"][i]["passed"] != m40["episode_summaries"][i]["passed"]
        )
        envs_cmp: Dict[str, Any] = {}
        for eid in (5, 7):
            s40 = _env_motion_stats(z40, eid)
            s30 = _env_motion_stats(z30, eid)
            e40 = m40["episode_summaries"][eid]
            e30 = m30["episode_summaries"][eid]
            envs_cmp[str(eid)] = {
                "delay_40ms": {**e40, **s40, "fifo_check": m40.get("delay_fifo_check", {}).get(str(eid))},
                "delay_30ms": {**e30, **s30, "fifo_check": m30.get("delay_fifo_check", {}).get(str(eid))},
            }
        res["models"][label] = {
            "audit_diff_keys": m30["audit_diff_keys"],
            "other_22_max_dx_diff_m": round(other_max_dx_diff, 6),
            "other_22_pass_diff_count": int(other_pass_diff),
            "envs": envs_cmp,
        }
    return res


def analyze_audit(out_dir: Path) -> Dict[str, Any]:
    rows = []
    for terrain in TERRAINS:
        for label in LABELS:
            m, _ = _load(out_dir / f"clean_{terrain}_{label}")
            rows.append({
                "run": f"clean_{terrain}_{label}",
                "ckpt_sha256": m["ckpt_sha256"][:16],
                "audit_diff_keys": m["audit_diff_keys"],
                "pass": f"{m['diag_passed']}/{m['ref_passed']}",
                "sat": f"{m['diag_sat_hits']}/{m['ref_sat_hits']}",
                "p95_diff_n": round(m["diag_f_sub_p95_exact_n"] - m["ref_f_sub_p95_exact_n"], 4),
                "pd_err_nm": round(m["pd_reconstruct_max_err_nm"], 6),
                "applied_rfi": m["rfi_audit_summary"]["applied_substeps"],
            })
            for mode in ("on", "off"):
                mh, _ = _load(out_dir / f"harsh_{terrain}_{label}_{mode}")
                rows.append({
                    "run": f"harsh_{terrain}_{label}_{mode}",
                    "ckpt_sha256": mh["ckpt_sha256"][:16],
                    "audit_diff_keys": mh["audit_diff_keys"],
                    "pass": f"{mh['diag_passed']}/{mh['ref_passed']}",
                    "sat": f"{mh['diag_sat_hits']}/{mh['ref_sat_hits']}",
                    "p95_diff_n": round(mh["diag_f_sub_p95_exact_n"] - mh["ref_f_sub_p95_exact_n"], 4),
                    "pd_err_nm": round(mh["pd_reconstruct_max_err_nm"], 6),
                    "applied_rfi": mh["rfi_audit_summary"]["applied_substeps"],
                })
    for label in DELAY_LABELS:
        md, _ = _load(out_dir / f"harsh_stairs_down_{label}_delay30_5_7")
        rows.append({
            "run": f"harsh_stairs_down_{label}_delay30_5_7",
            "ckpt_sha256": md["ckpt_sha256"][:16],
            "audit_diff_keys": md["audit_diff_keys"],
            "pass": f"{md['diag_passed']}/{md['ref_passed']}",
            "sat": f"{md['diag_sat_hits']}/{md['ref_sat_hits']}",
            "p95_diff_n": round(md["diag_f_sub_p95_exact_n"] - md["ref_f_sub_p95_exact_n"], 4),
            "pd_err_nm": round(md["pd_reconstruct_max_err_nm"], 6),
            "applied_rfi": md["rfi_audit_summary"]["applied_substeps"],
        })
    return {"total_runs": len(rows), "runs": rows}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out-dir", type=Path, required=True)
    args = ap.parse_args()
    out_dir = args.out_dir

    summary = {
        "audit": analyze_audit(out_dir),
        "exp1_clean_saturation": analyze_clean_saturation(out_dir),
        "exp1_2_harsh_and_rfi": analyze_harsh_and_rfi(out_dir),
        "exp3_delay_counterfactual": analyze_delay_counterfactual(out_dir),
    }
    out_path = out_dir / "summary_run3f_diag.json"
    out_path.write_text(json.dumps(summary, indent=2) + "\n")
    print(f"WROTE {out_path} ({summary['audit']['total_runs']} runs)")


if __name__ == "__main__":
    main()
