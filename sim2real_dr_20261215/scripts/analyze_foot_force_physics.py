"""CPU first-principles impulse-closure & Harsh P95 decomposition analyzer."""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, List, Optional

import numpy as np

DT_SUB = 0.002
G = 9.81
DIAG_DIR = Path("/data/g1_stairs_work/sim2real_dr_20261215/evals/diag_foot_force_20261217")
RUN3A_TRACES = Path("/data/g1_stairs_work/sim2real_dr_20261215/evals/gate1_v2_1_run3a_traces")
REPORT_PATH = DIAG_DIR / "physics_root_cause_report.json"


def load_dataset(terrain: str, tag: str, base_dir: Path = DIAG_DIR, prefix: str = "harsh"):
    npz_p = base_dir / f"{prefix}_{terrain}_{tag}.npz"
    meta_p = base_dir / f"{prefix}_{terrain}_{tag}.json"
    if not npz_p.is_file() or not meta_p.is_file():
        return None, None
    return np.load(npz_p), json.loads(meta_p.read_text())


def _contiguous_clean_runs(clean_mask_1d: np.ndarray) -> List[tuple]:
    runs = []
    start = None
    for i, val in enumerate(clean_mask_1d):
        if val and start is None:
            start = i
        elif (not val) and start is not None:
            runs.append((start, i - 1))
            start = None
    if start is not None:
        runs.append((start, len(clean_mask_1d) - 1))
    return runs


def compute_impulse_closure(d: Any, meta: Dict[str, Any]) -> Dict[str, Any]:
    n, steps, decim, _ = d["all_body_contact_xyz"].shape
    total_p = d["total_p_xyz"]
    init_p = d["init_p_xyz"]
    f_all = d["all_body_contact_xyz"]
    f_foot = d["foot_contact_xyz"]
    f_nf = d["non_foot_contact_xyz"]
    m_tot = d["true_total_mass"]
    alive_pre = d["alive_pre"]
    alive_post = d["alive_post"]
    reset_occ = d["reset_occurred"]
    push_app = d["push_applied"]

    clean_step = alive_pre & alive_post & (~reset_occ) & (~push_app)

    lhs_all_z_sum = 0.0
    lhs_foot_z_sum = 0.0
    lhs_nf_z_sum = 0.0
    rhs_z_sum = 0.0
    lhs_all_x_sum = 0.0
    rhs_x_sum = 0.0
    total_substeps = 0

    win_stats = {w: [] for w in (10, 50, 500)}
    per_env_closure = []
    resets_summary = []

    for e in range(n):
        bad_steps = np.flatnonzero(~alive_post[e])
        if bad_steps.size > 0:
            s0 = int(bad_steps[0])
            resets_summary.append({
                "env": e,
                "step": s0,
                "time_s": round((s0 + 1) * 0.02, 3),
                "reset_occurred": bool(reset_occ[e, s0]),
                "root_h": round(float(d["root_h"][e, s0]), 4),
                "root_dx": round(float(d["root_dx"][e, s0]), 4),
            })
        mass_e = float(m_tot[e])
        mg_e = mass_e * G
        runs = _contiguous_clean_runs(clean_step[e])
        e_lhs_all_z = e_lhs_foot_z = e_lhs_nf_z = e_rhs_z = 0.0
        e_substeps = 0

        for t0, t1 in runs:
            if t0 == 0:
                p_prev0 = init_p[e]
                f_all_seg = f_all[e, t0 : t1 + 1].reshape(-1, 3)
                f_foot_seg = f_foot[e, t0 : t1 + 1].sum(axis=2).reshape(-1, 3)
                f_nf_seg = f_nf[e, t0 : t1 + 1].reshape(-1, 3)
                p_seg = total_p[e, t0 : t1 + 1].reshape(-1, 3)
            elif alive_post[e, t0 - 1] and (not reset_occ[e, t0 - 1]) and (not push_app[e, t0 - 1]):
                p_prev0 = total_p[e, t0 - 1, decim - 1]
                f_all_seg = f_all[e, t0 : t1 + 1].reshape(-1, 3)
                f_foot_seg = f_foot[e, t0 : t1 + 1].sum(axis=2).reshape(-1, 3)
                f_nf_seg = f_nf[e, t0 : t1 + 1].reshape(-1, 3)
                p_seg = total_p[e, t0 : t1 + 1].reshape(-1, 3)
            else:
                p_prev0 = total_p[e, t0, 0]
                f_all_seg = f_all[e, t0 : t1 + 1].reshape(-1, 3)[1:]
                f_foot_seg = f_foot[e, t0 : t1 + 1].sum(axis=2).reshape(-1, 3)[1:]
                f_nf_seg = f_nf[e, t0 : t1 + 1].reshape(-1, 3)[1:]
                p_seg = total_p[e, t0 : t1 + 1].reshape(-1, 3)[1:]

            m_len = int(len(p_seg))
            if m_len < 10:
                continue

            dur = m_len * DT_SUB
            l_all_z = float(np.sum(f_all_seg[:, 2]) * DT_SUB)
            l_foot_z = float(np.sum(f_foot_seg[:, 2]) * DT_SUB)
            l_nf_z = float(np.sum(f_nf_seg[:, 2]) * DT_SUB)
            r_z = float((p_seg[-1, 2] - p_prev0[2]) + mg_e * dur)
            l_all_x = float(np.sum(f_all_seg[:, 0]) * DT_SUB)
            r_x = float(p_seg[-1, 0] - p_prev0[0])

            lhs_all_z_sum += l_all_z
            lhs_foot_z_sum += l_foot_z
            lhs_nf_z_sum += l_nf_z
            rhs_z_sum += r_z
            lhs_all_x_sum += l_all_x
            rhs_x_sum += r_x
            total_substeps += m_len

            e_lhs_all_z += l_all_z
            e_lhs_foot_z += l_foot_z
            e_lhs_nf_z += l_nf_z
            e_rhs_z += r_z
            e_substeps += m_len

            p_with_0 = np.vstack([p_prev0[None, :], p_seg])
            for w in (10, 50, 500):
                for s in range(0, m_len - w + 1, w):
                    lz = float(np.sum(f_all_seg[s : s + w, 2]) * DT_SUB)
                    rz = float((p_with_0[s + w, 2] - p_with_0[s, 2]) + mg_e * (w * DT_SUB))
                    if abs(rz) > 1e-3:
                        win_stats[w].append(lz / rz)

        per_env_closure.append({
            "env": e,
            "clean_substeps": e_substeps,
            "closure_all_z": float(e_lhs_all_z / e_rhs_z) if e_rhs_z > 0 else None,
            "closure_foot_z": float(e_lhs_foot_z / e_rhs_z) if e_rhs_z > 0 else None,
            "nonfoot_share_z": float(e_lhs_nf_z / e_rhs_z) if e_rhs_z > 0 else None,
        })

    win_summary = {}
    for w, ratios in win_stats.items():
        if ratios:
            arr = np.asarray(ratios, dtype=np.float64)
            win_summary[f"{w*2}ms"] = {
                "num_windows": int(len(arr)),
                "mean": float(arr.mean()),
                "p05": float(np.quantile(arr, 0.05)),
                "p50": float(np.quantile(arr, 0.50)),
                "p95": float(np.quantile(arr, 0.95)),
                "frac_lt_0p90": float(np.mean(arr < 0.90)),
                "frac_lt_0p50": float(np.mean(arr < 0.50)),
                "frac_gt_1p10": float(np.mean(arr > 1.10)),
            }

    return {
        "ext_force_abs_max": float(meta["ext_force_abs_max"]),
        "alive_end_count": int(alive_post[:, -1].sum()),
        "early_terminations": resets_summary,
        "clean_substeps_total": int(total_substeps),
        "lhs_all_z_Ns": lhs_all_z_sum,
        "lhs_foot_z_Ns": lhs_foot_z_sum,
        "lhs_nonfoot_z_Ns": lhs_nf_z_sum,
        "rhs_z_Ns": rhs_z_sum,
        "closure_all_z": float(lhs_all_z_sum / max(rhs_z_sum, 1e-9)),
        "missing_impulse_frac_z": float(1.0 - lhs_all_z_sum / max(rhs_z_sum, 1e-9)),
        "closure_foot_z": float(lhs_foot_z_sum / max(rhs_z_sum, 1e-9)),
        "nonfoot_share_z": float(lhs_nf_z_sum / max(rhs_z_sum, 1e-9)),
        "lhs_all_x_Ns": lhs_all_x_sum,
        "rhs_x_Ns": rhs_x_sum,
        "closure_all_x": float(lhs_all_x_sum / rhs_x_sum) if abs(rhs_x_sum) > 1e-6 else None,
        "window_closure_z": win_summary,
        "per_env_min_closure_all_z": min(x["closure_all_z"] for x in per_env_closure if x["closure_all_z"] is not None),
        "per_env_max_closure_all_z": max(x["closure_all_z"] for x in per_env_closure if x["closure_all_z"] is not None),
        "non_foot_mean_fz_by_body_n": {
            k: round(v, 4) for k, v in meta["non_foot_mean_fz_by_body_n"].items()
            if abs(v) >= 0.05 or meta["non_foot_mean_norm_by_body_n"][k] >= 0.1
        },
        "non_foot_mean_norm_by_body_n": {
            k: round(v, 4) for k, v in meta["non_foot_mean_norm_by_body_n"].items()
            if v >= 0.1
        },
    }


def _vector_quantiles(arr: np.ndarray) -> Dict[str, float]:
    return {
        "mean": float(np.mean(arr)),
        "p50": float(np.quantile(arr, 0.50)),
        "p75": float(np.quantile(arr, 0.75)),
        "p85": float(np.quantile(arr, 0.85)),
        "p90": float(np.quantile(arr, 0.90)),
        "p95": float(np.quantile(arr, 0.95)),
        "p99": float(np.quantile(arr, 0.99)),
    }


def compute_phase_decomposition(d: Any, step_mask: np.ndarray, tag: str) -> Dict[str, Any]:
    n, steps, decim, _, _ = d["foot_contact_xyz"].shape
    f_foot = d["foot_contact_xyz"]
    f_norm = np.linalg.norm(f_foot, axis=-1)
    fz = f_foot[..., 2]
    fxy = np.hypot(f_foot[..., 0], f_foot[..., 1])
    m_tot = d["true_total_mass"]
    vx_cmd = d["vx_cmd"]
    delay_ms = d["delay_ms"]

    fn_list, fz_list, fxy_list, fn4_list, fn20_list = [], [], [], [], []
    mg_list = []
    steady_std_list, steady_ptp_list, steady_df_list = [], [], []
    air_n = sgl_n = dbl_n = tot_sub_n = 0
    sgl_vals, dbl_vals = [], []
    impact20_vals, impact50_vals, mid_vals = [], [], []
    flicker_hits = in_c_total = 0

    by_vx = {0.4: [], 0.5: [], 0.55: []}
    by_delay = {30: [], 40: []}

    for e in range(n):
        valid_steps = np.flatnonzero(step_mask[e])
        if valid_steps.size == 0:
            continue
        runs = _contiguous_clean_runs(step_mask[e])
        fn_e = f_norm[e, valid_steps].reshape(-1, 2)
        fz_e = fz[e, valid_steps].reshape(-1, 2)
        fxy_e = fxy[e, valid_steps].reshape(-1, 2)
        # 4ms non-overlapping 2-substep average (5 pairs per 10-substep tick) and 20ms 10-substep average
        fn4_e = f_norm[e, valid_steps].reshape(-1, 5, 2, 2).mean(axis=2).reshape(-1)
        fn20_e = f_norm[e, valid_steps].mean(axis=1).reshape(-1)

        fn_list.append(fn_e.reshape(-1))
        fn4_list.append(fn4_e)
        fn20_list.append(fn20_e)
        fz_list.append(fz_e.reshape(-1))
        fxy_list.append(fxy_e.reshape(-1))
        mg_list.extend([float(m_tot[e] * G)] * fn_e.size)

        by_vx[round(float(vx_cmd[e]), 2)].append(fn_e.reshape(-1))
        by_delay[int(delay_ms[e])].append(fn_e.reshape(-1))

        # Steady within-20ms jitter
        m_fn = f_norm[e, valid_steps]  # (K, 10, 2)
        st_mask = (m_fn > 50.0).all(axis=1)  # (K, 2)
        s_fn = m_fn.transpose(0, 2, 1)[st_mask]  # (M, 10)
        if s_fn.shape[0] > 0:
            steady_std_list.append(s_fn.std(axis=1))
            steady_ptp_list.append(s_fn.max(axis=1) - s_fn.min(axis=1))
            steady_df_list.append(np.abs(np.diff(s_fn, axis=1)).reshape(-1))

        in_c = fn_e > 5.0
        n_c = in_c.sum(axis=1)
        tot_sub_n += int(len(n_c))
        air_n += int((n_c == 0).sum())
        sgl_n += int((n_c == 1).sum())
        dbl_n += int((n_c == 2).sum())
        if (n_c == 1).any():
            sgl_vals.append(fn_e[n_c == 1].reshape(-1))
        if (n_c == 2).any():
            dbl_vals.append(fn_e[n_c == 2].reshape(-1))

        for t0, t1 in runs:
            fn_r = f_norm[e, t0 : t1 + 1].reshape(-1, 2)
            for fi in range(2):
                sig = fn_r[:, fi]
                c = sig > 5.0
                in_c_total += int(c.sum())
                if len(sig) >= 3:
                    flicker_hits += int(((sig[:-2] > 100.0) & (sig[1:-1] < 5.0) & (sig[2:] > 100.0)).sum())
                age = 0
                for k in range(len(sig)):
                    if c[k]:
                        age += 1
                        if age <= 10:
                            impact20_vals.append(float(sig[k]))
                        if age <= 25:
                            impact50_vals.append(float(sig[k]))
                        else:
                            mid_vals.append(float(sig[k]))
                    else:
                        age = 0

    fn_all = np.concatenate(fn_list)
    fn4_all = np.concatenate(fn4_list)
    fn20_all = np.concatenate(fn20_list)
    fz_all = np.concatenate(fz_list)
    fxy_all = np.concatenate(fxy_list)
    mg_all = np.asarray(mg_list, dtype=np.float64)
    in_c_fn = fn_all[fn_all > 5.0]
    in_c_fz = fz_all[fn_all > 5.0]
    in_c_fxy = fxy_all[fn_all > 5.0]
    sgl_in_c = np.concatenate(sgl_vals)
    sgl_in_c = sgl_in_c[sgl_in_c > 5.0]
    dbl_arr = np.concatenate(dbl_vals) if dbl_vals else np.array([], dtype=np.float32)

    st_std = np.concatenate(steady_std_list) if steady_std_list else np.array([0.0])
    st_ptp = np.concatenate(steady_ptp_list) if steady_ptp_list else np.array([0.0])
    st_df = np.concatenate(steady_df_list) if steady_df_list else np.array([0.0])

    return {
        "window_tag": tag,
        "num_foot_substep_samples": int(fn_all.size),
        "fnorm": _vector_quantiles(fn_all),
        "fnorm_4ms_p95": float(np.quantile(fn4_all, 0.95)),
        "fnorm_20ms_p95": float(np.quantile(fn20_all, 0.95)),
        "within_20ms_steady_jitter": {
            "num_steady_foot_ticks": int(st_std.size),
            "std_med_n": float(np.median(st_std)),
            "std_p95_n": float(np.quantile(st_std, 0.95)),
            "ptp_med_n": float(np.median(st_ptp)),
            "ptp_p95_n": float(np.quantile(st_ptp, 0.95)),
            "abs_dF_2ms_med_n": float(np.median(st_df)),
            "abs_dF_2ms_p95_n": float(np.quantile(st_df, 0.95)),
        },
        "root_h_med_m": float(np.median(d["root_h"][step_mask])),
        "fz": _vector_quantiles(fz_all),
        "fxy_horizontal": _vector_quantiles(fxy_all),
        "mean_fnorm_over_half_mg": float(np.mean(fn_all) / (0.5 * np.mean(mg_all))),
        "mean_fz_over_half_mg": float(np.mean(fz_all) / (0.5 * np.mean(mg_all))),
        "mean_fxy_over_half_mg": float(np.mean(fxy_all) / (0.5 * np.mean(mg_all))),
        "duty_cycle": {
            "airborne_frac": float(air_n / max(1, tot_sub_n)),
            "single_stance_frac": float(sgl_n / max(1, tot_sub_n)),
            "double_stance_frac": float(dbl_n / max(1, tot_sub_n)),
            "in_contact_foot_frac_gt5N": float(in_c_fn.size / max(1, fn_all.size)),
            "mid_stance_zero_flicker_per_10k_contact": float(10000.0 * flicker_hits / max(1, in_c_total)),
        },
        "in_contact_fnorm": _vector_quantiles(in_c_fn),
        "in_contact_fz": _vector_quantiles(in_c_fz),
        "in_contact_fxy": _vector_quantiles(in_c_fxy),
        "single_stance_active_foot_fnorm": _vector_quantiles(sgl_in_c),
        "double_stance_per_foot_fnorm": _vector_quantiles(dbl_arr) if dbl_arr.size else None,
        "impact_0_20ms_fnorm": _vector_quantiles(np.asarray(impact20_vals)) if impact20_vals else None,
        "impact_0_50ms_fnorm": _vector_quantiles(np.asarray(impact50_vals)) if impact50_vals else None,
        "mid_stance_gt50ms_fnorm": _vector_quantiles(np.asarray(mid_vals)) if mid_vals else None,
        "by_vx_fnorm_p95": {str(k): round(float(np.quantile(np.concatenate(v), 0.95)), 3) for k, v in by_vx.items() if v},
        "by_delay_fnorm_p95": {str(k): round(float(np.quantile(np.concatenate(v), 0.95)), 3) for k, v in by_delay.items() if v},
    }


def summarize_trace(tf: Path, focus_time_s: Optional[float] = None) -> Dict[str, Any]:
    td = json.loads(tf.read_text())
    st = td["steps"]
    s = td["summary"]
    pushes = td.get("pushes", [])
    hk = [r["hip_knee_dq_max_substep"] for r in st]
    ank = [r["ankle_dq_max_substep"] for r in st]
    mh = max(range(len(st)), key=lambda i: hk[i])
    ma = max(range(len(st)), key=lambda i: ank[i])
    if focus_time_s is not None:
        window_rows = [r for r in st if abs(r["time_s"] - focus_time_s) <= 0.35]
    else:
        window_rows = st[-20:]
    return {
        "file": tf.name,
        "summary": s,
        "num_steps_logged": len(st),
        "end_step": st[-1]["step"] if st else None,
        "end_time_s": st[-1]["time_s"] if st else None,
        "peak_hk": {"val": hk[mh], "step": st[mh]["step"], "time_s": st[mh]["time_s"], "knee_L": st[mh]["knee_L_dq_max_substep"], "knee_R": st[mh]["knee_R_dq_max_substep"]},
        "peak_ank": {"val": ank[ma], "step": st[ma]["step"], "time_s": st[ma]["time_s"]},
        "pushes": pushes,
        "window_around_focus": [
            {
                "step": r["step"],
                "t": r["time_s"],
                "dx": r["dx"],
                "dy": r["dy"],
                "yaw": r["yaw_rad"],
                "bh": r["base_h"],
                "vx": r["vx"],
                "wz": r["wz"],
                "hk": r["hip_knee_dq_max_substep"],
                "kL": r["knee_L_dq_max_substep"],
                "kR": r["knee_R_dq_max_substep"],
                "ank": r["ankle_dq_max_substep"],
                "tau": r["tau_sat_hits_in_step"],
                "fzL": r["foot_fz_L_substep_max"],
                "fzR": r["foot_fz_R_substep_max"],
            }
            for r in window_rows
        ],
    }


def main() -> None:
    report: Dict[str, Any] = {"terrains": {}, "traces": {}}
    for terrain in ("stairs_down", "stairs_up"):
        db, mb = load_dataset(terrain, "baseline")
        dc, mc = load_dataset(terrain, "ctrl320_100")
        if db is None or dc is None:
            print(f"SKIP {terrain}: dataset not present yet")
            continue

        cl_b = compute_impulse_closure(db, mb)
        cl_c = compute_impulse_closure(dc, mc)

        alive_b = db["alive_pre"]
        alive_c = dc["alive_pre"]
        matched_alive = alive_b & alive_c
        matched_clean = (
            matched_alive
            & db["alive_post"] & dc["alive_post"]
            & (~db["reset_occurred"]) & (~dc["reset_occurred"])
            & (~db["push_applied"]) & (~dc["push_applied"])
        )

        decomp = {
            "baseline_full_live": compute_phase_decomposition(db, alive_b, "full_live"),
            "ctrl320_full_live": compute_phase_decomposition(dc, alive_c, "full_live"),
            "baseline_matched_alive": compute_phase_decomposition(db, matched_alive, "matched_alive"),
            "ctrl320_matched_alive": compute_phase_decomposition(dc, matched_alive, "matched_alive"),
            "baseline_matched_clean": compute_phase_decomposition(db, matched_clean, "matched_clean"),
            "ctrl320_matched_clean": compute_phase_decomposition(dc, matched_clean, "matched_clean"),
        }

        report["terrains"][terrain] = {
            "impulse_closure": {"baseline": cl_b, "ctrl320_100": cl_c},
            "p95_decomposition": decomp,
        }

        print(f"\n==================== {terrain.upper()} ====================")
        for lbl, cl in (("baseline", cl_b), ("ctrl320_100", cl_c)):
            print(
                f"CLOSURE {lbl:11s}: alive_end={cl['alive_end_count']}/24 resets={cl['early_terminations']} | "
                f"all_z={cl['closure_all_z']:.5f} (missing={cl['missing_impulse_frac_z']:.5f}) "
                f"foot_z={cl['closure_foot_z']:.5f} nonfoot={cl['nonfoot_share_z']:.5f} "
                f"env=[{cl['per_env_min_closure_all_z']:.4f},{cl['per_env_max_closure_all_z']:.4f}]"
            )
            print("  non_foot_bodies:", cl["non_foot_mean_norm_by_body_n"])

        for wtag in ("full_live", "matched_alive", "matched_clean"):
            pb = decomp[f"baseline_{wtag}"]
            pc = decomp[f"ctrl320_{wtag}"]
            print(
                f"DECOMP [{wtag:13s}] "
                f"2ms={pb['fnorm']['p95']:.2f}->{pc['fnorm']['p95']:.2f} ({pc['fnorm']['p95']-pb['fnorm']['p95']:+.2f}) | "
                f"4ms={pb['fnorm_4ms_p95']:.2f}->{pc['fnorm_4ms_p95']:.2f} ({pc['fnorm_4ms_p95']-pb['fnorm_4ms_p95']:+.2f}) | "
                f"20ms={pb['fnorm_20ms_p95']:.2f}->{pc['fnorm_20ms_p95']:.2f} ({pc['fnorm_20ms_p95']-pb['fnorm_20ms_p95']:+.2f}) | "
                f"jitter_std={pb['within_20ms_steady_jitter']['std_med_n']:.1f}->{pc['within_20ms_steady_jitter']['std_med_n']:.1f}"
            )

    trace_specs = [
        (RUN3A_TRACES / "stairs_down_r3a_ctrl320_100_harsh_seed20261215_ep5.json", "ctrl_down_ep5", 14.70),
        (RUN3A_TRACES / "stairs_down_r3a_tail415_100_harsh_seed20261215_ep6.json", "tail_down_ep6", 13.12),
        (DIAG_DIR / "tail415_up22_traces" / "stairs_up_r3a_tail415_100_harsh_seed20261215_ep22.json", "tail_up_ep22", None),
    ]
    for tf, key, focus_t in trace_specs:
        if tf.is_file():
            report["traces"][key] = summarize_trace(tf, focus_t)
            tinfo = report["traces"][key]
            print(f"\nTRACE {key}: peak_hk={tinfo['peak_hk']} peak_ank={tinfo['peak_ank']} end={tinfo['end_time_s']}s reason={tinfo['summary']['failure_reason']}")

    REPORT_PATH.write_text(json.dumps(report, indent=2))
    print("\nSAVED REPORT:", REPORT_PATH)


if __name__ == "__main__":
    main()
