"""CPU causal comparison for Harsh RFI=0.08 vs RFI=0.00 + root_dx terrain segments + #5 forensics."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

SCRIPTS_DIR = Path("/data/g1_stairs_work/sim2real_dr_20261215/scripts")
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))

import analyze_foot_force_physics as af  # noqa: E402

REF_ABLATION_JSON = Path("/data/g1_stairs_work/sim2real_dr_20261215/evals/gate1_v2_1_run3a_ablation_dev20261215.json")
DIAG_DIR = af.DIAG_DIR
RFI0_DIR = DIAG_DIR / "rfi_zero_ablation"
OUT_REPORT = RFI0_DIR / "rfi_ablation_causal_report.json"
OUT_RFI08_REPORT = DIAG_DIR / "rfi08_segment_and_ep5_report.json"

SEGMENTS: List[Tuple[str, Optional[float], Optional[float]]] = [
    ("all_zones", None, None),
    ("start_flat_lt_1p2m", None, 1.2),
    ("stairs_mid_1p2_3p5m", 1.2, 3.5),
    ("transition_3p5_4p5m", 3.5, 4.5),
    ("exit_flat_4p5_11m", 4.5, 11.0),
]


def _clean_mask(d: Any, exclude_first: bool = True) -> np.ndarray:
    m = d["alive_pre"] & d["alive_post"] & (~d["reset_occurred"]) & (~d["push_applied"])
    if exclude_first:
        m = m.copy()
        m[:, 0] = False
    return m


def _seg_mask(dx: np.ndarray, lo: Optional[float], hi: Optional[float], seg_name: str) -> np.ndarray:
    if seg_name == "all_zones":
        return np.ones_like(dx, dtype=bool)
    if seg_name == "start_flat_lt_1p2m":
        return dx < float(hi)
    if seg_name == "transition_3p5_4p5m":
        return (dx > float(lo)) & (dx < float(hi))
    return (dx >= float(lo)) & (dx <= float(hi))


def _extract_metrics(
    decomp: Optional[Dict[str, Any]],
    closure: Dict[str, Any],
    meta: Dict[str, Any],
    n_steps: int,
) -> Optional[Dict[str, Any]]:
    if decomp is None:
        return None
    jit = decomp["within_20ms_steady_jitter"]
    win50 = closure["window_closure_z"].get("50") or {}
    return {
        "steps_selected": n_steps,
        "num_foot_substeps": int(decomp["num_foot_substep_samples"]),
        "alive_end": int(closure["alive_end_count"]),
        "early_terminations": closure["early_terminations"],
        "f_2ms_p95_n": float(decomp["fnorm"]["p95"]),
        "f_4ms_p95_n": float(decomp["fnorm_4ms_p95"]),
        "f_20ms_p95_n": float(decomp["fnorm_20ms_p95"]),
        "steady_within20ms_std_med_n": float(jit["std_med_n"]),
        "steady_within20ms_std_p95_n": float(jit["std_p95_n"]),
        "steady_within20ms_ptp_med_n": float(jit["ptp_med_n"]),
        "steady_within20ms_ptp_p95_n": float(jit["ptp_p95_n"]),
        "steady_abs_dF_2ms_med_n": float(jit["abs_dF_2ms_med_n"]),
        "steady_abs_dF_2ms_p95_n": float(jit["abs_dF_2ms_p95_n"]),
        "root_h_med_m": float(decomp["root_h_med_m"]),
        "fxy_horizontal_p95_n": float(decomp["fxy_horizontal"]["p95"]),
        "closure_all_z": float(closure["closure_all_z"]),
        "closure_100ms_p50": float(win50.get("p50", 0.0)),
        "nonfoot_share_z": float(closure["nonfoot_share_z"]),
        "diag_reported_f_sub_p95_exact_n": float(meta["diag_f_sub_p95_exact_n"]),
    }


def _safe_decomp(d: Any, mask: np.ndarray, tag: str) -> Optional[Dict[str, Any]]:
    if int(mask.sum()) == 0:
        return None
    return af.compute_phase_decomposition(d, mask, tag)


def _segment_composition(d: Any, clean_own: np.ndarray) -> Dict[str, Any]:
    tot = max(1, int(clean_own.sum()))
    dx = d["root_dx"]
    out = {"own_clean_steps_total": int(clean_own.sum()), "shares": {}}
    for seg_name, lo, hi in SEGMENTS:
        sm = clean_own & _seg_mask(dx, lo, hi, seg_name)
        cnt = int(sm.sum())
        out["shares"][seg_name] = {"steps": cnt, "frac": round(cnt / float(tot), 5)}
    return out


def _analyze_pair_segments(db: Any, mb: Dict[str, Any], dc: Any, mc: Dict[str, Any]) -> Dict[str, Any]:
    cl_b = af.compute_impulse_closure(db, mb)
    cl_c = af.compute_impulse_closure(dc, mc)
    cb = _clean_mask(db, exclude_first=True)
    cc = _clean_mask(dc, exclude_first=True)
    pair_clean = cb & cc

    out: Dict[str, Any] = {
        "composition": {
            "baseline_own_clean": _segment_composition(db, cb),
            "ctrl320_own_clean": _segment_composition(dc, cc),
        },
        "full_live": {},
        "matched_clean_segments": {},
    }

    eb_live = _extract_metrics(_safe_decomp(db, db["alive_pre"], "full_live"), cl_b, mb, int(db["alive_pre"].sum()))
    ec_live = _extract_metrics(_safe_decomp(dc, dc["alive_pre"], "full_live"), cl_c, mc, int(dc["alive_pre"].sum()))
    out["full_live"] = _pack_pair(eb_live, ec_live)

    for seg_name, lo, hi in SEGMENTS:
        mb_seg = pair_clean & _seg_mask(db["root_dx"], lo, hi, seg_name) & _seg_mask(dc["root_dx"], lo, hi, seg_name)
        eb = _extract_metrics(_safe_decomp(db, mb_seg, seg_name), cl_b, mb, int(mb_seg.sum()))
        ec = _extract_metrics(_safe_decomp(dc, mb_seg, seg_name), cl_c, mc, int(mb_seg.sum()))
        out["matched_clean_segments"][seg_name] = _pack_pair(eb, ec)

    return out


def _pack_pair(eb: Optional[Dict[str, Any]], ec: Optional[Dict[str, Any]]) -> Dict[str, Any]:
    if eb is None or ec is None:
        return {"baseline": eb, "ctrl320_100": ec, "delta_ctrl_minus_base": None}
    return {
        "baseline": eb,
        "ctrl320_100": ec,
        "delta_ctrl_minus_base": {
            "f_2ms_p95_n": round(ec["f_2ms_p95_n"] - eb["f_2ms_p95_n"], 3),
            "f_4ms_p95_n": round(ec["f_4ms_p95_n"] - eb["f_4ms_p95_n"], 3),
            "f_20ms_p95_n": round(ec["f_20ms_p95_n"] - eb["f_20ms_p95_n"], 3),
            "steady_within20ms_std_med_n": round(ec["steady_within20ms_std_med_n"] - eb["steady_within20ms_std_med_n"], 3),
            "steady_abs_dF_2ms_med_n": round(ec["steady_abs_dF_2ms_med_n"] - eb["steady_abs_dF_2ms_med_n"], 3),
            "root_h_med_m": round(ec["root_h_med_m"] - eb["root_h_med_m"], 4),
        },
    }


def _forensic_ep5(d: Any, eid: int = 5, t_start_s: float = 13.5, t_end_s: float = 14.75) -> Dict[str, Any]:
    # Substeps are 2ms each: step s, substep u -> end time (s*10 + u + 1)*0.002
    n_steps, decim = d["all_body_contact_xyz"].shape[1:3]
    total_sub = n_steps * decim
    mass_e = float(d["true_total_mass"][eid])
    mg = mass_e * af.G

    f_foot = d["foot_contact_xyz"][eid].reshape(total_sub, 2, 3)
    fn_lr = np.linalg.norm(f_foot, axis=-1)  # (S, 2)
    f_foot_fz = f_foot[:, :, 2].sum(axis=1)
    f_nf_fz = d["non_foot_contact_xyz"][eid].reshape(total_sub, 3)[:, 2]
    f_all_fz = d["all_body_contact_xyz"][eid].reshape(total_sub, 3)[:, 2]

    p_z = d["total_p_xyz"][eid].reshape(total_sub, 3)[:, 2]
    p_z_prev = np.empty_like(p_z)
    p_z_prev[0] = float(d["init_p_xyz"][eid, 2])
    p_z_prev[1:] = p_z[:-1]
    fz_mom = (p_z - p_z_prev) / af.DT_SUB + mg

    alive_post = d["alive_post"][eid]
    bad = np.flatnonzero(~alive_post)
    reset_step = int(bad[0]) if bad.size > 0 else None
    max_sub = (reset_step + 1) * decim if reset_step is not None else total_sub

    k0 = max(0, int(round(t_start_s / af.DT_SUB)) - 1)
    k1 = min(max_sub, int(round(t_end_s / af.DT_SUB)))

    # Exclude exact reset step final substeps or record reset boundary cleanly
    zero_foot = (fn_lr[:max_sub, 0] < 5.0) & (fn_lr[:max_sub, 1] < 5.0)
    intervals = []
    cur_s = None
    for k in range(k0, k1):
        if zero_foot[k] and cur_s is None:
            cur_s = k
        elif (not zero_foot[k]) and cur_s is not None:
            if (k - cur_s) >= 10:  # >= 20ms
                sl = slice(cur_s, k)
                intervals.append({
                    "start_sub": cur_s,
                    "end_sub": k - 1,
                    "start_time_s": round(cur_s * af.DT_SUB, 4),
                    "end_time_s": round(k * af.DT_SUB, 4),
                    "duration_ms": round((k - cur_s) * af.DT_SUB * 1000.0, 1),
                    "mean_mom_fz_n": round(float(np.mean(fz_mom[sl])), 2),
                    "mean_foot_fz_n": round(float(np.mean(f_foot_fz[sl])), 2),
                    "mean_nonfoot_fz_n": round(float(np.mean(f_nf_fz[sl])), 2),
                    "mean_all_fz_n": round(float(np.mean(f_all_fz[sl])), 2),
                })
            cur_s = None
    if cur_s is not None and (k1 - cur_s) >= 10:
        sl = slice(cur_s, k1)
        intervals.append({
            "start_sub": cur_s,
            "end_sub": k1 - 1,
            "start_time_s": round(cur_s * af.DT_SUB, 4),
            "end_time_s": round(k1 * af.DT_SUB, 4),
            "duration_ms": round((k1 - cur_s) * af.DT_SUB * 1000.0, 1),
            "mean_mom_fz_n": round(float(np.mean(fz_mom[sl])), 2),
            "mean_foot_fz_n": round(float(np.mean(f_foot_fz[sl])), 2),
            "mean_nonfoot_fz_n": round(float(np.mean(f_nf_fz[sl])), 2),
            "mean_all_fz_n": round(float(np.mean(f_all_fz[sl])), 2),
        })

    # Non-foot Fz peak across active window up to reset step
    pk_nf_idx = int(np.argmax(f_nf_fz[:max_sub]))
    return {
        "env": eid,
        "reset_step": reset_step,
        "reset_time_s": round((reset_step + 1) * 0.02, 3) if reset_step is not None else None,
        "root_h_at_reset": round(float(d["root_h"][eid, reset_step]), 4) if reset_step is not None else None,
        "window_s": [t_start_s, t_end_s],
        "zero_foot_support_intervals_ge20ms": intervals,
        "peak_nonfoot_fz": {
            "substep_idx": pk_nf_idx,
            "time_start_s": round(pk_nf_idx * af.DT_SUB, 4),
            "time_end_s": round((pk_nf_idx + 1) * af.DT_SUB, 4),
            "nonfoot_fz_n": round(float(f_nf_fz[pk_nf_idx]), 2),
            "foot_fz_n": round(float(f_foot_fz[pk_nf_idx]), 2),
            "mom_fz_n": round(float(fz_mom[pk_nf_idx]), 2),
        },
    }


def _verify_rfi0_audit(meta0: Dict[str, Any], ref_reg: Dict[str, Any], meta_full: Dict[str, Any]) -> Dict[str, Any]:
    s = meta0["rfi_audit_summary"]
    checks = {
        "diagnostic_only_flag": bool(meta0.get("diagnostic_only_not_for_gate1_acceptance") is True),
        "rfi_override_zero_flag": bool(meta0.get("rfi_override_zero") is True),
        "pre_sha_matches_ref_v2_1": meta0["realized_env_sha256_pre_override"] == ref_reg["realized_env_sha256"],
        "pre_sha_matches_full_harsh_diag": meta0["realized_env_sha256_pre_override"] == meta_full["realized_env_sha256"],
        "schedule_sha_matches_ref": meta0["schedule_sha256"] == ref_reg["schedule_sha256"],
        "audit_diff_only_rfi_keys": meta0["audit_diff_keys"] == ["rfi_enabled_realized", "rfi_lim_realized"],
        "applied_substeps_zero": int(s["applied_substeps"]) == 0,
        "applied_delta_abs_max_zero": float(s["applied_delta_abs_max"]) == 0.0,
        "applied_delta_abs_sum_zero": float(s["applied_delta_abs_sum"]) == 0.0,
        "obs_noise_regular_calls_8016": int(s["obs_noise_regular_calls"]) == 8016,
        "substep_calls_total_10010": int(s["substep_calls_total"]) == 10010,
        "warmup_rfi_violations_zero": int(s["warmup_rfi_enabled_violations"]) == 0,
        "order_errors_zero": int(s["order_errors"]) == 0,
    }
    assert all(checks.values()), f"RFI=0 audit failed: {checks}"
    return {
        "all_passed": True,
        "checks": checks,
        "rfi_audit_summary": s,
        "realized_env_sha256_pre_override": meta0["realized_env_sha256_pre_override"],
        "realized_env_sha256_post_override": meta0["realized_env_sha256_post_override"],
        "audit_diff_keys": meta0["audit_diff_keys"],
    }


def _print_terrain_summary(terrain: str, regime_label: str, seg_data: Dict[str, Any]) -> None:
    comp_b = seg_data["composition"]["baseline_own_clean"]["shares"]
    comp_c = seg_data["composition"]["ctrl320_own_clean"]["shares"]
    print(
        f"  [{terrain} | {regime_label}] own_clean shares: "
        f"stairs[1.2-3.5m]={comp_b['stairs_mid_1p2_3p5m']['frac']:.3f}->{comp_c['stairs_mid_1p2_3p5m']['frac']:.3f}, "
        f"exit_flat[4.5-11m]={comp_b['exit_flat_4p5_11m']['frac']:.3f}->{comp_c['exit_flat_4p5_11m']['frac']:.3f}"
    )
    for seg_name in ("all_zones", "stairs_mid_1p2_3p5m", "exit_flat_4p5_11m"):
        row = seg_data["matched_clean_segments"][seg_name]
        b, c, dlt = row["baseline"], row["ctrl320_100"], row["delta_ctrl_minus_base"]
        if b is None or c is None:
            print(f"    {seg_name:20s}: EMPTY")
            continue
        print(
            f"    {seg_name:20s} (steps={b['steps_selected']:5d}): "
            f"2ms={b['f_2ms_p95_n']:.2f}->{c['f_2ms_p95_n']:.2f} ({dlt['f_2ms_p95_n']:+.2f}) | "
            f"4ms={b['f_4ms_p95_n']:.2f}->{c['f_4ms_p95_n']:.2f} ({dlt['f_4ms_p95_n']:+.2f}) | "
            f"20ms={b['f_20ms_p95_n']:.2f}->{c['f_20ms_p95_n']:.2f} ({dlt['f_20ms_p95_n']:+.2f}) | "
            f"jit={b['steady_within20ms_std_med_n']:.1f}->{c['steady_within20ms_std_med_n']:.1f}"
        )


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--rfi08-only", action="store_true")
    args = parser.parse_args()

    ref_doc = json.loads(REF_ABLATION_JSON.read_text())
    report: Dict[str, Any] = {
        "diagnostic_only_not_for_gate1_acceptance": True,
        "mode": "rfi08_only" if args.rfi08_only else "full_rfi08_vs_rfi00",
        "audit_verification": {},
        "terrains": {},
        "ep5_forensics": {},
    }

    for terrain in ("stairs_down", "stairs_up"):
        db, mb = af.load_dataset(terrain, "baseline", DIAG_DIR, "harsh")
        dc, mc = af.load_dataset(terrain, "ctrl320_100", DIAG_DIR, "harsh")
        if db is None or dc is None:
            raise FileNotFoundError(f"Missing full-Harsh datasets for {terrain}")

        t_entry: Dict[str, Any] = {
            "rfi_0p08": _analyze_pair_segments(db, mb, dc, mc),
        }
        print(f"\n==================== {terrain.upper()} ====================")
        _print_terrain_summary(terrain, "RFI=0.08", t_entry["rfi_0p08"])

        if terrain == "stairs_down":
            report["ep5_forensics"]["rfi_0p08_ctrl320"] = _forensic_ep5(dc, eid=5)
            print("  EP5 (RFI=0.08 ctrl320):", json.dumps(report["ep5_forensics"]["rfi_0p08_ctrl320"]))

        if not args.rfi08_only:
            db0, mb0 = af.load_dataset(terrain, "baseline", RFI0_DIR, "harsh_rfi0")
            dc0, mc0 = af.load_dataset(terrain, "ctrl320_100", RFI0_DIR, "harsh_rfi0")
            if db0 is None or dc0 is None:
                raise FileNotFoundError(f"Missing RFI=0 datasets for {terrain}")
            ref_t = ref_doc["terrains"][terrain]["checkpoints"]
            report["audit_verification"][terrain] = {
                "baseline": _verify_rfi0_audit(mb0, ref_t["baseline"]["regimes"]["harsh"], mb),
                "ctrl320_100": _verify_rfi0_audit(mc0, ref_t["r3a_ctrl320_100"]["regimes"]["harsh"], mc),
            }
            t_entry["rfi_0p00"] = _analyze_pair_segments(db0, mb0, dc0, mc0)
            _print_terrain_summary(terrain, "RFI=0.00", t_entry["rfi_0p00"])
            if terrain == "stairs_down":
                report["ep5_forensics"]["rfi_0p00_ctrl320"] = _forensic_ep5(dc0, eid=5)
                print("  EP5 (RFI=0.00 ctrl320):", json.dumps(report["ep5_forensics"]["rfi_0p00_ctrl320"]))

        report["terrains"][terrain] = t_entry

    out_path = OUT_RFI08_REPORT if args.rfi08_only else OUT_REPORT
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(report, indent=2))
    print("\nSAVED:", out_path)


if __name__ == "__main__":
    main()
