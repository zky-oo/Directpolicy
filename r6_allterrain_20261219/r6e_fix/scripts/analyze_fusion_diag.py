#!/usr/bin/env python3
"""Offline identical-input verifier & causal report writer for fusion_diag."""

from __future__ import annotations

import argparse
from collections import Counter
import gzip
import hashlib
import json
import math
from pathlib import Path
import sys
from typing import Any

import numpy as np

ROOT = Path("/data/g1_stairs_work/r6_allterrain_20261219/r6e_fix")
OUT_DIR = ROOT / "reports" / "fusion_diag"
REPORT_MD = ROOT / "reports" / "FUSION_DIAG_AUDIT_REPORT.md"
EV_NEW = ROOT / "evals_fusion_s600_vs_s400"
EV_OLD = ROOT / "evals_deploy_s600_vs_s400"

MODELS = {
    "s400": (
        Path("/data/g1_stairs_work/r6_allterrain_20261219/r6d/train_p10_s400_v2/student_final.pt"),
        "f01ec85b8a72c87e3f44cb671fab45231254a71e67b9d82c1bbcbb1c15e44546",
    ),
    "deploy_s600": (
        ROOT / "train_deploy_cand_s600" / "student_final.pt",
        "d1fdf5f8078b3934dc05608290f282fb9599d297d962e6e43c0e01284595a80e",
    ),
    "fusion_s600": (
        ROOT / "train_fusion_s600" / "student_final.pt",
        "daa47047e7710ecb65081f09cd69dd838ca9e28a7a08c02bde06af06134683b7",
    ),
}

NORM_PATH = Path("/data/g1_stairs_work/g1_hardware_dp_20261123/normalizer.json")
LEG10_IDX = [0, 1, 3, 4, 5, 6, 7, 9, 10, 11]
KA6_IDX = [3, 4, 5, 9, 10, 11]

CASES = [
    {
        "case_id": "stairs_up_d4_env4",
        "cfg_id": "stairs_up_d4",
        "terrain": "stairs_up",
        "seed": 61224103,
        "delay_substeps": 4,
        "env": 4,
        "level": 6,
        "source_cond": "lowfric_asym_d4_20ms",
        "source_cell": "G1F2",
        "orig_s400": "PASS",
        "orig_old_s600": "PASS",
        "orig_fusion_s600": "FAIL gravity t=517",
        "opp_cond": "nom_d4_20ms",
        "opp_fusion_s600": "PASS",
    },
    {
        "case_id": "stairs_up_d4_env8",
        "cfg_id": "stairs_up_d4",
        "terrain": "stairs_up",
        "seed": 61224103,
        "delay_substeps": 4,
        "env": 8,
        "level": 6,
        "source_cond": "lowfric_asym_d4_20ms",
        "source_cell": "G1F2",
        "orig_s400": "PASS",
        "orig_old_s600": "PASS",
        "orig_fusion_s600": "FAIL gravity t=360",
        "opp_cond": "nom_d4_20ms",
        "opp_fusion_s600": "PASS",
    },
    {
        "case_id": "stairs_up_d6_env6",
        "cfg_id": "stairs_up_d6",
        "terrain": "stairs_up",
        "seed": 61224103,
        "delay_substeps": 6,
        "env": 6,
        "level": 8,
        "source_cond": "lowfric_asym_d6_30ms",
        "source_cell": "G1F2",
        "orig_s400": "PASS",
        "orig_old_s600": "PASS",
        "orig_fusion_s600": "FAIL gravity t=408",
        "opp_cond": "nom_d6_30ms",
        "opp_fusion_s600": "PASS",
    },
    {
        "case_id": "slopes_d4_env8",
        "cfg_id": "slopes_d4",
        "terrain": "slopes",
        "seed": 61224104,
        "delay_substeps": 4,
        "env": 8,
        "level": 6,
        "source_cond": "lowfric_asym_d4_20ms",
        "source_cell": "G1F2",
        "orig_s400": "PASS",
        "orig_old_s600": "PASS",
        "orig_fusion_s600": "FAIL low_height t=240",
        "opp_cond": "nom_d4_20ms",
        "opp_fusion_s600": "PASS",
    },
    {
        "case_id": "gap_d6_env13",
        "cfg_id": "gap_d6",
        "terrain": "gap",
        "seed": 61224105,
        "delay_substeps": 6,
        "env": 13,
        "level": 4,
        "source_cond": "lowfric_asym_d6_30ms",
        "source_cell": "G1F2",
        "orig_s400": "PASS",
        "orig_old_s600": "PASS",
        "orig_fusion_s600": "FAIL low_height t=341",
        "opp_cond": "nom_d6_30ms",
        "opp_fusion_s600": "PASS",
    },
    {
        "case_id": "stairs_down_d6_env10",
        "cfg_id": "stairs_down_d6",
        "terrain": "stairs_down",
        "seed": 61224102,
        "delay_substeps": 6,
        "env": 10,
        "level": 8,
        "source_cond": "nom_d6_30ms",
        "source_cell": "G0F0",
        "orig_s400": "PASS",
        "orig_old_s600": "FAIL gravity t=377",
        "orig_fusion_s600": "FAIL low_height t=322",
        "opp_cond": "lowfric_asym_d6_30ms",
        "opp_fusion_s600": "PASS (all 4 passed)",
    },
]

CELL_NAMES = ["G0F0", "G0F1", "G0F2", "G1F0", "G1F1", "G1F2", "G1F2_swap"]
CFG_ORDER = ["stairs_up_d4", "stairs_up_d6", "slopes_d4", "gap_d6", "stairs_down_d6"]


def _load_probe(path: Path) -> dict[str, Any]:
    with gzip.open(path, "rt", encoding="utf-8") as gf:
        return json.load(gf)


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def run_offline_identical_input(out_dir: Path, device: str = "cuda:0") -> dict[str, Any]:
    """Run all 3 frozen models on identical saved offline_obs snapshots."""
    for _p in (
        "/data/g1_stairs_work/multiskill_20261206/scripts",
        "/data/g1_stairs_work/g1_waist_heightmap_20261201/plan_b_pointmap",
        "/data/g1_stairs_work/g1_waist_heightmap_20261201",
        "/data/g1_stairs_work/g1_waist_d455_20261201",
        "/data/g1_stairs_work/g1_reference_continuity_20261121/src",
        "/data/g1_stairs_work/g1_reference_continuity_20261121/eval",
        "/data/g1_stairs_work/g1_head_stairs_20261127",
        "/data/g1_stairs_work/ref_runtime/reference",
    ):
        if _p not in sys.path:
            sys.path.insert(0, _p)

    import torch
    from pointmap_cmdcfg import TwoPassPointMapCmdCFG, load_pointmap_cmdcfg_policy

    from policy import ACTION_DIM, CONTINUOUS_DIM, HORIZON

    norm = json.loads(NORM_PATH.read_text())
    act_mean = np.asarray(norm["fields"]["action"]["mean"], dtype=np.float32)
    act_std = np.asarray(norm["fields"]["action"]["std"], dtype=np.float32)

    bundles = {}
    for nm, (ckpt, exp_sha) in MODELS.items():
        got = _sha256_file(ckpt)
        assert got == exp_sha, f"Offline SHA mismatch {nm}: {got} != {exp_sha}"
        model, diffusion, _info = load_pointmap_cmdcfg_policy(ckpt, NORM_PATH, device)
        sampler = TwoPassPointMapCmdCFG(model, diffusion, "off", 1.0).to(device).eval()
        bundles[nm] = sampler

    off_dir = out_dir / "offline_obs"
    npz_files = sorted(off_dir.glob("*.npz")) if off_dir.exists() else []
    results: dict[str, Any] = {"device": device, "n_files": len(npz_files), "files": {}}

    with torch.inference_mode():
        for npz_p in npz_files:
            stem = npz_p.stem
            # Identify source arm from run name
            src_arm = "s400" if "_s400_" in stem else ("deploy_s600" if "_deploy_s600_" in stem else "fusion_s600")
            d = np.load(npz_p)
            ticks = d["ticks"]
            nt = len(ticks)
            assert d["vel_valid"].ndim == 2 and d["vel_valid"].shape == (nt, 10) and d["vel_valid"].dtype == np.bool_, (
                f"Bad vel_valid shape/dtype: {d['vel_valid'].shape} {d['vel_valid'].dtype}"
            )
            assert d["upper_reference"].ndim == 3 and d["upper_reference"].shape == (nt, 10, 15), (
                f"Bad upper_reference shape: {d['upper_reference'].shape}"
            )
            assert d["prev_cmd"].shape == (nt, 3) and d["cmd_raw"].shape == (nt, 3), (
                f"Bad cmd shapes: {d['prev_cmd'].shape} {d['cmd_raw'].shape}"
            )
            assert d["prev_plan_norm"].shape == (nt, 4, 29)
            assert d["raw_plan0_norm"].shape == (nt, 29) and d["fused_plan0_norm"].shape == (nt, 29)
            state_t = torch.as_tensor(d["state"], dtype=torch.float32, device=device)
            vv_t = torch.as_tensor(d["vel_valid"], dtype=torch.bool, device=device)
            cmd_t = torch.as_tensor(d["command_norm"], dtype=torch.float32, device=device)
            ur_t = torch.as_tensor(d["upper_reference"], dtype=torch.float32, device=device)
            pm_t = torch.as_tensor(d["pointmap"], dtype=torch.float32, device=device)
            age_t = torch.as_tensor(d["depth_age"], dtype=torch.float32, device=device)
            has_pp = d["has_prev_plan"]
            prev_p = d["prev_plan_norm"].astype(np.float32)
            prev_c = d["prev_cmd"].astype(np.float32)
            prev_pt = d["prev_plan_time"]
            cmd_raw = d["cmd_raw"].astype(np.float32)
            now_arr = d["now"]
            live_raw0 = d["raw_plan0_norm"].astype(np.float32)
            live_fus0 = d["fused_plan0_norm"].astype(np.float32)

            obs = {
                "state": state_t,
                "base_velocity_valid": vv_t,
                "command": cmd_t,
                "upper_reference": ur_t,
                "pointmap": pm_t,
                "depth_age": age_t,
            }
            za = torch.zeros((nt, HORIZON, ACTION_DIM), dtype=torch.float32, device=device)
            zs_c = torch.zeros((nt, HORIZON, CONTINUOUS_DIM), dtype=torch.float32, device=device)
            raw0_by_m = {}
            fus0_by_m = {}
            for nm, sampler in bundles.items():
                act, _ = sampler.denoise(obs, za, zs_c)
                act4 = act[:, :4].detach().cpu().numpy().copy()
                raw0_by_m[nm] = act4[:, 0].copy()
                # Exact runtime fusion formula using saved prev_plan / prev_cmd / prev_plan_time
                fus0 = act4[:, 0].copy()
                for i in range(nt):
                    if has_pp[i] and np.isfinite(prev_pt[i]) and abs(float(now_arr[i]) - float(prev_pt[i]) - 0.02) < 1e-5:
                        delta = np.abs(cmd_raw[i] - prev_c[i]).max()
                        moving = bool(np.abs(cmd_raw[i]).max() >= np.float32(0.01))
                        cont = float(np.clip(np.float32(1.0) - delta / np.float32(0.1), np.float32(0.0), np.float32(1.0)))
                        w = np.float32((1.0 - 0.75 if moving else 1.0 - 0.25) * cont)
                        fus0[i] = act4[i, 0] + w * (prev_p[i, 1] - act4[i, 0])
                fus0_by_m[nm] = fus0

            # Self-parity in rad (slot 0)
            src_raw_err_rad = np.abs((raw0_by_m[src_arm] - live_raw0) * act_std[None, :])
            src_fus_err_rad = np.abs((fus0_by_m[src_arm] - live_fus0) * act_std[None, :])

            # Pairwise model diffs in rad on identical frozen history
            def _pair_stats(a_nm: str, b_nm: str) -> dict[str, Any]:
                dr = np.abs((raw0_by_m[a_nm] - raw0_by_m[b_nm]) * act_std[None, :])
                df = np.abs((fus0_by_m[a_nm] - fus0_by_m[b_nm]) * act_std[None, :])
                per_tick_leg = dr[:, LEG10_IDX].max(axis=1)
                idx_max = int(np.argmax(per_tick_leg))
                return {
                    "raw_max_all_rad": round(float(dr.max()), 5),
                    "raw_mean_all_rad": round(float(dr.mean()), 5),
                    "raw_max_leg10_rad": round(float(dr[:, LEG10_IDX].max()), 5),
                    "raw_max_ka6_rad": round(float(dr[:, KA6_IDX].max()), 5),
                    "fused_max_leg10_rad": round(float(df[:, LEG10_IDX].max()), 5),
                    "peak_tick": int(ticks[idx_max]),
                    "peak_tick_leg10_max_rad": round(float(per_tick_leg[idx_max]), 5),
                    "peak_tick_ka6_max_rad": round(float(dr[idx_max, KA6_IDX].max()), 5),
                    "last5_ticks": [
                        {
                            "t": int(ticks[j]),
                            "raw_leg10_max_rad": round(float(dr[j, LEG10_IDX].max()), 5),
                            "raw_ka6_max_rad": round(float(dr[j, KA6_IDX].max()), 5),
                            "fus_leg10_max_rad": round(float(df[j, LEG10_IDX].max()), 5),
                        }
                        for j in range(max(0, nt - 5), nt)
                    ],
                }

            results["files"][stem] = {
                "source_arm": src_arm,
                "n_ticks": int(nt),
                "tick_range": [int(ticks[0]), int(ticks[-1])],
                "self_parity_raw_max_rad": round(float(src_raw_err_rad.max()), 6),
                "self_parity_fused_max_rad": round(float(src_fus_err_rad.max()), 6),
                "self_parity_ok": bool(src_raw_err_rad.max() <= 1e-3 and src_fus_err_rad.max() <= 1e-3),
                "s400_vs_fusion_s600": _pair_stats("s400", "fusion_s600"),
                "s400_vs_deploy_s600": _pair_stats("s400", "deploy_s600"),
                "deploy_s600_vs_fusion_s600": _pair_stats("deploy_s600", "fusion_s600"),
            }

    out_path = out_dir / "offline_identical_input.json"
    out_path.write_text(json.dumps(results, indent=2) + "\n")
    print(f"OFFLINE_IDENTICAL_INPUT_OK files={len(npz_files)} out={out_path}", flush=True)
    return results


def _first_hash_diff(a: dict[str, Any], b: dict[str, Any]) -> dict[str, Any]:
    ta = a["all16_tick_hashes"]
    tb = b["all16_tick_hashes"]
    n = min(len(ta), len(tb))
    fr = fq = ft = None
    for i in range(n):
        if fr is None and ta[i]["root_sha12"] != tb[i]["root_sha12"]:
            fr = int(ta[i]["t"])
        if fq is None and ta[i]["q_sha12"] != tb[i]["q_sha12"]:
            fq = int(ta[i]["t"])
        if ft is None and ta[i]["target_sha12"] != tb[i]["target_sha12"]:
            ft = int(ta[i]["t"])
    return {"first_root_diff": fr, "first_q_diff": fq, "first_target_diff": ft}


def _first_focus_diff(a: dict[str, Any], b: dict[str, Any], eid: int) -> dict[str, Any]:
    ta = {r["t"]: r for r in a["focus_ticks"][str(eid)]}
    tb = {r["t"]: r for r in b["focus_ticks"][str(eid)]}
    common = sorted(set(ta) & set(tb))
    fd = fpm = fpos = fbh = fyaw = ftilt = fraw = ffoot = fbig = None
    for t in common:
        ra, rb = ta[t], tb[t]
        rpa, rpb = ra["root_pre"], rb["root_pre"]
        if fd is None and rpa["depth_sha12"] != rpb["depth_sha12"]:
            fd = t
        if fpm is None and rpa["pointmap_sha12"] != rpb["pointmap_sha12"]:
            fpm = t
        dp = math.sqrt(sum((rpa["pos_w"][k] - rpb["pos_w"][k]) ** 2 for k in range(3)))
        dbh = abs(rpa["base_h"] - rpb["base_h"])
        dyaw = abs((rpa["yaw_deg"] - rpb["yaw_deg"] + 180.0) % 360.0 - 180.0)
        dtilt = abs(rpa["tilt_deg"] - rpb["tilt_deg"])
        dl = math.hypot(ra["feet"]["L"]["w_sole"][0] - rb["feet"]["L"]["w_sole"][0], ra["feet"]["L"]["w_sole"][1] - rb["feet"]["L"]["w_sole"][1])
        dr = math.hypot(ra["feet"]["R"]["w_sole"][0] - rb["feet"]["R"]["w_sole"][0], ra["feet"]["R"]["w_sole"][1] - rb["feet"]["R"]["w_sole"][1])
        if fraw is None and ra["joints"]["raw_plan0_10"] is not None and rb["joints"]["raw_plan0_10"] is not None:
            mx = max(abs(x - y) for x, y in zip(ra["joints"]["raw_plan0_10"], rb["joints"]["raw_plan0_10"]))
            if mx > 0.01:
                fraw = (t, round(mx, 4))
        if fpos is None and dp > 1e-3:
            fpos = (t, round(dp, 4))
        if fbh is None and dbh > 5e-3:
            fbh = (t, round(dbh, 4))
        if fyaw is None and dyaw > 1.0:
            fyaw = (t, round(dyaw, 2))
        if ftilt is None and dtilt > 1.0:
            ftilt = (t, round(dtilt, 2))
        if ffoot is None and max(dl, dr) > 0.02:
            ffoot = (t, round(max(dl, dr), 4))
        if fbig is None and (dp > 0.05 or dyaw > 5.0 or dbh > 0.04 or dtilt > 5.0 or max(dl, dr) > 0.08):
            fbig = {"t": t, "dp_m": round(dp, 4), "dyaw_deg": round(dyaw, 2), "dbh_m": round(dbh, 4), "dtilt_deg": round(dtilt, 2), "dfoot_xy_m": round(max(dl, dr), 4)}
    return {
        "common_ticks": len(common),
        "first_depth_sha_diff": fd,
        "first_pointmap_sha_diff": fpm,
        "first_raw_plan0_gt0.01rad": fraw,
        "first_pos_gt1mm": fpos,
        "first_bh_gt5mm": fbh,
        "first_yaw_gt1deg": fyaw,
        "first_tilt_gt1deg": ftilt,
        "first_foot_gt2cm": ffoot,
        "first_big_divergence": fbig,
    }


def _critical_events(probe: dict[str, Any], eid: int) -> dict[str, Any]:
    terr = probe["init"]["terrain"]
    ticks = probe["focus_ticks"][str(eid)]
    term = next((r for r in ticks if r["post"]["bad"]), None)
    ev: dict[str, Any] = {
        "terrain": terr,
        "n_ticks": len(ticks),
        "first_tilt_gt15": None,
        "first_tilt_gt25": None,
        "first_bh_lt060": None,
        "first_bh_lt050": None,
        "first_yaw_gt10": None,
        "first_yaw_gt15": None,
        "first_yaw_gt30": None,
        "first_slew_hit": None,
        "first_pd_hit": None,
        "first_tau_sat_10": None,
        "first_leg_inset": None,
        "first_high_tn": {"L": None, "R": None},
        "first_loaded_fast": {"L": None, "R": None},
        "first_geom_risk": {"L": None, "R": None},
        "max_tau_util_all": 0.0,
        "max_tau_util_ka": 0.0,
        "peak_raw_vs_fused_max29": 0.0,
        "term_event": None if term is None else {
            "t": term["t"],
            "reasons": term["post"]["term_reasons"],
            "post_root_z": term["post"]["root_z"],
            "post_base_h": term["post"]["base_h"],
            "dx": term["root_pre"]["dx"],
            "dy": term["root_pre"]["dy"],
            "yaw_deg": term["root_pre"]["yaw_deg"],
            "tilt_deg": term["root_pre"]["tilt_deg"],
        },
    }
    for r in ticks:
        t = r["t"]
        rp = r["root_pre"]
        jt = r["joints"]
        if ev["first_yaw_gt10"] is None and abs(rp["yaw_deg"]) > 10.0:
            ev["first_yaw_gt10"] = (t, rp["yaw_deg"])
        if ev["first_yaw_gt15"] is None and abs(rp["yaw_deg"]) > 15.0:
            ev["first_yaw_gt15"] = (t, rp["yaw_deg"])
        if ev["first_yaw_gt30"] is None and abs(rp["yaw_deg"]) > 30.0:
            ev["first_yaw_gt30"] = (t, rp["yaw_deg"])
        if ev["first_tilt_gt15"] is None and rp["tilt_deg"] > 15.0:
            ev["first_tilt_gt15"] = (t, rp["tilt_deg"])
        if ev["first_tilt_gt25"] is None and rp["tilt_deg"] > 25.0:
            ev["first_tilt_gt25"] = (t, rp["tilt_deg"])
        if ev["first_bh_lt060"] is None and rp["base_h"] < 0.60:
            ev["first_bh_lt060"] = (t, rp["base_h"])
        if ev["first_bh_lt050"] is None and rp["base_h"] < 0.50:
            ev["first_bh_lt050"] = (t, rp["base_h"])
        if ev["first_slew_hit"] is None and jt["slew_hits_10"] > 0:
            ev["first_slew_hit"] = (t, jt["slew_hits_10"], jt["slew_max_ka"])
        if ev["first_pd_hit"] is None and jt["pd_hits_10"] > 0:
            ev["first_pd_hit"] = (t, jt["pd_hits_10"], jt["pd_max_ka"])
        if ev["first_tau_sat_10"] is None and jt["tau_sat_hits_10"] > 0:
            ev["first_tau_sat_10"] = (t, jt["tau_sat_hits_10"], jt["tau_util_max_ka"])
        if ev["first_leg_inset"] is None and jt["leg_inset_hit"]:
            ev["first_leg_inset"] = (t, jt["leg_inset_max_diff"])
        ev["max_tau_util_all"] = max(ev["max_tau_util_all"], float(jt["tau_util_max_all"]))
        ev["max_tau_util_ka"] = max(ev["max_tau_util_ka"], float(jt["tau_util_max_ka"]))
        if jt["raw_vs_fused_max29"] is not None:
            ev["peak_raw_vs_fused_max29"] = max(ev["peak_raw_vs_fused_max29"], float(jt["raw_vs_fused_max29"]))
        for sn in ("L", "R"):
            ft = r["feet"][sn]
            fload = ft["f_heel_N"] + ft["f_toe_N"]
            gs = ft["g_sole"]
            if ev["first_high_tn"][sn] is None and ft["tangential_over_normal"] is not None and ft["tangential_over_normal"] > 0.65 and fload > 30.0:
                ev["first_high_tn"][sn] = (t, ft["tangential_over_normal"], round(fload, 1), ft["w_sole_speed_xy"])
            if ev["first_loaded_fast"][sn] is None and fload > 30.0 and ft["w_sole_speed_xy"] > 0.25:
                ev["first_loaded_fast"][sn] = (t, round(fload, 1), ft["w_sole_speed_xy"], round(rp["dx"], 2))
            if ev["first_geom_risk"][sn] is None:
                if terr == "gap" and fload > 10.0 and (not gs["on_solid"]):
                    ev["first_geom_risk"][sn] = (t, "loaded_off_solid", round(fload, 1), gs["edge_dist_m"])
                elif terr in ("stairs_up", "stairs_down") and fload > 30.0 and gs["dist_to_any_edge_m"] < 0.06:
                    ev["first_geom_risk"][sn] = (t, "loaded_near_riser", round(fload, 1), gs["dist_to_any_edge_m"], gs["dist_to_x_riser_ahead_m"])
                elif terr == "slopes" and fload > 30.0 and abs(gs["slope_x_deg"]) > 8.0:
                    ev["first_geom_risk"][sn] = (t, "loaded_on_steep_slope", round(fload, 1), gs["slope_x_deg"], gs["dist_to_transition_m"])
    ev["max_tau_util_all"] = round(ev["max_tau_util_all"], 4)
    ev["max_tau_util_ka"] = round(ev["max_tau_util_ka"], 4)
    ev["peak_raw_vs_fused_max29"] = round(ev["peak_raw_vs_fused_max29"], 5)
    return ev


def _timeline_md(probe: dict[str, Any], eid: int, t_lo: int, t_hi: int, stride: int = 10) -> list[str]:
    terr = probe["init"]["terrain"]
    ticks = [r for r in probe["focus_ticks"][str(eid)] if t_lo <= r["t"] <= t_hi]
    if not ticks:
        return ["(no ticks in window)"]
    sel = []
    for idx, r in enumerate(ticks):
        if r["t"] % stride == 0 or r["post"]["bad"] or idx == 0 or idx == len(ticks) - 1 or r["joints"]["tau_sat_hits_10"] > 0:
            sel.append(r)
    if len(sel) > 32:
        # Keep head/tail + strided
        step = max(1, len(sel) // 28)
        sel = [sel[i] for i in range(0, len(sel), step)] + ([ticks[-1]] if ticks[-1] not in sel else [])
    lines = [
        "| t | dx | dy | z | bh | yaw | r/p/tilt | L(fload/vxy/t:n/geom) | R(fload/vxy/t:n/geom) | rf29 | slew/pd/tauS/uKA | term |",
        "| ---: | ---: | ---: | ---: | ---: | ---: | --- | --- | --- | ---: | --- | --- |",
    ]
    for r in sel:
        rp = r["root_pre"]
        po = r["post"]
        jt = r["joints"]
        def _fstr(sn):
            ft = r["feet"][sn]
            fl = ft["f_heel_N"] + ft["f_toe_N"]
            tn = "-" if ft["tangential_over_normal"] is None else f"{ft['tangential_over_normal']:.2f}"
            g = ft["g_sole"]
            if terr == "gap":
                gs = f"s{int(g['on_solid'])},{g['edge_dist_m']:+.2f}"
            elif terr in ("stairs_up", "stairs_down"):
                gs = f"e{g['dist_to_any_edge_m']:.2f},a{g['dist_to_x_riser_ahead_m']:.2f}"
            else:
                gs = f"sx{g['slope_x_deg']:+.0f},tr{g['dist_to_transition_m']:.2f}"
            return f"{fl:.0f}/{ft['w_sole_speed_xy']:.2f}/{tn}/{gs}"
        rf = "-" if jt["raw_vs_fused_max29"] is None else f"{jt['raw_vs_fused_max29']:.3f}"
        lines.append(
            f"| {r['t']} | {rp['dx']:.2f} | {rp['dy']:.2f} | {po['root_z']:.3f} | {po['base_h']:.3f} | "
            f"{rp['yaw_deg']:+.1f} | {rp['roll_deg']:+.1f}/{rp['pitch_deg']:+.1f}/{rp['tilt_deg']:.1f} | "
            f"{_fstr('L')} | {_fstr('R')} | {rf} | "
            f"{jt['slew_hits_10']}/{jt['pd_hits_10']}/{jt['tau_sat_hits_10']}/{jt['tau_util_max_ka']:.2f} | "
            f"{','.join(po['term_reasons']) if po['bad'] else ''} |"
        )
    return lines


def _row_brief(row: dict[str, Any]) -> dict[str, Any]:
    return {
        "passed": bool(row["passed"]),
        "survived": bool(row["survived"]),
        "fail_class": row["fail_class"],
        "term_step": int(row["term_step"]),
        "term_reasons": list(row["term_reasons"]),
        "dx_m": row["dx_m"],
        "min_h": row["min_h"],
        "end_h": row["end_h"],
        "yaw_end_deg": row["yaw_end_deg"],
        "max_abs_yaw_deg": row["max_abs_yaw_deg"],
        "slip_L": row["left_sole_center_slip_proxy_m"],
        "slip_R": row["right_sole_center_slip_proxy_m"],
        "slew_frac": row["slew_clip_frac"],
        "pd_frac": row["pd_proj_clip_frac"],
        "leg_inset_frac": row["leg_inset_clamp_frac"],
    }


def analyze_all(out_dir: Path, run_manifest_path: Path | None = None) -> dict[str, Any]:
    if run_manifest_path and run_manifest_path.exists():
        manifest = json.loads(run_manifest_path.read_text())
    else:
        st_p = ROOT / "queue" / "fusion_diag_state.json"
        manifest = json.loads(st_p.read_text()) if st_p.exists() else {}

    probe_files = sorted(out_dir.glob("*_probe.json.gz"))
    probes: dict[str, dict[str, Any]] = {}
    for pf in probe_files:
        rn = pf.name[: -len("_probe.json.gz")]
        probes[rn] = _load_probe(pf)

    # Index by (cfg_id, cell, arm, rep) using manifest metadata or filename convention
    run_meta = manifest.get("runs", {})

    def _find_runs(cfg_id: str, cell: str, arm: str) -> list[tuple[str, dict[str, Any]]]:
        found = []
        for rn, pr in sorted(probes.items()):
            rm = run_meta.get(rn)
            if rm and rm.get("cfg_id") == cfg_id and rm.get("cell") == cell and rm.get("arm") == arm:
                found.append((rn, pr))
        return found

    # 1. Verify checkpoint SHAs & 4-layer friction audit across all runs
    sha_ok = True
    fric_table = []
    seen_fric_keys = set()
    for rn, pr in sorted(probes.items()):
        rm = run_meta.get(rn, {})
        arm = rm.get("arm", "?")
        if arm in MODELS and pr["init"]["actual_ckpt_sha256"] != MODELS[arm][1]:
            sha_ok = False
        fa = pr["init"]["friction_audit"]
        key = (
            rm.get("cfg_id", "?"),
            rm.get("cell", "?"),
            fa["layer1_terrain_manager_config"]["static_friction"],
            fa["layer1_terrain_manager_config"]["dynamic_friction"],
            fa["layer2_add_triangle_mesh_params"]["static_friction"],
            fa["layer2_add_triangle_mesh_params"]["dynamic_friction"],
            fa["layer3_actor_rigid_shape_readback"]["precreate_left_env0"],
            fa["layer3_actor_rigid_shape_readback"]["post_reset_left_env0"],
            fa["layer3_actor_rigid_shape_readback"]["precreate_right_env0"],
            fa["layer3_actor_rigid_shape_readback"]["post_reset_right_env0"],
            fa["layer3_actor_rigid_shape_readback"]["non_foot_max_diff"],
        )
        if key not in seen_fric_keys:
            seen_fric_keys.add(key)
            fric_table.append({
                "cfg_id": key[0],
                "cell": key[1],
                "tm_cfg_static": key[2],
                "tm_cfg_dynamic": key[3],
                "add_trimesh_static": key[4],
                "add_trimesh_dynamic": key[5],
                "foot_L_pre_post": [round(key[6], 4), round(key[7], 4)],
                "foot_R_pre_post": [round(key[8], 4), round(key[9], 4)],
                "non_foot_max_diff": key[10],
                "all_eq_precreate": bool(fa["layer3_actor_rigid_shape_readback"]["all_envs_left_eq_precreate"] and fa["layer3_actor_rigid_shape_readback"]["all_envs_right_eq_precreate"]),
            })

    # 2. Init / config / exogenous RNG parity per cfg_id
    cfg_parity = {}
    for cfg_id in CFG_ORDER:
        grp = [pr for rn, pr in sorted(probes.items()) if run_meta.get(rn, {}).get("cfg_id") == cfg_id]
        if not grp:
            continue
        hkeys = ["config_sha256", "initial_root_states", "initial_dof_pos", "initial_dof_vel", "env_origins", "full_schedule", "height_field_raw", "depth_noise_scale", "depth_drop_prob"]
        res_p = {k: len({p["init"]["hashes"][k] for p in grp}) == 1 for k in hkeys}
        res_p["t0_depth_exact_all"] = len({json.dumps(p["init"]["hashes"]["t0_depth_sha_by_env"], sort_keys=True) for p in grp}) == 1
        res_p["n_runs"] = len(grp)
        cfg_parity[cfg_id] = res_p

    # 3. Part I & Part III Repro & Fluctuation table
    part1_cases = []
    for c in CASES:
        s4_runs = _find_runs(c["cfg_id"], c["source_cell"], "s400")
        d6_runs = _find_runs(c["cfg_id"], c["source_cell"], "deploy_s600")
        f6_runs = _find_runs(c["cfg_id"], c["source_cell"], "fusion_s600")
        eid = c["env"]
        entry = dict(c)
        entry["runs"] = {
            "s400": [{ "run": rn, **_row_brief(pr["outcomes_all16"][eid]) } for rn, pr in s4_runs],
            "deploy_s600": [{ "run": rn, **_row_brief(pr["outcomes_all16"][eid]) } for rn, pr in d6_runs],
            "fusion_s600": [{ "run": rn, **_row_brief(pr["outcomes_all16"][eid]) } for rn, pr in f6_runs],
        }
        f6_fail = sum(1 for _, pr in f6_runs if not pr["outcomes_all16"][eid]["passed"])
        entry["fusion_repro_fail_denom"] = f"{f6_fail}/{len(f6_runs)}"
        s4_pass = sum(1 for _, pr in s4_runs if pr["outcomes_all16"][eid]["passed"])
        entry["s400_pass_denom"] = f"{s4_pass}/{len(s4_runs)}"
        # Fluctuation & diffs
        if len(f6_runs) >= 2:
            entry["fusion_rep1_vs_rep2_all16"] = _first_hash_diff(f6_runs[0][1], f6_runs[1][1])
            entry["fusion_rep1_vs_rep2_focus"] = _first_focus_diff(f6_runs[0][1], f6_runs[1][1], eid)
        if len(s4_runs) >= 2:
            entry["s400_rep1_vs_rep2_all16"] = _first_hash_diff(s4_runs[0][1], s4_runs[1][1])
            entry["s400_rep1_vs_rep2_focus"] = _first_focus_diff(s4_runs[0][1], s4_runs[1][1], eid)
        if s4_runs and f6_runs:
            entry["s400_vs_fusion_rep1_all16"] = _first_hash_diff(s4_runs[0][1], f6_runs[0][1])
            entry["s400_vs_fusion_rep1_focus"] = _first_focus_diff(s4_runs[0][1], f6_runs[0][1], eid)
            entry["critical_events"] = {
                "s400_rep1": _critical_events(s4_runs[0][1], eid),
                "fusion_rep1": _critical_events(f6_runs[0][1], eid),
            }
            if len(f6_runs) >= 2:
                entry["critical_events"]["fusion_rep2"] = _critical_events(f6_runs[1][1], eid)
            if d6_runs:
                entry["critical_events"]["deploy_s600_rep1"] = _critical_events(d6_runs[0][1], eid)
            if len(s4_runs) >= 2:
                entry["critical_events"]["s400_rep2"] = _critical_events(s4_runs[1][1], eid)
        part1_cases.append(entry)

    # 4. Part II 2x3 Factorial across ALL 5 configs on fusion_s600 (incl. stairs_down)
    factorial: dict[str, Any] = {}
    for c in CASES:
        cid = c["case_id"]
        cfg_id = c["cfg_id"]
        eid = c["env"]
        cells_out = {}
        for cell in CELL_NAMES:
            rr = _find_runs(cfg_id, cell, "fusion_s600")
            if not rr:
                continue
            cell_list = []
            for rn, pr in rr:
                others = [row for i, row in enumerate(pr["outcomes_all16"]) if i != eid]
                others_pass = sum(int(x["passed"]) for x in others)
                others_surv = sum(int(x["survived"]) for x in others)
                cell_list.append({
                    "run": rn,
                    "target": _row_brief(pr["outcomes_all16"][eid]),
                    "batch_passed_16": int(pr["passed"]),
                    "batch_survived_16": int(pr["survived"]),
                    "other_15_passed": others_pass,
                    "other_15_survived": others_surv,
                })
            cells_out[cell] = cell_list
        factorial[cid] = {
            "cfg_id": cfg_id,
            "env": eid,
            "level": c["level"],
            "source_cell": c["source_cell"],
            "cells": cells_out,
        }

    # 5. Load offline identical-input results if present
    off_p = out_dir / "offline_identical_input.json"
    offline = json.loads(off_p.read_text()) if off_p.exists() else None

    summary = {
        "n_probes_loaded": len(probes),
        "all_ckpt_shas_verified": sha_ok,
        "cfg_parity": cfg_parity,
        "friction_audit_unique_rows": fric_table,
        "part1_and_part3_cases": part1_cases,
        "part2_factorial_2x3_plus_swap": factorial,
        "offline_identical_input": offline,
        "note_selection_bias": "All 6 cases come from historical failure-selected seeds (61224102..61224105); NOT unseen generalization evidence.",
    }
    sum_p = out_dir / "fusion_diag_summary.json"
    sum_p.write_text(json.dumps(summary, indent=2) + "\n")

    # Build Markdown audit report
    md = [
        "# `fusion_diag` Frozen Three-Part Diagnostic Report",
        "",
        "> **Selection-bias notice**: All 6 target cases are selected by observed historical failure/contrast on seeds `61224102..61224105`. Same-batch other-15 envs are reported alongside as side-effect controls.",
        "",
        "## 1. Checkpoints, Parity & 4-Layer Friction Provenance",
        "",
        f"- Loaded probes: **`{len(probes)}`** | All checkpoint SHA-256 verified (`f01ec85b` / `d1fdf5f8` / `daa47047`): **`{sha_ok}`**",
        "- Layer 4 effective contact friction: **`UNKNOWN_UNEXPOSED_BY_ISAACGYM_API`** (`TriangleMeshParams`, `RigidShapeProperties`, and `PhysXParams` do not expose PhysX `PxCombineMode`; effective pair friction is NOT fabricated).",
        "",
        "### Config / Init / Exogenous RNG Parity",
        "| cfg_id | runs | cfg | root | q | dq | origins | sched | hf | depth_scale | depth_drop | t0_depth |",
        "| --- | ---: | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |",
    ]
    for cfg_id, p in cfg_parity.items():
        md.append(
            f"| `{cfg_id}` | {p['n_runs']} | {p['config_sha256']} | {p['initial_root_states']} | {p['initial_dof_pos']} | {p['initial_dof_vel']} | "
            f"{p['env_origins']} | {p['full_schedule']} | {p['height_field_raw']} | {p['depth_noise_scale']} | {p['depth_drop_prob']} | {p['t0_depth_exact_all']} |"
        )
    md += [
        "",
        "### 4-Layer Friction Table (Distinct Observed Cells)",
        "| cfg_id | cell | terrain_mgr (s,d) | add_triangle_mesh (s,d) | foot_L (pre,post) | foot_R (pre,post) | non_foot_max_diff | all_eq_pre |",
        "| --- | --- | --- | --- | --- | --- | ---: | --- |",
    ]
    for row in fric_table:
        md.append(
            f"| `{row['cfg_id']}` | `{row['cell']}` | ({row['tm_cfg_static']},{row['tm_cfg_dynamic']}) | "
            f"({row['add_trimesh_static']},{row['add_trimesh_dynamic']}) | {row['foot_L_pre_post']} | {row['foot_R_pre_post']} | "
            f"{row['non_foot_max_diff']} | {row['all_eq_precreate']} |"
        )

    md += [
        "",
        "## 2. Part I & III Core Reproduction & Same-Arm Fluctuation Calibration",
        "",
        "| Case | Source | Orig (S400 / old / new) | S400 Pass | fusion_s600 Fail Repro | Rep1→Rep2 / S400→fusion Outcomes | Same-Arm 1st Root/Pos Diff | Cross-Arm 1st Diff (pos/raw) |",
        "| --- | --- | --- | --- | --- | --- | --- | --- |",
    ]
    for e in part1_cases:
        def _fmt_runs(lst):
            return "; ".join(f"{'P' if x['passed'] else 'F('+x['fail_class']+':t'+str(x['term_step'])+')'}" for x in lst) if lst else "-"
        sa_diff = e.get("fusion_rep1_vs_rep2_focus", {})
        sa_h = e.get("fusion_rep1_vs_rep2_all16", {})
        xa = e.get("s400_vs_fusion_rep1_focus", {})
        d6_s = f" | old={_fmt_runs(e['runs']['deploy_s600'])}" if e["runs"]["deploy_s600"] else ""
        md.append(
            f"| `{e['case_id']}` (L{e['level']}) | `{e['source_cell']}` | {e['orig_s400']} / {e['orig_old_s600']} / {e['orig_fusion_s600']} | "
            f"{e['s400_pass_denom']} | **{e['fusion_repro_fail_denom']}** | "
            f"s400={_fmt_runs(e['runs']['s400'])}; fus={_fmt_runs(e['runs']['fusion_s600'])}{d6_s} | "
            f"r={sa_h.get('first_root_diff')}, pos={sa_diff.get('first_pos_gt1mm')} | "
            f"pos={xa.get('first_pos_gt1mm')}, raw={xa.get('first_raw_plan0_gt0.01rad')} |"
        )

    md += [
        "",
        "## 3. Part II Ground × Foot Mean × Asymmetry Factorial (All 5 Configs incl. `stairs_down`, Frozen `fusion_s600`)",
        "",
        "- `G0=(1.00,0.85)`, `G1=(0.65,0.50)`; `F0=(1.0,1.0)`, `F1=(0.625,0.625)`, `F2=(0.55,0.70)`, `G1F2_swap=(0.70,0.55)`.",
        "- Cells report target outcome(s) plus batch-16 / other-15 pass counts as side-effect control.",
        "",
    ]
    for c in CASES:
        cid = c["case_id"]
        finfo = factorial[cid]
        md.append(f"### `{cid}` (L{c['level']}, source=`{c['source_cell']}`, opposite=`{c['opp_fusion_s600']}`)")
        md.append("| Cell | Target Run Outcomes (dx / min_h / yaw_end / slip L,R) | Other-15 Pass (Surv) | Batch-16 Pass |")
        md.append("| --- | --- | --- | --- |")
        for cell in CELL_NAMES:
            cl = finfo["cells"].get(cell)
            if not cl:
                continue
            ts = "; ".join(
                f"{'PASS' if x['target']['passed'] else 'FAIL('+x['target']['fail_class']+':t'+str(x['target']['term_step'])+')'} "
                f"(dx={x['target']['dx_m']},h={x['target']['min_h']},yw={x['target']['yaw_end_deg']},sl={x['target']['slip_L']}/{x['target']['slip_R']})"
                for x in cl
            )
            os_ = "; ".join(f"{x['other_15_passed']}/15 ({x['other_15_survived']})" for x in cl)
            bs_ = "; ".join(f"{x['batch_passed_16']}/16" for x in cl)
            md.append(f"| `{cell}` | {ts} | {os_} | {bs_} |")
        md.append("")

    md += [
        "## 4. Offline Identical-Input Frozen-History Check",
        "",
    ]
    if offline and offline.get("files"):
        md.append("| Snapshot | src | ticks | self_parity raw/fus (rad) | s400↔fusion raw leg10 max (peak t) | s400↔deploy raw leg10 max | deploy↔fusion raw leg10 max |")
        md.append("| --- | --- | --- | --- | --- | --- | --- |")
        for stem, f in sorted(offline["files"].items()):
            sf = f["s400_vs_fusion_s600"]
            sd = f["s400_vs_deploy_s600"]
            df = f["deploy_s600_vs_fusion_s600"]
            md.append(
                f"| `{stem}` | {f['source_arm']} | {f['tick_range']} ({f['n_ticks']}) | "
                f"{f['self_parity_raw_max_rad']}/{f['self_parity_fused_max_rad']} ({f['self_parity_ok']}) | "
                f"{sf['raw_max_leg10_rad']} (t={sf['peak_tick']}) | {sd['raw_max_leg10_rad']} | {df['raw_max_leg10_rad']} |"
            )
    else:
        md.append("(not run yet)")

    md += ["", "## 5. Deep Causal Timelines (All 6 Cases: Critical Events + Pre-Failure Windows)", ""]
    for e in part1_cases:
        cid = e["case_id"]
        eid = e["env"]
        md.append(f"### `{cid}` (`{e['terrain']}` L{e['level']} env{eid}, `{e['source_cell']}`)")
        ce = e.get("critical_events", {})
        for arm_lbl in ("s400_rep1", "s400_rep2", "deploy_s600_rep1", "fusion_rep1", "fusion_rep2"):
            if arm_lbl in ce:
                md.append(f"- **`{arm_lbl}`**: `{json.dumps(ce[arm_lbl], ensure_ascii=False)}`")
        # Print window around fusion_rep1 failure (or end)
        f6_runs = _find_runs(e["cfg_id"], e["source_cell"], "fusion_s600")
        if f6_runs:
            pr = f6_runs[0][1]
            term_ev = ce.get("fusion_rep1", {}).get("term_event")
            t_end = term_ev["t"] if term_ev else (pr["focus_ticks"][str(eid)][-1]["t"] if pr["focus_ticks"][str(eid)] else 0)
            t_lo = max(0, t_end - 120)
            md.append(f"\n`fusion_rep1` window `t={t_lo}..{t_end}`:")
            md.extend(_timeline_md(pr, eid, t_lo, t_end, stride=10))
            if cid == "stairs_down_d6_env10":
                d6_runs = _find_runs(e["cfg_id"], e["source_cell"], "deploy_s600")
                if d6_runs:
                    d_term = ce.get("deploy_s600_rep1", {}).get("term_event")
                    dt_end = d_term["t"] if d_term else t_end
                    md.append(f"\n`deploy_s600_rep1` window `t={max(0, dt_end-120)}..{dt_end}`:")
                    md.extend(_timeline_md(d6_runs[0][1], eid, max(0, dt_end - 120), dt_end, stride=10))
        md.append("")

    md += [
        "## 6. Limitations & Method Notes",
        "- Effective PhysX pair friction (`PxCombineMode`) is unexposed by IsaacGym Python bindings and is NOT fabricated.",
        "- `sole_slip_proxy` is loaded (`>10N`) sole-center horizontal speed proxy, NOT true contact-point tangential slip.",
        "- `end_yaw`, `gravity` termination, and slip proxy are terminal/proxy signals, NOT assumed root causes without earlier temporal evidence.",
        "- All 6 target cases come from failure-selected historical seeds (`61224102..61224105`), NOT unseen validation.",
        "- No training, deployment change, baseline swap, or real-robot operation occurred during `fusion_diag`.",
        "",
    ]

    REPORT_MD.write_text("\n".join(md))
    print(f"FUSION_DIAG_ANALYSIS_OK probes={len(probes)} summary={sum_p} report={REPORT_MD}", flush=True)
    return summary


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out-dir", type=Path, default=OUT_DIR)
    ap.add_argument("--run-offline-gpu", action="store_true")
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--manifest", type=Path, default=None)
    args = ap.parse_args()
    if args.run_offline_gpu:
        run_offline_identical_input(args.out_dir.resolve(), device=args.device)
    analyze_all(args.out_dir.resolve(), run_manifest_path=args.manifest)


if __name__ == "__main__":
    main()
