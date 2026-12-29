#!/usr/bin/env python3
"""RSS 2027 Stage 2 Statistical Aggregator & Three-State Verdict Engine.

Computes exact preregistered geometry-level paired 95% bootstrap CIs (10,000
resamples over whole geometries, retaining all matched init seeds) and outputs
three-state verdicts (SUPPORTED / FALSIFIED / INCONCLUSIVE) for every single
item from the RSS-Stage1-Audit 49-day charter:
  - W1-W2: 30 held-out geometries x 4 seeds 2x2 factorial (Live30/Vis200 x
           Replan50/Chunk200) + BlendOff + Sparse NoReproj + Sparse OdomDrift
  - W3-W4: 60 matched snapshots (20 geoms x 3 phases) Difference-in-Differences
           D = (Fresh50 - NomReplay)|dist - (Fresh50 - NomReplay)|undist +
           NominalReplay vs OrigChunk + Horizon L2 disagreement (h=0..9)
  - W4-W5: 50 Hz Perceptive Residual Tracker vs Direct 50 Hz (T, -10 pp
           non-inferiority margin) and vs Locked 200 ms (R)
  - W6   : 3-seed x 30-scenario H2 closed-loop first-step completion time
           (vs 40 ms) & failed-start rate (vs 5 pp), plus 3-seed matched-aux
           regression (#8) and 3-seed shared-trajectory step-1 vs window-20 (#10)
  - W7   : Endpoint-matched Orin NX simulation delay replay + G1 hardware status
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import numpy as np


PROVENANCE_FIELDS = (
    "ckpt", "checkpoint", "checkpoint_sha256", "normalizer",
    "cfg_mode", "cfg_scale", "file_path",
)
_PROVENANCE_SKIP = {"rows", "audits", "replay_audit", "delay_ladder", "ladder"}


def _pick_existing(directory, names):
    for name in names:
        p = Path(directory) / name
        if p.is_file():
            return p
    return None


def _checkpoint_sha_instances(data):
    """Collect checkpoint SHA from top-level or nested identity provenance."""
    matches = []
    for key in ("checkpoint_sha256", "actual_ckpt_sha256"):
        if key in data:
            matches.append({"path": key, "value": data[key]})
    if matches:
        return matches
    identity = data.get("identity")
    if not isinstance(identity, dict):
        return matches

    def walk(obj, prefix, depth):
        if depth > 3 or not isinstance(obj, dict):
            return
        for k, v in obj.items():
            if k == "normalizer":
                continue
            if k in ("checkpoint_sha256", "actual_ckpt_sha256"):
                matches.append({"path": prefix + k, "value": v})
            elif isinstance(v, dict):
                walk(v, prefix + k + ".", depth + 1)

    walk(identity, "identity.", 0)
    return matches


def _field_instances(data, key):
    """Find recorded provenance occurrences, preferring top-level fields."""
    if key == "checkpoint_sha256":
        return _checkpoint_sha_instances(data)
    if key in data:
        return [{"path": key, "value": data[key]}]
    matches = []

    def walk(obj, prefix, depth):
        if depth > 3 or not isinstance(obj, dict):
            return
        for k, v in obj.items():
            if k in _PROVENANCE_SKIP:
                continue
            if k == key:
                matches.append({"path": prefix + k, "value": v})
            elif isinstance(v, dict):
                walk(v, prefix + k + ".", depth + 1)

    walk(data, "", 0)
    return matches


class ProvenanceAudit:
    """Collect checkpoints/config provenance from every loaded result JSON."""

    def __init__(self, expect_cfg_mode=None, expect_ckpt_substr=None, expect_ckpt_sha256=None):
        self.expect_cfg_mode = expect_cfg_mode
        self.expect_ckpt_substr = expect_ckpt_substr
        self.expect_ckpt_sha256 = expect_ckpt_sha256
        self.files = []
        self._by_source = {}

    def load_json(self, path, section, label, extra=None):
        path = Path(path)
        data = json.loads(path.read_text(encoding="utf-8"))
        self.record_json(path, section, label, data, extra=extra)
        return data

    def record_json(self, path, section, label, data, extra=None):
        source = str(Path(path))
        if source in self._by_source:
            return
        field_instances = {}
        missing = []
        direct = {}
        for key in PROVENANCE_FIELDS:
            inst = _field_instances(data, key)
            field_instances[key] = inst
            if not inst:
                missing.append(key)
            if inst:
                top = [x for x in inst if x["path"] == key]
                direct[key] = (top[0] if top else inst[0])["value"]
            else:
                direct[key] = None
        recorded_file_path = direct.get("file_path")
        entry = {
            "section": section,
            "label": label,
            "source_file": source,
            "schema": data.get("schema") if isinstance(data, dict) else None,
            "ckpt": direct.get("ckpt"),
            "checkpoint": direct.get("checkpoint"),
            "checkpoint_sha256": direct.get("checkpoint_sha256"),
            "normalizer": direct.get("normalizer"),
            "cfg_mode": direct.get("cfg_mode"),
            "cfg_scale": direct.get("cfg_scale"),
            "file_path": recorded_file_path if recorded_file_path is not None else source,
            "recorded_file_path": recorded_file_path,
            "missing_fields": missing,
            "field_instances": field_instances,
        }
        if extra:
            for k, v in extra.items():
                if v is not None:
                    entry[k] = v
        self.files.append(entry)
        self._by_source[source] = entry

    def _violations(self):
        violations = []
        for entry in self.files:
            base = {
                "file": entry["source_file"],
                "section": entry["section"],
                "label": entry["label"],
            }
            if self.expect_cfg_mode is not None:
                instances = entry["field_instances"].get("cfg_mode", [])
                values = [x["value"] for x in instances]
                if not instances:
                    violations.append(dict(
                        base, check="cfg_mode",
                        expected=self.expect_cfg_mode, actual=None,
                        reason="missing cfg_mode",
                    ))
                elif any(v != self.expect_cfg_mode for v in values):
                    violations.append(dict(
                        base, check="cfg_mode",
                        expected=self.expect_cfg_mode, actual=values,
                        reason="cfg_mode mismatch",
                    ))
            if self.expect_ckpt_substr is not None:
                instances = (
                    entry["field_instances"].get("ckpt", [])
                    + entry["field_instances"].get("checkpoint", [])
                )
                values = [x["value"] for x in instances]
                non_null = [v for v in values if v is not None]
                if not instances or not non_null:
                    violations.append(dict(
                        base, check="ckpt_substr",
                        expected=self.expect_ckpt_substr, actual=values,
                        reason="missing ckpt/checkpoint",
                    ))
                else:
                    matched = any(
                        isinstance(v, str) and self.expect_ckpt_substr in v
                        for v in non_null
                    )
                    bad = [
                        v for v in non_null
                        if not (isinstance(v, str) and self.expect_ckpt_substr in v)
                    ]
                    if not matched:
                        violations.append(dict(
                            base, check="ckpt_substr",
                            expected=self.expect_ckpt_substr, actual=values,
                            reason="checkpoint does not contain expected substring",
                        ))
                    elif bad:
                        violations.append(dict(
                            base, check="ckpt_substr",
                            expected=self.expect_ckpt_substr, actual=bad,
                            reason="some ckpt/checkpoint values do not contain expected substring",
                        ))
            if self.expect_ckpt_sha256 is not None:
                instances = entry["field_instances"].get("checkpoint_sha256", [])
                values = [x["value"] for x in instances]
                non_null = [v for v in values if v is not None]
                if not instances or not non_null:
                    violations.append(dict(
                        base, check="ckpt_sha256",
                        expected=self.expect_ckpt_sha256, actual=values,
                        reason="missing checkpoint_sha256",
                    ))
                else:
                    expected_lower = str(self.expect_ckpt_sha256).lower()
                    bad = [
                        v for v in non_null
                        if not (isinstance(v, str) and v.lower() == expected_lower)
                    ]
                    if bad:
                        violations.append(dict(
                            base, check="ckpt_sha256",
                            expected=self.expect_ckpt_sha256, actual=values,
                            reason="checkpoint_sha256 mismatch",
                        ))
        return violations

    def report(self):
        violations = self._violations()
        return {
            "schema": "rss2027_stage2_provenance_audit.v1",
            "expect_cfg_mode": self.expect_cfg_mode,
            "expect_ckpt_substr": self.expect_ckpt_substr,
            "expect_ckpt_sha256": self.expect_ckpt_sha256,
            "files": self.files,
            "all_clean": len(violations) == 0,
            "violations": violations,
        }


def _load_json(path, provenance, section, label, extra=None):
    if provenance is not None:
        return provenance.load_json(path, section, label, extra=extra)
    return json.loads(Path(path).read_text(encoding="utf-8"))


def paired_geometry_bootstrap(rows_a, rows_b, key="ascent_080", n_boot=10000, seed=20261229):
    """Whole-geometry paired bootstrap CI for mean(A - B) in percentage points."""
    by_geom_a, by_geom_b = {}, {}
    for r in rows_a:
        by_geom_a.setdefault(r["geom_id"], []).append(float(r[key]))
    for r in rows_b:
        by_geom_b.setdefault(r["geom_id"], []).append(float(r[key]))
    geoms = sorted(set(by_geom_a) & set(by_geom_b))
    if not geoms:
        return None
    pa = np.array([np.mean(by_geom_a[g]) for g in geoms], dtype=np.float64)
    pb = np.array([np.mean(by_geom_b[g]) for g in geoms], dtype=np.float64)
    diffs = (pa - pb) * 100.0  # percentage points per geometry
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(geoms), size=(n_boot, len(geoms)))
    boot = diffs[idx].mean(axis=1)
    lo, hi = np.percentile(boot, [2.5, 97.5])
    wins = int((diffs > 1e-9).sum())
    losses = int((diffs < -1e-9).sum())
    ties = len(geoms) - wins - losses
    return dict(
        n_geometries=len(geoms),
        rate_a_pct=round(float(pa.mean() * 100.0), 2),
        rate_b_pct=round(float(pb.mean() * 100.0), 2),
        diff_pp=round(float(diffs.mean()), 2),
        ci95_pp=[round(float(lo), 2), round(float(hi), 2)],
        geom_wins_losses_ties=[wins, losses, ties],
    )


def analyze_w1w2(res_dir, provenance=None):
    out = {}
    for fe in ("dense", "sparse"):
        d = res_dir / "w1w2"
        arms = {}
        for name in (
            "live30_replan50", "vis200_replan50", "vis200_replan50_blendoff",
            "live30_chunk200", "vis200_chunk200",
            "live30_chunk200_blendoff", "vis200_replan50_noreproj", "vis200_replan50_odomdrift",
        ):
            p = d / ("%s_%s.json" % (fe, name))
            if p.is_file():
                arms[name] = _load_json(
                    p, provenance, "w1w2", "%s:%s" % (fe, name),
                    extra={"frontend": fe, "arm": name},
                )
        if not arms:
            continue
        fe_out = dict(
            arms={
                k: dict(
                    passed=v["ascent_080_passed"],
                    total=v["total_trials"],
                    rate_pct=round(v["ascent_080_rate"] * 100.0, 2),
                    survived=v["survived"],
                    first_tread_support=v["first_tread_support"],
                    distinct_geoms=v["distinct_installed_geometries"],
                    unintended_revisions=sum(a["unintended_revisions"] for a in v["audits"]),
                    mean_replans=round(float(np.mean([a["plan_calls"] for a in v["audits"]])), 1),
                )
                for k, v in arms.items()
            },
            contrasts={},
        )
        if "vis200_replan50" in arms and "live30_chunk200" in arms:
            c = paired_geometry_bootstrap(arms["vis200_replan50"]["rows"], arms["live30_chunk200"]["rows"])
            lo, hi = c["ci95_pp"]
            if lo > 10.0:
                verdict = "SUPPORTED (substantial >+10 pp)"
            elif lo > 0.0:
                verdict = "SUPPORTED (>0 pp)"
            elif hi <= 0.0:
                verdict = "FALSIFIED"
            elif -5.0 <= lo and hi <= 5.0:
                verdict = "FALSIFIED (practical equivalence within +/-5 pp)"
            else:
                verdict = "INCONCLUSIVE"
            fe_out["contrasts"]["H1_delta_vis200_minus_chunk200"] = dict(c, verdict=verdict)

        if "live30_replan50" in arms and "vis200_replan50" in arms:
            fe_out["contrasts"]["vis_throttle_cost_live50_minus_vis200"] = paired_geometry_bootstrap(
                arms["live30_replan50"]["rows"], arms["vis200_replan50"]["rows"]
            )
        if "vis200_replan50_blendoff" in arms and "live30_chunk200_blendoff" in arms:
            c_bo = paired_geometry_bootstrap(arms["vis200_replan50_blendoff"]["rows"], arms["live30_chunk200_blendoff"]["rows"], seed=20261230)
            lo, hi = c_bo["ci95_pp"]
            v_bo = "SUPPORTED (substantial >+10 pp)" if lo > 10.0 else ("SUPPORTED (>0 pp)" if lo > 0.0 else ("FALSIFIED" if hi <= 0.0 else "INCONCLUSIVE"))
            fe_out["contrasts"]["H1_delta_blendoff_vis200_minus_chunk200"] = dict(c_bo, verdict=v_bo)
        if "vis200_replan50" in arms and "vis200_replan50_blendoff" in arms:
            fe_out["contrasts"]["blend_effect_on_minus_off_vis200_replan50"] = paired_geometry_bootstrap(
                arms["vis200_replan50"]["rows"], arms["vis200_replan50_blendoff"]["rows"], seed=20261231
            )
        if "live30_chunk200" in arms and "live30_chunk200_blendoff" in arms:
            fe_out["contrasts"]["blend_effect_on_minus_off_chunk200"] = paired_geometry_bootstrap(
                arms["live30_chunk200"]["rows"], arms["live30_chunk200_blendoff"]["rows"]
            )
        if "vis200_replan50" in arms and "vis200_replan50_noreproj" in arms:
            fe_out["contrasts"]["sparse_reproj_effect_on_minus_off"] = paired_geometry_bootstrap(
                arms["vis200_replan50"]["rows"], arms["vis200_replan50_noreproj"]["rows"]
            )
        if "vis200_replan50" in arms and "vis200_replan50_odomdrift" in arms:
            fe_out["contrasts"]["sparse_odom_drift_sensitivity"] = paired_geometry_bootstrap(
                arms["vis200_replan50"]["rows"], arms["vis200_replan50_odomdrift"]["rows"]
            )
        out[fe] = fe_out
    return out


def analyze_w3w4(res_dir, provenance=None):
    out = {}
    for fe in ("dense", "sparse"):
        p = _pick_existing(
            res_dir / "w3w4",
            ("%s_w3w4_branch_v3.json" % fe, "w3w4_%s.json" % fe),
        )
        if p is None:
            continue
        data = _load_json(
            p, provenance, "w3w4", fe, extra={"frontend": fe},
        )
        rows = data["rows"]
        # Aggregate per (disturbed, arm)
        summary = {}
        for dist in (False, True):
            for arm in ("OrigChunk", "NominalReplay", "Fresh50Hz"):
                sub = [r for r in rows if r["disturbed"] == dist and r["arm"] == arm]
                key = "%s_%s" % ("dist" if dist else "undist", arm)
                summary[key] = dict(
                    passed=sum(r["ascent_080"] for r in sub),
                    survived=sum(r["survived"] for r in sub),
                    alive_at_btick=sum(r.get("alive_at_btick", True) for r in sub),
                    alive_at_h10=sum(r.get("alive_at_h10", r["survived"]) for r in sub),
                    alive_at_h30=sum(r.get("alive_at_h30", r["survived"]) for r in sub),
                    total=len(sub),
                    rate_pct=round(100.0 * sum(r["ascent_080"] for r in sub) / max(1, len(sub)), 2),
                )

        # Geometry-level paired DiD:
        # D_g = (Fresh50 - NomReplay)|dist_g - (Fresh50 - NomReplay)|undist_g
        geoms = sorted({r["geom_id"] for r in rows})
        did_vals, nom_vs_orig_undist, nom_vs_orig_dist, fresh_vs_nom_dist = [], [], [], []
        for g in geoms:
            def rate(d, a):
                sub = [r["ascent_080"] for r in rows if r["geom_id"] == g and r["disturbed"] == d and r["arm"] == a]
                return float(np.mean(sub)) * 100.0
            d_dist = rate(True, "Fresh50Hz") - rate(True, "NominalReplay")
            d_und = rate(False, "Fresh50Hz") - rate(False, "NominalReplay")
            did_vals.append(d_dist - d_und)
            fresh_vs_nom_dist.append(d_dist)
            nom_vs_orig_undist.append(rate(False, "NominalReplay") - rate(False, "OrigChunk"))
            nom_vs_orig_dist.append(rate(True, "NominalReplay") - rate(True, "OrigChunk"))

        def boot_ci(arr, seed):
            a = np.asarray(arr, dtype=np.float64)
            rng = np.random.default_rng(seed)
            idx = rng.integers(0, len(a), size=(10000, len(a)))
            b = a[idx].mean(axis=1)
            lo, hi = np.percentile(b, [2.5, 97.5])
            return dict(mean_pp=round(float(a.mean()), 2), ci95_pp=[round(float(lo), 2), round(float(hi), 2)])

        did_ci = boot_ci(did_vals, 3001)
        pred_und = boot_ci(nom_vs_orig_undist, 3002)
        pred_dist = boot_ci(nom_vs_orig_dist, 3003)
        fb_dist = boot_ci(fresh_vs_nom_dist, 3004)

        lo, hi = did_ci["ci95_pp"]
        if lo > 10.0:
            did_verdict = "SUPPORTED (substantial feedback DiD >+10 pp)"
        elif lo > 0.0:
            did_verdict = "SUPPORTED (independent feedback DiD >0 pp)"
        elif hi <= 0.0:
            did_verdict = "FALSIFIED (no disturbance-specific feedback DiD)"
        else:
            did_verdict = "INCONCLUSIVE"

        # First corrective latency ticks (Fresh50Hz disturbed)
        lat_ticks = [
            r["first_corr_latency_ticks"] for r in rows
            if r["disturbed"] and r["arm"] == "Fresh50Hz" and r["first_corr_latency_ticks"] >= 0
        ]
        out[fe] = dict(
            schema=data.get("schema"),
            num_geometries=len(geoms),
            phases=data["phases"],
            horizon_disagreement=data["horizon_disagreement"],
            replay_audit=data.get("replay_audit", []),
            arm_summary=summary,
            DiD_feedback=dict(did_ci, verdict=did_verdict),
            fresh_minus_nom_disturbed=fb_dist,
            nom_replay_minus_orig_chunk_undist=pred_und,
            nom_replay_minus_orig_chunk_dist=pred_dist,
            first_corr_latency_ms_median=round(float(np.median(lat_ticks) * 20.0), 1) if lat_ticks else None,
            first_corr_detected_count=len(lat_ticks),
        )
    return out


def analyze_w4w5(res_dir, provenance=None):
    out = {}
    for fe in ("dense", "sparse"):
        tp = _pick_existing(
            res_dir / "w4w5",
            ("%s_eval_heldout.json" % fe, "tracker_%s_heldout.json" % fe),
        )
        if tp is None:
            continue
        tr = _load_json(
            tp, provenance, "w4w5", fe, extra={"frontend": fe},
        )
        fe_out = dict(
            param_count=tr["param_count"],
            dev_r2_live_rate_pct=round(tr["dev_r2_live_rate"] * 100.0, 2),
            dev_r2_vis200_rate_pct=round(tr["dev_r2_vis200_rate"] * 100.0, 2),
        )
        for cond, direct_name, chunk_name in (
            ("live30", "live30_replan50", "live30_chunk200"),
            ("vis200", "vis200_replan50", "vis200_chunk200"),
        ):
            tr_arm = tr[cond]
            c_out = dict(
                tracker_passed=tr_arm["ascent_080_passed"],
                tracker_total=tr_arm["total_trials"],
                tracker_rate_pct=round(tr_arm["ascent_080_rate"] * 100.0, 2),
                generator_hz=tr_arm["generator_calls_per_s"],
                tracker_hz=tr_arm["tracker_calls_per_s"],
                gen_ms_p50=tr_arm["gen_ms_p50"],
                tracker_ms_p50=tr_arm["tracker_ms_p50"],
                total_ms_p50=tr_arm["total_ms_p50"],
                total_ms_p95=tr_arm["total_ms_p95"],
                deadline_miss_20ms_rate=tr_arm["deadline_miss_20ms_rate"],
                intermediate_ticks_revised_pct=round(tr_arm["intermediate_ticks_revised_fraction"] * 100.0, 2),
            )
            p_dir = res_dir / "w1w2" / ("%s_%s.json" % (fe, direct_name))
            p_chk = res_dir / "w1w2" / ("%s_%s.json" % (fe, chunk_name))
            if p_dir.is_file():
                d_arm = _load_json(
                    p_dir, provenance, "w1w2", "%s:%s" % (fe, direct_name),
                    extra={"frontend": fe, "arm": direct_name},
                )
                T = paired_geometry_bootstrap(tr_arm["rows"], d_arm["rows"], seed=4001)
                lo, hi = T["ci95_pp"]
                if lo > -10.0:
                    t_verdict = "NON-INFERIOR (lower 95% CI > -10 pp)"
                elif hi < -10.0:
                    t_verdict = "INFERIOR (upper 95% CI < -10 pp)"
                else:
                    t_verdict = "INCONCLUSIVE (CI crosses -10 pp)"
                c_out["T_tracker_minus_direct50"] = dict(T, verdict=t_verdict)
            if p_chk.is_file():
                ch_arm = _load_json(
                    p_chk, provenance, "w1w2", "%s:%s" % (fe, chunk_name),
                    extra={"frontend": fe, "arm": chunk_name},
                )
                R = paired_geometry_bootstrap(tr_arm["rows"], ch_arm["rows"], seed=4002)
                lo, hi = R["ci95_pp"]
                if lo > 0.0:
                    r_verdict = "RECOVERED (>0 pp vs locked chunk)"
                elif hi <= 0.0:
                    r_verdict = "NOT_RECOVERED (<=0 pp)"
                else:
                    r_verdict = "INCONCLUSIVE"
                c_out["R_tracker_minus_chunk200"] = dict(R, verdict=r_verdict)
            fe_out[cond] = c_out
        out[fe] = fe_out
    bt_path = _pick_existing(
        res_dir / "w4w5",
        ("batch1_timing_r8v3.json", "batch1_timing.json"),
    )
    if bt_path is not None:
        out["batch1_timing"] = _load_json(
            bt_path, provenance, "w4w5", "batch1_timing",
        )
    return out


def analyze_w6(res_dir):
    out = dict(h2_closed_loop_starts={}, stairs_3seed_ablations={})
    seeds = (20261202, 20261203, 20261204)

    # 1. H2 closed-loop starts across 3 seeds x 30 scenarios
    sdir = res_dir / "w6_eval" / "starts"
    loaded = {}
    for recipe in ("separated", "shared_null", "zero_fill", "det_reg_matched_aux"):
        per_seed = {}
        for sd in seeds:
            p = sdir / ("%s_s%d.json" % (recipe, sd))
            if p.is_file():
                per_seed[sd] = json.loads(p.read_text())
        if per_seed:
            loaded[recipe] = per_seed
            out["h2_closed_loop_starts"][recipe] = dict(
                seeds=list(per_seed.keys()),
                per_seed_rmt_ms={str(k): round(v["restricted_mean_time_s"] * 1000.0, 1) for k, v in per_seed.items()},
                per_seed_fail_pct={str(k): round(v["failed_start_rate"] * 100.0, 2) for k, v in per_seed.items()},
                mean_rmt_ms=round(float(np.mean([v["restricted_mean_time_s"] * 1000.0 for v in per_seed.values()])), 1),
                mean_fail_pct=round(float(np.mean([v["failed_start_rate"] * 100.0 for v in per_seed.values()])), 2),
                mean_false_pre_pct=round(float(np.mean([v["false_start_rate"] * 100.0 for v in per_seed.values()])), 2),
            )

    # Hierarchical paired CIs: baseline - separated (positive = separated is faster / fewer failed starts)
    if "separated" in loaded:
        comps = {}
        for base_name in ("shared_null", "zero_fill"):
            if base_name not in loaded:
                continue
            common_seeds = sorted(set(loaded["separated"]) & set(loaded[base_name]))
            # Matrix shape (S, 30)
            rmt_diffs, fail_diffs = [], []
            per_seed_summary = {}
            for sd in common_seeds:
                ra = loaded["separated"][sd]["rows"]
                rb = loaded[base_name][sd]["rows"]
                dt = np.array([(b["restricted_time_s"] - a["restricted_time_s"]) * 1000.0 for a, b in zip(ra, rb)])
                df = np.array([(float(b["failed_start"]) - float(a["failed_start"])) * 100.0 for a, b in zip(ra, rb)])
                rmt_diffs.append(dt)
                fail_diffs.append(df)
                per_seed_summary[str(sd)] = dict(
                    rmt_gain_ms=round(float(dt.mean()), 1),
                    fail_reduction_pp=round(float(df.mean()), 2),
                )
            rmt_mat = np.stack(rmt_diffs, axis=0)   # (S, 30)
            fail_mat = np.stack(fail_diffs, axis=0) # (S, 30)
            # Paired scenario-cluster bootstrap averaged over training seeds
            rng = np.random.default_rng(6001)
            sc_idx = rng.integers(0, rmt_mat.shape[1], size=(10000, rmt_mat.shape[1]))
            b_rmt = rmt_mat[:, sc_idx].mean(axis=(0, 2))
            b_fail = fail_mat[:, sc_idx].mean(axis=(0, 2))
            r_lo, r_hi = np.percentile(b_rmt, [2.5, 97.5])
            f_lo, f_hi = np.percentile(b_fail, [2.5, 97.5])
            comps["%s_minus_separated" % base_name] = dict(
                per_seed=per_seed_summary,
                rmt_gain_ms=round(float(rmt_mat.mean()), 1),
                rmt_ci95_ms=[round(float(r_lo), 1), round(float(r_hi), 1)],
                fail_reduction_pp=round(float(fail_mat.mean()), 2),
                fail_ci95_pp=[round(float(f_lo), 2), round(float(f_hi), 2)],
                meets_40ms_threshold=bool(r_lo > 40.0),
                meets_5pp_threshold=bool(f_lo > 5.0),
            )
        out["h2_closed_loop_starts"]["contrasts"] = comps

    # 2. 3-seed held-out 30-geometry stairs for matched-aux regression (#8) & step-1 recovery (#10)
    stdir = res_dir / "w6_eval" / "stairs"
    st_loaded = {}
    for recipe in ("separated", "det_reg_matched_aux", "recovery_step1", "shared_null", "zero_fill"):
        per_seed = {}
        for sd in seeds:
            p = stdir / ("%s_s%d.json" % (recipe, sd))
            if p.is_file():
                per_seed[sd] = json.loads(p.read_text())
        if per_seed:
            st_loaded[recipe] = per_seed
            out["stairs_3seed_ablations"][recipe] = dict(
                seeds=list(per_seed.keys()),
                per_seed_pass={str(k): "%d/%d" % (v["ascent_080_passed"], v["total_trials"]) for k, v in per_seed.items()},
                per_seed_rate_pct={str(k): round(v["ascent_080_rate"] * 100.0, 2) for k, v in per_seed.items()},
                mean_rate_pct=round(float(np.mean([v["ascent_080_rate"] * 100.0 for v in per_seed.values()])), 2),
            )

    if "separated" in st_loaded:
        st_comps = {}
        for other in ("det_reg_matched_aux", "recovery_step1"):
            if other not in st_loaded:
                continue
            common_seeds = sorted(set(st_loaded["separated"]) & set(st_loaded[other]))
            all_a, all_b = [], []
            per_seed_d = {}
            for sd in common_seeds:
                ra = st_loaded["separated"][sd]["rows"]
                rb = st_loaded[other][sd]["rows"]
                all_a.extend(ra)
                all_b.extend(rb)
                per_seed_d[str(sd)] = round((st_loaded["separated"][sd]["ascent_080_rate"] - st_loaded[other][sd]["ascent_080_rate"]) * 100.0, 2)
            c = paired_geometry_bootstrap(all_a, all_b, seed=6100)
            st_comps["separated_minus_%s" % other] = dict(c, per_seed_diff_pp=per_seed_d)
        out["stairs_3seed_ablations"]["contrasts"] = st_comps

    sw2_dir = res_dir / "w6_eval" / "starts_wave2_sustained"
    if sw2_dir.is_dir():
        sw2 = {}
        for p in sorted(sw2_dir.glob("*.json")):
            d = json.loads(p.read_text())
            sw2[p.stem] = dict(
                rmt_ms=round(d["restricted_mean_time_s"] * 1000.0, 1),
                failed_start_pct=round(d["failed_start_rate"] * 100.0, 2),
                false_start_sustained_pct=round(d.get("false_start_sustained_rate", 0.0) * 100.0, 2),
                false_start_1tick_pct=round(d["false_start_rate"] * 100.0, 2),
                survived=d["survived"],
            )
        out["wave2_sustained_starts"] = sw2
    return out


def analyze_w7(res_dir, provenance=None):
    p = _pick_existing(
        res_dir / "w7",
        ("w7_r8v3_delay_curve.json", "w7_endpoint_sim_replay.json"),
    )
    if p is None:
        return None
    d = _load_json(p, provenance, "w7", "w7")
    ladder = d.get("delay_ladder", d.get("ladder", []))
    return dict(
        simulation_replay=d.get("simulation_replay"),
        physical_actuated_latency_verified=d.get("physical_actuated_latency_verified"),
        compute_deadline_miss_20ms_rate=d.get("compute_deadline_miss_20ms_rate"),
        ladder=[
            {k: v for k, v in row.items() if k != "rows"}
            for row in ladder
        ],
    )


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--results-dir", type=Path, required=True)
    p.add_argument("--output-json", type=Path, required=True)
    p.add_argument("--expect-cfg-mode", type=str, default=None)
    p.add_argument("--expect-ckpt-substr", type=str, default=None)
    p.add_argument("--expect-ckpt-sha256", type=str, default=None)
    args = p.parse_args()

    provenance = ProvenanceAudit(
        expect_cfg_mode=args.expect_cfg_mode,
        expect_ckpt_substr=args.expect_ckpt_substr,
        expect_ckpt_sha256=args.expect_ckpt_sha256,
    )
    summary = dict(
        schema="rss2027_stage2_master_summary.v1",
        w1w2=analyze_w1w2(args.results_dir, provenance),
        w3w4=analyze_w3w4(args.results_dir, provenance),
        w4w5=analyze_w4w5(args.results_dir, provenance),
        w6=analyze_w6(args.results_dir),
        w7=analyze_w7(args.results_dir, provenance),
        provenance_audit=provenance.report(),
    )
    args.output_json.parent.mkdir(parents=True, exist_ok=True)
    args.output_json.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
