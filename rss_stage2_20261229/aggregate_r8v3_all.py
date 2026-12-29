#!/usr/bin/env python3
"""Aggregate R8-v3 unified evaluation JSON results and audit provenance.

Observed input schemas (verified on hiking-gpu small JSON files, 2026-12-29):

* eval_fixed/straight64/reports/*.bc_eval.json and
  eval_blind/straight64/reports/*.blind_eval.json (bc_eval.build_report):
  top-level counts{passed,survived,exited,original_pass,n,...}, fraction,
  above_90, levels, n, scenario, identity{student,normalizer,runtime},
  actual_ckpt_sha256, normalizer_sha256, command, rows.
* eval_fixed/native6/<terrain>/result.json, eval_8task_*/<terrain>/result.json,
  eval_blind/native6/<terrain>/result.json (rt_eval_native6.run_terrain):
  top-level terrain, delay_ms, delay_substeps, vx, episodes, survived, passed,
  pass_rate, rows, identity{actual_ckpt_sha256, normalizer_sha256,
  adapter_cfg_mode, checkpoint_path, normalizer_path, matches_*}, seed.
* eval_fixed/fault64 reports use bc_eval.build_fault_report: counts carries
  recovered/passed/failed/survived/observed/continued and top-level recovered,
  continued, survived, observed, pose_summary.
* turn8_793 / turn8_993 / blind turn16 reports use bc_eval-style counts,
  fraction (sometimes computed from counts/n), levels, rows, identity; 993
  reports also carry ticks=993, seed, protocol.
* results_r8v3/w1w2/*.json carry schema, arm_name, frontend,
  checkpoint_sha256, cfg_mode, cfg_scale, total_trials, ascent_080_passed,
  ascent_080_rate, survived, first_tread_support, audits, rows.
* --stage2-master is the stage2_analyze.py master summary
  (schema rss2027_stage2_master_summary.v1) with w1w2, w3w4, w4w5, w6, w7.
  Its contrasts carry 95% CIs (ci95_pp / ci95_ms); Wilson CIs are added for
  simple pass rates that the master reports without CIs.

The script is deliberately tolerant of partial local syncs: missing or malformed
JSON entries are recorded in audit_checks instead of aborting.  It never reads
trajectory arrays (.npz/.npy) or writes anywhere except --out-json.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple

EXPECTED_CHECKPOINT_SHA256 = "bcbc179f7fd6508e4962602e904500a22d25bf966d35e9a7579624240291058b"
EXPECTED_NORMALIZER_SHA256 = "0dc690c0501982168f4c254b1d5e09692f167c7c3eeca09ffb55f8bca4eb4430"
EXPECTED_CHECKPOINT_PATH = (
    "/data/g1_stairs_work/r8_20261225/directpolicy_r8_v3_frozen/student_final.pt"
)
EXPECTED_CHECKPOINT_PATH_SUFFIX = "/directpolicy_r8_v3_frozen/student_final.pt"
EXPECTED_NORMALIZER_PATH = "/data/g1_stairs_work/r8_20261225/retrain/data/normalizer.json"
EXPECTED_NORMALIZER_PATH_SUFFIX = "/retrain/data/normalizer.json"

NATIVE6_TERRAINS = (
    "flat",
    "stairs_up",
    "slopes",
    "gap",
    "low_platforms",
    "stepping_stones_columns",
)
TASK_8_TERRAINS_20MS = (
    "flat",
    "gap",
    "slopes",
    "stairs_up",
    "stairs_down",
    "low_platforms",
    "low_platforms_single",
    "stepping_stones_columns",
)
TASK_8_TERRAINS_30MS_NATIVE = NATIVE6_TERRAINS
TASK_8_TERRAINS_30MS_EXTRA = ("stairs_down", "low_platforms_single")
TASK_8_TERRAINS_30MS = TASK_8_TERRAINS_30MS_NATIVE + TASK_8_TERRAINS_30MS_EXTRA
STAGE2_RAW_DIRS = ("w1w2", "w3w4", "w4w5", "w7")

_REPORT_EXCLUDE_NAMES = {
    "config.json",
    "command_audit.json",
    "friction_audit.json",
    "adapter_identity.json",
    "acceptance.json",
    "course.json",
    "field.json",
    "longS.field.json",
}


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def clean_json(value: Any) -> Any:
    """Replace non-finite floats so output remains strict JSON."""
    if isinstance(value, float):
        return value if math.isfinite(value) else None
    if isinstance(value, dict):
        return {str(k): clean_json(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [clean_json(v) for v in value]
    return value


def wilson_ci95_pct(k: Any, n: Any) -> Optional[List[float]]:
    if not isinstance(k, (int, float)) or not isinstance(n, (int, float)) or n <= 0:
        return None
    k = float(k)
    n = float(n)
    if k < 0 or k > n:
        return None
    z = 1.96
    p = k / n
    denom = 1.0 + z * z / n
    center = (p + z * z / (2.0 * n)) / denom
    half = z * math.sqrt((p * (1.0 - p) + z * z / (4.0 * n)) / n) / denom
    return [round(100.0 * max(0.0, center - half), 2),
            round(100.0 * min(1.0, center + half), 2)]


def first_not_none(*values: Any) -> Any:
    for value in values:
        if value is not None:
            return value
    return None


def read_json(path: Path) -> Tuple[Optional[Any], Optional[str], Optional[str]]:
    """Return (data, sha256, error) without raising for missing/bad JSON."""
    if not path.is_file():
        return None, None, "missing"
    try:
        digest = sha256_file(path)
        data = json.loads(path.read_text(encoding="utf-8"))
        return data, digest, None
    except Exception as exc:  # malformed/partially synced JSON must not abort audit
        return None, None, "%s: %s" % (type(exc).__name__, exc)


def _rel_display(path: Path, root: Path) -> str:
    try:
        return path.resolve().relative_to(root.resolve()).as_posix()
    except ValueError:
        return path.as_posix()


def resolve_eval_roots(eval_root: Path) -> Tuple[Path, str]:
    """Return (frozen_root, display_prefix relative to eval_root)."""
    candidates = [
        eval_root / "directpolicy_r8_v3_frozen",
        eval_root,
        eval_root / "r8_20261225" / "directpolicy_r8_v3_frozen",
    ]
    chosen = None
    for cand in candidates:
        if (cand / "eval_fixed").is_dir() or (cand / "eval_blind").is_dir() or (cand / "eval_8task_20ms").is_dir():
            chosen = cand
            break
    if chosen is None:
        if (eval_root / "directpolicy_r8_v3_frozen").exists():
            chosen = eval_root / "directpolicy_r8_v3_frozen"
        else:
            chosen = eval_root / "directpolicy_r8_v3_frozen"
    try:
        prefix = chosen.resolve().relative_to(eval_root.resolve()).as_posix()
    except ValueError:
        prefix = "directpolicy_r8_v3_frozen"
    return chosen, prefix


def resolve_stage2_raw_root(eval_root: Path) -> Optional[Tuple[Path, str]]:
    candidates = [
        eval_root / "results_r8v3",
        eval_root / "rss_stage2_20261229" / "results_r8v3",
    ]
    for cand in candidates:
        if cand.is_dir():
            try:
                rel = cand.resolve().relative_to(eval_root.resolve()).as_posix()
            except ValueError:
                rel = "results_r8v3"
            return cand, rel
    return None


def extract_identity(data: Dict[str, Any]) -> Dict[str, Any]:
    raw_identity = data.get("identity")
    identity: Dict[str, Any] = raw_identity if isinstance(raw_identity, dict) else {}
    raw_student = identity.get("student")
    student: Dict[str, Any] = raw_student if isinstance(raw_student, dict) else {}
    raw_normalizer = identity.get("normalizer")
    normalizer: Dict[str, Any] = raw_normalizer if isinstance(raw_normalizer, dict) else {}
    raw_runtime = identity.get("runtime")
    runtime: Dict[str, Any] = raw_runtime if isinstance(raw_runtime, dict) else {}

    ckpt_sha = first_not_none(
        data.get("actual_ckpt_sha256"),
        runtime.get("actual_ckpt_sha256"),
        identity.get("actual_ckpt_sha256"),
        data.get("actor_sha256"),
        student.get("sha256"),
        data.get("student_sha256"),
        identity.get("checkpoint_sha256"),
        data.get("checkpoint_sha256"),
    )
    norm_sha = first_not_none(
        data.get("normalizer_sha256"),
        normalizer.get("sha256"),
        identity.get("normalizer_sha256"),
        data.get("r8v2_normalizer_sha256"),
        runtime.get("normalizer_sha256"),
    )

    ckpt_paths: List[str] = []
    norm_paths: List[str] = []
    for value in (
        data.get("student"),
        data.get("actor_checkpoint"),
        data.get("checkpoint"),
        identity.get("checkpoint_path"),
        identity.get("student_path"),
        student.get("path"),
        runtime.get("actor_checkpoint"),
        runtime.get("checkpoint_path"),
    ):
        if isinstance(value, str) and value and value not in ckpt_paths:
            ckpt_paths.append(value)
    for value in (
        data.get("normalizer"),
        identity.get("normalizer_path"),
        normalizer.get("path"),
        runtime.get("normalizer_path"),
    ):
        if isinstance(value, str) and value and value not in norm_paths:
            norm_paths.append(value)

    cfg_values: Dict[str, Any] = {}
    cfg_scale_values: Dict[str, Any] = {}
    for label, value in (
        ("top.cfg_mode", data.get("cfg_mode")),
        ("identity.runtime.cfg_mode", runtime.get("cfg_mode")),
        ("identity.runtime.adapter_cfg_mode", runtime.get("adapter_cfg_mode")),
        ("identity.adapter_cfg_mode", identity.get("adapter_cfg_mode")),
        ("top.adapter_cfg_mode", data.get("adapter_cfg_mode")),
    ):
        if value is not None:
            cfg_values[label] = value
    for label, value in (
        ("top.cfg_scale", data.get("cfg_scale")),
        ("identity.runtime.cfg_scale", runtime.get("cfg_scale")),
        ("identity.runtime.adapter_cfg_scale", runtime.get("adapter_cfg_scale")),
        ("identity.adapter_cfg_scale", identity.get("adapter_cfg_scale")),
        ("top.adapter_cfg_scale", data.get("adapter_cfg_scale")),
    ):
        if value is not None:
            cfg_scale_values[label] = value

    flags: Dict[str, bool] = {}
    for label, value in (
        ("model_identity_matches", data.get("model_identity_matches")),
        ("matches_student", identity.get("matches_student")),
        ("matches_normalizer", identity.get("matches_normalizer")),
        ("matches_checkpoint_file", identity.get("matches_checkpoint_file")),
        ("matches_normalizer_file", identity.get("matches_normalizer_file")),
        ("matches_normalizer_fields", identity.get("matches_normalizer_fields")),
        ("matches_ema_weights", identity.get("matches_ema_weights")),
    ):
        if isinstance(value, bool):
            flags[label] = value

    return dict(
        checkpoint_sha256=ckpt_sha,
        normalizer_sha256=norm_sha,
        checkpoint_paths=ckpt_paths,
        normalizer_paths=norm_paths,
        cfg_mode_values=cfg_values,
        cfg_scale_values=cfg_scale_values,
        identity_flags=flags,
    )


def _derive_levels(rows: Any) -> Optional[Dict[str, Any]]:
    if not isinstance(rows, list) or not rows:
        return None
    levels: Dict[str, Dict[str, Any]] = {}
    for row in rows:
        if not isinstance(row, dict) or "level" not in row:
            continue
        key = str(row["level"])
        d = levels.setdefault(key, dict(passed=0, survived=0, n=0))
        d["passed"] += int(bool(row.get("passed")))
        d["survived"] += int(bool(row.get("survived")))
        d["n"] += 1
    return levels or None


def summarize_eval_json(data: Dict[str, Any], source: str) -> Dict[str, Any]:
    rows = data.get("rows") if isinstance(data.get("rows"), list) else []
    counts = data.get("counts") if isinstance(data.get("counts"), dict) else {}
    identity = extract_identity(data)
    n = first_not_none(data.get("n"), counts.get("n"), data.get("episodes"), len(rows) if rows else None)
    passed = first_not_none(counts.get("passed"), data.get("passed"), counts.get("recovered"), data.get("recovered"))
    survived = first_not_none(counts.get("survived"), data.get("survived"))
    exited = first_not_none(counts.get("exited"), data.get("exited"))
    original_pass = first_not_none(counts.get("original_pass"), data.get("original_pass"))
    fraction = first_not_none(data.get("fraction"), data.get("pass_rate"))
    if fraction is None and n not in (None, 0) and passed is not None:
        fraction = float(passed) / float(n)
    above_90 = data.get("above_90")
    if not isinstance(above_90, bool):
        if n not in (None, 0) and passed is not None:
            above_90 = bool(10 * int(passed) > 9 * int(n))
        else:
            above_90 = None

    out: Dict[str, Any] = {
        "source": source,
        "name": data.get("name"),
        "protocol": data.get("protocol"),
        "scenario": data.get("scenario"),
        "terrain": data.get("terrain"),
        "n": n,
        "passed": passed,
        "survived": survived,
        "exited": exited,
        "original_pass": original_pass,
        "fraction": fraction,
        "pass_rate_pct": round(100.0 * float(fraction), 2) if isinstance(fraction, (int, float)) else None,
        "pass_rate_wilson_ci95_pct": wilson_ci95_pct(passed, n),
        "above_90": above_90,
        "levels": data.get("levels") if isinstance(data.get("levels"), dict) else _derive_levels(rows),
        "rows_count": len(rows),
    }
    for key in (
        "delay_ms",
        "delay_substeps",
        "vx",
        "vx_rmse",
        "max_excess_deg",
        "knee_max_dq",
        "median_dx_m",
        "seed",
        "ticks",
        "start",
        "min_edge_margin",
        "official_acceptance",
        "official_acceptance_supplement",
        "development_probe",
        "acceptance_metric",
        "recovered",
        "continued",
        "observed",
    ):
        if key in data:
            out[key] = data[key]
    if "delay_ms" not in out:
        runtime_identity = data.get("identity", {}).get("runtime", {}) if isinstance(data.get("identity"), dict) else {}
        if isinstance(runtime_identity, dict) and "delay_ms" in runtime_identity:
            out["delay_ms"] = runtime_identity["delay_ms"]
    if counts:
        out["counts"] = counts
    command = data.get("command")
    if isinstance(command, dict):
        out["command_summary"] = {
            k: v for k, v in command.items()
            if isinstance(v, (int, float, bool, str)) or v is None
        }
    out["identity"] = {
        "checkpoint_sha256": identity["checkpoint_sha256"],
        "normalizer_sha256": identity["normalizer_sha256"],
        "checkpoint_paths": identity["checkpoint_paths"],
        "normalizer_paths": identity["normalizer_paths"],
        "cfg_mode_values": identity["cfg_mode_values"],
    }
    return out


def find_best_report_json(dir_path: Path, preferred_substrings: Sequence[str] = ()) -> Optional[Path]:
    if not dir_path.is_dir():
        return None
    best: Optional[Tuple[int, str, Path]] = None
    for path in sorted(dir_path.rglob("*.json")):
        name_l = path.name.lower()
        if name_l in {x.lower() for x in _REPORT_EXCLUDE_NAMES}:
            continue
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
        except Exception:
            continue
        if not isinstance(data, dict):
            continue
        score = 0
        if name_l.endswith(".bc_eval.json") or name_l.endswith(".blind_eval.json"):
            score += 50
        if any(sub.lower() in name_l for sub in preferred_substrings):
            score += 30
        if "reports" in path.parts:
            score += 20
        if "runs" in path.parts:
            score -= 15
        if isinstance(data.get("counts"), dict):
            score += 30
        if isinstance(data.get("rows"), list):
            score += 10
        if data.get("n") is not None or data.get("episodes") is not None:
            score += 5
        if data.get("passed") is not None:
            score += 5
        if "scenario" in data:
            score += 5
        if score <= 0:
            continue
        key = (score, -len(path.as_posix()), path)
        if best is None or key[:2] > best[:2]:
            best = key
    return best[2] if best is not None else None


class Collector:
    def __init__(self, eval_root: Path, stage2_master: Path):
        self.eval_root = eval_root
        self.stage2_master = stage2_master
        self.frozen_root, self.frozen_prefix = resolve_eval_roots(eval_root)
        self.records: List[Dict[str, Any]] = []
        self.missing: List[Dict[str, Any]] = []
        self.load_errors: List[Dict[str, Any]] = []
        self._summary_cache: Dict[str, Dict[str, Any]] = {}

    def display(self, path: Path) -> str:
        return _rel_display(path, self.eval_root)

    def missing_item(self, path_display: str, suite: str, optional: bool, reason: str = "missing file") -> None:
        self.missing.append(dict(path=path_display, suite=suite, optional=optional, reason=reason))

    def load_report(self, path: Optional[Path], suite: str, display_expected: str,
                    expected_n: Optional[int], expected_delay_ms: Optional[int],
                    optional: bool = False, require_identity: bool = True,
                    preferred_substrings: Sequence[str] = ()) -> Optional[Dict[str, Any]]:
        if path is None:
            self.missing_item(display_expected, suite, optional)
            return None
        cache_key = path.resolve().as_posix()
        cached = self._summary_cache.get(cache_key)
        if cached is not None:
            return cached
        data, digest, err = read_json(path)
        path_display = self.display(path)
        if err:
            if err == "missing":
                self.missing_item(display_expected, suite, optional)
            else:
                self.load_errors.append(dict(path=path_display, suite=suite, error=err))
                self.missing_item(display_expected, suite, optional, reason="unreadable/invalid JSON: %s" % err)
            return None
        if not isinstance(data, dict):
            self.load_errors.append(dict(path=path_display, suite=suite, error="top-level JSON is not an object"))
            self.missing_item(display_expected, suite, optional, reason="invalid JSON schema")
            return None
        summary = summarize_eval_json(data, path_display)
        identity = extract_identity(data)
        record = dict(
            path=path_display,
            suite=suite,
            optional=optional,
            require_identity=require_identity,
            expected_n=expected_n,
            expected_delay_ms=expected_delay_ms,
            summary=summary,
            identity=identity,
            sha256=digest,
        )
        self.records.append(record)
        self._summary_cache[cache_key] = summary
        return summary

    def discover_and_load(self, dir_path: Path, suite: str, display_dir: str,
                          expected_n: Optional[int], expected_delay_ms: Optional[int],
                          optional: bool = False, require_identity: bool = True,
                          preferred_substrings: Sequence[str] = ()) -> Optional[Dict[str, Any]]:
        path = find_best_report_json(dir_path, preferred_substrings)
        if path is None:
            self.missing_item(display_dir + "/reports/*_eval.json (or report JSON)", suite, optional,
                              reason="no report JSON found")
            return None
        return self.load_report(path, suite, self.display(path), expected_n, expected_delay_ms,
                                optional=optional, require_identity=require_identity,
                                preferred_substrings=preferred_substrings)


def _stage2_extract_w1w2(section: Any) -> Optional[Dict[str, Any]]:
    if not isinstance(section, dict):
        return None
    out: Dict[str, Any] = {}
    for fe, fe_data in section.items():
        if not isinstance(fe_data, dict) or ("arms" not in fe_data and "contrasts" not in fe_data):
            continue
        arms_out: Dict[str, Any] = {}
        for arm_name, arm in (fe_data.get("arms") or {}).items():
            if not isinstance(arm, dict):
                continue
            a = {k: arm[k] for k in (
                "passed", "total", "rate_pct", "survived", "first_tread_support",
                "distinct_geoms", "unintended_revisions", "mean_replans",
            ) if k in arm}
            ci = wilson_ci95_pct(arm.get("passed"), arm.get("total"))
            if ci is not None:
                a["rate_wilson_ci95_pct"] = ci
            arms_out[arm_name] = a
        contrasts_out: Dict[str, Any] = {}
        for cname, contrast in (fe_data.get("contrasts") or {}).items():
            if not isinstance(contrast, dict):
                continue
            contrasts_out[cname] = {k: contrast[k] for k in (
                "n_geometries", "rate_a_pct", "rate_b_pct", "diff_pp", "ci95_pp",
                "geom_wins_losses_ties", "verdict",
            ) if k in contrast}
        out[fe] = dict(arms=arms_out, contrasts=contrasts_out)
    return out or None


def _stage2_extract_w3w4(section: Any) -> Optional[Dict[str, Any]]:
    if not isinstance(section, dict):
        return None
    out: Dict[str, Any] = {}
    for fe, fe_data in section.items():
        if not isinstance(fe_data, dict):
            continue
        if not any(k in fe_data for k in ("arm_summary", "DiD_feedback", "num_geometries")):
            continue
        fe_out: Dict[str, Any] = {}
        for k in ("schema", "num_geometries", "phases", "horizon_disagreement"):
            if k in fe_data:
                fe_out[k] = fe_data[k]
        arms: Dict[str, Any] = {}
        for arm_name, arm in (fe_data.get("arm_summary") or {}).items():
            if not isinstance(arm, dict):
                continue
            a = dict(arm)
            ci = wilson_ci95_pct(arm.get("passed"), arm.get("total"))
            if ci is not None:
                a["rate_wilson_ci95_pct"] = ci
            arms[arm_name] = a
        if arms:
            fe_out["arm_summary"] = arms
        for k in (
            "DiD_feedback",
            "fresh_minus_nom_disturbed",
            "nom_replay_minus_orig_chunk_undist",
            "nom_replay_minus_orig_chunk_dist",
            "first_corr_latency_ms_median",
            "first_corr_detected_count",
        ):
            if k in fe_data:
                fe_out[k] = fe_data[k]
        out[fe] = fe_out
    return out or None


def _stage2_extract_w4w5(section: Any) -> Optional[Dict[str, Any]]:
    if not isinstance(section, dict):
        return None
    out: Dict[str, Any] = {}
    for fe, fe_data in section.items():
        if fe == "batch1_timing" or not isinstance(fe_data, dict):
            continue
        if not any(k in fe_data for k in ("param_count", "live30", "vis200", "tracker_passed")):
            continue
        fe_out: Dict[str, Any] = {}
        for k in ("param_count", "dev_r2_live_rate_pct", "dev_r2_vis200_rate_pct"):
            if k in fe_data:
                fe_out[k] = fe_data[k]
        for cond in ("live30", "vis200"):
            cond_data = fe_data.get(cond)
            if not isinstance(cond_data, dict):
                continue
            c = dict(cond_data)
            ci = wilson_ci95_pct(cond_data.get("tracker_passed"), cond_data.get("tracker_total"))
            if ci is not None:
                c["tracker_rate_wilson_ci95_pct"] = ci
            fe_out[cond] = c
        out[fe] = fe_out
    if isinstance(section.get("batch1_timing"), dict):
        out["batch1_timing"] = section["batch1_timing"]
    return out or None


def _stage2_extract_w7(section: Any) -> Optional[Dict[str, Any]]:
    if not isinstance(section, dict):
        return None
    out: Dict[str, Any] = {}
    for k in ("simulation_replay", "physical_actuated_latency_verified", "compute_deadline_miss_20ms_rate"):
        if k in section:
            out[k] = section[k]
    ladder = section.get("ladder")
    if isinstance(ladder, list):
        rows = []
        for row in ladder:
            if not isinstance(row, dict):
                continue
            r = dict(row)
            ci = wilson_ci95_pct(row.get("ascent_080_passed"), row.get("total_trials"))
            if ci is not None:
                r["ascent_080_wilson_ci95_pct"] = ci
            rows.append(r)
        out["ladder"] = rows
    return out or None


def summarize_suite(collector: Collector, suite: str, expected_items: Sequence[Dict[str, Any]],
                    items_summary: Dict[str, Optional[Dict[str, Any]]], expected_total: int) -> Dict[str, Any]:
    present = [items_summary[key] for key, item in ((i["key"], i) for i in expected_items)
               if items_summary.get(key) is not None]
    missing_keys = [i["key"] for i in expected_items if items_summary.get(i["key"]) is None]
    n_available = sum(int(s.get("n") or 0) for s in present)
    passed = sum(int(s.get("passed") or 0) for s in present)
    survived = sum(int(s.get("survived") or 0) for s in present)
    exited = sum(int(s.get("exited") or 0) for s in present)
    original_pass = sum(int(s.get("original_pass") or 0) for s in present)
    complete = (not missing_keys and n_available == expected_total
                and all(int(s.get("n") or 0) == int(i["expected_n"]) for i, s in (
                    (item, items_summary.get(item["key"])) for item in expected_items) if s is not None))
    fraction = (passed / expected_total) if complete and expected_total else None
    available_fraction = (passed / n_available) if n_available else None
    return dict(
        expected_n=expected_total,
        n_available=n_available,
        complete=bool(complete),
        passed=passed,
        survived=survived,
        exited=exited,
        original_pass=original_pass,
        fraction=fraction,
        pass_rate_pct=round(100.0 * fraction, 2) if fraction is not None else None,
        pass_rate_wilson_ci95_pct=wilson_ci95_pct(passed, expected_total) if complete else None,
        fraction_available=available_fraction,
        pass_rate_pct_available=round(100.0 * available_fraction, 2) if available_fraction is not None else None,
        above_90=bool(10 * passed > 9 * expected_total) if complete else None,
        missing_items=missing_keys,
        items=items_summary,
    )


def aggregate(collector: Collector) -> Dict[str, Any]:
    eval_root = collector.eval_root
    frozen_root = collector.frozen_root
    frozen_prefix = collector.frozen_prefix

    # ---------- eval_8task 20ms ----------
    results_20: Dict[str, Optional[Dict[str, Any]]] = {}
    specs_20 = []
    for terrain in TASK_8_TERRAINS_20MS:
        rel = "eval_8task_20ms/%s/result.json" % terrain
        path = frozen_root / rel
        display = "%s/%s" % (frozen_prefix, rel)
        results_20[terrain] = collector.load_report(
            path, "eval_8task_20ms.%s" % terrain, display,
            expected_n=16, expected_delay_ms=20, optional=False,
        )
        specs_20.append(dict(key=terrain, expected_n=16))
    summary_20 = summarize_suite(collector, "eval_8task_20ms", specs_20, results_20, 128)

    # ---------- eval_8task 30ms ----------
    results_30: Dict[str, Optional[Dict[str, Any]]] = {}
    specs_30 = []
    for terrain in TASK_8_TERRAINS_30MS:
        if terrain in TASK_8_TERRAINS_30MS_NATIVE:
            rel = "eval_fixed/native6/%s/result.json" % terrain
        else:
            rel = "eval_8task_30ms/%s/result.json" % terrain
        path = frozen_root / rel
        display = "%s/%s" % (frozen_prefix, rel)
        results_30[terrain] = collector.load_report(
            path, "eval_8task_30ms.%s" % terrain, display,
            expected_n=16, expected_delay_ms=30, optional=False,
        )
        specs_30.append(dict(key=terrain, expected_n=16))
    summary_30 = summarize_suite(collector, "eval_8task_30ms", specs_30, results_30, 128)

    # ---------- fixed straight64 ----------
    fixed_straight_dir = frozen_root / "eval_fixed" / "straight64"
    fixed_straight = collector.discover_and_load(
        fixed_straight_dir, "fixed.straight64",
        "%s/eval_fixed/straight64" % frozen_prefix,
        expected_n=64, expected_delay_ms=30, optional=False,
        preferred_substrings=("straight64", "bc_eval"),
    )
    fixed_straight_suite = summarize_suite(
        collector, "fixed.straight64",
        [dict(key="straight64", expected_n=64)],
        dict(straight64=fixed_straight), 64,
    )

    # ---------- fixed native6 ----------
    fixed_native6: Dict[str, Optional[Dict[str, Any]]] = {}
    specs_fixed_native = []
    for terrain in NATIVE6_TERRAINS:
        rel = "eval_fixed/native6/%s/result.json" % terrain
        path = frozen_root / rel
        display = "%s/%s" % (frozen_prefix, rel)
        fixed_native6[terrain] = collector.load_report(
            path, "fixed.native6.%s" % terrain, display,
            expected_n=16, expected_delay_ms=30, optional=False,
        )
        specs_fixed_native.append(dict(key=terrain, expected_n=16))
    fixed_native_suite = summarize_suite(
        collector, "fixed.native6", specs_fixed_native, fixed_native6, 96,
    )

    # ---------- fixed optional turn/fault ----------
    fixed_optional: Dict[str, Optional[Dict[str, Any]]] = {}
    for name, expected_n in (("turn8_793", 8), ("turn8_993", 8), ("fault64", 64)):
        rel = "eval_fixed/%s" % name
        dir_path = frozen_root / rel
        display = "%s/%s" % (frozen_prefix, rel)
        fixed_optional[name] = collector.discover_and_load(
            dir_path, "fixed.%s" % name, display,
            expected_n=expected_n, expected_delay_ms=30, optional=True,
            preferred_substrings=(name, "bc_eval", "turn993"),
        )

    # ---------- blind straight64 ----------
    blind_straight_dir = frozen_root / "eval_blind" / "straight64"
    blind_straight = collector.discover_and_load(
        blind_straight_dir, "blind.straight64",
        "%s/eval_blind/straight64" % frozen_prefix,
        expected_n=64, expected_delay_ms=30, optional=False,
        preferred_substrings=("blind_straight64", "blind_eval"),
    )
    blind_straight_suite = summarize_suite(
        collector, "blind.straight64",
        [dict(key="straight64", expected_n=64)],
        dict(straight64=blind_straight), 64,
    )

    # ---------- blind native6 ----------
    blind_native6: Dict[str, Optional[Dict[str, Any]]] = {}
    specs_blind_native = []
    for terrain in NATIVE6_TERRAINS:
        rel = "eval_blind/native6/%s/result.json" % terrain
        path = frozen_root / rel
        display = "%s/%s" % (frozen_prefix, rel)
        blind_native6[terrain] = collector.load_report(
            path, "blind.native6.%s" % terrain, display,
            expected_n=16, expected_delay_ms=30, optional=False,
        )
        specs_blind_native.append(dict(key=terrain, expected_n=16))
    blind_native_suite = summarize_suite(
        collector, "blind.native6", specs_blind_native, blind_native6, 96,
    )

    # ---------- blind turn16 ----------
    blind_turn_rel = "eval_blind/turn16"
    blind_turn_path = frozen_root / blind_turn_rel / "blind_turn16_993.json"
    if not blind_turn_path.is_file():
        alt = find_best_report_json(frozen_root / blind_turn_rel, ("blind_turn16", "blind_turn"))
        if alt is not None:
            blind_turn_path = alt
    blind_turn = collector.load_report(
        blind_turn_path, "blind.turn16_993",
        "%s/%s/blind_turn16_993.json" % (frozen_prefix, blind_turn_rel),
        expected_n=16, expected_delay_ms=30, optional=False,
    ) if blind_turn_path.is_file() else (
        collector.missing_item("%s/%s/blind_turn16_993.json" % (frozen_prefix, blind_turn_rel),
                               "blind.turn16_993", False) or None
    )
    blind_turn_suite = summarize_suite(
        collector, "blind.turn16_993",
        [dict(key="turn16", expected_n=16)],
        dict(turn16=blind_turn), 16,
    )

    # ---------- pooled 128 straight downstairs ----------
    pooled_items = [("fixed", fixed_straight), ("blind", blind_straight)]
    pooled_present = all(v is not None for _, v in pooled_items)
    pooled_n_available = sum(int(v.get("n") or 0) for _, v in pooled_items if v is not None)
    pooled_passed = sum(int(v.get("passed") or 0) for _, v in pooled_items if v is not None)
    pooled_survived = sum(int(v.get("survived") or 0) for _, v in pooled_items if v is not None)
    pooled_complete = bool(
        pooled_present and pooled_n_available == 128
        and all(int(v.get("n") or 0) == 64 for _, v in pooled_items if v is not None)
    )
    pooled_fraction = (pooled_passed / 128.0) if pooled_complete else None
    pooled = dict(
        expected_n=128,
        n_available=pooled_n_available,
        complete=pooled_complete,
        passed=pooled_passed,
        survived=pooled_survived,
        fraction=pooled_fraction,
        pass_rate_pct=round(100.0 * pooled_fraction, 2) if pooled_fraction is not None else None,
        pass_rate_wilson_ci95_pct=wilson_ci95_pct(pooled_passed, 128) if pooled_complete else None,
        fraction_available=(pooled_passed / pooled_n_available) if pooled_n_available else None,
        pass_rate_pct_available=round(100.0 * pooled_passed / pooled_n_available, 2) if pooled_n_available else None,
        above_90=bool(10 * pooled_passed > 9 * 128) if pooled_complete else None,
        components=dict(
            fixed=fixed_straight,
            blind=blind_straight,
        ),
    )

    # ---------- combined 8-task /256 ----------
    combined_n_available = summary_20["n_available"] + summary_30["n_available"]
    combined_passed = summary_20["passed"] + summary_30["passed"]
    combined_survived = summary_20["survived"] + summary_30["survived"]
    combined_complete = bool(summary_20["complete"] and summary_30["complete"]
                             and combined_n_available == 256)
    combined_fraction = (combined_passed / 256.0) if combined_complete else None
    combined = dict(
        expected_n=256,
        n_available=combined_n_available,
        complete=combined_complete,
        passed=combined_passed,
        survived=combined_survived,
        fraction=combined_fraction,
        pass_rate_pct=round(100.0 * combined_fraction, 2) if combined_fraction is not None else None,
        pass_rate_wilson_ci95_pct=wilson_ci95_pct(combined_passed, 256) if combined_complete else None,
        fraction_available=(combined_passed / combined_n_available) if combined_n_available else None,
        above_90=bool(10 * combined_passed > 9 * 256) if combined_complete else None,
        components=dict(eval_8task_20ms=summary_20, eval_8task_30ms=summary_30),
    )

    # ---------- stage2 master ----------
    stage2_data, stage2_sha, stage2_err = read_json(collector.stage2_master)
    stage2_out: Optional[Dict[str, Any]] = None
    stage2_missing_sections: List[str] = []
    if stage2_err or not isinstance(stage2_data, dict):
        collector.missing_item(collector.stage2_master.as_posix(), "stage2_master", False,
                               reason=stage2_err or "invalid JSON")
    else:
        sections = {}
        for key, extractor in (
            ("w1w2", _stage2_extract_w1w2),
            ("w3w4", _stage2_extract_w3w4),
            ("w4w5", _stage2_extract_w4w5),
            ("w7", _stage2_extract_w7),
        ):
            raw = stage2_data.get(key)
            extracted = extractor(raw)
            sections[key] = extracted
            if extracted is None:
                stage2_missing_sections.append(key)
        stage2_out = dict(
            source=collector.stage2_master.as_posix(),
            source_sha256=stage2_sha,
            master_schema=stage2_data.get("schema"),
            sections_present=[k for k, v in sections.items() if v is not None],
            missing_sections=stage2_missing_sections,
            w1w2=sections["w1w2"],
            w3w4=sections["w3w4"],
            w4w5=sections["w4w5"],
            w7=sections["w7"],
        )
        for section in stage2_missing_sections:
            collector.missing_item("stage2_master:%s" % section, "stage2_master", False,
                                   reason="section absent or empty in stage2 master")

    # ---------- stage2 raw inventory (small JSON only) ----------
    raw_root_info = resolve_stage2_raw_root(eval_root)
    stage2_raw_audit: Dict[str, Any] = {
        "root": None,
        "present": False,
        "dirs_present": [],
        "dirs_missing": [],
        "files": [],
        "total_files": 0,
    }
    raw_records: List[Dict[str, Any]] = []
    if raw_root_info is None:
        collector.missing_item("results_r8v3", "stage2_raw", True,
                               reason="stage2 raw results directory not found under eval-root")
    else:
        raw_root, raw_prefix = raw_root_info
        stage2_raw_audit["root"] = raw_prefix
        stage2_raw_audit["present"] = True
        for dirname in STAGE2_RAW_DIRS:
            dpath = raw_root / dirname
            if not dpath.is_dir():
                stage2_raw_audit["dirs_missing"].append(dirname)
                collector.missing_item("%s/%s" % (raw_prefix, dirname), "stage2_raw.%s" % dirname,
                                       True, reason="stage2 raw result directory missing")
                continue
            stage2_raw_audit["dirs_present"].append(dirname)
            files = sorted(dpath.glob("*.json"))
            if not files:
                collector.missing_item("%s/%s/*.json" % (raw_prefix, dirname),
                                       "stage2_raw.%s" % dirname, True,
                                       reason="stage2 raw result directory has no JSON")
            for fpath in files:
                fdisplay = "%s/%s/%s" % (raw_prefix, dirname, fpath.name)
                data, digest, err = read_json(fpath)
                if err or not isinstance(data, dict):
                    stage2_raw_audit["files"].append(dict(path=fdisplay, error=err or "invalid JSON"))
                    if err and err != "missing":
                        collector.load_errors.append(dict(path=fdisplay, suite="stage2_raw", error=err))
                    continue
                identity = extract_identity(data)
                summary = summarize_eval_json(data, fdisplay)
                entry = dict(
                    path=fdisplay,
                    sha256=digest,
                    schema=data.get("schema"),
                    arm_name=data.get("arm_name"),
                    frontend=data.get("frontend"),
                    checkpoint_sha256=identity["checkpoint_sha256"],
                    cfg_mode_values=identity["cfg_mode_values"],
                    cfg_scale_values=identity["cfg_scale_values"],
                    total_episodes=summary.get("n"),
                    passed=summary.get("passed"),
                    survived=summary.get("survived"),
                )
                stage2_raw_audit["files"].append(entry)
                stage2_raw_audit["total_files"] += 1
                raw_records.append(dict(
                    path=fdisplay, suite="stage2_raw.%s" % dirname, optional=True,
                    require_identity=False, expected_n=None, expected_delay_ms=None,
                    summary=summary, identity=identity, sha256=digest,
                ))
    collector.records.extend(raw_records)

    # ---------- audit aggregation ----------
    eval_records = [r for r in collector.records if r["suite"] != "stage2_raw" and not r["suite"].startswith("stage2_raw.")]
    all_audit_records = collector.records
    checkpoint_sha_obs: Dict[str, Any] = {}
    checkpoint_sha_missing: List[str] = []
    checkpoint_sha_bad: List[Dict[str, Any]] = []
    checkpoint_path_obs: Dict[str, Any] = {}
    checkpoint_path_missing: List[str] = []
    checkpoint_path_bad: List[Dict[str, Any]] = []
    normalizer_sha_obs: Dict[str, Any] = {}
    normalizer_sha_missing: List[str] = []
    normalizer_sha_bad: List[Dict[str, Any]] = []
    normalizer_path_obs: Dict[str, Any] = {}
    cfg_obs: Dict[str, Any] = {}
    cfg_missing: List[str] = []
    cfg_bad: List[Dict[str, Any]] = []
    cfg_scale_obs: Dict[str, Any] = {}
    flag_bad: List[Dict[str, Any]] = []
    delay_obs: Dict[str, Any] = {}
    delay_bad: List[Dict[str, Any]] = []
    delay_missing: List[str] = []
    sample_count_errors: List[Dict[str, Any]] = []

    for r in all_audit_records:
        path = r["path"]
        ident = r["identity"]
        summary = r["summary"]
        require_ident = bool(r["require_identity"])
        ckpt_sha = ident.get("checkpoint_sha256")
        if ckpt_sha:
            checkpoint_sha_obs[path] = ckpt_sha
            if ckpt_sha != EXPECTED_CHECKPOINT_SHA256:
                checkpoint_sha_bad.append(dict(path=path, observed=ckpt_sha))
        elif require_ident:
            checkpoint_sha_missing.append(path)
            checkpoint_sha_bad.append(dict(path=path, observed=None))
        norm_sha = ident.get("normalizer_sha256")
        if norm_sha:
            normalizer_sha_obs[path] = norm_sha
            if norm_sha != EXPECTED_NORMALIZER_SHA256:
                normalizer_sha_bad.append(dict(path=path, observed=norm_sha))
        elif require_ident:
            normalizer_sha_missing.append(path)
            normalizer_sha_bad.append(dict(path=path, observed=None))
        paths = ident.get("checkpoint_paths") or []
        if paths:
            checkpoint_path_obs[path] = paths
            bad_paths = [p for p in paths if not p.endswith(EXPECTED_CHECKPOINT_PATH_SUFFIX)]
            if bad_paths:
                checkpoint_path_bad.append(dict(path=path, observed=bad_paths))
        elif require_ident:
            checkpoint_path_missing.append(path)
            checkpoint_path_bad.append(dict(path=path, observed=None))
        npaths = ident.get("normalizer_paths") or []
        if npaths:
            normalizer_path_obs[path] = npaths
        cfg_vals = ident.get("cfg_mode_values") or {}
        if cfg_vals:
            cfg_obs[path] = cfg_vals
            bad = {k: v for k, v in cfg_vals.items() if str(v).lower() != "off"}
            if bad:
                cfg_bad.append(dict(path=path, observed=cfg_vals, violating=bad))
        elif require_ident:
            cfg_missing.append(path)
            cfg_bad.append(dict(path=path, observed=None))
        if ident.get("cfg_scale_values"):
            cfg_scale_obs[path] = ident["cfg_scale_values"]
        for flag, value in (ident.get("identity_flags") or {}).items():
            if value is False:
                flag_bad.append(dict(path=path, flag=flag))
        delay = summary.get("delay_ms")
        if delay is not None:
            delay_obs[path] = delay
            if r["expected_delay_ms"] is not None and int(delay) != int(r["expected_delay_ms"]):
                delay_bad.append(dict(path=path, expected=r["expected_delay_ms"], observed=delay))
        elif require_ident:
            delay_missing.append(path)
        if r["expected_n"] is not None:
            if summary.get("n") != r["expected_n"]:
                sample_count_errors.append(dict(path=path, suite=r["suite"],
                                                expected=r["expected_n"], observed=summary.get("n")))

    # suite sample completeness errors (incomplete is already in missing_items; explicit wrong n goes here)
    sample_counts = {
        "eval_8task_20ms": {
            "expected_n": 128, "n_available": summary_20["n_available"],
            "complete": summary_20["complete"], "missing_items": summary_20["missing_items"],
        },
        "eval_8task_30ms": {
            "expected_n": 128, "n_available": summary_30["n_available"],
            "complete": summary_30["complete"], "missing_items": summary_30["missing_items"],
        },
        "eval_8task_combined": {
            "expected_n": 256, "n_available": combined_n_available,
            "complete": combined_complete,
        },
        "fixed.straight64": {
            "expected_n": 64, "n_available": fixed_straight_suite["n_available"],
            "complete": fixed_straight_suite["complete"],
            "missing_items": fixed_straight_suite["missing_items"],
        },
        "fixed.native6": {
            "expected_n": 96, "n_available": fixed_native_suite["n_available"],
            "complete": fixed_native_suite["complete"],
            "missing_items": fixed_native_suite["missing_items"],
        },
        "blind.straight64": {
            "expected_n": 64, "n_available": blind_straight_suite["n_available"],
            "complete": blind_straight_suite["complete"],
            "missing_items": blind_straight_suite["missing_items"],
        },
        "blind.native6": {
            "expected_n": 96, "n_available": blind_native_suite["n_available"],
            "complete": blind_native_suite["complete"],
            "missing_items": blind_native_suite["missing_items"],
        },
        "blind.turn16_993": {
            "expected_n": 16, "n_available": blind_turn_suite["n_available"],
            "complete": blind_turn_suite["complete"],
            "missing_items": blind_turn_suite["missing_items"],
        },
        "pooled.straight128": {
            "expected_n": 128, "n_available": pooled_n_available,
            "complete": pooled_complete,
        },
        "fixed.turn8_793": {
            "expected_n": 8,
            "complete": bool(fixed_optional["turn8_793"] is not None
                             and fixed_optional["turn8_793"].get("n") == 8),
            "present": fixed_optional["turn8_793"] is not None,
        },
        "fixed.turn8_993": {
            "expected_n": 8,
            "complete": bool(fixed_optional["turn8_993"] is not None
                             and fixed_optional["turn8_993"].get("n") == 8),
            "present": fixed_optional["turn8_993"] is not None,
        },
        "fixed.fault64": {
            "expected_n": 64,
            "complete": bool(fixed_optional["fault64"] is not None
                             and fixed_optional["fault64"].get("n") == 64),
            "present": fixed_optional["fault64"] is not None,
        },
        "wrong_item_counts": sample_count_errors,
    }

    missing_by_path: Dict[str, Dict[str, Any]] = {}
    for m in collector.missing:
        entry = missing_by_path.setdefault(m["path"], dict(
            path=m["path"], suites=[], optional=m["optional"], reasons=[],
        ))
        if m["suite"] not in entry["suites"]:
            entry["suites"].append(m["suite"])
        if m["reason"] not in entry["reasons"]:
            entry["reasons"].append(m["reason"])
        if not m["optional"]:
            entry["optional"] = False
    missing_details = list(missing_by_path.values())
    missing_paths = [m["path"] for m in missing_details]
    missing_required = [m["path"] for m in missing_details if not m["optional"]]
    missing_optional = [m["path"] for m in missing_details if m["optional"]]
    checkpoint_sha_ok = not checkpoint_sha_bad
    checkpoint_path_ok = not checkpoint_path_bad
    normalizer_sha_ok = not normalizer_sha_bad
    cfg_mode_ok = not cfg_bad
    delay_ok = not delay_bad and not delay_missing
    identity_flags_ok = not flag_bad
    sample_counts_ok = (not sample_count_errors
                        and all(sample_counts[k]["complete"] for k in (
                            "eval_8task_20ms", "eval_8task_30ms", "fixed.straight64",
                            "fixed.native6", "blind.straight64", "blind.native6",
                            "blind.turn16_993", "pooled.straight128",
                        )))
    all_required_present = not missing_required and not collector.load_errors
    all_checks_ok = bool(
        all_required_present and checkpoint_sha_ok and checkpoint_path_ok
        and normalizer_sha_ok and cfg_mode_ok and delay_ok
        and identity_flags_ok and sample_counts_ok
    )

    audit_checks = {
        "expected_checkpoint_sha256": EXPECTED_CHECKPOINT_SHA256,
        "expected_checkpoint_path": EXPECTED_CHECKPOINT_PATH,
        "expected_normalizer_sha256": EXPECTED_NORMALIZER_SHA256,
        "expected_normalizer_path": EXPECTED_NORMALIZER_PATH,
        "files_checked": len(all_audit_records),
        "eval_files_checked": len(eval_records),
        "stage2_raw_files_checked": len(raw_records),
        "checkpoint_sha256": {
            "ok": bool(checkpoint_sha_ok),
            "observed": checkpoint_sha_obs,
            "missing": checkpoint_sha_missing,
            "mismatches": [x for x in checkpoint_sha_bad if x["observed"] is not None],
            "missing_records": [x for x in checkpoint_sha_bad if x["observed"] is None],
        },
        "checkpoint_path": {
            "ok": bool(checkpoint_path_ok),
            "expected_suffix": EXPECTED_CHECKPOINT_PATH_SUFFIX,
            "observed": checkpoint_path_obs,
            "missing": checkpoint_path_missing,
            "mismatches": checkpoint_path_bad,
        },
        "normalizer_sha256": {
            "ok": bool(normalizer_sha_ok),
            "observed": normalizer_sha_obs,
            "missing": normalizer_sha_missing,
            "mismatches": [x for x in normalizer_sha_bad if x["observed"] is not None],
            "missing_records": [x for x in normalizer_sha_bad if x["observed"] is None],
        },
        "normalizer_path_observed": normalizer_path_obs,
        "cfg_mode_off": {
            "ok": bool(cfg_mode_ok),
            "observed": cfg_obs,
            "missing": cfg_missing,
            "violations": cfg_bad,
        },
        "cfg_scale_observed": cfg_scale_obs,
        "delay_ms": {
            "ok": bool(delay_ok),
            "observed": delay_obs,
            "missing": delay_missing,
            "mismatches": delay_bad,
        },
        "identity_flags": {
            "ok": bool(identity_flags_ok),
            "violations": flag_bad,
        },
        "sample_counts": {
            "ok": bool(sample_counts_ok),
            "suites": sample_counts,
        },
        "stage2_master": {
            "path": collector.stage2_master.as_posix(),
            "present": stage2_out is not None,
            "sha256": stage2_sha,
            "sections_present": stage2_out["sections_present"] if stage2_out else [],
            "missing_sections": stage2_missing_sections,
        },
        "stage2_raw": stage2_raw_audit,
        "missing_items": missing_paths,
        "missing_items_detail": missing_details,
        "missing_required_items": missing_required,
        "missing_optional_items": missing_optional,
        "load_errors": collector.load_errors,
        "all_required_present": bool(all_required_present),
        "all_checks_ok": bool(all_checks_ok),
    }

    return dict(
        schema="r8v3_paper_numbers.v1",
        inputs=dict(
            eval_root=eval_root.as_posix(),
            frozen_root=collector.display(frozen_root),
            stage2_master=collector.stage2_master.as_posix(),
        ),
        eval_8task_20ms=summary_20,
        eval_8task_30ms=summary_30,
        eval_8task_combined=combined,
        fixed=dict(
            straight64=fixed_straight_suite,
            native6=fixed_native_suite,
            turn8_793=fixed_optional["turn8_793"],
            turn8_993=fixed_optional["turn8_993"],
            fault64=fixed_optional["fault64"],
        ),
        blind=dict(
            straight64=blind_straight_suite,
            native6=blind_native_suite,
            turn16_993=blind_turn_suite,
        ),
        pooled=dict(straight128=pooled),
        stage2=stage2_out,
        audit_checks=audit_checks,
    )


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stage2-master", type=Path, required=True)
    parser.add_argument("--eval-root", type=Path, required=True)
    parser.add_argument("--out-json", type=Path, required=True)
    args = parser.parse_args(argv)

    collector = Collector(args.eval_root, args.stage2_master)
    result = clean_json(aggregate(collector))
    args.out_json.parent.mkdir(parents=True, exist_ok=True)
    args.out_json.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n", encoding="utf-8")

    audit = result["audit_checks"]
    print(json.dumps({
        "out_json": args.out_json.as_posix(),
        "all_required_present": audit["all_required_present"],
        "all_checks_ok": audit["all_checks_ok"],
        "missing_required_items": audit["missing_required_items"],
        "missing_optional_items": audit["missing_optional_items"],
        "eval_files_checked": audit["eval_files_checked"],
        "stage2_raw_files_checked": audit["stage2_raw_files_checked"],
        "checkpoint_path_mismatches": audit["checkpoint_path"]["mismatches"],
        "checkpoint_sha_mismatches": audit["checkpoint_sha256"]["mismatches"],
        "normalizer_sha_mismatches": audit["normalizer_sha256"]["mismatches"],
        "cfg_mode_violations": audit["cfg_mode_off"]["violations"],
        "sample_count_errors": audit["sample_counts"]["suites"]["wrong_item_counts"],
    }, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
