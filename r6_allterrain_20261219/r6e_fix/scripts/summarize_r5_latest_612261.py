#!/usr/bin/env python3
"""Pure-CPU read-only summarizer for R5 vs fusion_plus1600 paired eval (612261).

Reads (relative to the r6e_fix project root):
  evals_r5_vs_fusion_plus1600_612261/{r5,fusion_plus1600}/{condition}/{terrain}/result.json

Protocol (fixed):
  - ALL7 order: flat, stairs_down, stairs_up, slopes, gap, low_platforms,
    stepping_stones_columns; seeds 61226101..61226107 (per terrain index).
  - PRIMARY_CONDS: nom_d4_20ms, nom_d6_30ms, lowfric_asym_d6_30ms,
    lowfric_asym_d4_20ms; 16 env/pair; CFG off; onboard; noisy depth;
    precreate foot friction; eval_r6e_diag_regular.py --worker default
    cap_25deg (25-deg nominal slope cap) for every terrain.
  - Complete, validated pairs only: 4 conds x 7 terrains x 16 env = 448 pairs.

Outputs one JSON document on stdout; progress/diagnostic lines go to stderr.
Writes NO files, launches nothing, and uses only the Python standard library.
"""

from __future__ import annotations

import argparse
import json
import math
import statistics
import sys
import time
from collections import Counter, defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DEFAULT_EVAL_DIR = ROOT / "evals_r5_vs_fusion_plus1600_612261"

ALL7 = [
    "flat",
    "stairs_down",
    "stairs_up",
    "slopes",
    "gap",
    "low_platforms",
    "stepping_stones_columns",
]
SEEDS = {terr: 61226101 + i for i, terr in enumerate(ALL7)}
PRIMARY_CONDS = (
    "nom_d4_20ms",
    "nom_d6_30ms",
    "lowfric_asym_d6_30ms",
    "lowfric_asym_d4_20ms",
)
COND_SPECS = {
    "nom_d4_20ms": dict(d=4, gs=1.00, gd=0.85, ml=1.00, mr=1.00),
    "nom_d6_30ms": dict(d=6, gs=1.00, gd=0.85, ml=1.00, mr=1.00),
    "lowfric_asym_d6_30ms": dict(d=6, gs=0.65, gd=0.50, ml=0.55, mr=0.70),
    "lowfric_asym_d4_20ms": dict(d=4, gs=0.65, gd=0.50, ml=0.55, mr=0.70),
}
ARM_CFG = {
    "r5": {
        "ckpt_rel": "../../multiskill_20261206/dp_final_r5_distill/student_final.pt",
        "sha256": "c3864af936e34981f21e0da624551958ca0269c3f748e39f183c8a21d78d395e",
    },
    "fusion_plus1600": {
        "ckpt_rel": "train_fusion_plus1600/student_final.pt",
        "sha256": "05494cb0f56bd1127a24bdfc07fe4afe95d5643a77a0479250671d8b21370256",
    },
}
PRECREATE_MODE = "precreate_asset_rigid_shape_properties"
SLOPES_PROFILE = "cap_25deg"
SLOPES_MAX_DEG = 25.0
SLOPES_MAX_RATIO = math.tan(math.radians(SLOPES_MAX_DEG))
EXPECTED_PAIRS = len(PRIMARY_CONDS) * len(ALL7) * 16  # 448

LEVELS_BY_TERRAIN = {
    "flat": {0},
    "stepping_stones_columns": {1, 2, 3, 4, 5, 6},
}
DEFAULT_NONFLAT_LEVELS = {2, 4, 6, 8}
REQUIRED_ROW_KEYS = (
    "env",
    "level",
    "survived",
    "passed",
    "fail_class",
    "dx_m",
    "cmd_aligned_disp_m",
    "max_abs_dy_m",
    "yaw_end_deg",
    "max_abs_yaw_deg",
    "max_signed_lead_run",
    "max_abs22_run",
)
LOWFRIC_CONDS = tuple(c for c in PRIMARY_CONDS if c.startswith("lowfric"))
NOMINAL_CONDS = tuple(c for c in PRIMARY_CONDS if c.startswith("nom_"))


def _expected_levels(terrain: str) -> set[int]:
    return LEVELS_BY_TERRAIN.get(terrain, DEFAULT_NONFLAT_LEVELS)


def _expected_levels_str(terrain: str) -> str:
    return ",".join(str(x) for x in sorted(_expected_levels(terrain)))


def _is_num(x) -> bool:
    return isinstance(x, (int, float)) and not isinstance(x, bool) and math.isfinite(float(x))


def _close(a, b, tol=1e-6) -> bool:
    return _is_num(a) and abs(float(a) - float(b)) <= tol


def _to_float(x):
    try:
        v = float(x)
        return v if math.isfinite(v) else None
    except Exception:
        return None


def _close_num_str(x, b, tol=1e-6) -> bool:
    v = _to_float(x)
    return v is not None and abs(v - float(b)) <= tol


def _parse_cli_tokens(cli_args: list[str]) -> dict:
    out: dict = {"flags": set(), "opts": {}}
    if not isinstance(cli_args, list) or not cli_args:
        return out
    i = 1
    while i < len(cli_args):
        tok = str(cli_args[i])
        if not tok.startswith("--"):
            i += 1
            continue
        key = tok[2:]
        if "=" in key:
            k, v = key.split("=", 1)
            out["opts"][k] = v
            i += 1
            continue
        if i + 1 < len(cli_args) and not str(cli_args[i + 1]).startswith("--"):
            out["opts"][key] = str(cli_args[i + 1])
            i += 2
        else:
            out["flags"].add(key)
            i += 1
    return out


def _flat_segments(row: dict):
    fb = row.get("flat_breakdown") if isinstance(row, dict) else None
    if not isinstance(fb, dict):
        return None
    segs = fb.get("segments")
    if not isinstance(segs, list):
        return None
    parsed = []
    for s in segs:
        if not isinstance(s, dict):
            return None
        if not all(k in s for k in ("axis", "lo", "hi", "req")):
            return None
        if not (_is_num(s["axis"]) and _is_num(s["lo"]) and _is_num(s["hi"]) and _is_num(s["req"])):
            return None
        parsed.append((int(s["axis"]), int(s["lo"]), int(s["hi"]), float(s["req"])))
    return parsed


def _row_active_flat_vy(segments) -> bool:
    if not segments:
        return False
    return any(axis == 1 and abs(req) > 1e-6 for axis, _lo, _hi, req in segments)


def validate_arm_result(res: dict, arm: str, cond: str, terrain: str, seed: int, out_dir: Path) -> tuple[list[str], dict]:
    """Return (validation failure reasons, metadata) for one result.json."""
    reasons: list[str] = []
    spec = COND_SPECS[cond]
    arm_cfg = ARM_CFG[arm]
    exp_ckpt = (ROOT / arm_cfg["ckpt_rel"]).resolve()
    exp_sha = arm_cfg["sha256"]
    if not isinstance(res, dict):
        return ["result_json_not_object"], {}

    if res.get("terrain") != terrain:
        reasons.append(f"terrain={res.get('terrain')!r} != {terrain!r}")
    try:
        if int(res.get("seed", -1)) != int(seed):
            reasons.append(f"seed={res.get('seed')!r} != {seed}")
    except Exception:
        reasons.append(f"bad_seed={res.get('seed')!r}")
    try:
        if int(res.get("episodes", -1)) != 16:
            reasons.append(f"episodes={res.get('episodes')!r} != 16")
    except Exception:
        reasons.append(f"bad_episodes={res.get('episodes')!r}")
    if res.get("onboard_harness") is not True:
        reasons.append(f"onboard_harness={res.get('onboard_harness')!r} != True")
    if res.get("noisy_depth") is not True:
        reasons.append(f"noisy_depth={res.get('noisy_depth')!r} != True")
    d = int(spec["d"])
    exp_ticks = (5 * d + 1) // 2
    exp_ms = exp_ticks * 2
    for key, exp in (("delay_substeps", d), ("delay_ticks", exp_ticks), ("delay_ms", exp_ms)):
        try:
            if int(res.get(key, -999)) != exp:
                reasons.append(f"{key}={res.get(key)!r} != {exp}")
        except Exception:
            reasons.append(f"bad_{key}={res.get(key)!r}")
    if str(res.get("cfg_mode", "")) != "off":
        reasons.append(f"cfg_mode={res.get('cfg_mode')!r} != 'off'")
    if not _close(res.get("cfg_scale"), 1.0):
        reasons.append(f"cfg_scale={res.get('cfg_scale')!r} != 1.0")
    for rkey, skey in (
        ("ground_static_readback", "gs"),
        ("ground_dynamic_readback", "gd"),
        ("foot_mu_left_req", "ml"),
        ("foot_mu_right_req", "mr"),
    ):
        if not _close(res.get(rkey), spec[skey], tol=1e-5):
            reasons.append(f"{rkey}={res.get(rkey)!r} != {spec[skey]}")
    if str(res.get("friction_injection_mode", "")) != PRECREATE_MODE:
        reasons.append(f"friction_injection_mode={res.get('friction_injection_mode')!r} != {PRECREATE_MODE!r}")
    if res.get("foot_mu_left_readback_eq_precreate") is not True:
        reasons.append("foot_mu_left_readback_eq_precreate != True")
    if res.get("foot_mu_right_readback_eq_precreate") is not True:
        reasons.append("foot_mu_right_readback_eq_precreate != True")
    if not _close(res.get("non_foot_max_diff"), 0.0, tol=1e-9):
        reasons.append(f"non_foot_max_diff={res.get('non_foot_max_diff')!r} != 0.0")
    if "vx" in res and not _close(res.get("vx"), 0.5, tol=1e-6):
        reasons.append(f"vx={res.get('vx')!r} != 0.5")
    if res.get("actual_ckpt_sha256") != exp_sha:
        reasons.append(f"actual_ckpt_sha256={res.get('actual_ckpt_sha256')!r} != {exp_sha}")
    try:
        ckpt_in = Path(str(res.get("checkpoint", ""))).resolve()
        if ckpt_in != exp_ckpt:
            reasons.append(f"checkpoint={str(ckpt_in)!r} != {str(exp_ckpt)!r}")
    except Exception:
        reasons.append(f"bad_checkpoint={res.get('checkpoint')!r}")

    # CLI / command protocol verification
    cli = res.get("cli_args")
    if not isinstance(cli, list) or not cli:
        reasons.append("missing_or_bad_cli_args")
    else:
        if Path(str(cli[0])).name != "eval_r6e_diag_regular.py":
            reasons.append(f"cli_entry={Path(str(cli[0])).name!r} != 'eval_r6e_diag_regular.py'")
        parsed = _parse_cli_tokens([str(x) for x in cli])
        opts = parsed["opts"]
        flags = parsed["flags"]
        if "worker" not in flags and "worker" not in opts:
            reasons.append("cli_missing_--worker")
        if "noisy-depth" not in flags and "noisy-depth" not in opts:
            reasons.append("cli_missing_--noisy-depth")
        if "legacy-uncapped" in flags or opts.get("slopes-profile") == "legacy_uncapped":
            reasons.append("cli_uses_legacy_uncapped")
        if "slopes-profile" in opts and opts["slopes-profile"] != SLOPES_PROFILE:
            reasons.append(f"cli_slopes_profile={opts['slopes-profile']!r} != {SLOPES_PROFILE!r}")
        if "slopes-max-deg" in opts and not _close_num_str(opts["slopes-max-deg"], SLOPES_MAX_DEG, tol=1e-9):
            reasons.append(f"cli_slopes_max_deg={opts['slopes-max-deg']!r} != {SLOPES_MAX_DEG}")
        exp_opts = {
            "terrain": terrain,
            "num-envs": "16",
            "seed": str(seed),
            "delay-substeps": str(d),
            "cfg-mode": "off",
            "cfg-scale": "1.0",
        }
        for k, exp in exp_opts.items():
            if str(opts.get(k, "")) != exp:
                reasons.append(f"cli_{k}={opts.get(k)!r} != {exp!r}")
        for k, skey in (("static", "gs"), ("dynamic", "gd"), ("foot-mu-left", "ml"), ("foot-mu-right", "mr")):
            if not _close_num_str(opts.get(k), spec[skey], tol=1e-6):
                reasons.append(f"cli_{k}={opts.get(k)!r} != {spec[skey]}")
        if "checkpoint" not in opts or Path(opts["checkpoint"]).resolve() != exp_ckpt:
            reasons.append(f"cli_checkpoint={opts.get('checkpoint')!r} != {str(exp_ckpt)!r}")
        if "output" not in opts or Path(opts["output"]).resolve() != out_dir.resolve():
            reasons.append(f"cli_output={opts.get('output')!r} != {str(out_dir.resolve())!r}")
        if terrain == "stepping_stones_columns":
            if str(opts.get("levels", "")) != _expected_levels_str(terrain):
                reasons.append(f"cli_levels={opts.get('levels')!r} != {_expected_levels_str(terrain)!r}")
        else:
            if "levels" in opts and str(opts["levels"]) != _expected_levels_str(terrain):
                reasons.append(f"cli_levels={opts.get('levels')!r} != {_expected_levels_str(terrain)!r}")

    # 25-deg nominal slope cap metadata (regular entrypoint)
    if res.get("slopes_profile") != SLOPES_PROFILE:
        reasons.append(f"slopes_profile={res.get('slopes_profile')!r} != {SLOPES_PROFILE!r}")
    if res.get("slopes_cap_active") is not True:
        reasons.append(f"slopes_cap_active={res.get('slopes_cap_active')!r} != True")
    if not _close(res.get("slopes_max_angle_deg"), SLOPES_MAX_DEG, tol=1e-9):
        reasons.append(f"slopes_max_angle_deg={res.get('slopes_max_angle_deg')!r} != {SLOPES_MAX_DEG}")
    if not _close(res.get("slopes_max_ratio"), SLOPES_MAX_RATIO, tol=1e-9):
        reasons.append(f"slopes_max_ratio={res.get('slopes_max_ratio')!r} != tan(25deg)={SLOPES_MAX_RATIO}")
    if res.get("slopes_do_not_mix_with") != "legacy_uncapped":
        reasons.append(f"slopes_do_not_mix_with={res.get('slopes_do_not_mix_with')!r} != 'legacy_uncapped'")
    blocks_seen = res.get("slopes_cap_blocks_seen")
    blocks_clamped = res.get("slopes_cap_blocks_clamped")
    max_applied = res.get("slopes_cap_max_applied_ratio")
    max_orig = res.get("slopes_cap_max_orig_ratio")
    try:
        blocks_seen_i = int(blocks_seen)
        blocks_clamped_i = int(blocks_clamped)
    except Exception:
        blocks_seen_i = -1
        blocks_clamped_i = -1
        reasons.append(f"bad_slopes_cap_blocks seen={blocks_seen!r} clamped={blocks_clamped!r}")
    if terrain == "slopes":
        if blocks_seen_i <= 0:
            reasons.append(f"slopes_blocks_seen={blocks_seen_i} <= 0")
        if _is_num(max_applied) and _is_num(max_orig):
            if float(max_applied) > SLOPES_MAX_RATIO + 1e-6:
                reasons.append(f"slopes_max_applied_ratio={max_applied} > tan25 {SLOPES_MAX_RATIO}")
            if float(max_orig) > SLOPES_MAX_RATIO + 1e-12 and blocks_clamped_i <= 0:
                reasons.append("slopes_orig_over_cap_but_blocks_clamped==0")
        max_app_deg = res.get("slopes_cap_max_applied_nominal_deg")
        if _is_num(max_app_deg) and float(max_app_deg) > SLOPES_MAX_DEG + 0.05:
            reasons.append(f"slopes_max_applied_deg={max_app_deg} > {SLOPES_MAX_DEG}+0.05")
    else:
        if blocks_seen_i != 0 or blocks_clamped_i != 0:
            reasons.append(f"non-slope blocks_seen/clamped={blocks_seen_i}/{blocks_clamped_i} != 0/0")

    geom = res.get("terrain_geometry_sha256")
    if not isinstance(geom, str) or len(geom) < 16:
        reasons.append(f"bad_terrain_geometry_sha256={geom!r}")

    rows = res.get("rows")
    if not isinstance(rows, list) or len(rows) != 16:
        reasons.append(f"rows_len={len(rows) if isinstance(rows, list) else None} != 16")
        rows = rows if isinstance(rows, list) else []
    envs = []
    levels = set()
    for r in rows:
        if not isinstance(r, dict):
            reasons.append("row_not_object")
            continue
        for k in REQUIRED_ROW_KEYS:
            if k not in r:
                reasons.append(f"row_missing_key_{k}")
        for k in ("env", "level"):
            if k not in r or not _is_num(r.get(k)):
                reasons.append(f"row_bad_{k}={r.get(k)!r}")
        if "env" in r and _is_num(r.get("env")):
            envs.append(int(r["env"]))
        if "level" in r and _is_num(r.get("level")):
            levels.add(int(r["level"]))
        for k in ("survived", "passed"):
            if k in r and not isinstance(r.get(k), bool):
                reasons.append(f"row_{k}_not_bool env={r.get('env')!r}")
        for k in ("dx_m", "cmd_aligned_disp_m", "max_abs_dy_m", "yaw_end_deg", "max_abs_yaw_deg", "max_signed_lead_run", "max_abs22_run"):
            if k in r and not _is_num(r.get(k)):
                reasons.append(f"row_bad_{k}={r.get(k)!r} env={r.get('env')!r}")
        if terrain == "flat":
            segs = _flat_segments(r)
            if segs is None:
                reasons.append(f"flat_row_missing_valid_flat_breakdown env={r.get('env')!r}")
    if sorted(envs) != list(range(16)):
        reasons.append(f"row_envs={sorted(envs)} != 0..15")
    if levels != _expected_levels(terrain):
        reasons.append(f"row_levels={sorted(levels)} != {sorted(_expected_levels(terrain))}")
    meta = {
        "terrain_geometry_sha256": geom if isinstance(geom, str) else None,
        "n_rows": len(rows),
        "slopes_cap_blocks_seen": blocks_seen_i,
        "slopes_cap_blocks_clamped": blocks_clamped_i,
    }
    return reasons, meta


def _stats(vals: list[float], percentiles=(10, 50, 90, 95)) -> dict:
    xs = sorted(float(v) for v in vals if _is_num(v))
    if not xs:
        return {"n": 0, "mean": None, "min": None, "max": None, **{f"p{p}": None for p in percentiles}}
    n = len(xs)

    def pct(p):
        if n == 1:
            return xs[0]
        k = (n - 1) * (p / 100.0)
        f = int(math.floor(k))
        c = int(math.ceil(k))
        if f == c:
            return xs[f]
        return xs[f] * (c - k) + xs[c] * (k - f)

    out = {
        "n": n,
        "mean": round(sum(xs) / n, 6),
        "min": round(xs[0], 6),
        "max": round(xs[-1], 6),
    }
    for p in percentiles:
        out[f"p{p}"] = round(pct(p), 6)
    return out


def _mean(vals):
    xs = [float(v) for v in vals if _is_num(v)]
    return round(sum(xs) / len(xs), 6) if xs else None


def aggregate_rows(rows: list[dict]) -> dict:
    n = len(rows)
    passed = sum(1 for r in rows if bool(r.get("passed")))
    survived = sum(1 for r in rows if bool(r.get("survived")))
    fail_classes = Counter(str(r.get("fail_class")) for r in rows)
    return {
        "episodes": n,
        "passed": passed,
        "pass_rate": round(passed / n, 6) if n else None,
        "survived": survived,
        "survival_rate": round(survived / n, 6) if n else None,
        "fail_classes": dict(sorted(fail_classes.items())),
        "forward_distance_dx_m": _stats([r.get("dx_m") for r in rows], percentiles=(10, 50, 90)),
        "forward_distance_cmd_aligned_m": _stats(
            [r.get("cmd_aligned_disp_m") for r in rows], percentiles=(10, 50, 90)
        ),
        "cmd_aligned_vel_mean": _mean([r.get("cmd_aligned_vel_mean") for r in rows]),
        "lateral_drift_max_abs_dy_m": _stats([r.get("max_abs_dy_m") for r in rows], percentiles=(50, 95)),
        "lateral_drift_dy_abs_m": _stats(
            [abs(float(r.get("dy_m"))) for r in rows if _is_num(r.get("dy_m"))], percentiles=(50, 95)
        ),
        "yaw_max_abs_deg": _stats([r.get("max_abs_yaw_deg") for r in rows], percentiles=(50, 95)),
        "yaw_abs_end_deg": _stats(
            [abs(float(r.get("yaw_end_deg"))) for r in rows if _is_num(r.get("yaw_end_deg"))],
            percentiles=(50, 95),
        ),
        "signed_lead_run": _stats([r.get("max_signed_lead_run") for r in rows], percentiles=(50, 95)),
        "abs22_run": _stats([r.get("max_abs22_run") for r in rows], percentiles=(50, 95)),
        "min_h_min": round(min(float(r["min_h"]) for r in rows if _is_num(r.get("min_h"))), 4)
        if any(_is_num(r.get("min_h")) for r in rows)
        else None,
        "excess_deg_max": round(max(float(r["excess_deg"]) for r in rows if _is_num(r.get("excess_deg"))), 4)
        if any(_is_num(r.get("excess_deg")) for r in rows)
        else None,
    }


def paired_wlt(env_pairs: list[dict]) -> dict:
    win = loss = both_pass = both_fail = 0
    for ep in env_pairs:
        pa = bool(ep["r5"]["passed"])
        pb = bool(ep["fusion_plus1600"]["passed"])
        if pb and not pa:
            win += 1
        elif pa and not pb:
            loss += 1
        elif pa and pb:
            both_pass += 1
        else:
            both_fail += 1
    return {
        "pairs": len(env_pairs),
        "win": win,
        "loss": loss,
        "both_pass": both_pass,
        "both_fail": both_fail,
        "net_delta": win - loss,
    }


def _diff_summary(a: dict, b: dict, wlt: dict) -> dict:
    def d(path_a, path_b):
        va = a
        vb = b
        for k in path_a.split("."):
            va = va.get(k) if isinstance(va, dict) else None
        for k in path_b.split("."):
            vb = vb.get(k) if isinstance(vb, dict) else None
        if _is_num(va) and _is_num(vb):
            return round(float(vb) - float(va), 6)
        return None

    return {
        "definition": "fusion_plus1600 minus r5",
        "passed_delta": (b["passed"] - a["passed"]) if _is_num(a["passed"]) and _is_num(b["passed"]) else None,
        "pass_rate_delta": d("pass_rate", "pass_rate"),
        "survived_delta": (b["survived"] - a["survived"]) if _is_num(a["survived"]) and _is_num(b["survived"]) else None,
        "survival_rate_delta": d("survival_rate", "survival_rate"),
        "paired_net_delta_win_minus_loss": wlt["net_delta"],
        "forward_distance_dx_m_mean_delta": d("forward_distance_dx_m.mean", "forward_distance_dx_m.mean"),
        "forward_distance_dx_m_median_delta": d("forward_distance_dx_m.p50", "forward_distance_dx_m.p50"),
        "forward_distance_cmd_aligned_m_mean_delta": d(
            "forward_distance_cmd_aligned_m.mean", "forward_distance_cmd_aligned_m.mean"
        ),
        "forward_distance_cmd_aligned_m_median_delta": d(
            "forward_distance_cmd_aligned_m.p50", "forward_distance_cmd_aligned_m.p50"
        ),
        "lateral_drift_max_abs_dy_m_mean_delta": d(
            "lateral_drift_max_abs_dy_m.mean", "lateral_drift_max_abs_dy_m.mean"
        ),
        "lateral_drift_max_abs_dy_m_p95_delta": d(
            "lateral_drift_max_abs_dy_m.p95", "lateral_drift_max_abs_dy_m.p95"
        ),
        "yaw_max_abs_deg_mean_delta": d("yaw_max_abs_deg.mean", "yaw_max_abs_deg.mean"),
        "yaw_max_abs_deg_p95_delta": d("yaw_max_abs_deg.p95", "yaw_max_abs_deg.p95"),
        "yaw_abs_end_deg_median_delta": d("yaw_abs_end_deg.p50", "yaw_abs_end_deg.p50"),
        "signed_lead_run_mean_delta": d("signed_lead_run.mean", "signed_lead_run.mean"),
        "signed_lead_run_p95_delta": d("signed_lead_run.p95", "signed_lead_run.p95"),
        "signed_lead_run_max_delta": d("signed_lead_run.max", "signed_lead_run.max"),
        "abs22_run_mean_delta": d("abs22_run.mean", "abs22_run.mean"),
    }


def summarize_group(env_pairs: list[dict]) -> dict:
    rows_a = [ep["r5"] for ep in env_pairs]
    rows_b = [ep["fusion_plus1600"] for ep in env_pairs]
    a = aggregate_rows(rows_a)
    b = aggregate_rows(rows_b)
    wlt = paired_wlt(env_pairs)
    return {
        "pairs": len(env_pairs),
        "episodes": len(env_pairs),
        "r5": a,
        "fusion_plus1600": b,
        "paired_wlt": wlt,
        "diff": _diff_summary(a, b, wlt),
    }


def summarize_scope(env_pairs: list[dict], name: str, target_pairs: int = EXPECTED_PAIRS) -> dict:
    def by_key(keyfn):
        buckets = defaultdict(list)
        for ep in env_pairs:
            buckets[keyfn(ep)].append(ep)
        return {str(k): summarize_group(v) for k, v in sorted(buckets.items(), key=lambda kv: str(kv[0]))}

    sd = [ep for ep in env_pairs if ep["terrain"] == "stairs_down"]
    sd_by_cond = {
        c: summarize_group([ep for ep in sd if ep["cond"] == c]) for c in PRIMARY_CONDS
    }
    low = [ep for ep in env_pairs if ep["cond"] in LOWFRIC_CONDS]
    nom = [ep for ep in env_pairs if ep["cond"] in NOMINAL_CONDS]
    maxdif = [
        ep
        for ep in env_pairs
        if (ep["terrain"] == "stepping_stones_columns" and int(ep["level"]) == 6)
        or (ep["terrain"] not in ("flat", "stepping_stones_columns") and int(ep["level"]) == 8)
    ]
    sd_overall = summarize_group(sd)
    return {
        "name": name,
        "pair_unit": "(condition, terrain, env) paired episode",
        "pairs": len(env_pairs),
        "episodes": len(env_pairs),
        "expected_target_pairs": int(target_pairs),
        "completion_rate": round(len(env_pairs) / target_pairs, 6) if target_pairs else None,
        "overall": summarize_group(env_pairs),
        "by_condition": by_key(lambda ep: ep["cond"]),
        "by_terrain": by_key(lambda ep: ep["terrain"]),
        "stairs_down": {
            "definition": "terrain == stairs_down, all 4 primary conditions",
            "overall": sd_overall,
            "by_condition": sd_by_cond,
            "lead_run_focus": {
                "metric": "max_signed_lead_run (重点下楼连续领先拍数)",
                "r5": sd_overall["r5"]["signed_lead_run"],
                "fusion_plus1600": sd_overall["fusion_plus1600"]["signed_lead_run"],
                "diff_mean": sd_overall["diff"]["signed_lead_run_mean_delta"],
                "diff_p95": sd_overall["diff"]["signed_lead_run_p95_delta"],
                "diff_max": sd_overall["diff"]["signed_lead_run_max_delta"],
            },
            "abs22_run_focus": {
                "metric": "max_abs22_run",
                "r5": sd_overall["r5"]["abs22_run"],
                "fusion_plus1600": sd_overall["fusion_plus1600"]["abs22_run"],
                "diff_mean": sd_overall["diff"]["abs22_run_mean_delta"],
            },
        },
        "low_friction": {
            "definition": "conditions starting with lowfric (lowfric_asym_d6_30ms + lowfric_asym_d4_20ms)",
            "conditions": list(LOWFRIC_CONDS),
            "overall": summarize_group(low),
            "by_condition": {c: summarize_group([ep for ep in low if ep["cond"] == c]) for c in LOWFRIC_CONDS},
            "by_terrain": {t: summarize_group([ep for ep in low if ep["terrain"] == t]) for t in ALL7},
        },
        "nominal": {
            "definition": "conditions starting with nom_ (nom_d4_20ms + nom_d6_30ms)",
            "conditions": list(NOMINAL_CONDS),
            "overall": summarize_group(nom),
            "by_condition": {c: summarize_group([ep for ep in nom if ep["cond"] == c]) for c in NOMINAL_CONDS},
            "by_terrain": {t: summarize_group([ep for ep in nom if ep["terrain"] == t]) for t in ALL7},
        },
        "max_difficulty": {
            "definition": "non-flat highest tier: L8 for stairs_down/stairs_up/slopes/gap/low_platforms; L6 for stepping_stones_columns; all 4 conds",
            "overall": summarize_group(maxdif),
            "by_terrain": {t: summarize_group([ep for ep in maxdif if ep["terrain"] == t])
                           for t in ALL7 if t != "flat"},
            "by_condition": {c: summarize_group([ep for ep in maxdif if ep["cond"] == c]) for c in PRIMARY_CONDS},
        },
    }


def _flat_scope_breakdown(env_pairs: list[dict]) -> tuple[list[dict], list[dict]]:
    included, excluded = [], []
    for ep in env_pairs:
        if ep["terrain"] == "flat" and bool(ep.get("flat_active_vy")):
            excluded.append(ep)
        else:
            included.append(ep)
    return included, excluded


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--eval-dir", type=Path, default=None,
                    help="Optional override; default is <project root>/evals_r5_vs_fusion_plus1600_612261")
    args = ap.parse_args()
    t0 = time.time()
    eval_dir = (args.eval_dir if args.eval_dir is not None else DEFAULT_EVAL_DIR).resolve()
    arms = ("r5", "fusion_plus1600")

    env_pairs: list[dict] = []
    missing_results: list[dict] = []
    invalid_results: list[dict] = []
    invalid_pairs: list[dict] = []
    results_found = 0
    results_validated = 0
    batch_results_ok = 0
    total_batches = len(PRIMARY_CONDS) * len(ALL7)

    pair_idx = 0
    for cond in PRIMARY_CONDS:
        for terrain in ALL7:
            pair_idx += 1
            seed = SEEDS[terrain]
            loaded = {}
            arm_errors = {}
            arm_meta = {}
            for arm in arms:
                rp = eval_dir / arm / cond / terrain / "result.json"
                if not rp.is_file():
                    missing_results.append({
                        "arm": arm, "condition": cond, "terrain": terrain,
                        "path": str(rp), "kind": "missing_file",
                    })
                    arm_errors[arm] = ["result_json_missing"]
                    continue
                results_found += 1
                try:
                    res = json.loads(rp.read_text())
                except Exception as exc:
                    arm_errors[arm] = [f"json_load_error: {type(exc).__name__}: {exc}"]
                    invalid_results.append({
                        "arm": arm, "condition": cond, "terrain": terrain,
                        "path": str(rp), "reasons": arm_errors[arm],
                    })
                    continue
                reasons, meta = validate_arm_result(res, arm, cond, terrain, seed, rp.parent)
                if reasons:
                    arm_errors[arm] = reasons
                    invalid_results.append({
                        "arm": arm, "condition": cond, "terrain": terrain,
                        "path": str(rp), "reasons": reasons,
                    })
                else:
                    loaded[arm] = res
                    arm_meta[arm] = meta
                    results_validated += 1

            pair_reasons: list[str] = []
            for arm in arms:
                for err in arm_errors.get(arm, []):
                    pair_reasons.append(f"{arm}:{err}")
            if not pair_reasons:
                ra = loaded["r5"]
                rb = loaded["fusion_plus1600"]
                if arm_meta["r5"]["terrain_geometry_sha256"] != arm_meta["fusion_plus1600"]["terrain_geometry_sha256"]:
                    pair_reasons.append("paired_terrain_geometry_sha256_mismatch")
                rows_a = {int(r["env"]): r for r in ra.get("rows", [])}
                rows_b = {int(r["env"]): r for r in rb.get("rows", [])}
                if sorted(rows_a) != sorted(rows_b):
                    pair_reasons.append(f"paired_env_set_mismatch:{sorted(rows_a)}!={sorted(rows_b)}")
                else:
                    for eid in range(16):
                        if int(rows_a[eid]["level"]) != int(rows_b[eid]["level"]):
                            pair_reasons.append(f"paired_level_mismatch env={eid}")
                            break
                        if terrain == "flat":
                            sa = _flat_segments(rows_a[eid])
                            sb = _flat_segments(rows_b[eid])
                            if sa is None or sb is None:
                                pair_reasons.append(f"paired_flat_breakdown_missing env={eid}")
                                break
                            sig_a = [(x[0], x[1], x[2]) for x in sa]
                            sig_b = [(x[0], x[1], x[2]) for x in sb]
                            if sig_a != sig_b:
                                pair_reasons.append(f"paired_flat_command_breakdown_axes_mismatch env={eid}")
                                break
                            for xa, xb in zip(sa, sb):
                                if abs(xa[3] - xb[3]) > 1e-4:
                                    pair_reasons.append(f"paired_flat_command_breakdown_req_mismatch env={eid}")
                                    break
            if pair_reasons:
                invalid_pairs.append({
                    "condition": cond, "terrain": terrain, "seed": seed,
                    "reasons": pair_reasons[:30],
                    "n_reasons": len(pair_reasons),
                })
                status_line = f"INVALID pair {cond}/{terrain} reasons={len(pair_reasons)}"
            else:
                batch_results_ok += 1
                for eid in range(16):
                    ra_row = rows_a[eid]
                    rb_row = rows_b[eid]
                    active_flat_vy = False
                    if terrain == "flat":
                        sa = _flat_segments(ra_row) or []
                        sb = _flat_segments(rb_row) or []
                        active_flat_vy = _row_active_flat_vy(sa) or _row_active_flat_vy(sb)
                    env_pairs.append({
                        "cond": cond,
                        "terrain": terrain,
                        "seed": seed,
                        "env": eid,
                        "level": int(ra_row["level"]),
                        "r5": ra_row,
                        "fusion_plus1600": rb_row,
                        "flat_active_vy": bool(active_flat_vy),
                    })
                status_line = "OK"
            sys.stderr.write(
                f"[progress] batch {pair_idx}/{total_batches} {cond}/{terrain}: "
                f"results_found={results_found}/56 results_validated={results_validated} "
                f"valid_pairs={len(env_pairs)}/{EXPECTED_PAIRS} "
                f"missing_results={len(missing_results)} invalid_batches={len(invalid_pairs)} {status_line}\n"
            )
            sys.stderr.flush()

    primary_scope = summarize_scope(env_pairs, "primary_448_all_complete_valid_pairs", EXPECTED_PAIRS)
    deploy_pairs, excluded_flat_active = _flat_scope_breakdown(env_pairs)
    deploy_scope = summarize_scope(
        deploy_pairs,
        "deploy_scope_excluding_flat_active_vy",
        len(deploy_pairs),
    )
    flat_total = sum(1 for ep in env_pairs if ep["terrain"] == "flat")
    active_flat_by_cond = {c: 0 for c in PRIMARY_CONDS}
    active_flat_envs = []
    for ep in env_pairs:
        if ep["terrain"] == "flat" and ep["flat_active_vy"]:
            active_flat_by_cond[ep["cond"]] += 1
            active_flat_envs.append(f"{ep['cond']}:env{ep['env']}")
    excluded_summary = summarize_group(excluded_flat_active)
    flat_detection = {
        "method": "flat_breakdown.segments axis==1 with |req|>1e-6 in either arm (command-derived, paired arms cross-checked); any arm active excludes the pair",
        "total_flat_pairs": flat_total,
        "flat_active_vy_pairs": len(excluded_flat_active),
        "flat_active_vy_by_condition": active_flat_by_cond,
        "flat_active_vy_envs": active_flat_envs,
        "deploy_scope_pairs": len(deploy_pairs),
    }

    # per-terrain geometry hash consistency across all validated batches (informational + strict pair-level)
    geom_by_terrain = defaultdict(set)
    for cond in PRIMARY_CONDS:
        for terrain in ALL7:
            for arm in arms:
                rp = eval_dir / arm / cond / terrain / "result.json"
                if rp.is_file():
                    try:
                        res = json.loads(rp.read_text())
                    except Exception:
                        continue
                    g = res.get("terrain_geometry_sha256")
                    if isinstance(g, str) and g:
                        geom_by_terrain[terrain].add(g)

    status = "COMPLETE" if len(env_pairs) == EXPECTED_PAIRS else ("NO_RESULTS_YET" if results_found == 0 else "PARTIAL")
    result = {
        "status": status,
        "read_only": True,
        "cpu_only": True,
        "generated_utc": time.strftime("%Y-%m-%d %H:%M:%S UTC", time.gmtime()),
        "project_root": str(ROOT),
        "results_dir": str(eval_dir),
        "results_dir_exists": eval_dir.is_dir(),
        "arms": {
            arm: {
                "ckpt_expected": str((ROOT / ARM_CFG[arm]["ckpt_rel"]).resolve()),
                "sha256_expected": ARM_CFG[arm]["sha256"],
            } for arm in arms
        },
        "protocol": {
            "ALL7": ALL7,
            "PRIMARY_CONDS": list(PRIMARY_CONDS),
            "seeds": SEEDS,
            "condition_specs": COND_SPECS,
            "expected_pairs": EXPECTED_PAIRS,
            "expected_batches_per_arm": total_batches,
            "expected_results_files": 2 * total_batches,
            "envs_per_batch": 16,
            "levels_expected": {t: sorted(_expected_levels(t)) for t in ALL7},
            "slopes_profile": SLOPES_PROFILE,
            "slopes_max_angle_deg": SLOPES_MAX_DEG,
            "slopes_max_ratio_tan25": SLOPES_MAX_RATIO,
            "pair_unit": "one (condition, terrain, env) paired episode; 448 total pairs",
        },
        "progress": {
            "batches_scanned": total_batches,
            "batches_valid": batch_results_ok,
            "results_found": results_found,
            "results_validated": results_validated,
            "results_expected": 2 * total_batches,
            "pairs_valid": len(env_pairs),
            "pairs_expected": EXPECTED_PAIRS,
            "completion_fraction": round(len(env_pairs) / EXPECTED_PAIRS, 6),
            "missing_results": missing_results,
            "invalid_results": invalid_results,
            "invalid_pairs": invalid_pairs,
        },
        "validation_criteria": [
            "complete paired result.json for both arms (16 envs)",
            "arm checkpoint path + actual_ckpt_sha256 exact R5/fusion_plus1600 hashes",
            "terrain name, seed 61226101..61226107, row levels (flat L0; stepping stones L1..6; other non-flat L2/4/6/8)",
            "CLI: eval_r6e_diag_regular.py --worker --noisy-depth --cfg-mode off --cfg-scale 1.0, delay_substeps/ticks/ms, static/dynamic and foot-mu limits, checkpoint/output, no legacy_uncapped",
            "readback: ground_static/dynamic readback, foot_mu readback_eq_precreate both True, non_foot_max_diff==0",
            "paired arms: same 16 envs/levels, same terrain_geometry_sha256, same flat command breakdown axes/timing/req",
            "25-deg cap: slopes_profile=cap_25deg, cap_active=True, max_angle_deg=25.0, max_ratio=tan(25), blocks clamped, slopes terrain blocks_seen>0, non-slopes blocks_seen/clamped==0",
        ],
        "terrain_geometry_consistency": {
            t: {
                "unique_hash_count": len(v),
                "hashes": sorted(v),
            } for t, v in sorted(geom_by_terrain.items())
        },
        "primary_448": primary_scope,
        "excl_flat_active_vy_deploy_scope": {
            **deploy_scope,
            "excluded_flat_active_vy_pairs": len(excluded_flat_active),
            "excluded_flat_active_vy": {
                "pairs": excluded_summary["pairs"],
                "summary": excluded_summary,
            },
            "detection": flat_detection,
        },
        "flat_active_vy_detection": flat_detection,
        "elapsed_s": round(time.time() - t0, 3),
    }
    sys.stdout.write(json.dumps(result, indent=2, ensure_ascii=False) + "\n")
    sys.stdout.flush()


if __name__ == "__main__":
    main()
