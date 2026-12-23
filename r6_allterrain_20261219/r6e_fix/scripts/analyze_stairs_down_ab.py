#!/usr/bin/env python3
"""Analyze frozen paired stairs_down handback A/B runs (Task 3, CPU-only).

Reads ``pair1_A`` / ``pair1_B`` / ``pair2_A`` / ``pair2_B`` ``ab_run_summary.json``
under ``--root`` (default: ../ab_stairs_down_handback relative to this script) and
writes ``ab_analysis.json`` + ``AB_REPORT.md`` under ``--out`` (default: root/summary).

Hard assertions:
  * same seed -> init_state_sha256 and per-env init hashes bit-identical;
  * per-step state digests bit-identical through B's first delayed non-scheduled
    handback decision tick (state digest at that tick is computed BEFORE decision);
  * both arms vy_zero_all=True, identical schedule hashes, identical student and
    teacher checkpoint SHA-256, identical frozen control config (levels/delay/etc).

Decision rule:
  adopt only if recapture improvement is consistent in BOTH seeds (primary:
  20-frame/<=19-tick retrigger rate strictly lower; per-100-student-second
  non-scheduled retakeover rate non-worse; hard_tilt guard non-worse), survival
  and forward progress do not regress in either seed, and student execution was
  not suppressed beyond explicit thresholds.
  Otherwise: keep_original if any substantive harm/guardrail failure (survival /
  forward / student-exec suppression / recapture worse in any seed), else
  uncertain for one-seed-only/mixed evidence, else keep_original when no seed
  shows improvement.
"""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
from typing import Any


S400_SHA256 = "f01ec85b8a72c87e3f44cb671fab45231254a71e67b9d82c1bbcbb1c15e44546"
STAIRS_DOWN_TEACHER_SHA256 = "e89febf95b6e35e7de1ee5cf82531b068db3a7d5603d0d8fb3eddb538cb1c7a5"

# Explicit "not bought by suppressing student execution" thresholds.
STUDENT_FRAC_DROP_MAX = 0.05
STUDENT_SEC_REL_DROP_MAX = 0.10
STUDENT_SEC_ABS_DROP_MAX = 1.0
EPS = 1e-9


def _q(vals: list[float]) -> dict:
    if not vals:
        return {"count": 0, "min": None, "p10": None, "p25": None, "median": None, "p75": None, "p90": None, "max": None, "mean": None}
    a = sorted(float(x) for x in vals)
    n = len(a)
    def pct(p: float) -> float:
        if n == 1:
            return a[0]
        pos = (n - 1) * p / 100.0
        lo = int(math.floor(pos))
        hi = int(math.ceil(pos))
        if lo == hi:
            return a[lo]
        return a[lo] + (a[hi] - a[lo]) * (pos - lo)
    return {
        "count": n,
        "min": round(a[0], 6),
        "p10": round(pct(10), 6),
        "p25": round(pct(25), 6),
        "median": round(pct(50), 6),
        "p75": round(pct(75), 6),
        "p90": round(pct(90), 6),
        "max": round(a[-1], 6),
        "mean": round(sum(a) / n, 6),
    }


def _load_json(path: Path) -> dict:
    if not path.exists():
        raise FileNotFoundError(f"Missing A/B summary: {path}")
    d = json.loads(path.read_text())
    if d.get("status") != "AB_DIAG_SUMMARY_OK":
        raise AssertionError(f"{path}: unexpected status {d.get('status')!r}")
    return d


def _arm_metrics(payload: dict) -> dict:
    """Recompute arm-level metrics from per_env (32 envs, no omissions)."""
    arm = payload.get("arm")
    if arm not in ("A", "B"):
        raise AssertionError(f"Unexpected arm {arm!r}")
    rows = payload.get("per_env")
    if not isinstance(rows, list) or len(rows) != int(payload.get("num_envs", -1)):
        raise AssertionError(f"{arm}: per_env must have num_envs rows")
    n = len(rows)
    if n != 32:
        raise AssertionError(f"{arm}: expected 32 paired envs, got {n}")
    if [int(r["env"]) for r in rows] != list(range(n)):
        raise AssertionError(f"{arm}: per_env env indices must be exactly 0..31")

    tot_ticks = sum(int(r["ticks"]) for r in rows)
    st_sec = sum(float(r["student_seconds"]) for r in rows)
    te_sec = sum(float(r["teacher_seconds"]) for r in rows)
    st_ticks = sum(int(r["student_ticks"]) for r in rows)
    te_ticks = sum(int(r["teacher_ticks"]) for r in rows)
    if st_ticks + te_ticks != tot_ticks:
        raise AssertionError(f"{arm}: student_ticks + teacher_ticks != ticks")

    seg_secs: list[float] = []
    seg_ticks: list[int] = []
    handbacks: list[dict] = []
    for r in rows:
        seg_ticks.extend(int(x) for x in r.get("student_segments_ticks", []))
        seg_secs.extend(float(x) for x in r.get("student_segments_seconds", []))
        handbacks.extend(dict(e) for e in r.get("handback_events", []))
        # Recount events from per-env list in case runner's aggregates are absent.
        if int(r.get("handback_count", len(r.get("handback_events", [])))) != len(r.get("handback_events", [])):
            raise AssertionError(f"{arm}: env {r['env']} handback_count mismatch")

    n_hand = len(handbacks)
    n_retrig = sum(1 for e in handbacks if e.get("retrigger_le19"))
    n_retrig_ht = sum(1 for e in handbacks if e.get("retrigger_le19") and e.get("retrigger_hard_tilt"))
    n_trunc = sum(1 for e in handbacks if e.get("right_truncated_lt20"))
    n_obs20 = n_hand - n_trunc
    ns_take = sum(int(r.get("nonscheduled_takeover_events", 0)) for r in rows)
    ns_ht = sum(int(r.get("nonscheduled_hard_tilt_takeover_events", 0)) for r in rows)
    renewal_total = sum(int(r.get("teacher_renewal_events", 0)) for r in rows)
    unret_total = sum(1 for r in rows if r.get("teacher_segments_unreturned_at_episode_end"))
    unret_ns = sum(
        1 for r in rows
        if r.get("teacher_segments_unreturned_at_episode_end")
        and r.get("teacher_segment_unreturned_origin") == "nonscheduled"
    )
    timeout_seg = sum(int(r.get("timeout_120_unachieved_segments", 0)) for r in rows)
    timeout_after = sum(int(r.get("timeout_120_teacher_ticks_after", 0)) for r in rows)
    timeout_hb_events = sum(1 for e in handbacks if e.get("timeout_120_unachieved"))

    body_dx = sum(float(r.get("actual_body_dx", 0.0)) for r in rows)
    cmd_int = sum(float(r.get("cmd_vx_integral", 0.0)) for r in rows)
    body_dy = sum(float(r.get("actual_body_dy", 0.0)) for r in rows)
    body_dy_abs = sum(abs(float(r.get("actual_body_dy", 0.0))) for r in rows)
    dx_m_total = sum(float(r.get("dx_m", 0.0)) for r in rows)
    max_y_total = sum(float(r.get("max_abs_world_y_minus_y0", 0.0)) for r in rows)
    max_y_max = max((float(r.get("max_abs_world_y_minus_y0", 0.0)) for r in rows), default=0.0)
    survived = sum(1 for r in rows if r.get("survived"))
    terminated = sum(1 for r in rows if r.get("terminated"))
    goal = sum(1 for r in rows if r.get("goal_reached"))

    m = {
        "n_envs": n,
        "episode_ticks_total": tot_ticks,
        "episode_seconds_total": round(tot_ticks * float(payload["dt"]), 6),
        "student_ticks_total": st_ticks,
        "teacher_ticks_total": te_ticks,
        "student_seconds_total": round(st_sec, 6),
        "teacher_seconds_total": round(te_sec, 6),
        "student_exec_fraction": round(st_sec / (st_sec + te_sec), 6) if (st_sec + te_sec) > 0 else 0.0,
        "teacher_fraction": round(te_sec / (st_sec + te_sec), 6) if (st_sec + te_sec) > 0 else 0.0,
        "n_student_segments_total": len(seg_ticks),
        "student_segment_ticks_stats": _q([float(x) for x in seg_ticks]),
        "student_segment_seconds_stats": _q(seg_secs),
        "survived_count": int(survived),
        "terminated_count": int(terminated),
        "goal_reached_count": int(goal),
        "survival_rate": round(survived / n, 6),
        "goal_reached_rate": round(goal / n, 6),
        "forward_actual_body_dx_sum": round(body_dx, 6),
        "cmd_vx_integral_sum": round(cmd_int, 6),
        "vx_tracking_ratio_aggregate": round(body_dx / cmd_int, 6) if abs(cmd_int) > 1e-9 else None,
        "dx_m_total": round(dx_m_total, 6),
        "dx_m_mean": round(dx_m_total / n, 6),
        "body_dy_sum": round(body_dy, 6),
        "abs_body_dy_sum": round(body_dy_abs, 6),
        "max_abs_world_y_minus_y0_max": round(max_y_max, 6),
        "max_abs_world_y_minus_y0_mean": round(max_y_total / n, 6),
        "n_handback_events_total": int(n_hand),
        "handback_rule_counts": {},
        "n_retrigger_le19": int(n_retrig),
        "retrigger_le19_rate_all_handbacks": round(n_retrig / n_hand, 6) if n_hand else None,
        "retrigger_le19_rate_observable_ge20_ticks": round(n_retrig / n_obs20, 6) if n_obs20 else None,
        "n_handback_events_right_truncated_lt20": int(n_trunc),
        "n_handback_events_observable_ge20_ticks": int(n_obs20),
        "n_retrigger_le19_hard_tilt": int(n_retrig_ht),
        "retrigger_le19_hard_tilt_rate_all_handbacks": round(n_retrig_ht / n_hand, 6) if n_hand else None,
        "nonscheduled_takeover_events_total": int(ns_take),
        "nonscheduled_hard_tilt_takeover_events": int(ns_ht),
        "nonscheduled_takeover_events_per_100_student_seconds": round(ns_take * 100.0 / st_sec, 6) if st_sec > 0 else None,
        "nonscheduled_hard_tilt_events_per_100_student_seconds": round(ns_ht * 100.0 / st_sec, 6) if st_sec > 0 else None,
        "window20_retrigger_events_per_100_student_seconds": round(n_retrig * 100.0 / st_sec, 6) if st_sec > 0 else None,
        "window20_hard_tilt_retrigger_events_per_100_student_seconds": round(n_retrig_ht * 100.0 / st_sec, 6) if st_sec > 0 else None,
        "teacher_renewal_events_total": int(renewal_total),
        "teacher_segments_unreturned_at_episode_end_total": int(unret_total),
        "teacher_segments_unreturned_at_episode_end_nonscheduled": int(unret_ns),
        "timeout_120_unachieved_segments_total": int(timeout_seg),
        "timeout_120_teacher_ticks_after_total": int(timeout_after),
        "timeout_120_handback_events_total": int(timeout_hb_events),
        "b_delayed_handback_hold_ticks": int(payload.get("b_delayed_handback_hold_ticks", 0)),
        "first_b_delay_step": payload.get("first_b_delay_step"),
    }
    rules: dict[str, int] = {}
    for e in handbacks:
        k = str(e.get("rule"))
        rules[k] = rules.get(k, 0) + 1
    m["handback_rule_counts"] = rules

    # Consistency against runner's own aggregate summary (hard check for key totals).
    s = payload.get("summary", {})
    for k in ("survived_count", "n_handback_events_total", "n_retrigger_le19", "nonscheduled_takeover_events_total"):
        if k in s and int(s[k]) != int(m[k]):
            raise AssertionError(f"{arm}: summary[{k}]={s[k]} != recomputed {m[k]}")
    if "student_seconds_total" in s and abs(float(s["student_seconds_total"]) - float(m["student_seconds_total"])) > 1e-3:
        raise AssertionError(f"{arm}: summary student_seconds_total mismatch")
    return m


def _assert_pair_identical_until_divergence(a: dict, b: dict, pair_label: str) -> dict:
    # Frozen settings / weights / commands must match.
    for key in ("seed", "terrain", "num_envs", "seconds", "dt", "delay_substeps", "delay_ticks",
                "ground_static", "ground_dynamic", "levels", "level_pool", "schedule_kind",
                "schedule_mode", "schedule_sha256", "student_sha256", "teacher_sha256", "student_ckpt",
                "teacher_ckpt", "vy_zero_all"):
        if a.get(key) != b.get(key):
            raise AssertionError(f"{pair_label}: arm A/B mismatch on {key}: {a.get(key)!r} != {b.get(key)!r}")
    if a.get("vy_zero_all") is not True or b.get("vy_zero_all") is not True:
        raise AssertionError(f"{pair_label}: both arms must have vy_zero_all=True")
    if a.get("student_sha256") != S400_SHA256:
        raise AssertionError(f"{pair_label}: student SHA is not frozen s400: {a.get('student_sha256')}")
    if a.get("teacher_sha256") != STAIRS_DOWN_TEACHER_SHA256:
        raise AssertionError(f"{pair_label}: teacher SHA is not accepted stairs_down: {a.get('teacher_sha256')}")
    if a.get("init_state_sha256") != b.get("init_state_sha256"):
        raise AssertionError(f"{pair_label}: init_state_sha256 differs between A and B")
    pa = a.get("per_env_init_state_sha256", [])
    pb = b.get("per_env_init_state_sha256", [])
    if len(pa) != 32 or pa != pb:
        raise AssertionError(f"{pair_label}: per_env_init_state_sha256 differs (or wrong length)")
    da = a.get("per_step_state_digest_sha256", [])
    db = b.get("per_step_state_digest_sha256", [])
    if not da or not db:
        raise AssertionError(f"{pair_label}: missing per_step_state_digest_sha256")
    first_b_delay = b.get("first_b_delay_step")
    if first_b_delay is not None:
        idx = int(first_b_delay)
        if idx < 0:
            raise AssertionError(f"{pair_label}: negative first_b_delay_step={idx}")
        if len(da) <= idx or len(db) <= idx:
            raise AssertionError(f"{pair_label}: digest arrays shorter than first_b_delay_step={idx}")
        if da[:idx + 1] != db[:idx + 1]:
            mismatch = next(i for i, (x, y) in enumerate(zip(da[:idx + 1], db[:idx + 1])) if x != y)
            raise AssertionError(
                f"{pair_label}: state digests differ before/at first B delayed handback step={idx} (first mismatch at step {mismatch})"
            )
        checked_through = idx
        check_mode = "through first_b_delay_step inclusive (digest computed before decision)"
    else:
        if len(da) != len(db) or da != db:
            raise AssertionError(f"{pair_label}: B has no delayed handback but per-step digests differ")
        checked_through = len(da) - 1
        check_mode = "full trajectory (B never held a non-scheduled timer handback)"

    first_mismatch = None
    for i, (x, y) in enumerate(zip(da, db)):
        if x != y:
            first_mismatch = i
            break
    if len(da) != len(db) and first_mismatch is None:
        first_mismatch = min(len(da), len(db))
    if first_b_delay is not None and first_mismatch is not None and first_mismatch <= int(first_b_delay):
        raise AssertionError(f"{pair_label}: first digest mismatch at {first_mismatch} <= first_b_delay_step {first_b_delay}")
    return {
        "seed": int(a["seed"]),
        "init_state_sha256_equal": True,
        "per_env_init_state_sha256_equal": True,
        "digest_prefix_identical_steps": int(checked_through + 1),
        "digest_check_mode": check_mode,
        "first_b_delay_step": first_b_delay,
        "first_digest_mismatch_step": first_mismatch,
        "digest_lengths": [len(da), len(db)],
    }


def _paired_env_deltas(a: dict, b: dict) -> dict:
    ra = {int(r["env"]): r for r in a["per_env"]}
    rb = {int(r["env"]): r for r in b["per_env"]}
    if sorted(ra) != sorted(rb) or len(ra) != 32:
        raise AssertionError("Paired env indices mismatch or not 32")
    metrics = [
        "student_seconds", "teacher_seconds", "student_exec_fraction", "ticks",
        "dx_m", "distance_m", "actual_body_dx", "actual_body_dy",
        "max_abs_world_y_minus_y0", "timeout_120_unachieved_segments",
        "timeout_120_teacher_ticks_after", "nonscheduled_takeover_events",
        "nonscheduled_hard_tilt_takeover_events", "teacher_renewal_events",
    ]
    out = {}
    for k in metrics:
        diffs = [float(rb[i].get(k, 0.0)) - float(ra[i].get(k, 0.0)) for i in range(32)]
        out[k] = {
            "mean": round(sum(diffs) / 32.0, 6),
            "median": round(_q(diffs)["median"], 6) if _q(diffs)["median"] is not None else None,
            "min": round(min(diffs), 6),
            "max": round(max(diffs), 6),
        }
    # Binary/event paired deltas.
    def count_retrig(r: dict) -> int:
        return sum(1 for e in r.get("handback_events", []) if e.get("retrigger_le19"))
    diffs_retrig = [count_retrig(rb[i]) - count_retrig(ra[i]) for i in range(32)]
    out["retrigger_le19_events_per_env"] = {
        "mean": round(sum(diffs_retrig) / 32.0, 6),
        "median": round(float(_q([float(x) for x in diffs_retrig])["median"]), 6),
        "min": min(diffs_retrig), "max": max(diffs_retrig), "sum": sum(diffs_retrig),
    }
    out["survived_count_delta"] = int(sum(1 for i in range(32) if rb[i].get("survived")) - sum(1 for i in range(32) if ra[i].get("survived")))
    return out


def _seed_decision_checks(ma: dict, mb: dict) -> dict:
    def strict_lower(xa, xb) -> bool:
        return xa is not None and xb is not None and float(xb) < float(xa) - EPS

    def nonworse(xa, xb, eps: float = EPS) -> bool:
        if xa is None or xb is None:
            return xa is None and xb is None
        return float(xb) <= float(xa) + eps

    primary_improved = strict_lower(ma["retrigger_le19_rate_all_handbacks"], mb["retrigger_le19_rate_all_handbacks"])
    per100_improved = strict_lower(
        ma["nonscheduled_takeover_events_per_100_student_seconds"],
        mb["nonscheduled_takeover_events_per_100_student_seconds"],
    )
    per100_nonworse = nonworse(
        ma["nonscheduled_takeover_events_per_100_student_seconds"],
        mb["nonscheduled_takeover_events_per_100_student_seconds"],
    )
    hard_tilt_nonworse = (
        nonworse(
            ma["nonscheduled_hard_tilt_events_per_100_student_seconds"],
            mb["nonscheduled_hard_tilt_events_per_100_student_seconds"],
        )
        and nonworse(
            ma["window20_hard_tilt_retrigger_events_per_100_student_seconds"],
            mb["window20_hard_tilt_retrigger_events_per_100_student_seconds"],
        )
    )
    primary_worse = (
        ma["retrigger_le19_rate_all_handbacks"] is not None
        and mb["retrigger_le19_rate_all_handbacks"] is not None
        and float(mb["retrigger_le19_rate_all_handbacks"]) > float(ma["retrigger_le19_rate_all_handbacks"]) + EPS
    )
    survival_nonworse = int(mb["survived_count"]) >= int(ma["survived_count"])
    dx_nonworse = (
        float(mb["dx_m_mean"]) >= float(ma["dx_m_mean"]) - EPS
        and float(mb["forward_actual_body_dx_sum"]) >= float(ma["forward_actual_body_dx_sum"]) - EPS
    )
    if ma["vx_tracking_ratio_aggregate"] is None or mb["vx_tracking_ratio_aggregate"] is None:
        vx_nonworse = ma["vx_tracking_ratio_aggregate"] is None and mb["vx_tracking_ratio_aggregate"] is None
    else:
        vx_nonworse = float(mb["vx_tracking_ratio_aggregate"]) >= float(ma["vx_tracking_ratio_aggregate"]) - EPS
    forward_nonworse = dx_nonworse and vx_nonworse

    frac_drop = float(ma["student_exec_fraction"]) - float(mb["student_exec_fraction"])
    sec_drop = float(ma["student_seconds_total"]) - float(mb["student_seconds_total"])
    rel_drop = (sec_drop / float(ma["student_seconds_total"])) if float(ma["student_seconds_total"]) > 0 else 0.0
    student_exec_guard_pass = not (
        frac_drop > STUDENT_FRAC_DROP_MAX + EPS
        or rel_drop > STUDENT_SEC_REL_DROP_MAX + EPS
        or sec_drop > STUDENT_SEC_ABS_DROP_MAX + EPS
    )
    return {
        "primary_retrigger_rate_strictly_improved": bool(primary_improved),
        "per100_non_scheduled_takeover_rate_strictly_improved": bool(per100_improved),
        "per100_non_scheduled_takeover_rate_nonworse": bool(per100_nonworse),
        "hard_tilt_guard_nonworse": bool(hard_tilt_nonworse),
        "primary_retrigger_rate_worse": bool(primary_worse),
        "recapture_improved": bool(primary_improved and per100_nonworse and hard_tilt_nonworse),
        "survival_nonworse": bool(survival_nonworse),
        "forward_nonworse": bool(forward_nonworse),
        "dx_nonworse": bool(dx_nonworse),
        "vx_tracking_nonworse": bool(vx_nonworse),
        "student_exec_fraction_drop": round(frac_drop, 6),
        "student_seconds_drop": round(sec_drop, 6),
        "student_seconds_relative_drop": round(rel_drop, 6),
        "student_exec_guard_pass": bool(student_exec_guard_pass),
        "thresholds": {
            "student_frac_drop_max": STUDENT_FRAC_DROP_MAX,
            "student_sec_rel_drop_max": STUDENT_SEC_REL_DROP_MAX,
            "student_sec_abs_drop_max": STUDENT_SEC_ABS_DROP_MAX,
        },
    }


def decide(per_seed: list[dict]) -> dict:
    """Strict adopt/uncertain/keep_original decision from per-seed check dicts."""
    if len(per_seed) != 2:
        raise AssertionError(f"Expected exactly 2 seed pairs, got {len(per_seed)}")
    labels = [str(s["pair"]) for s in per_seed]
    checks = [s["checks"] for s in per_seed]
    any_harm = False
    harm_reasons = []
    for lab, c in zip(labels, checks):
        if not c["survival_nonworse"]:
            any_harm = True; harm_reasons.append(f"{lab}: survival regressed")
        if not c["forward_nonworse"]:
            any_harm = True; harm_reasons.append(f"{lab}: forward vx/dx regressed")
        if not c["student_exec_guard_pass"]:
            any_harm = True; harm_reasons.append(
                f"{lab}: student execution suppressed (frac_drop={c['student_exec_fraction_drop']}, sec_drop={c['student_seconds_drop']})"
            )
        if c["primary_retrigger_rate_worse"]:
            any_harm = True; harm_reasons.append(f"{lab}: primary retrigger rate worse")

    improved_both = all(c["recapture_improved"] for c in checks)
    # adopt: both seeds improved consistently + no harm on survival/forward/student exec
    adopt = bool(improved_both and not any_harm)
    if adopt:
        decision = "adopt"
        reason = "recapture improved consistently in both seeds with no survival/forward/student-execution guardrail failure"
    elif any_harm:
        decision = "keep_original"
        reason = "; ".join(harm_reasons)
    elif any(c["primary_retrigger_rate_strictly_improved"] for c in checks):
        decision = "uncertain"
        reason = "recapture improvement present in only one seed or mixed secondary/guardrail evidence; not consistently improved in both seeds"
    else:
        decision = "keep_original"
        reason = "no seed shows primary recapture improvement (B not better than A) and no hard harm"
    return {
        "decision": decision,
        "reason": reason,
        "adopt_requires": {
            "recapture_improved_both_seeds": bool(improved_both),
            "no_harm_any_seed": bool(not any_harm),
            "criteria": "primary 20-frame/le19 retrigger rate strictly lower in BOTH seeds; per-100 student-second non-scheduled takeover rate non-worse and hard_tilt non-worse in BOTH; survival & forward vx/dx non-worse in BOTH; student execution guard passes BOTH",
        },
        "harm_reasons": harm_reasons,
        "per_seed": [
            {"pair": s["pair"], "seed": s["seed"], "checks": s["checks"]} for s in per_seed
        ],
    }


def analyze_pair_payloads(pair_label: str, a: dict, b: dict) -> dict:
    if a.get("arm") != "A" or b.get("arm") != "B":
        raise AssertionError(f"{pair_label}: expected arm A then B, got {a.get('arm')}/{b.get('arm')}")
    pairing = _assert_pair_identical_until_divergence(a, b, pair_label)
    ma = _arm_metrics(a)
    mb = _arm_metrics(b)
    checks = _seed_decision_checks(ma, mb)
    deltas = _paired_env_deltas(a, b)
    return {
        "pair": pair_label,
        "seed": int(a["seed"]),
        "pairing_assertions": pairing,
        "arm_A": ma,
        "arm_B": mb,
        "delta_B_minus_A": {
            k: round(float(mb[k]) - float(ma[k]), 6)
            for k in (
                "survived_count", "terminated_count", "goal_reached_count",
                "student_seconds_total", "teacher_seconds_total", "student_exec_fraction",
                "retrigger_le19_rate_all_handbacks", "nonscheduled_takeover_events_per_100_student_seconds",
                "nonscheduled_hard_tilt_events_per_100_student_seconds",
                "window20_retrigger_events_per_100_student_seconds",
                "forward_actual_body_dx_sum", "vx_tracking_ratio_aggregate",
                "dx_m_total", "dx_m_mean", "body_dy_sum", "abs_body_dy_sum",
                "max_abs_world_y_minus_y0_max", "max_abs_world_y_minus_y0_mean",
                "n_handback_events_total", "n_retrigger_le19",
                "n_handback_events_right_truncated_lt20",
                "teacher_renewal_events_total",
                "teacher_segments_unreturned_at_episode_end_total",
                "timeout_120_unachieved_segments_total",
                "timeout_120_teacher_ticks_after_total",
            )
            if ma.get(k) is not None and mb.get(k) is not None
        },
        "paired_env_deltas_B_minus_A": deltas,
        "checks": checks,
    }


def _cross_seed_summary(pair_results: list[dict]) -> dict:
    arms = {"A": {}, "B": {}}
    metric_keys = [
        "survived_count", "goal_reached_count", "student_seconds_total", "student_exec_fraction",
        "n_handback_events_total", "n_retrigger_le19", "retrigger_le19_rate_all_handbacks",
        "n_handback_events_right_truncated_lt20", "n_handback_events_observable_ge20_ticks",
        "n_retrigger_le19_hard_tilt",
        "nonscheduled_takeover_events_total", "nonscheduled_hard_tilt_takeover_events",
        "nonscheduled_takeover_events_per_100_student_seconds",
        "nonscheduled_hard_tilt_events_per_100_student_seconds",
        "window20_retrigger_events_per_100_student_seconds",
        "window20_hard_tilt_retrigger_events_per_100_student_seconds",
        "forward_actual_body_dx_sum", "vx_tracking_ratio_aggregate", "dx_m_mean", "dx_m_total",
        "body_dy_sum", "max_abs_world_y_minus_y0_mean",
        "teacher_renewal_events_total",
        "teacher_segments_unreturned_at_episode_end_total",
        "timeout_120_unachieved_segments_total",
        "timeout_120_teacher_ticks_after_total",
    ]
    for arm in ("A", "B"):
        for k in metric_keys:
            vals = []
            for pr in pair_results:
                v = pr[f"arm_{arm}"].get(k)
                if v is not None:
                    vals.append(float(v))
            arms[arm][k] = {
                "values": [None if pr[f"arm_{arm}"].get(k) is None else float(pr[f"arm_{arm}"][k]) for pr in pair_results],
                "mean_over_seeds": round(sum(vals) / len(vals), 6) if vals else None,
                "sum_over_seeds": round(sum(vals), 6) if vals else None,
            }
    return {
        "num_seeds": len(pair_results),
        "num_env_pairs": sum(1 for _ in pair_results) * 32,
        "arms": arms,
        "note": "Rates are per-seed ratios; mean_over_seeds is simple mean of seed values (not pooled). Cross-seed pooled counts available in per-seed tables.",
    }


def evaluate_pairs(pair_payloads: list[tuple[str, dict, dict]]) -> dict:
    if len(pair_payloads) != 2:
        raise AssertionError(f"Expected exactly 2 pairs (Pair1, Pair2), got {len(pair_payloads)}")
    pair_results = [analyze_pair_payloads(lab, a, b) for lab, a, b in pair_payloads]
    decision = decide(pair_results)
    return {
        "status": "AB_ANALYSIS_OK",
        "note": "Read-only analysis of frozen paired stairs_down handback A/B. No queue/threshold/training changes.",
        "frozen_assertions": {
            "student_s400_sha256": S400_SHA256,
            "stairs_down_teacher_sha256": STAIRS_DOWN_TEACHER_SHA256,
            "student_fraction_drop_threshold": STUDENT_FRAC_DROP_MAX,
            "student_seconds_relative_drop_threshold": STUDENT_SEC_REL_DROP_MAX,
            "student_seconds_absolute_drop_threshold": STUDENT_SEC_ABS_DROP_MAX,
            "paired_envs_per_seed": 32,
            "total_paired_envs": 64,
        },
        "pairs": pair_results,
        "cross_seed": _cross_seed_summary(pair_results),
        "decision": decision,
    }


def _fmt_num(x: Any, nd: int = 4) -> str:
    if x is None:
        return "—"
    if isinstance(x, bool):
        return "true" if x else "false"
    if isinstance(x, int):
        return str(x)
    if isinstance(x, float):
        if math.isnan(x) or math.isinf(x):
            return str(x)
        return f"{x:.{nd}f}"
    return str(x)


def _render_report(result: dict) -> str:
    dec = result["decision"]
    lines = []
    lines.append("# Stairs Down Handback Frozen Paired A/B Report")
    lines.append("")
    lines.append("> **Proposal / analysis only. No queue, threshold, H5, or training changes. No new training started.**")
    lines.append("")
    lines.append(f"## Decision: **{dec['decision']}**")
    lines.append("")
    lines.append(f"Reason: {dec['reason']}")
    lines.append("")
    lines.append("Adopt criteria: " + dec["adopt_requires"]["criteria"])
    lines.append("")
    lines.append("### Pairing / freezing assertions")
    lines.append("")
    lines.append("| Pair | Seed | init_state SHA equal | per-env init equal | digest prefix identical (steps) | check mode | first_b_delay_step | first mismatch step |")
    lines.append("|---|---:|---|---|---:|---|---:|---:|")
    for pr in result["pairs"]:
        q = pr["pairing_assertions"]
        lines.append(
            f"| {pr['pair']} | {pr['seed']} | {q['init_state_sha256_equal']} | {q['per_env_init_state_sha256_equal']} | "
            f"{q['digest_prefix_identical_steps']} | {q['digest_check_mode']} | {_fmt_num(q['first_b_delay_step'])} | {_fmt_num(q['first_digest_mismatch_step'])} |"
        )
    lines.append("")
    lines.append("### Per-seed arm metrics (32 envs / seed; 64 paired envs total)")
    lines.append("")
    metric_cols = [
        ("survived_count", "survived (of 32)"),
        ("student_seconds_total", "student seconds"),
        ("student_exec_fraction", "student exec frac"),
        ("n_handback_events_total", "handback events"),
        ("n_retrigger_le19", "retrigger <=19"),
        ("retrigger_le19_rate_all_handbacks", "retrigger rate (all HB)"),
        ("n_handback_events_right_truncated_lt20", "right-truncated <20"),
        ("retrigger_le19_rate_observable_ge20_ticks", "retrigger rate (obs>=20)"),
        ("nonscheduled_takeover_events_total", "non-sched takeovers"),
        ("nonscheduled_takeover_events_per_100_student_seconds", "non-sched/100 stud-sec"),
        ("nonscheduled_hard_tilt_takeover_events", "hard_tilt non-sched"),
        ("nonscheduled_hard_tilt_events_per_100_student_seconds", "hard_tilt/100 stud-sec"),
        ("window20_retrigger_events_per_100_student_seconds", "win20 retrig/100 stud-sec"),
        ("dx_m_mean", "dx mean (m)"),
        ("forward_actual_body_dx_sum", "body dx sum (m)"),
        ("vx_tracking_ratio_aggregate", "vx tracking ratio"),
        ("body_dy_sum", "body dy sum (m)"),
        ("max_abs_world_y_minus_y0_mean", "max |y-y0| mean (m)"),
        ("teacher_renewal_events_total", "teacher renewals"),
        ("teacher_segments_unreturned_at_episode_end_total", "unreturned teacher segs"),
        ("timeout_120_unachieved_segments_total", "timeout120 segs"),
        ("timeout_120_teacher_ticks_after_total", "teacher ticks after 120"),
    ]
    for pr in result["pairs"]:
        lines.append(f"#### {pr['pair']} (seed {pr['seed']})")
        lines.append("")
        lines.append("| Metric | A | B | B-A |")
        lines.append("|---|---:|---:|---:|")
        for k, label in metric_cols:
            va = pr["arm_A"].get(k)
            vb = pr["arm_B"].get(k)
            delta = None
            if isinstance(va, (int, float)) and not isinstance(va, bool) and isinstance(vb, (int, float)) and not isinstance(vb, bool):
                delta = float(vb) - float(va)
            lines.append(f"| {label} | {_fmt_num(va)} | {_fmt_num(vb)} | {_fmt_num(delta)} |")
        lines.append("")
        lines.append("Paired env deltas (B-A; n=32 env pairs):")
        lines.append("")
        lines.append("| Metric | mean | median | min | max |")
        lines.append("|---|---:|---:|---:|---:|")
        for k, d in pr["paired_env_deltas_B_minus_A"].items():
            if isinstance(d, dict) and "mean" in d:
                lines.append(f"| {k} | {_fmt_num(d.get('mean'))} | {_fmt_num(d.get('median'))} | {_fmt_num(d.get('min'))} | {_fmt_num(d.get('max'))} |")
            else:
                lines.append(f"| {k} | {_fmt_num(d)} | — | — | — |")
        lines.append("")
        c = pr["checks"]
        lines.append("Checks:")
        for ck in (
            "primary_retrigger_rate_strictly_improved", "per100_non_scheduled_takeover_rate_nonworse",
            "hard_tilt_guard_nonworse", "recapture_improved", "survival_nonworse", "forward_nonworse",
            "student_exec_guard_pass", "student_exec_fraction_drop", "student_seconds_drop",
            "student_seconds_relative_drop",
        ):
            lines.append(f"- `{ck}`: {_fmt_num(c.get(ck))}")
        lines.append("")
    lines.append("### Cross-seed summary")
    lines.append("")
    lines.append("| Metric | A mean over seeds | B mean over seeds |")
    lines.append("|---|---:|---:|")
    cs = result["cross_seed"]["arms"]
    for k in cs["A"]:
        lines.append(f"| {k} | {_fmt_num(cs['A'][k]['mean_over_seeds'])} | {_fmt_num(cs['B'][k]['mean_over_seeds'])} |")
    lines.append("")
    lines.append("### Decision rule details")
    lines.append("")
    lines.append("```json")
    lines.append(json.dumps(result["decision"], indent=2))
    lines.append("```")
    lines.append("")
    lines.append("### Metric definitions / caveats")
    lines.append("")
    lines.append("- **All 32 envs per seed included**, including terminated/unsaved (diag-mode has no H5 saving filter; no omissions).")
    lines.append("- **Student autonomy**: `student_executed==1` ticks; seconds = ticks * dt; fraction over per-env executed ticks; continuous segments are consecutive student ticks.")
    lines.append("- **20-frame retrigger**: next non-scheduled `from_student` takeover step `s` with `1 <= s - handback_t <= 19` (i.e. `s in [hb+1, hb+19]`; compatible with earlier `<=19`-tick flashback definition; window `[hb, hb+20)` excluding `hb`).")
    lines.append("- **Right truncation**: handback at `hb` is right-truncated if `L - hb < 20` where `L` is that env's executed tick count; reported separately. Rate observable>=20 uses non-truncated handbacks as denominator.")
    lines.append("- **Per 100 student seconds**: non-scheduled takeover events / total student seconds * 100; `hard_tilt` columns isolate reason `hard_tilt`; window20 retrigger per-100 also reported.")
    lines.append("- **Adopt guardrails**: both seeds primary retrigger rate strictly lower; per-100 non-scheduled rate non-worse; hard_tilt non-worse; survival and forward vx/dx non-worse; student fraction drop <= 0.05, relative student-seconds drop <= 10%, absolute student-seconds drop <= 1.0 s.")
    lines.append("- **Teacher capacity safety**: timeout_120_unachieved is tag-only; Arm B never force-handbacks; unreturned teacher segments at episode end and teacher ticks after 120 are reported explicitly.")
    lines.append("")
    return "\n".join(lines) + "\n"


def main() -> None:
    ap = argparse.ArgumentParser(description="Analyze frozen paired stairs_down handback A/B")
    default_root = Path(__file__).resolve().parent.parent / "ab_stairs_down_handback"
    ap.add_argument("--root", type=Path, default=default_root)
    ap.add_argument("--out", type=Path, default=None)
    ap.add_argument("--pairs", type=str, default="pair1,pair2",
                    help="Comma-separated pair directory prefixes; each must have <pair>_A and <pair>_B")
    args = ap.parse_args()
    out_dir = args.out if args.out is not None else args.root / "summary"
    pair_names = [x.strip() for x in args.pairs.split(",") if x.strip()]
    if len(pair_names) != 2:
        raise ValueError(f"Expected exactly 2 pairs, got {pair_names!r}")
    payloads = []
    for pname in pair_names:
        a_path = args.root / f"{pname}_A" / "ab_run_summary.json"
        b_path = args.root / f"{pname}_B" / "ab_run_summary.json"
        payloads.append((pname, _load_json(a_path), _load_json(b_path)))
    result = evaluate_pairs(payloads)
    out_dir.mkdir(parents=True, exist_ok=True)
    analysis_path = out_dir / "ab_analysis.json"
    report_path = out_dir / "AB_REPORT.md"
    analysis_path.write_text(json.dumps(result, indent=2, sort_keys=False) + "\n")
    report_path.write_text(_render_report(result))
    print(json.dumps({
        "status": result["status"],
        "decision": result["decision"]["decision"],
        "decision_reason": result["decision"]["reason"],
        "analysis": str(analysis_path),
        "analysis_bytes": analysis_path.stat().st_size,
        "report": str(report_path),
        "report_bytes": report_path.stat().st_size,
    }, indent=2), flush=True)


if __name__ == "__main__":
    main()
