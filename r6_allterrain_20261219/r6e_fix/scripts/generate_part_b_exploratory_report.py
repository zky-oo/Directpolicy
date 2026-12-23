#!/usr/bin/env python3
"""Generate exploratory Part B comparison report from the 4 preserved summaries (CPU-only).

Does NOT rerun GPU, modify the 4 original ab_run_summary.json files, or weaken
analyze_stairs_down_ab.py bitwise assertions.
"""
from __future__ import annotations

from collections import Counter
import json
from pathlib import Path
from typing import Any

ROOT = Path("/data/g1_stairs_work/r6_allterrain_20261219/r6e_fix")
AB_DIR = ROOT / "ab_stairs_down_handback"
OUT_DIR = AB_DIR / "summary"


def _rate(num: int, den: int) -> float | None:
    return round(float(num) / float(den), 6) if den > 0 else None


def _origin_breakdown(payload: dict[str, Any]) -> dict[str, Any]:
    hbs = [ev for e in payload["per_env"] for ev in e.get("handback_events", [])]
    out: dict[str, Any] = {}
    for orig in ("startup", "scheduled", "nonscheduled", "__all__"):
        sub = hbs if orig == "__all__" else [ev for ev in hbs if ev.get("teacher_seg_origin") == orig]
        obs20 = [ev for ev in sub if not ev.get("right_truncated_lt20")]
        trunc = [ev for ev in sub if ev.get("right_truncated_lt20")]
        rt_all = sum(1 for ev in sub if ev.get("retrigger_le19"))
        rt_obs = sum(1 for ev in obs20 if ev.get("retrigger_le19"))
        rt_ht_all = sum(1 for ev in sub if ev.get("retrigger_hard_tilt"))
        rt_ht_obs = sum(1 for ev in obs20 if ev.get("retrigger_hard_tilt"))
        out[orig] = {
            "handbacks_total": len(sub),
            "observable_ge20_ticks": len(obs20),
            "right_truncated_lt20": len(trunc),
            "retrigger_le19_all": rt_all,
            "retrigger_le19_obs20": rt_obs,
            "retrigger_le19_rate_all": _rate(rt_all, len(sub)),
            "retrigger_le19_rate_obs20": _rate(rt_obs, len(obs20)),
            "retrigger_hard_tilt_all": rt_ht_all,
            "retrigger_hard_tilt_obs20": rt_ht_obs,
            "retrigger_hard_tilt_rate_all": _rate(rt_ht_all, len(sub)),
            "retrigger_hard_tilt_rate_obs20": _rate(rt_ht_obs, len(obs20)),
        }
    return out


def _arm_stats(payload: dict[str, Any]) -> dict[str, Any]:
    s = payload["summary"]
    per_env = payload["per_env"]
    tot_ticks = int(sum(int(e["ticks"]) for e in per_env))
    st_ticks = int(sum(int(e["student_ticks"]) for e in per_env))
    te_ticks = int(sum(int(e["teacher_ticks"]) for e in per_env))
    hbs = [ev for e in per_env for ev in e.get("handback_events", [])]
    rules = dict(Counter(str(ev.get("rule")) for ev in hbs))
    seg_ticks = [int(x) for e in per_env for x in e.get("student_segments_ticks", [])]
    seg_med = None
    if seg_ticks:
        ss = sorted(seg_ticks)
        m = len(ss) // 2
        seg_med = float(ss[m]) if len(ss) % 2 == 1 else 0.5 * (ss[m - 1] + ss[m])
    return {
        "arm": payload["arm"],
        "seed": int(payload["seed"]),
        "num_envs": int(payload["num_envs"]),
        "total_executed_ticks": tot_ticks,
        "student_ticks": st_ticks,
        "teacher_ticks": te_ticks,
        "student_seconds_total": round(float(s["student_seconds_total"]), 4),
        "teacher_seconds_total": round(float(s["teacher_seconds_total"]), 4),
        "student_exec_fraction_over_executed_ticks": round(st_ticks / tot_ticks, 6) if tot_ticks else None,
        "teacher_fraction_over_executed_ticks": round(te_ticks / tot_ticks, 6) if tot_ticks else None,
        "survived_count": int(s["survived_count"]),
        "terminated_count": int(s["terminated_count"]),
        "goal_reached_count": int(s["goal_reached_count"]),
        "n_student_segments_total": int(s["n_student_segments_total"]),
        "student_segment_ticks_median": seg_med,
        "nonscheduled_takeover_events_total": int(s["nonscheduled_takeover_events_total"]),
        "nonscheduled_hard_tilt_takeover_events": int(s["nonscheduled_hard_tilt_takeover_events"]),
        "nonscheduled_takeover_per_100_student_s": round(float(s["nonscheduled_takeover_events_per_100_student_seconds"]), 4),
        "nonscheduled_hard_tilt_per_100_student_s": round(float(s["nonscheduled_hard_tilt_events_per_100_student_seconds"]), 4),
        "teacher_renewal_events_total": int(s["teacher_renewal_events_total"]),
        "handback_rule_counts": rules,
        "b_delayed_handback_hold_ticks": int(payload.get("b_delayed_handback_hold_ticks", 0)),
        "first_b_delay_step": payload.get("first_b_delay_step"),
        "timeout_120_unachieved_segments_total": int(s["timeout_120_unachieved_segments_total"]),
        "timeout_120_teacher_ticks_after_total": int(s["timeout_120_teacher_ticks_after_total"]),
        "timeout_120_handback_events_total": int(s["timeout_120_handback_events_total"]),
        "teacher_segments_unreturned_at_episode_end_total": int(s["teacher_segments_unreturned_at_episode_end_total"]),
        "teacher_segments_unreturned_at_episode_end_nonscheduled": int(s["teacher_segments_unreturned_at_episode_end_nonscheduled"]),
        "forward_actual_body_dx_sum": round(float(s["forward_actual_body_dx_sum"]), 4),
        "cmd_vx_integral_sum": round(float(s["cmd_vx_integral_sum"]), 4),
        "vx_tracking_ratio_aggregate": round(float(s["vx_tracking_ratio_aggregate"]), 6) if s.get("vx_tracking_ratio_aggregate") is not None else None,
        "body_dy_sum_root_only_not_slip": round(float(s["body_dy_sum"]), 4),
        "abs_body_dy_sum_root_only_not_slip": round(float(s["abs_body_dy_sum"]), 4),
        "max_abs_world_y_minus_y0_max_not_slip": round(float(s["max_abs_world_y_minus_y0_max"]), 4),
        "foot_slip_metrics_present": False,
        "foot_slip_note": "NOT MEASURED in ab_run_summary.json; root lateral displacement (body_dy / max|y-y0|) includes turn arcs and MUST NOT be treated as foot slip.",
        "by_origin": _origin_breakdown(payload),
    }


def _combine(arms: list[dict[str, Any]]) -> dict[str, Any]:
    tot_t = sum(a["total_executed_ticks"] for a in arms)
    st_t = sum(a["student_ticks"] for a in arms)
    te_t = sum(a["teacher_ticks"] for a in arms)
    st_s = sum(a["student_seconds_total"] for a in arms)
    te_s = sum(a["teacher_seconds_total"] for a in arms)
    ns = sum(a["nonscheduled_takeover_events_total"] for a in arms)
    ht = sum(a["nonscheduled_hard_tilt_takeover_events"] for a in arms)
    by_o: dict[str, Any] = {}
    for orig in ("startup", "scheduled", "nonscheduled", "__all__"):
        hb = sum(a["by_origin"][orig]["handbacks_total"] for a in arms)
        o20 = sum(a["by_origin"][orig]["observable_ge20_ticks"] for a in arms)
        tr = sum(a["by_origin"][orig]["right_truncated_lt20"] for a in arms)
        ra = sum(a["by_origin"][orig]["retrigger_le19_all"] for a in arms)
        ro = sum(a["by_origin"][orig]["retrigger_le19_obs20"] for a in arms)
        rha = sum(a["by_origin"][orig]["retrigger_hard_tilt_all"] for a in arms)
        rho = sum(a["by_origin"][orig]["retrigger_hard_tilt_obs20"] for a in arms)
        by_o[orig] = {
            "handbacks_total": hb,
            "observable_ge20_ticks": o20,
            "right_truncated_lt20": tr,
            "retrigger_le19_all": ra,
            "retrigger_le19_obs20": ro,
            "retrigger_le19_rate_all": _rate(ra, hb),
            "retrigger_le19_rate_obs20": _rate(ro, o20),
            "retrigger_hard_tilt_all": rha,
            "retrigger_hard_tilt_obs20": rho,
            "retrigger_hard_tilt_rate_all": _rate(rha, hb),
            "retrigger_hard_tilt_rate_obs20": _rate(rho, o20),
        }
    dx_sum = sum(a["forward_actual_body_dx_sum"] for a in arms)
    cmd_sum = sum(a["cmd_vx_integral_sum"] for a in arms)
    return {
        "num_envs_total": sum(a["num_envs"] for a in arms),
        "total_executed_ticks": tot_t,
        "student_ticks": st_t,
        "teacher_ticks": te_t,
        "student_seconds_total": round(st_s, 4),
        "teacher_seconds_total": round(te_s, 4),
        "student_exec_fraction_over_executed_ticks": round(st_t / tot_t, 6) if tot_t else None,
        "teacher_fraction_over_executed_ticks": round(te_t / tot_t, 6) if tot_t else None,
        "survived_count": sum(a["survived_count"] for a in arms),
        "terminated_count": sum(a["terminated_count"] for a in arms),
        "goal_reached_count": sum(a["goal_reached_count"] for a in arms),
        "nonscheduled_takeover_events_total": ns,
        "nonscheduled_hard_tilt_takeover_events": ht,
        "nonscheduled_takeover_per_100_student_s": round(ns * 100.0 / st_s, 4) if st_s > 0 else None,
        "nonscheduled_hard_tilt_per_100_student_s": round(ht * 100.0 / st_s, 4) if st_s > 0 else None,
        "timeout_120_unachieved_segments_total": sum(a["timeout_120_unachieved_segments_total"] for a in arms),
        "timeout_120_teacher_ticks_after_total": sum(a["timeout_120_teacher_ticks_after_total"] for a in arms),
        "timeout_120_handback_events_total": sum(a["timeout_120_handback_events_total"] for a in arms),
        "teacher_segments_unreturned_at_episode_end_total": sum(a["teacher_segments_unreturned_at_episode_end_total"] for a in arms),
        "teacher_segments_unreturned_at_episode_end_nonscheduled": sum(a["teacher_segments_unreturned_at_episode_end_nonscheduled"] for a in arms),
        "forward_actual_body_dx_sum": round(dx_sum, 4),
        "cmd_vx_integral_sum": round(cmd_sum, 4),
        "vx_tracking_ratio_aggregate": round(dx_sum / cmd_sum, 6) if cmd_sum > 0 else None,
        "b_delayed_handback_hold_ticks": sum(a["b_delayed_handback_hold_ticks"] for a in arms),
        "by_origin": by_o,
    }


def _pct(x: float | None) -> str:
    return "NA" if x is None else f"{x * 100:.2f}%"


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    probe = json.loads((AB_DIR / "prefix_probe_diag/prefix_probe_comparison.json").read_text())
    failed_state = json.loads((ROOT / "queue/phase2_failed_part_b_state.json").read_text())
    orig_log = (ROOT / "logs/part_b_ab_analysis.log").read_text()

    pairs_data: dict[str, Any] = {}
    paired_match_audit: dict[str, Any] = {}
    match_keys = (
        "seed", "terrain", "num_envs", "seconds", "dt", "delay_substeps", "delay_ticks",
        "ground_static", "ground_dynamic", "levels", "level_pool", "schedule_kind",
        "schedule_mode", "schedule_sha256", "student_sha256", "teacher_sha256",
        "vy_zero_all", "init_state_sha256", "per_env_init_state_sha256",
        "control_frozen", "schedule_coverage",
    )
    a_list, b_list = [], []
    for pair in ("pair1", "pair2"):
        pa = json.loads((AB_DIR / f"{pair}_A/ab_run_summary.json").read_text())
        pb = json.loads((AB_DIR / f"{pair}_B/ab_run_summary.json").read_text())
        da = pa["per_step_state_digest_sha256"]
        db = pb["per_step_state_digest_sha256"]
        first_mism = next((i for i, (x, y) in enumerate(zip(da, db)) if x != y), None)
        sa = _arm_stats(pa)
        sb = _arm_stats(pb)
        a_list.append(sa)
        b_list.append(sb)
        pairs_data[pair] = {
            "A": sa,
            "B": sb,
            "first_digest_mismatch_step": first_mism,
            "first_b_delay_step": pb.get("first_b_delay_step"),
            "bitwise_pairing_passed": False,
        }
        paired_match_audit[pair] = {k: (pa.get(k) == pb.get(k)) for k in match_keys}
        assert all(paired_match_audit[pair].values()), f"Frozen field mismatch in {pair}: {paired_match_audit[pair]}"

    combined = {"A": _combine(a_list), "B": _combine(b_list)}

    analysis = {
        "status": "PART_B_EXPLORATORY_REPORT_OK",
        "comparison_mode": "exploratory_non_bitwise_paired",
        "decision": "KEEP_A_DO_NOT_ADOPT_B",
        "decision_reasons": [
            "Both seeds lowered non-scheduled retakeover rate per 100 student-s (pair1: 51.74->34.13, pair2: 48.14->30.10) and <=19-tick retrigger rate (obs>=20 denom pair1: 27.20%->15.17%, pair2: 22.97%->14.77%).",
            "However, student autonomy fraction dropped in BOTH pairs (pair1: 57.05%->51.99%, 253.20s->225.64s; pair2: 54.49%->50.43%, 238.88s->225.94s), indicating fewer re-triggers were partially achieved by keeping the teacher in control longer.",
            "timeout_120_unachieved segments surged sharply in BOTH pairs (pair1: 4->15, post-timeout teacher ticks 188->1842; pair2: 6->20, post-timeout ticks 1071->2521).",
            "pair1 survival regressed (31/32->29/32, terminated 1->3).",
            "Original strict bitwise pre-intervention pairing failed (pair1 step 6 < B hold 193; pair2 step 5 < B hold 132), so results are strictly exploratory.",
        ],
        "original_bitwise_failure_preserved": {
            "analyzer_log": str(ROOT / "logs/part_b_ab_analysis.log"),
            "failed_queue_state": str(ROOT / "queue/phase2_failed_part_b_state.json"),
            "failed_stage": failed_state.get("stage"),
            "pair1_first_mismatch_step": pairs_data["pair1"]["first_digest_mismatch_step"],
            "pair1_first_b_delay_step": pairs_data["pair1"]["first_b_delay_step"],
            "pair2_first_mismatch_step": pairs_data["pair2"]["first_digest_mismatch_step"],
            "pair2_first_b_delay_step": pairs_data["pair2"]["first_b_delay_step"],
            "analyzer_log_excerpt": orig_log.strip().splitlines()[-3:],
        },
        "history_20_frame_reason_none_spec": {
            "implemented_definition": "base_h>=0.60 and tilt_deg<=10.0 and reason is None on each of the 20 prior executed teacher frames AND current decision tick",
            "matches_current_round_issued_spec": True,
            "diff_vs_early_proposal_draft": (
                "HANDBACK_AB_PROPOSAL.md §3.5 early draft required only (base_h>=0.60, tilt<=10.0) on the 20 prior executed teacher frames "
                "and checked emergency reason only on the current decision tick. The executed runner added `reason is None` on history frames "
                "to match this round's issued execution spec; this difference is explicitly recorded."
            ),
        },
        "reproducibility_and_exogenous_audit": {
            "same_arm_prefix_probe_path": str(AB_DIR / "prefix_probe_diag/prefix_probe_comparison.json"),
            "same_arm_rep1_vs_rep2_first_mismatch_step": probe["rep1_vs_rep2_first_state_digest_mismatch"],
            "same_arm_rep1_vs_rep2_first_fields": probe["rep1_vs_rep2_first_field_mismatch"],
            "interpretation": (
                "Identical Arm A runs (pair1_A_rep1 vs pair1_A_rep2) matched on all 9 fields for ticks 0..2 and diverged at tick 3 "
                "(last_target still matched while root/q/dq diverged first). This proves the current end-to-end simulation pipeline is NOT "
                "bit-reproducible across runs; it CANNOT be attributed solely to GPU PhysX."
            ),
            "unisolated_potential_nondeterminism_sources_code_verified": [
                "observation_manager.py:163 applies obs noise when group_cfg.enable_noise and term_cfg.noise > 0 without checking is_evaluating (stairs_down.pt enables noise on actor_state_obs/perception_obs/critic_state_obs).",
                "WarpDepthCamera configured with pose_randomization.enable=True (uses torch.rand).",
                "stairs_down.pt training config has torch_deterministic=False (cudnn.benchmark=True, cudnn.deterministic=False).",
                "GPU PhysX (physx.use_gpu=True) with PhysXParams lacking enhanced_determinism binding, plus possible CPU/OpenMP reduction order.",
            ],
            "verified_matched_items_across_A_and_B": paired_match_audit,
            "per_env_rng_isolation_design": "Shared dagger_rng replaced by deterministic per-env x event_type x sequence_index RNG (_event_rng(seed, eid, event_type, seq_idx)).",
            "missing_or_unlogged_items_not_verifiable_from_saved_summaries": [
                "Per-substep arrays (sub_tau, sub_sent, sub_rate, physics_q_pre, physics_dq_pre) — omitted in --diag-mode.",
                "Per-tick teacher observation tensors & observation noise RNG state/draws.",
                "Warp depth camera buffers & per-env pose_randomization random draws.",
                "Serialized per-env DR array digests (kp/kd/link_mass/pelvis_dm/com_xyz/mu_left/mu_right).",
                "Runtime push_rng event log (exact push ticks and dv applied per env).",
                "Per-env event_seq counter trace and per-tick trigger reason history across full 700 ticks.",
                "Foot contact tangential slip measurements (not recorded in ab_run_summary.json).",
            ],
        },
        "pairs": pairs_data,
        "combined": combined,
        "foot_slip_disclosure": (
            "Foot slip is NOT MEASURED in the 4 saved ab_run_summary.json files (missing). "
            "Root lateral displacement (body_dy_sum, abs_body_dy_sum, max_abs_world_y_minus_y0_max) includes yaw-turn arcs and MUST NOT be used as a proxy for foot slip."
        ),
        "gpu_rerun_performed": False,
    }

    (OUT_DIR / "ab_exploratory_analysis.json").write_text(json.dumps(analysis, indent=2) + "\n")

    lines = [
        "# Part B Exploratory Comparison Report — `stairs_down` Handback A/B (No GPU Rerun)",
        "",
        "> **EXPLORATORY ONLY (NON-BITWISE-PAIRED)**: Original strict pre-intervention pairing failed (`pair1` step `6` vs B hold `193`; `pair2` step `5` vs B hold `132`). Preserved in `logs/part_b_ab_analysis.log` and `queue/phase2_failed_part_b_state.json`. This report uses ONLY the 4 saved summaries.",
        "",
        "## 1. Decision: **Keep Arm A; DO NOT Adopt Arm B**",
        "",
    ]
    for r in analysis["decision_reasons"]:
        lines.append(f"- {r}")

    lines += [
        "",
        "## 2. Spec Disclosure: History 20-Frame `reason is None`",
        "",
        f"- Implemented definition: `{analysis['history_20_frame_reason_none_spec']['implemented_definition']}`.",
        f"- Matches this round's issued execution spec: `True`.",
        f"- Difference vs earlier proposal draft: {analysis['history_20_frame_reason_none_spec']['diff_vs_early_proposal_draft']}",
        "",
        "## 3. Reproducibility & Exogenous / RNG Audit (Cannot Blame PhysX Alone)",
        "",
        f"- {analysis['reproducibility_and_exogenous_audit']['interpretation']}",
        f"- Evidence: `{AB_DIR / 'prefix_probe_diag/prefix_probe_comparison.json'}` (orig `pair1` `t=24` diff: `2/32` envs; orig `pair2` `t=24` diff: `1/32` envs).",
        "- Unisolated potential sources verified in code:",
    ]
    for s_item in analysis["reproducibility_and_exogenous_audit"]["unisolated_potential_nondeterminism_sources_code_verified"]:
        lines.append(f"  - {s_item}")
    lines += [
        "- **Verified matched across A and B (both pairs)**: `seed`, `terrain`, `num_envs=32`, `seconds=14.0`, `dt`, `delay_substeps/delay_ticks`, `ground_static/dynamic`, `levels/level_pool`, `schedule_kind/mode/sha256`, `student_sha256`, `teacher_sha256`, `vy_zero_all=True`, `init_state_sha256`, all 32 `per_env_init_state_sha256`, `control_frozen`, `schedule_coverage` (all `True`).",
        f"- Per-env RNG isolation: {analysis['reproducibility_and_exogenous_audit']['per_env_rng_isolation_design']}",
        "- **Missing / unlogged items (not verifiable from saved summaries)**:",
    ]
    for m_item in analysis["reproducibility_and_exogenous_audit"]["missing_or_unlogged_items_not_verifiable_from_saved_summaries"]:
        lines.append(f"  - {m_item}")

    lines += [
        "",
        "## 4. Overall Metrics (`pair1`, `pair2`, Combined)",
        "",
        "| Group | Arm | Surv / N | Goal | Student s (frac) | Teacher s (frac) | NS takeovers / 100 st-s | HT / 100 st-s | HB total (trunc<20 / obs>=20) | Retrig<=19 (all / obs>=20) | Timeout120 seg (ticks after / HB) | Unret end (tot / NS) | body_dx (vx ratio) |",
        "| --- | --- | --- | --- | --- | --- | ---: | ---: | --- | --- | --- | --- | --- |",
    ]
    for label, a, b in (
        ("pair1 (s61232101)", pairs_data["pair1"]["A"], pairs_data["pair1"]["B"]),
        ("pair2 (s61232102)", pairs_data["pair2"]["A"], pairs_data["pair2"]["B"]),
        ("Combined (64 envs)", combined["A"], combined["B"]),
    ):
        for arm_lbl, x in (("A", a), ("B", b)):
            n_env = x.get("num_envs", x.get("num_envs_total"))
            oa = x["by_origin"]["__all__"]
            lines.append(
                f"| {label} | {arm_lbl} | {x['survived_count']}/{n_env} | {x['goal_reached_count']} | "
                f"{x['student_seconds_total']:.2f} ({_pct(x['student_exec_fraction_over_executed_ticks'])}) | "
                f"{x['teacher_seconds_total']:.2f} ({_pct(x['teacher_fraction_over_executed_ticks'])}) | "
                f"{x['nonscheduled_takeover_per_100_student_s']:.2f} | {x['nonscheduled_hard_tilt_per_100_student_s']:.2f} | "
                f"{oa['handbacks_total']} ({oa['right_truncated_lt20']} / {oa['observable_ge20_ticks']}) | "
                f"{oa['retrigger_le19_all']} ({_pct(oa['retrigger_le19_rate_all'])} / {_pct(oa['retrigger_le19_rate_obs20'])}) | "
                f"{x['timeout_120_unachieved_segments_total']} ({x['timeout_120_teacher_ticks_after_total']} / {x['timeout_120_handback_events_total']}) | "
                f"{x['teacher_segments_unreturned_at_episode_end_total']} / {x['teacher_segments_unreturned_at_episode_end_nonscheduled']} | "
                f"{x['forward_actual_body_dx_sum']:.2f} ({x['vx_tracking_ratio_aggregate']:.4f}) |"
            )

    lines += [
        "",
        "## 5. Handback Breakdown by Teacher Segment Origin & Truncation Denominator",
        "",
        "| Group | Arm | Origin | Total HB | Right-trunc `<20` | Obs `>=20` | Retrig `<=19` (all / obs20) | Rate (all) | Rate (obs20) | Hard-tilt retrig `<=19` (obs20) |",
        "| --- | --- | --- | ---: | ---: | ---: | --- | ---: | ---: | ---: |",
    ]
    for label, a, b in (
        ("pair1", pairs_data["pair1"]["A"], pairs_data["pair1"]["B"]),
        ("pair2", pairs_data["pair2"]["A"], pairs_data["pair2"]["B"]),
        ("Combined", combined["A"], combined["B"]),
    ):
        for arm_lbl, x in (("A", a), ("B", b)):
            for orig in ("startup", "scheduled", "nonscheduled", "__all__"):
                o = x["by_origin"][orig]
                lines.append(
                    f"| {label} | {arm_lbl} | `{orig}` | {o['handbacks_total']} | {o['right_truncated_lt20']} | "
                    f"{o['observable_ge20_ticks']} | {o['retrigger_le19_all']} / {o['retrigger_le19_obs20']} | "
                    f"{_pct(o['retrigger_le19_rate_all'])} | {_pct(o['retrigger_le19_rate_obs20'])} | {o['retrigger_hard_tilt_obs20']} |"
                )

    lines += [
        "",
        "## 6. Foot-Slip Missingness & Root Lateral Displacement Disclosure",
        "",
        f"- **{analysis['foot_slip_disclosure']}**",
        "- Root lateral values reported only for completeness (NOT foot slip):",
        f"  - pair1 A: `body_dy_sum={pairs_data['pair1']['A']['body_dy_sum_root_only_not_slip']}`, `abs_body_dy_sum={pairs_data['pair1']['A']['abs_body_dy_sum_root_only_not_slip']}`, `max|y-y0|={pairs_data['pair1']['A']['max_abs_world_y_minus_y0_max_not_slip']}`",
        f"  - pair1 B: `body_dy_sum={pairs_data['pair1']['B']['body_dy_sum_root_only_not_slip']}`, `abs_body_dy_sum={pairs_data['pair1']['B']['abs_body_dy_sum_root_only_not_slip']}`, `max|y-y0|={pairs_data['pair1']['B']['max_abs_world_y_minus_y0_max_not_slip']}`",
        f"  - pair2 A: `body_dy_sum={pairs_data['pair2']['A']['body_dy_sum_root_only_not_slip']}`, `abs_body_dy_sum={pairs_data['pair2']['A']['abs_body_dy_sum_root_only_not_slip']}`, `max|y-y0|={pairs_data['pair2']['A']['max_abs_world_y_minus_y0_max_not_slip']}`",
        f"  - pair2 B: `body_dy_sum={pairs_data['pair2']['B']['body_dy_sum_root_only_not_slip']}`, `abs_body_dy_sum={pairs_data['pair2']['B']['abs_body_dy_sum_root_only_not_slip']}`, `max|y-y0|={pairs_data['pair2']['B']['max_abs_world_y_minus_y0_max_not_slip']}`",
    ]
    (OUT_DIR / "AB_EXPLORATORY_REPORT.md").write_text("\n".join(lines) + "\n")
    print(json.dumps({"status": "PART_B_EXPLORATORY_REPORT_OK", "decision": analysis["decision"], "out_dir": str(OUT_DIR)}))


if __name__ == "__main__":
    main()
