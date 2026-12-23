"""Standalone read-only CPU deployment-scope audit for R6E-Fix.

Completely independent of the running GPU collection queue:
- Only reads completed batch directories containing `summary.json` (skips in-progress dirs).
- Primary scope: deployment forward+turn (`deploy_vy0`), aligned with
  `MultiSkillPointMapDataset._load_single` in
  `/data/g1_stairs_work/multiskill_20261206/scripts/train_dp_ddp_r5.py`:
  * line 306 `h_sl = slice(anchor - 9, anchor + 1)` -> 10 history frames [t-9..t]
  * line 307 `a_sl = slice(anchor, anchor + 20)` -> 20 target action/future frames [t..t+19]
  * line 320 `future_target_from_h5(ep, anchor, 20)` (defined at line 100, `start, stop =
    anchor + 1, anchor + horizon + 1` = [t+1..t+20]) -> `t+20` is the post-last-action state.
  * So the primary main window is `t-9:t+20` (slice end exclusive), and the observed state
    horizon end `t+20` comes from `future_target_from_h5`.
  * Anchor conditions: `9 <= t`, `t + 20 < T`, `train_window_valid[t] == 1`, and
    `command[t-9 : t+20, 1] == 0`.
- Pair auxiliary windows: when the sampling plan has `want_pair == True`, `train_dp_ddp_r5.py`
  (`_load_single(index + 1)`, line ~360) additionally loads the adjacent anchor `t+1`
  (`anchor_tick+1`, history [t-8..t+1] + target [t+1..t+20] = `[t-8:t+21]`). Those auxiliary
  draws are counted in a SEPARATE `pair_aux_window_sampling_exposure` block and are NEVER
  mixed into the primary sampling counts.
- Separates non-scheduled `deploy_vy0` takeovers into:
  * Category A (`recovered_full4_onset_immediate_strict`): `t in valid_recovery_window_starts`
    (counted as `confirmed_strict_window`).
  * Category B (`recovered_full4_onset_delayed_strict`): `t not in valid_recovery_window_starts`
    with subsequent strict recovery starts `w > t` (when `t` is in `train_window_valid`,
    labeled `confirmed_event_onset_only` — NEVER mixed into strict recovery starts).
  * `recovered_pre_student_lt4`, `unrecovered`, and boundary-truncated events.
- Reports active lateral (`|vy| > 0.05`) ONLY as diagnostic (`diagnostic_only_not_acceptance=True`),
  sign-separated (`pos`/`neg`) with separate denominators (`all_pure_teacher_subsegments`,
  `ge10_frames`, `mid_5_to_9_frames`, `edge_1_to_4_frames`).
- When `--sampling-plan` and `--sources-map` are given, computes exact primary-draw exposure,
  dedup hits, zero-exposure counts, and repeat distributions using keys
  `("primary_ids", "episode_idx", "anchor_tick", "want_pair")`.
"""

from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import json
import math
from pathlib import Path
import sys
from typing import Any

import h5py
import numpy as np

R6E_SCRIPTS = Path("/data/g1_stairs_work/r6_allterrain_20261219/r6e/scripts")
R6E_FIX_SCRIPTS = Path(__file__).resolve().parent
for _p in (R6E_SCRIPTS, R6E_FIX_SCRIPTS):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

import r6e_recovery as r6e_rec
import r6e_fix_recovery as r6e_fix_rec

TERRAIN_ORDER = (
    "flat",
    "stairs_down",
    "stairs_up",
    "slopes",
    "gap",
    "low_platforms",
    "stepping_stones_columns",
)
FIRST3_BATCHES = (
    "flat_r6efix_a_d4_s61229101",
    "flat_r6efix_b_d6_s61229102",
    "slopes_r6efix_a_d5_s61229107",
)
FIRST8_BATCHES = (
    "flat_r6efix_a_d4_s61229101",
    "flat_r6efix_b_d6_s61229102",
    "slopes_r6efix_a_d5_s61229107",
    "slopes_r6efix_b_d6_s61229108",
    "low_platforms_r6efix_a_d4_s61229111",
    "low_platforms_r6efix_b_d6_s61229112",
    "gap_r6efix_a_d4_s61229109",
    "gap_r6efix_b_d5_s61229110",
)
FIRST12_BATCHES = FIRST8_BATCHES + (
    "stairs_up_r6efix_a_d4_s61229105",
    "stairs_up_r6efix_b_d6_s61229106",
    "stairs_down_r6efix_a_d5_s61229103",
    "stairs_down_r6efix_b_d6_s61229104",
)
# Strict reconstruction spot checks for the two episodes that exposed the v2
# `terminated=True`-first branch bug (18 windows recovered by exact dual-branch cross-check).
FIRST12_SPOT_CHECKS = (
    ("slopes_r6efix_b_d6_s61229108", "episode_018.h5", 13, tuple(range(636, 646))),
    ("stairs_up_r6efix_a_d4_s61229105", "episode_007.h5", 39, tuple(range(640, 648))),
)
ZERO_LAT_PROFILES = {
    "flat_zero_lat_straight",
    "flat_pure_turn",
    "flat_fwd_turn_zero_lat",
    "flat_fwd_pure_turn_fwd",
    "zero_lat_straight",
    "zero_lat_stop_go",
    "pure_turn_and_go",
    "gentle_turn_zero_lat",
}
PLAN_KEYS = ("primary_ids", "episode_idx", "anchor_tick", "want_pair")
VY_ZERO_TOL = 1e-6
ACTIVE_VY_THRESH = 0.05
# Read from r6e_fix_sampler.py:524-525 (`make_r6e_fix_batches` defaults):
#   max_repeat_per_window: int = 8   -> dedicated capped buckets (strict/onset/lat/turn/sched_full4)
#   max_global_repeat: int = 12      -> general / all-cap fallback buckets
DEDICATED_BUCKET_CAP = 8
GENERAL_GLOBAL_CAP = 12
VYAW_ZERO_TOL = 1e-3
WINDOW_ALIGNMENT_CONTRACT = {
    "reference": "/data/g1_stairs_work/multiskill_20261206/scripts/train_dp_ddp_r5.py",
    "history_slice_line": 306,
    "history_slice": "h_sl = slice(anchor - 9, anchor + 1) -> 10 frames [t-9..t]",
    "target_action_slice_line": 307,
    "target_action_slice": "a_sl = slice(anchor, anchor + 20) -> 20 frames [t..t+19]",
    "future_target_line": 320,
    "future_target_definition_line": 100,
    "future_target_slice": "future_target_from_h5(ep, anchor, 20): start,stop = anchor+1, anchor+21 -> [t+1..t+20]; t+20 is the post-last-action state",
    "main_window": "t-9:t+20 (end-exclusive) = history [t-9..t] + target [t..t+19], ending at post-action state t+20",
    "pair_aux_window": "anchor_tick+1 -> history [t-8..t+1] + target [t+1..t+20] = [t-8:t+21]",
    "note": "t+20 is an observed post-last-action state supplied by future_target_from_h5, not part of the 20-action target slice a_sl.",
}
DEPLOY_VY0_RECOVERY_RATE_CONTRACT = (
    "Per-terrain recovery rates (e.g. slopes 7/28) are ONLY over saved episodes with command-matched "
    "in_bounds deploy_vy0 non-scheduled takeovers (9<=t, t+20<T, all |vy|<=1e-6 over [t-9:t+20]). "
    "Unsaved episodes do not write HDF5 files and are NOT in this denominator, so the rate is a "
    "saved-episode conditional rate, not an all-simulated-env rate."
)


def _quantiles(vals: list[float] | list[int]) -> dict[str, Any]:
    if not vals:
        return {"count": 0, "min": None, "p25": None, "median": None, "p75": None, "p90": None, "max": None}
    arr = np.asarray(vals, dtype=np.float64)
    return {
        "count": int(len(arr)),
        "min": round(float(np.min(arr)), 4),
        "p25": round(float(np.percentile(arr, 25)), 4),
        "median": round(float(np.median(arr)), 4),
        "p75": round(float(np.percentile(arr, 75)), 4),
        "p90": round(float(np.percentile(arr, 90)), 4),
        "max": round(float(np.max(arr)), 4),
    }


def _duration_buckets(runs: list[int]) -> dict[str, Any]:
    b = Counter({"0": 0, "1..3": 0, "4..9": 0, "10..24": 0, "25..49": 0, ">=50": 0, ">=4_full4": 0})
    for r in runs:
        if r == 0:
            b["0"] += 1
        elif 1 <= r <= 3:
            b["1..3"] += 1
        elif 4 <= r <= 9:
            b["4..9"] += 1
        elif 10 <= r <= 24:
            b["10..24"] += 1
        elif 25 <= r <= 49:
            b["25..49"] += 1
        else:
            b[">=50"] += 1
        if r >= 4:
            b[">=4_full4"] += 1
    return {"buckets": dict(b), "quantiles_ticks": _quantiles(runs)}


def _contiguous_spans(mask: np.ndarray) -> list[tuple[int, int]]:
    arr = np.asarray(mask, dtype=bool)
    if len(arr) == 0:
        return []
    d = np.diff(np.r_[0, arr.astype(np.int8), 0])
    starts = np.flatnonzero(d == 1)
    ends = np.flatnonzero(d == -1)
    return [(int(s), int(e)) for s, e in zip(starts, ends)]


def _pre_student_run(se: np.ndarray, t: int) -> int:
    run = 0
    k = int(t) - 1
    while k >= 0 and bool(se[k]):
        run += 1
        k -= 1
    return run


def _is_deploy_vy0_anchor(cmd: np.ndarray, t: int, T: int) -> bool:
    return (9 <= t) and (t + 20 < T) and bool(np.all(np.abs(cmd[t - 9 : t + 20, 1]) <= VY_ZERO_TOL))


def _is_deploy_vy0_inclusive_end(cmd: np.ndarray, t: int, T: int) -> bool:
    return (9 <= t) and (t + 20 < T) and bool(np.all(np.abs(cmd[t - 9 : t + 21, 1]) <= VY_ZERO_TOL))


def _summarize_exposure(
    keys_set: set[tuple[str, int]],
    draw_counts: Counter | None,
) -> dict[str, Any]:
    if draw_counts is None:
        return {"pool_unique_starts": len(keys_set)}
    hits = [int(draw_counts.get(k, 0)) for k in keys_set]
    pos_hits = [h for h in hits if h > 0]
    pool_n = len(keys_set)
    hit_n = len(pos_hits)
    zero_n = pool_n - hit_n
    total_draws = int(sum(hits))
    if pos_hits:
        arr = np.asarray(pos_hits, dtype=np.float64)
        rep_mean = round(float(np.mean(arr)), 4)
        rep_med = round(float(np.median(arr)), 4)
        rep_p90 = round(float(np.percentile(arr, 90)), 4)
        rep_max = int(np.max(arr))
        gt8 = int(np.sum(arr > 8))
        gt12 = int(np.sum(arr > 12))
    else:
        rep_mean = rep_med = rep_p90 = 0.0
        rep_max = 0
        gt8 = 0
        gt12 = 0
    return {
        "pool_unique_starts": pool_n,
        "primary_draws_total": total_draws,
        "unique_starts_hit": hit_n,
        "zero_exposure_starts": zero_n,
        "zero_exposure_frac": round(zero_n / pool_n, 4) if pool_n > 0 else 0.0,
        "mean_repeats_on_hit": rep_mean,
        "median_repeats_on_hit": rep_med,
        "p90_repeats_on_hit": rep_p90,
        "max_repeats": rep_max,
        "starts_with_global_repeats_gt_8": gt8,
        "starts_with_global_repeats_gt_12": gt12,
    }


def _summarize_pair_aux(
    aux_draw_counts: Counter | None,
    hp_to_terrain: dict[str, str],
    valid_any_by_t: dict[str, set[tuple[str, int]]],
    valid_vy0_by_t: dict[str, set[tuple[str, int]]],
    terrain: str | None,
) -> dict[str, Any] | None:
    """Auxiliary paired window (`anchor_tick+1`, `[t-8:t+21]`), NEVER mixed into primary draws."""
    if aux_draw_counts is None:
        return None
    audited_hps = set(hp_to_terrain)
    if terrain is None:
        items = list(aux_draw_counts.items())
        va = set().union(*valid_any_by_t.values()) if valid_any_by_t else set()
        v0 = set().union(*valid_vy0_by_t.values()) if valid_vy0_by_t else set()
    else:
        items = [(k, v) for k, v in aux_draw_counts.items() if hp_to_terrain.get(k[0]) == terrain]
        va = valid_any_by_t.get(terrain, set())
        v0 = valid_vy0_by_t.get(terrain, set())
    within = [(k, v) for k, v in items if k[0] in audited_hps]
    outside_draws = int(sum(v for k, v in items if k[0] not in audited_hps))
    within_keys = {k for k, _ in within}
    within_draws = int(sum(v for _, v in within))
    in_any = {k for k in within_keys if k in va}
    in_v0 = {k for k in within_keys if k in v0}
    draws_any = int(sum(v for k, v in within if k in va))
    draws_v0 = int(sum(v for k, v in within if k in v0))
    return {
        "scope_note": (
            "Paired auxiliary windows (`want_pair == True`, aux anchor = primary anchor_tick + 1, "
            "window [t-8:t+21]) are reported ONLY here and are NEVER mixed into primary sampling counts."
        ),
        "window": "[t-8:t+21] with aux anchor = anchor_tick + 1",
        "aux_draws_total": int(sum(v for _, v in items)),
        "unique_aux_starts": int(len(items)),
        "aux_draws_outside_audited_batches": outside_draws,
        "aux_draws_within_audited_batches": within_draws,
        "unique_aux_starts_within_audited": int(len(within_keys)),
        "aux_starts_in_valid_window_pool": int(len(in_any)),
        "aux_draws_in_valid_window_pool": draws_any,
        "aux_starts_with_deploy_vy0_retained": int(len(in_v0)),
        "aux_draws_deploy_vy0_retained": draws_v0,
        "deploy_vy0_retention_frac_unique_within": round(len(in_v0) / len(within_keys), 4) if within_keys else None,
        "deploy_vy0_retention_frac_draws_within": round(draws_v0 / within_draws, 4) if within_draws else None,
        "never_mixed_into_primary_draws": True,
    }


def _load_sampling_audit(plan_path: Path | None, audit_arg: Path | None) -> dict[str, Any] | None:
    if audit_arg is not None:
        cand: Path | None = Path(audit_arg)
        if not cand.is_file():
            raise FileNotFoundError(f"--sampling-audit not found: {cand}")
    elif plan_path is not None:
        cand = Path(plan_path).parent / "sampling_audit.json"
        if not cand.is_file():
            return None
    else:
        return None
    raw = json.loads(Path(cand).read_text())
    capped = raw.get("max_repeat_capped_buckets")
    global_max = raw.get("max_repeat_global")
    ded_cap = int(raw.get("max_repeat_per_window", DEDICATED_BUCKET_CAP))
    gen_cap = int(raw.get("max_global_repeat", GENERAL_GLOBAL_CAP))
    return {
        "sampling_audit_path": str(Path(cand).resolve()),
        "sampling_audit_loaded": True,
        "json_key_for_capped_buckets": "max_repeat_capped_buckets",
        "audit_max_repeat_capped_buckets": int(capped) if capped is not None else None,
        "audit_max_repeat_global": int(global_max) if global_max is not None else None,
        "dedicated_bucket_cap": ded_cap,
        "general_global_cap": gen_cap,
        "dedicated_bucket_cap_source": "r6e_fix_sampler.py:524 max_repeat_per_window=8",
        "general_global_cap_source": "r6e_fix_sampler.py:525 max_global_repeat=12",
        "dedicated_bucket_cap_ok": bool(capped is not None and int(capped) <= ded_cap),
        "global_repeat_cap_ok": bool(global_max is not None and int(global_max) <= gen_cap),
        "caps_split_note": (
            "Two separate caps in r6e_fix_sampler.make_r6e_fix_batches: dedicated_bucket_cap=8 "
            "(max_repeat_per_window, applied to strict/onset/lateral/turn/sched_full4 buckets and "
            "audited as audit['max_repeat_capped_buckets']) and general_global_cap=12 "
            "(max_global_repeat, applied to general/all_cap pools and audited as audit['max_repeat_global'])."
        ),
        "old_4241_note": (
            "Old 4,241 plan global max repeats = 9 (> dedicated cap 8) is NOT a dedicated-bucket cap "
            "violation: dedicated capped buckets max = 8 (audit max_repeat_capped_buckets=8), while 9 "
            "comes from general-bucket draws governed by max_global_repeat=12."
        ),
    }


def _iso_branch_matches(
    *,
    w: np.ndarray,
    clean: np.ndarray,
    iso_masks: dict[str, np.ndarray],
    has_attr_pre: bool,
    attr_pre: int,
    attr_iso_vyaw: int | None,
    attr_iso_vy: int | None,
    valid: np.ndarray,
) -> bool:
    if has_attr_pre:
        if int(w.sum()) != attr_pre:
            return False
        if not np.array_equal(clean, valid):
            return False
        if attr_iso_vyaw is not None and int(np.asarray(iso_masks["vyaw"], dtype=bool).sum()) != attr_iso_vyaw:
            return False
        if attr_iso_vy is not None and int(np.asarray(iso_masks["vy"], dtype=bool).sum()) != attr_iso_vy:
            return False
        return True
    return bool(np.array_equal(w, valid))


def reconstruct_pre_isolation_window_checked(
    *,
    path: str,
    se: np.ndarray,
    framevalid: np.ndarray,
    outcome: str,
    events: list[dict[str, Any]],
    attrs: dict[str, Any],
    valid: np.ndarray,
    root_xy: np.ndarray,
    root_rot_xyzw: np.ndarray,
    command: np.ndarray,
    base_h: np.ndarray | None = None,
    tilt_deg: np.ndarray | None = None,
    joint_limit_excess_physics: np.ndarray | None = None,
    dt: float = 0.02,
) -> tuple[np.ndarray, dict[str, np.ndarray], dict[str, Any]]:
    """Strictly reconstruct pre-isolation 20-tick windows; fail loudly, never guess.

    - `full_pass`: single candidate mask, verified against H5 attrs when present
      (`pre` count + `array_equal(clean, valid)` + exact `isolated_vyaw`/`isolated_vy`
      counts when present); when attrs are absent, requires `array_equal(pre_w, valid)`.
    - `local_recovery`: BOTH `terminated=False` and `terminated=True` branches are built
      and passed through `isolate_unqualified_teacher_axis_windows`; the matching rule is
      the same strict attr/valid check (or `array_equal(w, valid)` for legacy H5 without
      attrs). 0 matching branches, or 2 matching branches with differing masks, raise
      RuntimeError. If both branches match and are identical, returns `branch='both_identical'`
      with `terminated=None` (never fabricates a terminated value for legacy data).

    Returns `(pre_w, iso_masks, branch_status)` and is a pure function over numpy inputs
    so negative cases can be unit-tested in memory without HDF5 files.
    """
    se = np.asarray(se, dtype=bool)
    fv = np.asarray(framevalid, dtype=bool)
    valid = np.asarray(valid, dtype=bool)
    root_xy = np.asarray(root_xy, dtype=np.float64)
    root_rot_xyzw = np.asarray(root_rot_xyzw, dtype=np.float64)
    command = np.asarray(command)
    T = int(len(se))
    if len(fv) != T or len(valid) != T:
        raise ValueError(f"{path}: length mismatch se={len(se)} framevalid={len(fv)} valid={len(valid)}")

    has_attr_pre = "pre_isolation_valid_20t_windows" in attrs
    raw_attr_pre = attrs.get("pre_isolation_valid_20t_windows") if has_attr_pre else None
    attr_pre = int(raw_attr_pre) if raw_attr_pre is not None else 0
    attr_iso_vyaw = int(attrs["isolated_vyaw_20t_windows"]) if "isolated_vyaw_20t_windows" in attrs else None
    attr_iso_vy = int(attrs["isolated_vy_20t_windows"]) if "isolated_vy_20t_windows" in attrs else None

    def _isolate(w: np.ndarray) -> tuple[np.ndarray, dict[str, np.ndarray]]:
        clean_w, masks, _audit = r6e_fix_rec.isolate_unqualified_teacher_axis_windows(
            w,
            student_executed=se,
            root_xy=root_xy,
            root_rot_xyzw=root_rot_xyzw,
            command=command,
            dt=dt,
        )
        return np.asarray(clean_w, dtype=bool), {k: np.asarray(v, dtype=bool) for k, v in masks.items()}

    base_status: dict[str, Any] = {
        "path": str(path),
        "outcome": outcome,
        "T": T,
        "attr_pre_present": has_attr_pre,
        "attr_pre": attr_pre,
        "attr_iso_vyaw": attr_iso_vyaw,
        "attr_iso_vy": attr_iso_vy,
        "final_valid_count": int(valid.sum()),
    }

    if outcome == "full_pass":
        teacher_exec = ~se
        pre_w = np.zeros(T, dtype=bool)
        for t in range(9, max(9, T - 20)):
            if bool(teacher_exec[t : t + 20].all()) and bool(fv[t : t + 20].all()):
                pre_w[t] = True
        clean, masks = _isolate(pre_w)
        ok = _iso_branch_matches(
            w=pre_w, clean=clean, iso_masks=masks, has_attr_pre=has_attr_pre,
            attr_pre=attr_pre, attr_iso_vyaw=attr_iso_vyaw, attr_iso_vy=attr_iso_vy, valid=valid,
        )
        if not ok:
            raise RuntimeError(
                "Pre-isolation full_pass reconstruction failed strict attr/valid check: "
                f"path={path} T={T} window_count={int(pre_w.sum())} "
                f"attr_pre={attr_pre if has_attr_pre else None} final_valid_count={int(valid.sum())} "
                f"clean_count={int(clean.sum())} iso_vyaw_recomputed={int(masks['vyaw'].sum())} "
                f"attr_iso_vyaw={attr_iso_vyaw} iso_vy_recomputed={int(masks['vy'].sum())} attr_iso_vy={attr_iso_vy}"
            )
        status = dict(base_status)
        status.update({
            "mode": "full_pass_single_candidate",
            "branch": "full_pass",
            "terminated": False,
            "matched_branches": ["full_pass"],
            "branch_window_counts": {"full_pass": int(pre_w.sum())},
            "window_count": int(pre_w.sum()),
            "clean_window_count": int(clean.sum()),
        })
        return pre_w, masks, status

    if base_h is None or tilt_deg is None or joint_limit_excess_physics is None:
        raise ValueError(
            f"{path}: local_recovery strict reconstruction requires base_h, tilt_deg and joint_limit_excess_physics"
        )
    bh = np.asarray(base_h, dtype=np.float64)
    tl = np.asarray(tilt_deg, dtype=np.float64)
    ex = np.asarray(joint_limit_excess_physics, dtype=np.float64)

    branch_res: dict[bool, dict[str, Any]] = {}
    for term in (False, True):
        w, _reasons = r6e_fix_rec.build_local_recovery_window_mask(
            T,
            terminated=bool(term),
            student_executed=se,
            framevalid=fv,
            enriched_events=events,
            base_h=bh,
            tilt_deg=tl,
            joint_limit_excess_physics=ex,
        )
        w = np.asarray(w, dtype=bool)
        clean, masks = _isolate(w)
        matched = _iso_branch_matches(
            w=w, clean=clean, iso_masks=masks, has_attr_pre=has_attr_pre,
            attr_pre=attr_pre, attr_iso_vyaw=attr_iso_vyaw, attr_iso_vy=attr_iso_vy, valid=valid,
        )
        branch_res[bool(term)] = {
            "w": w,
            "clean": clean,
            "masks": masks,
            "matched": bool(matched),
            "window_count": int(w.sum()),
            "clean_count": int(clean.sum()),
        }

    matched_terms = [term for term in (False, True) if branch_res[term]["matched"]]
    branch_counts = {
        "terminated_false": branch_res[False]["window_count"],
        "terminated_true": branch_res[True]["window_count"],
    }
    fail_ctx = (
        f"path={path} T={T} outcome={outcome} branch_window_counts={branch_counts} "
        f"attr_pre={attr_pre if has_attr_pre else None} final_valid_count={int(valid.sum())} "
        f"attr_iso_vyaw={attr_iso_vyaw} attr_iso_vy={attr_iso_vy}"
    )
    if len(matched_terms) == 0:
        raise RuntimeError(f"Pre-isolation local_recovery reconstruction matched 0 branches: {fail_ctx}")
    if len(matched_terms) == 2 and not np.array_equal(branch_res[False]["w"], branch_res[True]["w"]):
        raise RuntimeError(
            f"Pre-isolation local_recovery reconstruction ambiguous: 2 branches match with different masks: {fail_ctx}"
        )

    if len(matched_terms) == 2:
        chosen_term: bool | None = None
        branch_name = "both_identical"
    else:
        chosen_term = matched_terms[0]
        branch_name = "terminated_false" if chosen_term is False else "terminated_true"
    chosen = branch_res[False] if chosen_term is None else branch_res[chosen_term]
    status = dict(base_status)
    status.update({
        "mode": "local_recovery_dual_branch_crosscheck",
        "branch": branch_name,
        "terminated": chosen_term,
        "matched_branches": [("terminated_false" if t is False else "terminated_true") for t in matched_terms],
        "branch_window_counts": branch_counts,
        "branch_clean_counts": {
            "terminated_false": branch_res[False]["clean_count"],
            "terminated_true": branch_res[True]["clean_count"],
        },
        "window_count": int(chosen["w"].sum()),
        "clean_window_count": int(chosen["clean"].sum()),
    })
    return chosen["w"], chosen["masks"], status


def _reconstruct_pre_isolation_window(*args: Any, **kwargs: Any) -> tuple[np.ndarray, dict[str, np.ndarray], dict[str, Any]]:
    """Thin alias -> `reconstruct_pre_isolation_window_checked` (returns 3-tuple)."""
    return reconstruct_pre_isolation_window_checked(*args, **kwargs)


def check_pre_isolation_spot_episode(
    h5_path: Path,
    expected_pre: int,
    required_ticks: tuple[int, ...],
) -> dict[str, Any]:
    """Run the strict reconstruction on one saved H5 episode for baseline spot checks."""
    with h5py.File(h5_path, "r") as f:
        valid = np.asarray(f["train_window_valid"], dtype=bool)
        se = np.asarray(f["student_executed"], dtype=bool)
        cmd = np.asarray(f["command"], dtype=np.float32)
        root_pos = np.asarray(f["root_pos"], dtype=np.float64)
        root_rot = np.asarray(f["root_rot"], dtype=np.float64)
        evs = json.loads(str(f.attrs.get("trigger_events_json", "[]"))) if "trigger_events_json" in f.attrs else []
        outcome = str(f.attrs.get("episode_outcome", ""))
        iso_attrs = {
            k: f.attrs[k]
            for k in ("pre_isolation_valid_20t_windows", "isolated_vyaw_20t_windows", "isolated_vy_20t_windows")
            if k in f.attrs
        }
        framevalid = (np.asarray(f["depth_selected_indices"]) >= 0).all(1) & (
            np.asarray(f["joint_limit_excess_physics"]) <= math.radians(10.0)
        )
        pre_w, _iso_masks, status = reconstruct_pre_isolation_window_checked(
            path=str(h5_path),
            se=se,
            framevalid=framevalid,
            outcome=outcome,
            events=evs,
            attrs=iso_attrs,
            valid=valid,
            base_h=np.asarray(f["audit_base_h"], dtype=np.float64) if "audit_base_h" in f else None,
            tilt_deg=np.asarray(f["audit_tilt_deg"], dtype=np.float64) if "audit_tilt_deg" in f else None,
            joint_limit_excess_physics=np.asarray(f["joint_limit_excess_physics"], dtype=np.float64),
            root_xy=root_pos[:, :2],
            root_rot_xyzw=root_rot,
            command=cmd,
            dt=0.02,
        )
    present = [int(t) for t in required_ticks if bool(pre_w[int(t)])]
    missing = [int(t) for t in required_ticks if not bool(pre_w[int(t)])]
    return {
        "h5_path": str(h5_path),
        "expected_pre_window_count": int(expected_pre),
        "pre_window_count": int(pre_w.sum()),
        "required_ticks": [int(t) for t in required_ticks],
        "required_ticks_present": present,
        "required_ticks_missing": missing,
        "all_required_ticks_present": len(missing) == 0,
        "branch": str(status["branch"]),
        "terminated": status["terminated"],
        "branch_window_counts": status.get("branch_window_counts"),
        "attr_pre_present": bool(status["attr_pre_present"]),
        "attr_pre": status["attr_pre"],
        "matches_expected_pre": bool(int(pre_w.sum()) == int(expected_pre)),
    }


def _classify_vyaw_isolated_window(cmd: np.ndarray, t: int) -> str:
    """Split vyaw-isolated windows into pure-turn / fwd-mixed / contains-vy categories."""
    hist = cmd[max(0, t - 9) : t + 20]
    if np.any(np.abs(hist[:, 1]) > ACTIVE_VY_THRESH):
        return "contains_vy_hist_or_cmd"
    win = cmd[t : t + 20]
    if np.any(np.abs(win[:, 0]) > 0.05):
        return "mixed_with_fwd_no_vy"
    return "full_window_pure_turn"


def _new_vyaw_comp_acc() -> dict[str, Any]:
    return {
        "reconstructed_pre_isolation_windows": 0,
        "post_isolation_valid_20t_windows": 0,
        "attr_pre_isolation_windows": 0,
        "attr_pre_present_episodes": 0,
        "pre_vs_attr_mismatch_episodes": 0,
        "recomputed_isolated_vyaw_windows": 0,
        "attr_isolated_vyaw_windows": 0,
        "attr_iso_present_episodes": 0,
        "attr_vs_recompute_mismatch_episodes": 0,
        "full_window_pure_turn": 0,
        "mixed_with_fwd_no_vy": 0,
        "contains_vy_hist_or_cmd": 0,
        "branch_full_pass_episodes": 0,
        "branch_terminated_false_episodes": 0,
        "branch_terminated_true_episodes": 0,
        "branch_both_identical_episodes": 0,
    }


def _finalize_vyaw_comp(acc: dict[str, Any]) -> dict[str, Any]:
    total = int(acc["full_window_pure_turn"] + acc["mixed_with_fwd_no_vy"] + acc["contains_vy_hist_or_cmd"])
    denom = total if total > 0 else 1
    return {
        "reconstructed_pre_isolation_windows": int(acc["reconstructed_pre_isolation_windows"]),
        "post_isolation_valid_20t_windows": int(acc["post_isolation_valid_20t_windows"]),
        "attr_pre_isolation_windows": int(acc["attr_pre_isolation_windows"]),
        "attr_pre_present_episodes": int(acc["attr_pre_present_episodes"]),
        "pre_vs_attr_mismatch_episodes": int(acc["pre_vs_attr_mismatch_episodes"]),
        "isolated_vyaw_windows": total,
        "attr_isolated_vyaw_windows": int(acc["attr_isolated_vyaw_windows"]),
        "attr_iso_present_episodes": int(acc["attr_iso_present_episodes"]),
        "attr_vs_recompute_mismatch_episodes": int(acc["attr_vs_recompute_mismatch_episodes"]),
        "branch_episode_counts": {
            "full_pass": int(acc["branch_full_pass_episodes"]),
            "terminated_false": int(acc["branch_terminated_false_episodes"]),
            "terminated_true": int(acc["branch_terminated_true_episodes"]),
            "both_identical": int(acc["branch_both_identical_episodes"]),
        },
        "reconstruction_contract": (
            "Strict dual-branch cross-check (`reconstruct_pre_isolation_window_checked`): full_pass "
            "single-candidate check, local_recovery builds terminated=False and terminated=True then "
            "requires exact attr/valid match (0 matches or 2 differing matches raise RuntimeError). "
            "When both branches match identically, branch='both_identical' with terminated=None "
            "(legacy data never fabricates a terminated value). No exceptions are swallowed."
        ),
        "full_window_pure_turn": int(acc["full_window_pure_turn"]),
        "mixed_with_fwd_no_vy": int(acc["mixed_with_fwd_no_vy"]),
        "contains_vy_hist_or_cmd": int(acc["contains_vy_hist_or_cmd"]),
        "fractions": {
            "full_window_pure_turn": round(acc["full_window_pure_turn"] / denom, 4),
            "mixed_with_fwd_no_vy": round(acc["mixed_with_fwd_no_vy"] / denom, 4),
            "contains_vy_hist_or_cmd": round(acc["contains_vy_hist_or_cmd"] / denom, 4),
        },
        "definition": (
            "Reconstructed pre-isolation windows via r6e_fix_recovery.isolate_unqualified_teacher_axis_windows; "
            "isolated = pre_window & iso_mask['vyaw']. Classes (mutually exclusive): contains_vy_hist_or_cmd "
            "(any |cmd vy|>0.05 in [t-9:t+20]); else mixed_with_fwd_no_vy (any |cmd vx|>0.05 in [t:t+20]); "
            "else full_window_pure_turn."
        ),
        "causal_caveat": (
            "gap 857 = 168/324/365 supports launching a frozen-vyaw validation test ONLY; it does NOT "
            "establish that weight norms cause the vyaw failures."
        ),
    }


def _new_unrec_acc() -> dict[str, Any]:
    return {"rows": []}


def _classify_unrecovered_primary_cause(row: dict[str, Any]) -> str:
    if row["seg_len"] < 20:
        return "seg_len_lt_20"
    if row["min_bh"] is not None and row["min_bh"] < 0.60:
        return "base_h_lt_0.60"
    if row["max_tilt"] is not None and row["max_tilt"] > 10.0:
        return "steep_tilt_gt_10deg_vx_present" if row["max_abs_vx_cmd"] > 0.05 else "steep_tilt_gt_10deg_no_vx"
    if row["reason"].startswith("risk_warning_low_progress_vx"):
        return "low_progress_vx_upright_stall_or_slide"
    return "other_axis_or_other"


def _q_from_rows(rows: list[dict[str, Any]], key: str) -> dict[str, Any]:
    vals = [float(r[key]) for r in rows if r.get(key) is not None]
    return _quantiles(vals)


def _finalize_unrec(acc: dict[str, Any]) -> dict[str, Any]:
    rows = list(acc["rows"])
    cause_counts = Counter(_classify_unrecovered_primary_cause(r) for r in rows)
    by_reason: dict[str, Any] = {}
    for rsn in sorted({r["reason"] for r in rows}):
        sub = [r for r in rows if r["reason"] == rsn]
        c = Counter(_classify_unrecovered_primary_cause(r) for r in sub)
        tilt_t = [r["tilt_at_trigger_deg"] for r in sub]
        max_t = [r["max_tilt"] for r in sub if r["max_tilt"] is not None]
        by_reason[rsn] = {
            "count": len(sub),
            "terrain_level": _q_from_rows(sub, "terrain_level"),
            "tilt_at_trigger_deg": _quantiles(tilt_t),
            "base_h_at_trigger": _q_from_rows(sub, "bh_at_trigger"),
            "max_tilt_seg_deg": _quantiles(max_t),
            "min_base_h_seg": _q_from_rows(sub, "min_bh"),
            "seg_len_ticks": _q_from_rows(sub, "seg_len"),
            "primary_cause_counts": dict(c),
            "tilt_at_trigger_gt_9deg_frac": round(float(np.mean(np.asarray(tilt_t) > 9.0)), 4) if tilt_t else None,
            "max_tilt_gt_10deg_frac": round(float(np.mean(np.asarray(max_t) > 10.0)), 4) if max_t else None,
        }

    def _verif(reason_key: str) -> dict[str, Any]:
        sub = [r for r in rows if r["reason"] == reason_key]
        if not sub:
            return {"count": 0}
        tilt_t = np.asarray([r["tilt_at_trigger_deg"] for r in sub], dtype=np.float64)
        max_t = np.asarray([r["max_tilt"] for r in sub if r["max_tilt"] is not None], dtype=np.float64)
        return {
            "count": len(sub),
            "tilt_at_trigger_deg_quantiles": _quantiles(tilt_t.tolist()),
            "max_tilt_seg_deg_quantiles": _quantiles(max_t.tolist()),
            "tilt_at_trigger_gt_9deg_frac": round(float(np.mean(tilt_t > 9.0)), 4) if len(tilt_t) else None,
            "tilt_at_trigger_gt_10deg_frac": round(float(np.mean(tilt_t > 10.0)), 4) if len(tilt_t) else None,
            "max_tilt_gt_10deg_frac": round(float(np.mean(max_t > 10.0)), 4) if len(max_t) else None,
            "primary_cause_counts": dict(Counter(_classify_unrecovered_primary_cause(r) for r in sub)),
            "by_terrain": dict(sorted(Counter(r["terrain"] for r in sub).items())),
        }

    flags = {
        "tilt_at_trigger_gt_9deg": int(sum(1 for r in rows if r["tilt_at_trigger_deg"] > 9.0)),
        "tilt_at_trigger_gt_10deg": int(sum(1 for r in rows if r["tilt_at_trigger_deg"] > 10.0)),
        "max_tilt_gt_10deg": int(sum(1 for r in rows if r["max_tilt"] is not None and r["max_tilt"] > 10.0)),
        "base_h_at_trigger_lt_0p60": int(sum(1 for r in rows if r["bh_at_trigger"] < 0.60)),
        "min_base_h_lt_0p60": int(sum(1 for r in rows if r["min_bh"] is not None and r["min_bh"] < 0.60)),
        "seg_len_lt_20": int(sum(1 for r in rows if r["seg_len"] < 20)),
        "reason_low_progress_vx": int(sum(1 for r in rows if r["reason"].startswith("risk_warning_low_progress_vx"))),
        "reason_hard_tilt": int(sum(1 for r in rows if r["reason"] == "hard_tilt")),
        "active_vx_cmd_present": int(sum(1 for r in rows if r["max_abs_vx_cmd"] > 0.05)),
    }
    return {
        "total_unrecovered": len(rows),
        "denominator_note": (
            "Unrecovered diagnostics cover ONLY saved HDF5 in_bounds deploy_vy0 non-scheduled takeovers "
            "with physically_recovered != True; unsaved episodes are not represented."
        ),
        "primary_cause_definition": (
            "Priority: seg_len_lt_20 -> base_h_lt_0.60 (min base_h over teacher segment) -> "
            "steep_tilt_gt_10deg_vx_present/no_vx (max tilt over segment > 10 deg) -> "
            "low_progress_vx_upright_stall_or_slide (low_progress_vx trigger, seg>=20, min_bh>=0.60, "
            "max_tilt<=10) -> other_axis_or_other."
        ),
        "primary_cause_counts": dict(cause_counts),
        "cause_flag_counts_nonexclusive": flags,
        "feature_quantiles": {
            "terrain_level": _q_from_rows(rows, "terrain_level"),
            "tilt_at_trigger_deg": _q_from_rows(rows, "tilt_at_trigger_deg"),
            "base_h_at_trigger": _q_from_rows(rows, "bh_at_trigger"),
            "max_tilt_seg_deg": _q_from_rows(rows, "max_tilt"),
            "min_base_h_seg": _q_from_rows(rows, "min_bh"),
            "seg_len_ticks": _q_from_rows(rows, "seg_len"),
        },
        "by_trigger_reason": by_reason,
        "trigger_timing_verification": {
            "hard_tilt": _verif("hard_tilt"),
            "risk_warning_low_progress_vx": _verif("risk_warning_low_progress_vx"),
            "risk_warning_low_progress_vyaw": _verif("risk_warning_low_progress_vyaw"),
            "note": (
                "Verifies whether hard_tilt / low_progress_vx warnings fire when posture tilt already "
                "violates the 10-deg recovery threshold (steep slope) or when the teacher stalls/slides "
                "upright (tilt<=10) under an active vx command."
            ),
        },
    }


def _new_scope_acc() -> dict[str, Any]:
    return {
        "non_sched_events": 0,
        "phys_recovered_events": 0,
        "passed_filter_events_any": 0,
        "passed_filter_events_full4": 0,
        "passed_filter_trajs_any": set(),
        "passed_filter_trajs_full4": set(),
        "strict_starts_any": set(),
        "strict_starts_full4": set(),
        "onset_only_starts_any": set(),
        "onset_only_starts_full4": set(),
        "reasons_non_sched": Counter(),
        "reasons_phys_recovered": Counter(),
        "reasons_passed_filter_any": Counter(),
        "reasons_passed_filter_full4": Counter(),
        "reasons_strict_starts_any": Counter(),
        "reasons_strict_starts_full4": Counter(),
        "pre_student_runs_all": [],
        "pre_student_runs_phys_rec": [],
        "pre_student_runs_passed_filter": [],
    }


def _finalize_scope_acc(acc: dict[str, Any], draw_counts: Counter | None) -> dict[str, Any]:
    return {
        "non_sched_events": int(acc["non_sched_events"]),
        "phys_recovered_events": int(acc["phys_recovered_events"]),
        "teacher_recover_rate": round(acc["phys_recovered_events"] / acc["non_sched_events"], 4) if acc["non_sched_events"] > 0 else 0.0,
        "passed_filter_events_any": int(acc["passed_filter_events_any"]),
        "passed_filter_events_full4": int(acc["passed_filter_events_full4"]),
        "passed_filter_trajs_any": len(acc["passed_filter_trajs_any"]),
        "passed_filter_trajs_full4": len(acc["passed_filter_trajs_full4"]),
        "strict_unique_starts_any": len(acc["strict_starts_any"]),
        "strict_unique_starts_full4": len(acc["strict_starts_full4"]),
        "onset_only_unique_starts_any": len(acc["onset_only_starts_any"]),
        "onset_only_unique_starts_full4": len(acc["onset_only_starts_full4"]),
        "reasons_non_sched": dict(acc["reasons_non_sched"]),
        "reasons_phys_recovered": dict(acc["reasons_phys_recovered"]),
        "reasons_passed_filter_any": dict(acc["reasons_passed_filter_any"]),
        "reasons_passed_filter_full4": dict(acc["reasons_passed_filter_full4"]),
        "reasons_strict_starts_any": dict(acc["reasons_strict_starts_any"]),
        "reasons_strict_starts_full4": dict(acc["reasons_strict_starts_full4"]),
        "pre_student_duration_all": _duration_buckets(acc["pre_student_runs_all"]),
        "pre_student_duration_phys_recovered": _duration_buckets(acc["pre_student_runs_phys_rec"]),
        "pre_student_duration_passed_filter": _duration_buckets(acc["pre_student_runs_passed_filter"]),
        "sampling_exposure_strict_any": _summarize_exposure(acc["strict_starts_any"], draw_counts) if draw_counts is not None else None,
        "sampling_exposure_strict_full4": _summarize_exposure(acc["strict_starts_full4"], draw_counts) if draw_counts is not None else None,
        "sampling_exposure_onset_only_full4": _summarize_exposure(acc["onset_only_starts_full4"], draw_counts) if draw_counts is not None else None,
    }


def _new_onset_split_acc() -> dict[str, Any]:
    return {
        "in_bounds_deploy_vy0_non_sched": 0,
        "unrecovered": 0,
        "recovered_pre_student_lt4": 0,
        "cat_a_onset_immediate_strict_full4": 0,
        "cat_a_in_train_window_valid": 0,
        "cat_a_not_in_train_window_valid": 0,
        "cat_a_reasons": Counter(),
        "cat_a_onset_keys_in_tv": set(),
        "cat_b_onset_delayed_strict_full4": 0,
        "cat_b_in_train_window_valid": 0,
        "cat_b_not_in_train_window_valid": 0,
        "cat_b_reasons": Counter(),
        "cat_b_onset_keys_in_tv": set(),
        "cat_b_onset_keys_by_reason_in_tv": defaultdict(set),
        "cat_b_offsets_ticks": [],
        "cat_b_offsets_ticks_by_reason": defaultdict(list),
        "cat_b_subseq_strict_starts_retained_deploy_vy0": set(),
        "cat_b_subseq_strict_starts_retained_all": set(),
        "recovered_full4_no_valid_starts_anomaly": 0,
        "boundary_truncated_vy0_events": 0,
        "boundary_truncated_phys_recovered": 0,
        "boundary_truncated_reasons": Counter(),
    }


def _finalize_onset_split_acc(acc: dict[str, Any], draw_counts: Counter | None) -> dict[str, Any]:
    offsets_t = acc["cat_b_offsets_ticks"]
    offsets_ms = [x * 20 for x in offsets_t]
    out: dict[str, Any] = {
        "contract_note": (
            "Category A onset ticks t are strictly inside valid_recovery_window_starts (confirmed_strict_window). "
            "Category B onset ticks t (when inside train_window_valid) are confirmed_event_onset_only and NEVER counted as strict recovery starts."
        ),
        "in_bounds_deploy_vy0_non_sched": int(acc["in_bounds_deploy_vy0_non_sched"]),
        "physically_recovered_total": int(
            acc["recovered_pre_student_lt4"]
            + acc["cat_a_onset_immediate_strict_full4"]
            + acc["cat_b_onset_delayed_strict_full4"]
            + acc["recovered_full4_no_valid_starts_anomaly"]
        ),
        "unrecovered": int(acc["unrecovered"]),
        "recovered_pre_student_lt4": int(acc["recovered_pre_student_lt4"]),
        "cat_a_onset_immediate_strict_full4": int(acc["cat_a_onset_immediate_strict_full4"]),
        "cat_a_in_train_window_valid": int(acc["cat_a_in_train_window_valid"]),
        "cat_a_not_in_train_window_valid": int(acc["cat_a_not_in_train_window_valid"]),
        "cat_a_reasons": dict(acc["cat_a_reasons"]),
        "cat_b_onset_delayed_strict_full4": int(acc["cat_b_onset_delayed_strict_full4"]),
        "cat_b_in_train_window_valid": int(acc["cat_b_in_train_window_valid"]),
        "cat_b_not_in_train_window_valid": int(acc["cat_b_not_in_train_window_valid"]),
        "cat_b_reasons": dict(acc["cat_b_reasons"]),
        "cat_b_recovery_offset_ticks": _quantiles(offsets_t),
        "cat_b_recovery_offset_ms": _quantiles(offsets_ms),
        "cat_b_recovery_offset_ticks_by_reason": {
            r: _quantiles(vs) for r, vs in sorted(acc["cat_b_offsets_ticks_by_reason"].items())
        },
        "cat_b_subseq_strict_starts_retained_deploy_vy0_count": len(acc["cat_b_subseq_strict_starts_retained_deploy_vy0"]),
        "cat_b_subseq_strict_starts_retained_all_count": len(acc["cat_b_subseq_strict_starts_retained_all"]),
        "recovered_full4_no_valid_starts_anomaly": int(acc["recovered_full4_no_valid_starts_anomaly"]),
        "boundary_truncated_vy0_events": int(acc["boundary_truncated_vy0_events"]),
        "boundary_truncated_phys_recovered": int(acc["boundary_truncated_phys_recovered"]),
        "boundary_truncated_reasons": dict(acc["boundary_truncated_reasons"]),
    }
    if draw_counts is not None:
        out["sampling_exposure_cat_a_onset_in_tv"] = _summarize_exposure(acc["cat_a_onset_keys_in_tv"], draw_counts)
        out["sampling_exposure_cat_b_onset_in_tv"] = _summarize_exposure(acc["cat_b_onset_keys_in_tv"], draw_counts)
        out["sampling_exposure_cat_b_onset_in_tv_by_reason"] = {
            r: _summarize_exposure(ks, draw_counts)
            for r, ks in sorted(acc["cat_b_onset_keys_by_reason_in_tv"].items())
        }
        out["sampling_exposure_cat_b_subseq_strict_deploy_vy0"] = _summarize_exposure(
            acc["cat_b_subseq_strict_starts_retained_deploy_vy0"], draw_counts
        )
        out["sampling_exposure_cat_b_subseq_strict_all"] = _summarize_exposure(
            acc["cat_b_subseq_strict_starts_retained_all"], draw_counts
        )
    return out


def _new_lat_diag_acc() -> dict[str, Any]:
    def _side() -> dict[str, Any]:
        return {
            "all_pure_teacher_subsegments": 0,
            "ge10_frames": {"trajs": set(), "subsegments": 0, "window_starts": set()},
            "mid_5_to_9_frames": {"trajs": set(), "subsegments": 0, "window_starts": set()},
            "edge_1_to_4_frames": {"trajs": set(), "subsegments": 0, "window_starts": set()},
        }
    return {"pos": _side(), "neg": _side()}


def _finalize_lat_diag_acc(acc: dict[str, Any], draw_counts: Counter | None) -> dict[str, Any]:
    out: dict[str, Any] = {
        "diagnostic_only_not_acceptance": True,
        "note": (
            "Active lateral (|vy| > 0.05) is diagnostic ONLY, NOT a deployment acceptance gate. "
            "Edge 1-4 frame overlap windows are retained as transition samples and NEVER counted as stable lateral evidence."
        ),
    }
    for sgn in ("pos", "neg"):
        src = acc[sgn]
        side_out: dict[str, Any] = {"all_pure_teacher_subsegments_in_saved_h5": int(src["all_pure_teacher_subsegments"])}
        for bname in ("ge10_frames", "mid_5_to_9_frames", "edge_1_to_4_frames"):
            bd = src[bname]
            item: dict[str, Any] = {
                "distinct_trajs": len(bd["trajs"]),
                "distinct_subsegments": int(bd["subsegments"]),
                "unique_window_starts": len(bd["window_starts"]),
            }
            if draw_counts is not None:
                item["sampling_exposure"] = _summarize_exposure(bd["window_starts"], draw_counts)
            side_out[bname] = item
        out[sgn] = side_out
    return out


def _new_prefilter_acc() -> dict[str, Any]:
    return {
        "batches": 0,
        "simulated_envs": 0,
        "survived_envs": 0,
        "saved_episodes": 0,
        "full_pass_qualified": 0,
        "failed_local_recovery_saved": 0,
        "prefilter_non_scheduled_triggers_total": 0,
        "prefilter_non_scheduled_phys_recovered_total": 0,
        "postfilter_non_scheduled_triggers_total": 0,
        "postfilter_non_scheduled_phys_recovered_total": 0,
        "skipped_reasons": Counter(),
        "local_filter_reasons": Counter(),
        "iso_pre_windows": 0,
        "iso_post_windows": 0,
        "iso_vy_windows": 0,
        "iso_vyaw_windows": 0,
        "delays_ms": Counter(),
        "ground_friction_pairs": Counter(),
    }


def _load_primary_draw_counts(
    plan_path: Path, sources_map_path: Path
) -> tuple[Counter, Counter, dict[str, Any]]:
    """Return (primary_counts, pair_aux_counts, meta).

    primary_counts counts draws at each plan's primary `anchor_tick` (all draws).
    pair_aux_counts counts ONLY `want_pair == True` draws mapped to the auxiliary window
    anchor `anchor_tick + 1` ([t-8:t+21]); they are never merged into primary counts.
    """
    npz = np.load(plan_path)
    for k in PLAN_KEYS:
        assert k in npz.files, f"Missing expected key {k!r} in {plan_path}; found {list(npz.files)}"
    ep_ids = np.asarray(npz["episode_idx"])
    a_ticks = np.asarray(npz["anchor_tick"])
    want_pair = np.asarray(npz["want_pair"]).astype(bool)
    assert len(ep_ids) == len(a_ticks) == len(npz["primary_ids"]) == len(want_pair), "Plan array length mismatch"
    smap = json.loads(sources_map_path.read_text())
    by_idx = {int(r["episode_idx"]): r for r in smap}
    counts: Counter = Counter()
    aux_counts: Counter = Counter()
    sg_counts: Counter = Counter()
    aux_sg_counts: Counter = Counter()
    for eid_raw, tick_raw, wp_raw in zip(ep_ids, a_ticks, want_pair):
        eid = int(eid_raw)
        row = by_idx[eid]
        hp = str(Path(row["h5_path"]).resolve())
        counts[(hp, int(tick_raw))] += 1
        sg = str(row.get("source_group", ""))
        if sg.startswith("r6e_fix_"):
            bucket = "r6e_fix"
        elif sg.startswith("r6e_"):
            bucket = "r6e_old"
        else:
            bucket = "base_other"
        sg_counts[bucket] += 1
        if bool(wp_raw):
            aux_counts[(hp, int(tick_raw) + 1)] += 1
            aux_sg_counts[bucket] += 1
    meta = {
        "sampling_plan": str(plan_path.resolve()),
        "sources_map": str(sources_map_path.resolve()),
        "total_primary_draws": int(len(ep_ids)),
        "unique_ep_tick_hit": int(len(counts)),
        "draws_by_source_bucket": dict(sg_counts),
        "plan_keys_verified": list(PLAN_KEYS),
        "want_pair_true_draws": int(np.sum(want_pair)),
        "primary_draws_total_including_want_pair_true": int(len(ep_ids)),
        "pair_aux_window_draws_total": int(sum(aux_counts.values())),
        "pair_aux_window_unique_starts": int(len(aux_counts)),
        "pair_aux_window_draws_by_source_bucket": dict(aux_sg_counts),
        "pair_aux_window_mapping": (
            "For want_pair == True plans, the sampler pairs the primary anchor t with auxiliary anchor t+1 "
            "(train_dp_ddp_r5.py `_load_single(index + 1)`); aux window = [t-8:t+21]. Aux counts are kept "
            "in `pair_aux_window_sampling_exposure` only and NEVER mixed into primary sampling counts."
        ),
        "window_alignment_contract": WINDOW_ALIGNMENT_CONTRACT,
    }
    return counts, aux_counts, meta


def analyze_batches(
    batch_dirs: list[Path],
    *,
    draw_counts: Counter | None = None,
    aux_draw_counts: Counter | None = None,
    batch_label: str = "completed",
) -> dict[str, Any]:
    pref_by_t: dict[str, dict[str, Any]] = defaultdict(_new_prefilter_acc)
    deploy_by_t: dict[str, dict[str, Any]] = defaultdict(_new_scope_acc)
    allsaved_by_t: dict[str, dict[str, Any]] = defaultdict(_new_scope_acc)
    onset_by_t: dict[str, dict[str, Any]] = defaultdict(_new_onset_split_acc)
    lat_by_t: dict[str, dict[str, Any]] = defaultdict(_new_lat_diag_acc)
    vyaw_comp_by_t: dict[str, dict[str, Any]] = defaultdict(_new_vyaw_comp_acc)
    unrec_by_t: dict[str, dict[str, Any]] = defaultdict(_new_unrec_acc)
    drift_win_abs_dy_by_t: dict[str, list[float]] = defaultdict(list)
    drift_ep_max_abs_y_by_t: dict[str, list[float]] = defaultdict(list)
    drift_ep_max_abs_y_straight_by_t: dict[str, list[float]] = defaultdict(list)
    drift_ep_max_abs_y_turn_by_t: dict[str, list[float]] = defaultdict(list)
    all_valid_vy0_starts_by_t: dict[str, set[tuple[str, int]]] = defaultdict(set)
    all_valid_any_starts_by_t: dict[str, set[tuple[str, int]]] = defaultdict(set)
    hp_to_terrain: dict[str, str] = {}
    levels_saved_by_t: dict[str, Counter] = defaultdict(Counter)
    levels_cat_a_by_t: dict[str, Counter] = defaultdict(Counter)
    levels_cat_b_by_t: dict[str, Counter] = defaultdict(Counter)
    foot_mu_by_t: dict[str, list[float]] = defaultdict(list)
    profiles_saved_by_t: dict[str, Counter] = defaultdict(Counter)
    profiles_zero_lat_saved_by_t: dict[str, int] = defaultdict(int)
    profiles_active_vy_saved_by_t: dict[str, int] = defaultdict(int)
    inc_end_diff_count = 0
    batch_summaries: list[dict[str, Any]] = []

    for bdir in batch_dirs:
        s = json.loads((bdir / "summary.json").read_text())
        terrain = str(s["terrain"])
        pf = pref_by_t[terrain]
        pf["batches"] += 1
        pf["simulated_envs"] += int(s.get("num_envs", 0))
        pf["survived_envs"] += int(s.get("survived", 0))
        pf["saved_episodes"] += int(s.get("saved_episodes", len(s.get("episodes", []))))
        pf["full_pass_qualified"] += int(s.get("full_pass_qualified", s.get("qualified", 0)))
        pf["failed_local_recovery_saved"] += int(s.get("failed_local_recovery_saved", 0))
        pre_a = s.get("prefilter_audit", {})
        post_a = s.get("postfilter_audit", {})
        pf["prefilter_non_scheduled_triggers_total"] += int(pre_a.get("non_scheduled_triggers_total", 0))
        pf["prefilter_non_scheduled_phys_recovered_total"] += int(pre_a.get("non_scheduled_phys_recovered_total", 0))
        pf["postfilter_non_scheduled_triggers_total"] += int(post_a.get("non_scheduled_triggers_total", 0))
        pf["postfilter_non_scheduled_phys_recovered_total"] += int(post_a.get("non_scheduled_phys_recovered_total", 0))
        for rk, rv in (s.get("skipped_reasons") or {}).items():
            pf["skipped_reasons"][rk] += int(rv)
        for lk, lv in (pre_a.get("local_filter_reasons") or {}).items():
            pf["local_filter_reasons"][lk] += int(lv)
        iso_post = (s.get("teacher_axis_isolation_audit") or {}).get("postfilter_saved_episodes") or {}
        if iso_post:
            pf["iso_pre_windows"] += int(iso_post.get("pre_isolation_valid_20t_windows", 0))
            pf["iso_post_windows"] += int(iso_post.get("post_isolation_valid_20t_windows", 0))
            pf["iso_vy_windows"] += int(((iso_post.get("axes") or {}).get("vy") or {}).get("isolated_20t_windows_active", 0))
            pf["iso_vyaw_windows"] += int(((iso_post.get("axes") or {}).get("vyaw") or {}).get("isolated_20t_windows_active", 0))
        if "action_delay_ms" in s:
            pf["delays_ms"][int(s["action_delay_ms"])] += 1
        if "ground_static_readback" in s and "ground_dynamic_readback" in s:
            pf["ground_friction_pairs"][f"{s['ground_static_readback']:.2f}/{s['ground_dynamic_readback']:.2f}"] += 1

        b_strict_f4_all = 0
        b_strict_f4_vy0 = 0
        b_lat_pos_sub_all = 0
        b_lat_neg_sub_all = 0
        b_lat_pos_sub_ge10 = 0
        b_lat_neg_sub_ge10 = 0
        b_vyaw = _new_vyaw_comp_acc()

        for ep in s.get("episodes", []):
            hp = str(Path(ep["path"]).resolve())
            hp_to_terrain[hp] = terrain
            with h5py.File(hp, "r") as f:
                valid = np.asarray(f["train_window_valid"], dtype=bool)
                se = np.asarray(f["student_executed"], dtype=bool)
                cmd = np.asarray(f["command"], dtype=np.float32)
                root_pos = np.asarray(f["root_pos"], dtype=np.float64)
                root_rot = np.asarray(f["root_rot"], dtype=np.float64)
                T = len(valid)
                evs = json.loads(str(f.attrs.get("trigger_events_json", "[]"))) if "trigger_events_json" in f.attrs else []
                t_lvl = int(f.attrs.get("terrain_level", ep.get("terrain_level", -1)))
                prof = str(f.attrs.get("cmd_profile", "unknown"))
                outcome = str(f.attrs.get("episode_outcome", ""))
                has_iso_attr = "isolated_vyaw_20t_windows" in f.attrs
                has_pre_attr = "pre_isolation_valid_20t_windows" in f.attrs
                epoch_iso = int(f.attrs.get("isolated_vyaw_20t_windows", 0) or 0) if has_iso_attr else 0
                epoch_pre = int(f.attrs.get("pre_isolation_valid_20t_windows", 0) or 0) if has_pre_attr else 0
                if "audit_tilt_deg" in f:
                    tilt = np.asarray(f["audit_tilt_deg"], dtype=np.float64)
                else:
                    tilt = np.asarray(f["state"][:, 0], dtype=np.float64) * 0.0
                if "audit_base_h" in f:
                    base_h = np.asarray(f["audit_base_h"], dtype=np.float64)
                else:
                    base_h = np.asarray(f["root_pos"][:, 2], dtype=np.float64)
                if "foot_friction_left" in f.attrs:
                    foot_mu_by_t[terrain].append(float(f.attrs["foot_friction_left"]))
                if "foot_friction_right" in f.attrs:
                    foot_mu_by_t[terrain].append(float(f.attrs["foot_friction_right"]))

                # --- vyaw isolation composition (strict reconstruction; exceptions NEVER swallowed) ---
                framevalid = (np.asarray(f["depth_selected_indices"]) >= 0).all(1) & (
                    np.asarray(f["joint_limit_excess_physics"]) <= math.radians(10.0)
                )
                iso_attrs = {
                    k: f.attrs[k]
                    for k in ("pre_isolation_valid_20t_windows", "isolated_vyaw_20t_windows", "isolated_vy_20t_windows")
                    if k in f.attrs
                }
                pre_w, iso_masks, branch_status = reconstruct_pre_isolation_window_checked(
                    path=hp,
                    se=se,
                    framevalid=framevalid,
                    outcome=outcome,
                    events=evs,
                    attrs=iso_attrs,
                    valid=valid,
                    base_h=np.asarray(f["audit_base_h"], dtype=np.float64) if "audit_base_h" in f else None,
                    tilt_deg=np.asarray(f["audit_tilt_deg"], dtype=np.float64) if "audit_tilt_deg" in f else None,
                    joint_limit_excess_physics=np.asarray(f["joint_limit_excess_physics"], dtype=np.float64),
                    root_xy=root_pos[:, :2],
                    root_rot_xyzw=root_rot,
                    command=cmd,
                    dt=0.02,
                )
                iso_vyaw = np.asarray(iso_masks["vyaw"], dtype=bool) & pre_w
                branch = str(branch_status["branch"])
                clean_count = int(branch_status["clean_window_count"])
                if branch not in ("full_pass", "terminated_false", "terminated_true", "both_identical"):
                    raise RuntimeError(f"{hp}: unexpected reconstruction branch {branch!r}")
                for acc in (vyaw_comp_by_t[terrain], b_vyaw):
                    acc["reconstructed_pre_isolation_windows"] += int(pre_w.sum())
                    acc["post_isolation_valid_20t_windows"] += clean_count
                    acc["recomputed_isolated_vyaw_windows"] += int(iso_vyaw.sum())
                    acc[f"branch_{branch}_episodes"] += 1
                    if has_pre_attr:
                        acc["attr_pre_present_episodes"] += 1
                        acc["attr_pre_isolation_windows"] += epoch_pre
                        if int(pre_w.sum()) != epoch_pre:
                            acc["pre_vs_attr_mismatch_episodes"] += 1
                    if has_iso_attr:
                        acc["attr_iso_present_episodes"] += 1
                        acc["attr_isolated_vyaw_windows"] += epoch_iso
                        if int(iso_vyaw.sum()) != epoch_iso:
                            acc["attr_vs_recompute_mismatch_episodes"] += 1
                for t_iso in np.flatnonzero(iso_vyaw):
                    cls = _classify_vyaw_isolated_window(cmd, int(t_iso))
                    vyaw_comp_by_t[terrain][cls] += 1
                    b_vyaw[cls] += 1

            levels_saved_by_t[terrain][t_lvl] += 1
            profiles_saved_by_t[terrain][prof] += 1
            is_zero_lat_ep = bool(np.max(np.abs(cmd[:, 1])) <= VY_ZERO_TOL)
            if is_zero_lat_ep:
                profiles_zero_lat_saved_by_t[terrain] += 1
                ep_max_dy = float(np.max(np.abs(root_pos[:, 1] - root_pos[0, 1])))
                drift_ep_max_abs_y_by_t[terrain].append(ep_max_dy)
                max_abs_vyaw_cmd = float(np.max(np.abs(cmd[:, 2])))
                if max_abs_vyaw_cmd <= VYAW_ZERO_TOL:
                    drift_ep_max_abs_y_straight_by_t[terrain].append(ep_max_dy)
                else:
                    drift_ep_max_abs_y_turn_by_t[terrain].append(ep_max_dy)
            else:
                profiles_active_vy_saved_by_t[terrain] += 1

            step_d = r6e_rec._body_step_deltas(root_pos[:, :2], root_rot)
            anchors = np.flatnonzero(valid)
            anchors = anchors[(anchors >= 9) & (anchors + 20 < T)]
            anchor_set = {int(a) for a in anchors}
            for a in anchors:
                ai = int(a)
                all_valid_any_starts_by_t[terrain].add((hp, ai))
                v0 = _is_deploy_vy0_anchor(cmd, ai, T)
                if v0 != _is_deploy_vy0_inclusive_end(cmd, ai, T):
                    inc_end_diff_count += 1
                if v0:
                    all_valid_vy0_starts_by_t[terrain].add((hp, ai))
                    drift_win_abs_dy_by_t[terrain].append(abs(float(np.sum(step_d[ai : ai + 20, 1]))))

            # Active lateral diagnostic (pure-teacher subsegments vs retained window overlap)
            te = ~se
            ld = lat_by_t[terrain]
            for sgn_key, sgn_mask in (("pos", cmd[:, 1] > ACTIVE_VY_THRESH), ("neg", cmd[:, 1] < -ACTIVE_VY_THRESH)):
                mm = sgn_mask & te
                spans = _contiguous_spans(mm)
                ld[sgn_key]["all_pure_teacher_subsegments"] += len(spans)
                if sgn_key == "pos":
                    b_lat_pos_sub_all += len(spans)
                else:
                    b_lat_neg_sub_all += len(spans)
                for lo, hi in spans:
                    max_ov = 0
                    for a in anchors:
                        ai = int(a)
                        ov = min(ai + 20, hi) - max(ai, lo)
                        if ov > 0:
                            if ov > max_ov:
                                max_ov = ov
                            if ov >= 10:
                                ld[sgn_key]["ge10_frames"]["window_starts"].add((hp, ai))
                                ld[sgn_key]["ge10_frames"]["trajs"].add(hp)
                            elif ov >= 5:
                                ld[sgn_key]["mid_5_to_9_frames"]["window_starts"].add((hp, ai))
                                ld[sgn_key]["mid_5_to_9_frames"]["trajs"].add(hp)
                            else:
                                ld[sgn_key]["edge_1_to_4_frames"]["window_starts"].add((hp, ai))
                                ld[sgn_key]["edge_1_to_4_frames"]["trajs"].add(hp)
                    if max_ov >= 10:
                        ld[sgn_key]["ge10_frames"]["subsegments"] += 1
                        if sgn_key == "pos":
                            b_lat_pos_sub_ge10 += 1
                        else:
                            b_lat_neg_sub_ge10 += 1
                    elif max_ov >= 5:
                        ld[sgn_key]["mid_5_to_9_frames"]["subsegments"] += 1
                    elif max_ov >= 1:
                        ld[sgn_key]["edge_1_to_4_frames"]["subsegments"] += 1

            # Non-scheduled from_student events (both all_saved and deploy_vy0 scopes + Cat A vs Cat B split)
            sc_all = allsaved_by_t[terrain]
            sc_dep = deploy_by_t[terrain]
            ons = onset_by_t[terrain]

            for ev in evs:
                if ev.get("event_kind") != "from_student":
                    continue
                rsn = str(ev.get("reason", ""))
                if ev.get("is_scheduled") or rsn == "scheduled":
                    continue
                t0 = int(ev["step"])
                t1 = min(T, int(ev.get("teacher_seg_end_step", T)))
                phys_rec = ev.get("physically_recovered") is True
                pre_run = _pre_student_run(se, t0)
                v_starts = sorted(int(w) for w in ev.get("valid_recovery_window_starts", []))
                v_set = set(v_starts)
                in_bounds = (9 <= t0) and (t0 + 20 < T)
                clipped_vy0 = bool(np.all(np.abs(cmd[max(0, t0 - 9) : min(T, t0 + 20), 1]) <= VY_ZERO_TOL))
                ev_in_bounds_vy0 = in_bounds and clipped_vy0

                # All-saved event stats
                sc_all["non_sched_events"] += 1
                sc_all["reasons_non_sched"][rsn] += 1
                sc_all["pre_student_runs_all"].append(pre_run)
                if phys_rec:
                    sc_all["phys_recovered_events"] += 1
                    sc_all["reasons_phys_recovered"][rsn] += 1
                    sc_all["pre_student_runs_phys_rec"].append(pre_run)
                    kept_any = [w for w in v_starts if w in anchor_set]
                    kept_f4 = [w for w in kept_any if w >= 4 and bool(se[w - 4 : w].all())]
                    for w in kept_any:
                        sc_all["strict_starts_any"].add((hp, w))
                        sc_all["reasons_strict_starts_any"][rsn] += 1
                    for w in kept_f4:
                        sc_all["strict_starts_full4"].add((hp, w))
                        sc_all["reasons_strict_starts_full4"][rsn] += 1
                    if kept_any:
                        sc_all["passed_filter_events_any"] += 1
                        sc_all["passed_filter_trajs_any"].add(hp)
                        sc_all["reasons_passed_filter_any"][rsn] += 1
                        sc_all["pre_student_runs_passed_filter"].append(pre_run)
                    if kept_f4:
                        sc_all["passed_filter_events_full4"] += 1
                        sc_all["passed_filter_trajs_full4"].add(hp)
                        sc_all["reasons_passed_filter_full4"][rsn] += 1
                    # onset-only starts (not in valid_recovery_window_starts)
                    for tk in range(max(0, t0), t1):
                        if tk in anchor_set and tk not in v_set:
                            sc_all["onset_only_starts_any"].add((hp, tk))
                            if tk >= 4 and bool(se[tk - 4 : tk].all()):
                                sc_all["onset_only_starts_full4"].add((hp, tk))

                # Deploy vy=0 event stats (per-anchor deploy_vy0 for strict starts, in_bounds_vy0 for event counts)
                if ev_in_bounds_vy0:
                    sc_dep["non_sched_events"] += 1
                    sc_dep["reasons_non_sched"][rsn] += 1
                    sc_dep["pre_student_runs_all"].append(pre_run)
                    ons["in_bounds_deploy_vy0_non_sched"] += 1
                    if not phys_rec:
                        ons["unrecovered"] += 1
                        seg_len = int(max(0, t1 - t0))
                        if seg_len > 0:
                            sl = slice(t0, t0 + seg_len)
                            max_tilt_seg = float(np.max(tilt[sl]))
                            min_bh_seg = float(np.min(base_h[sl]))
                            max_abs_vx_cmd = float(np.max(np.abs(cmd[sl, 0])))
                        else:
                            max_tilt_seg = None
                            min_bh_seg = None
                            max_abs_vx_cmd = abs(float(cmd[t0, 0]))
                        unrec_by_t[terrain]["rows"].append({
                            "reason": rsn,
                            "terrain": terrain,
                            "terrain_level": int(t_lvl),
                            "tick": int(t0),
                            "tilt_at_trigger_deg": float(tilt[t0]),
                            "bh_at_trigger": float(base_h[t0]),
                            "max_tilt": max_tilt_seg,
                            "min_bh": min_bh_seg,
                            "seg_len": seg_len,
                            "max_abs_vx_cmd": max_abs_vx_cmd,
                        })
                    else:
                        sc_dep["phys_recovered_events"] += 1
                        sc_dep["reasons_phys_recovered"][rsn] += 1
                        sc_dep["pre_student_runs_phys_rec"].append(pre_run)
                        if pre_run < 4:
                            ons["recovered_pre_student_lt4"] += 1
                        elif not v_starts:
                            ons["recovered_full4_no_valid_starts_anomaly"] += 1
                        elif t0 in v_set:
                            # Category A: immediate strict recovery at takeover tick t0
                            ons["cat_a_onset_immediate_strict_full4"] += 1
                            ons["cat_a_reasons"][rsn] += 1
                            levels_cat_a_by_t[terrain][t_lvl] += 1
                            if t0 in anchor_set:
                                ons["cat_a_in_train_window_valid"] += 1
                                ons["cat_a_onset_keys_in_tv"].add((hp, t0))
                            else:
                                ons["cat_a_not_in_train_window_valid"] += 1
                        else:
                            # Category B: delayed strict recovery (first valid start w > t0)
                            ons["cat_b_onset_delayed_strict_full4"] += 1
                            ons["cat_b_reasons"][rsn] += 1
                            levels_cat_b_by_t[terrain][t_lvl] += 1
                            off = int(v_starts[0] - t0)
                            ons["cat_b_offsets_ticks"].append(off)
                            ons["cat_b_offsets_ticks_by_reason"][rsn].append(off)
                            if t0 in anchor_set:
                                ons["cat_b_in_train_window_valid"] += 1
                                ons["cat_b_onset_keys_in_tv"].add((hp, t0))
                                ons["cat_b_onset_keys_by_reason_in_tv"][rsn].add((hp, t0))
                            else:
                                ons["cat_b_not_in_train_window_valid"] += 1
                            for w in v_starts:
                                if w > t0 and w in anchor_set:
                                    ons["cat_b_subseq_strict_starts_retained_all"].add((hp, w))
                                    if _is_deploy_vy0_anchor(cmd, w, T):
                                        ons["cat_b_subseq_strict_starts_retained_deploy_vy0"].add((hp, w))
                elif (not in_bounds) and clipped_vy0:
                    ons["boundary_truncated_vy0_events"] += 1
                    ons["boundary_truncated_reasons"][rsn] += 1
                    if phys_rec:
                        ons["boundary_truncated_phys_recovered"] += 1

                if phys_rec:
                    dep_kept_any = [w for w in v_starts if w in anchor_set and _is_deploy_vy0_anchor(cmd, w, T)]
                    dep_kept_f4 = [w for w in dep_kept_any if w >= 4 and bool(se[w - 4 : w].all())]
                    for w in dep_kept_any:
                        sc_dep["strict_starts_any"].add((hp, w))
                        sc_dep["reasons_strict_starts_any"][rsn] += 1
                    for w in dep_kept_f4:
                        sc_dep["strict_starts_full4"].add((hp, w))
                        sc_dep["reasons_strict_starts_full4"][rsn] += 1
                    if dep_kept_any:
                        sc_dep["passed_filter_events_any"] += 1
                        sc_dep["passed_filter_trajs_any"].add(hp)
                        sc_dep["reasons_passed_filter_any"][rsn] += 1
                        sc_dep["pre_student_runs_passed_filter"].append(pre_run)
                    if dep_kept_f4:
                        sc_dep["passed_filter_events_full4"] += 1
                        sc_dep["passed_filter_trajs_full4"].add(hp)
                        sc_dep["reasons_passed_filter_full4"][rsn] += 1
                    for tk in range(max(0, t0), t1):
                        if tk in anchor_set and tk not in v_set and _is_deploy_vy0_anchor(cmd, tk, T):
                            sc_dep["onset_only_starts_any"].add((hp, tk))
                            if tk >= 4 and bool(se[tk - 4 : tk].all()):
                                sc_dep["onset_only_starts_full4"].add((hp, tk))

            # Per-batch strict_full4 counts (matching Codex first-3-batch check)
            ev_strict_set = set()
            for ev in evs:
                if ev.get("event_kind") == "from_student" and (not ev.get("is_scheduled")) and str(ev.get("reason", "")) != "scheduled" and ev.get("physically_recovered") is True:
                    for w in ev.get("valid_recovery_window_starts", []):
                        ev_strict_set.add(int(w))
            for a in anchors:
                ai = int(a)
                if ai in ev_strict_set and ai >= 4 and bool(se[ai - 4 : ai].all()):
                    b_strict_f4_all += 1
                    if _is_deploy_vy0_anchor(cmd, ai, T):
                        b_strict_f4_vy0 += 1

        batch_summaries.append({
            "batch": bdir.name,
            "terrain": terrain,
            "seed": int(s.get("seed", -1)),
            "action_delay_ms": s.get("action_delay_ms"),
            "ground_static_dynamic": f"{s.get('ground_static_readback')}/{s.get('ground_dynamic_readback')}",
            "num_envs": int(s.get("num_envs", 0)),
            "survived": int(s.get("survived", 0)),
            "saved_episodes": int(s.get("saved_episodes", 0)),
            "full_pass_qualified": int(s.get("full_pass_qualified", 0)),
            "failed_local_recovery_saved": int(s.get("failed_local_recovery_saved", 0)),
            "total_train_windows": int(s.get("total_train_windows", 0)),
            "strict_full4_all": b_strict_f4_all,
            "strict_full4_deploy_vy0": b_strict_f4_vy0,
            "active_lat_pure_teacher_subsegs_pos": b_lat_pos_sub_all,
            "active_lat_pure_teacher_subsegs_neg": b_lat_neg_sub_all,
            "active_lat_ge10_subsegs_pos": b_lat_pos_sub_ge10,
            "active_lat_ge10_subsegs_neg": b_lat_neg_sub_ge10,
            "isolation_retention_rate": iso_post.get("retention_rate") if iso_post else None,
            "vyaw_isolation_composition": _finalize_vyaw_comp(b_vyaw),
        })

    def _merge_pref(accs: list[dict[str, Any]]) -> dict[str, Any]:
        m = _new_prefilter_acc()
        for a in accs:
            for k in (
                "batches", "simulated_envs", "survived_envs", "saved_episodes",
                "full_pass_qualified", "failed_local_recovery_saved",
                "prefilter_non_scheduled_triggers_total", "prefilter_non_scheduled_phys_recovered_total",
                "postfilter_non_scheduled_triggers_total", "postfilter_non_scheduled_phys_recovered_total",
                "iso_pre_windows", "iso_post_windows", "iso_vy_windows", "iso_vyaw_windows",
            ):
                m[k] += int(a[k])
            for ck in ("skipped_reasons", "local_filter_reasons", "delays_ms", "ground_friction_pairs"):
                m[ck].update(a[ck])
        return {
            "batches": m["batches"],
            "simulated_envs": m["simulated_envs"],
            "survived_envs": m["survived_envs"],
            "saved_episodes": m["saved_episodes"],
            "full_pass_qualified": m["full_pass_qualified"],
            "failed_local_recovery_saved": m["failed_local_recovery_saved"],
            "unsaved_episodes": m["simulated_envs"] - m["saved_episodes"],
            "prefilter_non_scheduled_triggers_total": m["prefilter_non_scheduled_triggers_total"],
            "prefilter_non_scheduled_phys_recovered_total": m["prefilter_non_scheduled_phys_recovered_total"],
            "postfilter_non_scheduled_triggers_total": m["postfilter_non_scheduled_triggers_total"],
            "postfilter_non_scheduled_phys_recovered_total": m["postfilter_non_scheduled_phys_recovered_total"],
            "unsaved_non_scheduled_triggers": m["prefilter_non_scheduled_triggers_total"] - m["postfilter_non_scheduled_triggers_total"],
            "unsaved_non_scheduled_phys_recovered": m["prefilter_non_scheduled_phys_recovered_total"] - m["postfilter_non_scheduled_phys_recovered_total"],
            "skipped_reasons": dict(m["skipped_reasons"]),
            "local_filter_reasons": dict(m["local_filter_reasons"]),
            "teacher_axis_isolation": {
                "pre_isolation_valid_20t_windows": m["iso_pre_windows"],
                "post_isolation_valid_20t_windows": m["iso_post_windows"],
                "isolated_vy_windows": m["iso_vy_windows"],
                "isolated_vyaw_windows": m["iso_vyaw_windows"],
                "retention_rate": round(m["iso_post_windows"] / m["iso_pre_windows"], 4) if m["iso_pre_windows"] > 0 else None,
            },
            "delays_ms": dict(sorted(m["delays_ms"].items())),
            "ground_friction_pairs": dict(sorted(m["ground_friction_pairs"].items())),
        }

    def _merge_scope(accs: list[dict[str, Any]]) -> dict[str, Any]:
        m = _new_scope_acc()
        for a in accs:
            for k in ("non_sched_events", "phys_recovered_events", "passed_filter_events_any", "passed_filter_events_full4"):
                m[k] += int(a[k])
            for k in ("passed_filter_trajs_any", "passed_filter_trajs_full4", "strict_starts_any", "strict_starts_full4", "onset_only_starts_any", "onset_only_starts_full4"):
                m[k].update(a[k])
            for k in ("reasons_non_sched", "reasons_phys_recovered", "reasons_passed_filter_any", "reasons_passed_filter_full4", "reasons_strict_starts_any", "reasons_strict_starts_full4"):
                m[k].update(a[k])
            for k in ("pre_student_runs_all", "pre_student_runs_phys_rec", "pre_student_runs_passed_filter"):
                m[k].extend(a[k])
        return _finalize_scope_acc(m, draw_counts)

    def _merge_onset(accs: list[dict[str, Any]]) -> dict[str, Any]:
        m = _new_onset_split_acc()
        for a in accs:
            for k in (
                "in_bounds_deploy_vy0_non_sched", "unrecovered", "recovered_pre_student_lt4",
                "cat_a_onset_immediate_strict_full4", "cat_a_in_train_window_valid", "cat_a_not_in_train_window_valid",
                "cat_b_onset_delayed_strict_full4", "cat_b_in_train_window_valid", "cat_b_not_in_train_window_valid",
                "recovered_full4_no_valid_starts_anomaly", "boundary_truncated_vy0_events", "boundary_truncated_phys_recovered",
            ):
                m[k] += int(a[k])
            for k in ("cat_a_reasons", "cat_b_reasons", "boundary_truncated_reasons"):
                m[k].update(a[k])
            for k in ("cat_a_onset_keys_in_tv", "cat_b_onset_keys_in_tv", "cat_b_subseq_strict_starts_retained_deploy_vy0", "cat_b_subseq_strict_starts_retained_all"):
                m[k].update(a[k])
            for r, ks in a["cat_b_onset_keys_by_reason_in_tv"].items():
                m["cat_b_onset_keys_by_reason_in_tv"][r].update(ks)
            m["cat_b_offsets_ticks"].extend(a["cat_b_offsets_ticks"])
            for r, vs in a["cat_b_offsets_ticks_by_reason"].items():
                m["cat_b_offsets_ticks_by_reason"][r].extend(vs)
        return _finalize_onset_split_acc(m, draw_counts)

    def _merge_lat(accs: list[dict[str, Any]]) -> dict[str, Any]:
        m = _new_lat_diag_acc()
        for a in accs:
            for sgn in ("pos", "neg"):
                m[sgn]["all_pure_teacher_subsegments"] += int(a[sgn]["all_pure_teacher_subsegments"])
                for bname in ("ge10_frames", "mid_5_to_9_frames", "edge_1_to_4_frames"):
                    m[sgn][bname]["trajs"].update(a[sgn][bname]["trajs"])
                    m[sgn][bname]["subsegments"] += int(a[sgn][bname]["subsegments"])
                    m[sgn][bname]["window_starts"].update(a[sgn][bname]["window_starts"])
        return _finalize_lat_diag_acc(m, draw_counts)

    def _drift_stats(t_keys: list[str]) -> dict[str, Any]:
        dw = [x for t in t_keys for x in drift_win_abs_dy_by_t[t]]
        de = [x for t in t_keys for x in drift_ep_max_abs_y_by_t[t]]
        d_str = [x for t in t_keys for x in drift_ep_max_abs_y_straight_by_t[t]]
        d_turn = [x for t in t_keys for x in drift_ep_max_abs_y_turn_by_t[t]]
        dw_arr = np.asarray(dw, dtype=np.float64) if dw else np.zeros(0)
        de_arr = np.asarray(de, dtype=np.float64) if de else np.zeros(0)
        str_arr = np.asarray(d_str, dtype=np.float64) if d_str else np.zeros(0)
        turn_arr = np.asarray(d_turn, dtype=np.float64) if d_turn else np.zeros(0)

        def _zero_lat_split(vals: list[float], arr: np.ndarray) -> dict[str, Any]:
            return {
                "zero_lat_saved_episodes": int(len(vals)),
                "ep_max_abs_y_minus_y0_m": _quantiles(vals),
                "ep_max_abs_y_le_3p5m_frac": round(float(np.mean(arr <= 3.5)), 4) if len(arr) else None,
            }

        return {
            "valid_deploy_vy0_20t_windows": int(len(dw_arr)),
            "body_dy_20t_abs_m": _quantiles(dw),
            "body_dy_20t_le_0p08m_frac": round(float(np.mean(dw_arr <= 0.08)), 4) if len(dw_arr) else None,
            "body_dy_20t_le_0p15m_frac": round(float(np.mean(dw_arr <= 0.15)), 4) if len(dw_arr) else None,
            "zero_lat_saved_episodes": int(len(de_arr)),
            "ep_max_abs_y_minus_y0_m": _quantiles(de),
            "ep_max_abs_y_le_3p5m_frac": round(float(np.mean(de_arr <= 3.5)), 4) if len(de_arr) else None,
            "zero_lat_episode_split": {
                "split_note": (
                    "Zero-lateral episodes (max|cmd vy| <= 1e-6) are split by max|cmd vyaw| <= 1e-3 "
                    "(zero_lat_straight_only) vs > 1e-3 (zero_lat_with_turn). The with_turn max|y-y0| is "
                    "turn-arc / heading-induced deviation, NOT lateral slip (there is no active vy command)."
                ),
                "vyaw_threshold": VYAW_ZERO_TOL,
                "zero_lat_straight_only": _zero_lat_split(d_str, str_arr),
                "zero_lat_with_turn": _zero_lat_split(d_turn, turn_arr),
            },
        }

    def _merge_vyaw(accs: list[dict[str, Any]]) -> dict[str, Any]:
        m = _new_vyaw_comp_acc()
        for a in accs:
            for k in m:
                m[k] += int(a[k])
        return _finalize_vyaw_comp(m)

    def _merge_unrec(accs: list[dict[str, Any]]) -> dict[str, Any]:
        m = _new_unrec_acc()
        for a in accs:
            m["rows"].extend(a["rows"])
        return _finalize_unrec(m)

    terrains_present = [t for t in TERRAIN_ORDER if t in pref_by_t] + [t for t in sorted(pref_by_t) if t not in TERRAIN_ORDER]
    per_terrain = {}
    for t in terrains_present:
        fmu = foot_mu_by_t[t]
        per_terrain[t] = {
            "prefilter_and_unsaved": _merge_pref([pref_by_t[t]]),
            "deploy_vy0": _merge_scope([deploy_by_t[t]]),
            "all_saved": _merge_scope([allsaved_by_t[t]]),
            "onset_immediate_vs_delayed_vy0": _merge_onset([onset_by_t[t]]),
            "deploy_vy0_recovery_rate_contract": DEPLOY_VY0_RECOVERY_RATE_CONTRACT,
            "unrecovered_deploy_vy0_diagnostics": _merge_unrec([unrec_by_t[t]]),
            "vyaw_isolation_composition": _merge_vyaw([vyaw_comp_by_t[t]]),
            "pair_aux_window_sampling_exposure": _summarize_pair_aux(
                aux_draw_counts, hp_to_terrain, all_valid_any_starts_by_t, all_valid_vy0_starts_by_t, t
            ),
            "lateral_drift_stability": _drift_stats([t]),
            "active_lateral_diagnostic_only": _finalize_lat_diag_acc(lat_by_t[t], draw_counts),
            "dynamics_coverage": {
                "foot_mu_min": round(min(fmu), 4) if fmu else None,
                "foot_mu_max": round(max(fmu), 4) if fmu else None,
                "levels_saved": dict(sorted(levels_saved_by_t[t].items())),
                "levels_cat_a_vy0": dict(sorted(levels_cat_a_by_t[t].items())),
                "levels_cat_b_vy0": dict(sorted(levels_cat_b_by_t[t].items())),
                "zero_lat_saved_episodes": int(profiles_zero_lat_saved_by_t[t]),
                "active_vy_saved_episodes": int(profiles_active_vy_saved_by_t[t]),
                "cmd_profiles_saved": dict(sorted(profiles_saved_by_t[t].items())),
            },
            "all_valid_deploy_vy0_exposure": _summarize_exposure(all_valid_vy0_starts_by_t[t], draw_counts) if draw_counts is not None else None,
        }

    global_valid_vy0 = set().union(*all_valid_vy0_starts_by_t.values()) if all_valid_vy0_starts_by_t else set()
    return {
        "label": batch_label,
        "completed_batches_count": len(batch_dirs),
        "terrains_present": terrains_present,
        "t_plus_20_inclusive_diff_count": int(inc_end_diff_count),
        "unsaved_denominator_limitation": (
            "Unsaved episodes do not write HDF5 files to disk. Therefore per-event deploy_vy0 filtering, "
            "pre-takeover continuous student execution duration, Category A/B onset classification, and "
            "lateral-drift stability are exact over saved HDF5s only; unsaved episodes are accounted via "
            "batch-level summary.json aggregates (prefilter_audit - postfilter_audit, skipped_reasons, and "
            "local_filter_reasons)."
        ),
        "global": {
            "prefilter_and_unsaved": _merge_pref([pref_by_t[t] for t in terrains_present]),
            "deploy_vy0": _merge_scope([deploy_by_t[t] for t in terrains_present]),
            "deploy_vy0_recovery_rate_contract": DEPLOY_VY0_RECOVERY_RATE_CONTRACT,
            "all_saved": _merge_scope([allsaved_by_t[t] for t in terrains_present]),
            "onset_immediate_vs_delayed_vy0": _merge_onset([onset_by_t[t] for t in terrains_present]),
            "unrecovered_deploy_vy0_diagnostics": _merge_unrec([unrec_by_t[t] for t in terrains_present]),
            "vyaw_isolation_composition": _merge_vyaw([vyaw_comp_by_t[t] for t in terrains_present]),
            "pair_aux_window_sampling_exposure": _summarize_pair_aux(
                aux_draw_counts, hp_to_terrain, all_valid_any_starts_by_t, all_valid_vy0_starts_by_t, None
            ),
            "lateral_drift_stability": _drift_stats(terrains_present),
            "active_lateral_diagnostic_only": _merge_lat([lat_by_t[t] for t in terrains_present]),
            "all_valid_deploy_vy0_exposure": _summarize_exposure(global_valid_vy0, draw_counts) if draw_counts is not None else None,
        },
        "per_terrain": per_terrain,
        "batches": batch_summaries,
    }


def _render_md(report: dict[str, Any]) -> str:
    res = report["primary"]
    g = res["global"]
    gp = g["prefilter_and_unsaved"]
    gd = g["deploy_vy0"]
    ga = g["all_saved"]
    go = g["onset_immediate_vs_delayed_vy0"]
    gl = g["active_lateral_diagnostic_only"]
    lines = [
        "# R6E-Fix Deployment-Scope CPU Audit Report",
        "",
        f"- **Batches root**: `{report['batches_root']}`",
        f"- **Completed batches**: `{res['completed_batches_count']}` (in-progress skipped: `{report['in_progress_skipped_dirs']}`)",
        f"- **Primary scope**: `deploy_vy0` (history 10 frames `[t-9..t]` + target 20 frames `[t..t+19]` all `|vy| <= 1e-6`, aligned with `MultiSkillPointMapDataset._load_single`)",
        f"- **`[t-9:t+20]` vs `[t-9:t+21]` diff anchors**: `{res['t_plus_20_inclusive_diff_count']}`",
        f"- **Window alignment**: main window `t-9:t+20` (history `h_sl=slice(anchor-9, anchor+1)` L306, target `a_sl=slice(anchor, anchor+20)` L307, end state `t+20` from `future_target_from_h5` L100/L320: `start,stop=anchor+1,anchor+21`).",
        f"- **Active lateral (`|vy|>0.05`)**: DIAGNOSTIC ONLY, NOT a deployment acceptance gate.",
        "",
        "> **Unsaved denominator limitation**: " + res["unsaved_denominator_limitation"],
        "",
        "> **Recovery-rate denominator contract**: " + DEPLOY_VY0_RECOVERY_RATE_CONTRACT,
        "",
        "## 1. Global Summary",
        "",
        f"- Simulated envs: `{gp['simulated_envs']}` | Survived: `{gp['survived_envs']}` | Saved: `{gp['saved_episodes']}` (`full_pass={gp['full_pass_qualified']}`, `local_rec={gp['failed_local_recovery_saved']}`) | Unsaved: `{gp['unsaved_episodes']}`",
        f"- Prefilter non-scheduled triggers/phys_rec: `{gp['prefilter_non_scheduled_triggers_total']} / {gp['prefilter_non_scheduled_phys_recovered_total']}` | Postfilter: `{gp['postfilter_non_scheduled_triggers_total']} / {gp['postfilter_non_scheduled_phys_recovered_total']}` | Unsaved delta: `{gp['unsaved_non_scheduled_triggers']} / {gp['unsaved_non_scheduled_phys_recovered']}`",
        f"- Axis isolation windows: `{gp['teacher_axis_isolation']['pre_isolation_valid_20t_windows']} -> {gp['teacher_axis_isolation']['post_isolation_valid_20t_windows']}` (retention `{gp['teacher_axis_isolation']['retention_rate']}`, `vy_iso={gp['teacher_axis_isolation']['isolated_vy_windows']}`, `vyaw_iso={gp['teacher_axis_isolation']['isolated_vyaw_windows']}`)",
        f"- Saved H5 `deploy_vy0`: non-sched=`{gd['non_sched_events']}`, phys_rec=`{gd['phys_recovered_events']}` (`{gd['teacher_recover_rate']}`), passed_filter_events=`{gd['passed_filter_events_any']}` (`full4={gd['passed_filter_events_full4']}`), strict_unique_starts=`{gd['strict_unique_starts_any']}` (`full4={gd['strict_unique_starts_full4']}`), onset_only_full4=`{gd['onset_only_unique_starts_full4']}`",
        f"- Saved H5 `all_saved`: non-sched=`{ga['non_sched_events']}`, phys_rec=`{ga['phys_recovered_events']}`, strict_unique_starts=`{ga['strict_unique_starts_any']}` (`full4={ga['strict_unique_starts_full4']}`)",
        "",
        "## 2. Category A vs Category B Onset Breakdown (`in_bounds deploy_vy0` takeovers)",
        "",
        f"- Total in-bounds `deploy_vy0` non-scheduled: `{go['in_bounds_deploy_vy0_non_sched']}` (boundary truncated separately: `{go['boundary_truncated_vy0_events']}`, phys_rec `{go['boundary_truncated_phys_recovered']}`)",
        f"- Unrecovered: `{go['unrecovered']}` | Recovered pre-student `<4`: `{go['recovered_pre_student_lt4']}`",
        f"- **Category A** (onset immediate strict `full4`, `t in valid_recovery_window_starts`): **`{go['cat_a_onset_immediate_strict_full4']}`** (`in_tv={go['cat_a_in_train_window_valid']}`, `not_in_tv={go['cat_a_not_in_train_window_valid']}`, reasons `{go['cat_a_reasons']}`)",
        f"- **Category B** (onset delayed strict `full4`, `t not in valid_recovery_window_starts`): **`{go['cat_b_onset_delayed_strict_full4']}`** (`in_tv={go['cat_b_in_train_window_valid']}`, `not_in_tv={go['cat_b_not_in_train_window_valid']}`, reasons `{go['cat_b_reasons']}`)",
        f"- Category B recovery offset (ticks): `{go['cat_b_recovery_offset_ticks']}`",
        f"- Category B subsequent strict starts retained: `deploy_vy0={go['cat_b_subseq_strict_starts_retained_deploy_vy0_count']}`, `all={go['cat_b_subseq_strict_starts_retained_all_count']}`",
        "",
        "## 3. Per-Terrain Deployment Table",
        "",
        "| Terrain | Sim/Surv/Saved/Unsaved | `vy0` NonSched/Rec | `vy0` Strict Any/F4 | Cat A / Cat B (`in_tv`) | All Strict F4 | `dy20` p90 / max (m) | `ep max|y|` p90 (m) |",
        "| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for t in res["terrains_present"]:
        pt = res["per_terrain"][t]
        pf = pt["prefilter_and_unsaved"]
        dp = pt["deploy_vy0"]
        al = pt["all_saved"]
        os_t = pt["onset_immediate_vs_delayed_vy0"]
        dr = pt["lateral_drift_stability"]
        lines.append(
            f"| `{t}` | {pf['simulated_envs']}/{pf['survived_envs']}/{pf['saved_episodes']}/{pf['unsaved_episodes']} "
            f"| {dp['non_sched_events']}/{dp['phys_recovered_events']} "
            f"| {dp['strict_unique_starts_any']}/{dp['strict_unique_starts_full4']} "
            f"| {os_t['cat_a_onset_immediate_strict_full4']} / {os_t['cat_b_onset_delayed_strict_full4']} ({os_t['cat_b_in_train_window_valid']}) "
            f"| {al['strict_unique_starts_full4']} "
            f"| {dr['body_dy_20t_abs_m']['p90']} / {dr['body_dy_20t_abs_m']['max']} "
            f"| {dr['ep_max_abs_y_minus_y0_m']['p90']} |"
        )

    gu = g["unrecovered_deploy_vy0_diagnostics"]
    gv = g["vyaw_isolation_composition"]
    gd_split = g["lateral_drift_stability"]["zero_lat_episode_split"]
    lines.extend([
        "",
        "## 3b. Unrecovered deploy_vy0 Diagnostics (by trigger reason)",
        "",
        f"- {gu['denominator_note']}",
        f"- Total unrecovered: `{gu['total_unrecovered']}` | primary causes: `{gu['primary_cause_counts']}`",
        f"- Non-exclusive flags: `{gu['cause_flag_counts_nonexclusive']}`",
        f"- Feature quantiles: `{gu['feature_quantiles']}`",
        f"- `hard_tilt` timing verification: `{gu['trigger_timing_verification']['hard_tilt']}`",
        f"- `low_progress_vx` timing verification: `{gu['trigger_timing_verification']['risk_warning_low_progress_vx']}`",
        "",
        "| Terrain | Unrec | Primary causes | by reason (count, tilt@t p50, max_tilt p50, seg_len p50) |",
        "| --- | ---: | --- | --- |",
    ])
    for t in res["terrains_present"]:
        ut = res["per_terrain"][t]["unrecovered_deploy_vy0_diagnostics"]
        br = "; ".join(
            f"{rsn}:{v['count']} (tilt {v['tilt_at_trigger_deg']['median']}, max_tilt {v['max_tilt_seg_deg']['median']}, seg {v['seg_len_ticks']['median']})"
            for rsn, v in ut["by_trigger_reason"].items()
        )
        lines.append(f"| `{t}` | {ut['total_unrecovered']} | `{ut['primary_cause_counts']}` | {br} |")

    lines.extend([
        "",
        "## 3c. Zero-Lateral Drift Split (straight vs with-turn; turn deviation is NOT lateral slip)",
        "",
        f"- {gd_split['split_note']}",
        f"- **straight_only** (`max|vyaw| <= 1e-3`): `{gd_split['zero_lat_straight_only']}`",
        f"- **with_turn** (`max|vyaw| > 1e-3`): `{gd_split['zero_lat_with_turn']}`",
        "",
        "## 3d. vyaw Isolation Composition (reconstructed pre-isolation windows)",
        "",
        f"- Definition: {gv['definition']}",
        f"- Caveat: {gv['causal_caveat']}",
        f"- Global: pre=`{gv['reconstructed_pre_isolation_windows']}` -> post=`{gv['post_isolation_valid_20t_windows']}`, isolated=`{gv['isolated_vyaw_windows']}` (pure_turn=`{gv['full_window_pure_turn']}`, fwd_no_vy=`{gv['mixed_with_fwd_no_vy']}`, contains_vy=`{gv['contains_vy_hist_or_cmd']}`), attr_iso=`{gv['attr_isolated_vyaw_windows']}` (attr present in `{gv['attr_iso_present_episodes']}` eps), mismatched episodes pre=`{gv['pre_vs_attr_mismatch_episodes']}` iso=`{gv['attr_vs_recompute_mismatch_episodes']}` (attr absent eps skipped), branches=`{gv['branch_episode_counts']}`",
        "",
        "| Terrain | Isolated vyaw | full_window_pure_turn | mixed_with_fwd_no_vy | contains_vy_hist_or_cmd |",
        "| --- | ---: | ---: | ---: | ---: |",
    ])
    for t in res["terrains_present"]:
        vt = res["per_terrain"][t]["vyaw_isolation_composition"]
        lines.append(
            f"| `{t}` | {vt['isolated_vyaw_windows']} | {vt['full_window_pure_turn']} | {vt['mixed_with_fwd_no_vy']} | {vt['contains_vy_hist_or_cmd']} |"
        )

    if report.get("sampling_plan_meta"):
        lines.extend([
            "",
            "## 4. C/D Primary Sampling Exposure (Exact 4-Array Plan)",
            "",
            f"- Plan: `{report['sampling_plan_meta']['sampling_plan']}` (`draws={report['sampling_plan_meta']['total_primary_draws']}`, `uniq_hit={report['sampling_plan_meta']['unique_ep_tick_hit']}`, `by_src={report['sampling_plan_meta']['draws_by_source_bucket']}`)",
            f"- `want_pair == True` primary draws: `{report['sampling_plan_meta']['want_pair_true_draws']}`; their **auxiliary paired windows (`anchor_tick+1`, `[t-8:t+21]`)** are counted separately in section 4b and are NEVER mixed into main sampling counts.",
            f"- **Cat A onset (`in_tv`, strict)**: `{go.get('sampling_exposure_cat_a_onset_in_tv')}`",
            f"- **Cat B onset (`in_tv`, onset-only)**: `{go.get('sampling_exposure_cat_b_onset_in_tv')}`",
            f"- **Cat B onset by reason**: `{go.get('sampling_exposure_cat_b_onset_in_tv_by_reason')}`",
            f"- **Cat B subsequent strict (`deploy_vy0`)**: `{go.get('sampling_exposure_cat_b_subseq_strict_deploy_vy0')}`",
            "",
            "| Terrain | `vy0` Strict F4 (pool/draws/hit/zero/maxRep) | `vy0` Strict Any (pool/draws/hit/zero/maxRep) | Cat A Onset (pool/draws/hit/zero) | Cat B Onset `in_tv` (pool/draws/hit/zero) |",
            "| --- | --- | --- | --- | --- |",
        ])
        for t in res["terrains_present"]:
            pt = res["per_terrain"][t]
            sf4 = pt["deploy_vy0"]["sampling_exposure_strict_full4"]
            sa = pt["deploy_vy0"]["sampling_exposure_strict_any"]
            ca = pt["onset_immediate_vs_delayed_vy0"].get("sampling_exposure_cat_a_onset_in_tv", {})
            cb = pt["onset_immediate_vs_delayed_vy0"].get("sampling_exposure_cat_b_onset_in_tv", {})
            lines.append(
                f"| `{t}` | {sf4['pool_unique_starts']}/{sf4['primary_draws_total']}/{sf4['unique_starts_hit']}/{sf4['zero_exposure_starts']}/{sf4['max_repeats']} "
                f"| {sa['pool_unique_starts']}/{sa['primary_draws_total']}/{sa['unique_starts_hit']}/{sa['zero_exposure_starts']}/{sa['max_repeats']} "
                f"| {ca.get('pool_unique_starts',0)}/{ca.get('primary_draws_total',0)}/{ca.get('unique_starts_hit',0)}/{ca.get('zero_exposure_starts',0)} "
                f"| {cb.get('pool_unique_starts',0)}/{cb.get('primary_draws_total',0)}/{cb.get('unique_starts_hit',0)}/{cb.get('zero_exposure_starts',0)} |"
            )
        gaux = g.get("pair_aux_window_sampling_exposure")
        if gaux:
            lines.extend([
                "",
                "## 4b. Paired Auxiliary Window Exposure (SEPARATE from primary counts)",
                "",
                f"- Scope: `{gaux['scope_note']}`",
                f"- Window: `{gaux['window']}` | total aux draws: `{gaux['aux_draws_total']}`, unique aux starts: `{gaux['unique_aux_starts']}`, outside audited batches: `{gaux['aux_draws_outside_audited_batches']}`",
                f"- Within audited batches: aux draws `{gaux['aux_draws_within_audited_batches']}` / unique `{gaux['unique_aux_starts_within_audited']}`; in valid window pool `{gaux['aux_starts_in_valid_window_pool']}` starts (`{gaux['aux_draws_in_valid_window_pool']}` draws); **deploy_vy0 retained** `{gaux['aux_starts_with_deploy_vy0_retained']}` starts (`{gaux['aux_draws_deploy_vy0_retained']}` draws)",
                f"- **deploy_vy0 retention**: unique `{gaux['deploy_vy0_retention_frac_unique_within']}`, draws `{gaux['deploy_vy0_retention_frac_draws_within']}` (denominator = aux starts/draws inside audited batches only)",
                "",
                "| Terrain | Aux draws | Unique aux | Within audited (starts) | In valid pool | deploy_vy0 retained | Retention (unique) |",
                "| --- | ---: | ---: | ---: | ---: | ---: | ---: |",
            ])
            for t in res["terrains_present"]:
                ax = res["per_terrain"][t].get("pair_aux_window_sampling_exposure")
                if not ax:
                    continue
                lines.append(
                    f"| `{t}` | {ax['aux_draws_total']} | {ax['unique_aux_starts']} | {ax['unique_aux_starts_within_audited']} "
                    f"| {ax['aux_starts_in_valid_window_pool']} | {ax['aux_starts_with_deploy_vy0_retained']} | {ax['deploy_vy0_retention_frac_unique_within']} |"
                )
        sam_meta = report.get("sampling_audit_meta")
        if sam_meta:
            lines.extend([
                "",
                "## 4c. Repeat Caps (Dedicated vs Global) & Sampling Audit",
                "",
                f"- Sampling audit: `{sam_meta['sampling_audit_path']}` (json key `{sam_meta['json_key_for_capped_buckets']}`) -> **`audit_max_repeat_capped_buckets` = `{sam_meta['audit_max_repeat_capped_buckets']}`**, `audit_max_repeat_global` = `{sam_meta['audit_max_repeat_global']}`",
                f"- Caps: `dedicated_bucket_cap={sam_meta['dedicated_bucket_cap']}` (`{sam_meta['dedicated_bucket_cap_source']}`), `general_global_cap={sam_meta['general_global_cap']}` (`{sam_meta['general_global_cap_source']}`); checks: dedicated_ok=`{sam_meta['dedicated_bucket_cap_ok']}`, global_ok=`{sam_meta['global_repeat_cap_ok']}`",
                f"- Note: {sam_meta['old_4241_note']}",
                f"- `starts_with_global_repeats_gt_12 == 0` assertion: `{report.get('global_repeat_cap_check')}`",
            ])

    lines.extend([
        "",
        "## 5. Active Lateral Diagnostic ONLY (NOT Acceptance)",
        "",
        f"- `pos` (`vy > 0.05`): all pure-teacher subsegs=`{gl['pos']['all_pure_teacher_subsegments_in_saved_h5']}`, `>=10f`=`{gl['pos']['ge10_frames']['distinct_subsegments']}` subsegs / `{gl['pos']['ge10_frames']['unique_window_starts']}` starts, `5..9f`=`{gl['pos']['mid_5_to_9_frames']['distinct_subsegments']}`, `edge 1..4f`=`{gl['pos']['edge_1_to_4_frames']['distinct_subsegments']}`",
        f"- `neg` (`vy < -0.05`): all pure-teacher subsegs=`{gl['neg']['all_pure_teacher_subsegments_in_saved_h5']}`, `>=10f`=`{gl['neg']['ge10_frames']['distinct_subsegments']}` subsegs / `{gl['neg']['ge10_frames']['unique_window_starts']}` starts, `5..9f`=`{gl['neg']['mid_5_to_9_frames']['distinct_subsegments']}`, `edge 1..4f`=`{gl['neg']['edge_1_to_4_frames']['distinct_subsegments']}`",
    ])
    if report.get("deployment_vy0_gate_and_sampling_proposal"):
        lines.extend([
            "",
            "## 5b. Non-Blocking Deployment vy=0 Gate & Sampling Proposal (No Online Gate Relaxed)",
            "",
            "```json",
            json.dumps(report["deployment_vy0_gate_and_sampling_proposal"], indent=2),
            "```",
        ])
    if report.get("claim_caveats"):
        lines.extend([
            "",
            "## 5c. Claim Caveats (Pending Validation)",
            "",
            "```json",
            json.dumps(report["claim_caveats"], indent=2),
            "```",
        ])
    if report.get("codex_baseline_checks"):
        lines.extend(["", "## 6. Codex Baseline Verification", "", "```json", json.dumps(report["codex_baseline_checks"], indent=2), "```"])
    return "\n".join(lines) + "\n"


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--batches-root", type=Path, default=Path("/data/g1_stairs_work/r6_allterrain_20261219/r6e_fix/datasets"))
    ap.add_argument("--output-dir", type=Path, required=True)
    ap.add_argument("--sampling-plan", type=Path, default=None)
    ap.add_argument("--sources-map", type=Path, default=None)
    ap.add_argument("--sampling-audit", type=Path, default=None,
                    help="sampling_audit.json path; defaults to <sampling-plan dir>/sampling_audit.json")
    ap.add_argument("--verify-codex-baselines", action="store_true")
    args = ap.parse_args()

    if (args.sampling_plan is None) != (args.sources_map is None):
        raise ValueError("Provide both --sampling-plan and --sources-map, or neither.")
    draw_counts = None
    aux_draw_counts = None
    plan_meta = None
    if args.sampling_plan is not None and args.sources_map is not None:
        draw_counts, aux_draw_counts, plan_meta = _load_primary_draw_counts(args.sampling_plan, args.sources_map)
    sampling_audit_meta = _load_sampling_audit(args.sampling_plan, args.sampling_audit)

    all_subdirs = sorted(p for p in args.batches_root.iterdir() if p.is_dir())
    completed_dirs = [p for p in all_subdirs if (p / "summary.json").is_file()]
    in_progress_dirs = [p.name for p in all_subdirs if not (p / "summary.json").is_file()]
    if not completed_dirs:
        raise FileNotFoundError(f"No completed batches with summary.json under {args.batches_root}")

    primary = analyze_batches(
        completed_dirs, draw_counts=draw_counts, aux_draw_counts=aux_draw_counts, batch_label=args.batches_root.name
    )

    combined_old_and_new = None
    if draw_counts is not None:
        old_r6e_root = Path("/data/g1_stairs_work/r6_allterrain_20261219/r6e/datasets")
        if old_r6e_root.is_dir() and args.batches_root.resolve() != old_r6e_root.resolve():
            old_dirs = sorted(p for p in old_r6e_root.iterdir() if p.is_dir() and (p / "summary.json").is_file())
            if old_dirs:
                combined_old_and_new = analyze_batches(
                    old_dirs + completed_dirs,
                    draw_counts=draw_counts,
                    aux_draw_counts=aux_draw_counts,
                    batch_label="combined_r6e_plus_r6e_fix",
                )

    codex_checks = None
    if args.verify_codex_baselines:
        by_name = {b["batch"]: b for b in primary["batches"]}
        f3_dirs = [args.batches_root / n for n in FIRST3_BATCHES if (args.batches_root / n / "summary.json").is_file()]
        f8_dirs = [args.batches_root / n for n in FIRST8_BATCHES if (args.batches_root / n / "summary.json").is_file()]
        assert len(f3_dirs) == 3, f"Expected all 3 Codex first-3 batches, found {[d.name for d in f3_dirs]}"
        assert len(f8_dirs) == 8, f"Expected all 8 Codex first-8 batches, found {[d.name for d in f8_dirs]}"
        f3_rows = [by_name[n] for n in FIRST3_BATCHES]
        f3_sf4_all = sum(r["strict_full4_all"] for r in f3_rows)
        f3_sf4_vy0 = sum(r["strict_full4_deploy_vy0"] for r in f3_rows)
        assert f3_sf4_all == 27, f"First-3 strict_full4_all={f3_sf4_all} != 27"
        assert f3_sf4_vy0 == 2, f"First-3 strict_full4_deploy_vy0={f3_sf4_vy0} != 2"
        assert by_name["slopes_r6efix_a_d5_s61229107"]["strict_full4_deploy_vy0"] == 0, "slopes_a strict_full4_deploy_vy0 != 0"
        expected_f3_lat = {
            "flat_r6efix_a_d4_s61229101": (22, 25, 4, 8),
            "flat_r6efix_b_d6_s61229102": (19, 14, 4, 4),
            "slopes_r6efix_a_d5_s61229107": (21, 28, 6, 15),
        }
        for bn, (pa, na, pg, ng) in expected_f3_lat.items():
            r = by_name[bn]
            got = (
                r["active_lat_pure_teacher_subsegs_pos"],
                r["active_lat_pure_teacher_subsegs_neg"],
                r["active_lat_ge10_subsegs_pos"],
                r["active_lat_ge10_subsegs_neg"],
            )
            assert got == (pa, na, pg, ng), f"{bn} active_lat mismatch: got {got}, expected {(pa, na, pg, ng)}"

        f8_res = analyze_batches(f8_dirs, draw_counts=None, batch_label="first8_codex_check")
        f8_on = f8_res["global"]["onset_immediate_vs_delayed_vy0"]
        assert f8_on["in_bounds_deploy_vy0_non_sched"] == 100, f"f8 in_bounds_non_sched={f8_on['in_bounds_deploy_vy0_non_sched']} != 100"
        assert f8_on["physically_recovered_total"] == 56, f"f8 phys_rec={f8_on['physically_recovered_total']} != 56"
        assert f8_on["recovered_pre_student_lt4"] == 2, f"f8 lt4={f8_on['recovered_pre_student_lt4']} != 2"
        assert f8_on["cat_a_onset_immediate_strict_full4"] == 21, f"f8 cat_a={f8_on['cat_a_onset_immediate_strict_full4']} != 21"
        assert f8_on["cat_b_onset_delayed_strict_full4"] == 33, f"f8 cat_b={f8_on['cat_b_onset_delayed_strict_full4']} != 33"
        assert f8_on["cat_b_reasons"].get("hard_tilt", 0) == 27, f"f8 cat_b hard_tilt={f8_on['cat_b_reasons']}"
        assert f8_on["cat_b_in_train_window_valid"] == 31, f"f8 cat_b_in_tv={f8_on['cat_b_in_train_window_valid']} != 31"
        def _f8_gap_vyaw_slice() -> dict[str, Any]:
            """Slice first-8 batches, gap terrain only; stays valid when 9..14 batches exist."""
            agg = Counter()
            gap_names = [bn for bn in FIRST8_BATCHES if by_name[bn]["terrain"] == "gap"]
            for bn in gap_names:
                v = by_name[bn]["vyaw_isolation_composition"]
                for k in ("full_window_pure_turn", "mixed_with_fwd_no_vy", "contains_vy_hist_or_cmd"):
                    agg[k] += int(v[k])
            total = int(sum(agg.values()))
            return {
                "isolated_vyaw_windows": total,
                "full_window_pure_turn": int(agg["full_window_pure_turn"]),
                "mixed_with_fwd_no_vy": int(agg["mixed_with_fwd_no_vy"]),
                "contains_vy_hist_or_cmd": int(agg["contains_vy_hist_or_cmd"]),
                "gap_batches": gap_names,
                "scope": "FIRST8_BATCHES slice, terrain=='gap' only (gap_a + gap_b); independent of batches 9..14",
            }

        gap_vyaw = _f8_gap_vyaw_slice()
        assert gap_vyaw["isolated_vyaw_windows"] == 857, f"first8 gap vyaw isolated={gap_vyaw['isolated_vyaw_windows']} != 857"
        assert gap_vyaw["full_window_pure_turn"] == 168, f"first8 gap pure_turn={gap_vyaw['full_window_pure_turn']} != 168"
        assert gap_vyaw["mixed_with_fwd_no_vy"] == 324, f"first8 gap mixed_fwd={gap_vyaw['mixed_with_fwd_no_vy']} != 324"
        assert gap_vyaw["contains_vy_hist_or_cmd"] == 365, f"first8 gap contains_vy={gap_vyaw['contains_vy_hist_or_cmd']} != 365"

        # Strict reconstruction consistency: whenever H5 attrs exist, mismatches must be zero.
        attr_consistency: dict[str, Any] = {}
        for b_row in primary["batches"]:
            bctx = b_row["vyaw_isolation_composition"]
            if int(bctx["attr_pre_present_episodes"]) > 0:
                assert int(bctx["pre_vs_attr_mismatch_episodes"]) == 0, (
                    f"{b_row['batch']} pre_vs_attr_mismatch_episodes={bctx['pre_vs_attr_mismatch_episodes']} != 0"
                )
                assert int(bctx["attr_vs_recompute_mismatch_episodes"]) == 0, (
                    f"{b_row['batch']} attr_vs_recompute_mismatch_episodes={bctx['attr_vs_recompute_mismatch_episodes']} != 0"
                )
                attr_consistency[b_row["batch"]] = {
                    "attr_pre_present_episodes": int(bctx["attr_pre_present_episodes"]),
                    "pre_vs_attr_mismatch_episodes": int(bctx["pre_vs_attr_mismatch_episodes"]),
                    "attr_vs_recompute_mismatch_episodes": int(bctx["attr_vs_recompute_mismatch_episodes"]),
                    "reconstruction_branch_counts": bctx["branch_episode_counts"],
                }
        for t in primary["terrains_present"]:
            tctx = primary["per_terrain"][t]["vyaw_isolation_composition"]
            if int(tctx["attr_pre_present_episodes"]) > 0:
                assert int(tctx["pre_vs_attr_mismatch_episodes"]) == 0, f"{t} pre mismatch {tctx['pre_vs_attr_mismatch_episodes']}"
                assert int(tctx["attr_vs_recompute_mismatch_episodes"]) == 0, f"{t} iso mismatch {tctx['attr_vs_recompute_mismatch_episodes']}"
        gctx = primary["global"]["vyaw_isolation_composition"]
        if int(gctx["attr_pre_present_episodes"]) > 0:
            assert int(gctx["pre_vs_attr_mismatch_episodes"]) == 0, "global pre mismatch != 0"
            assert int(gctx["attr_vs_recompute_mismatch_episodes"]) == 0, "global iso mismatch != 0"

        first12_checks: dict[str, Any] | None = None
        if all(n in by_name for n in FIRST12_BATCHES):
            f12_rows = [by_name[n] for n in FIRST12_BATCHES]

            def _sum12(key: str) -> int:
                return int(sum(int(r["vyaw_isolation_composition"][key]) for r in f12_rows))

            f12 = {
                "scope": "FIRST12_BATCHES slice (flat/slopes/low_platforms/gap/stairs_up/stairs_down a/b); "
                         "independent of batches 13..14",
                "batch_count": len(f12_rows),
                "reconstructed_pre_isolation_windows": _sum12("reconstructed_pre_isolation_windows"),
                "post_isolation_valid_20t_windows": _sum12("post_isolation_valid_20t_windows"),
                "isolated_vyaw_windows": _sum12("isolated_vyaw_windows"),
                "pre_vs_attr_mismatch_episodes": _sum12("pre_vs_attr_mismatch_episodes"),
                "attr_vs_recompute_mismatch_episodes": _sum12("attr_vs_recompute_mismatch_episodes"),
                "attr_pre_present_episodes": _sum12("attr_pre_present_episodes"),
                "branch_episode_counts": {
                    k: int(sum(int(r["vyaw_isolation_composition"]["branch_episode_counts"][k]) for r in f12_rows))
                    for k in ("full_pass", "terminated_false", "terminated_true", "both_identical")
                },
            }
            assert f12["reconstructed_pre_isolation_windows"] == 28495, (
                f"FIRST12 reconstructed pre={f12['reconstructed_pre_isolation_windows']} != 28495"
            )
            assert f12["post_isolation_valid_20t_windows"] == 21376, (
                f"FIRST12 post={f12['post_isolation_valid_20t_windows']} != 21376"
            )
            assert f12["isolated_vyaw_windows"] == 1718, f"FIRST12 vyaw={f12['isolated_vyaw_windows']} != 1718"
            assert f12["pre_vs_attr_mismatch_episodes"] == 0, f"FIRST12 pre mismatch={f12['pre_vs_attr_mismatch_episodes']}"
            assert f12["attr_vs_recompute_mismatch_episodes"] == 0, (
                f"FIRST12 iso mismatch={f12['attr_vs_recompute_mismatch_episodes']}"
            )
            spot_checks = {}
            for batch_name, ep_name, exp_pre, ticks in FIRST12_SPOT_CHECKS:
                diag = check_pre_isolation_spot_episode(args.batches_root / batch_name / ep_name, exp_pre, ticks)
                assert diag["pre_window_count"] == exp_pre, (
                    f"{batch_name}/{ep_name} pre_window_count={diag['pre_window_count']} != {exp_pre}"
                )
                assert diag["all_required_ticks_present"], (
                    f"{batch_name}/{ep_name} missing ticks {diag['required_ticks_missing']} (pre={diag['pre_window_count']})"
                )
                spot_checks[f"{batch_name}/{ep_name}"] = diag
            first12_checks = {"status": "FIRST12_STRICT_BASELINES_MATCHED", "slice": f12, "spot_episode_checks": spot_checks}
        else:
            first12_checks = {
                "status": "SKIPPED_FIRST12_NOT_ALL_PRESENT",
                "missing_batches": [n for n in FIRST12_BATCHES if n not in by_name],
            }

        codex_checks = {
            "status": "ALL_CODEX_BASELINES_MATCHED",
            "first3_strict_full4_all": f3_sf4_all,
            "first3_strict_full4_deploy_vy0": f3_sf4_vy0,
            "first3_slopes_a_deploy_vy0": 0,
            "first3_active_lat_subsegs_pos_neg_all_and_ge10": {k: list(v) for k, v in expected_f3_lat.items()},
            "first8_in_bounds_deploy_vy0_non_sched": 100,
            "first8_phys_recovered": 56,
            "first8_pre_student_lt4": 2,
            "first8_cat_a_immediate_strict": 21,
            "first8_cat_b_delayed_strict": 33,
            "first8_cat_b_hard_tilt": 27,
            "first8_cat_b_in_train_window_valid": 31,
            "first8_cat_b_offset_ticks": f8_on["cat_b_recovery_offset_ticks"],
            "first8_gap_vyaw_isolation_composition": gap_vyaw,
            "first8_gap_vyaw_assertion": "857 == 168 / 324 / 365 (sliced to FIRST8_BATCHES)",
            "attr_recompute_consistency": attr_consistency,
            "first12_checks": first12_checks,
        }

    def _collect_exposure_hits(obj: Any, path: str = "") -> list[tuple[str, int, int, int]]:
        out: list[tuple[str, int, int, int]] = []
        if isinstance(obj, dict):
            if "starts_with_global_repeats_gt_12" in obj:
                out.append((
                    path,
                    int(obj["starts_with_global_repeats_gt_12"]),
                    int(obj.get("starts_with_global_repeats_gt_8", 0)),
                    int(obj.get("max_repeats", 0)),
                ))
            for k, v in obj.items():
                out.extend(_collect_exposure_hits(v, f"{path}/{k}"))
        elif isinstance(obj, list):
            for i, v in enumerate(obj):
                out.extend(_collect_exposure_hits(v, f"{path}[{i}]"))
        return out

    global_repeat_cap_check = None
    if draw_counts is not None:
        hits = _collect_exposure_hits({"primary": primary, "combined_r6e_plus_r6e_fix": combined_old_and_new})
        total_gt12 = sum(h[1] for h in hits)
        assert total_gt12 == 0, f"starts_with_global_repeats_gt_12 != 0: {[h for h in hits if h[1] > 0][:5]}"
        max_rep_seen = max((h[3] for h in hits), default=0)
        assert max_rep_seen <= GENERAL_GLOBAL_CAP, f"max_repeats={max_rep_seen} > general cap {GENERAL_GLOBAL_CAP}"
        legacy_key_leaks = '"starts_with_repeats_gt_8"' in json.dumps({"primary": primary, "combined": combined_old_and_new})
        assert not legacy_key_leaks, "Legacy key starts_with_repeats_gt_8 still present"
        global_repeat_cap_check = {
            "assertion": "starts_with_global_repeats_gt_12 == 0 across all exposure summaries",
            "total_starts_with_global_repeats_gt_12": int(total_gt12),
            "total_starts_with_global_repeats_gt_8": int(sum(h[2] for h in hits)),
            "max_repeats_seen": int(max_rep_seen),
            "general_global_cap": GENERAL_GLOBAL_CAP,
            "legacy_key_starts_with_repeats_gt_8_absent": True,
            "exposure_summaries_checked": len(hits),
        }

    deployment_vy0_gate_and_sampling_proposal = {
        "blocking": False,
        "note": (
            "Non-blocking proposal ONLY. Original queues, sampler gates, Cat A/Cat B contracts and audit "
            "results are preserved verbatim; NO online gate is relaxed or modified by this audit."
        ),
        "deployment_main_path": "vy=0 forward + turn + stop-go (command vy == 0 across [t-9:t+20])",
        "active_vy_scope": {
            "threshold": "|command vy| > 0.05",
            "role": "diagnostic_only_not_acceptance",
            "online_gate_changed": False,
            "note": "Active-vy bucket remains in existing sampler; removing it from the NEXT collection schedule is a proposal only.",
        },
        "sampling_suggestion": [
            "Next-round production collection schedule: drop active-vy segments for forward+turn deployment, keep vy=0 straight/stop-go and pure turn where teacher vyaw tracking is verified.",
            "Before assigning pure-turn schedules on gap / stepping_stones_columns, run a frozen-vyaw validation test (gap 857 only motivates this test, no causal claim).",
            "Keep dedicated_bucket_cap=8 and general_global_cap=12 unchanged; optionally add a separate deployment-only vy=0 audit view alongside the existing sampler report.",
            "Keep lateral_drift_stability (body dy_20t, ep max|y-y0| with straight vs with_turn split) monitored on every vy=0 batch.",
        ],
        "gate_changes_proposed": "none",
        "existing_gates_preserved": True,
        "existing_audit_results_preserved": True,
    }
    claim_caveats = {
        "active_vy_removal_efficiency_approx_2x": {
            "status": "UNVERIFIED / 待验证",
            "text": (
                "The '~2x effective deployment vy=0 episode density gain' from removing active-vy schedules "
                "is an unverified estimate pending next-round 14-batch + sampling audit validation."
            ),
        },
        "L8_friction_limit_or_cliff": {
            "status": "UNVERIFIED / 待验证",
            "text": (
                "Any claim that L8 maps to a teacher/student friction limit or traction cliff is PENDING "
                "VALIDATION (待验证); current evidence is only level concentration, not a mechanism proof."
            ),
        },
        "gap_857_weight_norm_cause": {
            "status": "NOT ASSERTED",
            "text": (
                "gap 857 = 168/324/365 ONLY supports launching a frozen-vyaw validation test; it must NOT "
                "be stated as proving that weight norms cause the vyaw tracking failures."
            ),
        },
    }

    args.output_dir.mkdir(parents=True, exist_ok=True)
    report: dict[str, Any] = {
        "status": "R6E_FIX_DEPLOY_STATS_OK",
        "batches_root": str(args.batches_root.resolve()),
        "in_progress_skipped_dirs": in_progress_dirs,
        "window_alignment_contract": WINDOW_ALIGNMENT_CONTRACT,
        "sampling_plan_meta": plan_meta,
        "sampling_audit_meta": sampling_audit_meta,
        "global_repeat_cap_check": global_repeat_cap_check,
        "deployment_vy0_gate_and_sampling_proposal": deployment_vy0_gate_and_sampling_proposal,
        "claim_caveats": claim_caveats,
        "codex_baseline_checks": codex_checks,
        "primary": primary,
    }
    if combined_old_and_new is not None:
        report["combined_r6e_plus_r6e_fix"] = combined_old_and_new

    (args.output_dir / "deploy_stats_summary.json").write_text(json.dumps(report, indent=2) + "\n")
    (args.output_dir / "DEPLOY_STATS_REPORT.md").write_text(_render_md(report))
    print(json.dumps({
        "status": report["status"],
        "completed_batches": primary["completed_batches_count"],
        "in_progress_skipped_dirs": in_progress_dirs,
        "deploy_vy0_strict_any": primary["global"]["deploy_vy0"]["strict_unique_starts_any"],
        "deploy_vy0_strict_full4": primary["global"]["deploy_vy0"]["strict_unique_starts_full4"],
        "cat_a": primary["global"]["onset_immediate_vs_delayed_vy0"]["cat_a_onset_immediate_strict_full4"],
        "cat_b": primary["global"]["onset_immediate_vs_delayed_vy0"]["cat_b_onset_delayed_strict_full4"],
        "cat_b_in_tv": primary["global"]["onset_immediate_vs_delayed_vy0"]["cat_b_in_train_window_valid"],
        "codex_baseline_status": codex_checks["status"] if codex_checks else None,
        "sampling_audit_meta": sampling_audit_meta,
        "global_repeat_cap_check": global_repeat_cap_check,
        "output_dir": str(args.output_dir.resolve()),
    }, indent=2))


if __name__ == "__main__":
    main()
