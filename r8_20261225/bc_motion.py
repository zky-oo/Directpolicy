#!/usr/bin/env python3
"""Read-only teacher motion evidence for R8 stairs-down BC collections.

Reuses ../r7_review_20261225/acceptance.py (kinematics/score) against raw
ticks['req'] from k460 (turn) or k30 (straight) through the leading live
prefix before termination.  Does not load weights, modify data, or issue a
student acceptance verdict.
"""
from __future__ import annotations

import json
from pathlib import Path
import sys
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

HERE = Path(__file__).resolve().parent
R7_DIR = HERE.parent / "r7_review_20261225"
if not R7_DIR.is_dir():
    R7_DIR = Path("/data/g1_stairs_work/r7_review_20261225")
if str(R7_DIR) not in sys.path:
    sys.path.insert(0, str(R7_DIR))

from acceptance import DT, W, kinematics, score  # noqa: E402

START_TICKS = {"straight": 30, "turn": 460}
EVIDENCE_KEYS = (
    "switches", "lead_s", "slow", "first_slow", "windows", "min_progress",
    "stall_windows", "first_stall", "peak_y", "end_y", "peak_yaw", "end_yaw",
    "forward", "ratio",
)


def _live_prefix(
    live_col: np.ndarray,
    bad_col: Optional[np.ndarray],
    requested_steps: int,
    meta_terminated: Optional[bool],
) -> Tuple[int, bool, Optional[int]]:
    T = len(live_col)
    dead = np.flatnonzero(~live_col)
    live_end = int(dead[0]) if dead.size else T
    if bad_col is not None:
        hits = np.flatnonzero(bad_col)
        if hits.size:
            t_bad = int(hits[0])
            return min(live_end, t_bad + 1), True, t_bad
        terminated = bool(live_end < T or T < requested_steps)
        return live_end, terminated, (live_end if live_end < T else None)
    terminated = bool(meta_terminated) if meta_terminated is not None else bool(live_end < T or T < requested_steps)
    if live_end < T or T < requested_steps:
        terminated = True
    return live_end, terminated, (live_end if live_end < T else None)


def _summarize(lanes: Sequence[Dict[str, Any]]) -> Dict[str, Any]:
    ratios = [r["first_1p5s_ratio"] for r in lanes if r["first_1p5s_ratio"] is not None]
    return {
        "n": len(lanes),
        "terminated": sum(1 for r in lanes if r["terminated"]),
        "missing_start": sum(1 for r in lanes if r["missing_reason"] == "ended_before_start"),
        "missing_first_1p5s": sum(1 for r in lanes if not r["first_1p5s_complete"]),
        "slow_lanes": sum(1 for r in lanes if (r["slow"] or 0) > 0),
        "stalled_lanes": sum(1 for r in lanes if (r["stall_windows"] or 0) > 0),
        "reached_last_riser_root_only": sum(1 for r in lanes if r["reached_last_riser_root_only"] is True),
        "min_first_1p5s_ratio": float(min(ratios)) if ratios else None,
        "median_first_1p5s_ratio": float(np.median(ratios)) if ratios else None,
    }


def analyze_run(run_dir: Path) -> Dict[str, Any]:
    d = Path(run_dir)
    meta = json.loads((d / "bc.json").read_text(encoding="utf-8"))
    scenario = meta["scenario"]
    if scenario not in START_TICKS:
        raise ValueError("Unsupported scenario {!r} in {}".format(scenario, d))
    start = START_TICKS[scenario]

    with np.load(d / "ticks.npz", allow_pickle=False) as z:
        root = z["root"]
        post = z["post"]
        feet = z["feet"]
        force = z["force"]
        req = z["req"]
        live = z["live"].astype(bool)
        bad = z["bad"].astype(bool) if "bad" in z.files else None

    T, N = live.shape
    requested_steps = int(meta.get("requested_steps", T))
    yaw_signs = meta.get("yaw_signs") or [1.0] * N
    specs = meta.get("terrain_specs") or []
    levels = meta.get("levels") or []
    meta_terms = (meta.get("stats") or {}).get("terminated")

    lanes: List[Dict[str, Any]] = []
    for i in range(N):
        bad_col = bad[:, i] if bad is not None else None
        meta_term = bool(meta_terms[i]) if (isinstance(meta_terms, list) and i < len(meta_terms)) else None
        live_end, terminated, term_tick = _live_prefix(live[:, i], bad_col, requested_steps, meta_term)
        ysign = float(yaw_signs[i]) if i < len(yaw_signs) else 1.0
        direction = "reversed" if ysign < 0.0 else "original"
        spec = specs[i] if i < len(specs) and isinstance(specs[i], dict) else {}
        riser_x = spec.get("riser_x") or []
        last_riser_x = float(riser_x[-1]) if riser_x else None
        level = spec.get("level") if "level" in spec else (levels[i] if i < len(levels) else None)

        pre_gap = None
        if live_end > 0:
            _, dx_all, gap_all = kinematics(root[:live_end, i], post[:live_end, i], feet[:live_end, i])
            if start > 0 and live_end >= start:
                pre_gap = float(gap_all[start - 1])
        else:
            dx_all = np.zeros(0, dtype=float)

        active_ticks = max(0, live_end - start)
        if live_end <= start:
            missing_reason: Optional[str] = "ended_before_start"
        elif live_end < start + W:
            missing_reason = "ended_before_1p5s"
        else:
            missing_reason = None

        row: Dict[str, Any] = {
            "lane": i + 1,
            "level": int(level) if level is not None else None,
            "yaw_sign": ysign,
            "direction": direction,
            "live_end": live_end,
            "active_ticks": active_ticks,
            "terminated": terminated,
            "termination_tick": term_tick,
            "missing_reason": missing_reason,
            "pre_start_right_minus_left_m": pre_gap,
            "last_riser_x": last_riser_x,
        }

        if live_end >= start + W:
            actual = float(dx_all[start:start + W].sum())
            expected = float(req[start:start + W, i, 0].sum(dtype=float) * DT)
            ratio_1p5s = float(actual / expected) if expected > 0.0 else None
            row.update(
                first_1p5s_complete=True,
                first_1p5s_actual_m=actual,
                first_1p5s_expected_m=expected,
                first_1p5s_ratio=ratio_1p5s,
            )
        else:
            row.update(
                first_1p5s_complete=False,
                first_1p5s_actual_m=None,
                first_1p5s_expected_m=None,
                first_1p5s_ratio=None,
            )

        if live_end > start:
            stat = score(
                root[start:live_end, i],
                post[start:live_end, i],
                feet[start:live_end, i],
                force[start:live_end, i],
                req[start:live_end, i],
                True,
                not terminated,
            )
            for k in EVIDENCE_KEYS:
                row[k] = stat[k]
            max_x = float(post[start:live_end, i, 0].max())
            end_x = float(post[live_end - 1, i, 0])
            row["max_root_x"] = max_x
            row["end_root_x"] = end_x
            row["reached_last_riser_root_only"] = bool(max_x >= last_riser_x) if last_riser_x is not None else None
        else:
            for k in EVIDENCE_KEYS:
                row[k] = None
            row["max_root_x"] = None
            row["end_root_x"] = None
            row["reached_last_riser_root_only"] = None
        lanes.append(row)

    summary = _summarize(lanes)
    summary["by_direction"] = {
        tag: _summarize([r for r in lanes if r["direction"] == tag])
        for tag in ("original", "reversed")
        if any(r["direction"] == tag for r in lanes)
    }
    return {
        "run_dir": str(d),
        "scenario": scenario,
        "split": meta.get("split"),
        "seed": meta.get("seed"),
        "start_tick": start,
        "request_source": "req",
        "last_riser_basis": "root_x_only",
        "summary": summary,
        "lanes": lanes,
    }


def main(argv: Optional[Sequence[str]] = None) -> int:
    args = list(sys.argv[1:] if argv is None else argv)
    if not args:
        sys.stderr.write("usage: bc_motion.py DIR [DIR ...]\n")
        return 2
    payload = {
        "note": "teacher_motion_evidence_only; not_student_acceptance; last_riser_check_uses_root_x_only",
        "runs": [analyze_run(Path(p)) for p in args],
    }
    sys.stdout.write(json.dumps(payload, ensure_ascii=False, indent=2, allow_nan=False) + "\n")
    return 0


if __name__ == "__main__":
    sys.exit(main())
