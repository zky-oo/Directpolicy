"""Fast read-only CPU check for vy=0 incremental collection gap (Task 2).

Counts deployment-aligned vy=0 Category-A strict full4 starts in:
  - base 4,618 merged pool (``r6e_fix_merged_index.json``), plus
  - existing incremental batches under ``datasets_vy0_inc/`` (if any).

Definition (strict, per H5 saved episode):
  non-scheduled ``from_student`` event with ``physically_recovered == True`` and
  onset tick ``t`` itself in ``valid_recovery_window_starts`` (Cat A immediate;
  delayed Cat B starts are NEVER added), where:
    * ``t`` is a valid training-window anchor: ``train_window_valid[t]`` and
      ``9 <= t`` and ``t + 20 < T``;
    * full4 student pre-history: ``t >= 4`` and ``student_executed[t-4:t].all()``;
    * deployment vy=0: all ``|command[t-9:t+20, 1]| <= 1e-6``.
  Count is over unique ``(terrain, trajectory_id, t)`` starts (dedupe; repeated
  sampling of the same H5/start cannot inflate the count).

Pure CPU: imports only stdlib + numpy + h5py; does not import torch/IsaacGym.
"""

from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import json
from pathlib import Path
import sys
import time

import h5py
import numpy as np

VY_ZERO_TOL = 1e-6
DEFAULT_BASE_INDEX = "/data/g1_stairs_work/r6_allterrain_20261219/r6e_fix/dataset_index/r6e_fix_merged_index.json"
DEFAULT_INC_DIR = "/data/g1_stairs_work/r6_allterrain_20261219/r6e_fix/datasets_vy0_inc"


def _vy0_anchor(cmd: np.ndarray, t: int, T: int) -> bool:
    return (9 <= t) and (t + 20 < T) and bool(np.all(np.abs(cmd[t - 9 : t + 20, 1]) <= VY_ZERO_TOL))


def _scan_h5(hp: str | Path, terrain_hint: str | None = None) -> dict:
    """Return qualifying Cat-A onset ticks and diagnostics for one saved H5."""
    out = {
        "h5_path": str(hp),
        "terrain": terrain_hint,
        "seed": None,
        "trajectory_id": None,
        "ok": False,
        "error": None,
        "has_events_json": False,
        "non_sched_events": 0,
        "non_sched_reasons": Counter(),
        "phys_recovered_events": 0,
        "phys_recovered_reasons": Counter(),
        "catA_candidate_ticks": set(),
        "catA_candidates_before_dedupe": 0,
        "catB_delayed_events": 0,
        "catB_delayed_strict_starts": 0,
        "failure_counts": Counter(),
        "T": 0,
    }
    try:
        with h5py.File(hp, "r") as f:
            attrs = f.attrs
            out["terrain"] = str(attrs.get("terrain_type", terrain_hint or ""))
            try:
                out["seed"] = int(attrs.get("terrain_seed")) if "terrain_seed" in attrs else None
            except Exception:
                out["seed"] = None
            ep_id = str(attrs.get("episode_id", "")).strip()
            out["trajectory_id"] = ep_id if ep_id else str(Path(hp).resolve())
            out["has_events_json"] = "trigger_events_json" in attrs
            if (
                "train_window_valid" not in f
                or "student_executed" not in f
                or "command" not in f
                or not out["has_events_json"]
            ):
                out["ok"] = True
                return out
            valid = np.asarray(f["train_window_valid"], dtype=bool)
            T = int(len(valid))
            se = np.asarray(f["student_executed"], dtype=bool)
            cmd = np.asarray(f["command"])
            out["T"] = T
            evs = json.loads(str(attrs["trigger_events_json"]))
            anchors = {int(a) for a in np.flatnonzero(valid) if int(a) >= 9 and int(a) + 20 < T}
            for ev in evs:
                if ev.get("event_kind") != "from_student":
                    continue
                rsn = str(ev.get("reason", ""))
                if ev.get("is_scheduled") or rsn == "scheduled":
                    continue
                out["non_sched_events"] += 1
                out["non_sched_reasons"][rsn] += 1
                if ev.get("physically_recovered") is not True:
                    continue
                out["phys_recovered_events"] += 1
                out["phys_recovered_reasons"][rsn] += 1
                try:
                    t = int(ev["step"])
                except Exception:
                    continue
                v_starts = sorted(int(w) for w in ev.get("valid_recovery_window_starts", []))
                v_set = set(v_starts)
                # Cat A immediate onset strict full4 deploy vy0
                in_vstarts = t in v_set
                in_anchors = t in anchors
                pre4 = (t >= 4) and bool(se[t - 4 : t].all())
                deploy_vy0 = _vy0_anchor(cmd, t, T)
                if in_vstarts and in_anchors and pre4 and deploy_vy0:
                    out["catA_candidates_before_dedupe"] += 1
                    out["catA_candidate_ticks"].add(t)
                else:
                    if not in_vstarts:
                        out["failure_counts"]["onset_not_in_valid_recovery_window_starts"] += 1
                    if not in_anchors:
                        out["failure_counts"]["not_in_train_window_valid_anchor"] += 1
                    if not pre4:
                        out["failure_counts"]["pre_student_run_lt4"] += 1
                    if not deploy_vy0:
                        out["failure_counts"]["not_deploy_vy0_anchor"] += 1
                # Cat B delayed diagnostic only (never counted in cumulative Cat A)
                later = [w for w in v_starts if w > t]
                if later:
                    out["catB_delayed_events"] += 1
                    out["catB_delayed_strict_starts"] += sum(
                        1
                        for w in later
                        if w in anchors and w >= 4 and bool(se[w - 4 : w].all()) and _vy0_anchor(cmd, w, T)
                    )
            out["ok"] = True
    except Exception as exc:  # pragma: no cover - diagnostic path
        out["error"] = f"{type(exc).__name__}: {exc}"
    return out


def _summarize_scan_list(scans: list[dict], terrain: str) -> dict:
    """Aggregate scan results for a batch/terrain (before cumulative dedupe)."""
    seeds = Counter()
    non_sched_reasons = Counter()
    phys_reasons = Counter()
    failure_counts = Counter()
    traj_with_any = set()
    candidate_keys = set()
    files_ok = 0
    files_err = 0
    for s in scans:
        if not s.get("ok"):
            files_err += 1
            continue
        files_ok += 1
        if s.get("seed") is not None:
            seeds[s["seed"]] += 1
        non_sched_reasons.update(s["non_sched_reasons"])
        phys_reasons.update(s["phys_recovered_reasons"])
        failure_counts.update(s["failure_counts"])
        tid = s.get("trajectory_id") or s["h5_path"]
        if s["catA_candidate_ticks"]:
            traj_with_any.add(tid)
            for t in s["catA_candidate_ticks"]:
                candidate_keys.add((terrain, tid, int(t)))
    return {
        "saved_h5_count": len(scans),
        "h5_ok_count": files_ok,
        "h5_error_count": files_err,
        "non_sched_events": int(sum(s["non_sched_events"] for s in scans if s.get("ok"))),
        "non_sched_reasons": dict(sorted(non_sched_reasons.items())),
        "phys_recovered_events": int(sum(s["phys_recovered_events"] for s in scans if s.get("ok"))),
        "phys_recovered_reasons": dict(sorted(phys_reasons.items())),
        "catA_candidates_before_dedupe": int(
            sum(s["catA_candidates_before_dedupe"] for s in scans if s.get("ok"))
        ),
        "catA_unique_candidate_keys": candidate_keys,
        "catB_delayed_events": int(sum(s["catB_delayed_events"] for s in scans if s.get("ok"))),
        "catB_delayed_strict_starts": int(sum(s["catB_delayed_strict_starts"] for s in scans if s.get("ok"))),
        "failure_counts": dict(sorted(failure_counts.items())),
        "independent_trajectories_with_any_catA": traj_with_any,
        "seed_distribution": {str(k): int(v) for k, v in sorted(seeds.items())},
        "distinct_seeds": sorted(int(k) for k in seeds),
    }


def _zero_reason_tags(batch_rec: dict) -> list[str]:
    tags: list[str] = []
    saved = int(batch_rec.get("saved_h5_count", 0))
    if saved == 0:
        tags.append("all_unsaved_or_no_saved_h5")
        return tags
    if batch_rec.get("non_sched_events", 0) == 0:
        tags.append("no_nonscheduled_events")
    non_reasons = set(batch_rec.get("non_sched_reasons", {}))
    if non_reasons == {"hard_tilt"}:
        tags.append("all_nonscheduled_events_hard_tilt")
    phys = int(batch_rec.get("phys_recovered_events", 0))
    if phys == 0:
        tags.append("no_physically_recovered_events")
    else:
        prereas = set(batch_rec.get("phys_recovered_reasons", {}))
        if prereas == {"hard_tilt"}:
            tags.append("phys_recovered_reasons_only_hard_tilt")
        fc = batch_rec.get("failure_counts", {})
        if batch_rec.get("catA_candidates_before_dedupe", 0) == 0:
            if batch_rec.get("catB_delayed_events", 0) > 0:
                tags.append("cat_b_delayed_only")
            if fc.get("pre_student_run_lt4", 0) > 0:
                tags.append("recovered_pre_student_run_lt4")
            if fc.get("not_in_train_window_valid_anchor", 0) > 0:
                tags.append("recovered_no_valid_start_anchor")
            if fc.get("not_deploy_vy0_anchor", 0) > 0:
                tags.append("recovered_not_deploy_vy0")
            if fc.get("onset_not_in_valid_recovery_window_starts", 0) > 0 and not batch_rec.get("catB_delayed_events", 0):
                tags.append("recovered_onset_not_in_valid_recovery_window_starts")
    if batch_rec.get("catA_candidates_before_dedupe", 0) > 0 and batch_rec.get("new_unique_catA_starts", 0) == 0:
        tags.append("only_duplicate_starts_already_seen")
    return tags


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--base-merged-index", type=Path, default=Path(DEFAULT_BASE_INDEX))
    ap.add_argument("--inc-dir", type=Path, default=Path(DEFAULT_INC_DIR))
    ap.add_argument("--terrains", type=str, default="slopes,low_platforms,gap")
    ap.add_argument("--target-pool", type=int, default=17)
    ap.add_argument("--target-goal", type=int, default=15)
    ap.add_argument("--zero-streak-stop", type=int, default=2)
    ap.add_argument("--output", type=Path, default=None)
    args = ap.parse_args()

    t_start = time.time()
    terrains = [x.strip() for x in args.terrains.split(",") if x.strip()]
    base_index = json.loads(args.base_merged_index.read_text())

    # Base scan (4,618 pool; only requested terrains are opened)
    base_scans: dict[str, list[dict]] = {t: [] for t in terrains}
    base_eppaths: dict[str, set] = {t: set() for t in terrains}
    for key, row in base_index.items():
        terr = row.get("terrain")
        if terr not in base_scans:
            continue
        hp = row.get("h5_path")
        seed_hint = row.get("terrain_seed")
        scan = _scan_h5(hp, terrain_hint=terr) if hp else {
            "h5_path": "", "terrain": terr, "seed": seed_hint, "trajectory_id": key,
            "ok": False, "error": "missing h5_path", "has_events_json": False,
            "non_sched_events": 0, "non_sched_reasons": Counter(),
            "phys_recovered_events": 0, "phys_recovered_reasons": Counter(),
            "catA_candidate_ticks": set(), "catA_candidates_before_dedupe": 0,
            "catB_delayed_events": 0, "catB_delayed_strict_starts": 0,
            "failure_counts": Counter(), "T": 0,
        }
        if scan.get("seed") is None and seed_hint is not None:
            try:
                scan["seed"] = int(seed_hint)
            except Exception:
                pass
        # base index identity: prefer index episode_id for dedupe across base rows
        base_eid = str(row.get("episode_id", "")).strip() or str(key)
        scan["trajectory_id"] = base_eid
        base_scans[terr].append(scan)
        if hp:
            base_eppaths[terr].add(str(Path(hp).resolve()))

    terrains_out: dict[str, dict] = {}
    base_summaries: dict[str, dict] = {}
    cum_keys: dict[str, set] = {}
    cum_trajs: dict[str, set] = {}
    for terr in terrains:
        summ = _summarize_scan_list(base_scans[terr], terr)
        base_summaries[terr] = summ
        cum_keys[terr] = set(summ["catA_unique_candidate_keys"])
        cum_trajs[terr] = {
            k[1] for k in cum_keys[terr]
        }

    # Incremental batches discovery and chronological processing
    inc_batches: list[tuple[Path, str]] = []
    if args.inc_dir.is_dir():
        # Direct H5 files in inc_dir -> treat as a single batch
        if any(p.is_file() and p.suffix == ".h5" for p in args.inc_dir.iterdir()):
            inc_batches.append((args.inc_dir, "dir"))
        for p in sorted(args.inc_dir.iterdir()):
            if p.is_dir():
                if (p / "summary.json").is_file() or any(p.glob("*.h5")):
                    inc_batches.append((p, "dir"))
    def _batch_sort_key(item):
        p, _ = item
        m = p / "summary.json"
        try:
            mt = (m if m.is_file() else p).stat().st_mtime_ns
        except Exception:
            mt = 0
        return (mt, p.name)
    inc_batches.sort(key=_batch_sort_key)

    per_terrain_batches: dict[str, list[dict]] = {t: [] for t in terrains}
    for bdir, _kind in inc_batches:
        summary = {}
        sp = bdir / "summary.json"
        if sp.is_file():
            try:
                summary = json.loads(sp.read_text())
            except Exception:
                summary = {}
        hint_terrain = str(summary.get("terrain", "")).strip()
        hint_seed = summary.get("seed")
        h5_files = sorted(bdir.glob("*.h5")) if bdir.is_dir() else []
        scans_by_terrain: dict[str, list[dict]] = defaultdict(list)
        seed_meta: dict[str, set] = defaultdict(set)
        if hint_seed is not None:
            try:
                seed_meta[hint_terrain].add(int(hint_seed))
            except Exception:
                pass
        for hp in h5_files:
            s = _scan_h5(hp, terrain_hint=hint_terrain or None)
            if s.get("seed") is None and hint_seed is not None:
                try:
                    s["seed"] = int(hint_seed)
                except Exception:
                    pass
            terr = s.get("terrain") or hint_terrain
            if terr in scans_by_terrain or terr in terrains:
                scans_by_terrain[terr].append(s)
        # If no H5 files but summary declares a target terrain, record zero-saved batch
        if not h5_files and hint_terrain in terrains:
            scans_by_terrain[hint_terrain] = []
        for terr in terrains:
            if terr not in scans_by_terrain and not (hint_terrain == terr and not h5_files):
                continue
            scans = scans_by_terrain.get(terr, [])
            ssum = _summarize_scan_list(scans, terr)
            # If summary says terrain but all H5 were unreadable/other terrain, still
            # record the batch's summary-level saved count and skipped reasons.
            cand_keys = set(ssum["catA_unique_candidate_keys"])
            new_keys = cand_keys - cum_keys[terr]
            dup_keys = cand_keys & cum_keys[terr]
            cum_keys[terr] |= new_keys
            for k in new_keys:
                cum_trajs[terr].add(k[1])
            # Also count independent trajectories with any candidate even if duplicates
            traj_any = ssum["independent_trajectories_with_any_catA"]
            seed_dist = defaultdict(lambda: {"h5_count": 0, "new_unique_catA_starts": 0})
            for kk, vv in ssum["seed_distribution"].items():
                seed_dist[kk]["h5_count"] += int(vv)
            # attribute new starts to seeds where possible from scans
            for srec in scans:
                tid = srec.get("trajectory_id") or srec.get("h5_path")
                sseed = str(srec.get("seed")) if srec.get("seed") is not None else "None"
                if sseed not in seed_dist:
                    seed_dist[sseed] = {"h5_count": 0, "new_unique_catA_starts": 0}
                for t0 in srec.get("catA_candidate_ticks", set()):
                    if (terr, tid, int(t0)) in new_keys:
                        seed_dist[sseed]["new_unique_catA_starts"] += 1
            batch_rec = {
                "batch": bdir.name,
                "terrain": terr,
                "summary_seed": hint_seed,
                "summary_planned_steps": summary.get("planned_steps"),
                "summary_schedule_family": summary.get("schedule_family"),
                "summary_num_envs": summary.get("num_envs"),
                "summary_survived": summary.get("survived"),
                "summary_saved_episodes": summary.get("saved_episodes"),
                "summary_skipped_reasons": summary.get("skipped_reasons", {}),
                "saved_h5_count": ssum["saved_h5_count"],
                "h5_ok_count": ssum["h5_ok_count"],
                "h5_error_count": ssum["h5_error_count"],
                "non_sched_events": ssum["non_sched_events"],
                "non_sched_reasons": ssum["non_sched_reasons"],
                "phys_recovered_events": ssum["phys_recovered_events"],
                "phys_recovered_reasons": ssum["phys_recovered_reasons"],
                "catA_candidates_before_dedupe": ssum["catA_candidates_before_dedupe"],
                "catA_unique_candidate_keys": len(cand_keys),
                "new_unique_catA_starts": len(new_keys),
                "duplicate_candidates_already_seen": len(dup_keys),
                "cumulative_unique_catA_starts_after_batch": len(cum_keys[terr]),
                "independent_trajectories_with_any_catA": len(traj_any),
                "independent_trajectories_with_new_catA_starts": len({k[1] for k in new_keys}),
                "independent_trajectories_with_new_total_cumulative": len(cum_trajs[terr]),
                "seed_distribution": dict(sorted(seed_dist.items())),
                "distinct_seeds_in_batch": sorted(
                    {int(k) for k in seed_dist if k != "None"}
                    | ({int(hint_seed)} if hint_seed is not None and not h5_files else set())
                ),
                "catB_delayed_events": ssum["catB_delayed_events"],
                "catB_delayed_strict_starts": ssum["catB_delayed_strict_starts"],
                "failure_counts": ssum["failure_counts"],
            }
            per_terrain_batches[terr].append(batch_rec)

    for terr in terrains:
        base = base_summaries[terr]
        batches = per_terrain_batches[terr]
        cum = len(cum_keys[terr])
        # trailing zero-new streak within this terrain's incremental batches
        streak = 0
        for b in reversed(batches):
            if int(b["new_unique_catA_starts"]) == 0:
                streak += 1
            else:
                break
        target_pool_met = cum >= args.target_pool
        target_goal_met = cum >= args.target_goal
        if target_pool_met:
            decision = "STOP_TARGET_MET"
            stop_reason = f"cumulative_unique_catA_starts {cum} >= target_pool {args.target_pool}"
        elif streak >= args.zero_streak_stop and len(batches) >= args.zero_streak_stop:
            decision = "STOP_ZERO_STREAK"
            stop_reason = (
                f"last {args.zero_streak_stop} batches had 0 new unique Cat-A starts "
                f"(cumulative {cum} < target_pool {args.target_pool})"
            )
        else:
            decision = "CONTINUE"
            stop_reason = (
                f"cumulative {cum} < target_pool {args.target_pool}; "
                f"trailing_zero_streak {streak} < {args.zero_streak_stop}"
            )
        recent_zero = batches[-args.zero_streak_stop:] if streak >= args.zero_streak_stop else []
        zero_tags = sorted({tag for b in recent_zero for tag in _zero_reason_tags(b)})
        zero_diag = {
            "trailing_zero_streak": int(streak),
            "recent_zero_batches": [b["batch"] for b in recent_zero],
            "reason_tags": zero_tags,
            "recent_zero_failure_counts": {
                k: sum(int(b.get("failure_counts", {}).get(k, 0)) for b in recent_zero)
                for k in sorted({k for b in recent_zero for k in b.get("failure_counts", {})})
            },
            "recent_zero_phys_recovered_reasons": {
                k: sum(int(b.get("phys_recovered_reasons", {}).get(k, 0)) for b in recent_zero)
                for k in sorted({k for b in recent_zero for k in b.get("phys_recovered_reasons", {})})
            },
            "recent_zero_non_sched_reasons": {
                k: sum(int(b.get("non_sched_reasons", {}).get(k, 0)) for b in recent_zero)
                for k in sorted({k for b in recent_zero for k in b.get("non_sched_reasons", {})})
            },
        }
        terrains_out[terr] = {
            "terrain": terr,
            "baseline_unique_catA_starts": int(len(base["catA_unique_candidate_keys"])),
            "baseline_independent_trajectories_with_any_catA": int(
                len(base["independent_trajectories_with_any_catA"])
            ),
            "baseline_saved_h5_count": int(base["saved_h5_count"]),
            "baseline_seed_distribution": base["seed_distribution"],
            "baseline_distinct_seeds": base["distinct_seeds"],
            "baseline_summary": {
                k: v for k, v in base.items()
                if k not in ("catA_unique_candidate_keys", "independent_trajectories_with_any_catA")
            },
            "batches": batches,
            "new_unique_catA_starts_total_from_inc": int(sum(b["new_unique_catA_starts"] for b in batches)),
            "cumulative_unique_catA_starts": int(cum),
            "cumulative_independent_trajectories_with_any_catA": int(len(cum_trajs[terr])),
            "target_pool": int(args.target_pool),
            "target_goal": int(args.target_goal),
            "target_pool_met": bool(target_pool_met),
            "target_goal_met": bool(target_goal_met),
            "trailing_zero_streak": int(streak),
            "decision": decision,
            "stop_reason": stop_reason,
            "zero_streak_diagnostics": zero_diag,
        }

    result = {
        "status": "VY0_INC_GAP_CHECK_OK",
        "read_only": True,
        "cpu_only": True,
        "not_executed_note": "Read-only CPU audit only; does not modify datasets/H5/queues/thresholds or launch GPU/training.",
        "definitions": {
            "catA_immediate_strict_full4_deploy_vy0": (
                "non-scheduled from_student event, physically_recovered==True, onset t in "
                "valid_recovery_window_starts (Cat A immediate; delayed Cat B never counted), "
                "t in train_window_valid anchors with 9<=t and t+20<T, t>=4 and "
                "student_executed[t-4:t].all(), and all |command[t-9:t+20,1]|<=1e-6"
            ),
            "unique_start_key": "(terrain, trajectory_id (H5 episode_id), onset_tick); duplicate keys deduped",
            "catB_policy": "delayed strict starts after onset are diagnostics only and never added to cumulative Cat A",
            "stop_priority": "STOP_TARGET_MET if cumulative >= target_pool; else STOP_ZERO_STREAK if last zero_streak_stop batches for that terrain each added 0 new unique starts; else CONTINUE",
        },
        "params": {
            "base_merged_index": str(args.base_merged_index),
            "inc_dir": str(args.inc_dir),
            "terrains": terrains,
            "target_pool": int(args.target_pool),
            "target_goal": int(args.target_goal),
            "zero_streak_stop": int(args.zero_streak_stop),
        },
        "base_index_episodes_total": int(len(base_index)),
        "base_index_terrains_present": sorted(
            {str(v.get("terrain")) for v in base_index.values() if v.get("terrain")}
        ),
        "inc_dir_exists": bool(args.inc_dir.is_dir()),
        "inc_batches_scanned": int(len(inc_batches)),
        "inc_batch_order_basis": "summary.json mtime_ns (fallback dir mtime), then name",
        "terrains_out": terrains_out,
        "elapsed_s": round(time.time() - t_start, 3),
    }
    out_text = json.dumps(result, indent=2, ensure_ascii=False, default=str) + "\n"
    if args.output is not None:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(out_text)
        print(json.dumps({
            "status": result["status"],
            "inc_dir_exists": result["inc_dir_exists"],
            "inc_batches_scanned": result["inc_batches_scanned"],
            "terrains": {
                t: {
                    "baseline_unique_catA_starts": d["baseline_unique_catA_starts"],
                    "cumulative_unique_catA_starts": d["cumulative_unique_catA_starts"],
                    "decision": d["decision"],
                }
                for t, d in terrains_out.items()
            },
            "output": str(args.output),
        }, ensure_ascii=False, indent=2))
    else:
        sys.stdout.write(out_text)


if __name__ == "__main__":
    main()
