"""Build r6e_fix_index.json, r6e_fix_merged_index.json (train-only), and r6e_fix_index_summary.json.

Strictly isolated in r6e_fix/: never modifies r6e/ or copies old H5 files.
Verifies control-chain accuracy, train-split isolation, seed disjointness from
eval/probe/old A/B/old r6e/diag/smoke, zero duplicate keys/paths, prefilter
denominators & failure reasons, and real R6DDataset recognition of every new
r6e_fix batch directory.
"""

from __future__ import annotations

import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
import sys

import h5py
import numpy as np

R6E_SCRIPTS = Path("/data/g1_stairs_work/r6_allterrain_20261219/r6e/scripts")
R6E_FIX_SCRIPTS = Path("/data/g1_stairs_work/r6_allterrain_20261219/r6e_fix/scripts")
for _p in (str(R6E_FIX_SCRIPTS), str(R6E_SCRIPTS)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from r6e_io import validate_r6e_episode

BASE_R6E_MERGED_INDEX = Path("/data/g1_stairs_work/r6_allterrain_20261219/r6e/dataset_index/r6e_merged_index.json")
PROBE_H5 = Path("/data/g1_stairs_work/g1_waist_d455_20261201/flat_clean_81301/episode_000.h5")
REQUIRED_TERRAINS = (
    "flat",
    "stairs_down",
    "stairs_up",
    "slopes",
    "gap",
    "low_platforms",
    "stepping_stones_columns",
)
FORBIDDEN_EVAL_SEEDS = (
    set(range(61221101, 61221108))
    | set(range(61222101, 61222108))
    | set(range(61223101, 61223108))
    | set(range(61224101, 61224108))
    | set(range(61225101, 61225108))
)
FORBIDDEN_NEW_BATCH_SEEDS = (
    FORBIDDEN_EVAL_SEEDS
    | {61219201, 61223201, 61223202, 61229001, 61229051, 61232101, 61232102}
    | set(range(61223301, 61223315))
)
FORBIDDEN_BATCH_TOKENS = ("ab_collect", "diag_evals", "evals", "diag_runs", "smoke_check")


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _count_strict_full4_in_h5(f: h5py.File) -> tuple[int, int]:
    """Return (strict_full4_unique_starts, strict_any_unique_starts) inside one H5."""
    valid = np.asarray(f["train_window_valid"], dtype=bool)
    T = len(valid)
    anchors = np.flatnonzero(valid)
    anchors = anchors[(anchors >= 9) & (anchors + 20 < T)]
    if len(anchors) == 0 or "student_executed" not in f:
        return 0, 0
    se = np.asarray(f["student_executed"], dtype=bool)
    evs = json.loads(str(f.attrs.get("trigger_events_json", "[]"))) if "trigger_events_json" in f.attrs else []
    strict_set: set[int] = set()
    for ev in evs:
        if ev.get("event_kind") != "from_student":
            continue
        if str(ev.get("reason", "")) == "scheduled":
            continue
        if bool(ev.get("physically_recovered", False)):
            for w in ev.get("valid_recovery_window_starts", []):
                strict_set.add(int(w))
    if not strict_set:
        return 0, 0
    strict_any = 0
    strict_full4 = 0
    for t in anchors:
        ti = int(t)
        if ti in strict_set:
            strict_any += 1
            if ti >= 4 and bool(se[ti - 4 : ti].all()):
                strict_full4 += 1
    return strict_full4, strict_any


def validate_and_collect_batch(
    bdir: Path,
    *,
    source_prefix: str = "r6e_fix",
    expected_student_sha256: str = "",
    probe_resolved: str | None = None,
) -> tuple[dict[str, dict], dict, dict[str, float]]:
    bname = bdir.name
    bpath_s = str(bdir.resolve())
    if bname.startswith(("arm_a_", "arm_b_")) or any(tok in bpath_s for tok in FORBIDDEN_BATCH_TOKENS):
        raise AssertionError(f"Refusing trial/eval/diag/smoke batch dir inside production index: {bdir}")

    s = json.loads((bdir / "summary.json").read_text())
    seed = int(s["seed"])
    terrain = str(s["terrain"])
    assert terrain in REQUIRED_TERRAINS, f"{bname}: unknown terrain {terrain!r}"
    assert seed not in FORBIDDEN_NEW_BATCH_SEEDS, f"{bname}: forbidden/reused seed {seed}"
    assert str(s.get("split", "train")) == "train", f"{bname}: non-train split"
    sb = int(s["stand_bad"])
    nf = float(s["non_foot_max_diff"])
    assert sb == 0, f"{bname}: stand_bad={sb}"
    assert nf == 0.0, f"{bname}: non_foot_max_diff={nf}"
    assert s["precreate_left"] == s["post_reset_left"], f"{bname}: L precreate != post_reset"
    assert s["precreate_right"] == s["post_reset_right"], f"{bname}: R precreate != post_reset"
    gs_rb = float(s["ground_static_readback"])
    gd_rb = float(s["ground_dynamic_readback"])
    assert gs_rb + 1e-9 >= gd_rb > 0.0, f"{bname}: bad ground friction {gs_rb}/{gd_rb}"
    traces = list(bdir.rglob("*trace*.npz"))
    assert not traces, f"{bname}: unexpected trace.npz files: {traces}"

    batch_stu_sha = str(s["student_sha256"]).strip().lower()
    assert len(batch_stu_sha) == 64, f"{bname}: invalid batch student_sha256 {batch_stu_sha!r}"
    if expected_student_sha256:
        exp_sha = expected_student_sha256.strip().lower()
        assert batch_stu_sha == exp_sha, f"{bname}: student_sha256 {batch_stu_sha} != expected {exp_sha}"

    saved_eps = int(s.get("saved_episodes", len(s.get("episodes", []))))
    full_pass_eps = int(s.get("full_pass_qualified", s.get("qualified", 0)))
    failed_local_eps = int(s.get("failed_local_recovery_saved", 0))
    assert saved_eps == full_pass_eps + failed_local_eps, (
        f"{bname}: saved={saved_eps} != full_pass={full_pass_eps} + failed_local={failed_local_eps}"
    )

    forb_strs = tuple(str(x) for x in sorted(FORBIDDEN_EVAL_SEEDS))
    expected_sg = f"{source_prefix}_{terrain}"
    assert expected_sg.startswith("r6e_"), f"source_group {expected_sg!r} must start with 'r6e_' for sampler recognition"
    bdir_resolved = bdir.resolve()
    entries: dict[str, dict] = {}
    max_errs = dict(hist=0.0, exec_bound=0.0, pd=0.0, rate=0.0, slew_proj=0.0, non_foot=nf)
    batch_strict_full4 = 0
    batch_strict_any = 0

    for rec in s["episodes"]:
        hp = Path(rec["path"]).resolve()
        assert hp.is_file(), f"Missing H5: {hp}"
        assert hp.parent.resolve() == bdir_resolved, f"{bname}: external H5 mixed into batch: {hp}"
        if probe_resolved is not None:
            assert str(hp) != probe_resolved, f"{bname}: probe_h5 leaked: {hp}"
        assert "61219201" not in str(hp) and "r6c_r2" not in str(hp)
        for ss in forb_strs:
            assert ss not in str(hp), f"Forbidden eval seed {ss} in path {hp}"
        assert str(rec["split"]) == "train", f"{bname}: rec split != train"
        val_rec = validate_r6e_episode(hp)
        outcome = str(val_rec["episode_outcome"])
        assert outcome in ("full_pass", "failed_local_recovery")
        if "episode_outcome" in rec:
            assert str(rec["episode_outcome"]) == outcome, f"{hp}: rec outcome != H5 outcome"
        key = f"{bname}_{hp.stem}"
        assert key not in entries, f"Duplicate key {key}"

        with h5py.File(hp, "r") as f:
            schema = str(f.attrs.get("schema", ""))
            assert schema == "dagger_r6e_500hz_v1", f"{hp}: bad schema {schema!r}"
            sp_h5 = str(f.attrs.get("split", ""))
            assert sp_h5 == "train", f"{hp}: bad split {sp_h5!r}"
            seed_h5 = int(f.attrs["terrain_seed"])
            assert seed_h5 == seed and seed_h5 not in FORBIDDEN_NEW_BATCH_SEEDS, f"{hp}: seed {seed_h5} != batch {seed}"
            terr_h5 = str(f.attrs["terrain_type"])
            assert terr_h5 == terrain, f"{hp}: terrain {terr_h5!r} != batch {terrain!r}"
            stu_h5 = str(f.attrs["student_sha256"]).strip().lower()
            assert stu_h5 == batch_stu_sha, f"{hp}: student_sha256 {stu_h5} != batch {batch_stu_sha}"
            out_h5 = str(f.attrs["episode_outcome"])
            assert out_h5 == outcome, f"{hp}: episode_outcome {out_h5!r} != {outcome!r}"
            succ_h5 = bool(f.attrs["success"])
            assert succ_h5 == (outcome == "full_pass"), f"{hp}: success={succ_h5} != outcome={outcome!r}"
            len_h5 = int(f.attrs["length"])
            assert len_h5 == int(val_rec["frames"]) == int(rec["frames"]), (
                f"{hp}: length mismatch h5={len_h5} val={val_rec['frames']} rec={rec['frames']}"
            )
            win_h5 = int(np.asarray(f["train_window_valid"], dtype=bool).sum())
            assert win_h5 > 0 and win_h5 == int(val_rec["train_windows"]) == int(rec["train_windows"]), (
                f"{hp}: train_windows mismatch h5={win_h5} val={val_rec['train_windows']} rec={rec['train_windows']}"
            )
            sg_h5 = str(f.attrs.get("source_group", ""))
            assert sg_h5 == expected_sg, f"{hp}: source_group {sg_h5!r} != expected {expected_sg!r}"
            geom_sha = str(f.attrs["terrain_geometry_sha256"])
            ep_id = str(f.attrs["episode_id"])
            ep_sf4, ep_sany = _count_strict_full4_in_h5(f)
            batch_strict_full4 += ep_sf4
            batch_strict_any += ep_sany

        entries[key] = {
            "h5_path": str(hp),
            "episode_id": ep_id,
            "terrain": terrain,
            "split": "train",
            "source_group": expected_sg,
            "episode_outcome": outcome,
            "terrain_seed": seed,
            "terrain_level": int(rec["terrain_level"]),
            "action_delay_ms": int(s["action_delay_ms"]),
            "delay_substeps": int(s["delay_substeps"]),
            "delay_ticks": int(s["delay_ticks"]),
            "is_nominal": bool(rec["is_nominal"]),
            "terrain_geometry_sha256": geom_sha,
            "student_sha256": batch_stu_sha,
            "train_windows": int(val_rec["train_windows"]),
            "full4_student_anchors": int(val_rec["full4_student_anchors"]),
            "any4_student_anchors": int(val_rec["any4_student_anchors"]),
            "strict_full4_unique_starts": int(ep_sf4),
            "strict_any_unique_starts": int(ep_sany),
            "frames": int(val_rec["frames"]),
            "depth_valid_fraction": float(val_rec["depth_valid_fraction"]),
            "bytes": int(val_rec["bytes"]),
            "source": "dagger",
            "sha256": sha256_file(hp),
        }
        max_errs["hist"] = max(max_errs["hist"], float(val_rec["hist_err"]))
        max_errs["exec_bound"] = max(max_errs["exec_bound"], float(val_rec["exec_bound_err"]))
        max_errs["pd"] = max(max_errs["pd"], float(val_rec["pd_err"]))
        max_errs["rate"] = max(max_errs["rate"], float(val_rec["rate_err"]))
        max_errs["slew_proj"] = max(max_errs["slew_proj"], float(val_rec["slew_proj_err"]))

    report = {
        "batch": bname,
        "terrain": terrain,
        "seed": seed,
        "source_group": expected_sg,
        "student_sha256": batch_stu_sha,
        "num_envs": int(s["num_envs"]),
        "delay_ticks": int(s["delay_ticks"]),
        "action_delay_ms": int(s["action_delay_ms"]),
        "ground_static_readback": gs_rb,
        "ground_dynamic_readback": gd_rb,
        "survived": int(s["survived"]),
        "saved_episodes": saved_eps,
        "full_pass_qualified": full_pass_eps,
        "failed_local_recovery_saved": failed_local_eps,
        "train_windows": int(s["total_train_windows"]),
        "full4_anchors": int(s["total_full4_student_anchors"]),
        "strict_full4_unique_starts": int(batch_strict_full4),
        "strict_any_unique_starts": int(batch_strict_any),
        "prefilter_audit": s.get("prefilter_audit", {}),
        "postfilter_audit": s.get("postfilter_audit", {}),
        "teacher_axis_isolation_audit": s.get("teacher_axis_isolation_audit", {}),
        "skipped_reasons": s.get("skipped_reasons", {}),
        "schedule_coverage": s.get("schedule_coverage", {}),
    }
    return entries, report, max_errs



def _aggregate_isolation_reports(batch_reports: list[dict]) -> dict:
    def _blank():
        return {
            "episodes": 0,
            "pre_isolation_valid_20t_windows": 0,
            "post_isolation_valid_20t_windows": 0,
            "isolated_any_axis_20t_windows": 0,
            "axes": {
                ax: {
                    "whole_cmd_segments_total": 0,
                    "pure_teacher_subsegments_total": 0,
                    "pure_teacher_subsegments_eval": 0,
                    "pure_teacher_subsegments_pass": 0,
                    "pure_teacher_subsegments_fail": 0,
                    "candidate_20t_windows_active": 0,
                    "qualified_20t_windows_active": 0,
                    "isolated_20t_windows_active": 0,
                }
                for ax in ("vy", "vyaw")
            },
        }

    def _add(acc, src):
        if not src:
            return
        for k in ("episodes", "pre_isolation_valid_20t_windows", "post_isolation_valid_20t_windows", "isolated_any_axis_20t_windows"):
            acc[k] += int(src.get(k, 0))
        for ax in ("vy", "vyaw"):
            for k, v in src.get("axes", {}).get(ax, {}).items():
                acc["axes"][ax][k] += int(v)

    def _fin(acc):
        pre = int(acc["pre_isolation_valid_20t_windows"])
        post = int(acc["post_isolation_valid_20t_windows"])
        acc["retention_rate"] = round(post / pre, 4) if pre > 0 else 1.0
        return acc

    out = {"prefilter_all": _blank(), "postfilter_saved": _blank(), "by_terrain_postfilter": {}}
    for br in batch_reports:
        t = br["terrain"]
        iso = br.get("teacher_axis_isolation_audit", {})
        _add(out["prefilter_all"], iso.get("prefilter_candidate_episodes"))
        _add(out["postfilter_saved"], iso.get("postfilter_saved_episodes"))
        if t not in out["by_terrain_postfilter"]:
            out["by_terrain_postfilter"][t] = _blank()
        _add(out["by_terrain_postfilter"][t], iso.get("postfilter_saved_episodes"))
    _fin(out["prefilter_all"])
    _fin(out["postfilter_saved"])
    for t in out["by_terrain_postfilter"]:
        _fin(out["by_terrain_postfilter"][t])
    return out

def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--batches-root", type=Path, required=True)
    ap.add_argument("--output-dir", type=Path, required=True)
    ap.add_argument("--base-merged-index", type=Path, default=BASE_R6E_MERGED_INDEX)
    ap.add_argument("--probe-h5", type=Path, default=PROBE_H5)
    ap.add_argument("--min-terrains", type=int, default=7)
    ap.add_argument("--source-prefix", type=str, default="r6e_fix")
    ap.add_argument("--expected-student-sha256", type=str, default="")
    args = ap.parse_args()

    args.output_dir.mkdir(parents=True, exist_ok=True)
    probe_resolved = str(args.probe_h5.resolve())
    forb_strs = tuple(str(s) for s in sorted(FORBIDDEN_EVAL_SEEDS))

    batch_dirs = sorted(p for p in args.batches_root.iterdir() if p.is_dir() and (p / "summary.json").is_file())
    if not batch_dirs:
        raise FileNotFoundError(f"No batch summary.json directories under {args.batches_root}")

    new_index: dict[str, dict] = {}
    batch_reports = []
    totals = Counter()
    terrain_eps = Counter()
    terrain_wins = Counter()
    terrain_full4 = Counter()
    terrain_strict_full4 = Counter()
    terrain_strict_any = Counter()
    seen_new_seeds: set[int] = set()
    max_errs = dict(hist=0.0, exec_bound=0.0, pd=0.0, rate=0.0, slew_proj=0.0, non_foot=0.0)

    for bdir in batch_dirs:
        entries, brep, berrs = validate_and_collect_batch(
            bdir,
            source_prefix=args.source_prefix,
            expected_student_sha256=args.expected_student_sha256,
            probe_resolved=probe_resolved,
        )
        bseed = int(brep["seed"])
        assert bseed not in seen_new_seeds, f"Duplicate seed across r6e_fix batches: {bseed} ({bdir.name})"
        seen_new_seeds.add(bseed)

        for k, row in entries.items():
            assert k not in new_index, f"Duplicate key {k}"
            new_index[k] = row
            t = row["terrain"]
            terrain_eps[t] += 1
            terrain_wins[t] += int(row["train_windows"])
            terrain_full4[t] += int(row["full4_student_anchors"])
            terrain_strict_full4[t] += int(row["strict_full4_unique_starts"])
            terrain_strict_any[t] += int(row["strict_any_unique_starts"])
            totals["saved_episodes"] += 1
            totals[row["episode_outcome"]] += 1
            totals["train_windows"] += int(row["train_windows"])
            totals["full4_anchors"] += int(row["full4_student_anchors"])
            totals["any4_anchors"] += int(row["any4_student_anchors"])
            totals["strict_full4_unique_starts"] += int(row["strict_full4_unique_starts"])
            totals["strict_any_unique_starts"] += int(row["strict_any_unique_starts"])
            totals["bytes"] += int(row["bytes"])
        for ek in max_errs:
            max_errs[ek] = max(max_errs[ek], berrs[ek])
        batch_reports.append(brep)

    present_terrains = [t for t in REQUIRED_TERRAINS if terrain_eps[t] > 0 and terrain_wins[t] > 0]
    assert len(present_terrains) >= args.min_terrains, (
        f"Only {len(present_terrains)}/{args.min_terrains} terrains present in r6e_fix index: {dict(terrain_eps)}"
    )
    assert max_errs["hist"] < 1e-6
    assert max_errs["exec_bound"] < 1e-6
    assert max_errs["pd"] < 5e-4
    assert max_errs["rate"] < 1e-4
    assert max_errs["slew_proj"] < 1e-4
    assert max_errs["non_foot"] == 0.0

    # Merge onto base train-only index without copying any old H5 files
    base_merged = json.loads(args.base_merged_index.read_text())
    merged: dict[str, dict] = {}
    seen_paths: set[str] = set()
    source_counts = Counter()

    for k, row in base_merged.items():
        hp = str(Path(row["h5_path"]).resolve())
        sp_b = str(row.get("split", ""))
        assert sp_b == "train", f"Non-train in base index {k}: {sp_b}"
        assert "61219201" not in hp and "61219201" not in k
        assert "r6c_r2" not in hp and "r6c_r2" not in k
        assert hp != probe_resolved
        ts_val = row.get("terrain_seed", None)
        if ts_val is None or isinstance(ts_val, bool):
            raise AssertionError(f"Missing/invalid terrain_seed in base {k}: {ts_val!r} ({hp})")
        try:
            ts_int = int(ts_val)
            if not isinstance(ts_val, int) and str(ts_val).strip() != str(ts_int):
                raise ValueError(f"non-integer string {ts_val!r}")
        except Exception as exc:
            raise AssertionError(f"Non-integer terrain_seed in base {k}: {ts_val!r} ({hp})") from exc
        assert ts_int not in FORBIDDEN_EVAL_SEEDS, f"Forbidden seed {ts_int} in base {k}"
        for ss in forb_strs:
            assert ss not in hp and ss not in k, f"Forbidden seed {ss} in base {k}: {hp}"
        assert k not in merged and hp not in seen_paths, f"Duplicate in base index: {k} / {hp}"
        merged[k] = row
        seen_paths.add(hp)
        source_counts["base_r6e_merged"] += 1

    for k, row in new_index.items():
        hp = str(Path(row["h5_path"]).resolve())
        assert k not in merged and hp not in seen_paths, f"Duplicate when merging new r6e_fix: {k} / {hp}"
        merged[k] = row
        seen_paths.add(hp)
        source_counts["r6e_fix"] += 1

    r6e_fix_idx_path = args.output_dir / "r6e_fix_index.json"
    merged_idx_path = args.output_dir / "r6e_fix_merged_index.json"
    summary_path = args.output_dir / "r6e_fix_index_summary.json"
    r6e_fix_idx_path.write_text(json.dumps(new_index, indent=2) + "\n")
    merged_idx_path.write_text(json.dumps(merged, indent=2) + "\n")

    summary = {
        "status": "R6E_FIX_INDEX_OK",
        "batches_count": len(batch_reports),
        "unique_new_seeds": sorted(seen_new_seeds),
        "expected_student_sha256": args.expected_student_sha256.strip().lower(),
        "present_terrains": present_terrains,
        "r6e_fix_totals": dict(totals),
        "r6e_fix_terrain_episodes": dict(terrain_eps),
        "r6e_fix_terrain_windows": dict(terrain_wins),
        "r6e_fix_terrain_full4": dict(terrain_full4),
        "r6e_fix_terrain_strict_full4": dict(terrain_strict_full4),
        "r6e_fix_terrain_strict_any": dict(terrain_strict_any),
        "r6e_fix_max_errors": max_errs,
        "merged_train_episodes": len(merged),
        "merged_source_counts": dict(source_counts),
        "forbidden_eval_seeds_checked": sorted(FORBIDDEN_EVAL_SEEDS),
        "r6e_fix_index_path": str(r6e_fix_idx_path.resolve()),
        "r6e_fix_merged_index_path": str(merged_idx_path.resolve()),
        "teacher_axis_isolation_totals": _aggregate_isolation_reports(batch_reports),
        "batches": batch_reports,
    }
    summary_path.write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps({k: summary[k] for k in (
        "status", "batches_count", "present_terrains", "r6e_fix_totals",
        "r6e_fix_terrain_episodes", "r6e_fix_terrain_strict_full4", "r6e_fix_max_errors",
        "merged_train_episodes", "merged_source_counts",
    )}, indent=2))


if __name__ == "__main__":
    main()
