"""Build r6d_index.json, r6d_merged_index.json (train-only), and r6d_collection_report.json."""

from __future__ import annotations

from collections import Counter
import hashlib
import json
from pathlib import Path

import h5py

R6D_DATA = Path("/data/g1_stairs_work/r6_allterrain_20261219/r6d/datasets")
BASE_INDEX = Path("/data/g1_stairs_work/multiskill_20261206/datasets/phase2_raw/dataset_index.json")
EXTRA_INDEX = Path("/data/g1_stairs_work/multiskill_20261206/datasets/dagger_r5/extra_merged_r5_index.json")
R6B_MERGED_INDEX = Path("/data/g1_stairs_work/r6_allterrain_20261219/r6b/datasets/r6b_merged_index.json")
PROBE_H5 = Path("/data/g1_stairs_work/g1_waist_d455_20261201/flat_clean_81301/episode_000.h5")

EXPECTED_BATCHES = (
    "stairs_down_r6d_d5_s61220101",
    "stairs_down_r6d_d6_s61220102",
    "stairs_up_r6d_d5_s61220103",
    "slopes_r6d_d5_s61220104",
    "gap_r6d_d4_s61220105",
    "low_platforms_r6d_d4_s61220106",
    "stepping_stones_r6d_d6_s61220107",
    "flat_r6d_d5_s61220108",
)


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def main() -> None:
    probe_resolved = str(PROBE_H5.resolve())
    r6d_index: dict[str, dict] = {}
    batch_reports = []
    totals = Counter()
    max_errs = dict(hist=0.0, exec_bound=0.0, pd=0.0, rate=0.0, slew_proj=0.0, non_foot=0.0)

    for bname in EXPECTED_BATCHES:
        bdir = R6D_DATA / bname
        spath = bdir / "summary.json"
        if not spath.is_file():
            raise FileNotFoundError(f"Missing batch summary: {spath}")
        s = json.loads(spath.read_text())
        assert int(s["stand_bad"]) == 0, f"{bname}: stand_bad={s['stand_bad']}"
        assert int(s["qualified"]) > 0, f"{bname}: qualified == 0"
        assert int(s["total_full4_student_anchors"]) > 0, f"{bname}: total_full4_student_anchors == 0"
        assert float(s["non_foot_max_diff"]) == 0.0, f"{bname}: non_foot_max_diff={s['non_foot_max_diff']}"
        assert s["precreate_left"] == s["post_reset_left"], f"{bname}: L precreate != post_reset"
        assert s["precreate_right"] == s["post_reset_right"], f"{bname}: R precreate != post_reset"
        assert float(s["ground_static_readback"]) + 1e-9 >= float(s["ground_dynamic_readback"]) > 0.0

        from_st = Counter()
        recovered = 0
        from_st_total = 0
        post_valid_until_reentry = Counter()

        for rec in s["episodes"]:
            hp = Path(rec["path"]).resolve()
            assert hp.is_file(), f"Missing H5: {hp}"
            assert str(hp) != probe_resolved
            assert "61219201" not in str(hp) and "r6c_r2" not in str(hp)
            assert rec["split"] == "train"
            key = f"{bname}_{hp.stem}"
            assert key not in r6d_index, f"Duplicate key {key}"
            with h5py.File(hp, "r") as f:
                assert str(f.attrs["split"]) == "train"
                geom_sha = str(f.attrs["terrain_geometry_sha256"])
                ep_id = str(f.attrs["episode_id"])
                evs = json.loads(str(f.attrs.get("trigger_events_json", "[]")))
                for ev in evs:
                    if ev.get("event_kind") == "from_student":
                        rsn = str(ev.get("reason", "unknown"))
                        from_st[rsn] += 1
                        from_st_total += 1
                        if ev.get("recovered_to_student"):
                            recovered += 1
                        post_valid_until_reentry[rsn] += int(ev.get("post_valid_teacher_windows_until_student_reentry", 0))
            r6d_index[key] = {
                "h5_path": str(hp),
                "episode_id": ep_id,
                "terrain": str(s["terrain"]),
                "split": "train",
                "source_group": f"r6d_{s['terrain']}",
                "terrain_seed": int(s["seed"]),
                "terrain_level": int(rec["terrain_level"]),
                "action_delay_ms": int(s["action_delay_ms"]),
                "delay_substeps": int(s["delay_substeps"]),
                "delay_ticks": int(s["delay_ticks"]),
                "is_nominal": bool(rec["is_nominal"]),
                "terrain_geometry_sha256": geom_sha,
                "train_windows": int(rec["train_windows"]),
                "full4_student_anchors": int(rec["full4_student_anchors"]),
                "any4_student_anchors": int(rec["any4_student_anchors"]),
                "frames": int(rec["frames"]),
                "depth_valid_fraction": float(rec["depth_valid_fraction"]),
                "bytes": int(rec["bytes"]),
                "source": "dagger",
                "sha256": sha256_file(hp),
            }

        max_errs["hist"] = max(max_errs["hist"], float(s["max_hist_err"]))
        max_errs["exec_bound"] = max(max_errs["exec_bound"], float(s["max_exec_bound_err"]))
        max_errs["pd"] = max(max_errs["pd"], float(s["max_pd_err"]))
        max_errs["rate"] = max(max_errs["rate"], float(s["max_rate_err"]))
        max_errs["slew_proj"] = max(max_errs["slew_proj"], float(s["max_slew_proj_err"]))
        max_errs["non_foot"] = max(max_errs["non_foot"], float(s["non_foot_max_diff"]))

        totals["num_envs"] += int(s["num_envs"])
        totals["survived"] += int(s["survived"])
        totals["qualified"] += int(s["qualified"])
        totals["nominal_qualified"] += int(s["nominal_qualified"])
        totals["dr_qualified"] += int(s["dr_qualified"])
        totals["train_windows"] += int(s["total_train_windows"])
        totals["full4_anchors"] += int(s["total_full4_student_anchors"])
        totals["any4_anchors"] += int(s["total_any4_student_anchors"])
        totals["bytes"] += int(s["total_bytes"])
        totals["from_student_total"] += from_st_total
        totals["from_student_recovered"] += recovered

        batch_reports.append({
            "batch": bname,
            "terrain": s["terrain"],
            "seed": int(s["seed"]),
            "num_envs": int(s["num_envs"]),
            "levels": s["levels"],
            "delay_ticks": int(s["delay_ticks"]),
            "action_delay_ms": int(s["action_delay_ms"]),
            "ground_static_readback": float(s["ground_static_readback"]),
            "ground_dynamic_readback": float(s["ground_dynamic_readback"]),
            "survived": int(s["survived"]),
            "qualified": int(s["qualified"]),
            "nominal_qualified": int(s["nominal_qualified"]),
            "dr_qualified": int(s["dr_qualified"]),
            "train_windows": int(s["total_train_windows"]),
            "full4_anchors": int(s["total_full4_student_anchors"]),
            "any4_anchors": int(s["total_any4_student_anchors"]),
            "full4_pct_of_windows": round(100.0 * float(s["full4_frac_of_windows"]), 2),
            "mean_student_exec_frac": round(float(s["mean_student_exec_frac"]), 4),
            "from_student_triggers": dict(from_st),
            "from_student_recovered": int(recovered),
            "from_student_total": int(from_st_total),
            "post_valid_teacher_windows_until_reentry": dict(post_valid_until_reentry),
            "max_hist_err": float(s["max_hist_err"]),
            "max_exec_bound_err": float(s["max_exec_bound_err"]),
            "max_pd_err": float(s["max_pd_err"]),
            "max_rate_err": float(s["max_rate_err"]),
            "max_slew_proj_err": float(s["max_slew_proj_err"]),
            "non_foot_max_diff": float(s["non_foot_max_diff"]),
            "stand_bad": int(s["stand_bad"]),
            "precreate_eq_postreset": True,
            "bytes": int(s["total_bytes"]),
            "elapsed_s": float(s["elapsed_s"]),
            "skipped_reasons": s["skipped_reasons"],
        })

    # Merge train-only indices: base + dagger_r5 + r6b_merged (r6_sim2real_dr + r6b_stairs_down) + r6d
    merged: dict[str, dict] = {}
    seen_paths: set[str] = set()
    val_paths: set[str] = set()
    source_counts = Counter()
    excluded_non_train = Counter()

    for label, ipath in (
        ("phase2_raw", BASE_INDEX),
        ("dagger_r5", EXTRA_INDEX),
        ("r6b_merged", R6B_MERGED_INDEX),
    ):
        sub = json.loads(ipath.read_text())
        for k, row in sub.items():
            hp = str(Path(row["h5_path"]).resolve())
            assert "61219201" not in hp and "61219201" not in k
            assert "r6c_r2" not in hp and "r6c_r2" not in k
            sp = str(row.get("split", ""))
            if sp != "train":
                excluded_non_train[f"{label}:{sp}"] += 1
                if sp == "val":
                    val_paths.add(hp)
                continue
            assert hp != probe_resolved, f"probe_h5 leaked in {label}:{k}"
            assert k not in merged, f"Key collision {k} in {label}"
            assert hp not in seen_paths, f"Duplicate path {hp} in {label}"
            merged[k] = row
            seen_paths.add(hp)
            source_counts[label] += 1

    for k, row in r6d_index.items():
        hp = str(Path(row["h5_path"]).resolve())
        assert k not in merged, f"Key collision {k} in r6d"
        assert hp not in seen_paths, f"Duplicate path {hp} in r6d"
        assert hp not in val_paths, f"Val path collision {hp}"
        merged[k] = row
        seen_paths.add(hp)
        source_counts["r6d"] += 1

    assert not (seen_paths & val_paths)
    assert max_errs["hist"] < 1e-6
    assert max_errs["exec_bound"] < 1e-6
    assert max_errs["pd"] < 5e-4
    assert max_errs["rate"] < 1e-4
    assert max_errs["slew_proj"] < 1e-4
    assert max_errs["non_foot"] == 0.0

    (R6D_DATA / "r6d_index.json").write_text(json.dumps(r6d_index, indent=2) + "\n")
    (R6D_DATA / "r6d_merged_index.json").write_text(json.dumps(merged, indent=2) + "\n")
    report = {
        "status": "R6D_COLLECTION_OK",
        "r6d_batches": len(batch_reports),
        "r6d_totals": dict(totals),
        "r6d_max_errors": max_errs,
        "merged_train_episodes": len(merged),
        "merged_source_counts": dict(source_counts),
        "excluded_non_train": dict(excluded_non_train),
        "val_overlap_count": 0,
        "probe_h5_excluded": True,
        "purged_61219201_count": 0,
        "excluded_r6c_r2_count": 0,
        "batches": batch_reports,
    }
    (R6D_DATA / "r6d_collection_report.json").write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps({
        "status": report["status"],
        "r6d_batches": report["r6d_batches"],
        "r6d_totals": report["r6d_totals"],
        "r6d_max_errors": report["r6d_max_errors"],
        "merged_train_episodes": report["merged_train_episodes"],
        "merged_source_counts": report["merged_source_counts"],
        "excluded_non_train": report["excluded_non_train"],
    }, indent=2))


if __name__ == "__main__":
    main()
