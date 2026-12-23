"""Paired & 3-way counterfactual vy frozen s400 vs teacher command-response diagnostic driver (NO trace.npz).

Runs collect_r6e_fix.py in isolated subprocesses with identical seed, terrain,
pre-create foot friction, and 500 Hz onboard harness. In default "counterfactual_vy"
mode, executes 3 schedules (cf_vy_pos, cf_vy_zero, cf_vy_neg) x 2 actors
(teacher_only, student_only) = 6 runs, keeping vx and vyaw strictly identical per
(tick, env) and asserting group-key consistency with (schedule_kind, actor_mode),
terrain/seed consistency across runs and against expected values, exact env ID
uniqueness/completeness/order (0..num_envs-1), init_state_sha256, checkpoint SHAs,
row counts, actor switching, actual command match, and zero vy/vyaw confounding.

Separates pure-lateral zero-command standing (cf_pure_lat_* under cf_vy_zero) as
a static negative control judged by survival & drift (NOT lateral failure; keeps
original flat_qualified untouched), and reports both per-segment and full-episode
statistics.
"""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import shutil
import subprocess
from typing import Any

RUN_SH = "/data/g1_stairs_work/multiskill_20261206/scripts/run_3090_data.sh"
PYBIN = "/data/g1_stairs_work/hsgym/bin/python3"
COLLECT_FIX = "/data/g1_stairs_work/r6_allterrain_20261219/r6e_fix/scripts/collect_r6e_fix.py"
DEFAULT_S400_CKPT = "/data/g1_stairs_work/r6_allterrain_20261219/r6d/train_p10_s400_v2/student_final.pt"
DEFAULT_S400_SHA256 = "f01ec85b8a72c87e3f44cb671fab45231254a71e67b9d82c1bbcbb1c15e44546"
TERRAIN_CHOICES = (
    "flat",
    "stairs_down",
    "stairs_up",
    "slopes",
    "gap",
    "low_platforms",
    "stepping_stones_columns",
)
CF_SCHEDULES = ("cf_vy_pos", "cf_vy_zero", "cf_vy_neg")
ACTORS = ("teacher_only", "student_only")


def _summarize_segments(rows: list[dict[str, Any]], *, axis: str) -> dict[str, Any]:
    segs = []
    for r in rows:
        for s in r.get("segments", []):
            if s.get("axis") == axis:
                segs.append(s)
    if not segs:
        return {"count": 0}
    n = len(segs)
    by_window: dict[str, list[dict[str, Any]]] = {}
    for s in segs:
        wk = f"{int(s['lo'])}..{int(s['hi'])}"
        by_window.setdefault(wk, []).append(s)
    win_summary = {}
    for wk, wsegs in sorted(by_window.items()):
        wn = len(wsegs)
        win_summary[wk] = {
            "count": wn,
            "mean_req": round(sum(float(x["req"]) for x in wsegs) / wn, 4),
            "mean_act": round(sum(float(x["act"]) for x in wsegs) / wn, 4),
            "mean_ratio": round(sum(float(x["ratio"]) for x in wsegs) / wn, 4),
            "sign_ok": int(sum(1 for x in wsegs if bool(x.get("sign_ok")))),
            "pass_35": int(sum(1 for x in wsegs if bool(x.get("pass_35")))),
            "mean_vel_mae": round(sum(float(x["vel_mae"]) for x in wsegs) / wn, 4),
        }
    return {
        "count": n,
        "mean_req": round(sum(float(x["req"]) for x in segs) / n, 4),
        "mean_act": round(sum(float(x["act"]) for x in segs) / n, 4),
        "mean_ratio": round(sum(float(x["ratio"]) for x in segs) / n, 4),
        "sign_ok": int(sum(1 for x in segs if bool(x.get("sign_ok")))),
        "sign_ok_frac": round(sum(1 for x in segs if bool(x.get("sign_ok"))) / n, 4),
        "pass_35": int(sum(1 for x in segs if bool(x.get("pass_35")))),
        "pass_35_frac": round(sum(1 for x in segs if bool(x.get("pass_35"))) / n, 4),
        "mean_vel_mae": round(sum(float(x["vel_mae"]) for x in segs) / n, 4),
        "by_window": win_summary,
    }


def _summarize_static_negative_control(pure_lat_triplets: list[dict[str, Any]]) -> dict[str, Any]:
    """Pure-lateral cf_vy_zero runs are full-episode standing; evaluate by survival & drift only."""
    out: dict[str, Any] = {
        "note": (
            "cf_pure_lat_* under cf_vy_zero has all-zero commands (stand=1.0 throughout); "
            "flat_qualified=False is expected and NOT counted as lateral failure."
        ),
        "count": len(pure_lat_triplets),
        "envs": [int(t["env"]) for t in pure_lat_triplets],
    }
    for actor_key in ("teacher", "s400"):
        zrows = [t[actor_key]["zero"] for t in pure_lat_triplets]
        n = max(1, len(zrows))
        abs_dx = [abs(float(r["actual_body_dx"])) for r in zrows]
        abs_dy = [abs(float(r["actual_body_dy"])) for r in zrows]
        abs_dyaw = [abs(float(r["actual_body_dyaw"])) for r in zrows]
        surv = sum(1 for r in zrows if bool(r["survived"]))
        drift_ok = sum(
            1 for r in zrows
            if bool(r["survived"])
            and abs(float(r["actual_body_dx"])) <= 0.15
            and abs(float(r["actual_body_dy"])) <= 0.15
            and abs(float(r["actual_body_dyaw"])) <= 0.20
        )
        out[actor_key] = {
            "survived": int(surv),
            "static_drift_ok": int(drift_ok),
            "mean_abs_body_dx": round(sum(abs_dx) / n, 5) if zrows else 0.0,
            "max_abs_body_dx": round(max(abs_dx), 5) if zrows else 0.0,
            "mean_abs_body_dy": round(sum(abs_dy) / n, 5) if zrows else 0.0,
            "max_abs_body_dy": round(max(abs_dy), 5) if zrows else 0.0,
            "mean_abs_body_dyaw": round(sum(abs_dyaw) / n, 5) if zrows else 0.0,
            "max_abs_body_dyaw": round(max(abs_dyaw), 5) if zrows else 0.0,
            "per_env": [
                {
                    "env": int(r["env"]),
                    "profile": r["profile"],
                    "survived": bool(r["survived"]),
                    "actual_body_dx": float(r["actual_body_dx"]),
                    "actual_body_dy": float(r["actual_body_dy"]),
                    "actual_body_dyaw": float(r["actual_body_dyaw"]),
                    "flat_qualified_raw": r.get("flat_qualified"),
                }
                for r in zrows
            ],
        }
    return out


def _summarize_triplet_subset(triplets: list[dict[str, Any]], *, label: str) -> dict[str, Any]:
    """Summarize both full-episode and per-segment counterfactual vy responses."""
    out: dict[str, Any] = {"subset": label, "count": len(triplets)}
    for actor_key in ("teacher", "s400"):
        pos_rows = [t[actor_key]["pos"] for t in triplets]
        zero_rows = [t[actor_key]["zero"] for t in triplets]
        neg_rows = [t[actor_key]["neg"] for t in triplets]
        pos_deltas = [float(t[actor_key]["delta_dy_pos_minus_zero"]) for t in triplets]
        neg_deltas = [float(t[actor_key]["delta_dy_neg_minus_zero"]) for t in triplets]
        pos_dy = [float(r["actual_body_dy"]) for r in pos_rows]
        zero_dy = [float(r["actual_body_dy"]) for r in zero_rows]
        neg_dy = [float(r["actual_body_dy"]) for r in neg_rows]
        n = max(1, len(triplets))
        pos_sign_ok = sum(1 for d in pos_deltas if d > 0.05)
        neg_sign_ok = sum(1 for d in neg_deltas if d < -0.05)
        both_sign_ok = sum(1 for dp, dn in zip(pos_deltas, neg_deltas) if dp > 0.05 and dn < -0.05)
        out[actor_key] = {
            "full_episode": {
                "survived_pos": int(sum(1 for r in pos_rows if bool(r["survived"]))),
                "survived_zero": int(sum(1 for r in zero_rows if bool(r["survived"]))),
                "survived_neg": int(sum(1 for r in neg_rows if bool(r["survived"]))),
                "flat_qualified_pos": int(sum(1 for r in pos_rows if r.get("flat_qualified") is True)),
                "flat_qualified_zero": int(sum(1 for r in zero_rows if r.get("flat_qualified") is True)),
                "flat_qualified_neg": int(sum(1 for r in neg_rows if r.get("flat_qualified") is True)),
                "mean_body_dy_pos": round(sum(pos_dy) / n, 5) if triplets else 0.0,
                "mean_body_dy_zero": round(sum(zero_dy) / n, 5) if triplets else 0.0,
                "mean_body_dy_neg": round(sum(neg_dy) / n, 5) if triplets else 0.0,
                "mean_delta_dy_pos_minus_zero": round(sum(pos_deltas) / n, 5) if triplets else 0.0,
                "mean_delta_dy_neg_minus_zero": round(sum(neg_deltas) / n, 5) if triplets else 0.0,
                "min_delta_dy_pos_minus_zero": round(min(pos_deltas), 5) if triplets else 0.0,
                "max_delta_dy_neg_minus_zero": round(max(neg_deltas), 5) if triplets else 0.0,
                "pos_sign_ok_gt_0p05m": int(pos_sign_ok),
                "neg_sign_ok_lt_m0p05m": int(neg_sign_ok),
                "both_sign_ok": int(both_sign_ok),
                "both_sign_ok_frac": round(both_sign_ok / n, 4) if triplets else 0.0,
            },
            "per_segment": {
                "vy_pos_arm": _summarize_segments(pos_rows, axis="vy"),
                "vy_neg_arm": _summarize_segments(neg_rows, axis="vy"),
                "vx_pos_arm": _summarize_segments(pos_rows, axis="vx"),
                "vx_zero_arm": _summarize_segments(zero_rows, axis="vx"),
                "vx_neg_arm": _summarize_segments(neg_rows, axis="vx"),
                "vyaw_pos_arm": _summarize_segments(pos_rows, axis="vyaw"),
                "vyaw_zero_arm": _summarize_segments(zero_rows, axis="vyaw"),
                "vyaw_neg_arm": _summarize_segments(neg_rows, axis="vyaw"),
            },
        }
    return out


def verify_and_assemble_diag(
    runs: dict[str, dict[str, Any]],
    *,
    schedule_kind: str,
    num_envs: int,
    expected_terrain: str | None = None,
    expected_seed: int | None = None,
    expected_student_sha256: str | None = None,
    expected_teacher_sha256: str | None = None,
    min_student_exec_frac: float = 0.85,
) -> dict[str, Any]:
    """Pure-Python validator & assembler for diagnostic outputs (CPU unit-testable)."""
    expected_pairs = (
        [(sk, ac) for sk in CF_SCHEDULES for ac in ACTORS]
        if schedule_kind == "counterfactual_vy"
        else [(schedule_kind, ac) for ac in ACTORS]
    )
    expected_keys = [f"{sk}__{ac}" for sk, ac in expected_pairs]
    missing = [k for k in expected_keys if k not in runs]
    assert not missing, f"Missing diagnostic runs: {missing}"

    ref = runs[expected_keys[0]]
    ref_terrain = str(ref["terrain"])
    ref_seed = int(ref["seed"])
    init_sha = ref["init_state_sha256"]
    student_sha = ref["student_sha256"]
    teacher_sha = ref["teacher_sha256"]

    if expected_terrain is not None:
        assert ref_terrain == str(expected_terrain), (
            f"terrain mismatch: got {ref_terrain!r}, expected {expected_terrain!r}"
        )
    if expected_seed is not None:
        assert ref_seed == int(expected_seed), (
            f"seed mismatch: got {ref_seed}, expected {int(expected_seed)}"
        )
    if expected_student_sha256 is not None:
        assert student_sha == expected_student_sha256, (
            f"student_sha256 mismatch: got {student_sha}, expected {expected_student_sha256}"
        )
    if expected_teacher_sha256 is not None:
        assert teacher_sha == expected_teacher_sha256, (
            f"teacher_sha256 mismatch: got {teacher_sha}, expected {expected_teacher_sha256}"
        )

    expected_env_order = list(range(num_envs))

    for exp_sk, exp_ac in expected_pairs:
        k = f"{exp_sk}__{exp_ac}"
        r = runs[k]
        actual_sk = r.get("schedule_kind")
        actual_ac = r.get("actor_mode")
        r_terrain = str(r.get("terrain", ""))
        r_seed = int(r.get("seed", -1))
        assert r_terrain == ref_terrain, (
            f"{k}: terrain mismatch (got {r_terrain!r}, expected {ref_terrain!r})"
        )
        assert r_seed == ref_seed, (
            f"{k}: seed mismatch (got {r_seed}, expected {ref_seed})"
        )
        assert actual_sk == exp_sk, (
            f"{k}: group schedule_kind mismatch (got {actual_sk!r}, expected {exp_sk!r})"
        )
        assert actual_ac == exp_ac, (
            f"{k}: group actor_mode mismatch (got {actual_ac!r}, expected {exp_ac!r})"
        )
        rc = int(r["row_count"])
        rlen = len(r["rows"])
        assert rc == num_envs and rlen == num_envs, (
            f"{k}: row_count mismatch (row_count={rc}, len={rlen}, expected={num_envs})"
        )
        env_ids = [int(row["env"]) for row in r["rows"]]
        assert len(set(env_ids)) == num_envs, (
            f"{k}: duplicate env IDs in rows (unique={len(set(env_ids))}, expected={num_envs}, env_ids={env_ids})"
        )
        assert env_ids == expected_env_order, (
            f"{k}: env IDs must be complete and strictly ordered 0..{num_envs - 1}, got {env_ids}"
        )

        r_init_sha = r["init_state_sha256"]
        assert r_init_sha == init_sha, (
            f"{k}: init_state_sha256 mismatch ({r_init_sha} != {init_sha})"
        )
        assert r["student_sha256"] == student_sha, f"{k}: student_sha256 mismatch"
        assert r["teacher_sha256"] == teacher_sha, f"{k}: teacher_sha256 mismatch"
        max_diff = float(r["actual_cmd_max_abs_diff"])
        assert r["actual_cmd_matches_schedule"] is True and max_diff < 1e-5, (
            f"{k}: actual command mismatch (max_diff={max_diff})"
        )
        st_frac = float(r["student_executed_frac"])
        st_tot = int(r["actual_student_ticks_total"])
        te_tot = int(r["actual_teacher_ticks_total"])
        if exp_ac == "teacher_only":
            assert st_frac == 0.0 and st_tot == 0 and te_tot > 0, (
                f"{k}: teacher_only executed student ticks (frac={st_frac}, st={st_tot}, te={te_tot})"
            )
        elif exp_ac == "student_only":
            assert st_frac > min_student_exec_frac and st_tot > 0, (
                f"{k}: student_only did not execute enough student ticks (frac={st_frac}, st={st_tot})"
            )
        else:
            raise AssertionError(f"{k}: unexpected actor_mode={exp_ac}")

    if schedule_kind == "counterfactual_vy":
        ref_vx_sha = ref["sched_vx_sha256"]
        ref_vyaw_sha = ref["sched_vyaw_sha256"]
        for exp_sk, exp_ac in expected_pairs:
            k = f"{exp_sk}__{exp_ac}"
            r = runs[k]
            assert r["sched_vx_sha256"] == ref_vx_sha, f"{k}: sched_vx_sha256 mismatch (confounded vx)"
            assert r["sched_vyaw_sha256"] == ref_vyaw_sha, f"{k}: sched_vyaw_sha256 mismatch (confounded vyaw)"
            for eid, row in enumerate(r["rows"]):
                r_prof = row["profile"]
                ref_prof = ref["rows"][eid]["profile"]
                assert r_prof == ref_prof, (
                    f"{k} env {eid}: profile mismatch ({r_prof!r} != {ref_prof!r})"
                )
                assert row["sched_vx_sha256"] == ref["rows"][eid]["sched_vx_sha256"], (
                    f"{k} env {eid}: per-env vx hash mismatch"
                )
                assert row["sched_vyaw_sha256"] == ref["rows"][eid]["sched_vyaw_sha256"], (
                    f"{k} env {eid}: per-env vyaw hash mismatch"
                )
                if exp_sk == "cf_vy_pos":
                    assert float(row["actual_cmd_max_vy"]) > 0.05, f"{k} env {eid}: expected positive vy"
                elif exp_sk == "cf_vy_zero":
                    assert max(abs(float(row["actual_cmd_min_vy"])), abs(float(row["actual_cmd_max_vy"]))) < 1e-5, (
                        f"{k} env {eid}: expected zero vy"
                    )
                elif exp_sk == "cf_vy_neg":
                    assert float(row["actual_cmd_min_vy"]) < -0.05, f"{k} env {eid}: expected negative vy"

        triplets = []
        pure_lat_triplets = []
        moving_triplets = []
        by_profile_group: dict[str, list[dict[str, Any]]] = {}
        for eid in range(num_envs):
            prof = str(ref["rows"][eid]["profile"])
            is_pure_lat_zero_stand = prof.startswith("cf_pure_lat_")
            entry: dict[str, Any] = {
                "env": eid,
                "profile": prof,
                "zero_cmd_is_static_negative_control": is_pure_lat_zero_stand,
            }
            for ac, label in (("teacher_only", "teacher"), ("student_only", "s400")):
                rp = runs[f"cf_vy_pos__{ac}"]["rows"][eid]
                rz = runs[f"cf_vy_zero__{ac}"]["rows"][eid]
                rn = runs[f"cf_vy_neg__{ac}"]["rows"][eid]
                entry[label] = {
                    "pos": rp,
                    "zero": rz,
                    "neg": rn,
                    "delta_dy_pos_minus_zero": round(float(rp["actual_body_dy"]) - float(rz["actual_body_dy"]), 5),
                    "delta_dy_neg_minus_zero": round(float(rn["actual_body_dy"]) - float(rz["actual_body_dy"]), 5),
                    "delta_dx_pos_minus_zero": round(float(rp["actual_body_dx"]) - float(rz["actual_body_dx"]), 5),
                    "delta_dx_neg_minus_zero": round(float(rn["actual_body_dx"]) - float(rz["actual_body_dx"]), 5),
                    "delta_dyaw_pos_minus_zero": round(float(rp["actual_body_dyaw"]) - float(rz["actual_body_dyaw"]), 5),
                    "delta_dyaw_neg_minus_zero": round(float(rn["actual_body_dyaw"]) - float(rz["actual_body_dyaw"]), 5),
                }
            triplets.append(entry)
            if is_pure_lat_zero_stand:
                pure_lat_triplets.append(entry)
            else:
                moving_triplets.append(entry)
            pg = prof.rsplit("_t", 1)[0]
            by_profile_group.setdefault(pg, []).append(entry)

        subset_summaries = {
            "static_negative_control_pure_lat_zero": _summarize_static_negative_control(pure_lat_triplets),
            "pure_lat_pos_neg_vs_static_zero": _summarize_triplet_subset(pure_lat_triplets, label="pure_lat_pos_neg_vs_static_zero"),
            "moving_vy_counterfactual": _summarize_triplet_subset(moving_triplets, label="moving_vy_counterfactual"),
            "all_envs": _summarize_triplet_subset(triplets, label="all_envs"),
            "by_profile_group": {
                pg: _summarize_triplet_subset(rows_pg, label=pg)
                for pg, rows_pg in sorted(by_profile_group.items())
            },
        }

        return {
            "status": "CMD_RESPONSE_DIAG_OK",
            "terrain": ref_terrain,
            "seed": ref_seed,
            "num_envs": int(num_envs),
            "schedule_kind": schedule_kind,
            "terrain_seed_consistency_verified": True,
            "group_key_consistency_verified": True,
            "env_uniqueness_completeness_order_verified": True,
            "identical_init_state_verified": True,
            "identical_vx_vyaw_verified": True,
            "actor_switching_verified": True,
            "actual_cmd_verified": True,
            "init_state_sha256": init_sha,
            "student_sha256": student_sha,
            "teacher_sha256": teacher_sha,
            "sched_vx_sha256": ref_vx_sha,
            "sched_vyaw_sha256": ref_vyaw_sha,
            "run_summaries": {
                k: {
                    "terrain": str(runs[k]["terrain"]),
                    "seed": int(runs[k]["seed"]),
                    "schedule_kind": str(runs[k]["schedule_kind"]),
                    "actor_mode": str(runs[k]["actor_mode"]),
                    "survived_count": int(runs[k]["survived_count"]),
                    "row_count": int(runs[k]["row_count"]),
                    "student_executed_frac": float(runs[k]["student_executed_frac"]),
                    "actual_cmd_max_abs_diff": float(runs[k]["actual_cmd_max_abs_diff"]),
                }
                for k in expected_keys
            },
            "subset_summaries": subset_summaries,
            "pure_lat_zero_stand_triplets": pure_lat_triplets,
            "moving_vy_counterfactual_triplets": moving_triplets,
            "counterfactual_triplets": triplets,
        }

    rt_key = f"{schedule_kind}__teacher_only"
    rs_key = f"{schedule_kind}__student_only"
    rt_run = runs[rt_key]
    rs_run = runs[rs_key]
    paired = []
    for eid in range(num_envs):
        rt = rt_run["rows"][eid]
        rs = rs_run["rows"][eid]
        rt_prof = rt["profile"]
        rs_prof = rs["profile"]
        assert rt_prof == rs_prof, (
            f"env {eid}: paired profile mismatch ({rt_prof!r} != {rs_prof!r})"
        )
        paired.append({"env": eid, "profile": rt_prof, "teacher": rt, "s400": rs})
    return {
        "status": "CMD_RESPONSE_DIAG_OK",
        "terrain": ref_terrain,
        "seed": ref_seed,
        "num_envs": int(num_envs),
        "schedule_kind": schedule_kind,
        "terrain_seed_consistency_verified": True,
        "group_key_consistency_verified": True,
        "env_uniqueness_completeness_order_verified": True,
        "identical_init_state_verified": True,
        "actor_switching_verified": True,
        "actual_cmd_verified": True,
        "init_state_sha256": init_sha,
        "student_sha256": student_sha,
        "teacher_sha256": teacher_sha,
        "schedule_coverage": rt_run["schedule_coverage"],
        "teacher_survived": int(rt_run["survived_count"]),
        "s400_survived": int(rs_run["survived_count"]),
        "paired_rows": paired,
    }


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--terrain", choices=TERRAIN_CHOICES, required=True)
    ap.add_argument("--output", type=Path, required=True)
    ap.add_argument("--seed", type=int, required=True)
    ap.add_argument("--gpu", choices=("0", "1", "2"), required=True)
    ap.add_argument("--num-envs", type=int, default=16)
    ap.add_argument("--seconds", type=float, default=10.5)
    ap.add_argument("--schedule-kind", choices=("counterfactual_vy", "paired_panel", "r6e_fix"), default="counterfactual_vy")
    ap.add_argument("--delay-substeps", type=int, default=5, choices=(4, 5, 6))
    ap.add_argument("--ground-static", type=float, default=1.00)
    ap.add_argument("--ground-dynamic", type=float, default=0.85)
    ap.add_argument("--foot-mu-range", type=str, default="1.0,1.0")
    ap.add_argument("--student-ckpt", type=Path, default=Path(DEFAULT_S400_CKPT))
    ap.add_argument("--expected-student-sha256", type=str, default=None)
    ap.add_argument("--teacher-ckpt", type=Path, default=None)
    ap.add_argument("--expected-teacher-sha256", type=str, default=None)
    args = ap.parse_args()

    exp_st_sha = args.expected_student_sha256
    if exp_st_sha is None and args.student_ckpt.resolve() == Path(DEFAULT_S400_CKPT).resolve():
        exp_st_sha = DEFAULT_S400_SHA256

    args.output.mkdir(parents=True, exist_ok=True)
    env = dict(os.environ)
    env["CUDA_VISIBLE_DEVICES"] = args.gpu

    sched_list = list(CF_SCHEDULES) if args.schedule_kind == "counterfactual_vy" else [args.schedule_kind]
    runs: dict[str, dict[str, Any]] = {}
    for sk in sched_list:
        for mode in ACTORS:
            tag = f"{sk}__{mode}"
            sub_out = args.output / f"_run_{tag}"
            dj = args.output / f"{tag}_diag.json"
            if dj.is_file():
                runs[tag] = json.loads(dj.read_text())
                continue
            if sub_out.exists():
                shutil.rmtree(sub_out)
            cmd = [
                "bash", RUN_SH, PYBIN, COLLECT_FIX,
                "--terrain", args.terrain,
                "--output", str(sub_out),
                "--student-ckpt", str(args.student_ckpt),
                "--num-envs", str(args.num_envs),
                "--seed", str(args.seed),
                "--seconds", str(args.seconds),
                "--delay-substeps", str(args.delay_substeps),
                "--ground-static", str(args.ground_static),
                "--ground-dynamic", str(args.ground_dynamic),
                "--foot-mu-range", str(args.foot_mu_range),
                "--push-vel", "0.0",
                "--schedule-kind", sk,
                "--actor-mode", mode,
                "--diag-json", str(dj),
            ]
            if args.teacher_ckpt is not None:
                cmd.extend(["--teacher-ckpt", str(args.teacher_ckpt)])
            subprocess.run(cmd, env=env, check=True)
            runs[tag] = json.loads(dj.read_text())

    out = verify_and_assemble_diag(
        runs,
        schedule_kind=args.schedule_kind,
        num_envs=args.num_envs,
        expected_terrain=args.terrain,
        expected_seed=args.seed,
        expected_student_sha256=exp_st_sha,
        expected_teacher_sha256=args.expected_teacher_sha256,
    )
    out_p = args.output / "cmd_response_diag.json"
    out_p.write_text(json.dumps(out, indent=2) + "\n")
    summary_keys = [
        k for k in (
            "status", "terrain", "seed", "schedule_kind",
            "terrain_seed_consistency_verified",
            "group_key_consistency_verified",
            "env_uniqueness_completeness_order_verified",
            "identical_init_state_verified",
            "identical_vx_vyaw_verified",
            "actor_switching_verified",
            "actual_cmd_verified",
            "subset_summaries", "teacher_survived", "s400_survived",
        )
        if k in out
    ]
    print(json.dumps({k: out[k] for k in summary_keys}, indent=2), flush=True)


if __name__ == "__main__":
    main()
