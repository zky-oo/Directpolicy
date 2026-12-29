#!/usr/bin/env python3
"""Pre-registered blind-seed evaluation suite for R8-v2 / P4 / Soup candidates.

Runs 100% unseen, zero-collision seeds across three evaluation tracks without
modifying any frozen R8/R7/native6 scripts:
  1. straight64  : 64 unseen 42 s 0.55 m/s full-stick stair-descent lanes
                   (warm_seed=85100000..85100063, seed=85101000, L2/4/6/8 x 16)
  2. native6     : 96 unseen native 6-terrain lanes (16 x 6 terrains,
                   base_seed=85200000 + 100 * terrain_index)
  3. turn16_993  : 16 unseen 993-tick turn-stop-restart lanes (2 x 8 lanes,
                   seeds 85300000 & 85301000, L6/L8 alternating)

Python 3.8 compatible.  Fail-closed collision and runtime identity checks.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import subprocess
import sys
import tempfile
from unittest.mock import patch

import numpy as np

import bc_eval
import rt_dagger_collect as p1
import rt_dagger_scene as prior
import rt_eval_native6 as native6
import rt_p3_collect as collect
import rt_p3_scene as p3_scene
import rt_p3_turn993_eval as turn993
import rt_p4_bc_collect as p4_collect

BLIND_STRAIGHT_WARM_SEED = 85100000
BLIND_STRAIGHT_RUN_SEED = 85101000
BLIND_NATIVE6_BASE_SEED = 85200000
BLIND_TURN_SEEDS = (85300000, 85301000)


def blind_turn_job(seed):
    if seed not in BLIND_TURN_SEEDS:
        raise ValueError("unexpected blind turn seed %r" % (seed,))
    return dict(
        job_id="blind_turn_993",
        batch_index=BLIND_TURN_SEEDS.index(seed),
        seed=seed,
        split="blind",
        n=8,
        levels=[6, 8] * 4,
        motion="turn",
        variant="nominal",
        terrain="stairs_down",
        ticks=turn993.TICKS,
        vx=0.55,
        adapter_seed=seed + 11,
        terrain_seeds=list(range(seed + 101, seed + 109)),
        camera_seeds=list(range(seed + 301, seed + 309)),
    )


def verify_blind_manifest():
    """Verify zero seed overlap and zero stair-profile overlap against all 704 prior profiles."""
    # Start from all 704 existing stair profiles + all prior reserved seeds.
    rows = p3_scene.verify_no_collisions()
    p4_collect.verify_no_collisions()
    reserved = set(prior.reserved_seeds())
    reserved.add(72516000)
    reserved.update(20261206 + 100 * k for k in range(10))
    for row in prior.jobs() + p3_scene.jobs():
        reserved.update(p3_scene.seeds(row))
    for job in p4_collect.JOBS:
        b = job["seed"]
        reserved.add(b)
        reserved.update(range(b + 11, b + 11 + job["n"]))

    # Collect all blind seeds and verify zero collision with reserved or each other.
    blind_seeds = [
        BLIND_STRAIGHT_RUN_SEED,
        BLIND_STRAIGHT_RUN_SEED + 11,
    ]
    blind_seeds.extend(range(BLIND_STRAIGHT_WARM_SEED, BLIND_STRAIGHT_WARM_SEED + 64))
    blind_seeds.extend(BLIND_NATIVE6_BASE_SEED + 100 * k for k in range(10))
    for ts in BLIND_TURN_SEEDS:
        job = blind_turn_job(ts)
        blind_seeds.extend([job["seed"], job["adapter_seed"]] + job["terrain_seeds"] + job["camera_seeds"])

    for s in blind_seeds:
        if type(s) is not int or s in reserved:
            raise ValueError("blind seed collision: %r" % (s,))
        reserved.add(s)

    # Verify all 64 blind straight + 16 blind turn stair profiles are pairwise unique
    # and completely disjoint from all 704 existing stair profiles.
    straight_profiles = []
    for i in range(64):
        s = BLIND_STRAIGHT_WARM_SEED + i
        lv = 2 + 2 * (i % 4)
        fp = prior.profile_fingerprint(s, lv, prior.reference_native(s, lv))
        straight_profiles.append(fp)
        rows.append(fp)

    turn_profiles = []
    for ts in BLIND_TURN_SEEDS:
        job = blind_turn_job(ts)
        for s, lv in zip(job["terrain_seeds"], job["levels"]):
            fp = prior.profile_fingerprint(s, lv, prior.reference_native(s, lv))
            turn_profiles.append(fp)
            rows.append(fp)

    expected_total = 704 + 64 + 16
    if len(rows) != expected_total:
        raise ValueError("expected %d total profiles, got %d" % (expected_total, len(rows)))
    for key in ("seed", "native_sha", "descent", "drops"):
        if len({r[key] for r in rows}) != expected_total:
            raise ValueError("blind stair profile collision on %s" % (key,))

    return dict(
        prior_profiles=704,
        blind_straight_profiles=64,
        blind_turn_profiles=16,
        total_distinct_profiles=expected_total,
        straight_manifest_sha256=prior.manifest_sha(straight_profiles),
        turn_manifest_sha256=prior.manifest_sha(turn_profiles),
        straight_descents=[r["descent"] for r in straight_profiles],
    )


def run_blind_straight64(student, normalizer, out, name, r7_dir, manifest):
    student = Path(student).resolve()
    normalizer = Path(normalizer).resolve()
    out = Path(out).resolve()
    student_sha = bc_eval.sha256_file(student)
    bc_eval.check_not_retired(student_sha)
    bc_eval.normalizer_fields(normalizer)
    r7 = bc_eval.locate_r7_dir(r7_dir)
    name = name or ("blind_straight64_%s" % student_sha[:12])
    run_dir = out / "runs" / name
    if run_dir.exists():
        raise FileExistsError("run output already exists: %s" % run_dir)
    out.mkdir(parents=True, exist_ok=True)

    opt = bc_eval.straight_options(name, 64, student)
    opt.seed = BLIND_STRAIGHT_RUN_SEED
    opt.warm_seed = BLIND_STRAIGHT_WARM_SEED

    bc_eval.execute_run(r7, "straight", opt, out, normalizer)
    cfg, result, x = bc_eval._read_run(run_dir)
    identity_path = run_dir / "adapter_identity.json"
    if not identity_path.is_file():
        raise ValueError("runtime adapter identity was not recorded")
    adapter_meta = json.loads(identity_path.read_bytes())
    identity = bc_eval.validate_identity(student, normalizer, result, cfg, adapter_meta, "straight", 64)
    identity["runtime"]["warm_seed"] = BLIND_STRAIGHT_WARM_SEED
    identity["runtime"]["ema_param_sha256"] = native6.load_ema_param_sha256(student, normalizer)

    reports = out / "reports"
    reports.mkdir(parents=True, exist_ok=True)
    with bc_eval._chdir(r7), bc_eval._r7_imports(r7):
        import field_report
        import course_score
        field = field_report.summarize(run_dir)
        with bc_eval._chdir(out):
            course = course_score.recompute(name)
    (reports / (name + ".field.json")).write_text(json.dumps(field, indent=2, allow_nan=False))
    (reports / (name + ".course.json")).write_text(json.dumps(course, indent=2, allow_nan=False))
    # Independent CPU-computed descent hashes for our 64 blind profiles.
    (reports / "longS.field.json").write_text(json.dumps(
        {"rows": [{"descent": d} for d in manifest["straight_descents"]]},
        indent=2, allow_nan=False,
    ))
    with bc_eval._chdir(out), bc_eval._r7_imports(r7):
        import stick_score
        rows, command, _ = stick_score.straight(run_dir, cfg, result, x)
        command["active_full_stick_ticks"] = stick_score.check_requests(
            x, 30, np.zeros((30, 3), np.float32))
        assert not command["history_errors"]
        assert command["histories"] == int(x["live"][9:].sum())
    if "teacher" in x:
        assert not x["teacher"].any()

    report = bc_eval.build_report(identity, "straight", 64, rows, command, 30, False, False)
    report.update(
        name=name,
        protocol="r8_blind_straight64",
        blind_evaluation=True,
        run_seed=BLIND_STRAIGHT_RUN_SEED,
        warm_seed=BLIND_STRAIGHT_WARM_SEED,
        terrain_seeds=list(range(BLIND_STRAIGHT_WARM_SEED, BLIND_STRAIGHT_WARM_SEED + 64)),
        profile_manifest_sha256=manifest["straight_manifest_sha256"],
        prior_profiles_checked=manifest["prior_profiles"],
    )
    dest = reports / (name + ".blind_eval.json")
    dest.write_text(json.dumps(report, indent=2, allow_nan=False))
    print(json.dumps({
        "suite": "blind_straight64",
        "counts": report["counts"],
        "above_90": report["above_90"],
        "fraction": report["fraction"],
        "levels": report["levels"],
        "history_errors": command["history_errors"],
        "report": str(dest),
    }, indent=2), flush=True)
    return report


def run_blind_native6(student, normalizer, expected_norm_sha, out):
    out = Path(out).resolve()
    out.mkdir(parents=True, exist_ok=True)
    argv = [
        "--checkpoint", str(Path(student).resolve()),
        "--normalizer", str(Path(normalizer).resolve()),
        "--output", str(out),
        "--all-6",
        "--delay-substeps", "6",
        "--num-envs", "16",
        "--cfg-mode", "off",
        "--cfg-scale", "1.0",
    ]
    if expected_norm_sha:
        argv += ["--expected-normalizer-sha256", expected_norm_sha]
    with patch.object(native6, "BASE_SEED", BLIND_NATIVE6_BASE_SEED):
        summary = native6.main(argv)
    summary["protocol"] = "r8_blind_native6"
    summary["blind_evaluation"] = True
    summary["blind_base_seed"] = BLIND_NATIVE6_BASE_SEED
    (out / "summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    return summary


def run_blind_turn16(student, student_sha, normalizer, out, r7_dir, accepted_dir, single_seed=None):
    ids = collect.identity(student, student_sha, normalizer, "stairs_down", accepted_dir, evaluation=True)
    out = p1.clean_path(out)
    r7 = p1.r7_path(r7_dir)
    out.mkdir(parents=True, exist_ok=True)

    if single_seed is not None:
        dest = out / ("blind_turn993-%d.json" % single_seed)
        p1.require(not dest.exists(), "existing blind turn report: %s" % dest)
        with tempfile.TemporaryDirectory(prefix=".blind-turn-", dir=str(out)) as temp:
            with patch.object(turn993, "eval_job", side_effect=blind_turn_job):
                report = turn993.evaluate_batch(single_seed, ids, r7, Path(temp))
        report.update(protocol="r8_blind_turn993", blind_evaluation=True)
        with dest.open("x") as f:
            f.write(p1.encode(report))
        print(dest, report["counts"], flush=True)
        return report

    dest = out / "blind_turn16_993.json"
    p1.require(not dest.exists(), "existing blind_turn16 report: %s" % dest)
    with tempfile.TemporaryDirectory(prefix=".blind-turn16-", dir=str(out)) as temp:
        batches = []
        for seed in BLIND_TURN_SEEDS:
            cmd = [
                sys.executable, "-B", str(Path(__file__).resolve()),
                "--suite", "turn_single",
                "--turn-seed", str(seed),
                "--student", ids["student_checkpoint"],
                "--student-sha256", ids["student_sha256"],
                "--normalizer", ids["normalizer_path"],
                "--out", temp,
                "--r7-dir", str(r7),
                "--accepted-dir", str(Path(ids["teacher_checkpoint"]).parent),
            ]
            subprocess.run(cmd, check=True)
            batches.append(json.loads((Path(temp) / ("blind_turn993-%d.json" % seed)).read_bytes()))
        with patch.object(turn993, "DEV", BLIND_TURN_SEEDS):
            report = turn993.dev_report(batches)
        report.update(
            name="blind_turn16_993",
            protocol="r8_blind_turn16_993",
            blind_evaluation=True,
            development_probe=False,
        )
        with dest.open("x") as f:
            f.write(p1.encode(report))
    print(json.dumps({
        "suite": "blind_turn16_993",
        "counts": report["counts"],
        "fraction": report["fraction"],
        "history_errors": report["command"]["history_errors"],
        "report": str(dest),
    }, indent=2), flush=True)
    return report


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--suite", required=True,
                   choices=("preflight", "straight64", "native6", "turn16", "turn_single"))
    p.add_argument("--student", type=Path, default=None)
    p.add_argument("--student-sha256", default=None)
    p.add_argument("--normalizer", type=Path, default=None)
    p.add_argument("--expected-normalizer-sha256", default=None)
    p.add_argument("--out", type=Path, default=None)
    p.add_argument("--name", default=None)
    p.add_argument("--r7-dir", type=Path, default=None)
    p.add_argument("--accepted-dir", type=Path, default=None)
    p.add_argument("--turn-seed", type=int, default=None)
    args = p.parse_args(argv)

    manifest = verify_blind_manifest()
    if args.suite == "preflight":
        summary = {k: v for k, v in manifest.items() if k != "straight_descents"}
        print(json.dumps(summary, indent=2), flush=True)
        return 0

    if args.student is None or args.normalizer is None or args.out is None:
        raise ValueError("--student, --normalizer, and --out are required")
    if args.suite == "straight64":
        run_blind_straight64(args.student, args.normalizer, args.out, args.name, args.r7_dir, manifest)
    elif args.suite == "native6":
        run_blind_native6(args.student, args.normalizer, args.expected_normalizer_sha256, args.out)
    elif args.suite == "turn16":
        if not args.student_sha256:
            raise ValueError("--student-sha256 is required for turn16")
        run_blind_turn16(args.student, args.student_sha256, args.normalizer, args.out,
                         args.r7_dir, args.accepted_dir, single_seed=None)
    elif args.suite == "turn_single":
        if not args.student_sha256 or args.turn_seed is None:
            raise ValueError("--student-sha256 and --turn-seed are required for turn_single")
        run_blind_turn16(args.student, args.student_sha256, args.normalizer, args.out,
                         args.r7_dir, args.accepted_dir, single_seed=args.turn_seed)
    return 0


if __name__ == "__main__":
    sys.exit(main())
