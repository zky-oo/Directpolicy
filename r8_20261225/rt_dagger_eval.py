"""Gate 7B only. Run one checkpoint on 32 + 8 + 8 fresh lanes in isolated workers."""
import argparse
import json
from pathlib import Path
import subprocess
import sys
import tempfile

import numpy as np

import bc_eval
import rt_dagger_collect as collector
import rt_dagger_scene as scene
from rt_dagger_collect import require, encode


def first(mask):
    hits = np.flatnonzero(mask)
    return int(hits[0]) if len(hits) else None


def direction(root, post, origin, angle):
    from acceptance import yaw
    points = np.concatenate((root[None], post)).astype(float)
    dx, dy = (points[:, :2]-origin).T
    side = np.abs(dy*np.cos(angle)-dx*np.sin(angle))
    turns = np.abs(np.degrees(np.unwrap(yaw(points[:, 3:7])-angle)))
    return dict(max_abs_y=float(side.max()), max_abs_yaw_deg=float(turns.max()),
                first_limit=first((side > .50) | (turns > 20.)))


def landing_metrics(px, entry, exit_x, k_fail, horizon=2100):
    b, e = first(px >= entry), first(px > exit_x)
    enough = e is not None and e+20 < horizon
    return dict(b=b, e=e, not_entered=b is None, not_exited=e is None,
                observed_e20=enough, insufficient_e20=e is not None and not enough,
                survived_e20=bool(enough and k_fail > e+20),
                terminated_6_20=bool(e is not None and k_fail < horizon and 6 <= k_fail-e <= 20))


def score_straight(trial, result, x, stats, expected):
    """Same four stick_score.straight gates. No fixed reference file or score reset."""
    import course_score
    import field_report
    from acceptance import yaw, grade
    with np.load(trial.out / "scene.npz", allow_pickle=False) as z:
        sections = list(field_report.sections(trial.out, dict(z)))
    require(len(expected) == len(sections) == len(stats) == 32 and
            [s["descent"] for s in sections] == expected, "independent dev descent mismatch")
    require(result["score_from"] == 1400, "straight cut")
    course = course_score.course(x, result)
    require(course["passed"] == result["passed"], "course recomputation")
    rows = []
    for i, (p, m, s, r) in enumerate(zip(sections, course["rows"], stats, result["rows"])):
        n = int(x["live"][:, i].sum())
        px = x["post"][:n, i, 0].astype(float)
        root, post = x["root"][:n, i], x["post"][:n, i]
        margin = p["next_tile"]-px.max()
        landing = landing_metrics(px, p["entry"], p["exit"], s["k_fail"])
        checks = dict(survival=m["survived"] and n == 2100, course=m["passed"],
                      exit=not landing["not_exited"], boundary=margin > 0.)
        whole = direction(root[0], post, root[0, :2], yaw(root[0, 3:7]))
        tail = None
        if n > 1400:
            tail = direction(root[1400], post[1400:], root[1400, :2], yaw(root[1400, 3:7]))
        rows.append(dict(**s, **landing, ticks=n, passed=all(checks.values()), edge_margin=float(margin),
                         problems=[key for key, v in checks.items() if not v],
                         whole_course_pass=bool(m["whole_tracking"] and m["goal"] and
                                                not m["slow"] and not m["stalled"]),
                         tail_course_pass=bool(m["tail_pass"]), course_pass=bool(m["passed"]),
                         boundary_failed=not checks["boundary"], whole=whole, tail=tail,
                         first_boundary=first(px >= p["next_tile"]), fail_class=r.get("fail_class"),
                         fields=p, course=m))
    return rows


def turn_metrics(root, post, edge, last):
    from acceptance import yaw
    n = len(root)
    angle = np.degrees(np.unwrap(yaw(root[:, 3:7])))
    xy = root[:, :2].astype(float)
    # Startup drift is measured in the initial heading frame, not simulator x.
    heading = float(yaw(root[:1, 3:7])[0])
    forward = (xy-xy[0]) @ np.array([np.cos(heading), np.sin(heading)])
    # The k100 and k130 observations precede the command change at that tick.
    metrics = dict(reached_460=n > 460, pre_cross=bool(np.any(post[:460, 0] >= edge[0])),
                   first_cross=first(post[:, 0] >= edge[0]),
                   k100_dx=float(np.abs(forward[:101]).max()) if n > 100 else None,
                   k130_drift=float(np.linalg.norm(xy[:131]-xy[0], axis=1).max()) if n > 130 else None,
                   brake_slide=None, brake_yaw_deg=None, yaw415_460_deg=None,
                   axis_speed=None, k460_margin=None, k460_vx=None, required_axis_speed=None,
                   axis_speed_gap=None, advance_460_534=None, stair_direction=None, restart_direction=None)
    for k in (415, 420, 460):
        metrics["yaw%d_deg" % k] = float(angle[k]) if n > k else None
    if n > 460:
        p = root[460]
        speed = float(post[-1, 0]-float(p[0]))/((n-460)*.02)
        needed = (last-float(p[0]))/6.66
        # root[420] through post[459] is exactly forty physics transitions.
        q = np.concatenate((root[420:421], post[420:460]))
        a = np.degrees(np.unwrap(yaw(q[:, 3:7])))
        slide = np.linalg.norm(q[1:, :2].astype(float)-xy[420], axis=1).max()
        metrics.update(brake_slide=float(slide),
                       brake_yaw_deg=float(a[-1]-a[0]), yaw415_460_deg=float(angle[460]-angle[415]),
                       axis_speed=speed, k460_margin=float(edge[0]-p[0]), k460_vx=float(p[7]),
                       required_axis_speed=needed, axis_speed_gap=speed-needed,
                       advance_460_534=float(post[534, 0]-float(p[0])) if n > 534 else None,
                       stair_direction=direction(p, post[460:], edge, 0.),
                       restart_direction=direction(p, post[460:], xy[460], yaw(p[3:7])))
    return metrics


def score_turn(trial, result, x, stats):
    import route_score
    import stick_score
    d = trial.out
    cfg = vars(trial.cfg)
    route = json.loads((d / "route.json").read_bytes())
    require(route["request_sha256"] == scene.digest(trial.req), "turn request drift")
    summary = route_score.summary(x, cfg, route, result)
    (d / "mixed.json").write_text(encode(summary))
    rows, command, ref = stick_score.mixed(d, cfg, result, x)
    require(len(rows) == 8 and not command["history_errors"], "mixed turn audit")
    if len(x["live"]) >= 460:
        stick_score.check_requests(x, 460, ref)
    for i, row in enumerate(rows):
        n = row["ticks"]
        require(row["survived"] == stats[i]["survived"], "survival mismatch")
        metrics = turn_metrics(x["root"][:n, i], x["post"][:n, i], np.array(route["edges"][i]),
                               row["last_edge"])
        row.update(lane=i, k_fail=stats[i]["k_fail"], term_reasons=stats[i]["term_reasons"],
                   terminated=stats[i]["terminated"], **metrics)
    return rows


def evaluate_batch(job, ids, r7, scratch):
    require(job in scene.jobs("dev"), "non-dev batch")
    req = collector.preflight(job, ids, r7, scratch)
    # Materialize reference hashes before the simulation, using only the locked CPU generator.
    expected = [scene.digest(scene.reference_native(b, l)[80:, 80])
                for b, l in zip(job["terrain_seeds"], job["levels"])]
    trial, result, runtime, x = collector.run_study(job, ids, r7, scratch, req)
    stats, audit = collector.checked_ticks(x, trial, result)
    collector.camera_data(trial, x)
    with bc_eval._r7_imports(r7), bc_eval._chdir(r7):
        if job["motion"] == "straight":
            import stick_score
            if len(x["live"]) >= 30:
                stick_score.check_requests(x, 30, req[:30])
            rows = score_straight(trial, result, x, stats, expected)
        else:
            rows = score_turn(trial, result, x, stats)
    for r in rows:
        r["seed"] = job["seed"]
    return dict(**job, **ids, official_acceptance=False, rows=rows, runtime=runtime,
                step=int(trial.student.info["step"]), audit=audit, use_fusion=True, det_z0=True,
                camera_noise=trial.stream.settings, request_sha256=scene.digest(req),
                initial_sha256=scene.digest(trial.initial), grid_sha256=trial.grid_sha,
                mesh_sha256=trial.mesh_sha, policy_path=trial.policy_path, policy_sha256=collector.POLICY_SHA)


def counts(rows, keys):
    return {k: sum(bool(r[k]) for r in rows) for k in keys}


def report(batches):
    for job, batch in zip(scene.jobs("dev"), batches):
        require(batch["official_acceptance"] is False and all(batch[k] == v for k, v in job.items())
                and len(batch["rows"]) == job["n"] and all(
                    (r["seed"], r["lane"], r["level"]) == (job["seed"], i, job["levels"][i])
                    for i, r in enumerate(batch["rows"])), "dev protocol drift")
    identity = [(b["student_checkpoint"], b["student_sha256"], b["step"], b["normalizer_path"],
                 b["normalizer_sha256"], b["teacher_checkpoint"], b["teacher_sha256"],
                 b["policy_path"], b["policy_sha256"]) for b in batches]
    require(len(batches) == 3 and len(set(identity)) == 1, "incomplete/mixed dev matrix")
    straight = batches[0]["rows"]
    turn = batches[1]["rows"] + batches[2]["rows"]
    common = ["passed", "survived", "exited", "terminated"]
    landing = ["not_entered", "not_exited", "insufficient_e20", "observed_e20",
               "survived_e20", "terminated_6_20", "boundary_failed"]
    s = counts(straight, common+landing)
    l8 = [r for r in straight if r["level"] == 8]
    s.update(n=32, L8=dict(counts(l8, common+landing), n=len(l8)),
             whole_course_fails=sum(not r["whole_course_pass"] for r in straight),
             tail_course_fails=sum(not r["tail_course_pass"] for r in straight),
             course_fails=sum(not r["course_pass"] for r in straight))
    t = counts(turn, common+["reached_460", "pre_cross"])
    t["n"] = 16
    for k in ("k100_dx", "k130_drift", "brake_slide", "brake_yaw_deg", "yaw415_460_deg"):
        values = [abs(r[k]) for r in turn if r[k] is not None]
        t["max_abs_"+k] = max(values, default=None)
        t[k+"_n"] = len(values)
    for k in ("k460_margin", "k460_vx", "axis_speed", "required_axis_speed", "axis_speed_gap",
              "advance_460_534", "yaw415_deg", "yaw420_deg", "yaw460_deg"):
        values = [r[k] for r in turn if r[k] is not None]
        t[k+"_min"] = min(values, default=None)
        t[k+"_max"] = max(values, default=None)
    for k in ("stair_direction", "restart_direction"):
        values = [(r[k]["max_abs_y"], r[k]["max_abs_yaw_deg"]) for r in turn if r[k] is not None]
        t[k+"_max_abs_y"] = max((v[0] for v in values), default=None)
        t[k+"_max_abs_yaw_deg"] = max((v[1] for v in values), default=None)
    t["guard_pass"] = bool(t["reached_460"] == t["survived"] == 16 and not t["pre_cross"]
                           and t["max_abs_k100_dx"] <= .20 and t["max_abs_k130_drift"] <= .30
                           and t["max_abs_brake_slide"] <= .20)
    return dict(protocol="r8_p1_dev_7b", official_acceptance=False, development_probe=True,
                cfg_mode="off", cfg_scale=1., full_stick=True, speed_mps=.55,
                student_only=True, teacher_authority=False, delay_ms=30, delay_ticks=15,
                student_sha256=batches[0]["student_sha256"], step=batches[0]["step"],
                straight32=s, turn16=t, batches=batches)


def compare(candidate, baseline):
    require(baseline["official_acceptance"] is False and baseline["student_sha256"] == collector.STUDENT_SHA
            and baseline["step"] == 30000 and baseline == report(baseline["batches"]), "invalid dev baseline")
    paired = []
    for a, b in zip(candidate["batches"], baseline["batches"]):
        for k in ("grid_sha256", "mesh_sha256", "initial_sha256", "request_sha256", "camera_noise",
                  "profile_manifest_sha256", "normalizer_sha256", "teacher_sha256", "policy_sha256"):
            require(a[k] == b[k], "unpaired dev " + k)
        outcomes = {(True, True): "both", (False, True): "baseline_only",
                    (True, False): "candidate_only", (False, False): "neither"}
        paired.append(dict(seed=a["seed"], **{
            label: [x["lane"] for x, y in zip(a["rows"], b["rows"])
                    if (x["passed"], y["passed"]) == pair] for pair, label in outcomes.items()}))
    s, t = candidate["straight32"], candidate["turn16"]
    s0, t0 = baseline["straight32"], baseline["turn16"]
    ds, dt = s["passed"]-s0["passed"], t["passed"]-t0["passed"]
    qualified = (s["passed"] >= max(29, s0["passed"]) and s["L8"]["passed"] >= s0["L8"]["passed"]
                 and s["survived"] >= s0["survived"] and t["passed"] >= max(15, t0["passed"])
                 and t["guard_pass"] and max(ds, dt) > 0)
    return dict(gate_7b=qualified, paired=paired, straight_delta=ds, turn_delta=dt,
                discussion_only=not qualified and min(ds, dt) >= 0 and max(ds, dt) >= 2,
                rank_key=[t["passed"], s["passed"], s["L8"]["passed"],
                          -t["max_abs_brake_yaw_deg"], -candidate["step"]] if qualified else None)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    collector.args_common(parser)
    parser.add_argument("--student-sha256", help="trusted P1 milestone SHA, required for a candidate")
    parser.add_argument("--baseline", type=Path, help="locked 30k dev report for paired Gate 7B")
    parser.add_argument("--dev-seed", type=int, help=argparse.SUPPRESS)
    args = parser.parse_args()
    ids = collector.identity(args.student, args.normalizer, args.teacher, args.student_sha256)
    out, r7 = collector.clean_path(args.out), collector.r7_path(args.r7_dir)
    require(Path(ids["normalizer_path"]).parent.parent not in (out, *out.parents)
            and not {"fixed", "train", "val"}.intersection(out.parts), "dev output isolation")
    out.mkdir(parents=True, exist_ok=True)
    if args.dev_seed is not None:
        job = scene.select_job(args.dev_seed, "dev")
        with tempfile.TemporaryDirectory(dir=str(out)) as temp:
            batch = evaluate_batch(job, ids, r7, Path(temp))
        with (out / ("%d.json" % job["seed"])).open("x") as f:
            f.write(encode(batch))
        return
    dest = out / ("dev-"+ids["student_sha256"]+".json")
    require(not dest.exists(), "dev report already exists")
    batches = []
    with tempfile.TemporaryDirectory(dir=str(out)) as temp:
        for job in scene.jobs("dev"):
            cmd = [sys.executable, "-B", str(Path(__file__).resolve()), "--dev-seed", str(job["seed"]),
                   "--student", ids["student_checkpoint"], "--normalizer", ids["normalizer_path"],
                   "--teacher", ids["teacher_checkpoint"], "--student-sha256", ids["student_sha256"],
                   "--r7-dir", str(r7), "--out", temp]
            subprocess.run(cmd, check=True)
            batches.append(json.loads((Path(temp) / ("%d.json" % job["seed"])).read_bytes()))
    result = report(batches)
    if args.baseline:
        result["comparison"] = compare(result, json.loads(collector.clean_path(args.baseline).read_bytes()))
    with dest.open("x") as f:
        f.write(encode(result))
    print(dest, result["straight32"], result["turn16"])


if __name__ == "__main__":
    main()
