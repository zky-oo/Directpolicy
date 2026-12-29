#!/usr/bin/env python3
"""R8 pure-student full-stick acceptance entry.

Reuses the R7/R6E simulator, geometry and original score functions.  The only
model identity accepted is the explicit --student file together with its
--normalizer file; both hashes are verified again after the student adapter
has loaded them and are written into the report.  No old training data are
read.  CFG is fixed off and no teacher action is selected.
"""
from pathlib import Path
from types import SimpleNamespace
import argparse
import hashlib
import json
import os
import sys

import numpy as np

PROTOCOL = "R8_bc_full_stick"
STUDENT_POLICY = "r8_bc_student"
RETIRED_S400_SHA256 = "f01ec85b8a72c87e3f44cb671fab45231254a71e67b9d82c1bbcbb1c15e44546"
RETIRED_LEGACY_SHA256 = {
    RETIRED_S400_SHA256,
    "05494cb0f56bd1127a24bdfc07fe4afe95d5643a77a0479250671d8b21370256",  # R6E +1600
    "c3864af936e34981f21e0da624551958ca0269c3f748e39f183c8a21d78d395e",  # R5
}
R8_DIR = Path(__file__).resolve().parent


def sha256_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def sha256_json(value):
    raw = json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()
    return hashlib.sha256(raw).hexdigest()


def normalizer_fields(path):
    data = json.loads(Path(path).read_text())
    fields = data.get("fields") if isinstance(data, dict) else None
    if not isinstance(fields, dict):
        raise ValueError("normalizer must be a JSON object with a fields mapping")
    missing = [k for k in ("state", "action", "command") if k not in fields]
    if missing:
        raise ValueError("normalizer fields missing: %s" % ",".join(missing))
    return fields


def check_not_retired(sha):
    if sha in RETIRED_LEGACY_SHA256:
        raise ValueError("retired R5/R6/R7 checkpoint hash cannot be used as the R8 BC student")


def validate_scenario(scenario, n):
    if scenario not in ("turn", "straight", "fault"):
        raise ValueError("scenario must be turn, straight or fault")
    if scenario == "turn" and n != 8:
        raise ValueError("turn / stickRestart requires --n 8 (the original eight independent scenes)")
    if scenario == "straight" and n not in (8, 16, 64):
        raise ValueError("straight requires --n 64 for fullS acceptance; 8 or 16 are development probes only")
    if scenario == "fault" and n != 64:
        raise ValueError("fault / measured-pose restart requires --n 64 (the original 64 fixed placements)")
    probe = scenario == "straight" and n in (8, 16)
    return dict(scenario=scenario, n=n, development_probe=probe, official_acceptance=not probe)


def validate_identity(student_path, normalizer_path, result, cfg, adapter_meta, scenario, n):
    """Fail closed unless the loaded adapter and result identify exactly --student/--normalizer."""
    student_path = Path(student_path).resolve()
    normalizer_path = Path(normalizer_path).resolve()
    student_sha = sha256_file(student_path)
    normalizer_sha = sha256_file(normalizer_path)
    check_not_retired(student_sha)
    fields = normalizer_fields(normalizer_path)
    fields_sha = sha256_json(fields)
    if not isinstance(adapter_meta, dict):
        raise ValueError("adapter identity metadata is missing")
    meta = adapter_meta
    if meta.get("checkpoint_sha256") != student_sha:
        raise ValueError("adapter checkpoint hash does not match --student")
    if meta.get("normalizer_sha256") != normalizer_sha:
        raise ValueError("adapter normalizer hash does not match --normalizer")
    if sha256_json(meta.get("stats")) != fields_sha:
        raise ValueError("adapter normalizer fields do not match --normalizer file")
    if meta.get("command_cfg_mode") != "off" or float(meta.get("command_cfg_scale", -1.)) != 1.0:
        raise ValueError("runtime adapter does not have CFG off / scale 1.0")
    if result.get("actual_ckpt_sha256") != student_sha:
        raise ValueError("result actual_ckpt_sha256 does not match --student")
    if result.get("actor_sha256") not in (None, student_sha):
        raise ValueError("result actor_sha256 does not match --student")
    if result.get("actor_checkpoint"):
        if Path(result["actor_checkpoint"]).resolve() != student_path:
            raise ValueError("result actor_checkpoint path does not match --student")
    if cfg.get("student_checkpoint"):
        if Path(cfg["student_checkpoint"]).resolve() != student_path:
            raise ValueError("cfg student_checkpoint path does not match --student")
    if cfg.get("full_stick") is not True:
        raise ValueError("R8 full-stick evaluation requires cfg.full_stick=true")
    if int(cfg.get("n", -1)) != int(n):
        raise ValueError("cfg.n does not match --n")
    if bool(cfg.get("warm")) != (scenario == "straight"):
        raise ValueError("cfg.warm does not match scenario")
    if cfg.get("policy") != STUDENT_POLICY or result.get("policy") != STUDENT_POLICY:
        raise ValueError("policy is not the pure R8 student policy")
    if result.get("cfg_mode") != "off" or float(result.get("cfg_scale", -1.)) != 1.0:
        raise ValueError("CFG must be off with scale 1.0")
    if int(result.get("delay_ms", -1)) != 30:
        raise ValueError("original 30 ms delay is required")
    if cfg.get("loop") is not True:
        raise ValueError("original heading/lateral loop must remain enabled")
    for key in ("take_at", "swap_at", "prefix", "rescue"):
        if cfg.get(key) not in (None, False):
            raise ValueError("R8 pure-student evaluation forbids %s" % key)
    if scenario == "fault":
        if cfg.get("pose") is not True:
            raise ValueError("fault evaluation requires the measured-pose restart (pose=true)")
        if float(cfg.get("seconds", -1.)) != 3.0:
            raise ValueError("fault evaluation requires the original 3 s observation")
        if int(cfg.get("seed", -1)) != 72514000 or float(cfg.get("gain", -1.)) != .5 \
                or float(cfg.get("cap", -1.)) != .28:
            raise ValueError("fault evaluation must retain the lockedS seed/gain/cap")
        if float(cfg.get("lateral_gain", 0.) or 0.) != 0.:
            raise ValueError("lockedS fault control uses heading feedback only")
        if cfg.get("teacher_history") or cfg.get("teacher_actor") not in (None,):
            raise ValueError("fault evaluation must not load or borrow a teacher")
    return dict(
        student=dict(path=str(student_path), sha256=student_sha, retired_s400=False),
        normalizer=dict(path=str(normalizer_path), sha256=normalizer_sha,
                        fields_sha256=fields_sha, checkpoint_sha256=meta.get("normalizer_sha256")),
        runtime=dict(actual_ckpt_sha256=result.get("actual_ckpt_sha256"),
                     actor_sha256=result.get("actor_sha256"), actor_checkpoint=result.get("actor_checkpoint"),
                     cfg_mode=result.get("cfg_mode"), cfg_scale=result.get("cfg_scale"),
                     adapter_cfg_mode=meta.get("command_cfg_mode"),
                     adapter_cfg_scale=meta.get("command_cfg_scale"),
                     delay_ms=result.get("delay_ms"), policy=result.get("policy"),
                     full_stick=cfg.get("full_stick"), loop=cfg.get("loop"),
                     warm=cfg.get("warm"), n=int(cfg.get("n")), seed=cfg.get("seed"),
                     teacher_authority=False),
        retired_s400_sha256=RETIRED_S400_SHA256,
        retired_legacy_sha256=sorted(RETIRED_LEGACY_SHA256),
        matches_student=True, matches_normalizer=True,
    )


def patch_student_source(src, normalizer_path):
    """Inject the explicit Path normalizer and identity capture into the eval source."""
    normalizer = Path(normalizer_path).resolve()
    old = """    student = PointMapStudentAdapter(
        args.checkpoint,
        online,
        count=n,
        device='cuda:0',
        cfg_mode=args.cfg_mode,
        cfg_scale=(1.0 if args.cfg_mode == 'off' else args.cfg_scale),
        det_z0=True,
        default_upper_reference=ref_upper,
        use_fusion=(not args.no_fuse),
        seed=args.seed + 11,
    )"""
    if src.count(old) != 1:
        raise ValueError("unexpected PointMapStudentAdapter source block in eval script")
    new = old.replace(
        "        args.checkpoint,\n        online,\n",
        "        args.checkpoint,\n        online,\n        normalizer=Path(%r),\n" % str(normalizer),
    )
    new += """
    (trial.out / 'adapter_identity.json').write_text(json.dumps(dict(
        checkpoint_sha256=student.info.get('checkpoint_sha256'),
        normalizer_sha256=student.info.get('normalizer_sha256'),
        command_cfg_mode=student.info.get('command_cfg_mode'),
        command_cfg_scale=student.info.get('command_cfg_scale'),
        det_z0=student.info.get('det_z0'),
        stats=student.stats,
    ), sort_keys=True, allow_nan=False))
"""
    return src.replace(old, new)


def locate_r7_dir(given=None):
    candidates = []
    if given:
        candidates.append(Path(given))
    if os.environ.get("R8_R7_DIR"):
        candidates.append(Path(os.environ["R8_R7_DIR"]))
    candidates += [R8_DIR.parent / "r7_review_20261225",
                   Path("/data/g1_stairs_work/r7_review_20261225")]
    for p in candidates:
        if (p / "study.py").is_file() and (p / "route.py").is_file() and (p / "full_stick.py").is_file():
            return p.resolve()
    raise FileNotFoundError("R7 review workspace with study.py/route.py/full_stick.py not found")


def turn_options(name, n, student):
    return SimpleNamespace(
        name=name, policy=STUDENT_POLICY, pose=False, tread=None, n=n,
        seed=71223000, loop=True, trim=True, lateral_gain=.25, warm=False,
        shadow=None, curvature=False, swap_at=None, take_at=None, capture=False,
        teacher_history=False, teacher_actor=None, cap=.28, gain=.5,
        seconds=793 * .02, arm="stop", full_stick=True, release=False, prefix=None,
        fork_at_entry=False, inertial=False, rescue=None, restore_at=793,
        student_checkpoint=str(student), compile=False,
    )


def straight_options(name, n, student):
    return SimpleNamespace(
        name=name, policy=STUDENT_POLICY, pose=False, swap_at=None, take_at=None,
        tread=None, teacher_history=False, teacher_actor=None, hold=False,
        curvature=False, warm=True, warm_seed=72520000, shadow=None, trim=True,
        loop=True, capture=False, gain=.5, lateral_gain=.25, lateral_phase=None,
        cap=.28, seed=72521000, n=n, seconds=42., full_stick=True,
        tile_length=28., student_checkpoint=str(student), compile=False,
    )


def fault_options(name, n, student):
    """lockedS conditions: fixed 64 measured poses, 9-frame history, 3 s, 0.55, heading loop."""
    return SimpleNamespace(
        name=name, policy=STUDENT_POLICY, pose=True, tread=None, n=n,
        seed=72514000, loop=True, trim=False, lateral_gain=0., lateral_phase=None,
        warm=False, warm_seed=72516000, shadow=None, curvature=False, swap_at=None,
        take_at=None, capture=False, teacher_history=False, teacher_actor=None, hold=False,
        gain=.5, cap=.28, seconds=3.0, full_stick=True, arm="stop", release=False,
        prefix=None, fork_at_entry=False, inertial=False, rescue=None, restore_at=3,
        student_checkpoint=str(student), compile=False,
    )


class _chdir:
    def __init__(self, path):
        self.path = str(path)

    def __enter__(self):
        self.old = os.getcwd()
        os.chdir(self.path)

    def __exit__(self, *exc):
        os.chdir(self.old)


class _r7_imports:
    """Temporarily put the R7 review workspace first on sys.path."""

    def __init__(self, r7_dir):
        self.r7_dir = str(r7_dir)

    def __enter__(self):
        self.old = list(sys.path)
        sys.path.insert(0, self.r7_dir)

    def __exit__(self, *exc):
        sys.path[:] = self.old


def execute_run(r7_dir, scenario, opt, out_dir, normalizer_path):
    """Run one frozen R7 scenario without importing pointmap_student_runtime before IsaacGym."""
    normalizer_path = Path(normalizer_path).resolve()
    with _chdir(r7_dir), _r7_imports(r7_dir):
        scripts = r7_dir.parent / "multiskill_20261206" / "scripts"
        if not scripts.is_dir():
            raise FileNotFoundError("multiskill scripts path not found: %s" % scripts)
        sys.path.insert(0, str(scripts))
        import stairs as r7_stairs
        import study
        original_builder = study.upstream.build_diag_patched_source

        def patched_builder():
            return patch_student_source(original_builder(), normalizer_path)

        study.upstream.build_diag_patched_source = patched_builder
        original_home = r7_stairs.HOME
        r7_stairs.HOME = out_dir
        try:
            if scenario == "turn":
                import route
                study.execute(opt, route.Route, route.modify)
            elif scenario == "fault":
                class FaultStudy(study.Study):
                    """R7 Study --pose without loading or constructing a teacher actor."""
                    def __init__(self, cfg):
                        super().__init__(cfg)
                        self.needed_teacher = False

                    def prime(self, student, *args):
                        super().prime(student, *args)
                        expected = self.replay["command"][:, :self.pre, :3].astype(np.float32)
                        got = np.stack(student.command_history, axis=1).astype(np.float32)
                        self.prime_commands = got.copy()
                        self.prime_ready = bool(student.ready)
                        self.audit = dict(
                            histories=0, history_errors=0, history_peak=0.0,
                            prime_history_max_error=float(np.abs(got - expected).max()) if got.size else 0.0,
                            prime_ready=self.prime_ready,
                            prime_stop_frames=int((expected[:, :, 0] < .01).sum()))
                        denoise = student.sampler.denoise
                        mean, std = (np.asarray(student.stats["command"][k], np.float32)[:3]
                                     for k in ("mean", "std"))

                        def check(obs, za, zs):
                            actual = obs["command"].detach().cpu().numpy() * std + mean
                            history = np.stack(student.command_history, axis=1)
                            err = np.abs(actual - history).max((1, 2))[self.data["live"][-1]]
                            self.audit["histories"] += len(err)
                            self.audit["history_errors"] += int((err > 1.e-5).sum())
                            self.audit["history_peak"] = max(self.audit["history_peak"],
                                                             float(err.max(initial=0.)))
                            return denoise(obs, za, zs)

                        student.sampler.denoise = check

                    def select(self, step, student, *args, **kwargs):
                        out = super().select(step, student, *args, **kwargs)
                        self.record(ready=np.full(self.cfg.n, bool(student.ready), dtype=bool))
                        return out

                    def save(self):
                        super().save()
                        if hasattr(self, "audit"):
                            audit = dict(self.audit)
                            audit["prime_commands"] = self.prime_commands.tolist()
                            (self.out / "command_audit.json").write_text(
                                json.dumps(audit, allow_nan=False))
                study.execute(opt, FaultStudy)
            else:
                if abs(float(study.approach.LENGTH) - 28.) > 1e-12:
                    study.approach.LENGTH = 28.
                import full_stick
                study.execute(opt, full_stick.FullStick)
        finally:
            study.upstream.build_diag_patched_source = original_builder
            r7_stairs.HOME = original_home


def _read_run(run_dir):
    cfg = json.loads((run_dir / "config.json").read_bytes())
    result_path = run_dir / ("scores.json" if (run_dir / "scores.json").is_file() else "result.json")
    result = json.loads(result_path.read_bytes())
    with np.load(run_dir / "ticks.npz") as z:
        x = {k: z[k] for k in z.files}
    return cfg, result, x


def _stats(rows):
    out = {k: sum(bool(a[k]) for a in rows) for k in ("passed", "survived", "exited", "original_pass")}
    speeds = [a["axis_speed"] for a in rows if a["survived"] and a.get("axis_speed") is not None]
    out.update(n=len(rows), axis_speed_survivors=float(np.median(speeds)) if speeds else None)
    return out


def _check_request_prefix(x, start, ref):
    """Verify the real recorded request prefix, including runs shorter than start."""
    scheduled = x["scheduled"]
    total = scheduled.shape[0]
    if total == 0:
        return 0
    if total <= start:
        expected = np.broadcast_to(ref[:total, None, :], scheduled.shape)
    else:
        expected = np.zeros_like(scheduled)
        expected[:start] = ref[:start, None, :]
        expected[start:, :, 0] = .55
    np.testing.assert_array_equal(scheduled, expected)
    active = x["live"]
    for key in ("req", "cmd", "student_cmd"):
        if key in x:
            np.testing.assert_array_equal(x[key][active, 0], expected[active, 0])
    return int(active[start:].sum()) if total > start else 0


def _early_turn_rows(result, x):
    rows = []
    ticks = [int(x["live"][:, i].sum()) for i in range(x["live"].shape[1])]
    for i, v in enumerate(result["rows"]):
        rows.append(dict(
            scene=i + 1, level=v.get("level"), ticks=ticks[i] if i < len(ticks) else 0,
            survived=bool(v.get("survived", False)),
            original_pass=bool(v.get("legacy_passed", v.get("passed", False))),
            term=v.get("term_reasons", []), passed=False, exited=False,
            problems=["ended_before_restart"], entry_ok=False, entry=None,
            goal=bool(v.get("passed", False)), min_h=None,
            excess_deg=(float(np.degrees(v["max_excess_rad"])) if "max_excess_rad" in v else None),
            last_edge=None, edge_margin=None))
    return rows


def _early_straight_rows(result, levels, x):
    rows = []
    ticks = [int(x["live"][:, i].sum()) for i in range(x["live"].shape[1])]
    for i, v in enumerate(result["rows"]):
        level = v.get("level", levels[i] if i < len(levels) else None)
        rows.append(dict(
            scene=i + 1, level=int(level), ticks=ticks[i] if i < len(ticks) else 0,
            survived=bool(v.get("survived", False)),
            original_pass=bool(v.get("legacy_passed", v.get("passed", False))),
            term=v.get("term_reasons", []), passed=False, exited=False, entered=False,
            tail_pass=False, whole_tracking=False, descent=None,
            problems=["ended_before_warm_cut"], edge_margin=None, end_zone=None,
            excess_deg=v.get("excess_deg"), min_h=v.get("min_h"),
            warm_entry_margin=None, fail_class=v.get("fail_class"),
            peak_y=None, peak_yaw=None, lead_s=None, slow=0, min_progress=None, stalled=False))
    return rows


def score_turn(run_dir, r7_dir, name):
    cfg, result, x = _read_run(run_dir)
    with _chdir(r7_dir), _r7_imports(r7_dir):
        import route_score
        import stick_score
        import route_control
        start = route_control.RESTART
        if x["scheduled"].shape[0] == 0:
            rows = _early_turn_rows(result, x)
            command = {"available": False, "reason": "no recorded ticks"}
            return cfg, result, rows, command, start
        if not (run_dir / "mixed.json").exists():
            route_score.score_run(run_dir)
        rows, command, ref = stick_score.mixed(run_dir, cfg, result, x)
        if x["scheduled"].shape[0] >= start:
            command["active_full_stick_ticks"] = stick_score.check_requests(x, start, ref)
        else:
            command["active_full_stick_ticks"] = _check_request_prefix(x, start, ref)
            command["request_prefix_ticks"] = int(x["scheduled"].shape[0])
        assert not command.get("history_errors", 0)
        assert command.get("histories", 0) == int(x["live"][9:].sum())
        if "teacher" in x:
            assert not x["teacher"].any()
    return cfg, result, rows, command, start


def score_straight(run_dir, r7_dir, out_dir, name, n):
    cfg, result, x = _read_run(run_dir)
    reports = out_dir / "reports"
    reports.mkdir(parents=True, exist_ok=True)
    with _chdir(r7_dir), _r7_imports(r7_dir):
        import field_report
        import course_score
        live = x["live"]
        n_live = live.sum(0) if live.ndim == 2 and live.shape[1] else np.zeros(0, int)
        if x["scheduled"].shape[0] == 0 or (len(n_live) and int(n_live.max()) < 1400):
            with np.load(run_dir / "scene.npz") as scene:
                levels = scene["levels"].tolist()
            rows = _early_straight_rows(result, levels, x)
            audit_path = run_dir / "command_audit.json"
            if audit_path.is_file():
                command = json.loads(audit_path.read_bytes())
                assert not command.get("history_errors", 0)
            else:
                command = {"available": False, "reason": "command_audit.json missing"}
            command["active_full_stick_ticks"] = _check_request_prefix(
                x, 30, np.zeros((30, 3), np.float32))
            command["request_prefix_ticks"] = int(x["scheduled"].shape[0])
            return cfg, result, rows, command, 30
        field = field_report.summarize(run_dir)
        with _chdir(out_dir):
            course = course_score.recompute(name)
    (reports / (name + ".field.json")).write_text(json.dumps(field, indent=2, allow_nan=False))
    (reports / (name + ".course.json")).write_text(json.dumps(course, indent=2, allow_nan=False))
    ref_file = r7_dir / "reports" / "longS.field.json"
    ref = json.loads(ref_file.read_bytes())
    if len(ref["rows"]) < n:
        raise ValueError("reference longS field has fewer rows than --n")
    (reports / "longS.field.json").write_text(json.dumps(
        {"rows": [{"descent": r["descent"]} for r in ref["rows"][:n]]}, indent=2, allow_nan=False))
    with _chdir(out_dir), _r7_imports(r7_dir):
        import stick_score
        rows, command, _ = stick_score.straight(run_dir, cfg, result, x)
        command["active_full_stick_ticks"] = stick_score.check_requests(
            x, 30, np.zeros((30, 3), np.float32))
        assert not command["history_errors"]
        assert command["histories"] == int(x["live"][9:].sum())
    if "teacher" in x:
        assert not x["teacher"].any()
    return cfg, result, rows, command, 30


def build_report(identity, scenario, n, rows, command, start, development_probe, official_acceptance):
    passed = sum(bool(a["passed"]) for a in rows)
    total = len(rows)
    above = 10 * passed > 9 * total
    levels = {}
    for level in sorted(set(a["level"] for a in rows)):
        sub = [a for a in rows if a["level"] == level]
        levels[str(level)] = _stats(sub)
    return dict(
        name=None, protocol=PROTOCOL, scenario=scenario, n=n, start=start,
        development_probe=bool(development_probe), official_acceptance=bool(official_acceptance),
        actor=identity["runtime"]["actual_ckpt_sha256"],
        student_sha256=identity["student"]["sha256"],
        normalizer_sha256=identity["normalizer"]["sha256"],
        actual_ckpt_sha256=identity["runtime"]["actual_ckpt_sha256"],
        actor_sha256=identity["runtime"]["actor_sha256"],
        identity=identity,
        model_identity_matches=bool(identity["matches_student"] and identity["matches_normalizer"]),
        student_only=True, teacher_authority=False,
        command=command, counts=_stats(rows), above_90=bool(above),
        fraction=(passed / total) if total else None, levels=levels,
        min_edge_margin=(min(a["edge_margin"] for a in rows if a.get("edge_margin") is not None)
                         if any(a.get("edge_margin") is not None for a in rows) else None),
        rows=rows,
    )


def _check_fault_log(x, audit, n):
    if x["live"].ndim != 2 or x["live"].shape[1] != n:
        raise ValueError("fault run environment count does not match --n")
    live = x["live"]
    if "ready" not in x:
        raise ValueError("fault run did not record student ready")
    if not bool(x["ready"][live].all()):
        raise ValueError("student was not ready during live fault control")
    if "teacher_cmd" in x or ("teacher" in x and bool(np.asarray(x["teacher"]).any())):
        raise ValueError("fault run selected or recorded a teacher action")
    np.testing.assert_allclose(x["scheduled"][:, :, 0], .55, atol=1e-6)
    if "req" in x:
        np.testing.assert_allclose(x["req"][:, :, 0], .55, atol=1e-6)
    if float(audit.get("prime_history_max_error", 1.)) > 1e-6:
        raise ValueError("the original 9-frame history command replay is not exact")
    if audit.get("prime_ready") is not False:
        raise ValueError("expected the student to become ready only at the first control tick")
    if int(audit.get("history_errors", -1)) != 0:
        raise ValueError("runtime observation command history disagrees with sent commands")
    if int(audit.get("histories", -1)) != int(live.sum()):
        raise ValueError("history audit does not cover every live control tick")
    prime = np.asarray(audit.get("prime_commands"), np.float32)
    if prime.shape != (n, 9, 3) or int((prime[:, :, 0] < .01).sum()) != int(
            audit.get("prime_stop_frames", -1)):
        raise ValueError("the original 9-frame command history lost a stop command")
    return int(live.sum())


def score_fault(run_dir, r7_dir, n):
    cfg, result, x = _read_run(run_dir)
    audit_path = run_dir / "command_audit.json"
    if not audit_path.is_file():
        raise ValueError("fault run did not write the history command audit")
    audit = json.loads(audit_path.read_bytes())
    _check_fault_log(x, audit, n)
    with _chdir(r7_dir), _r7_imports(r7_dir):
        import pose_score
        summary = pose_score.score(run_dir)
    if "teacher_cmd_error" in summary or float(summary.get("student_cmd_error", 1.)) > 1e-6:
        raise ValueError("fault command audit found teacher commands or student/cmd mismatch")
    (run_dir / "recovery.json").write_text(json.dumps(summary, indent=2, allow_nan=False))
    return cfg, result, summary, audit


def build_fault_report(identity, summary, n, command):
    all_ = summary["all"]
    rows = [dict(r, passed=bool(r["recovered"]), survived=bool(r["survived"]),
                 exited=False, original_pass=bool(r["recovered"]), edge_margin=None)
            for r in summary["rows"]]
    report = build_report(identity, "fault", n, rows, command, 0, False, True)
    passed, total = int(all_["recovered"]), int(all_["n"])
    report["counts"] = dict(all_, passed=passed, failed=total - passed)
    report["above_90"] = bool(10 * passed > 9 * total)
    report["fraction"] = (passed / total) if total else None
    report["acceptance_metric"] = "recovered"
    report["recovered"] = passed
    report["continued"] = int(all_["continued"])
    report["survived"] = int(all_["survived"])
    report["observed"] = int(all_["observed"])
    report["pose_summary"] = {k: summary[k] for k in
                              ("all", "full_window", "right_fit", "right_loaded", "by_pose")
                              if k in summary}
    report["student_cmd_error"] = summary.get("student_cmd_error")
    report["rows"] = summary["rows"]
    return report


def run_eval(student, normalizer, out, scenario, n, name=None, r7_dir=None):
    student = Path(student).resolve()
    normalizer = Path(normalizer).resolve()
    out = Path(out).resolve()
    if not student.is_file():
        raise FileNotFoundError("--student not found: %s" % student)
    if not normalizer.is_file():
        raise FileNotFoundError("--normalizer not found: %s" % normalizer)
    meta = validate_scenario(scenario, n)
    student_sha = sha256_file(student)
    check_not_retired(student_sha)
    normalizer_fields(normalizer)
    r7 = locate_r7_dir(r7_dir)
    name = name or ("r8_%s_%s_n%d" % (scenario, student_sha[:12], n))
    run_dir = out / "runs" / name
    if run_dir.exists():
        raise FileExistsError("run output already exists: %s" % run_dir)
    out.mkdir(parents=True, exist_ok=True)
    if scenario == "turn":
        opt = turn_options(name, n, student)
    elif scenario == "straight":
        opt = straight_options(name, n, student)
    else:
        opt = fault_options(name, n, student)
    execute_run(r7, scenario, opt, out, normalizer)
    cfg, result, _ = _read_run(run_dir)
    identity_path = run_dir / "adapter_identity.json"
    if not identity_path.is_file():
        raise ValueError("runtime adapter identity was not recorded")
    adapter_meta = json.loads(identity_path.read_bytes())
    identity = validate_identity(student, normalizer, result, cfg, adapter_meta, scenario, n)
    if scenario == "turn":
        cfg, result, rows, command, start = score_turn(run_dir, r7, name)
        report = build_report(identity, scenario, n, rows, command, start,
                              meta["development_probe"], meta["official_acceptance"])
    elif scenario == "straight":
        cfg, result, rows, command, start = score_straight(run_dir, r7, out, name, n)
        report = build_report(identity, scenario, n, rows, command, start,
                              meta["development_probe"], meta["official_acceptance"])
    else:
        cfg, result, summary, audit = score_fault(run_dir, r7, n)
        report = build_fault_report(identity, summary, n, audit)
    report["name"] = name
    reports = out / "reports"
    reports.mkdir(parents=True, exist_ok=True)
    path = reports / (name + ".bc_eval.json")
    path.write_text(json.dumps(report, indent=2, allow_nan=False))
    return report, path


def parse_args(argv=None):
    p = argparse.ArgumentParser(description="R8 pure-student full-stick BC evaluator")
    p.add_argument("--student", required=True, help="R8 student checkpoint file")
    p.add_argument("--normalizer", required=True, help="new R8 normalizer JSON file")
    p.add_argument("--out", required=True, help="output evidence directory")
    p.add_argument("--scenario", required=True, choices=("turn", "straight", "fault"))
    p.add_argument("--n", type=int, default=None)
    p.add_argument("--name", default=None)
    p.add_argument("--r7-dir", default=None, help="R7 workspace path (default: sibling r7_review_20261225)")
    args = p.parse_args(argv)
    if args.n is None:
        args.n = 64 if args.scenario == "fault" else 8
    return args


def main(argv=None):
    args = parse_args(argv)
    report, path = run_eval(args.student, args.normalizer, args.out, args.scenario, args.n,
                            name=args.name, r7_dir=args.r7_dir)
    summary = {k: report[k] for k in ("name", "scenario", "n", "protocol", "official_acceptance",
                                      "development_probe", "student_sha256", "normalizer_sha256",
                                      "counts", "above_90", "fraction")}
    if args.scenario == "fault":
        summary.update(recovered=report["recovered"], continued=report["continued"],
                       acceptance_metric=report["acceptance_metric"])
    summary["report"] = str(path)
    print(json.dumps(summary, indent=2, allow_nan=False))
    return 0


if __name__ == "__main__":
    sys.exit(main())
