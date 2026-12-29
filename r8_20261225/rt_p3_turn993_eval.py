"""Full-stick turn8 supplement or paired dev_turn16. One simulator per subprocess."""
import argparse
import json
from pathlib import Path
import re
import subprocess
import sys
import tempfile
from unittest.mock import patch

import numpy as np

import bc_eval
import rt_dagger_collect as p1
import rt_dagger_eval
import rt_dagger_scene as prior
import rt_eval_native6 as native6
import rt_p3_collect as collect
import rt_p3_scene as scene
from rt_dagger_collect import clean_path, encode, require

OFFICIAL = 71223000
DEV = (84200000, 84201000)
TICKS = 993


def eval_job(seed):
    if seed == OFFICIAL:
        j = dict(seed=seed, split="fixed", n=8, levels=[6, 8]*4, motion="turn", variant="nominal",
                 adapter_seed=seed+11, terrain_seeds=list(range(seed+1, seed+9)),
                 camera_seeds=list(range(seed+11, seed+19)))
    elif seed in DEV:
        j = prior.select_job(seed, "dev")
    else:
        raise ValueError("expected turn8 or dev_turn16 seed")
    return dict(j, terrain="stairs_down", ticks=TICKS, vx=.55)


def route_type(route, job, req):
    class Route993(route.Route):
        def __init__(self, cfg):
            super().__init__(cfg)
            require(cfg.restore_at == TICKS and self.route.restore_at == TICKS
                    and self.needed_teacher and not self.teacher_mode, "turn control")
            np.testing.assert_array_equal(self.req, req[:793])
            self.req = req.copy()
            self.job = job

        def install(self):
            if job["seed"] == OFFICIAL:
                super().install()
            else:
                prior.install_turn(job)
                route.approach.trim_cache()

        def bank(self, cls):
            if job["seed"] == OFFICIAL:
                return super().bank(cls)
            self.stream = p1.Streams(cls, job["camera_seeds"])
            self.stream.noise = self.stream.settings
            return self.stream

        def setup(self, terrain, initial, levels, cols, schedule, term):
            require(list(levels) == job["levels"] and list(cols) == list(range(8))
                    and len(term._paper_harness["delay_line"]) == 15, "turn layout/delay")
            np.testing.assert_array_equal(schedule[:, :, :3], np.repeat(req[:, None], 8, axis=1))
            np.testing.assert_array_equal(schedule[:, :, 3], np.abs(schedule[:, :, :3]).max(-1) < .01)
            self.profiles = prior.verify_grid(job, terrain.terrain)
            xy = np.array([[p["first"], p["center_y"]] for p in self.profiles])
            np.testing.assert_allclose(initial[:, :2], xy+self.delta, rtol=0, atol=1e-5)
            self.grid_sha = prior.digest(terrain.terrain.height_field_raw)
            self.mesh_sha = prior.digest(np.asarray(terrain.terrain.mesh.vertices))
            self.initial_sha = prior.digest(initial)
            super().setup(terrain, initial, levels, cols, schedule, term)

        def finalize(self, result):
            with collect.scoring993():
                super().finalize(result)

    return Route993


def validate_runtime(identity, seed):
    """Validate persisted evidence too, including each isolated dev worker."""
    r = identity["runtime"]
    for key in ("actual_ckpt_sha256", "ema_param_sha256", "normalizer_fields_sha256"):
        require(re.fullmatch("[0-9a-f]{64}", r.get(key, "")), "invalid runtime digest " + key)
    require(identity["matches_student"] is True and identity["matches_normalizer"] is True
            and identity["student"]["sha256"] == r["actual_ckpt_sha256"] == r["actor_sha256"]
            and identity["normalizer"]["sha256"] == r["normalizer_sha256"] == collect.NORMALIZER_SHA
            and identity["normalizer"]["fields_sha256"] == r["normalizer_fields_sha256"]
            and r["cfg_mode"] == r["adapter_cfg_mode"] == "off"
            and r["cfg_scale"] == r["adapter_cfg_scale"] == 1. and r["delay_ms"] == 30
            and r["teacher_authority"] is False and r["student_only"] is True
            and r["seed"] == seed and r["ticks"] == TICKS and r["adapter_seed"] == seed+11,
            "turn runtime identity mismatch")


def runtime_identity(job, ids, trial, result):
    require(job == eval_job(job["seed"]) and vars(trial.cfg) == vars(collect.options(job, ids)),
            "turn protocol drift")
    identity = collect.readback(job, ids, trial, result)
    student = trial.student
    info = student.info
    fields = identity["normalizer"]["fields_sha256"]
    require(info["checkpoint_sha256"] == ids["student_sha256"] and
            info["normalizer_sha256"] == collect.NORMALIZER_SHA and
            bc_eval.sha256_json(student.stats) == fields and info["sampler_seed"] == job["adapter_seed"]
            and info["command_cfg_mode"] == "off" and info["command_cfg_scale"] == 1.
            and info["det_z0"] is True and student.det_z0 and student.use_fusion and
            student.ddim_steps == 2 and student.replan_frames == 1 and not student.rolling
            and float(student.guidance_scale) == 0., "live adapter mismatch")
    policy_sha = bc_eval.sha256_file(sys.modules["policy"].__file__)
    require(policy_sha == collect.POLICY_SHA, "unexpected runtime policy")
    ema = native6.state_dict_sha256(student.model.state_dict())
    require(ema == native6.load_ema_param_sha256(ids["student_checkpoint"], ids["normalizer_path"]),
            "live weights do not match checkpoint EMA")
    identity["runtime"].update(ema_param_sha256=ema, normalizer_sha256=info["normalizer_sha256"],
                               normalizer_fields_sha256=fields, det_z0=info["det_z0"],
                               adapter_seed=info["sampler_seed"], step=info["step"], policy_sha256=policy_sha,
                               delay_ticks=result["delay_ticks"], delay_substeps=result["delay_substeps"],
                               ticks=round(trial.cfg.seconds/.02), student_only=True, use_fusion=True,
                               teacher_sha256=result["teacher_sha256"], noisy_depth=result["noisy_depth"])
    validate_runtime(identity, job["seed"])
    return identity


def turn_metrics(root, post, edge, last):
    m = rt_dagger_eval.turn_metrics(root, post, edge, last)
    if m["reached_460"]:
        # The original helper uses 6.66 s (793-460). P3 has 533 restart ticks.
        needed = (float(last)-float(root[460, 0])) / ((TICKS-460)*.02)
        m.update(required_axis_speed=needed, axis_speed_gap=m["axis_speed"]-needed)
    return m


def score(trial, result, x):
    job = trial.job
    n = len(x["live"])
    require(0 < n <= TICKS and x["live"].shape == (n, 8) and x["live"].dtype == np.bool_
            and x["live"][0].all() and not (x["live"][1:] & ~x["live"][:-1]).any()
            and np.array_equal(x["ready"], np.arange(n) >= 9)
            and not x["teacher"].any(), "invalid turn tick stream")
    require(np.array_equal(x["live"][1:], x["live"][:-1] & ~x["bad"][:-1])
            and (n == TICKS or not (x["live"][-1] & ~x["bad"][-1]).any()), "truncated live run")
    for key in ("cmd", "student_cmd", "teacher_cmd", "teacher_input", "input_cmd", "target",
                "root", "post", "estimate", "odom", "force", "feet", "height"):
        require(np.isfinite(x[key]).all(), "nonfinite " + key)
    route = json.loads((trial.out / "route.json").read_bytes())
    require(route["request_sha256"] == prior.digest(trial.req), "request digest mismatch")
    np.testing.assert_array_equal(x["scheduled"], np.repeat(trial.req[:n, None], 8, axis=1))
    with collect.scoring993() as (_, stick_score):
        rows, command, ref = stick_score.mixed(trial.out, vars(trial.cfg), result, x)
        collect.check_command(command, x)
        command["active_full_stick_ticks"] = bc_eval._check_request_prefix(x, 460, ref)
    require(len(rows) == 8, "missing turn rows")
    for i, row in enumerate(rows):
        count = row["ticks"]
        survived = bool(count == TICKS and not x["bad"][-1, i])
        require(row["level"] == job["levels"][i] and row["survived"] == survived
                and result["rows"][i]["survived"] == survived
                and abs(row["last_edge"]-trial.profiles[i]["last"]) < 1e-6, "lane mismatch")
        edge = np.array(route["edges"][i])
        np.testing.assert_allclose(edge, [trial.profiles[i]["first"], trial.profiles[i]["center_y"]],
                                   rtol=0, atol=1e-6)
        metrics = turn_metrics(x["root"][:count, i], x["post"][:count, i], edge, row["last_edge"])
        row.update(lane=i, seed=job["seed"], terminated=not survived,
                   k_fail=TICKS if survived else count-1, term_reasons=row["term"], **metrics)
    return rows, command


def record_history_errors(identity, command):
    errors = command.get("history_errors")
    require(type(errors) is int and errors == 0, "missing or nonzero command history_errors")
    identity["runtime"]["history_errors"] = errors


def evaluate_batch(seed, ids, r7, scratch):
    require(__debug__, "R7 scoring requires Python assertions")
    job = eval_job(seed)
    req = scene.requests(job, r7)
    cfg = collect.options(job, ids)
    with bc_eval._chdir(r7), bc_eval._r7_imports(r7):
        sys.path.insert(0, str(r7.parent / "multiskill_20261206/scripts"))
        import stairs
        import study
        import route
        require(all(Path(m.__file__).resolve().parent == r7 for m in (stairs, study, route)), "R7 source")
        cls = route_type(route, job, req)
        trials = []

        def capture(opt):
            trials.append(cls(opt))
            return trials[-1]

        def hooks(before, after, replace):
            route.modify(before, after, replace)
            replace("np.arange(n)+71223001", "np.asarray(trial.job['terrain_seeds'])")

        builder = study.upstream.build_diag_patched_source
        with patch.object(stairs, "HOME", scratch), patch.object(sys, "argv", list(sys.argv)), \
                patch.object(study.upstream, "build_diag_patched_source", lambda: p1.patched_source(builder(), ids)):
            study.execute(cfg, capture, hooks)
        trial, = trials
        result = json.loads((trial.out / "result.json").read_bytes())
        identity = runtime_identity(job, ids, trial, result)
        rows, command = score(trial, result, {k: np.asarray(v) for k, v in trial.data.items()})
        record_history_errors(identity, command)
    fixed = seed == OFFICIAL
    report = bc_eval.build_report(identity, "turn", 8, rows, command, 460, not fixed, False)
    report.update(name=cfg.name, protocol="r8_p3_turn993", ticks=TICKS, seed=seed,
                  official_acceptance_supplement=fixed, request_sha256=prior.digest(req),
                  grid_sha256=trial.grid_sha, mesh_sha256=trial.mesh_sha, initial_sha256=trial.initial_sha,
                  terrain_seeds=job["terrain_seeds"], camera_seeds=job["camera_seeds"])
    return report


def dev_report(batches):
    require(len(batches) == 2, "incomplete dev_turn16")
    runtime = [b["identity"]["runtime"] for b in batches]
    for seed, b, r in zip(DEV, batches, runtime):
        validate_runtime(b["identity"], seed)
        require(r.get("history_errors") == b["command"].get("history_errors") == 0,
                "invalid dev_turn16 batch history_errors")
        require(b["seed"] == r["seed"] == seed and b["ticks"] == r["ticks"] == TICKS and
                b["development_probe"] and not b["official_acceptance_supplement"]
                and len(b["rows"]) == 8
                and r["adapter_seed"] == seed+11, "invalid dev_turn16 batch")
    shared = [{k: v for k, v in r.items() if k not in ("seed", "adapter_seed")} for r in runtime]
    require(shared[0] == shared[1] and batches[0]["request_sha256"] == batches[1]["request_sha256"],
            "mixed dev_turn16 identities")
    combined = dict(batches[0]["identity"], runtime=dict(shared[0], seed=list(DEV),
                    adapter_seed=[seed+11 for seed in DEV], n=16))
    command = {k: (max(b["command"][k] for b in batches) if k.endswith("_peak")
                   else sum(b["command"][k] for b in batches)) for k in batches[0]["command"]}
    record_history_errors(combined, command)
    report = bc_eval.build_report(combined, "turn", 16, batches[0]["rows"]+batches[1]["rows"],
                                  command, 460, True, False)
    report.update(name="dev_turn16", protocol="r8_p3_turn993", ticks=TICKS, seed=list(DEV),
                  official_acceptance_supplement=False, batches=batches)
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("out", "student", "normalizer", "r7-dir", "accepted-dir"):
        parser.add_argument("--"+key, type=Path, required=key in ("student", "normalizer", "out"))
    parser.add_argument("--student-sha256", required=True)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--seed", type=int, choices=(OFFICIAL,)+DEV, default=OFFICIAL)
    mode.add_argument("--dev-turn16", action="store_true")
    args = parser.parse_args()
    ids = collect.identity(args.student, args.student_sha256, args.normalizer, "stairs_down",
                           args.accepted_dir, evaluation=True)
    out, r7 = clean_path(args.out), p1.r7_path(args.r7_dir)
    out.mkdir(parents=True, exist_ok=True)
    name = "dev_turn16" if args.dev_turn16 else str(args.seed)
    dest = out / ("turn993-"+name+".json")
    require(not dest.exists(), "existing report")
    with tempfile.TemporaryDirectory(prefix=".turn993-", dir=str(out)) as temp:
        if args.dev_turn16:
            batches = []
            for seed in DEV:
                subprocess.run([sys.executable, "-B", str(Path(__file__).resolve()), "--out", temp,
                                "--student", ids["student_checkpoint"], "--normalizer", ids["normalizer_path"],
                                "--student-sha256", ids["student_sha256"], "--r7-dir", str(r7),
                                "--accepted-dir", str(Path(ids["teacher_checkpoint"]).parent),
                                "--seed", str(seed)], check=True)
                batches.append(json.loads((Path(temp) / ("turn993-%d.json" % seed)).read_bytes()))
            report = dev_report(batches)
        else:
            report = evaluate_batch(args.seed, ids, r7, Path(temp))
        payload = encode(report)
        with dest.open("x") as f:
            f.write(payload)
    print(dest, report["counts"])


if __name__ == "__main__":
    main()
