"""Run one frozen P3 classic DAgger batch. Import IsaacGym before torch via Study."""
import argparse
from contextlib import contextmanager
import json
import os
from pathlib import Path
import re
import sys
import tempfile
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np

import bc_eval
import rt_dagger_collect as p1
import rt_dagger_scene as prior
import rt_eval_native6 as native6
import rt_p3_scene as scene
from rt_dagger_collect import (camera_data, clean_path, compact_ticks, encode, finite, labels,
                               require, row_defaults, valid_rows)


NORMALIZER_SHA = "0dc690c0501982168f4c254b1d5e09692f167c7c3eeca09ffb55f8bca4eb4430"
P2_1K_SHA = "a216b2feb9bbfc673044741ffc64caf17c537e9a6e62baea481a5aae6125503c"
POLICY_SHA = "1f4a47eca50377f8f4fbb18e787801191ef7e4a24d2ed9818615fca11666096f"
ACCEPTED = Path("multiskill_20261206/teachers/accepted")
TEACHERS = {
    "stairs_down": ("stairs_down.pt", "e89febf95b6e35e7de1ee5cf82531b068db3a7d5603d0d8fb3eddb538cb1c7a5"),
    "stairs_up": ("stairs_up.pt", "e89febf95b6e35e7de1ee5cf82531b068db3a7d5603d0d8fb3eddb538cb1c7a5"),
    "low_platforms": ("low_platforms_v3.pt", "15265b2e0a3e2173a2962d67c78f78e5105aad144ef857385d7a74d33a67ba25"),
    "stepping_stones_columns": ("stepping_stones_columns.pt", "7d78faa7d6ae6a516223e0993d4dd9ce275ce2e969369d1d1bc91cfbf4ea00e0"),
}
NATIVE_FORMAT = "r8_p3_native_dagger_v1"
SCRIPT = Path(__file__).resolve()


def verify_teacher(terrain, teacher, work_root):
    require(terrain in TEACHERS, "unknown teacher terrain")
    name, expected = TEACHERS[terrain]
    root = clean_path(work_root)
    raw = Path(teacher).expanduser()
    require(".." not in raw.parts, "teacher traversal")
    logical = Path(os.path.abspath(str(raw)))
    require(logical == root / ACCEPTED / name and logical.parent.resolve() == logical.parent,
            "official teacher path")
    real = logical.resolve()
    require(root in real.parents and real.is_file(), "teacher target outside work root or missing")
    require(bc_eval.sha256_file(real) == expected, "teacher SHA-256 mismatch")
    return dict(teacher_checkpoint=str(logical), teacher_sha256=expected)


def identity(student, student_sha256, normalizer, terrain, accepted_dir=None, evaluation=False):
    student, norm = clean_path(student), clean_path(normalizer)
    require(norm.parts[-3:] == ("retrain", "data", "normalizer.json"), "normalizer path")
    root = norm.parents[3]
    require(re.fullmatch("[0-9a-f]{64}", student_sha256) and
            (evaluation or student_sha256 == P2_1K_SHA), "untrusted collection parent")
    bc_eval.check_not_retired(student_sha256)
    require(bc_eval.sha256_file(student) == student_sha256 and
            bc_eval.sha256_file(norm) == NORMALIZER_SHA, "student/normalizer SHA-256 mismatch")
    fields = bc_eval.normalizer_fields(norm)
    for key, dim in (("state", 114), ("command", 3), ("action", 29)):
        mean, std = [np.asarray(fields[key][k]) for k in ("mean", "std")]
        finite(mean=mean, std=std)
        require(mean.shape == std.shape and std.ndim == 1 and len(std) >= dim and
                (std > 0).all(), "invalid statistics " + key)
    directory = Path(accepted_dir) if accepted_dir is not None else root / ACCEPTED
    require(terrain in TEACHERS, "unexpected terrain")
    teacher = verify_teacher(terrain, directory / TEACHERS[terrain][0], root)
    return dict(student_checkpoint=str(student), student_sha256=student_sha256,
                normalizer_path=str(norm), normalizer_sha256=NORMALIZER_SHA, **teacher)


def options(job, ids):
    cfg = bc_eval.turn_options("p3_%d" % job["seed"], job["n"], ids["student_checkpoint"])
    cfg.seconds = job["ticks"] * .02
    cfg.restore_at = job["ticks"]
    cfg.seed, cfg.split = job["seed"], job["split"]
    cfg.official_acceptance = False
    cfg.beta = 0.
    cfg.loop = cfg.full_stick = job["motion"] == "turn"
    return cfg


def native_argv(argv, job):
    # Study.execute hardcodes stairs_down. Set the true evaluator arguments before
    # parsing so the original exact_levels, terrain overrides and CLI audit agree.
    argv = list(argv)
    require(argv.count("--terrain") == 1 and "--levels" not in argv and "--vx" not in argv,
            "unexpected Study arguments")
    argv[argv.index("--terrain")+1] = job["terrain"]
    return argv + ["--levels", ",".join(map(str, job["levels"])), "--vx", str(job["vx"])]


def modify(job, route_modify=None):
    """Undo only Study's staircase overlays for native jobs, keeping the R6E worker."""
    def hooks(before, after, replace):
        if job["motion"] == "native":
            before("    args = ap.parse_args()", "    sys.argv = trial.native_argv(sys.argv)")
            replace("    tiles.install(trial.cfg.n,trial.cfg.pose,trial.cfg.tread)",
                    "    approach.trim_cache()")
            replace("""        apron=3. if trial.cfg.pose else 5.
        overrides.update(num_rows=n//8,num_cols=8,spacing_size=apron,max_init_terrain_level=0,
                         border_size=apron,curriculum=True)""", "")
            replace("""        _rows,_cols,seeds,lv=tiles.support_layout(n) if trial.cfg.tread else tiles.layout(n,trial.cfg.pose)
        levels=list(map(int,lv))
        cols=list(map(int,_cols))
        terrain._terrain_levels[:]=torch.as_tensor(_rows)
        terrain._terrain_types[:]=torch.as_tensor(_cols)""",
                    """        terrain._terrain_levels[:] = torch.tensor(levels)
        terrain._terrain_types[:] = torch.tensor(cols)""")
            replace("capture((tick[0] + 1) * dt)", "capture((tick[0]+1)*.02)")
            replace("                when = step * dt", "                when = step*.02")
        p1.modify(job, route_modify)(before, after, replace)
        before("        post['term'] = (npcopy(this.termination_manager.terminated).astype(bool)",
               "        if getattr(this, 'termination_manager', None) is None:\n"
               "            raise ValueError('missing pre-reset termination manager')")
    return hooks


def native_schedule(job):
    # The upstream helper jitters vx and ramps for 10 ticks. P3 freezes the step.
    s = np.zeros((job["ticks"], job["n"], 5), np.float32)
    s[:, :, :3] = scene.requests(job)[:, None, :]
    s[:30, :, 3] = 1.
    return s


def check_native_config(job, tt):
    terrain = job["terrain"]
    require(tt.num_rows == 10 and tt.num_cols == max(scene.columns(job["levels"]))+1
            and tt.terrain_config == {terrain: 1.0}, "native grid config")
    if terrain == "low_platforms":
        require(tt.spacing_size == 1. and list(tt.raw_base_height_terrain_mask) == [],
                "low platforms spacing/mask")
    if terrain in ("low_platforms", "stepping_stones_columns"):
        offset = .20 if terrain == "low_platforms" else .05
        require(tt.spawn.xy_offset_range == offset and list(tt.spawn.xy_offset_terrain_mask) == [],
                "native spawn offset/mask")


def trial_type(study, route, job, req, ids):
    if job["motion"] == "turn":
        return p1.trial_type(route.Route, study, job, req, ids, False)

    class Native(p1.trial_type(study.Study, study, job, req, ids, False)):
        def __init__(self, cfg):
            # Skip the route-specific approach_pose constructor.
            study.Study.__init__(self, cfg)
            self.job, self.req = job, req.copy()
            self.needed_teacher, self.teacher_mode = True, False
            self.calls = self.actor_calls = 0
            self.previous_frames = None
            self.slices = {}

        def install(self):
            raise RuntimeError("native terrain installation is owned by eval_multiskill_dp")

        def native_argv(self, argv):
            return native_argv(argv, job)

        def schedule(self, s):
            expected = native_schedule(job)
            require(s.shape == expected.shape and s.dtype == expected.dtype, "native schedule dimensions")
            s[:] = expected
            return s

        def control_setup(self, env, cfg, *args):
            check_native_config(job, cfg.terrain.terrain_term)
            require(not self.cfg.loop and self.needed_teacher and not self.teacher_mode, "native authority")
            super().control_setup(env, cfg, *args)

        def setup(self, terrain, initial, levels, cols, schedule, term):
            require(len(term._paper_harness["delay_line"]) == 15, "30 ms delay")
            require(list(levels) == job["levels"] and list(cols) == scene.columns(levels), "native layout")
            np.testing.assert_array_equal(p1.asnp(terrain._terrain_levels), levels)
            np.testing.assert_array_equal(p1.asnp(terrain._terrain_types), cols)
            np.testing.assert_array_equal(schedule, native_schedule(job))
            finite(initial=initial, schedule=schedule)
            self.initial = initial.copy()
            self.cols = list(map(int, cols))
            self.grid_sha = prior.digest(terrain.terrain.height_field_raw)
            self.mesh_sha = prior.digest(np.asarray(terrain.terrain.mesh.vertices))

        def command(self, step, cmd, online):
            self.tick = step
            np.testing.assert_array_equal(cmd, np.broadcast_to(req[step], cmd.shape))
            study.approach.record(self, step, online)
            self.record(req=cmd, cmd=cmd, floor=[t.floor for t in online.trackers],
                        estimate=[t.yaw_o for t in online.trackers], odom=[t.pos_o for t in online.trackers])
            return cmd

        def finalize(self, result):
            (self.out / "result.json").write_text(encode(result))

    return Native


@contextmanager
def scoring993():
    import route_score
    import stick_score
    with patch.object(route_score, "N_TICKS", 993), patch.object(stick_score, "N_TICKS", 993):
        yield route_score, stick_score


def check_command(command, x):
    require(command["history_errors"] == 0 and command["histories"] == int(x["live"][9:].sum())
            and all(command[k+"_mismatches"] == 0 for k in ("cmd", "teacher_cmd", "student_cmd", "teacher_input"))
            and not x["teacher"].any(), "command/history/authority mismatch")


def readback(job, ids, trial, result):
    actual = json.loads((trial.out / "config.json").read_bytes())
    adapter = json.loads((trial.out / "adapter_identity.json").read_bytes())
    require(actual == vars(trial.cfg) and actual["seed"] == result["seed"] == job["seed"]
            and actual["seconds"] == job["ticks"]*.02 and result["terrain"] == job["terrain"]
            and result["episodes"] == job["n"] == len(result["rows"])
            and result["actor_checkpoint"] == result["checkpoint"] == ids["student_checkpoint"]
            and result["actor_sha256"] == result["actual_ckpt_sha256"] == ids["student_sha256"]
            and result["teacher_sha256"] == ids["teacher_sha256"]
            and result["policy"] == bc_eval.STUDENT_POLICY and result["cfg_mode"] == "off"
            and result["cfg_scale"] == 1. and result["delay_ticks"] == 15 and result["delay_ms"] == 30
            and result["delay_substeps"] == 6 and result["noisy_depth"] is True
            and result["onboard_harness"] is True and result["ground_static_readback"] == 1.
            and result["ground_dynamic_readback"] == .85 and result["non_foot_max_diff"] == 0.
            and result["foot_mu_left_readback_eq_precreate"] is True
            and result["foot_mu_right_readback_eq_precreate"] is True
            and adapter["det_z0"] is True and not trial.teacher_mode, "runtime identity")
    if job["motion"] == "turn":
        identity_record = bc_eval.validate_identity(ids["student_checkpoint"], ids["normalizer_path"],
                                                    result, actual, adapter, "turn", job["n"])
        require(identity_record["student"]["sha256"] == ids["student_sha256"] and
                identity_record["normalizer"]["sha256"] == NORMALIZER_SHA, "identity changed")
        return identity_record
    require(result["vx"] == job["vx"] and actual["loop"] is False and
            adapter["stats"] == trial.student.stats and adapter["checkpoint_sha256"] == ids["student_sha256"]
            and adapter["normalizer_sha256"] == NORMALIZER_SHA and adapter["command_cfg_mode"] == "off"
            and adapter["command_cfg_scale"] == 1., "native adapter mismatch")
    live = native6.capture_runtime_identity(trial.student, ids["student_checkpoint"], ids["normalizer_path"],
                                            job["terrain"], 6, job["seed"], result["cli_args"], NORMALIZER_SHA)
    live.update(script_sha256=bc_eval.sha256_file(SCRIPT), actor_sha256=result["actor_sha256"],
                cfg_mode=result["cfg_mode"], cfg_scale=result["cfg_scale"], ticks=job["ticks"],
                teacher_authority=False, student_only=True)
    return live


def run_study(job, ids, r7, scratch, req):
    require(__debug__ and job == scene.job(job["seed"]) and ids["student_sha256"] == P2_1K_SHA,
            "P3 collection protocol")
    cfg = options(job, ids)
    with bc_eval._chdir(r7), bc_eval._r7_imports(r7):
        sys.path.insert(0, str(r7.parent / "multiskill_20261206/scripts"))
        import stairs
        import study
        require(Path(study.__file__).resolve().parent == r7, "unexpected R7 module")
        route = None
        if job["motion"] == "turn":
            import route
        cls = trial_type(study, route, job, req, ids)
        trials = []

        def capture(opt):
            trials.append(cls(opt))
            return trials[-1]

        builder = study.upstream.build_diag_patched_source
        with patch.object(stairs, "HOME", scratch), patch.object(sys, "argv", list(sys.argv)), \
                patch.object(study.upstream, "build_diag_patched_source", lambda: p1.patched_source(builder(), ids)):
            study.execute(cfg, capture, modify(job, route.modify if route else None))
        trial, = trials
        result = json.loads((trial.out / "result.json").read_bytes())
        require(trial.student.info["step"] == 1000 and trial.policy_path and
                bc_eval.sha256_file(trial.policy_path) == POLICY_SHA, "P2 step/policy identity")
        runtime = readback(job, ids, trial, result)
        x = {k: np.asarray(v) for k, v in trial.data.items()}
        scheduled = np.broadcast_to(req[:len(x["live"]), None], x["scheduled"].shape)
        np.testing.assert_array_equal(x["scheduled"], scheduled)
        np.testing.assert_array_equal(x["req"], scheduled)
        if route:
            with scoring993() as (score, _):
                check_command(score.command(x, vars(cfg)), x)
        else:
            for key in ("cmd", "student_cmd", "teacher_input", "teacher_cmd"):
                np.testing.assert_allclose(x[key][x["live"]], scheduled[x["live"]], rtol=0, atol=1e-5)
        return trial, result, runtime, x


def checked_ticks(x, trial, result):
    if trial.job["motion"] == "turn":
        return p1.checked_ticks(x, trial, result)
    # The common audit only needs an absolute finish x. Native goals are relative
    # to each spawn, since different rows begin at different world coordinates.
    goal = 3. if trial.job["terrain"] == "low_platforms" else 2.5
    view = SimpleNamespace(cfg=trial.cfg, job=trial.job, defaults=trial.defaults,
                           scales=trial.scales, ref=trial.ref, limits=trial.limits,
                           profiles=[dict(last=float(p[0])+goal) for p in trial.initial])
    stats, audit = p1.checked_ticks(x, view, result)
    for row, initial in zip(stats, trial.initial):
        row.update(max_dx=row["max_x"]-float(initial[0]), goal_dist=goal)
    return stats, audit


def batch_meta(job, ids, trial, runtime, stats, audit):
    if job["motion"] == "turn":
        return p1.batch_meta(job, ids, trial, runtime, stats, audit)
    return dict(**job, **ids, format=NATIVE_FORMAT, official_acceptance=False,
                student_only=True, teacher_authority=False, beta=0., cfg_mode="off", cfg_scale=1.,
                det_z0=True, full_stick=False, use_fusion=True, delay_substeps=6, delay_ms=30,
                delay_ticks=15, control_decimation=10, dt=.02, sim_dt=.002, runtime=runtime,
                policy_path=trial.policy_path, policy_sha256=POLICY_SHA, step=int(trial.student.info["step"]),
                camera_noise=trial.stream.settings, noisy_depth=True, teacher_layout=trial.layout,
                sensor_format="bc_lane_uint16_mm_v1", slot_units="capture_index",
                obs_digest_algorithm="classic_data.encoded", actual_ticks=len(trial.data["live"]),
                cols=trial.cols, grid_sha256=trial.grid_sha, mesh_sha256=trial.mesh_sha,
                initial_root=trial.initial, request_sha256=prior.digest(trial.req),
                terrain_generation_seed=job["seed"], lane_stats=stats, audit=audit)


def publish_batch(folder, scratch, trial, ids, runtime, x, result):
    job = trial.job
    stats, audit = checked_ticks(x, trial, result)
    images, slots = camera_data(trial, x)
    meta = batch_meta(job, ids, trial, runtime, stats, audit)
    turn = job["motion"] == "turn"
    prefix = "%s-%d-" % ("turn" if turn else job["terrain"], job["seed"])
    dest = folder / (prefix+bc_eval.sha256_json({**job, **ids})[:10])
    publish = scratch / "publish"
    publish.mkdir()
    np.savez_compressed(publish / "ticks.npz", **compact_ticks(x, slots, job["ticks"]))
    np.savez_compressed(publish / "sensors.npz", **images, **trial.slices)
    meta["payload_sha256"] = {name: bc_eval.sha256_file(publish / name)
                              for name in ("ticks.npz", "sensors.npz")}
    meta["compressed_bytes_per_lane_tick"] = sum(a.stat().st_size for a in publish.iterdir()) / x["live"].size
    (publish / ("dagger_meta.json" if turn else "dagger.json")).write_text(encode(meta))
    require(not folder.is_symlink() and not list(folder.glob(prefix+"*")), "duplicate or symlinked batch")
    publish.rename(dest)
    return dest, sum(r["valid_rows"] for r in stats)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for key in ("data", "student", "normalizer", "r7-dir", "accepted-dir"):
        p.add_argument("--"+key, type=Path, required=key in ("data", "student", "normalizer"))
    p.add_argument("--student-sha256", required=True)
    p.add_argument("--seed", type=int, required=True)
    args = p.parse_args()
    job = scene.job(args.seed)
    scene.verify_no_collisions()
    ids = identity(args.student, args.student_sha256, args.normalizer, job["terrain"], args.accepted_dir)
    root, r7 = clean_path(args.data), p1.r7_path(args.r7_dir)
    require(Path(ids["normalizer_path"]).parent.parent not in (root, *root.parents)
            and not {"train", "val", "dev", "fixed"}.intersection(root.parts), "output isolation")
    req = scene.requests(job, r7)
    folder = root / "train"
    require(not folder.is_symlink() and not list(folder.glob("*-%d-*" % args.seed)), "duplicate or symlinked batch")
    folder.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix=".p3-", dir=str(root)) as temp:
        scratch = Path(temp)
        trial, result, runtime, x = run_study(job, ids, r7, scratch, req)
        dest, count = publish_batch(folder, scratch, trial, ids, runtime, x, result)
        print(dest, count, "valid rows")


if __name__ == "__main__":
    main()
