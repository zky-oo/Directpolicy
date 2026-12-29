"""One fresh student-driven P1 batch. IsaacGym and torch are imported by Study only."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import random
import re
import subprocess
import sys
import tempfile
from unittest.mock import patch

import numpy as np

import bc_eval
import rt_dagger_scene as scene

STUDENT_SHA = "41a493d228526ca6bb44635a3db825cbaf43b7f677f705295da56669ba7ba036"
NORMALIZER_SHA = "0dc690c0501982168f4c254b1d5e09692f167c7c3eeca09ffb55f8bca4eb4430"
TEACHER_SHA = "e89febf95b6e35e7de1ee5cf82531b068db3a7d5603d0d8fb3eddb538cb1c7a5"
POLICY_SHA = "1f4a47eca50377f8f4fbb18e787801191ef7e4a24d2ed9818615fca11666096f"
FORMAT = "r8_p1_dagger_v1"
SENSOR_KEYS = ("depth", "depth_valid", "depth_time", "depth_available_time",
               "depth_intrinsics", "depth_camera_pos_w", "depth_camera_quat_xyzw")


def require(ok, why):
    if not ok:
        raise ValueError(why)


def finite(**arrays):
    for key, value in arrays.items():
        require(np.isfinite(value).all(), "non-finite " + key)


def encode(obj):
    return json.dumps(obj, sort_keys=True, allow_nan=False, indent=2,
                      default=lambda x: x.tolist() if isinstance(x, (np.ndarray, np.generic)) else str(x))


def clean_path(path):
    p = Path(os.path.abspath(os.path.expanduser(str(path))))
    require(p == p.resolve() and ".." not in Path(path).parts, "symlink or traversal: %s" % p)
    return p


def identity(student, normalizer, teacher, candidate_sha=None):
    student, normalizer = map(clean_path, (student, normalizer))
    base = normalizer.parent.parent
    require(normalizer.parts[-3:] == ("retrain", "data", "normalizer.json"), "normalizer path")
    work_root = base.parent.parent
    expected_teacher = work_root / "multiskill_20261206/teachers/accepted/stairs_down.pt"
    raw_teacher = Path(os.path.expanduser(str(teacher)))
    require(".." not in raw_teacher.parts, "teacher traversal")
    teacher_abs = Path(os.path.abspath(str(raw_teacher)))
    require(teacher_abs == expected_teacher, "official teacher path")
    require(expected_teacher.parent.resolve() == expected_teacher.parent, "teacher parent symlink")
    teacher_real = expected_teacher.resolve()
    require(teacher_real.is_file() and work_root in teacher_real.parents,
            "teacher target missing or outside work root")
    teacher = teacher_abs
    parent = base / "formal_60k/student_step30000.pt"
    if student == parent:
        require(candidate_sha in (None, STUDENT_SHA), "30k hash override")
        expected = STUDENT_SHA
    else:
        require(candidate_sha and re.fullmatch("[a-f0-9]{64}", candidate_sha) and
                candidate_sha not in (STUDENT_SHA, NORMALIZER_SHA, TEACHER_SHA), "untrusted candidate")
        require(base not in student.parents and not re.search(
            r"(?i)(s400|classic01|1600|60k|60000|r[1-7](?:[a-z])?(?:[_/.-]|$)|round[_-]?1|"
            r"/(?:eval|dev|fixed|val|smoke)(?:[/_.-]|$))", str(student)), "retired candidate path")
        expected = candidate_sha
    for p, sha in ((student, expected), (normalizer, NORMALIZER_SHA), (teacher_real, TEACHER_SHA)):
        actual = bc_eval.sha256_file(p)
        bc_eval.check_not_retired(actual)
        require(actual == sha, "SHA-256 mismatch: %s" % p)
    for k, dim in (("state", 114), ("command", 3), ("action", 29)):
        field = bc_eval.normalizer_fields(normalizer)[k]
        mean, std = (np.asarray(field[key]) for key in ("mean", "std"))
        finite(mean=mean, std=std)
        require(mean.shape == std.shape and mean.ndim == 1 and len(mean) >= dim and
                (std > 0).all(), "invalid statistics " + k)
    return dict(student_checkpoint=str(student), student_sha256=expected,
                normalizer_path=str(normalizer), normalizer_sha256=NORMALIZER_SHA,
                teacher_checkpoint=str(teacher), teacher_sha256=TEACHER_SHA)


def valid_rows(pre_live, bad_post, term, reset, ready, policy_called, student_executed, alpha):
    """No future window, no survival filter. Include the last decision before failure."""
    t, n = pre_live.shape
    for a in (pre_live, bad_post, term, reset, policy_called, student_executed):
        require(a.dtype == np.bool_ and a.shape == (t, n), "bad control mask")
    if ready.ndim == 1:
        ready = np.broadcast_to(ready[:, None], (t, n))
    require(ready.dtype == np.bool_ and ready.shape == alpha.shape == (t, n), "bad ready/alpha")
    fail = bad_post | term | reset
    k_fail = np.where(fail.any(0), fail.argmax(0), t)
    k = np.arange(t)[:, None]
    require(np.array_equal(pre_live, k <= k_fail), "non-monotonic live, missing termination or reset revival")
    finite(alpha=alpha)
    require(((alpha >= 0) & (alpha <= 1)).all(), "invalid alpha")
    return pre_live & (k < k_fail) & ready & policy_called & student_executed & (alpha > 0), k_fail


def row_defaults(defaults, n):
    """Upstream eval_worker repeats defaults to (N, 29); store one verified (29,) row."""
    a = np.asarray(defaults)
    if a.ndim == 2:
        require(a.shape == (n, 29), "defaults shape")
        finite(defaults=a)
        require(np.all(a == a[0:1]), "defaults rows differ")
        a = a[0]
    else:
        require(a.shape == (29,), "defaults shape")
        finite(defaults=a)
    return a.astype(np.float32, copy=True)


def labels(expert_raw, defaults, scales, ref, limits):
    finite(expert_raw=expert_raw, defaults=defaults, scales=scales, ref=ref, limits=limits)
    require((scales > 0).all() and limits.shape == (29, 2) and
            (limits[:, 1] - limits[:, 0] > .05).all(), "invalid scales or joint bounds")
    raw = defaults + np.clip(expert_raw, -100, 100)*scales
    target = raw.copy()
    target[..., 15:] = np.clip(raw[..., 15:], ref-.20, ref+.20)
    target = np.clip(target, limits[:, 0]+.025, limits[:, 1]-.025)
    return raw.astype(np.float32), target.astype(np.float32)


def check_action(target, student_target, raw_exec, defaults, scales):
    finite(target=target, student_target=student_target, raw_exec=raw_exec)
    require(np.array_equal(target, student_target), "target != student_target")
    expected = np.clip((student_target-defaults)/scales, -100, 100).astype(np.float32)
    require(np.array_equal(raw_exec, expected), "raw_exec mismatch")


def shadow_query(teacher, cmd, student_cmd, teacher_input, live, student_target, substitute=False):
    """The only expert call. Its return value never enters the physics branch."""
    expert, teacher_cmd = teacher.action()
    finite(expert=expert, teacher_cmd=teacher_cmd, student_cmd=student_cmd,
           teacher_input=teacher_input, cmd=cmd, student_target=student_target)
    require(expert.shape == student_target.shape == (len(live), 29), "action shape")
    for name, value in (("teacher_cmd", teacher_cmd), ("teacher_input", teacher_input),
                        ("student_cmd", student_cmd)):
        require(value.shape == cmd.shape and np.allclose(value[live], cmd[live], rtol=0, atol=1e-5),
                name + " mismatch")
    if substitute:
        expert = np.broadcast_to(np.linspace(-99., 99., 29, dtype=np.float32), expert.shape)
    return student_target, expert.copy(), teacher_cmd.copy()


def sig(a):
    return int.from_bytes(hashlib.blake2b(np.ascontiguousarray(a), digest_size=8).digest(), "little")


def obs_digest(obs):
    """R7 classic_data.encoded per lane. Preserve bool, float32 and sorted field order."""
    finite(**obs)
    return np.asarray([sig(np.asarray([sig(obs[k][i]) for k in sorted(obs)], np.uint64))
                       for i in range(len(obs["command"]))], np.uint64)


def slot_indices(times, available, selected, ages, ready):
    times, available = np.asarray(times, float), np.asarray(available, float)
    finite(capture=times, available=available, selected=selected, ages=ages)
    require(times.ndim == 1 and len(times) and times.shape == available.shape and
            np.all(np.diff(times) > 0) and np.all(np.diff(available) > 0) and
            (times <= available).all(), "camera clock")
    use = selected >= 0
    require(use[ready].all(), "missing ready depth")
    ids = np.searchsorted(times, selected)
    j = ids[use]
    require((j < len(times)).all() and np.array_equal(times[j], selected[use]), "unknown capture")
    now = np.nonzero(use)[0]*.02
    require((available[j] <= now+1.e-7).all(), "future depth")
    require(np.allclose(ages[use], np.clip(now-times[j], 0., 1.5), atol=1e-6, rtol=0),
            "incorrect depth age")
    return np.where(use, ids, -1).astype(np.int64)


def asnp(a):
    return a.detach().cpu().numpy()


class Streams:
    def __init__(self, cls, seeds):
        self.banks = [cls(1, b, augment=True) for b in seeds]
        self.data = [b.data[0] for b in self.banks]
        self.settings = []
        for seed, b in zip(seeds, self.banks):
            check = cls(1, seed, augment=True)
            require(b.rng.bit_generator.state == check.rng.bit_generator.state and
                    b._noise_scale[0] > 0 and b._drop_prob[0] > 0, "camera RNG/noise")
            self.settings.append([float(b._noise_scale[0]), float(b._drop_prob[0])])
        require(len(set(map(tuple, self.settings))) == len(seeds), "duplicate camera streams")

    def add(self, raw, when, pos, quat, fov, live):
        for i, b in enumerate(self.banks):
            s = slice(i, i+1)
            b.add(raw[s], when, pos[s], quat[s], fov[s], live[s])

    def select(self, i, when):
        return self.banks[i].select(0, when)


def camera_data(trial, x):
    images = dict(upper=trial.ref, defaults=trial.defaults, scales=trial.scales, limits=trial.limits)
    require(images["defaults"].shape == (29,) and images["scales"].shape == (29,) and
            images["upper"].shape == (14,) and images["limits"].shape == (29, 2),
            "sensor calibration shape")
    finite(**images)
    indices = []
    for i, lane in enumerate(trial.stream.data):
        a = {k: np.asarray(lane[k]) for k in SENSOR_KEYS}
        finite(**a)
        c = len(a["depth"])
        require(a["depth"].shape == a["depth_valid"].shape == (c, 54, 96) and
                a["depth"].dtype == np.uint16 and a["depth_intrinsics"].shape == (c, 3, 3) and
                a["depth_camera_pos_w"].shape == (c, 3) and
                a["depth_camera_quat_xyzw"].shape == (c, 4), "capture schema")
        indices.append(slot_indices(a["depth_time"], a["depth_available_time"],
                                    x["slots"][:, i], x["age"][:, i], x["ready"]))
        images.update({k+"_"+str(i): v for k, v in a.items()})
    return images, np.stack(indices, axis=1)


def checked_ticks(x, trial, result):
    t, n = x["live"].shape
    k = np.arange(t)
    finite(**x)
    require(n == trial.cfg.n and all(len(v) == t for v in x.values()), "incomplete tick stream")
    shapes = dict(state=(t, n, 114), cmd=(t, n, 3), req=(t, n, 3), teacher_cmd=(t, n, 3),
                  teacher_input=(t, n, 3), student_cmd=(t, n, 3), teacher_target=(t, n, 29),
                  teacher_raw_target=(t, n, 29), student_target=(t, n, 29), target=(t, n, 29),
                  out_first=(t, n, 29), out_last=(t, n, 29), expert_raw=(t, n, 29),
                  raw_exec=(t, n, 29), root=(t, n, 13), post=(t, n, 13), feet=(t, n, 2, 3),
                  force=(t, n, 4), fused4=(t, n, 4, 29), raw4=(t, n, 4, 29),
                  age=(t, n, 4), obs_digest=(t, n), alpha=(t, n), live=(t, n), bad=(t, n),
                  term=(t, n), reset=(t, n), teacher=(t, n), policy_called=(t, n),
                  student_executed=(t, n))
    for key, shape in shapes.items():
        require(x[key].shape == shape, "bad tick shape " + key)
    require(x["obs_digest"].dtype == np.uint64 and x["live"].dtype == np.bool_,
            "bad tick dtype")
    require(np.array_equal(x["ready"], k >= 9) and
            np.allclose(x["alpha"], np.clip((k[:, None]-9)/20., 0, 1), rtol=0, atol=1.e-6),
            "startup ready/alpha mismatch")
    active = x["live"]
    require(not x["teacher"].any() and np.array_equal(x["policy_called"], active & x["ready"][:, None])
            and np.array_equal(x["student_executed"], active), "student authority/call count")
    check_action(x["target"], x["student_target"], x["raw_exec"], trial.defaults, trial.scales)
    for key, lag in (("out_first", 2), ("out_last", 1)):
        use = active[lag:]
        require(np.allclose(x[key][lag:][use], x["target"][:-lag][use], rtol=0, atol=1e-6),
                "delay endpoint " + key)
    require(np.array_equal(x["state"][1:, :, 67:96][active[1:]], x["target"][:-1][active[1:]]),
            "previous target history")
    raw, target = labels(x["expert_raw"], trial.defaults, trial.scales, trial.ref, trial.limits)
    err = max(float(np.max(np.abs(raw-x["teacher_raw_target"]))),
              float(np.max(np.abs(target-x["teacher_target"]))))
    require(err <= 1e-6, "label mismatch")
    valid, fail = valid_rows(active, x["bad"], x["term"], x["reset"], x["ready"],
                             x["policy_called"], x["student_executed"], x["alpha"])
    require(t == trial.job["ticks"] or (t < trial.job["ticks"] and (fail < t).all()), "short rollout")
    stats = []
    for i, row in enumerate(result["rows"]):
        v = np.flatnonzero(valid[:, i])
        survived = bool(fail[i] == trial.job["ticks"])
        require(survived == row["survived"] and row["level"] == trial.job["levels"][i], "lane result")
        mx = float(x["post"][active[:, i], i, 0].max())
        stats.append(dict(lane=i, level=row["level"], k_fail=int(fail[i]), survived=survived,
                          valid_rows=len(v), queries=int(active[:, i].sum()),
                          cold_start_rows=int((active[:, i] & (x["alpha"][:, i] == 0)).sum()),
                          terminated=not survived, term_reasons=row.get("term_reasons", []),
                          last_valid_k=int(v[-1]) if len(v) else None,
                          max_x=mx, exited=mx > trial.profiles[i]["last"]))
    require(len(stats) == n, "missing lane")
    x["valid_row"] = valid
    lo, hi = min(10, t), min(29, t)
    diff = np.abs(target[lo:hi] - raw[lo:hi])[active[lo:hi]] if hi > lo else np.zeros(0, np.float32)
    audit = dict(cmd_mismatch_count=0, teacher_input_mismatch_count=0, target_student_mismatch_count=0,
                 max_label_recompute_err=err, non_finite_count=0, shadow_invariance_checked=False,
                 startup_clip_peak=float(diff.max(initial=0.)),
                 startup_saturation_rate=float((diff > 0).mean()) if diff.size else None,
                 failed_lane_rows=sum(r["valid_rows"] for r in stats if r["terminated"]))
    return stats, audit


def compact_ticks(x, slots, ticks):
    out = {}
    for key in ("state cmd req teacher_cmd teacher_input teacher_target teacher_raw_target "
                "student_target target alpha term reset ready policy_called student_executed "
                "valid_row root post feet force fused4 raw4 age obs_digest odom estimate floor "
                "expert_raw raw_exec student_cmd sent out_first out_last").split():
        a = x[key]
        if a.dtype.kind == "f" and key not in ("odom", "estimate", "floor"):
            a = a.astype(np.float32, copy=False)
        out[key] = a
    out.update(slots=np.asarray(slots, np.int64), slot_time=np.asarray(x["slots"], np.float64),
               pre_live=x["live"].astype(bool), bad_post=x["bad"].astype(bool))
    # Study stops if all lanes fail. Keep the requested timeline, never fabricate a live row.
    if len(slots) < ticks:
        for key, a in out.items():
            pad = [(0, ticks-len(a))]+[(0, 0)]*(a.ndim-1)
            out[key] = np.pad(a, pad, constant_values=-1 if key in ("slots", "slot_time") else 0)
    return out


def modify(job, route_modify=None):
    """Study.build source hooks, all anchored by its unique-match replacement checks."""
    def hooks(before, after, replace):
        if job["motion"] == "turn":
            route_modify(before, after, replace)
            replace("np.arange(n)+71223001", "np.asarray(trial.job['terrain_seeds'])")
        else:
            replace("bank = DepthBank(n, args.seed + 19000, augment=args.noisy_depth)",
                    "bank = trial.bank(DepthBank)")
            before("        _sc = np.any(np.abs(_des - _rat)", "        trial.sub.append(_des)")
        after("        post['bad'] = npcopy(this.reset_buf).astype(bool)",
              "        post['term'] = (npcopy(this.termination_manager.terminated).astype(bool)\n"
              "                       if getattr(this, 'termination_manager', None) is not None\n"
              "                       else np.zeros(len(this.reset_buf), dtype=bool))")
        before("                env.step({'actions': torch.as_tensor(raw_exec, dtype=torch.float32)})",
               "                trial.before_physics(step, target, raw_exec, alpha)")
        before("                trial.finish_step(step,post,term,raw,target)",
               "                trial.termination(post)")
    return hooks


def patched_source(source, ids):
    source = bc_eval.patch_student_source(source, ids["normalizer_path"])
    old = "TEACHER_REF = Path('/data/g1_stairs_work/multiskill_20261206/teachers/accepted/stairs_up.pt')"
    require(source.count(old) == 1, "teacher source drift")
    seed = "    install_wave2_terrains()"
    require(source.count(seed) == 1, "seed hook")
    source = source.replace(seed, "    import random\n    random.seed(args.seed)\n"
                            "    np.random.seed(args.seed)\n    torch.manual_seed(args.seed)\n"+seed)
    return source.replace(old, "TEACHER_REF = Path(%r)" % ids["teacher_checkpoint"])


def check_teacher_layout(cfg, teacher):
    groups = cfg.observation.groups
    actor, scan = groups["actor_state_obs"], groups["perception_obs"]
    require(actor.history_length == 5 and actor.history_time_major and actor.interval == 1
            and scan.history_length == 1 and scan.interval == 1, "teacher layout")
    scales = dict(base_ang_vel=.25, projected_gravity=1., command_lin_vel=1., command_ang_vel=1.,
                  command_stand=1., command_waist_dofs=1., command_base_height=2.,
                  ref_upper_dof_pos=1., dof_pos=1., dof_vel=.05, actions=1.)
    require(set(actor.terms) == set(scales) and all(actor.terms[k].scale == v for k, v in scales.items()),
            "teacher state terms")
    require(list(scan.terms) == ["height_measurements"], "teacher perception")
    term = scan.terms["height_measurements"]
    require(term.params["min_height"] == -.5 and term.params["max_height"] == .5 and term.scale == 1.,
            "perception limits")
    require([list(keys) for _, keys in teacher.actors] ==
            [["actor_state_obs", "perception_obs"], ["actor_state_obs"]], "expert ports")
    return dict(actor_noise=actor.enable_noise, perception_noise=scan.enable_noise,
                scan_noise=float(term.noise) if scan.enable_noise else 0.,
                terms={k: float(v.noise) for k, v in actor.terms.items()})


def check_height(env, root, scan, live, noise):
    """Read-only replay of Holosoma's yaw-rotated 2D FALCON scan including side cells."""
    from holosoma.managers.terrain.terms.locomotion import quat_apply_yaw
    terrain = env.terrain_manager.get_state("locomotion_terrain")
    points = quat_apply_yaw(env.base_quat.repeat(1, 160), terrain._height_scan_points, True)
    points = points + env.simulator.robot_root_states[:, None, :3]
    heights = asnp(terrain._falcon_heightfield_heights(points, terrain._measured_heights_xy_offset_points))
    expected = np.clip(root[:, 2:3]-float(getattr(env, "lidar_height_offset", .5))-heights, -.5, .5)
    require(np.allclose(scan[live], expected[live], rtol=0, atol=noise+1e-6), "2D height scan mismatch")


def actor_tap(trial, actor, keys):
    original = actor.act_inference

    def checked(inputs):
        actual = asnp(inputs["actor_obs"])
        expected = np.concatenate([trial.packed[k] for k in keys], axis=1)
        require(np.array_equal(actual, expected), "expert packed input mismatch")
        trial.actor_calls += 1
        return original(inputs)

    actor.act_inference = checked


def rng_digest(trial):
    torch = trial.teacher.torch
    h = hashlib.sha256()
    h.update(repr(random.getstate()).encode())
    state = np.random.get_state()
    h.update(state[1].tobytes())
    h.update(repr(state[2:]).encode())
    for s in (torch.get_rng_state(), torch.cuda.get_rng_state(), trial.student.generator.get_state()):
        h.update(asnp(s).tobytes())
    for b in trial.stream.banks:
        h.update(encode(b.rng.bit_generator.state).encode())
    return h.hexdigest()


def trial_type(base, study, job, req, ids, substitute):
    straight = job["motion"] == "straight"

    class Dagger(base):
        def __init__(self, cfg):
            super().__init__(cfg)
            self.job = job
            self.needed_teacher = True
            self.teacher_mode = False
            self.req = req.copy()
            self.calls = 0
            self.actor_calls = 0
            self.previous_frames = None
            self.slices = {}
            
            if not straight:
                from route_control import approach_pose
                self.delta, self.azimuth = approach_pose(req)
                if job["variant"].endswith("m04"):
                    self.delta[0] -= .04

        def install(self):
            scene.install_turn(job)
            study.approach.trim_cache()

        def bank(self, cls):
            self.stream = Streams(cls, job["camera_seeds"])
            return self.stream

        def control_setup(self, env, cfg, ckpt, schedule, ref, tick, active, initial,
                          term, last_target, first_response):
            require(cfg.training.seed == job["seed"] and abs(float(env.dt)-.02) < 1e-7 and
                    abs(float(env.sim_dt)-.002) < 1e-7 and cfg.simulator.config.sim.control_decimation == 10
                    and cfg.termination.terms and not self.teacher_mode, "clock, seed or protection")
            study.Study.control_setup(self, env, cfg, ckpt, schedule, ref, tick, active, initial,
                                      term, last_target, first_response)
            self.layout = check_teacher_layout(cfg, self.teacher)
            for actor, keys in self.teacher.actors:
                actor_tap(self, actor, keys)

        def setup(self, terrain, initial, levels, cols, schedule, term):
            require(len(term._paper_harness["delay_line"]) == 15, "30 ms delay")
            require(len(schedule) == job["ticks"], "schedule length")
            require(list(levels) == job["levels"] and list(cols) == [i % 8 for i in range(job["n"])],
                    "terrain layout")
            np.testing.assert_array_equal(schedule[:, :, :3], np.repeat(req[:, None], job["n"], axis=1))
            self.profiles = scene.verify_grid(job, terrain.terrain)
            finite(initial=initial, schedule=schedule)
            xy = np.array([[p["first"], p["center_y"]] for p in self.profiles])
            xy += [-14.25, 0.] if straight else self.delta
            np.testing.assert_allclose(initial[:, :2], xy, rtol=0, atol=1e-5)
            self.initial = initial.copy()
            self.grid_sha = scene.digest(terrain.terrain.height_field_raw)
            self.mesh_sha = scene.digest(np.asarray(terrain.terrain.mesh.vertices))
            super().setup(terrain, initial, levels, cols, schedule, term)

        def prime(self, student, bank, online, fk, capture, phase, rotation, defaults, scales, ref):
            self.student = student
            self.defaults, self.scales, self.ref = (row_defaults(defaults, job["n"]),
                                                    np.asarray(scales).copy(), np.asarray(ref).copy())
            require(student.use_fusion and student.det_z0 and student.ddim_steps == 2 and
                    student.replan_frames == 1 and not student.rolling and
                    float(student.guidance_scale) == 0. and
                    student.info["sampler_seed"] == job["adapter_seed"] and
                    student.info["checkpoint_sha256"] == ids["student_sha256"] and
                    student.info["normalizer_sha256"] == NORMALIZER_SHA and
                    student.info["command_cfg_mode"] == "off" and student.info["command_cfg_scale"] == 1.
                    and student.stats == bc_eval.normalizer_fields(ids["normalizer_path"]), "student runtime")
            require(student.info["step"] in ((30000,) if ids["student_sha256"] == STUDENT_SHA else (1000, 2000)),
                    "only the frozen parent or P1 milestones")
            self.policy_path = str(Path(sys.modules["policy"].__file__).resolve())
            require(bc_eval.sha256_file(self.policy_path) == POLICY_SHA, "runtime policy.py identity")
            self.plan = np.zeros((job["n"], 4, 29), np.float32)
            self.encoded = np.zeros(job["n"], np.uint64)
            self.input_cmd = np.zeros((job["n"], 10, 3), np.float32)
            denoise = student.sampler.denoise

            def tap(obs, za, zs):
                require(self.calls == self.tick-9, "unexpected denoiser call")
                values = {k: asnp(v) for k, v in obs.items()}
                require(set(values) == {"state", "base_velocity_valid", "command", "upper_reference",
                                       "pointmap", "depth_age"} and not values["base_velocity_valid"].any(),
                        "student observation schema")
                for key in ("command", "state"):
                    data = np.stack(self.data["cmd" if key == "command" else key][-10:], axis=1)
                    if key == "state":
                        data[..., 61:64] = 0
                    mu, sd = [np.asarray(student.stats[key][s], np.float32)[:data.shape[-1]]
                              for s in ("mean", "std")]
                    np.testing.assert_array_equal(values[key], (data-mu)/sd)
                    if key == "command":
                        self.input_cmd = values[key]*sd+mu
                        np.testing.assert_allclose(self.input_cmd, data, rtol=0, atol=1e-5)
                np.testing.assert_array_equal(values["upper_reference"],
                                              np.broadcast_to(np.r_[self.ref, 1.], (job["n"], 10, 15)))
                np.testing.assert_array_equal(values["depth_age"], np.stack(online.ages))
                np.testing.assert_array_equal(values["pointmap"], np.stack(online.maps))
                self.encoded = obs_digest(values)
                action, state = denoise(obs, za, zs)
                self.plan = asnp(action[:, :4]).copy()
                self.calls += 1
                return action, state

            student.sampler.denoise = tap

        def command(self, step, cmd, online):
            self.tick = step
            np.testing.assert_array_equal(cmd, np.broadcast_to(req[step], cmd.shape))
            self.record(floor=[t.floor for t in online.trackers])
            if straight:
                return study.Study.command(self, step, cmd, online)
            angles = np.array([t.yaw_o for t in online.trackers])
            pos = np.stack([t.pos_o for t in online.trackers])
            preview = self.route.observation(step, cmd, angles)
            applied = self.route.apply(step, cmd, angles, pos)
            np.testing.assert_allclose(preview, applied, rtol=0, atol=1e-6)
            study.approach.record(self, step, online)
            self.record(req=cmd, cmd=applied, estimate=angles, odom=pos)
            return applied

        def teacher_frame(self, root, live):
            env = self.teacher.env
            buf = env.observation_manager._frame_buffers["actor_state_obs"]
            frames = {k: asnp(v) for k, v in buf.items()}
            n = len(live)
            packed = np.concatenate([frames[k] for k in sorted(frames)], axis=2)
            require(packed.shape[:2] == (n, 5), "teacher history length")
            if self.previous_frames is not None:
                np.testing.assert_array_equal(packed[live, :-1], self.previous_frames[live, 1:])
                np.testing.assert_array_equal(frames["actions"][live, -1], self.data["raw_exec"][-1][live])
            self.previous_frames = packed.copy()
            both = np.concatenate([frames["command_lin_vel"], frames["command_ang_vel"]], axis=2)
            history = np.stack([self.data["cmd"][max(0, k)] for k in range(self.tick-4, self.tick+1)], axis=1)
            np.testing.assert_allclose(both[live], history[live], rtol=0, atol=1.e-5)
            scan = asnp(env.obs_buf_dict["perception_obs"]).reshape(n, 160)
            self.packed = dict(actor_state_obs=packed.reshape(n, -1), perception_obs=scan)
            finite(**self.packed)
            np.testing.assert_array_equal(self.packed["actor_state_obs"], asnp(env.obs_buf_dict["actor_state_obs"]))
            check_height(env, root, scan, live, self.layout["scan_noise"])
            if self.tick in (0, 9, 29, 100, 130, 415, 420, 460, 468):
                for name, a in self.packed.items():
                    self.slices["k%d_%s" % (self.tick, name)] = a.copy()
            return both[:, -1]

        def select(self, step, student, student_target, student_raw, limits, defaults, scales,
                   ref, cmd, base_h, gravity, footpos, root, live):
            require(student.ready == (step >= 9) and self.calls == max(0, step-8) and
                    abs(student.now-step*.02) < 1e-7, "ready/clock")
            self.limits = limits.copy()
            teacher_input = self.teacher_frame(root, live)
            student_cmd = student.command_history[-1]
            chosen, act, teacher_cmd = shadow_query(self.teacher, cmd, student_cmd, teacher_input,
                                                    live, student_target, substitute)
            require(self.actor_calls == 2*(step+1), "teacher call count")
            raw, label = labels(act, defaults, scales, ref, limits)
            self.record(student_cmd=student_cmd, teacher_input=teacher_input, teacher_cmd=teacher_cmd,
                        teacher_target=label, teacher_raw_target=raw, expert_raw=act,
                        student_target=student_target, teacher=np.zeros_like(live), ready=student.ready,
                        policy_called=live & student.ready, raw4=self.plan, input_cmd=self.input_cmd,
                        fused4=asnp(student.previous_plan) if student.ready else np.zeros_like(self.plan),
                        obs_digest=self.encoded)
            return chosen

        def before_physics(self, step, target, raw_exec, alpha):
            require(self.actor_calls == 2*(step+1), "missing synchronous teacher")
            check_action(target, self.data["student_target"][-1], raw_exec, self.defaults, self.scales)
            self.record(raw_exec=raw_exec, alpha=np.full(job["n"], alpha, np.float32),
                        student_executed=self.data["live"][-1])

        def termination(self, post):
            require("term" in post and "bad" in post, "pre-reset termination missing")
            self.record(term=post["term"].astype(bool), reset=post["bad"].astype(bool))

        def finish_step(self, step, post, term, raw, target):
            study.Study.finish_step(self, step, post, term, raw, target)
            queue = term._paper_harness["delay_line"]
            require(len(queue) == 15 and len(self.sub) == 10, "delay queue or control decimation")
            self.record(out_first=self.sub[0], out_last=self.sub[-1],
                        queue=sig(np.stack([asnp(v) for v in queue])),
                        drive=sig(np.stack(self.sub)), rng=np.frombuffer(bytes.fromhex(rng_digest(self)), dtype=np.uint8))
            self.sub.clear()

        def save(self):
            # Study calls this before assembling result.json. Publication needs both.
            require(self.calls == max(0, len(self.data["live"])-9), "student calls")

        def finalize(self, result):
            result.update(arm="stop", release_after_stop=False)
            (self.out / "result.json").write_text(encode(result))

    return Dagger


def run_study(job, ids, r7, scratch, req, substitute=False):
    """Exactly one simulator lifetime per process, including the optional isolation control."""
    require(__debug__, "R7 scoring requires Python assertions")
    straight = job["motion"] == "straight"
    factory = bc_eval.straight_options if straight else bc_eval.turn_options
    cfg = factory("p1_%d" % job["seed"], job["n"], ids["student_checkpoint"])
    cfg.seed = job["seed"]
    cfg.split = job["split"]
    cfg.official_acceptance = False
    cfg.beta = 0.
    if straight:
        cfg.warm_seed = job["terrain_seeds"][0]
    with bc_eval._chdir(r7), bc_eval._r7_imports(r7):
        sys.path.insert(0, str(r7.parent / "multiskill_20261206/scripts"))
        import stairs
        import study
        import full_stick
        require(Path(study.__file__).resolve().parent == r7, "unexpected R7 module")
        if straight:
            base, hook = full_stick.FullStick, None
        else:
            import route
            base, hook = route.Route, route.modify
        cls = trial_type(base, study, job, req, ids, substitute)
        trials = []

        def capture(opt):
            trial = cls(opt)
            trials.append(trial)
            return trial

        builder = study.upstream.build_diag_patched_source
        with patch.object(stairs, "HOME", scratch), patch.object(study.approach, "LENGTH", 28.), \
                patch.object(study.upstream, "build_diag_patched_source", lambda: patched_source(builder(), ids)), \
                patch.object(sys, "argv", list(sys.argv)):
            study.execute(cfg, capture, modify(job, hook))
        trial, = trials
        result = json.loads((trial.out / "result.json").read_bytes())
        adapter = json.loads((trial.out / "adapter_identity.json").read_bytes())
        actual = json.loads((trial.out / "config.json").read_bytes())
        require(actual == vars(cfg) and result["actor_checkpoint"] == ids["student_checkpoint"]
                and result["actor_sha256"] == ids["student_sha256"] and result["teacher_sha256"] == TEACHER_SHA
                and result["seed"] == job["seed"] and result["delay_ticks"] == 15
                and result["delay_substeps"] == 6 and result["noisy_depth"] and result["onboard_harness"]
                and result.get("ground_static_readback") == 1.0
                and result.get("ground_dynamic_readback") == 0.85
                and result.get("foot_mu_left_readback_eq_precreate") is True
                and result.get("foot_mu_right_readback_eq_precreate") is True
                and float(result.get("non_foot_max_diff", 1.)) == 0.0
                and adapter["det_z0"] is True, "runtime identity")
        runtime = bc_eval.validate_identity(ids["student_checkpoint"], ids["normalizer_path"], result,
                                            actual, adapter, job["motion"], job["n"])
        require(runtime["student"]["sha256"] == ids["student_sha256"] and
                runtime["normalizer"]["sha256"] == NORMALIZER_SHA, "identity changed")
        x = {k: np.asarray(v) for k, v in trial.data.items()}
        if straight:
            from field_report import command_audit
            command = command_audit(x, actual, 1400)
        else:
            import route_score
            command = route_score.command(x, actual)
        require(not any(v for k, v in command.items() if "mismatch" in k or
                        k in ("request_change_ticks", "history_errors")), "heading/command audit")
        return trial, result, runtime, x


def evidence(x, images):
    keys = ("root post state feet force live bad term reset target raw_exec sent queue drive "
            "cmd req raw4 fused4 obs_digest slots age odom estimate floor rng").split()
    return {**{k: scene.digest(x[k]) for k in keys},
            **{k: scene.digest(v) for k, v in images.items()}}


def preflight(job, ids, r7, out):
    require(job in scene.jobs(), "unregistered job")
    p2_sha = "a24e16676dbb9eb563ce3c94432f6b843218b39548d1767421e876321a7b4499"
    exp_parent = p2_sha if job["job_id"].startswith("p2_") else STUDENT_SHA
    require(job["split"] == "dev" or ids["student_sha256"] == exp_parent, "collection parent")
    original = Path(ids["normalizer_path"]).parent
    banned = ("fixed", "train", "val") if job["split"] == "dev" else ("fixed", "train", "val", "dev")
    require(out != original.parent and original.parent not in out.parents and
            all(k not in out.parts for k in banned), "output isolation")
    scene.audit_profiles(original)
    req = scene.requests(job, r7)
    if job["motion"] == "turn":
        with bc_eval._r7_imports(r7):
            from route_control import approach_pose
        delta, angle = approach_pose(req)
        if job["variant"].endswith("m04"):
            delta[0] -= .04
        # Sweep the full nominal [0, 415) approach path relative to the first riser.
        u = req[:415].astype(float)
        inc = .02*u[:, 2]
        heading = angle + np.cumsum(inc) - inc/2.
        steps = .02*u[:, 0, None]*np.stack([np.cos(heading), np.sin(heading)], axis=1)
        path = np.vstack((delta[None, :], delta[None, :] + np.cumsum(steps, axis=0)))
        # Conservative bounding disk for the initial standing footprint.
        for i in range(job["n"]):
            edge = np.flatnonzero(np.diff(scene.expected_grid(job, i)[:, 80]) < 0)[0]*.05
            require(np.isfinite(angle) and .5 < edge+delta[0] < edge-.5 and abs(delta[1]) < 3.5,
                    "initial turn footprint outside landing")
            wx = edge + path[:, 0]
            require(np.isfinite(wx).all() and wx.min() >= .5 and wx.max() <= edge + .05 and
                    np.abs(path[:, 1]).max() <= 3.5, "full turn footprint outside landing")
    return req


def batch_meta(job, ids, trial, runtime, stats, audit):
    return dict(**job, **ids, format=FORMAT, official_acceptance=False,
                student_only=True, teacher_authority=False, beta=0., cfg_mode="off", cfg_scale=1.,
                det_z0=True, full_stick=True, use_fusion=True, delay_substeps=6, delay_ms=30,
                delay_ticks=15, control_decimation=10, dt=.02, sim_dt=.002, runtime=runtime,
                policy_path=trial.policy_path, policy_sha256=POLICY_SHA, step=int(trial.student.info["step"]),
                camera_noise=trial.stream.settings, noisy_depth=True, teacher_layout=trial.layout,
                sensor_format="bc_lane_uint16_mm_v1", slot_units="capture_index",
                obs_digest_algorithm="classic_data.encoded", actual_ticks=len(trial.data["live"]),
                profile_records=trial.profiles, grid_sha256=trial.grid_sha, mesh_sha256=trial.mesh_sha,
                first_riser_x=[p["first"] for p in trial.profiles],
                last_riser_x=[p["last"] for p in trial.profiles], initial_root=trial.initial,
                entry_margin=[p["first"]-xy[0] for p, xy in zip(trial.profiles, trial.initial)],
                request_sha256=scene.digest(trial.req), lane_stats=stats, audit=audit)


def args_common(parser):
    for name in ("student", "normalizer", "out"):
        parser.add_argument("--"+name, required=True, type=Path)
    parser.add_argument("--teacher", type=Path,
                        default=Path("/data/g1_stairs_work/multiskill_20261206/teachers/accepted/stairs_down.pt"))
    parser.add_argument("--r7-dir", type=Path)


def r7_path(path):
    r7 = bc_eval.locate_r7_dir(path)
    require(path is None or clean_path(path) == r7, "requested R7 workspace missing")
    return r7


def main():
    p = argparse.ArgumentParser(description=__doc__)
    args_common(p)
    p.add_argument("--job-id", required=True, help="p1_train_straight, p1_train_turn, p2_train_straight, p2_train_turn, motion or exact run seed")
    p.add_argument("--student-sha256", help="trusted rollout checkpoint SHA for Round-2+ DAgger collection")
    p.add_argument("--split", choices=["train"], default="train", help="dev is evaluation only")
    p.add_argument("--batch-index", type=int)
    p.add_argument("--verify-shadow-invariance", action="store_true")
    p.add_argument("--shadow-control", action="store_true", help=argparse.SUPPRESS)
    args = p.parse_args()
    job = scene.select_job(args.job_id, args.split, args.batch_index)
    ids = identity(args.student, args.normalizer, args.teacher, args.student_sha256)
    root, r7 = clean_path(args.out), r7_path(args.r7_dir)
    req = preflight(job, ids, r7, root)
    prefix = "%s-%d-" % (job["motion"], job["seed"])
    folder = root / "train"
    require(not folder.is_symlink() and not list(folder.glob(prefix+"*")), "duplicate or symlinked batch")
    folder.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix=".p1-", dir=str(root)) as temp:
        base = Path(temp)
        if args.verify_shadow_invariance:
            require(not args.shadow_control, "nested control")
            control_root = base / "control"
            # Native IsaacGym, cache trimming and the delay harness patch process globals.
            subprocess.run([sys.executable, "-B", str(Path(__file__).resolve()), "--job-id", str(job["seed"]),
                            "--student", ids["student_checkpoint"], "--normalizer", ids["normalizer_path"],
                            "--teacher", ids["teacher_checkpoint"], "--out", str(control_root),
                            "--r7-dir", str(r7), "--shadow-control"], check=True)
        scratch = base / "primary"
        trial, result, runtime, x = run_study(job, ids, r7, scratch, req, args.shadow_control)
        stats, audit = checked_ticks(x, trial, result)
        images, slots = camera_data(trial, x)
        if args.shadow_control:
            with (root / "control.json").open("x") as f:
                f.write(encode(evidence(x, images)))
            return
        if args.verify_shadow_invariance:
            control = json.loads((control_root / "control.json").read_bytes())
            primary = evidence(x, images)
            require(control == primary, "shadow substitution changed %s" %
                    sorted(k for k in primary if primary[k] != control.get(k)))
            audit.update(shadow_invariance_checked=True, shadow_evidence=primary)
        meta = batch_meta(job, ids, trial, runtime, stats, audit)
        dest = folder / (prefix+bc_eval.sha256_json({**job, **ids})[:10])
        publish = scratch / "publish"
        publish.mkdir()
        np.savez_compressed(publish / "ticks.npz", **compact_ticks(x, slots, job["ticks"]))
        np.savez_compressed(publish / "sensors.npz", **images, **trial.slices)
        meta["payload_sha256"] = {name: bc_eval.sha256_file(publish / name)
                                  for name in ("ticks.npz", "sensors.npz")}
        meta["compressed_bytes_per_lane_tick"] = sum(a.stat().st_size for a in publish.iterdir()) / x["live"].size
        (publish / "dagger_meta.json").write_text(encode(meta))
        require(not dest.exists(), "batch already exists")
        publish.rename(dest)
        print(dest, sum(s["valid_rows"] for s in stats), "valid rows")


if __name__ == "__main__":
    main()
