"""Standalone CPU unit tests for R8-v2 rt_collect.py (no simulator, GPU or data)."""
from __future__ import annotations

import json
import sys
import tempfile
import types
import unittest
from collections import defaultdict
from pathlib import Path
from unittest import mock

import numpy as np

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

import bc_collect  # noqa: E402
import bc_native  # noqa: E402
import bc_startup_collect  # noqa: E402
import rt_collect  # noqa: E402


JOBS = [
    {"seed": 82710000, "scenario": "straight", "split": "train", "n": 8,
     "variant": "normal", "delay_substeps": 6, "dr": False},
    {"seed": 82711000, "scenario": "flat", "split": "val", "n": 8,
     "variant": "long", "delay_substeps": 4, "dr": True},
]

PARAMS = {"static": 1.0, "dynamic": 0.85, "foot_mu_left": 1.0, "foot_mu_right": 1.0,
          "kp_scale": [1.0, 0.98, 1.02, 0.97, 1.0, 0.99]}


def _mod(name, **attrs):
    m = types.ModuleType(name)
    for k, v in attrs.items():
        setattr(m, k, v)
    return m


def _fake_scene(jobs=None):
    jobs = JOBS if jobs is None else jobs
    return _mod("rt_scene", jobs=lambda: jobs,
                requests=lambda job: np.zeros((35, 3), dtype=np.float32),
                place=lambda sim, terrain, job: {"placed": True},
                install=lambda n, seed, scenario: {"installed": True})


def _fake_physics():
    def params(job):
        return dict(PARAMS)

    def apply_initial(job, sim, term):
        sim.dof_pos = np.array(sim.dof_pos, dtype=np.float32, copy=True)
        sim.dof_pos[0, 0] += 0.02
        return {"joint_offset": np.zeros(4), "kp_scale": np.ones(6), "applied": True}

    def push(job, sim, step, live):
        live = np.asarray(live, dtype=bool)
        fake_physics.push_lives.append(live.copy())
        out = np.zeros((int(job["n"]), 2), dtype=np.float32)
        if step == 3:
            out[live, 0] = 0.35
        return out

    fake_physics = _mod("rt_physics", parameters=params, apply_initial=apply_initial, push=push)
    fake_physics.push_lives = []
    return fake_physics


class _FakeEnv:
    def __init__(self):
        self.obs_buf_dict = {"perception_obs": np.zeros(1)}


class _FakeTeacher:
    def __init__(self, act, teacher_cmd):
        self.env = _FakeEnv()
        self.act = act
        self.teacher_cmd = teacher_cmd
        self.calls = 0

    def action(self):
        self.calls += 1
        return self.act, self.teacher_cmd


class _FakeBank:
    def __init__(self, N):
        rng = np.random.default_rng(123)
        self.data = [{
            "depth": [rng.integers(0, 1000, size=(54, 96), dtype=np.uint16)],
            "depth_valid": [np.ones((54, 96), dtype=np.uint8)],
            "depth_time": [0.1],
            "depth_available_time": [0.1 + 1.0 / 30.0],
            "depth_intrinsics": [np.eye(3, dtype=np.float32)],
        } for _ in range(N)]


def _synthetic_ticks(T=35, N=8, seed=5):
    rng = np.random.default_rng(seed)
    root = np.zeros((T, N, 13), dtype=np.float32)
    root[:, :, 3] = 1.0
    raw = rng.normal(size=(T, N, 29)).astype(np.float32)
    target = rng.normal(size=(T, N, 29)).astype(np.float32)
    label = raw.copy()
    label[bc_startup_collect.FULL_POLICY_TICK:] = target[bc_startup_collect.FULL_POLICY_TICK:]
    alpha = np.asarray([bc_startup_collect.ramp_alpha(k) for k in range(T)], dtype=np.float32)
    force = rng.uniform(0.0, 400.0, size=(T, N, 4)).astype(np.float32)
    return {
        "state": rng.normal(size=(T, N, 114)).astype(np.float32),
        "root": root,
        "cmd": rng.normal(size=(T, N, 3)).astype(np.float32),
        "req": rng.normal(size=(T, N, 3)).astype(np.float32),
        "live": np.ones((T, N), dtype=np.bool_),
        "teacher_target": label,
        "teacher_cmd": rng.normal(size=(T, N, 3)).astype(np.float32),
        "slots": np.ones((T, N, 4), dtype=np.float32),
        "age": np.zeros((T, N, 4), dtype=np.float32),
        "odom": rng.normal(size=(T, N, 3)).astype(np.float32),
        "estimate": rng.normal(size=(T, N)).astype(np.float32),
        "floor": rng.normal(size=(T, N)).astype(np.float32),
        "force": force,
        "feet": rng.normal(size=(T, N, 2, 3)).astype(np.float32),
        "ready": np.ones((T, N), dtype=np.bool_),
        "post": root.copy(),
        "body_pos": rng.normal(size=(T, N, 30, 3)).astype(np.float32),
        "body_lin_vel": rng.normal(size=(T, N, 30, 3)).astype(np.float32),
        "foot_sole_rot": rng.normal(size=(T, N, 2, 6)).astype(np.float32),
        "foot_contact": (force > 10.0).astype(np.uint8),
        "scheduled": rng.normal(size=(T, N, 3)).astype(np.float32),
        "height_scan": rng.normal(size=(T, N, 16, 10)).astype(np.float32),
        "alpha": alpha,
        "teacher_raw_target": raw,
        "target": target,
        "push_xy": rng.normal(size=(T, N, 2)).astype(np.float32),
    }


class TestDelayAndPaperHarness(unittest.TestCase):
    def test_upstream_uses_2ms_substeps_and_5ms_units(self):
        p = HERE.parent / "multiskill_20261206/scripts/eval_multiskill_dp.py"
        src = p.read_text()
        self.assertIn("delay_ticks = (5 * int(args.delay_substeps) + 1) // 2", src)
        self.assertIn("fps=500, control_decimation=10", src)
        self.assertIn("abs(float(env.sim_dt) - 0.002) < 1e-6", src)
        self.assertIn("delay_ms=args.delay_substeps * 5", src)

    def test_delay_profile_actual_and_nominal(self):
        self.assertEqual(rt_collect.delay_ticks(4), 10)
        self.assertEqual(rt_collect.delay_ticks(5), 13)
        self.assertEqual(rt_collect.delay_ticks(6), 15)
        self.assertEqual(rt_collect.delay_record(4)["delay_ms"], 20.0)
        self.assertEqual(rt_collect.delay_record(5)["delay_ms"], 26.0)
        self.assertEqual(rt_collect.delay_record(5)["delay_nominal_ms"], 25.0)
        self.assertEqual(rt_collect.delay_record(6)["delay_ms"], 30.0)
        with self.assertRaises(ValueError):
            rt_collect.delay_ticks(3)

    def test_worker_argv_uses_job_delay_and_physics_params(self):
        with tempfile.TemporaryDirectory() as td:
            trial = types.SimpleNamespace(
                teacher_path=Path(td) / "teacher.pt", out=Path(td) / "out",
                terrain="stairs_down", steps=35,
            )
            job = dict(JOBS[1], scenario="straight", terrain="stairs_down", delay_substeps=4)
            argv = rt_collect.worker_argv(None, trial, job, PARAMS)
            self.assertEqual(argv[argv.index("--delay-substeps") + 1], "4")
            self.assertEqual(argv[argv.index("--static") + 1], "1.0")
            self.assertEqual(argv[argv.index("--dynamic") + 1], "0.85")
            self.assertEqual(argv[argv.index("--foot-mu-left") + 1], "1.0")
            self.assertEqual(argv[argv.index("--foot-mu-right") + 1], "1.0")
            self.assertEqual(argv[argv.index("--cfg-mode") + 1], "off")
            self.assertEqual(argv[argv.index("--vx") + 1], "0.55")
            self.assertAlmostEqual(float(argv[argv.index("--seconds") + 1]), 0.7)
            self.assertNotIn("--student", argv)
            self.assertNotIn("--noisy-depth", argv)
            self.assertNotIn("--slopes-profile", argv)
            trial.terrain = "flat"
            job["delay_substeps"] = 5
            argv = rt_collect.worker_argv(None, trial, job, PARAMS)
            self.assertEqual(argv[argv.index("--delay-substeps") + 1], "5")
            self.assertEqual(argv[argv.index("--slopes-profile") + 1], "cap_25deg")


class TestJobAndOpt(unittest.TestCase):
    def test_select_seed_unique(self):
        with mock.patch.dict(sys.modules, {"rt_scene": _fake_scene()}):
            job = rt_collect.select_job(82710000)
            self.assertEqual(job["scenario"], "straight")
            with self.assertRaises(ValueError):
                rt_collect.select_job(999)
        with mock.patch.dict(sys.modules, {"rt_scene": _fake_scene(JOBS + [dict(JOBS[0])])}):
            with self.assertRaises(ValueError):
                rt_collect.select_job(82710000)

    def test_parse_args_old_opt_and_job(self):
        with mock.patch.dict(sys.modules, {"rt_scene": _fake_scene()}):
            opt = rt_collect.parse_args(["--data", "/tmp/rt-data", "--seed", "82711000"])
        self.assertEqual(opt.split, "val")
        self.assertEqual(opt.scenario, "flat")
        self.assertEqual(opt.n, 8)
        self.assertEqual(opt.seed, 82711000)
        self.assertEqual(opt.rt_job["delay_substeps"], 4)
        self.assertEqual(opt.policy, "teacher")
        self.assertTrue(opt.loop and opt.trim)
        self.assertFalse(opt.release)
        self.assertEqual(opt.restore_at, bc_native.N_TICKS)
        self.assertEqual(opt.lateral_gain, 0.25)
        self.assertEqual(opt.cap, 0.28)
        with self.assertRaises(ValueError):
            rt_collect.validate_job(dict(JOBS[0], delay_substeps=7))
        with self.assertRaises(ValueError):
            rt_collect.validate_job(dict(JOBS[0], scenario="bad"))

    def test_old_command_motion_and_yaw_routing(self):
        import bc_scene
        self.assertIs(rt_collect.RTCollect.command, bc_collect.BCCollect.command)
        self.assertEqual(rt_collect.motion_for("straight"), "straight")
        self.assertEqual(rt_collect.motion_for("turn"), "turn")
        self.assertEqual(rt_collect.motion_for("flat"), bc_native.motion_scenario("flat"))
        for scenario in ("stairs_up", "gap", "slopes", "low_platforms",
                         "stepping_stones_columns"):
            self.assertEqual(rt_collect.motion_for(scenario),
                             bc_native.motion_scenario(scenario))
        T, N = 35, 8
        req = np.zeros((T, 3), dtype=np.float32)
        req[10:, 0] = 0.55
        req[20:25, 2] = -0.30
        trial = rt_collect.RTCollect.__new__(rt_collect.RTCollect)
        trial.cfg = types.SimpleNamespace(n=N, split="train")
        trial.req = req
        trial.motion = rt_collect.motion_for("flat")
        sched = trial.schedule(np.zeros((T, N, 5), dtype=np.float32))
        signs = np.asarray(bc_scene.yaw_signs("turn", N, "train"), dtype=np.float32)
        np.testing.assert_allclose(sched[:, :, 2], req[:, None, 2] * signs[None, :])
        self.assertEqual(trial.yaw_signs.tolist(), signs.tolist())
        self.assertTrue(np.all(sched[:10, :, 3] == 1.0))
        self.assertTrue(np.all(sched[10:, :, 3] == 0.0))


class TestStartupSelectAndPhysicsHooks(unittest.TestCase):
    def _trial(self, N=8, delay=5, scenario="flat"):
        trial = rt_collect.RTCollect.__new__(rt_collect.RTCollect)
        trial.cfg = types.SimpleNamespace(n=N)
        trial.job = dict(JOBS[0], scenario=scenario, delay_substeps=delay, n=N)
        trial.scenario = scenario
        trial.data = defaultdict(list)
        cmd = np.zeros((N, 3), dtype=np.float32)
        trial.data["cmd"].append(cmd)
        trial.data["teacher_input"].append(cmd)
        act = np.zeros((N, 29), dtype=np.float32)
        act[:, 0] = 1.0
        trial.teacher = _FakeTeacher(act, cmd)
        q0 = np.tile(np.arange(29, dtype=np.float32) * 0.001, (N, 1))
        q0[:, 1] += np.arange(N, dtype=np.float32) * 0.002
        trial.startup_q = q0
        trial.delay_ticks_actual = rt_collect.delay_ticks(delay)
        return trial

    def test_select_stand_ramp_labels_and_height_scan_copy(self):
        N = 8
        trial = self._trial(N=N, delay=5)
        defaults = np.zeros(29, dtype=np.float32)
        scales = np.ones(29, dtype=np.float32)
        limits = np.stack([np.full(29, -100.0), np.full(29, 100.0)], axis=1).astype(np.float32)
        ref = np.zeros(14, dtype=np.float32)
        live = np.ones(N, dtype=bool)
        footpos = np.zeros((N, 2, 3), dtype=np.float32)
        root = np.zeros((N, 13), dtype=np.float32)
        results = {}
        for step in (0, 9, 10, 28, 29, 30):
            payload = (np.arange(N * 160, dtype=np.float32).reshape(N, 160)
                       + step * 10000.0)
            trial.teacher.env.obs_buf_dict["perception_obs"] = payload
            out = trial.select(step, np.zeros((N, 3), np.float32), limits, defaults,
                               scales, ref, footpos, root, live)
            results[step] = out
            # Recorded height scan must be a copy of this tick's action-time obs.
            payload[:] = -999.0
        self.assertEqual(trial.teacher.calls, 6)
        self.assertEqual(trial.data["height_scan"][0].shape, (N, 16, 10))
        np.testing.assert_array_equal(
            trial.data["height_scan"][0],
            np.arange(N * 160, dtype=np.float32).reshape(N, 16, 10),
        )
        np.testing.assert_array_equal(
            trial.data["height_scan"][2],
            (np.arange(N * 160, dtype=np.float32).reshape(N, 16, 10) + 100000.0),
        )
        # k0..9 hold the actual per-lane startup_q, then 5% per tick ramp,
        # and k>=29 is the original clipped target.
        np.testing.assert_allclose(results[0], trial.startup_q)
        raw = defaults + 1.0
        raw[1:] = 0.0
        np.testing.assert_allclose(
            results[10], trial.startup_q + 0.05 * (raw[None, :] - trial.startup_q)
        )
        self.assertEqual(float(trial.data["alpha"][0]), 0.0)
        self.assertEqual(float(trial.data["alpha"][1]), 0.0)
        self.assertAlmostEqual(float(trial.data["alpha"][2]), 0.05, places=6)
        self.assertAlmostEqual(float(trial.data["alpha"][3]), 0.95, places=6)
        self.assertAlmostEqual(float(trial.data["alpha"][4]), 1.0, places=6)
        want = np.tile(defaults, (N, 1))
        want[:, 0] = 1.0
        np.testing.assert_allclose(results[29], want)
        # Labels: pre-blend raw through k28, downstream clipped target from k29.
        np.testing.assert_array_equal(trial.data["teacher_target"][0],
                                      trial.data["teacher_raw_target"][0])
        np.testing.assert_array_equal(trial.data["teacher_target"][3],
                                      trial.data["teacher_raw_target"][3])
        np.testing.assert_array_equal(trial.data["teacher_target"][4],
                                      trial.data["target"][4])
        np.testing.assert_array_equal(trial.data["teacher_target"][5],
                                      trial.data["target"][5])

    def test_arm_and_joint_limits_preserved(self):
        N = 2
        trial = self._trial(N=N, delay=6)
        act = np.zeros((N, 29), dtype=np.float32)
        act[:, 15] = 10.0
        trial.teacher.act = act
        defaults = np.zeros(29, np.float32)
        scales = np.ones(29, np.float32)
        limits = np.stack([np.full(29, -0.1), np.full(29, 0.1)], axis=1).astype(np.float32)
        ref = np.zeros(14, np.float32)
        trial.teacher.env.obs_buf_dict["perception_obs"] = np.zeros((N, 160), np.float32)
        trial.select(29, np.zeros((N, 3), np.float32), limits, defaults, scales,
                     ref, np.zeros((N, 2, 3), np.float32), np.zeros((N, 13), np.float32),
                     np.ones(N, bool))
        got = trial.data["target"][0]
        self.assertLessEqual(float(got[:, 15].max()), float(ref.max() + 0.20))
        self.assertTrue(np.isfinite(got).all())
        self.assertLessEqual(float(got.max()), 0.07501)

    def test_push_and_apply_initial(self):
        trial = self._trial(N=4, delay=6)
        sim = types.SimpleNamespace(dof_pos=np.full((4, 29), 0.1, dtype=np.float32))
        before = sim.dof_pos.copy()
        live = np.array([True, False, True, False])
        fake_phys = _fake_physics()
        with mock.patch.dict(sys.modules, {"rt_physics": fake_phys}):
            params = rt_collect._load_params(trial.job)
            self.assertEqual(params["static"], 1.0)
            self.assertEqual(params["kp_scale"][1], 0.98)
            rec = trial.apply_initial(sim, "term")
            self.assertEqual(rec["applied"], True)
            out0 = trial.push(sim, 0, live)
            out3 = trial.push(sim, 3, live)
        self.assertEqual(out0.shape, (4, 2))
        self.assertEqual(out0.dtype, np.float32)
        np.testing.assert_array_equal(out0, np.zeros((4, 2), np.float32))
        np.testing.assert_allclose(out3[live, 0], 0.35)
        np.testing.assert_array_equal(out3[~live], 0.0)
        self.assertEqual(fake_phys.push_lives[1].tolist(), live.tolist())
        self.assertEqual(trial.initial_record["applied"], True)
        self.assertEqual(trial.startup_q.shape, (4, 29))
        self.assertEqual(trial.startup_q.dtype, np.float32)
        np.testing.assert_array_equal(trial.startup_q, sim.dof_pos)
        self.assertAlmostEqual(float(trial.startup_q[0, 0]), 0.12)
        np.testing.assert_array_equal(trial.startup_q[1:], before[1:])

    def test_push_rejects_dead_lane_delta(self):
        trial = self._trial(N=2, delay=6)

        def bad_push(job, sim, step, live):
            return np.array([[0.1, 0.0], [0.2, 0.0]], dtype=np.float32)

        bad = _mod("rt_physics", push=bad_push)
        with mock.patch.dict(sys.modules, {"rt_physics": bad}):
            with self.assertRaises(ValueError):
                trial.push("sim", 3, np.array([True, False]))

    def test_startup_record_delay_actual(self):
        trial = self._trial(N=8, delay=5)
        trial.steps = 35
        rec = trial.startup_record()
        self.assertTrue(rec["enabled"])
        self.assertEqual(rec["ramp_start_tick"], 9)
        self.assertEqual(rec["full_policy_tick"], 29)
        self.assertIn("13 x 2 ms = 26 ms actual", rec["label_definition"]["execution_chain"])
        self.assertIn("height_scan", rec["label_definition"]["extra_tick_keys"])


class TestSourcePatchAndSaveContract(unittest.TestCase):
    def test_patch_source_hooks_order_and_compile(self):
        with tempfile.TemporaryDirectory() as td:
            teacher = Path(td) / "stairs_down.pt"
            teacher.write_bytes(b"teacher")
            opt = rt_collect._make_opt(Path(td) / "data", dict(JOBS[0]))
            with mock.patch.object(bc_collect, "TEACHER", teacher):
                src = rt_collect.patch_source(opt)
            compile(src, "<test-rt-collect>", "exec")
            self.assertEqual(src.count("push_xy = trial.push(sim, step, live)"), 1)
            self.assertNotIn("trial.push(sim, step)", src)
            self.assertEqual(src.count("trial.apply_initial(sim, term)"), 1)
            self.assertEqual(src.count("trial.record(push_xy=push_xy)"), 1)
            self._assert_push_after_select(src)
            self.assertIn("rt_scene.install(trial.cfg.n, trial.cfg.seed, trial.cfg.scenario)", src)
            self.assertNotIn("bc_scene.install(trial", src)
            self.assertIn("terrain_length=rt_scene.TILE_LENGTH_M", src)
            self.assertNotIn("terrain_length=16.", src)
            self.assertIn("last_target = trial.startup_q.astype(np.float32, copy=True)", src)
            self.assertIn("h_startup = torch.as_tensor(trial.startup_q", src)
            self.assertIn("sent=h_startup.clone()", src)
            self.assertIn("delay_line=deque([h_startup.clone()] * delay_ticks)", src)
            self.assertNotIn("h_standing", src)
            apply_pos = src.index("trial.apply_initial(sim, term)")
            camera_pos = src.index("camera = env.camera_manager.get_state", apply_pos)
            teacher_pos = src.index("trial.control_setup(", camera_pos)
            startup_pos = src.index("last_target = trial.startup_q", camera_pos)
            harness_pos = src.index("h_startup = torch.as_tensor(trial.startup_q", startup_pos)
            setup_pos = src.index("trial.setup(", harness_pos)
            install_pos = src.index("rt_scene.install(trial.cfg.n", 0)
            override_pos = src.index("terrain_length=rt_scene.TILE_LENGTH_M", install_pos)
            new_tt_pos = src.index("new_tt = replace(tt, **overrides)", override_pos)
            self.assertLess(apply_pos, camera_pos)
            self.assertLess(camera_pos, teacher_pos)
            self.assertLess(startup_pos, harness_pos)
            self.assertLess(harness_pos, setup_pos)
            self.assertLess(install_pos, override_pos)
            self.assertLess(override_pos, new_tt_pos)
            self.assertNotIn("PointMapStudentAdapter", src)
            self.assertNotIn("student.step", src)

    def _assert_push_after_select(self, src):
        root_pos = src.index("                root = npcopy(sim.robot_root_states)\n")
        live_record_pos = src.index("trial.record(live=", root_pos)
        select_pos = src.index("                target = trial.select(", live_record_pos)
        push_pos = src.index("                push_xy = trial.push(sim, step, live)\n",
                             select_pos)
        record_pos = src.index("                trial.record(push_xy=push_xy)\n", push_pos)
        raw_pos = src.index("                raw = target\n", record_pos)
        env_pos = src.index("                env.step({'actions':", raw_pos)
        self.assertLess(root_pos, live_record_pos)
        self.assertLess(live_record_pos, select_pos)
        self.assertLess(select_pos, push_pos)
        self.assertLess(push_pos, record_pos)
        self.assertLess(record_pos, env_pos)

    def test_final_stairs_geometry_and_native_source_audit(self):
        import rt_scene
        self.assertEqual(float(rt_scene.TILE_LENGTH_M), 22.0)
        self.assertEqual(float(rt_scene.ROW_STEP_M), 24.0)
        with tempfile.TemporaryDirectory() as td:
            teacher = Path(td) / "stairs_down.pt"
            teacher.write_bytes(b"teacher")
            opt = rt_collect._make_opt(
                Path(td) / "data",
                dict(JOBS[0], scenario="straight", variant="long", delay_substeps=5, dr=True),
            )
            with mock.patch.object(bc_collect, "TEACHER", teacher):
                stairs_src = rt_collect.patch_source(opt)
            compile(stairs_src, "<test-rt-stairs>", "exec")
            self.assertIn(
                "overrides.update(num_rows=n//8,num_cols=8,spacing_size=2.,"
                "max_init_terrain_level=0,border_size=2.,terrain_length=rt_scene.TILE_LENGTH_M,"
                "terrain_width=8.,curriculum=True)",
                stairs_src,
            )
            self.assertNotIn("terrain_length=16.", stairs_src)
            self.assertIn("rt_scene.install(trial.cfg.n, trial.cfg.seed, trial.cfg.scenario)",
                          stairs_src)
            self._assert_push_after_select(stairs_src)
            self.assertIn("static_friction=float(args.static), dynamic_friction=float(args.dynamic)",
                          stairs_src)
            self.assertIn("_mu_l = [float(args.foot_mu_left)] * n", stairs_src)
            self.assertIn("_mu_r = [float(args.foot_mu_right)] * n", stairs_src)
            self.assertIn("bank = trial.bank_factory(DepthBank)", stairs_src)
            self.assertNotIn("augment=args.noisy_depth", stairs_src)
            self.assertIn("delay_ticks = (5 * int(args.delay_substeps) + 1) // 2",
                          stairs_src)

            acc = Path(td) / "accepted"
            acc.mkdir()
            for name in set(bc_native.TEACHER_FILES.values()):
                (acc / name).write_bytes(b"native-teacher")
            native_opt = rt_collect._make_opt(
                Path(td) / "data",
                dict(JOBS[0], scenario="low_platforms", variant="normal",
                     delay_substeps=4, dr=True),
            )
            native_opt.accepted_dir = acc
            native_src = rt_collect.patch_source(native_opt)
            compile(native_src, "<test-rt-native>", "exec")
            self.assertNotIn("rt_scene.install(trial", native_src)
            self.assertNotIn("rt_scene.TILE_LENGTH_M", native_src)
            self.assertNotIn("terrain_length=16.", native_src)
            self.assertNotIn("bc_scene.install(trial", native_src)
            self.assertIn("overrides.update(spacing_size=8.0, raw_base_height_terrain_mask=[])",
                          native_src)
            self.assertIn("terrain._terrain_levels[:] = torch.tensor(levels)", native_src)
            self.assertIn("terrain._terrain_types[:] = torch.tensor(cols)", native_src)
            self.assertIn("_r6e_slopes_cap_patch", native_src)
            self.assertIn("static_friction=float(args.static), dynamic_friction=float(args.dynamic)",
                          native_src)
            self.assertIn("_mu_l = [float(args.foot_mu_left)] * n", native_src)
            self.assertIn("bank = trial.bank_factory(DepthBank)", native_src)
            self.assertIn("last_target = trial.startup_q.astype(np.float32, copy=True)",
                          native_src)
            self.assertIn("h_startup = torch.as_tensor(trial.startup_q", native_src)
            self._assert_push_after_select(native_src)

    def test_dr_parameters_reach_worker_argv(self):
        trial = types.SimpleNamespace(
            teacher_path=Path("/tmp/t.pt"), out=Path("/tmp/o"),
            terrain="slopes", steps=10,
        )
        job = dict(JOBS[0], scenario="slopes", delay_substeps=5, dr=True)
        params = dict(PARAMS, static=0.93, dynamic=0.81,
                      foot_mu_left=0.91, foot_mu_right=0.94)
        argv = rt_collect.worker_argv(None, trial, job, params)
        self.assertEqual(argv[argv.index("--static") + 1], "0.93")
        self.assertEqual(argv[argv.index("--dynamic") + 1], "0.81")
        self.assertEqual(argv[argv.index("--foot-mu-left") + 1], "0.91")
        self.assertEqual(argv[argv.index("--foot-mu-right") + 1], "0.94")
        self.assertEqual(argv[argv.index("--delay-substeps") + 1], "5")
        self.assertEqual(argv[argv.index("--slopes-profile") + 1], "cap_25deg")

    def test_setup_checks_actual_delay_line(self):
        for delay, expected, ms in ((4, 10, 20.0), (5, 13, 26.0), (6, 15, 30.0)):
            trial = rt_collect.RTCollect.__new__(rt_collect.RTCollect)
            trial.cfg = types.SimpleNamespace(n=2)
            trial.job = dict(JOBS[0], scenario="flat", split="train", n=2,
                             delay_substeps=delay)
            trial.scenario = "flat"
            trial.motion = rt_collect.motion_for("flat")
            trial.specs = []
            trial.levels = []
            trial.cols = []
            trial.terrain_geometry = None
            term = types.SimpleNamespace(_paper_harness={"delay_line": [0] * expected})
            terrain = types.SimpleNamespace(terrain=types.SimpleNamespace(r7_specs=[]))
            initial = np.zeros((2, 13), np.float32)
            trial.setup(terrain, initial, [0, 0], [0, 0], np.zeros((1, 2, 4)), term)
            self.assertEqual(trial.delay_ticks_actual, expected)
            self.assertEqual(trial.delay_record()["delay_ms"], ms)
            if delay == 6:
                term._paper_harness["delay_line"] = [0] * 12
                with self.assertRaises(ValueError):
                    trial.setup(terrain, initial, [0, 0], [0, 0], np.zeros((1, 2, 4)), term)

    def test_clean_streams_disable_capture_depth_noise(self):
        calls = []

        class FakeDepthBank:
            def __init__(self, count, seed, **kwargs):
                calls.append((count, seed, kwargs))
                self.data = [{}]

        streams = rt_collect.CleanStreams(FakeDepthBank, seed=50, n=3)
        self.assertEqual(len(streams.data), 3)
        self.assertEqual(len(calls), 3)
        for i, (_count, seed, kwargs) in enumerate(calls):
            self.assertEqual(seed, 50 + 11 + i)
            self.assertEqual(kwargs, {"augment": False})
        self.assertFalse(hasattr(streams, "augment"))

    def test_save_adds_metadata_and_validates(self):
        T, N = 35, 8
        arrays = _synthetic_ticks(T, N)
        trial = rt_collect.RTCollect.__new__(rt_collect.RTCollect)
        trial.cfg = types.SimpleNamespace(split="train", seed=123, scenario="straight", n=N)
        trial.job = dict(JOBS[0], seed=123, delay_substeps=5, scenario="straight", n=N)
        trial.scenario = "straight"
        trial.teacher = None
        trial.data = defaultdict(list, {k: list(v) for k, v in arrays.items()})
        trial.bank = _FakeBank(N)
        trial.upper = np.zeros(14, np.float32)
        trial.scales = np.ones(29, np.float32)
        trial.defaults = np.zeros(29, np.float32)
        trial.specs = [{"seed": i, "noise_seed": i + 1, "row": 0, "col": i,
                        "level": 2} for i in range(N)]
        trial.levels = [2] * N
        trial.cols = list(range(N))
        trial.rows = [0] * N
        trial.yaw_signs = np.ones(N, np.float32)
        trial.camera_seeds = [134 + i for i in range(N)]
        trial.trim_cache_enabled = True
        trial.teacher_sha256 = "a" * 64
        trial.teacher_path = Path("/tmp/teacher.pt")
        trial.steps = T
        trial.params = dict(PARAMS)
        trial.initial_record = {"joint_offset": [0.0] * 4, "applied": True}
        trial.startup_q = np.zeros((N, 29), np.float32)
        trial.delay_ticks_actual = 13
        with tempfile.TemporaryDirectory() as td:
            trial.data_root = Path(td)
            trial.out = Path(td) / "run"
            trial.out.mkdir()
            original_load = np.load
            loads = []

            def counting_load(*args, **kwargs):
                if args and Path(args[0]).name == "ticks.npz":
                    loads.append(1)
                return original_load(*args, **kwargs)

            with mock.patch.object(rt_collect.np, "load", side_effect=counting_load):
                trial.save()
            # Parent save validates old fields once; rt_collect does not
            # decompress ticks again just to check the new fields.
            self.assertEqual(len(loads), 1)
            meta = json.loads((trial.out / "bc.json").read_text())
            rt_collect.validate_new_metadata(meta)
            with np.load(trial.out / "ticks.npz") as z:
                x = {k: z[k] for k in z.files}
            with np.load(trial.out / "sensors.npz") as z:
                s = {k: z[k] for k in z.files}
        self.assertEqual(meta["delay_substeps"], 5)
        self.assertEqual(meta["delay_ticks"], 13)
        self.assertEqual(meta["delay_ms"], 26.0)
        self.assertEqual(meta["delay_nominal_ms"], 25.0)
        self.assertEqual(meta["rt_job"]["delay_substeps"], 5)
        self.assertEqual(meta["rt_physics"]["parameters"]["static"], 1.0)
        self.assertTrue(meta["rt_physics"]["initial"]["applied"])
        self.assertEqual(len(meta["rt_physics"]["startup_q"]), N)
        self.assertIs(meta["depth_augment_at_capture"], False)
        self.assertEqual(meta["startup_ramp"]["enabled"], True)
        self.assertEqual(len(meta["stats"]["survived"]), N)
        self.assertEqual(x["height_scan"].shape, (T, N, 16, 10))
        self.assertEqual(x["push_xy"].shape, (T, N, 2))
        self.assertEqual(s["upper"].shape, (14,))

    def test_new_metadata_checks_are_narrow(self):
        meta = {"seed": 7, "scenario": "flat", "split": "train", "n": 4,
                "rt_job": {"seed": 7, "scenario": "flat", "split": "train", "n": 4,
                           "variant": "normal", "delay_substeps": 4, "dr": True},
                "static": 1.0, "dynamic": 0.85, "foot_mu_left": 1.0, "foot_mu_right": 1.0,
                "rt_physics": {"parameters": dict(PARAMS), "initial": {"applied": True},
                               "startup_q": [[0.0] * 29 for _ in range(4)]},
                "startup_ramp": {"enabled": True}, "depth_augment_at_capture": False}
        meta.update(rt_collect.delay_record(4))
        rt_collect.validate_new_metadata(meta)
        with self.assertRaises(ValueError):
            rt_collect.validate_new_metadata(dict(meta, delay_ms=19.0))
        with self.assertRaises(ValueError):
            rt_collect.validate_new_metadata(dict(meta, rt_job=dict(meta["rt_job"], dr="yes")))
        with self.assertRaises(ValueError):
            rt_collect.validate_new_metadata(dict(meta, startup_ramp={"enabled": False}))
        with self.assertRaises(ValueError):
            rt_collect.validate_new_metadata(dict(meta, depth_augment_at_capture=True))


if __name__ == "__main__":
    unittest.main()
