"""CPU-only checks for the R8 pure-teacher BC collector contract."""
import json
import inspect
import tempfile
import unittest
from collections import defaultdict
from pathlib import Path
import sys

import numpy as np

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))
import bc_collect as bc


class FakeTensor:
    def __init__(self, value):
        self.value = np.asarray(value, dtype=np.float32)

    def __getitem__(self, item):
        return FakeTensor(self.value[item])

    def detach(self):
        return self

    def cpu(self):
        return self

    def numpy(self):
        return self.value


class FakeTracker:
    def __init__(self, n=2, t=0):
        self.yaw_o = np.arange(n, dtype=np.float32) * 0.01
        self.pos_o = np.c_[np.arange(n), np.arange(n) * 2, np.zeros(n)].astype(np.float32)
        self.floor = np.full(n, 0.25, dtype=np.float32)
        self.selected = (np.stack([np.full(4, t) + j for j in range(n)]).astype(np.float32),)


class FakeOnline:
    def __init__(self, n=2):
        self.trackers = [type("T", (), {})() for _ in range(n)]
        for i, tr in enumerate(self.trackers):
            f = FakeTracker(n, 0)
            tr.yaw_o = float(f.yaw_o[i])
            tr.pos_o = f.pos_o[i]
            tr.floor = float(f.floor[i])
            tr.selected = (np.array([0., 0., 0., 0.], np.float32),)
        self.ages = [np.full(4, 0.1, np.float32) for _ in range(n)]
        self.last_latest = [0] * n


class FakeTeacher:
    def __init__(self, n=2):
        self.env = type("E", (), {})()
        buffers = {
            "command_lin_vel": FakeTensor(np.zeros((n, 1, 2), np.float32)),
            "command_ang_vel": FakeTensor(np.zeros((n, 1, 1), np.float32)),
            "command_stand": FakeTensor(np.zeros((n, 5, 1), np.float32)),
        }
        self.env.observation_manager = type("OM", (), {"_frame_buffers": {"actor_state_obs": buffers}})()
        self.act = np.zeros((n, 29), np.float32)
        self.cmd = np.zeros((n, 3), np.float32)

    def action(self):
        return self.act, self.cmd


def synthetic_source():
    return """TEACHER_REF = Path('/data/g1_stairs_work/multiskill_20261206/teachers/accepted/stairs_up.pt')
from recording_math import URDFFK, ContactVelocityEstimator, quaternion_matrix, rotate
from pointmap_student_runtime import OnlineSparsePointMaps, PointMapStudentAdapter, run_standing_probe
    install_wave2_terrains()
        new_tt = replace(tt, **overrides)
        terrain._terrain_levels[:] = torch.tensor(levels)
        terrain._terrain_types[:] = torch.tensor(cols)
    ref_upper = np.asarray(json.loads(REF_POSE_JSON.read_text())['pose_rad'], dtype=np.float32)
    camera = env.camera_manager.get_state('warp_depth')
    def render_manager(this):
        capture((tick[0] + 1) * dt)
    capture(0.0)
    bank = DepthBank(n, args.seed + 19000, augment=args.noisy_depth)
    student = PointMapStudentAdapter(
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
    )
    fk = URDFFK(URDF_PATH, sim.dof_names)
                when = step * dt
                hands = np.stack([kin[0][side + '_wrist_yaw_link'] for side in ('left', 'right')], axis=1)
                if (not is_flat) and (first_response[0] is None or (step - first_response[0]) * dt <= 0.4):
                    cmd_in[:] = 0.0
                st_raw = student.step(state114, np.zeros(n, dtype=bool), bank, when, defaults, scales, cmd_in, upper_reference=np.tile(ref_upper, (n, 1))).numpy()
                if student.ready and first_response[0] is None:
                    first_response[0] = step
                alpha = min(1.0, (step - first_response[0]) * dt / 0.4) if first_response[0] is not None else 0.0
                raw = defaults + np.clip(st_raw, -100, 100) * scales
                target = np.clip(stand[None, :] + alpha * (raw - stand[None, :]), limits[:, 0], limits[:, 1])
                raw_exec = np.clip((target - defaults) / scales, -100, 100).astype(np.float32)
                last_target = npcopy(term._paper_harness['sent'])
        rows = []
        for eid in range(n):
        (args.output / 'result.json').write_text(json.dumps(res, indent=2) + '\\n')
        (args.output / 'friction_audit.json').write_text(json.dumps(_fa, indent=2) + '\\n')
"""


class ContractTests(unittest.TestCase):
    def test_cli_scenarios_and_defaults(self):
        p = bc.parser()
        for scenario in ("train", "val"):
            o = p.parse_args(["--data", "/tmp/x", "--split", scenario, "--scenario", "straight"])
            self.assertEqual((o.seed, o.n, o.scenario), (82500000, 8, "straight"))
        self.assertEqual(p.parse_args(["--data", "/tmp/x", "--split", "train", "--scenario", "turn"]).scenario, "turn")
        self.assertFalse(p.parse_args(["--data", "/tmp/x", "--split", "train", "--scenario", "turn"]).finish_descent)
        self.assertTrue(p.parse_args(["--data", "/tmp/x", "--split", "train", "--scenario", "turn", "--finish-descent"]).finish_descent)
        with self.assertRaises(SystemExit):
            p.parse_args(["--data", "/tmp/x", "--split", "bad", "--scenario", "turn"])
        with self.assertRaises(SystemExit):
            bc.main(["--data", "/tmp/x", "--split", "val", "--scenario", "turn", "--finish-descent"])
        with self.assertRaises(SystemExit):
            bc.main(["--data", "/tmp/x", "--split", "train", "--scenario", "straight", "--finish-descent"])

    def test_patch_removes_student_and_adds_body_fields(self):
        opt = bc.parser().parse_args(["--data", "/tmp/x", "--split", "train", "--scenario", "straight"])
        src = bc.patch_source(opt, synthetic_source())
        self.assertNotIn("PointMapStudentAdapter", src)
        self.assertNotIn("student.step", src)
        self.assertIn("bc_scene.install", src)
        self.assertIn("trial.bank_factory(DepthBank)", src)
        self.assertIn("body_pos=body_pos", src)
        self.assertIn("body_lin_vel=body_velocity", src)
        self.assertIn("foot_sole_rot=foot_sole_rot", src)
        self.assertIn("foot_contact=foot_contact", src)
        self.assertIn("trial.select(step", src)
        self.assertIn("when = step*.02", src)
        self.assertIn("capture((tick[0]+1)*.02)", src)
        self.assertIn("multiskill_20261206/teachers/accepted/stairs_down.pt", src)
        self.assertNotIn("result.json')", src)

    def test_schedule_preserves_manual_turn_stop(self):
        import bc_scene
        obj = object.__new__(bc.BCCollect)
        obj.cfg = type("C", (), {"scenario": "turn", "split": "train", "n": 8})()
        obj.req = np.array([[.55, 0, 0], [0, 0, 0], [.55, 0, .3]], np.float32)
        out = np.zeros((3, 8, 5), np.float32)
        got = bc.BCCollect.schedule(obj, out)
        base = np.array([[.55, 0, 0], [0, 0, 0], [.55, 0, .3]], np.float32)
        expected = np.broadcast_to(base[:, None, :], got[:, :, :3].shape).copy()
        expected[2, 1::2, 2] = -.3
        np.testing.assert_array_equal(got[:, :, :3], expected)
        np.testing.assert_array_equal(obj.req, base)
        self.assertEqual(obj.yaw_signs.tolist(), [1., -1., 1., -1., 1., -1., 1., -1.])
        np.testing.assert_array_equal(got[2, ::2, 2], np.full(4, .3, np.float32))
        np.testing.assert_array_equal(got[2, 1::2, 2], np.full(4, -.3, np.float32))
        np.testing.assert_array_equal(got[:, :, 1], 0.0)
        np.testing.assert_array_equal(got[:, :, 0], np.broadcast_to(base[:, None, 0], got[:, :, 0].shape))
        np.testing.assert_array_equal(got[:, :, 3], np.broadcast_to(np.array([[0.], [1.], [0.]], np.float32), got[:, :, 3].shape))
        with self.assertRaises(ValueError):
            bc.BCCollect.schedule(obj, np.zeros((2, 8, 5), np.float32))

        obj.cfg.split = "val"
        val = bc.BCCollect.schedule(obj, np.zeros_like(out))
        np.testing.assert_array_equal(val[2, :, 2], np.full(8, .3, np.float32))
        self.assertEqual(obj.yaw_signs.tolist(), [1.] * 8)

        obj.motion = "turn"
        obj.cfg.scenario = "flat"
        obj.cfg.split = "train"
        flat = bc.BCCollect.schedule(obj, np.zeros_like(out))
        np.testing.assert_array_equal(flat[2, ::2, 2], np.full(4, .3, np.float32))
        np.testing.assert_array_equal(flat[2, 1::2, 2], np.full(4, -.3, np.float32))
        obj.motion = "straight"
        other = bc.BCCollect.schedule(obj, np.zeros_like(out))
        np.testing.assert_array_equal(other[2, :, 2], np.full(8, .3, np.float32))

    def test_place_forwards_split(self):
        import bc_scene
        old = bc_scene.place
        calls = []
        bc_scene.place = lambda sim, terrain, scenario, split="val": calls.append((scenario, split)) or {"ok": 1}
        try:
            obj = object.__new__(bc.BCCollect)
            obj.cfg = type("C", (), {"scenario": "turn", "split": "val"})()
            got = bc.BCCollect.place(obj, "sim", "terrain")
            self.assertEqual(got, {"ok": 1})
            self.assertEqual(calls, [("turn", "val")])
        finally:
            bc_scene.place = old

    def test_prime_installs_trim_cache_once_and_records_enabled(self):
        import types
        fake = types.ModuleType("approach")
        calls = []
        fake.trim_cache = lambda: calls.append(1)
        old_module = sys.modules.get("approach")
        old_flag = bc._TRIM_CACHE_APPLIED
        sys.modules["approach"] = fake
        bc._TRIM_CACHE_APPLIED = False
        try:
            obj = object.__new__(bc.BCCollect)
            ref = np.zeros(14, np.float32)
            scales = np.ones(29, np.float32)
            defaults = np.zeros((1, 29), np.float32)
            bc.BCCollect.prime(obj, None, object(), object(), None, None, None, None,
                               defaults, scales, ref)
            bc.BCCollect.prime(obj, None, object(), object(), None, None, None, None,
                               defaults, scales, ref)
            self.assertEqual(calls, [1])
            self.assertTrue(obj.trim_cache_enabled)
            self.assertEqual(bc.FULL_STICK, 0.55)
            self.assertIn('"--vx", str(FULL_STICK)', inspect.getsource(bc.execute))
        finally:
            bc._TRIM_CACHE_APPLIED = old_flag
            if old_module is None:
                sys.modules.pop("approach", None)
            else:
                sys.modules["approach"] = old_module

    def test_select_clips_target_and_asserts_teacher_input(self):
        obj = object.__new__(bc.BCCollect)
        obj.data = defaultdict(list)
        n = 2
        obj.teacher = FakeTeacher(n)
        act = np.zeros((n, 29), np.float32)
        act[:, 0] = 1000.0
        act[:, 15] = 2.0
        cmd = np.array([[.55, 0, 0], [.55, 0, 0]], np.float32)
        obj.teacher.act, obj.teacher.cmd = act, cmd
        obj.data["cmd"].append(cmd.copy())
        obj.data["teacher_input"].append(cmd.copy())
        defaults = np.zeros((n, 29), np.float32)
        scales = np.ones(29, np.float32)
        ref = np.zeros(14, np.float32)
        limits = np.zeros((29, 2), np.float32)
        limits[:, 0], limits[:, 1] = -10., 10.
        limits[0, 1] = 3.0
        goal = bc.BCCollect.select(obj, 0, cmd, limits, defaults, scales, ref,
                                   np.zeros((n, 2, 3)), np.zeros((n, 13)), np.ones(n, bool))
        np.testing.assert_allclose(goal[:, 0], 3.0 - .025)
        np.testing.assert_allclose(goal[:, 15], .20)
        self.assertEqual(obj.data["teacher_target"][-1].shape, (n, 29))
        obj.data["cmd"][-1][0, 0] = .56
        with self.assertRaises(AssertionError):
            bc.BCCollect.select(obj, 1, cmd, limits, defaults, scales, ref,
                                np.zeros((n, 2, 3)), np.zeros((n, 13)), np.ones(n, bool))

    def test_command_records_slots_age_odom_and_teacher_input(self):
        obj = object.__new__(bc.BCCollect)
        obj.data = defaultdict(list)
        n = 2
        obj.teacher = FakeTeacher(n)
        obj.route = type("R", (), {"observation": lambda self, step, cmd, e: np.asarray(cmd, np.float32) + 1.0,
                                   "apply": lambda self, step, cmd, e, p: np.asarray(cmd, np.float32) + 1.0})()
        online = FakeOnline(n)
        buffers = obj.teacher.env.observation_manager._frame_buffers["actor_state_obs"]
        buffers["command_stand"].value[:] = np.array(
            [[[0], [0], [0], [0], [1]], [[1], [0], [0], [0], [0]]], np.float32)
        cmd = np.array([[.55, 0, 0], [.55, 0, 0]], np.float32)
        got = bc.BCCollect.command(obj, 3, cmd, online)
        np.testing.assert_allclose(got, cmd + 1.0)
        np.testing.assert_allclose(obj.data["cmd"][-1], got)
        self.assertEqual(obj.data["slots"][-1].shape, (n, 4))
        self.assertEqual(obj.data["age"][-1].shape, (n, 4))
        self.assertEqual(obj.data["odom"][-1].shape, (n, 3))
        self.assertEqual(obj.data["estimate"][-1].shape, (n,))
        self.assertEqual(obj.data["ready"][-1].shape, (n,))
        self.assertEqual(obj.data["teacher_input"][-1].shape, (n, 3))
        hist = obj.data["teacher_moving_history"][-1]
        self.assertEqual(hist.shape, (n, 5))
        np.testing.assert_array_equal(hist, [[0., 0., 0., 0., 1.], [1., 0., 0., 0., 0.]])
        buffers["command_stand"].value[:] = 9.0
        np.testing.assert_array_equal(
            obj.data["teacher_moving_history"][-1],
            [[0., 0., 0., 0., 1.], [1., 0., 0., 0., 0.]])

    def test_init_loads_requests_and_sets_steps_before_run(self):
        with tempfile.TemporaryDirectory() as td:
            teacher = Path(td) / "model_74998.pt"
            teacher.write_bytes(b"fixed")
            old_teacher = bc.TEACHER
            bc.TEACHER = teacher
            try:
                opt = bc.parser().parse_args(["--data", td, "--split", "val", "--scenario", "straight"])
                bc.main.__globals__  # no-op; initialize attrs like main()
                opt.policy = "teacher"
                opt.pose = opt.tread = opt.warm = opt.shadow = opt.curvature = None
                opt.swap_at = opt.take_at = opt.prefix = opt.rescue = None
                opt.capture = opt.teacher_history = opt.teacher_actor = opt.fork_at_entry = opt.inertial = False
                opt.loop, opt.trim, opt.release = True, True, False
                opt.lateral_gain, opt.lateral_phase, opt.cap, opt.gain = .25, None, .28, .5
                opt.restore_at = bc.N_TICKS
                obj = bc.BCCollect(opt)
                self.assertEqual(obj.steps, 740)
                self.assertEqual(obj.req.shape, (740, 3))
                self.assertAlmostEqual(float(obj.req[:, 0].max()), .55, places=6)
                self.assertTrue(obj.out.is_dir())
                self.assertTrue(obj.out.is_absolute())
                self.assertEqual(obj.data_root, Path(td).resolve())
                self.assertEqual(obj.teacher_sha256, bc.sha256_file(teacher))
                sched = np.zeros((740, 8, 5), np.float32)
                got = bc.BCCollect.schedule(obj, sched)
                np.testing.assert_array_equal(got[:, :, 3].any(1), np.array(
                    [abs(x[0]) < .01 for x in obj.req]))
            finally:
                bc.TEACHER = old_teacher

    def test_finish_descent_extends_only_turn_train(self):
        import bc_scene
        with tempfile.TemporaryDirectory() as td:
            teacher = Path(td) / "model_74998.pt"
            teacher.write_bytes(b"fixed")
            old_teacher = bc.TEACHER
            old_cmd_dir = bc_scene.OLD_COMMAND_DIR
            local_v2 = Path("/Users/zky/Documents/Codex/2026-12-16/agy-unitree-g1-sim2real-dr-finetuning/outputs/R7-v2")
            if not (Path(old_cmd_dir) / "route_commands.npz").is_file() and (local_v2 / "commands.npz").is_file():
                bc_scene.OLD_COMMAND_DIR = local_v2
            bc.TEACHER = teacher
            try:
                opt = bc.parser().parse_args([
                    "--data", td, "--split", "train", "--scenario", "turn", "--finish-descent",
                ])
                opt.policy = "teacher"
                opt.pose = opt.tread = opt.warm = opt.shadow = opt.curvature = None
                opt.swap_at = opt.take_at = opt.prefix = opt.rescue = None
                opt.capture = opt.teacher_history = opt.teacher_actor = opt.fork_at_entry = opt.inertial = False
                opt.loop, opt.trim, opt.release = True, True, False
                opt.lateral_gain, opt.lateral_phase, opt.cap, opt.gain = .25, None, .28, .5
                opt.restore_at = bc.N_TICKS
                obj = bc.BCCollect(opt)
                base = bc_scene.requests("turn")
                self.assertEqual(obj.steps, 993)
                self.assertEqual(obj.req.shape, (993, 3))
                np.testing.assert_array_equal(obj.req[:793], base)
                np.testing.assert_array_equal(
                    obj.req[793:], np.full((200, 3), (.55, 0., 0.), np.float32))
                sched = bc.BCCollect.schedule(obj, np.zeros((993, 8, 5), np.float32))
                self.assertEqual(sched.shape, (993, 8, 5))
                np.testing.assert_array_equal(
                    sched[793:, :, :3], np.broadcast_to(np.array([.55, 0., 0.], np.float32), (200, 8, 3)))
            finally:
                bc.TEACHER = old_teacher
                bc_scene.OLD_COMMAND_DIR = old_cmd_dir

    def test_lane_stats_masks_post_termination_auto_reset(self):
        obj = object.__new__(bc.BCCollect)
        obj.steps = 3
        T, N = 3, 2
        root = np.zeros((T, N, 13), np.float32)
        post = np.zeros((T, N, 13), np.float32)
        root[:, :, 3:7] = np.array([0., 0., 0., 1.], np.float32)
        post[:, :, 3:7] = np.array([0., 0., 0., 1.], np.float32)
        live = np.ones((T, N), bool)
        bad = np.zeros((T, N), bool)
        post[1, 0, 0] = 1.0
        bad[1, 0] = True
        live[2, 0] = False
        root[2, 0, 0], post[2, 0, 0] = 100.0, 250.0  # auto-reset jump must not count
        arrays = {"root": root, "post": post, "live": live, "bad": bad}
        stats = bc.BCCollect._lane_stats(obj, arrays)
        self.assertAlmostEqual(stats["lanes"][0]["forward_m"], 1.0, places=6)
        self.assertEqual(stats["lanes"][0]["termination_tick"], 1)
        self.assertFalse(stats["lanes"][0]["survived"])
        self.assertTrue(stats["lanes"][1]["survived"])
        self.assertEqual(stats["terminated_count"], 1)

    def test_setup_records_bc_scene_levels_and_cols(self):
        obj = object.__new__(bc.BCCollect)
        obj.cfg = type("C", (), {"n": 2})()
        specs = [{"row": 0, "col": 0, "level": 6}, {"row": 0, "col": 1, "level": 8}]
        terrain = type("T", (), {"terrain": type("R", (), {"r7_specs": specs})()})()
        bc.BCCollect.setup(obj, terrain, None, [999, 999], [999, 999], np.zeros((1, 2, 5)), None)
        self.assertEqual(obj.levels, [6, 8])
        self.assertEqual(obj.cols, [0, 1])
        self.assertEqual(obj.rows, [0, 0])

    def test_scene_install_then_prime_applies_r7_trim_once(self):
        import bc_scene
        import test_bc_scene as scene_fixture
        g1 = HERE.parent / "g1_waist_heightmap_20261201"
        for path in (g1, g1 / "plan_b_pointmap"):
            if path.is_dir() and str(path) not in sys.path:
                sys.path.insert(0, str(path))
        import pointmap_sparse as pm
        import approach
        saved_modules = {
            name: sys.modules.get(name)
            for name in (
                "holosoma.simulator.shared.terrain",
                "holosoma.simulator.shared",
                "holosoma.simulator",
                "holosoma",
            )
        }
        original = pm.SparsePointMapTracker.add_depth
        saved_flag = bc._TRIM_CACHE_APPLIED
        trimmed = approach.trimmed_add_depth
        calls = []
        def counted():
            calls.append(1)
            return trimmed()
        try:
            scene_fixture._inject_fake_holosoma()
            bc_scene.install(8, 82500000, "straight")
            terrain = scene_fixture.FakeTerrain(1)
            self.assertIsNotNone(scene_fixture.FakeTerrain.curriculum_terrain)
            scene_fixture.FakeTerrain.curriculum_terrain(terrain)
            self.assertEqual(len(terrain.r7_specs), 8)
            self.assertIs(pm.SparsePointMapTracker.add_depth, original)
            self.assertNotEqual(original.__code__.co_filename, "<R7 cache patch>")
            bc._TRIM_CACHE_APPLIED = False
            approach.trimmed_add_depth = counted
            obj = object.__new__(bc.BCCollect)
            ref = np.zeros(14, np.float32)
            scales = np.ones(29, np.float32)
            defaults = np.zeros((1, 29), np.float32)
            bc.BCCollect.prime(obj, None, object(), object(), None, None, None, None,
                               defaults, scales, ref)
            first = pm.SparsePointMapTracker.add_depth
            self.assertIsNot(first, original)
            self.assertEqual(first.__code__.co_filename, "<R7 cache patch>")
            self.assertEqual(calls, [1])
            self.assertTrue(obj.trim_cache_enabled)
            bc.BCCollect.prime(obj, None, object(), object(), None, None, None, None,
                               defaults, scales, ref)
            self.assertEqual(calls, [1])
            self.assertIs(pm.SparsePointMapTracker.add_depth, first)
        finally:
            approach.trimmed_add_depth = trimmed
            pm.SparsePointMapTracker.add_depth = original
            bc._TRIM_CACHE_APPLIED = saved_flag
            for name, module in saved_modules.items():
                if module is None:
                    sys.modules.pop(name, None)
                else:
                    sys.modules[name] = module

    def test_select_ignores_dead_lanes_for_teacher_cmd(self):
        obj = object.__new__(bc.BCCollect)
        obj.data = defaultdict(list)
        n = 2
        obj.teacher = FakeTeacher(n)
        act = np.zeros((n, 29), np.float32)
        obj.teacher.act = act
        cmd = np.array([[.55, 0, 0], [.55, 0, 0]], np.float32)
        obj.teacher.cmd = cmd.copy()
        obj.teacher.cmd[1, 0] = 9.0
        obj.data["cmd"].append(cmd.copy())
        obj.data["teacher_input"].append(cmd.copy())
        defaults = np.zeros((n, 29), np.float32)
        scales = np.ones(29, np.float32)
        ref = np.zeros(14, np.float32)
        limits = np.zeros((29, 2), np.float32)
        limits[:, 0], limits[:, 1] = -10., 10.
        live = np.array([True, False])
        bc.BCCollect.select(obj, 0, cmd, limits, defaults, scales, ref,
                            np.zeros((n, 2, 3)), np.zeros((n, 13)), live)
        with self.assertRaises(AssertionError):
            bc.BCCollect.select(obj, 1, cmd, limits, defaults, scales, ref,
                                np.zeros((n, 2, 3)), np.zeros((n, 13)), np.ones(n, bool))

    def test_validate_outputs_roundtrip_and_rejects_missing_fields(self):
        T, N = 2, 2
        with tempfile.TemporaryDirectory() as td:
            out = Path(td)
            ticks = {
                "state": np.zeros((T, N, 114), np.float32), "root": np.zeros((T, N, 13), np.float32),
                "cmd": np.zeros((T, N, 3), np.float32), "req": np.zeros((T, N, 3), np.float32),
                "live": np.ones((T, N), bool), "teacher_target": np.zeros((T, N, 29), np.float32),
                "teacher_cmd": np.zeros((T, N, 3), np.float32), "slots": np.zeros((T, N, 4), np.float32),
                "age": np.zeros((T, N, 4), np.float32), "odom": np.zeros((T, N, 3), np.float32),
                "estimate": np.zeros((T, N), np.float32), "floor": np.zeros((T, N), np.float32),
                "force": np.zeros((T, N, 4), np.float32), "feet": np.zeros((T, N, 2, 3), np.float32),
                "ready": np.ones((T, N), bool), "post": np.zeros((T, N, 13), np.float32),
                "body_pos": np.zeros((T, N, 30, 3), np.float32),
                "body_lin_vel": np.zeros((T, N, 30, 3), np.float32),
                "foot_sole_rot": np.zeros((T, N, 2, 6), np.float32),
                "foot_contact": np.zeros((T, N, 4), np.uint8),
            }
            np.savez_compressed(out / "ticks.npz", **ticks)
            sensors = {"upper": np.zeros(14, np.float32)}
            for i in range(N):
                sensors[f"depth_{i}"] = np.zeros((1, 54, 96), np.uint8)
                sensors[f"depth_valid_{i}"] = np.zeros((1, 54, 96), np.uint8)
                sensors[f"depth_time_{i}"] = np.zeros(1, np.float32)
                sensors[f"depth_available_time_{i}"] = np.zeros(1, np.float32)
                sensors[f"depth_intrinsics_{i}"] = np.zeros((1, 3, 3), np.float32)
            np.savez_compressed(out / "sensors.npz", **sensors)
            meta = dict(format="r8_teacher_bc_v1", split="train", seed=82500000, scenario="straight",
                        teacher_sha256="abc", student_executed=0, cfg_mode="off",
                        full_stick=True, n=N, steps=T)
            (out / "bc.json").write_text(json.dumps(meta))
            got, x, s = bc.validate_outputs(out)
            self.assertEqual(got["steps"], 2)
            self.assertEqual(x["body_pos"].shape, (2, 2, 30, 3))
            (out / "extra.txt").write_text("x")
            with self.assertRaises(ValueError):
                bc.validate_outputs(out)
            (out / "extra.txt").unlink()
            np.savez_compressed(out / "ticks.npz", **{k: v for k, v in ticks.items() if k != "req"})
            with self.assertRaises(ValueError):
                bc.validate_outputs(out)

    def test_save_writes_exactly_three_files(self):
        T, N = 2, 1
        with tempfile.TemporaryDirectory() as td:
            obj = object.__new__(bc.BCCollect)
            obj.data = defaultdict(list)
            obj.out = Path(td) / "run"
            obj.out.mkdir()
            obj.cfg = type("C", (), {"split": "val", "seed": 82500000, "scenario": "straight", "n": N})()
            obj.teacher_sha256 = "abc"
            for t in range(T):
                for k, shape in {
                    "state": (N, 114), "root": (N, 13), "cmd": (N, 3), "req": (N, 3),
                    "teacher_target": (N, 29), "teacher_cmd": (N, 3), "slots": (N, 4),
                    "age": (N, 4), "odom": (N, 3), "estimate": (N,), "floor": (N,),
                    "force": (N, 4), "feet": (N, 2, 3), "post": (N, 13),
                    "body_pos": (N, 30, 3), "body_lin_vel": (N, 30, 3),
                    "foot_sole_rot": (N, 2, 6),
                }.items():
                    arr = np.zeros(shape, np.float32)
                    if k in ("root", "post"):
                        arr[:, 3:7] = [0.0, 0.0, 0.0, 1.0]
                    obj.data[k].append(arr)
                obj.data["live"].append(np.ones(N, bool))
                obj.data["ready"].append(np.ones(N, bool))
                obj.data["foot_contact"].append(np.zeros((N, 4), np.uint8))
            lane_keys = ("depth", "depth_valid", "depth_time", "depth_available_time", "depth_intrinsics")
            obj.bank = type("B", (), {"data": [{"depth": [np.zeros((54, 96), np.uint8)],
                                                "depth_valid": [np.zeros((54, 96), np.uint8)],
                                                "depth_time": [np.float32(0)],
                                                "depth_available_time": [np.float32(0)],
                                                "depth_intrinsics": [np.eye(3, dtype=np.float32)]}]})()
            obj.upper = np.zeros(14, np.float32)
            obj.scales = np.ones(29, np.float32)
            obj.defaults = np.zeros((N, 29), np.float32)
            obj.yaw_signs = np.array([-1.0], np.float32)
            obj.trim_cache_enabled = True
            bc.BCCollect.save(obj)
            self.assertEqual(sorted(p.name for p in obj.out.iterdir()), ["bc.json", "sensors.npz", "ticks.npz"])
            meta, x, s = bc.validate_outputs(obj.out)
            self.assertEqual(meta["format"], "r8_teacher_bc_v1")
            self.assertEqual(meta["delay_ms"], 30)
            self.assertEqual(meta["yaw_signs"], [-1.0])
            self.assertIs(meta["trim_cache_enabled"], True)
            self.assertEqual(meta["stats"]["survived_count"], N)
            self.assertEqual(len(meta["stats"]["lanes"]), N)
            self.assertEqual(x["root"].shape, (T, N, 13))


if __name__ == "__main__":
    unittest.main()
