"""Standalone CPU unit tests for R8 bc_native.py (no simulator, GPU or old data)."""
from __future__ import annotations

import ast
import hashlib
import json
from pathlib import Path
import sys
import tempfile
import types
import unittest
from unittest import mock

import numpy as np

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

import bc_collect  # noqa: E402
import bc_native  # noqa: E402
import bc_scene  # noqa: E402
from route_control import RouteControl  # noqa: E402


def _make_teachers(acc: Path, skip=()):
    acc.mkdir(parents=True, exist_ok=True)
    for name in set(bc_native.TEACHER_FILES.values()):
        if name not in skip:
            (acc / name).write_bytes(("teacher:" + name).encode())
    return acc


def _opt(data: Path, scenario: str, acc: Path, *, seed: int = 123, n: int = 8):
    opt = bc_native.parse_args([
        "--data", str(data), "--split", "train", "--scenario", scenario,
        "--seed", str(seed), "--n", str(n),
    ])
    opt.accepted_dir = acc
    return opt


def _ticks(T: int = 35, N: int = 8, seed: int = 7) -> dict[str, np.ndarray]:
    rng = np.random.default_rng(seed)
    force = rng.uniform(0.0, 400.0, size=(T, N, 4)).astype(np.float32)
    root = np.zeros((T, N, 13), dtype=np.float32)
    root[:, :, 3] = 1.0  # xyzw identity
    return {
        "state": rng.normal(size=(T, N, 114)).astype(np.float32),
        "root": root,
        "cmd": rng.normal(size=(T, N, 3)).astype(np.float32),
        "req": rng.normal(size=(T, N, 3)).astype(np.float32),
        "live": np.ones((T, N), dtype=np.bool_),
        "teacher_target": rng.normal(size=(T, N, 29)).astype(np.float32),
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
    }


class _FakeBank:
    def __init__(self, N: int = 8):
        depth = np.ones((54, 96), dtype=np.uint16)
        valid = np.ones((54, 96), dtype=np.uint8)
        intr = np.eye(3, dtype=np.float32)
        self.data = [{
            "depth": [depth.copy()],
            "depth_valid": [valid.copy()],
            "depth_time": [0.1],
            "depth_available_time": [0.1 + 1.0 / 30.0],
            "depth_intrinsics": [intr.copy()],
        } for _ in range(N)]


class TestNativePlanning(unittest.TestCase):
    def test_scenarios_and_motion(self):
        self.assertEqual(bc_native.SCENARIOS, (
            "flat", "stairs_up", "slopes", "gap", "low_platforms", "stepping_stones_columns"
        ))
        self.assertEqual(bc_native.motion_scenario("flat"), "turn")
        for name in bc_native.NONFLAT_SCENARIOS:
            self.assertEqual(bc_native.motion_scenario(name), "straight")
        with self.assertRaises(ValueError):
            bc_native.validate_scenario("stairs_down")
        with self.assertRaises(ValueError):
            bc_native.validate_n(0)
        with self.assertRaises(ValueError):
            bc_native.validate_split("test")

    def test_teacher_paths_explicit_and_no_fallback(self):
        with tempfile.TemporaryDirectory() as td:
            acc = _make_teachers(Path(td) / "accepted", skip=("low_platforms_v3.pt",))
            # v2 exists but must not be silently used for low_platforms.
            (acc / "low_platforms.pt").write_bytes(b"v2-old")
            with self.assertRaises(FileNotFoundError):
                bc_native.teacher_path_for("low_platforms", accepted_dir=acc)
            self.assertEqual(bc_native.teacher_path_for("flat", accepted_dir=acc),
                             (acc / "stairs_up.pt").resolve())
            self.assertEqual(bc_native.teacher_path_for("stairs_up", accepted_dir=acc),
                             (acc / "stairs_up.pt").resolve())
            self.assertEqual(bc_native.teacher_path_for("gap", accepted_dir=acc),
                             (acc / "gap.pt").resolve())
            self.assertEqual(bc_native.teacher_path_for("slopes", accepted_dir=acc),
                             (acc / "slopes.pt").resolve())
            self.assertEqual(bc_native.teacher_path_for("stepping_stones_columns", accepted_dir=acc),
                             (acc / "stepping_stones_columns.pt").resolve())
            v3 = acc / "low_platforms_v3.pt"
            v3.write_bytes(b"v3")
            self.assertEqual(bc_native.teacher_path_for("low_platforms", accepted_dir=acc),
                             v3.resolve())
            self.assertEqual(bc_native.sha256_file(v3),
                             hashlib.sha256(b"v3").hexdigest())
            (acc / "gap.pt").unlink()
            with self.assertRaises(FileNotFoundError):
                bc_native.teacher_path_for("gap", accepted_dir=acc)

    def test_requests_reuse_bc_scene_motion(self):
        straight = bc_native.requests_for("stairs_up")
        self.assertEqual(straight.shape, (bc_scene.STRAIGHT_TICKS, 3))
        self.assertTrue(np.all(straight[:bc_scene.STRAIGHT_START_TICK] == 0.0))
        self.assertTrue(np.all(straight[bc_scene.STRAIGHT_START_TICK:, 0] == 0.55))
        self.assertTrue(np.all(straight[:, 1:] == 0.0))

        old = np.zeros((bc_scene.TURN_TICKS, 3), dtype=np.float32)
        old[100:180, 0] = 0.30
        old[100:180, 2] = 0.25
        old[300:360, 2] = -0.30
        with mock.patch.object(bc_scene, "_old_stop_requests", return_value=old):
            turn = bc_native.requests_for("flat")
        self.assertEqual(turn.shape, (bc_scene.TURN_TICKS, 3))
        self.assertAlmostEqual(float(turn[bc_scene.TURN_START_TICK:, 0].min()), 0.55, places=6)
        self.assertAlmostEqual(float(turn[bc_scene.TURN_START_TICK:, 0].max()), 0.55, places=6)
        self.assertGreater(float(turn[:, 2].max()), 0.2)
        self.assertLess(float(turn[:, 2].min()), -0.2)
        self.assertTrue(np.all(turn[:, 1] == 0.0))

    def test_terrain_geometry_prefers_actual_terrain_and_initial(self):
        self.assertEqual(bc_native.LOW_PLATFORMS_SPACING_M, 8.0)
        # Actual terrain.terrain dimensions win over differing cfg values.
        cfg = types.SimpleNamespace(terrain_length=99.0, terrain_width=77.0,
                                    spacing_size=55.0)
        holder = types.SimpleNamespace(
            _cfg=cfg, _env_length=8.0, _env_width=8.0, _spacing_size=8.0,
            _env_origins=np.full((2, 2, 3), -100.0, dtype=np.float32),
        )
        origins = np.zeros((2, 2, 3), dtype=np.float32)
        origins[1, :, 0] = 16.0
        origins[:, 1, 1] = 16.0
        terrain = types.SimpleNamespace(terrain=holder, _env_origins=origins)
        initial = np.zeros((4, 13), dtype=np.float32)
        initial[:, 0] = [0.2, -0.1, 0.15, 0.0]
        levels, cols = [0, 1, 0, 1], [0, 0, 1, 1]
        geom = bc_native.terrain_geometry_record(terrain, initial, levels, cols)
        self.assertEqual(geom["terrain_length_m"], 8.0)
        self.assertEqual(geom["terrain_width_m"], 8.0)
        self.assertEqual(geom["terrain_spacing_m"], 8.0)
        self.assertEqual(geom["spacing_size_m"], 8.0)
        self.assertEqual(geom["terrain_pitch_m"], 16.0)
        self.assertEqual(geom["next_tile_axis"], "+x")
        self.assertEqual(geom["next_tile_boundary_x_m"], [12.0, 28.0, 12.0, 28.0])
        np.testing.assert_allclose(geom["next_tile_margin_m"],
                                   [11.8, 28.1, 11.85, 28.0], atol=1e-6)
        self.assertIn("_env_length", geom["next_tile_geometry_source"])
        self.assertIn("terrain._env_origins", geom["next_tile_geometry_source"])
        self.assertIn("initial", geom["next_tile_geometry_source"])

        # Fallback records cfg only when actual attributes are absent.
        fallback_holder = types.SimpleNamespace(_cfg=cfg)
        fallback = bc_native.terrain_geometry_record(
            types.SimpleNamespace(terrain=fallback_holder, _env_origins=origins),
            initial, levels, cols,
        )
        self.assertEqual(fallback["terrain_length_m"], 99.0)
        self.assertEqual(fallback["terrain_spacing_m"], 55.0)
        self.assertIn("cfg.", fallback["next_tile_geometry_source"])

        trial = bc_native.Native.__new__(bc_native.Native)
        trial.cfg = types.SimpleNamespace(n=4)
        trial.terrain = "low_platforms"
        trial.motion = "straight"
        trial.setup(terrain, initial, levels, cols, np.zeros((1, 4, 4)), None)
        self.assertEqual(trial.terrain_geometry["terrain_length_m"], 8.0)
        self.assertEqual(trial.terrain_geometry["terrain_spacing_m"], 8.0)
        self.assertEqual(trial.levels, levels)
        self.assertEqual(trial.cols, cols)

    def test_first_next_tile_ticks(self):
        root_x = np.array([
            [0.0, 0.0, 0.0, 0.0],
            [4.9, 5.0, 5.4, 1.0],
            [5.0, 5.1, 5.5, 2.0],
        ], dtype=np.float32)
        self.assertEqual(
            bc_native.first_next_tile_ticks(root_x, [5.0, 5.0, 5.5, None]),
            [2, 1, 2, None],
        )
        self.assertEqual(bc_native.first_next_tile_ticks(root_x, [None] * 4),
                         [None] * 4)

    def test_low_platforms_spacing_8m_only_changes_low_platforms(self):
        line1 = "            overrides.update(spacing_size=1.0, raw_base_height_terrain_mask=[])\n"
        line8 = "            overrides.update(spacing_size=8.0, raw_base_height_terrain_mask=[])\n"
        sample = "head\n" + line1 + "tail\n"
        for scenario in bc_native.SCENARIOS:
            if scenario == "low_platforms":
                changed = bc_native.patch_low_platforms_spacing(sample, scenario)
                self.assertEqual(changed, sample.replace(line1, line8))
                self.assertIn(line8, changed)
                self.assertNotIn(line1, changed)
            else:
                self.assertEqual(
                    bc_native.patch_low_platforms_spacing(sample, scenario), sample
                )
        with self.assertRaises(ValueError):
            bc_native.patch_low_platforms_spacing(sample, "stairs_down")
        with self.assertRaises(ValueError):
            bc_native.patch_low_platforms_spacing("missing", "low_platforms")


class TestNativeIntegration(unittest.TestCase):
    def test_native_flat_actual_schedule_signed_train_only(self):
        old = np.zeros((bc_scene.TURN_TICKS, 3), dtype=np.float32)
        old[100:180, 0] = 0.30
        old[100:180, 2] = -0.25  # all-right manual turn like original template
        old[300:360, 2] = -0.30
        with tempfile.TemporaryDirectory() as td:
            acc = _make_teachers(Path(td) / "accepted")
            cases = (
                ("train", "flat", [1, -1, 1, -1, 1, -1, 1, -1]),
                ("val", "flat", [1] * 8),
                ("train", "stairs_up", [1] * 8),
            )
            for split, scenario, expected_signs in cases:
                opt = bc_native.parse_args([
                    "--data", str(Path(td) / "DATA"), "--split", split,
                    "--scenario", scenario, "--seed", "123", "--n", "8",
                ])
                opt.accepted_dir = acc
                with mock.patch.object(bc_scene, "_old_stop_requests", return_value=old):
                    trial = bc_native.Native(opt)
                buf = np.zeros((len(trial.req), 8, 4), dtype=np.float32)
                out = trial.schedule(buf)
                template = trial.req
                signs = np.asarray(expected_signs, dtype=np.float32)
                expected = np.repeat(template[:, None, :], 8, axis=1)
                expected[:, signs == -1, 2] *= -1.0
                expected_stand = np.abs(expected).max(-1) < 0.01
                np.testing.assert_allclose(out[:, :, :3], expected, atol=1e-7, rtol=0)
                np.testing.assert_array_equal(out[:, :, 3], expected_stand)
                np.testing.assert_allclose(out[:, :, 1], 0.0, atol=0, rtol=0)
                # vx, timing, manual release and post-460 full stick unchanged
                np.testing.assert_allclose(out[:, :, 0], expected[:, :, 0], atol=0, rtol=0)
                self.assertAlmostEqual(float(out[bc_scene.TURN_START_TICK:, :, 0].min()), 0.55, places=6)
                self.assertAlmostEqual(float(out[bc_scene.TURN_START_TICK:, :, 0].max()), 0.55, places=6)
                self.assertEqual(np.sign(out[:, :, 2]).tolist(),
                                 np.sign(expected[:, :, 2]).tolist())
                actual_signs = bc_scene.yaw_signs(trial.motion, 8, split)
                np.testing.assert_array_equal(actual_signs, signs)

    def test_native_subclasses_and_reuses_bc_collect_control(self):
        self.assertTrue(issubclass(bc_native.Native, bc_collect.BCCollect))
        self.assertIs(bc_native.Streams, bc_collect.Streams)
        self.assertIs(bc_native.Native.command, bc_collect.BCCollect.command)
        self.assertIs(bc_native.Native.select, bc_collect.BCCollect.select)
        self.assertIs(bc_native.Native.prime, bc_collect.BCCollect.prime)
        self.assertIs(bc_native.Native.bank_factory, bc_collect.BCCollect.bank_factory)
        self.assertIsNot(bc_native.Native.place, bc_collect.BCCollect.place)

    def test_native_init_and_metadata_use_terrain_and_motion_separately(self):
        with tempfile.TemporaryDirectory() as td:
            acc = _make_teachers(Path(td) / "accepted")
            opt = _opt(Path(td) / "DATA", "low_platforms", acc, seed=123, n=8)
            trial = bc_native.Native(opt)
            self.assertEqual(trial.terrain, "low_platforms")
            self.assertEqual(trial.motion, "straight")
            self.assertEqual(trial.teacher_path, (acc / "low_platforms_v3.pt").resolve())
            self.assertEqual(trial.req.shape, (bc_scene.STRAIGHT_TICKS, 3))
            self.assertIsInstance(trial.route, RouteControl)
            self.assertEqual(trial.out.parent, (Path(td) / "DATA" / "train").resolve())
            self.assertTrue(trial.out.name.startswith("low_platforms-123-"))
            self.assertEqual(trial.place(None, None, None),
                             dict(terrain="low_platforms", motion="straight", native_placement=True))
            self.assertFalse(trial.trim_cache_enabled)

            # Minimal save path contract (no simulator arrays from old data).
            tick_arrays = _ticks(35, 8)
            # lane 0 reaches boundary 5.0 at tick 10; lane 2 at tick 20; others never
            tick_arrays["root"][10:, 0, 0] = 5.0
            tick_arrays["root"][20:, 2, 0] = 6.0
            trial.data = {k: list(v) for k, v in tick_arrays.items()}
            bank = _FakeBank(8)
            with mock.patch.object(bc_collect, "install_trim_cache_once") as install:
                trial.prime(None, bank, types.SimpleNamespace(trackers=[]),
                            None, None, None, None,
                            np.zeros(29, dtype=np.float32),
                            np.ones(29, dtype=np.float32),
                            np.zeros(14, dtype=np.float32))
                install.assert_called_once_with()
            self.assertTrue(trial.trim_cache_enabled)
            trial.bank = bank
            trial.levels = [2, 4, 6, 8, 2, 4, 6, 8]
            trial.cols = [0, 0, 0, 0, 1, 1, 1, 1]
            trial.terrain_geometry = {
                "terrain_length_m": 8.0, "terrain_width_m": 8.0,
                "terrain_spacing_m": 8.0, "spacing_size_m": 8.0,
                "terrain_pitch_m": 16.0, "next_tile_axis": "+x",
                "next_tile_boundary_x_m": [5.0, 5.0, 5.0, None, 5.0, 5.0, 5.0, 5.0],
                "next_tile_margin_m": [4.8, 4.9, 4.85, None, 4.8, 4.8, 4.8, 4.8],
                "next_tile_geometry_source": "test actual terrain.terrain + initial",
            }
            trial.save()
            meta, x, s = bc_native.validate_native_outputs(trial.out)
            self.assertEqual(meta["scenario"], "low_platforms")
            self.assertEqual(meta["motion"], "straight")
            self.assertEqual(meta["terrain"], "low_platforms")
            self.assertEqual(meta["seed"], 123)
            self.assertEqual(meta["levels"], trial.levels)
            self.assertEqual(meta["cols"], trial.cols)
            self.assertEqual(meta["student_executed"], 0)
            self.assertEqual(meta["cfg_mode"], "off")
            self.assertTrue(meta["full_stick"])
            self.assertIs(meta["trim_cache_enabled"], True)
            self.assertEqual(meta["terrain_length_m"], 8.0)
            self.assertEqual(meta["terrain_width_m"], 8.0)
            self.assertEqual(meta["terrain_spacing_m"], 8.0)
            self.assertEqual(meta["spacing_size_m"], 8.0)
            self.assertEqual(meta["terrain_pitch_m"], 16.0)
            self.assertEqual(meta["next_tile_boundary_x_m"],
                             [5.0, 5.0, 5.0, None, 5.0, 5.0, 5.0, 5.0])
            self.assertEqual(meta["next_tile_margin_m"],
                             [4.8, 4.9, 4.85, None, 4.8, 4.8, 4.8, 4.8])
            self.assertEqual(meta["next_tile_first_tick"],
                             [10, None, 20, None, None, None, None, None])
            self.assertIn("terrain.terrain", meta["next_tile_geometry_source"])
            self.assertEqual(meta["yaw_signs"], [1] * 8)
            expected_sha = hashlib.sha256(
                np.ascontiguousarray(x["scheduled"], dtype=np.float32).tobytes()
            ).hexdigest()
            template_sha = hashlib.sha256(
                np.ascontiguousarray(trial.req, dtype=np.float32).tobytes()
            ).hexdigest()
            self.assertEqual(meta["requests_sha256"], expected_sha)
            self.assertNotEqual(meta["requests_sha256"], template_sha)
            self.assertEqual(meta["teacher_sha256"],
                             hashlib.sha256(b"teacher:low_platforms_v3.pt").hexdigest())
            self.assertEqual(x["odom"].shape, (35, 8, 3))
            self.assertEqual(s["upper"].shape, (14,))
            self.assertEqual(
                {p.name for p in trial.out.iterdir() if p.is_file()},
                {"bc.json", "ticks.npz", "sensors.npz"},
            )
        # validate rejects the old movement-name-as-scenario metadata
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            for name in ("bc.json", "ticks.npz", "sensors.npz"):
                pass
            # Build minimal valid files via a Native save, then tamper metadata.
            acc = _make_teachers(root / "accepted")
            opt = _opt(root / "DATA", "flat", acc, seed=9)
            old = np.zeros((bc_scene.TURN_TICKS, 3), dtype=np.float32)
            old[:, 0] = 0.2
            old[100:120, 2] = 0.3
            old[150:170, 2] = -0.3
            with mock.patch.object(bc_scene, "_old_stop_requests", return_value=old):
                trial = bc_native.Native(opt)
            trial.data = {k: list(v) for k, v in _ticks(35, 8).items()}
            trial.upper = np.zeros(14, dtype=np.float32)
            trial.scales = np.ones(29, dtype=np.float32)
            trial.defaults = np.zeros(29, dtype=np.float32)
            trial.bank = _FakeBank(8)
            trial.save()
            meta = json.loads((trial.out / "bc.json").read_text())
            self.assertEqual(meta["scenario"], "flat")
            self.assertEqual(meta["motion"], "turn")
            self.assertEqual(meta["yaw_signs"], [1, -1, 1, -1, 1, -1, 1, -1])
            self.assertNotEqual(
                meta["requests_sha256"],
                hashlib.sha256(
                    np.ascontiguousarray(trial.req, dtype=np.float32).tobytes()
                ).hexdigest(),
            )
            bad = dict(meta, scenario="turn")
            (trial.out / "bc.json").write_text(json.dumps(bad))
            with self.assertRaises(ValueError):
                bc_native.validate_native_outputs(trial.out)

    def test_patch_source_restores_native_terrain_and_hides_student(self):
        with tempfile.TemporaryDirectory() as td:
            acc = _make_teachers(Path(td) / "accepted")
            for scenario in bc_native.SCENARIOS:
                teacher = bc_native.TEACHER_FILES[scenario]
                opt = _opt(Path(td) / "DATA", scenario, acc, seed=55)
                src = bc_native.patch_source(opt)
                self.assertNotIn("bc_scene.install(trial", src)
                self.assertNotIn("overrides.update(num_rows=n//8", src)
                self.assertIn("terrain._terrain_levels[:] = torch.tensor(levels)", src)
                self.assertIn("terrain._terrain_types[:] = torch.tensor(cols)", src)
                self.assertIn("TEACHER_REF = Path(%r)" % str((acc / teacher).resolve()), src)
                self.assertIn("from pointmap_student_runtime import OnlineSparsePointMaps", src)
                self.assertNotIn("PointMapStudentAdapter", src)
                self.assertNotIn("student.step", src)
                self.assertIn("_r6e_slopes_cap_patch", src)
                self.assertIn("--slopes-profile", src)
                self.assertNotIn("result.json').write_text", src)
                self.assertNotIn("friction_audit.json').write_text", src)
                line1 = "            overrides.update(spacing_size=1.0, raw_base_height_terrain_mask=[])"
                line8 = "            overrides.update(spacing_size=8.0, raw_base_height_terrain_mask=[])"
                if scenario == "low_platforms":
                    self.assertIn(line8, src)
                    self.assertNotIn(line1, src)
                    # Observed low-platform spawn mask/offset unchanged.
                    self.assertIn(
                        "overrides['spawn'] = replace(tt.spawn, xy_offset_range=0.20, "
                        "xy_offset_terrain_mask=[])", src
                    )
                else:
                    self.assertIn(line1, src)
                    self.assertNotIn(line8, src)
                code = bc_native.build(opt)
                self.assertEqual(type(code).__name__, "code")

    def test_native_argv_full_stick_cfg_off_and_slopes_cap(self):
        with tempfile.TemporaryDirectory() as td:
            acc = _make_teachers(Path(td) / "accepted")
            opt = _opt(Path(td) / "DATA", "slopes", acc, seed=77, n=8)
            trial = types.SimpleNamespace(
                teacher_path=(acc / "slopes.pt").resolve(),
                out=Path(td) / "out", terrain="slopes", steps=700,
            )
            argv = bc_native.native_argv(opt, trial)
            self.assertIn("--worker", argv)
            self.assertEqual(argv[argv.index("--terrain") + 1], "slopes")
            self.assertEqual(argv[argv.index("--checkpoint") + 1], str(trial.teacher_path))
            self.assertEqual(argv[argv.index("--cfg-mode") + 1], "off")
            self.assertEqual(argv[argv.index("--vx") + 1], "0.55")
            self.assertEqual(argv[argv.index("--slopes-profile") + 1], "cap_25deg")
            self.assertNotIn("--student", argv)
            self.assertNotIn("--student-checkpoint", argv)
            self.assertEqual(argv.count("--checkpoint"), 1)

    def test_cli_exact_command(self):
        args = bc_native.parse_args([
            "--data", "/tmp/r8_data", "--split", "val", "--scenario", "low_platforms",
            "--seed", "123", "--n", "8",
        ])
        self.assertEqual(args.scenario, "low_platforms")
        self.assertEqual(args.split, "val")
        self.assertEqual(args.n, 8)
        self.assertTrue(args.loop)
        self.assertTrue(args.trim)
        self.assertFalse(args.release)
        self.assertEqual(args.restore_at, bc_native.N_TICKS)
        with self.assertRaises(SystemExit):
            from contextlib import redirect_stderr
            import io
            with redirect_stderr(io.StringIO()):
                bc_native.parse_args(["--data", "/tmp/x", "--split", "train",
                                      "--scenario", "stairs_down", "--seed", "1", "--n", "8"])
        with self.assertRaises(ValueError):
            bc_native.parse_args(["--data", "/tmp/x", "--split", "train",
                                  "--scenario", "flat", "--seed", "1", "--n", "0"])

    def test_no_legacy_student_loading_and_no_top_level_torch(self):
        src = (HERE / "bc_native.py").read_text(encoding="utf-8")
        tree = ast.parse(src)
        top_imports = set()
        for node in tree.body:
            if isinstance(node, ast.Import):
                top_imports.update(a.name.split(".")[0] for a in node.names)
            elif isinstance(node, ast.ImportFrom) and node.module:
                top_imports.add(node.module.split(".")[0])
        self.assertNotIn("torch", top_imports)
        self.assertNotIn("isaacgym", top_imports)


if __name__ == "__main__":
    unittest.main()
