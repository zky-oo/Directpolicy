"""CPU checks for the R8 BC scene helpers.

The functional tests use a small synthetic terrain generator and fake
simulator objects.  The original stop-command check reads the Mac R7-v2
commands.npz/commands.json when present and verifies its SHA.  An optional
real-terrain check uses the local Holosoma terrain_utils when available.
"""
from __future__ import annotations

import hashlib
import importlib.util
import json
import sys
import types
import unittest
from pathlib import Path

import numpy as np

import bc_scene

R7V2_DIR = Path(
    "/Users/zky/Documents/Codex/2026-12-16/agy-unitree-g1-sim2real-dr-finetuning"
    "/outputs/R7-v2"
)
REAL_TERRAIN_UTILS = Path(
    "/Users/zky/Documents/Codex/2026-11-05/yue/work/rpl_source/thirdparty/"
    "holosoma/src/holosoma/holosoma/utils/terrain_utils.py"
)
OLD_STOP_SHA = "d749800b9edb14753634eca187e14e7177d9ea7c3660602ff07bfe7e12110860"


class FakeSubTerrain:
    def __init__(self, name, width, length, horizontal_scale, vertical_scale):
        self.name = name
        self.width = width
        self.length = length
        self.height_field_raw = None


class FakeTerrainUtils:
    SubTerrain = FakeSubTerrain

    @staticmethod
    def pyramid_stairs_terrain(
        hf, step_width, step_height, platform_size, random_step_height_range
    ):
        # A seed-sensitive synthetic stair profile with the real first/last
        # drop positions (native rows 99..154 every 5 rows); the real
        # generator is exercised separately by test_real_terrain_profiles_unique.
        arr = np.full((160, 160), 1000, dtype=np.int16)
        drop = max(2, int(round(float(step_height) * 50.0)))
        height = 1000
        for k, row in enumerate(range(99, 155, 5)):
            height -= drop + int(np.random.randint(0, 7))
            arr[row:, :] = height
        hf.height_field_raw = arr


class FakeTerrain:
    curriculum_terrain = None

    def __init__(self, rows):
        self._cfg = types.SimpleNamespace(
            step_width_range=(0.25, 0.30),
            stairs_offset=0.01,
            stairs_ratio=0.25,
            platform_size=2.0,
            random_step_height_range=(-0.01, 0.03),
        )
        self._env_origins = np.zeros((rows, 8, 3), dtype=np.float64)
        self._terrain_type_grid = np.zeros((rows, 8), dtype=np.int64)
        self.tiles = {}
        self.r7_specs = []

    def add_terrain_to_map(self, tile, row, col):
        self.tiles[(int(row), int(col))] = tile


def _inject_fake_holosoma():
    names = [
        "holosoma",
        "holosoma.simulator",
        "holosoma.simulator.shared",
        "holosoma.simulator.shared.terrain",
    ]
    mod = types.ModuleType("holosoma.simulator.shared.terrain")
    mod.Terrain = FakeTerrain
    mod.terrain_utils = FakeTerrainUtils
    for name in names:
        sys.modules[name] = types.ModuleType(name)
    sys.modules[names[-1]] = mod


def _remove_fake_holosoma():
    for name in (
        "holosoma.simulator.shared.terrain",
        "holosoma.simulator.shared",
        "holosoma.simulator",
        "holosoma",
    ):
        sys.modules.pop(name, None)


class SceneTests(unittest.TestCase):
    def setUp(self):
        self._saved_cmd_dir = bc_scene.OLD_COMMAND_DIR
        bc_scene.OLD_COMMAND_DIR = R7V2_DIR
        _inject_fake_holosoma()

    def tearDown(self):
        bc_scene.OLD_COMMAND_DIR = self._saved_cmd_dir
        _remove_fake_holosoma()

    def _install(self, n, seed, scenario):
        # A None entry makes any import of pointmap_sparse fail immediately;
        # install must only build terrain and leave cache trimming to prime().
        sentinel = object()
        saved = sys.modules.get("pointmap_sparse", sentinel)
        sys.modules["pointmap_sparse"] = None
        try:
            result = bc_scene.install(n, seed, scenario)
            self.assertIsNone(sys.modules.get("pointmap_sparse"))
            self.assertFalse(hasattr(bc_scene, "trim_cache"))
            self.assertFalse(hasattr(bc_scene, "_trimmed_add_depth"))
        finally:
            if saved is sentinel:
                sys.modules.pop("pointmap_sparse", None)
            else:
                sys.modules["pointmap_sparse"] = saved
        terrain = FakeTerrain(n // 8)
        self.assertIsNotNone(FakeTerrain.curriculum_terrain)
        FakeTerrain.curriculum_terrain(terrain)
        return result, terrain

    def test_requests_straight(self):
        req = bc_scene.requests("straight")
        self.assertEqual(req.shape, (740, 3))
        self.assertEqual(req.dtype, np.float32)
        self.assertTrue(np.all(req[:30] == 0.0))
        self.assertTrue(np.all(req[30:, 0] == np.float32(0.55)))
        self.assertTrue(np.all(req[:, 1:] == 0.0))
        req[0, 0] = 9.0
        self.assertEqual(float(bc_scene.requests("straight")[0, 0]), 0.0)

    @unittest.skipUnless(R7V2_DIR.exists(), "Mac R7-v2 commands not available")
    def test_original_stop_commands_sha_and_turn_timing(self):
        stop = bc_scene.load_stop(R7V2_DIR / "commands.npz", R7V2_DIR / "commands.json")
        self.assertEqual(stop.shape, (793, 3))
        self.assertEqual(stop.dtype, np.float32)
        self.assertEqual(
            hashlib.sha256(np.ascontiguousarray(stop).tobytes()).hexdigest(), OLD_STOP_SHA
        )
        req = bc_scene.requests("turn")
        self.assertEqual(req.shape, (793, 3))
        np.testing.assert_array_equal(req[:460], stop[:460])
        self.assertTrue(np.all(req[460:, 0] == np.float32(0.55)))
        np.testing.assert_array_equal(req[:, 1:], stop[:, 1:])

    def test_requests_rejects_unknown_and_missing_commands(self):
        with self.assertRaises(ValueError):
            bc_scene.requests("sideways")
        bc_scene.OLD_COMMAND_DIR = Path("/nonexistent-r8-command-dir")
        with self.assertRaises(FileNotFoundError):
            bc_scene.requests("turn")

    def test_straight_timing_covers_stairs_and_exit(self):
        _, terrain = self._install(8, 72800004, "straight")
        req = bc_scene.requests("straight")
        moving_ticks = int(np.count_nonzero(req[:, 0] >= np.float32(.45)))
        travel = moving_ticks * 0.02 * float(req[30, 0])
        self.assertEqual(moving_ticks, 710)
        backs = []
        for s in terrain.r7_specs:
            last_riser = s["riser_x"][-1]
            tile_end = s["row"] * 18.0 + 16.0
            end_x = s["spawn"][0] + travel
            self.assertGreater(end_x, last_riser)
            self.assertLess(end_x, tile_end)
            self.assertAlmostEqual(s["spawn"][2], s["top_m"], places=5)
            self.assertAlmostEqual(s["riser_x"][0] - s["spawn"][0], s["straight_back_m"], places=5)
            backs.append(s["straight_back_m"])
        self.assertAlmostEqual(min(backs), 1.6, places=6)
        self.assertAlmostEqual(max(backs), 2.7, places=6)
        self.assertEqual(len(set(round(x, 6) for x in backs)), 8)

    def test_install_layout_seeds_crossing_and_spacing(self):
        n = 16
        result, terrain = self._install(n, 72800000, "straight")
        self.assertEqual(result["rows"], 2)
        self.assertEqual(result["cols"], 8)
        self.assertEqual(len(terrain.r7_specs), n)
        self.assertEqual(len(terrain.tiles), n)
        specs = terrain.r7_specs
        levels = [s["level"] for s in specs]
        self.assertEqual(levels[:8], [2, 4, 6, 8, 8, 6, 4, 2])
        for level in (2, 4, 6, 8):
            self.assertEqual(levels.count(level), 4)
            backs = [s["straight_back_m"] for s in specs if s["level"] == level]
            extras = [s["turn_extra_m"] for s in specs if s["level"] == level]
            self.assertLess(min(backs), 2.15)
            self.assertGreater(max(backs), 2.15)
            self.assertAlmostEqual(sum(backs) / len(backs), 2.15, places=6)
            self.assertLess(min(extras), 0.25)
            self.assertGreater(max(extras), 0.25)
            self.assertAlmostEqual(sum(extras) / len(extras), 0.25, places=6)
        seeds = [s["seed"] for s in specs]
        noises = [s["noise_seed"] for s in specs]
        self.assertEqual(seeds, list(range(72800001, 72800001 + n)))
        self.assertEqual(noises, list(range(72800011, 72800011 + n)))
        self.assertFalse(set(seeds + noises) & set(range(72520000, 72521000)))
        self.assertEqual(len({s["centerline_sha"] for s in specs}), n)
        self.assertEqual(len({s["stair_section_sha"] for s in specs}), n)
        self.assertEqual(len({s["extended_sha"] for s in specs}), n)
        for s in specs:
            self.assertEqual(s["stair_section_sha"], s["descent_sha"])
        self.assertEqual(
            [round(s["straight_back_m"], 6) for s in specs],
            [round(1.6 + 1.1 * i / 15.0, 6) for i in range(n)],
        )
        self.assertEqual(
            [round(s["turn_extra_m"], 6) for s in specs],
            [round(0.05 + 0.40 * i / 15.0, 6) for i in range(n)],
        )
        for i, s in enumerate(specs):
            self.assertEqual((s["row"], s["col"]), (i // 8, i % 8))
            np.testing.assert_allclose(terrain._env_origins[s["row"], s["col"]], s["spawn"])
            self.assertAlmostEqual(s["spawn"][1], (i % 8) * 10.0 + 4.0)
            self.assertAlmostEqual(s["riser_x"][0] - s["spawn"][0], s["straight_back_m"], places=5)
            self.assertGreaterEqual(s["riser_x"][0], s["row"] * 18.0)
            self.assertEqual(terrain.tiles[(s["row"], s["col"])].height_field_raw.shape, (320, 160))
        row0 = specs[0]["riser_x"][0]
        row1 = specs[8]["riser_x"][0]
        self.assertAlmostEqual(row1 - row0, 18.0, delta=1.0)
        self.assertGreaterEqual(specs[1]["spawn"][1] - specs[0]["spawn"][1], 10.0)

    def test_install_sizes_scenarios_and_old_acceptance_guard(self):
        for scenario in ("straight", "turn"):
            for n in (8, 16, 24, 32):
                _, terrain = self._install(n, 72800001, scenario)
                self.assertEqual(len(terrain.r7_specs), n)
                self.assertEqual(len({s["stair_section_sha"] for s in terrain.r7_specs}), n)
                self.assertEqual(sorted(set(s["level"] for s in terrain.r7_specs)), [2, 4, 6, 8])
        straight = self._install(8, 72800002, "straight")[1].r7_specs
        turn = self._install(8, 72800002, "turn")[1].r7_specs
        self.assertEqual([s["seed"] for s in straight], [s["seed"] for s in turn])
        self.assertEqual([s["noise_seed"] for s in straight], [s["noise_seed"] for s in turn])
        with self.assertRaises(ValueError):
            bc_scene.install(8, 72520000, "straight")
        with self.assertRaises(ValueError):
            bc_scene.install(8, 72519995, "straight")

    @unittest.skipUnless(R7V2_DIR.exists(), "Mac R7-v2 commands not available")
    def test_place_straight_and_turn_distances(self):
        n = 8
        _, terrain = self._install(n, 72800003, "straight")
        sim = types.SimpleNamespace(
            robot_root_states=np.zeros((n, 13), dtype=np.float32),
            calls=[],
            set_actor_root_state_tensor_robots=lambda: sim.calls.append("set"),
            refresh_sim_tensors=lambda: sim.calls.append("refresh"),
        )
        facts = bc_scene.place(sim, types.SimpleNamespace(terrain=terrain), "straight")
        self.assertEqual(facts["scenario"], "straight")
        expected_x = np.array(
            [s["riser_x"][0] - s["straight_back_m"] for s in terrain.r7_specs],
            dtype=np.float32,
        )
        expected_y = np.array([s["spawn"][1] for s in terrain.r7_specs], dtype=np.float32)
        np.testing.assert_allclose(sim.robot_root_states[:, 0], expected_x)
        np.testing.assert_allclose(sim.robot_root_states[:, 1], expected_y)
        np.testing.assert_allclose(
            sim.robot_root_states[:, 3:7],
            np.tile(np.array([0.0, 0.0, 0.0, 1.0], dtype=np.float32), (n, 1)),
        )
        self.assertEqual(sim.calls, ["set", "refresh"])
        self.assertGreater(np.std(sim.robot_root_states[:, 0]), 0.05)

        turn_req = bc_scene.requests("turn")
        delta, azimuth = bc_scene.approach_pose(turn_req)
        facts2 = bc_scene.place(sim, terrain, "turn")
        r7_x = np.array([s["riser_x"][0] for s in terrain.r7_specs]) + delta[0]
        r7_y = np.array([s["spawn"][1] for s in terrain.r7_specs]) + delta[1]
        extra = np.array([s["turn_extra_m"] for s in terrain.r7_specs])
        self.assertAlmostEqual(float(extra.min()), 0.05, places=6)
        self.assertAlmostEqual(float(extra.max()), 0.45, places=6)
        self.assertEqual(len({round(float(x), 6) for x in extra}), n)
        np.testing.assert_allclose(sim.robot_root_states[:, 0], r7_x - extra, atol=1e-5)
        np.testing.assert_allclose(sim.robot_root_states[:, 1], r7_y, atol=1e-5)
        np.testing.assert_allclose(
            sim.robot_root_states[:, 0] - r7_x, -extra, atol=1e-5
        )
        qz = np.sin(azimuth / 2.0)
        qw = np.cos(azimuth / 2.0)
        np.testing.assert_allclose(sim.robot_root_states[:, 4], 0.0, atol=1e-6)
        np.testing.assert_allclose(sim.robot_root_states[:, 5], qz, atol=1e-6)
        np.testing.assert_allclose(sim.robot_root_states[:, 6], qw, atol=1e-6)
        self.assertAlmostEqual(facts2["azimuth_deg"], np.degrees(azimuth), places=4)

    @unittest.skipUnless(REAL_TERRAIN_UTILS.exists(), "real terrain_utils not available")
    def test_real_terrain_profiles_unique(self):
        spec = importlib.util.spec_from_file_location("r8_real_tu", REAL_TERRAIN_UTILS)
        tu = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(tu)
        cfg = types.SimpleNamespace(
            horizontal_scale=0.05,
            vertical_scale=0.005,
            scale_factor=1.0,
            fixed_step_height=0.0,
            step_width_range=(0.25, 0.30),
            stairs_offset=0.01,
            stairs_ratio=0.25,
            platform_size=2.0,
            random_step_height_range=(-0.01, 0.03),
        )
        layout = bc_scene._layout(32, 82500000, "straight")
        seen = set()
        for i, (row, col, level, seed, noise, back, extra) in enumerate(layout):
            heights, rec = bc_scene._tile(
                tu, cfg, row, col, level, seed, noise, i, back, extra
            )
            self.assertEqual(heights.shape, (320, 160))
            self.assertNotIn(rec["stair_section_sha"], seen)
            seen.add(rec["stair_section_sha"])
            self.assertFalse(bc_scene.OLD_ACCEPTANCE_LO <= seed < bc_scene.OLD_ACCEPTANCE_HI)
            if row == 0:
                self.assertAlmostEqual(rec["riser_x"][0], 7.95, places=5)
                self.assertAlmostEqual(rec["riser_x"][-1], 10.70, places=5)
        self.assertEqual(len(seen), 32)
        reserved_path = Path(
            "/Users/zky/Documents/Codex/2026-12-16/agy-unitree-g1-sim2real-dr-finetuning"
            "/outputs/R7-review/reserved.json"
        )
        if reserved_path.exists():
            old_seen = set()
            for j, old in enumerate(json.loads(reserved_path.read_text())):
                _, old_rec = bc_scene._tile(
                    tu, cfg, 0, 0, old["level"], old["seed"], old["seed"] + 10, j, 1.6, 0.05
                )
                # The original stair-section SHA, not the shifted full
                # centerline SHA, must identify the old cross-section.
                self.assertEqual(old_rec["stair_section_sha"], old["digest"])
                old_seen.add(old_rec["stair_section_sha"])
            self.assertFalse(seen & old_seen)

    @unittest.skipUnless(
        REAL_TERRAIN_UTILS.exists() and R7V2_DIR.exists(),
        "real terrain_utils or Mac R7-v2 commands not available",
    )
    def test_real_train_holdout_8_24_endpoints_and_platform(self):
        spec = importlib.util.spec_from_file_location("r8_real_tu2", REAL_TERRAIN_UTILS)
        tu = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(tu)
        cfg = types.SimpleNamespace(
            horizontal_scale=0.05,
            vertical_scale=0.005,
            scale_factor=1.0,
            fixed_step_height=0.0,
            step_width_range=(0.25, 0.30),
            stairs_offset=0.01,
            stairs_ratio=0.25,
            platform_size=2.0,
            random_step_height_range=(-0.01, 0.03),
        )
        straight_req = bc_scene.requests("straight")
        turn_req = bc_scene.requests("turn")
        delta, _ = bc_scene.approach_pose(turn_req)
        straight_nominal = float(straight_req[:, 0].sum() * 0.02)
        turn_nominal = float(turn_req[:, 0].sum() * 0.02)
        for n in (8, 24):
            for seed in (82500000, 82600000):
                layout = bc_scene._layout(n, seed, "straight")
                for i, (row, col, level, tseed, noise, back, extra) in enumerate(layout):
                    heights, rec = bc_scene._tile(
                        tu, cfg, row, col, level, tseed, noise, i, back, extra
                    )
                    self.assertTrue(np.all(heights[bc_scene.STAIR_END_ROW:] == 0))
                    self.assertFalse(bc_scene.OLD_ACCEPTANCE_LO <= tseed < bc_scene.OLD_ACCEPTANCE_HI)
                    if row == 0:
                        self.assertAlmostEqual(rec["riser_x"][0], 7.95, places=5)
                        self.assertAlmostEqual(rec["riser_x"][-1], 10.70, places=5)
                    row_start = row * bc_scene.ROW_STEP_M
                    tile_end = row_start + bc_scene.TILE_LENGTH_M
                    # Straight k30 endpoint and both mirrored turn starts.
                    straight_start = rec["spawn"][0]
                    straight_end = straight_start + straight_nominal
                    self.assertGreater(straight_end, rec["riser_x"][-1])
                    self.assertLess(straight_end, tile_end)
                    self.assertGreaterEqual(straight_start, row_start)
                    self.assertLess(straight_start, rec["riser_x"][0])
                    for sign in (1, -1):
                        turn_start_x = rec["riser_x"][0] + delta[0] - extra
                        turn_start_y = rec["spawn"][1] + sign * delta[1]
                        turn_end = turn_start_x + turn_nominal
                        self.assertGreater(turn_end, rec["riser_x"][-1])
                        self.assertLess(turn_end, tile_end)
                        self.assertGreaterEqual(turn_start_x, row_start)
                        self.assertLess(turn_start_x, rec["riser_x"][0])
                        self.assertLessEqual(abs(turn_start_y - rec["spawn"][1]), 1.0)
                        xpix = int((turn_start_x - row_start) / bc_scene.HS)
                        ypix = int((turn_start_y - col * bc_scene.COL_STEP_M) / bc_scene.HS)
                        self.assertLess(xpix, bc_scene.STAIR_START_ROW)
                        self.assertEqual(
                            heights[xpix, ypix], int(round(rec["top_m"] / bc_scene.VS))
                        )

    def test_tile_shift_preserves_native_stair_profile(self):
        cfg = FakeTerrain(1)._cfg
        layout = bc_scene._layout(24, 82500000, "straight")
        for i, (row, col, level, seed, noise, back, extra) in enumerate(layout):
            native, _ = bc_scene._hill(FakeTerrainUtils, cfg, seed, level)
            native = np.asarray(native)
            heights, rec = bc_scene._tile(
                FakeTerrainUtils, cfg, row, col, level, seed, noise, i, back, extra
            )
            top = int(native[80, 80])
            self.assertTrue(np.all(heights[:bc_scene.STAIR_START_ROW] == top))
            np.testing.assert_array_equal(
                heights[bc_scene.STAIR_START_ROW:bc_scene.STAIR_END_ROW],
                native[bc_scene.NATIVE_STAIR_START_ROW:],
            )
            np.testing.assert_array_equal(
                heights[bc_scene.STAIR_END_ROW:],
                np.broadcast_to(
                    native[-1:],
                    (bc_scene.LOWER_LANDING_ROWS, bc_scene.TILE_WIDTH_CELLS),
                ),
            )
            section_col = native[bc_scene.NATIVE_STAIR_START_ROW:, 80]
            self.assertEqual(
                rec["stair_section_sha"],
                hashlib.sha256(np.ascontiguousarray(section_col).tobytes()).hexdigest(),
            )
            native_drops = np.flatnonzero(np.diff(native[:, 80]) < 0) * bc_scene.HS
            expected_riser = (
                row * bc_scene.ROW_STEP_M
                + bc_scene.STAIR_START_ROW * bc_scene.HS
                + (native_drops - bc_scene.NATIVE_STAIR_START_ROW * bc_scene.HS)
            )
            np.testing.assert_allclose(rec["riser_x"], expected_riser.round(5), atol=1e-6)
        self.assertEqual(bc_scene.STAIR_START_ROW, 140)
        self.assertEqual(bc_scene.STAIR_END_ROW, 220)
        self.assertEqual(bc_scene.LOWER_LANDING_ROWS, 100)
        self.assertAlmostEqual(bc_scene.STAIR_SHIFT_M, 5.0)

    def test_train_and_holdout_8_24_lanes_top_and_tile_bounds(self):
        for n in (8, 24):
            for seed, split in ((82500000, "train"), (82600000, "val")):
                for scenario in ("straight", "turn"):
                    _, terrain = self._install(n, seed, scenario)
                    specs = terrain.r7_specs
                    self.assertEqual(len(specs), n)
                    self.assertEqual(len({s["seed"] for s in specs}), n)
                    self.assertEqual(len({s["stair_section_sha"] for s in specs}), n)
                    self.assertEqual([s["seed"] for s in specs], [seed + 1 + i for i in range(n)])
                    self.assertEqual([s["noise_seed"] for s in specs], [seed + 11 + i for i in range(n)])
                    signs = (
                        bc_scene.yaw_signs("turn", n, split)
                        if scenario == "turn"
                        else np.ones(n, dtype=np.float32)
                    )
                    if scenario == "turn" and split == "val":
                        np.testing.assert_array_equal(signs, np.ones(n, dtype=np.float32))
                    if scenario == "turn" and split == "train":
                        for level in (2, 4, 6, 8):
                            idx = [s["index"] for s in specs if s["level"] == level]
                            self.assertTrue(any(signs[i] > 0 for i in idx))
                            self.assertTrue(any(signs[i] < 0 for i in idx))
                    req = bc_scene.requests(scenario)
                    nominal_distance = float(req[:, 0].sum() * 0.02)
                    if scenario == "turn":
                        delta, azimuth = bc_scene.approach_pose(req)
                    for s in specs:
                        i = s["index"]
                        row_start = s["row"] * bc_scene.ROW_STEP_M
                        tile_end = row_start + bc_scene.TILE_LENGTH_M
                        if scenario == "straight":
                            start_x = s["spawn"][0]
                            start_y = s["spawn"][1]
                        else:
                            start_x = s["riser_x"][0] + delta[0] - s["turn_extra_m"]
                            start_y = s["spawn"][1] + delta[1] * float(signs[i])
                            self.assertLessEqual(abs(start_y - s["spawn"][1]), 1.0)
                            self.assertGreater(start_y, s["col"] * bc_scene.COL_STEP_M)
                            self.assertLess(start_y, s["col"] * bc_scene.COL_STEP_M + bc_scene.TILE_WIDTH_M)
                        self.assertGreaterEqual(start_x, row_start)
                        self.assertLess(start_x, s["riser_x"][0])
                        end_x = start_x + nominal_distance
                        self.assertGreater(end_x, s["riser_x"][-1])
                        self.assertLess(end_x, tile_end)
                        row_px = int((start_x - row_start) / bc_scene.HS)
                        col_px = int((start_y - s["col"] * bc_scene.COL_STEP_M) / bc_scene.HS)
                        self.assertLess(row_px, bc_scene.STAIR_START_ROW)
                        self.assertEqual(
                            terrain.tiles[(s["row"], s["col"])].height_field_raw[row_px, col_px],
                            int(round(s["top_m"] / bc_scene.VS)),
                        )

    @unittest.skipUnless(R7V2_DIR.exists(), "Mac R7-v2 commands not available")
    def test_yaw_signs_training_turn_mirrors_platform_and_val_unchanged(self):
        for n in (8, 16, 32):
            signs = bc_scene.yaw_signs("turn", n, "train")
            self.assertEqual(signs.shape, (n,))
            self.assertEqual(signs.dtype, np.float32)
            self.assertTrue(np.all(signs[::2] == np.float32(1.0)))
            self.assertTrue(np.all(signs[1::2] == np.float32(-1.0)))
            np.testing.assert_array_equal(bc_scene.yaw_signs("turn", n, "val"), np.ones(n, np.float32))
            np.testing.assert_array_equal(bc_scene.yaw_signs("straight", n, "train"), np.ones(n, np.float32))
        self.assertEqual(bc_scene.yaw_signs("turn", 5, "train").tolist(), [1.0, -1.0, 1.0, -1.0, 1.0])

        n = 8
        _, terrain = self._install(n, 72800005, "turn")
        sim = types.SimpleNamespace(
            robot_root_states=np.zeros((n, 13), dtype=np.float32),
            calls=[],
            set_actor_root_state_tensor_robots=lambda: sim.calls.append("set"),
            refresh_sim_tensors=lambda: sim.calls.append("refresh"),
        )
        before_req = bc_scene.requests("turn").copy()
        stop = bc_scene.load_stop(R7V2_DIR / "commands.npz", R7V2_DIR / "commands.json")
        self.assertEqual(
            hashlib.sha256(np.ascontiguousarray(stop).tobytes()).hexdigest(), OLD_STOP_SHA
        )
        delta, azimuth = bc_scene.approach_pose(before_req)
        self.assertLess(float(delta[1]), 0.0)

        bc_scene.place(sim, terrain, "turn", split="val")
        val_xy = sim.robot_root_states[:, :2].copy()
        val_yaw_q = sim.robot_root_states[:, 3:7].copy()
        bc_scene.place(sim, terrain, "turn", split="train")
        train_xy = sim.robot_root_states[:, :2].copy()
        train_yaw_q = sim.robot_root_states[:, 3:7].copy()
        signs = bc_scene.yaw_signs("turn", n, "train").astype(np.float64)
        riser = np.array([s["riser_x"][0] for s in terrain.r7_specs], dtype=np.float64)
        spawn_y = np.array([s["spawn"][1] for s in terrain.r7_specs], dtype=np.float64)
        extra = np.array([s["turn_extra_m"] for s in terrain.r7_specs], dtype=np.float64)
        expected_x = riser + delta[0] - extra
        np.testing.assert_allclose(val_xy[:, 0], expected_x, atol=1e-5)
        np.testing.assert_allclose(val_xy[:, 1], spawn_y + delta[1], atol=1e-5)
        np.testing.assert_allclose(train_xy[:, 0], expected_x, atol=1e-5)
        np.testing.assert_allclose(train_xy[:, 1], spawn_y + delta[1] * signs, atol=1e-5)
        # Mirrored and unmirrored starts both remain on the upper platform.
        for s in terrain.r7_specs:
            y = float(spawn_y[s["index"]] + delta[1] * signs[s["index"]])
            x = float(expected_x[s["index"]])
            self.assertGreaterEqual(x, s["row"] * 18.0)
            self.assertLess(x, s["riser_x"][0])
            self.assertLessEqual(abs(y - s["spawn"][1]), 1.0)
            self.assertGreater(y, s["col"] * 10.0)
            self.assertLess(y, s["col"] * 10.0 + 8.0)
            row_px = int((x - s["row"] * 18.0) / 0.05)
            col_px = int((y - s["col"] * 10.0) / 0.05)
            self.assertEqual(
                terrain.tiles[(s["row"], s["col"])].height_field_raw[row_px, col_px],
                int(round(s["top_m"] / 0.005)),
            )
        # Every level has both directions in training-turn placement.
        for level in (2, 4, 6, 8):
            idx = [s["index"] for s in terrain.r7_specs if s["level"] == level]
            self.assertTrue(any(signs[i] > 0 for i in idx))
            self.assertTrue(any(signs[i] < 0 for i in idx))
        expected_yaw = azimuth * signs
        np.testing.assert_allclose(train_yaw_q[:, 0], 0.0, atol=1e-6)
        np.testing.assert_allclose(train_yaw_q[:, 1], 0.0, atol=1e-6)
        np.testing.assert_allclose(train_yaw_q[:, 2], np.sin(expected_yaw / 2.0), atol=1e-6)
        np.testing.assert_allclose(train_yaw_q[:, 3], np.cos(expected_yaw / 2.0), atol=1e-6)
        np.testing.assert_allclose(val_yaw_q[:, 2], np.sin(azimuth / 2.0), atol=1e-6)
        # Request template and its original stop SHA are untouched.
        np.testing.assert_array_equal(bc_scene.requests("turn"), before_req)
        self.assertEqual(bc_scene.OLD_STOP_SHA256, OLD_STOP_SHA)

        # Straight placement remains unmirrored even in train split.
        bc_scene.place(sim, terrain, "straight", split="train")
        np.testing.assert_allclose(sim.robot_root_states[:, 1], spawn_y, atol=1e-5)
        np.testing.assert_allclose(sim.robot_root_states[:, 3:7], np.tile(
            np.array([0.0, 0.0, 0.0, 1.0], dtype=np.float32), (n, 1)
        ))

    def test_install_does_not_touch_pointmap_sparse(self):
        self.assertFalse(hasattr(bc_scene, "trim_cache"))
        self.assertFalse(hasattr(bc_scene, "_trimmed_add_depth"))
        sentinel = object()
        saved = sys.modules.get("pointmap_sparse", sentinel)
        sys.modules["pointmap_sparse"] = None
        try:
            result = bc_scene.install(8, 72800006, "straight")
        finally:
            if saved is sentinel:
                sys.modules.pop("pointmap_sparse", None)
            else:
                sys.modules["pointmap_sparse"] = saved
        self.assertEqual(result["n"], 8)
        self.assertTrue(callable(FakeTerrain.curriculum_terrain))


if __name__ == "__main__":
    unittest.main(verbosity=2)
