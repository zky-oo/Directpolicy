#!/usr/bin/env python3
"""Minimal local CPU tests for rt_scene.py (no simulator or training)."""
from __future__ import annotations

from collections import Counter
from itertools import combinations
import sys
import types
import unittest
from unittest.mock import patch

import numpy as np

import bc_native
import bc_scene
import rt_collect
import rt_physics
import rt_scene


def _old_stop_fixture():
    req = np.zeros((bc_scene.TURN_TICKS, 3), dtype=np.float32)
    req[100:173, 2] = -0.30
    req[173:301, 0] = 0.55
    req[301:382, 2] = -0.30
    req[382:419, 0] = 0.55
    return req


class FakeSim:
    def __init__(self, n):
        self.robot_root_states = np.zeros((n, 13), dtype=np.float32)
        self.set_calls = 0
        self.refresh_calls = 0

    def set_actor_root_state_tensor_robots(self):
        self.set_calls += 1

    def refresh_sim_tensors(self):
        self.refresh_calls += 1


def _specs(n=8):
    # R8-v2: riser shifted +3 m from the old 7.95 m local first riser.
    return [
        dict(
            riser_x=[10.95],
            spawn=[0.0, 4.0 + 10.0 * (i % 8), 0.1],
            straight_back_m=float(1.6 + 1.1 * i / (n - 1)),
            turn_extra_m=float(0.05 + 0.40 * i / (n - 1)),
        )
        for i in range(n)
    ]


def _zero_runs(mask):
    changes = np.diff(np.r_[False, mask, False].astype(np.int8))
    starts = np.flatnonzero(changes == 1)
    ends = np.flatnonzero(changes == -1)
    return starts, ends, ends - starts


class RTSceneTests(unittest.TestCase):
    def test_job_table_counts_seeds_delays_and_nominal(self):
        jobs = rt_scene.jobs()
        self.assertEqual(len(jobs), 46)
        keys = {"seed", "scenario", "split", "n", "variant", "delay_substeps", "dr"}
        for job in jobs:
            self.assertEqual(set(job), keys)
            self.assertIsInstance(job["dr"], bool)
            self.assertEqual(job["seed"] % 1000, 0)
            self.assertEqual(job["seed"] // 100000, 827 if job["split"] == "train" else 828)
            self.assertEqual(rt_collect.select_job(job["seed"]), job)
        self.assertEqual(len({j["seed"] for j in jobs}), len(jobs))
        train = [j for j in jobs if j["split"] == "train"]
        val = [j for j in jobs if j["split"] == "val"]
        self.assertEqual((len(train), len(val)), (38, 8))
        self.assertEqual(sum(j["n"] for j in train), 720)
        self.assertEqual(sum(j["n"] for j in val), 88)
        self.assertEqual(Counter(j["delay_substeps"] for j in train), {4: 9, 5: 10, 6: 19})
        self.assertEqual(rt_scene.ACTUAL_DELAY_TICKS, {4: 10, 5: 13, 6: 15})
        self.assertEqual(rt_scene.ACTUAL_DELAY_MS, {4: 20.0, 5: 26.0, 6: 30.0})

        # Trajectories at actual 20, 26 and 30 ms respectively.
        delays = {
            "straight": (32, 0, 32), "turn": (0, 32, 32), "flat": (32, 32, 48),
            "stairs_up": (16, 32, 48), "gap": (16, 32, 48), "slopes": (16, 32, 48),
            "low_platforms": (32, 16, 48), "stepping_stones_columns": (32, 16, 48),
        }
        for i, (scenario, expected) in enumerate(delays.items()):
            tc = [j for j in train if j["scenario"] == scenario]
            vc = [j for j in val if j["scenario"] == scenario]
            self.assertEqual(vc, [dict(seed=82810000 + 1000 * i, scenario=scenario,
                                       split="val", n=16 if i < 3 else 8, variant="normal",
                                       delay_substeps=6, dr=False)])
            self.assertEqual(tuple(sum(j["n"] for j in tc if j["delay_substeps"] == d)
                                   for d in (4, 5, 6)), expected)
            self.assertEqual([(j["variant"], j["delay_substeps"]) for j in tc if not j["dr"]],
                             [("normal", 6)])
            if scenario in bc_native.NONFLAT_SCENARIOS:
                self.assertEqual(len(tc), 6)
                self.assertTrue(all(j["n"] == 16 and j["variant"] == "normal" for j in tc))

    def test_stable_collection_seeds_and_variants(self):
        expected = {
            82710000: ("straight", "normal", 6, False, 32),
            82711000: ("straight", "long", 4, True, 32),
            82714000: ("turn", "normal", 6, False, 32),
            82715000: ("turn", "normal", 5, True, 32),
            82718000: ("flat", "normal", 6, True, 32),
            82719000: ("flat", "long", 5, True, 32),
            82720000: ("flat", "cycle", 4, True, 32),
            82731000: ("flat", "normal", 6, False, 16),
        }
        jobs = rt_scene.jobs()
        self.assertEqual({
            j["seed"]: (j["scenario"], j["variant"], j["delay_substeps"], j["dr"], j["n"])
            for j in jobs if j["split"] == "train" and j["scenario"] in ("straight", "turn", "flat")
        }, expected)
        with patch.object(rt_scene, "SCENARIOS", rt_scene.SCENARIOS[::-1]):
            self.assertCountEqual(rt_scene.jobs(), jobs)

    def test_physics_for_all_planned_batches(self):
        for job in rt_scene.jobs():
            n, dr = job["n"], job["dr"]
            sim = FakeSim(n)
            sim.dof_pos = np.zeros((n, 29), np.float32)
            sim.set_dof_state_tensor_robots = lambda: None
            term = types.SimpleNamespace(_kp_scale=np.ones_like(sim.dof_pos),
                                         _kd_scale=np.ones_like(sim.dof_pos))
            initial = rt_physics.apply_initial(job, sim, term)
            mask = np.array([initial[str(i)]["perturbed"] for i in range(n)])
            self.assertEqual(mask.sum(), n // 2 if dr else 0)
            self.assertEqual(rt_physics.parameters(job) != rt_physics.NOMINAL, dr)
            for values in (sim.dof_pos, term._kp_scale - 1, term._kd_scale - 1):
                np.testing.assert_array_equal(np.any(values != 0, axis=1), mask)
            push = rt_physics.push(job, sim, 35, np.ones(n, dtype=bool))
            pushed = np.any(push != 0, axis=1)
            counts = {"straight": 5, "turn": 5, "flat": 1}
            self.assertEqual(pushed.sum(), counts.get(job["scenario"], 0) if dr else 0)
            self.assertFalse(np.any(pushed & ~mask))

    def test_requests_shapes_and_raw_invariants(self):
        with patch.object(bc_scene, "_old_stop_requests", side_effect=_old_stop_fixture):
            base_turn = np.asarray(bc_scene.requests("turn"), dtype=np.float32)
            base_straight = np.asarray(bc_scene.requests("straight"), dtype=np.float32)
            flat_train_reqs = []
            total_zero = 0
            total_ticks = 0
            for job in rt_scene.jobs():
                req = rt_scene.requests(job)
                self.assertEqual(req.dtype, np.float32)
                self.assertEqual(req.ndim, 2)
                self.assertEqual(req.shape[1], 3)
                self.assertTrue(np.isfinite(req).all())
                self.assertTrue((req[:, 0] >= 0.0).all())
                self.assertTrue((req[:, 0] <= rt_scene.FULL_STICK_MPS + 1e-6).all())
                self.assertTrue((req[:, 1] == 0.0).all())
                self.assertTrue((np.abs(req[:, 2]) <= 0.30 + 1e-5).all())

                if job["scenario"] == "straight":
                    self.assertTrue((req[:30] == 0.0).all())
                    self.assertTrue(np.allclose(req[30:, 0], 0.55))
                    self.assertTrue((req[:, 2] == 0.0).all())
                    if job["variant"] == "normal":
                        self.assertEqual(req.shape, base_straight.shape)
                        self.assertTrue(np.array_equal(req, base_straight))
                    else:
                        self.assertEqual(req.shape[0],
                                         base_straight.shape[0] + rt_scene.STRAIGHT_LONG_EXTRA_TICKS)
                        self.assertTrue(np.array_equal(req[:base_straight.shape[0]], base_straight))
                        self.assertTrue(np.allclose(req[base_straight.shape[0]:], [0.55, 0.0, 0.0]))
                elif job["scenario"] == "turn":
                    self.assertEqual(req.shape[0], base_turn.shape[0] + rt_scene.TURN_EXTRA_TICKS)
                    self.assertTrue(np.array_equal(req[:base_turn.shape[0]], base_turn))
                    self.assertTrue(np.allclose(req[base_turn.shape[0]:], base_turn[-1]))
                    self.assertTrue(np.allclose(req[base_turn.shape[0]:, 0], 0.55))
                elif job["scenario"] == "flat":
                    if job["split"] == "val":
                        self.assertEqual(job["variant"], "normal")
                        self.assertTrue(np.array_equal(req, base_turn))
                    else:
                        flat_train_reqs.append(req)
                        first_nz = int(np.flatnonzero(req[:, 0] > 0.0)[0])
                        expected_lead = {"normal": 40, "long": 45, "cycle": 50}[job["variant"]]
                        self.assertEqual(first_nz, expected_lead)
                        self.assertTrue((req[:first_nz] == 0.0).all())
                        self.assertTrue((req[:10] == 0.0).all())
                        zero = req[first_nz:, 0] == 0.0
                        starts, ends, runs = _zero_runs(zero)
                        self.assertIn(len(runs), (2, 3))
                        self.assertTrue(((runs >= 40) & (runs <= 120)).all(), runs)
                        self.assertTrue((starts > 0).all())
                        self.assertTrue((ends < len(req) - first_nz).all())
                        # numerator excludes leading zeros; denominator is full length
                        zero_after_go = int(zero.sum())
                        ratio = float(zero_after_go) / float(len(req))
                        self.assertGreaterEqual(ratio, 0.30)
                        self.assertLessEqual(ratio, 0.35)
                        total_zero += zero_after_go * int(job["n"])
                        total_ticks += len(req) * int(job["n"])
                        # direct 0.55 -> 0 brake and .30-.55 transitions
                        self.assertTrue(np.any((req[:-1, 0] == 0.55) & (req[1:, 0] == 0.0)))
                        vals = np.unique(req[:, 0])
                        self.assertTrue(np.any(np.isclose(vals, 0.30)))
                        self.assertTrue(np.any(np.isclose(vals, 0.55)))
                        # both manual turn directions, at max .30 rad/s
                        self.assertTrue(np.any(np.isclose(req[:, 2], -0.30)))
                        self.assertTrue(np.any(np.isclose(req[:, 2], 0.30)))
                elif job["scenario"] in bc_native.NONFLAT_SCENARIOS:
                    self.assertTrue(np.array_equal(req, bc_native.requests_for(job["scenario"])))
                else:
                    self.fail(f"unexpected scenario {job['scenario']}")
            self.assertEqual(len(flat_train_reqs), 4)
            for a, b in combinations(flat_train_reqs, 2):
                self.assertFalse(np.array_equal(a, b))
            aggregate = total_zero / total_ticks
            self.assertGreaterEqual(aggregate, 0.30)
            self.assertLessEqual(aggregate, 0.35)

    def test_place_straight_long_margin_and_turn_direction(self):
        with patch.object(bc_scene, "_old_stop_requests", side_effect=_old_stop_fixture):
            n = 8
            specs = _specs(n)
            sim = FakeSim(n)
            terrain = types.SimpleNamespace(r7_specs=specs)
            normal = {"seed": 1, "scenario": "straight", "split": "train", "n": n,
                      "variant": "normal", "delay_substeps": 6, "dr": False}
            rec = rt_scene.place(sim, terrain, normal)
            self.assertTrue(np.allclose(sim.robot_root_states[:, 0],
                                        10.95 - np.array([s["straight_back_m"] for s in specs])))
            self.assertTrue(np.allclose(sim.robot_root_states[:, 3:7],
                                        np.array([0, 0, 0, 1], dtype=np.float32)))
            self.assertAlmostEqual(rec["xy"][0][0], 10.95 - 1.6, places=4)
            req_normal = rt_scene.requests(normal)
            normal_travel = float(req_normal[30:, 0].sum(dtype=np.float64) * rt_scene.DT)
            normal_starts = 10.95 - np.array([s["straight_back_m"] for s in specs])
            normal_ends = normal_starts + normal_travel
            self.assertTrue((normal_starts >= 3.0).all())
            self.assertTrue((normal_ends <= rt_scene.TILE_LENGTH_M - 3.0).all())
            self.assertTrue((normal_ends <= rt_scene.ROW_STEP_M - 3.0).all())

            specs_long = _specs(n)
            sim_long = FakeSim(n)
            terrain_long = types.SimpleNamespace(r7_specs=specs_long)
            long_job = dict(normal, seed=2, variant="long")
            rec_long = rt_scene.place(sim_long, terrain_long, long_job)
            backs = np.asarray([s["straight_back_m"] for s in specs_long])
            self.assertTrue(np.allclose(backs, np.linspace(4.0, 6.0, n)))
            self.assertTrue(np.allclose(sim_long.robot_root_states[:, 0], 10.95 - backs))
            # Metadata sync must not change any actual placement position.
            specs_place_ref = _specs(n)
            for s, back in zip(specs_place_ref, np.linspace(4.0, 6.0, n)):
                s["straight_back_m"] = float(back)
            sim_place_ref = FakeSim(n)
            bc_scene.place(
                sim_place_ref, types.SimpleNamespace(r7_specs=specs_place_ref),
                "straight", split="train")
            self.assertTrue(np.array_equal(
                sim_long.robot_root_states, sim_place_ref.robot_root_states))
            for i, (spec, back, xy) in enumerate(zip(specs_long, backs, rec_long["xy"])):
                self.assertEqual(spec["straight_back_m"], float(back))
                self.assertEqual(spec["range_m"], float(back))
                self.assertAlmostEqual(spec["spawn"][0], float(xy[0]), places=6)
                self.assertAlmostEqual(
                    spec["spawn"][0], float(sim_long.robot_root_states[i, 0]), places=5)
            req_long = rt_scene.requests(long_job)
            travel = float(req_long[30:, 0].sum(dtype=np.float64) * rt_scene.DT)
            starts = 10.95 - backs
            ends = starts + travel
            self.assertTrue((starts >= 3.0).all())
            self.assertTrue((ends <= rt_scene.TILE_LENGTH_M - 3.0).all())
            self.assertTrue((ends <= rt_scene.ROW_STEP_M - 3.0).all())
            self.assertEqual(len(rec_long["straight_back_m"]), n)

            specs_t = _specs(n)
            specs_ref = _specs(n)
            sim_t, sim_ref = FakeSim(n), FakeSim(n)
            terr_t = types.SimpleNamespace(r7_specs=specs_t)
            terr_ref = types.SimpleNamespace(r7_specs=specs_ref)
            turn_job = {"seed": 3, "scenario": "turn", "split": "train", "n": n,
                        "variant": "normal", "delay_substeps": 6, "dr": False}
            rec_t = rt_scene.place(sim_t, terr_t, turn_job)
            rec_ref = bc_scene.place(sim_ref, terr_ref, "turn", split="train")
            self.assertTrue(np.allclose(sim_t.robot_root_states, sim_ref.robot_root_states))
            self.assertEqual(rec_t, rec_ref)
            q = sim_t.robot_root_states[:, 3:7]
            yaw = 2.0 * np.arctan2(q[:, 2], q[:, 3])
            self.assertAlmostEqual(float(yaw[0]), -float(yaw[1]), places=5)

            specs_v, specs_vref = _specs(n), _specs(n)
            sim_v, sim_vref = FakeSim(n), FakeSim(n)
            terr_v = types.SimpleNamespace(r7_specs=specs_v)
            terr_vref = types.SimpleNamespace(r7_specs=specs_vref)
            val_job = dict(turn_job, split="val", seed=5)
            rt_scene.place(sim_v, terr_v, val_job)
            bc_scene.place(sim_vref, terr_vref, "turn", split="val")
            self.assertTrue(np.allclose(sim_v.robot_root_states, sim_vref.robot_root_states))
            qv = sim_v.robot_root_states[:, 3:7]
            yaw_v = 2.0 * np.arctan2(qv[:, 2], qv[:, 3])
            self.assertTrue(np.allclose(yaw_v, yaw_v[0]))

    def test_extended_terrain_install_and_padding(self):
        self.assertEqual(rt_scene.TILE_LENGTH_M, 22.0)
        self.assertEqual(rt_scene.ROW_STEP_M, 24.0)
        self.assertEqual(rt_scene.STAIR_START_M, 10.0)
        self.assertEqual(rt_scene.STAIR_END_M, 14.0)
        self.assertEqual(rt_scene.LOWER_LANDING_M, 8.0)
        self.assertEqual(rt_scene.STAIR_END_ROW,
                         bc_scene.STAIR_END_ROW + rt_scene.TOP_PAD_ROWS)
        self.assertEqual(rt_scene.TOP_PAD_ROWS, rt_scene.BOTTOM_PAD_ROWS)
        self.assertEqual(bc_scene.TILE_LENGTH_M, 16.0)
        self.assertEqual(bc_scene.ROW_STEP_M, 18.0)
        # Non-stairs scenarios are rejected before Holosoma is touched.
        with self.assertRaises(ValueError):
            rt_scene.install(8, 123, "flat")

        old_tiles = {}

        def fake_old_tile(tu, cfg, row, col, level, terrain_seed, noise_seed,
                          index, straight_back, turn_extra):
            h = np.full((320, 160), 100, dtype=np.int16)
            start = 15 + int(terrain_seed) % 5
            width = 8 + (int(terrain_seed) // 5) % 4
            for k in range(4):
                a = start + k * width
                b = min(a + width, 80)
                h[140 + a:140 + b, :] = 100 - 10 * (k + 1)
            h[140 + start + 4 * width:220, :] = 60
            h[220:, :] = 0
            old_tiles[int(index)] = h
            center = h[:, 80]
            stair = center[140:220]
            rec = dict(
                index=int(index), row=int(row), col=int(col), level=int(level),
                seed=int(terrain_seed), noise_seed=int(noise_seed),
                requested_step_width_m=0.25,
                spawn=[0.0, 0.0, 0.5], riser_x=[7.0],
                drops_m=[0.05], top_m=0.5, range_m=float(straight_back),
                straight_back_m=float(straight_back),
                turn_extra_m=float(turn_extra),
                native_sha=bc_scene._digest(h),
                extended_sha=bc_scene._digest(h),
                centerline_sha=bc_scene._digest(center),
                stair_section_sha=bc_scene._digest(stair),
                descent_sha=bc_scene._digest(stair),
            )
            return h, rec

        class FakeTerrain:
            curriculum_terrain = None

            def __init__(self):
                self._cfg = types.SimpleNamespace()
                self._env_origins = np.zeros((1, 8, 3), dtype=np.float64)
                self._terrain_type_grid = np.zeros((1, 8), dtype=np.int64)
                self.r7_specs = []
                self.added = []

            def add_terrain_to_map(self, tile, row, col):
                self.added.append((int(row), int(col), np.asarray(tile.height_field_raw).shape))

        fake_mod = types.ModuleType("holosoma.simulator.shared.terrain")
        fake_mod.Terrain = FakeTerrain
        fake_mod.terrain_utils = object()
        modules = {
            "holosoma": types.ModuleType("holosoma"),
            "holosoma.simulator": types.ModuleType("holosoma.simulator"),
            "holosoma.simulator.shared": types.ModuleType("holosoma.simulator.shared"),
            "holosoma.simulator.shared.terrain": fake_mod,
        }
        with patch.dict(sys.modules, modules), \
                patch.object(bc_scene, "_tile", side_effect=fake_old_tile):
            info = rt_scene.install(8, 123, "straight")
            self.assertEqual(info["tile_length_m"], 22.0)
            self.assertEqual(info["row_step_m"], 24.0)
            inst = FakeTerrain()
            FakeTerrain.curriculum_terrain(inst)
            self.assertEqual(len(inst.r7_specs), 8)
            self.assertEqual(inst.added, [(0, c, (440, 160)) for c in range(8)])
            for rec in inst.r7_specs:
                old = old_tiles[rec["index"]]
                new_h = rec  # geometry checks use fields below
                self.assertEqual(rec["tile_length_m"], 22.0)
                self.assertEqual(rec["row_step_m"], 24.0)
                self.assertEqual(rec["stair_start_m"], 10.0)
                self.assertEqual(rec["stair_end_m"], 14.0)
                self.assertEqual(rec["lower_landing_m"], 8.0)
                self.assertTrue(rec["stair_section_preserved"])
                # Shifted first riser is old first riser + 3 m (row 0 origin).
                old_first = np.flatnonzero(np.diff(old[:, 80]) < 0)[0] * bc_scene.HS
                self.assertAlmostEqual(rec["riser_x"][0], old_first + 3.0, places=5)
                self.assertAlmostEqual(
                    rec["spawn"][0],
                    rec["riser_x"][0] - rec["straight_back_m"], places=5)
                self.assertAlmostEqual(
                    inst._env_origins[0, rec["col"]][0], rec["spawn"][0], places=6)

        # The installed tile's exact 3 m pads were checked via height fields:
        # repeat one _tile_v2 call to inspect full arrays.
        fake = types.ModuleType("holosoma.simulator.shared.terrain")
        fake.terrain_utils = object()
        with patch.object(bc_scene, "_tile", side_effect=fake_old_tile):
            heights, rec = rt_scene._tile_v2(
                fake.terrain_utils, types.SimpleNamespace(), 0, 0, 2, 123,
                133, 0, 2.0, 0.05)
            old = old_tiles[0]
            self.assertTrue(np.array_equal(heights[:60], np.full((60, 160), 100, dtype=np.int16)))
            self.assertTrue(np.array_equal(heights[60:380], old))
            self.assertTrue(np.array_equal(heights[380:], np.zeros((60, 160), dtype=np.int16)))
            self.assertTrue(np.array_equal(heights[200:280], old[140:220]))
            self.assertEqual(rec["tile_length_cells"], 440)
            self.assertEqual(rec["upper_platform_m"], 10.0)

    def test_place_native_untouched(self):
        n = 8
        specs = _specs(n)
        sim = FakeSim(n)
        sim.robot_root_states[:] = 1.0
        before = sim.robot_root_states.copy()
        terrain = types.SimpleNamespace(r7_specs=specs)
        job = {"seed": 4, "scenario": "flat", "split": "train", "n": n,
               "variant": "normal", "delay_substeps": 6, "dr": True}
        rec = rt_scene.place(sim, terrain, job)
        self.assertTrue(np.array_equal(sim.robot_root_states, before))
        self.assertEqual(rec, {"terrain": "flat", "motion": "turn", "native_placement": True})


if __name__ == "__main__":
    unittest.main(verbosity=2)
