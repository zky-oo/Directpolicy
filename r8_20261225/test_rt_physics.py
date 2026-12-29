"""CPU unit tests for rt_physics."""
from __future__ import annotations

import json
import unittest

import numpy as np

import rt_physics as rp


def make_job(**overrides):
    job = dict(
        seed=82711000,
        scenario="straight",
        split="train",
        n=32,
        variant="normal",
        delay_substeps=6,
        dr=True,
    )
    job.update(overrides)
    return job


class FakeSim:
    def __init__(self, n, seed=0):
        rng = np.random.default_rng(seed)
        self.robot_root_states = np.zeros((n, 13), dtype=np.float32)
        self.robot_root_states[:, 7:10] = rng.normal(scale=0.1, size=(n, 3)).astype(np.float32)
        self.dof_pos = rng.normal(scale=0.2, size=(n, 29)).astype(np.float32)
        self.dof_vel = np.zeros((n, 29), dtype=np.float32)
        self.set_actor_calls = 0
        self.set_dof_calls = 0
        self.refresh_calls = 0

    def set_actor_root_state_tensor_robots(self, *args):
        self.set_actor_calls += 1

    def set_dof_state_tensor_robots(self, *args):
        self.set_dof_calls += 1

    def refresh_sim_tensors(self, *args):
        self.refresh_calls += 1


class FakeScaleTensor:
    """Minimal subset of torch.Tensor used by the [1, 29] expansion path."""

    def __init__(self, array):
        self.arr = np.array(array, dtype=np.float32, copy=True)
        self.shape = self.arr.shape
        self.dtype = self.arr.dtype

    def expand(self, n, last):
        return FakeScaleTensor(np.broadcast_to(self.arr, (n, self.arr.shape[-1])))

    def clone(self):
        return FakeScaleTensor(self.arr)

    def __setitem__(self, key, value):
        self.arr[...] = np.asarray(value, dtype=self.arr.dtype)

    def __getitem__(self, item):
        return self.arr[item]


class FakeTerm:
    def __init__(self, n, singleton=False):
        if singleton:
            self._kp_scale = FakeScaleTensor(np.ones((1, 29), dtype=np.float32))
            self._kd_scale = FakeScaleTensor(np.ones((1, 29), dtype=np.float32))
        else:
            self._kp_scale = np.ones((n, 29), dtype=np.float32)
            self._kd_scale = np.ones((n, 29), dtype=np.float32)
        self.p_gains = np.linspace(40.0, 200.0, 29, dtype=np.float32)
        self.d_gains = np.linspace(1.0, 5.0, 29, dtype=np.float32)


def push_lanes(job, sim_seed=7, live=None):
    n = int(job["n"])
    sim = FakeSim(n, seed=sim_seed)
    if live is None:
        live = np.ones(n, dtype=bool)
    live = np.asarray(live, dtype=bool)
    seen = {}
    for step in range(0, 61):
        before = sim.robot_root_states.copy()
        out = rp.push(job, sim, step, live)
        if step != rp.PUSH_TICK:
            if np.any(out != 0.0):
                raise AssertionError("push outside k=35: %r" % (step,))
            if not np.array_equal(sim.robot_root_states, before):
                raise AssertionError("state changed outside k=35")
            continue
        active = np.flatnonzero(np.any(out != 0.0, axis=1))
        if len(active):
            np.testing.assert_allclose(
                sim.robot_root_states[:, 7:9] - before[:, 7:9], out, rtol=0, atol=1e-7
            )
            np.testing.assert_array_equal(sim.robot_root_states[:, 9:], before[:, 9:])
        seen = dict(zip(active.tolist(), out[active]))
    return seen, sim


class TestRTPhysics(unittest.TestCase):
    def test_parameters_nominal_and_val(self):
        for job in (
            make_job(dr=False),
            make_job(split="val", dr=True),
            make_job(split="val", dr=False),
        ):
            p = rp.parameters(job)
            self.assertEqual(p, rp.NOMINAL)
            self.assertEqual(json.loads(json.dumps(p)), p)

    def test_parameters_dr_ranges_and_determinism(self):
        job = make_job(seed=82712000)
        original = dict(job)
        p = rp.parameters(job)
        self.assertEqual(job, original)
        self.assertEqual(set(p), set(rp.NOMINAL))
        self.assertTrue(0.92 <= p["static"] <= 1.12)
        self.assertTrue(0.85 <= p["dynamic"] <= 0.95)
        self.assertLessEqual(p["dynamic"], p["static"])
        self.assertTrue(0.92 <= p["foot_mu_left"] <= 1.12)
        self.assertTrue(0.92 <= p["foot_mu_right"] <= 1.12)
        self.assertEqual(p, rp.parameters(job))
        self.assertEqual(json.loads(json.dumps(p)), p)
        self.assertNotEqual(p, rp.parameters(make_job(seed=82712001)))
        for seed in range(82712002, 82712102):
            other = rp.parameters(make_job(seed=seed))
            self.assertTrue(0.92 <= other["static"] <= 1.12)
            self.assertTrue(0.85 <= other["dynamic"] <= 0.95)
            self.assertLessEqual(other["dynamic"], other["static"])
            self.assertTrue(0.92 <= other["foot_mu_left"] <= 1.12)
            self.assertTrue(0.92 <= other["foot_mu_right"] <= 1.12)

    def test_delay_timing_real_2ms_queue(self):
        got = {d: rp.delay_timing(make_job(delay_substeps=d)) for d in (4, 5, 6)}
        self.assertEqual([got[d]["delay_ticks"] for d in (4, 5, 6)], [10, 13, 15])
        self.assertEqual([got[d]["actual_ms"] for d in (4, 5, 6)], [20, 26, 30])
        self.assertEqual([got[d]["requested_ms"] for d in (4, 5, 6)], [20, 25, 30])
        self.assertEqual(got[5]["actual_ms"], 26)  # 25 ms is not on the 2 ms grid
        self.assertNotEqual(got[5]["actual_ms"], got[5]["requested_ms"])
        with self.assertRaises(ValueError):
            rp.delay_timing(make_job(delay_substeps=3))

    def test_apply_initial_nominal_records_all_lanes(self):
        job = make_job(dr=False, n=8)
        sim, term = FakeSim(8), FakeTerm(8)
        q0 = sim.dof_pos.copy()
        p0, d0 = term.p_gains.copy(), term.d_gains.copy()
        rec = rp.apply_initial(job, sim, term)
        self.assertEqual(len(rec), 8)
        self.assertEqual(json.loads(json.dumps(rec)), rec)
        for i in range(8):
            row = rec[str(i)]
            self.assertEqual(row["lane"], i)
            self.assertFalse(row["perturbed"])
            self.assertEqual(row["joint_delta_rad"], [0.0] * 29)
            self.assertEqual(row["kp_scale"], [1.0] * 29)
            self.assertEqual(row["kd_scale"], [1.0] * 29)
        np.testing.assert_array_equal(sim.dof_pos, q0)
        np.testing.assert_array_equal(term._kp_scale, 1.0)
        np.testing.assert_array_equal(term._kd_scale, 1.0)
        np.testing.assert_array_equal(term.p_gains, p0)
        np.testing.assert_array_equal(term.d_gains, d0)
        self.assertEqual((sim.set_dof_calls, sim.refresh_calls), (1, 1))

    def test_apply_initial_dr_half_lanes_legs_and_actual_records(self):
        job = make_job(seed=82712000, dr=True, n=32)
        sim, term = FakeSim(32, seed=5), FakeTerm(32)
        q0 = sim.dof_pos.copy()
        p0, d0 = term.p_gains.copy(), term.d_gains.copy()
        rec = rp.apply_initial(job, sim, term)
        self.assertEqual(len(rec), 32)
        self.assertEqual(json.loads(json.dumps(rec)), rec)
        perturbed = [i for i in range(32) if rec[str(i)]["perturbed"]]
        self.assertEqual(len(perturbed), 16)
        for i in range(32):
            row = rec[str(i)]
            delta = np.asarray(row["joint_delta_rad"], dtype=np.float32)
            kp = np.asarray(row["kp_scale"], dtype=np.float32)
            kd = np.asarray(row["kd_scale"], dtype=np.float32)
            self.assertEqual(delta.shape, (29,))
            self.assertTrue(np.all(delta[12:] == 0.0))
            self.assertTrue(np.all(kp[12:] == 1.0))
            self.assertTrue(np.all(kd[12:] == 1.0))
            if row["perturbed"]:
                self.assertTrue(np.any(delta[:12] != 0.0))
                self.assertTrue(np.all(np.abs(delta[:12]) <= rp.JOINT_PERTURB_RAD))
                self.assertTrue(np.all((kp[:12] >= 0.96) & (kp[:12] <= 1.04)))
                self.assertTrue(np.all((kd[:12] >= 0.96) & (kd[:12] <= 1.04)))
            else:
                self.assertTrue(np.all(delta == 0.0))
                self.assertTrue(np.all(kp == 1.0))
                self.assertTrue(np.all(kd == 1.0))
        np.testing.assert_array_equal(term.p_gains, p0)
        np.testing.assert_array_equal(term.d_gains, d0)
        self.assertEqual((sim.set_dof_calls, sim.refresh_calls), (1, 1))
        for i in range(32):
            np.testing.assert_allclose(
                sim.dof_pos[i] - q0[i], rec[str(i)]["joint_delta_rad"], rtol=0, atol=1e-6
            )
            np.testing.assert_allclose(term._kp_scale[i], rec[str(i)]["kp_scale"], rtol=0, atol=1e-6)
            np.testing.assert_allclose(term._kd_scale[i], rec[str(i)]["kd_scale"], rtol=0, atol=1e-6)
        rec2 = rp.apply_initial(job, FakeSim(32, seed=5), FakeTerm(32))
        self.assertEqual(rec2, rec)

    def test_apply_initial_expands_singleton_scale_tensors(self):
        job = make_job(seed=82712000, dr=True, n=8)
        sim, term = FakeSim(8, seed=5), FakeTerm(8, singleton=True)
        self.assertEqual(term._kp_scale.shape, (1, 29))
        self.assertEqual(term._kd_scale.shape, (1, 29))
        rec = rp.apply_initial(job, sim, term)
        self.assertEqual(term._kp_scale.shape, (8, 29))
        self.assertEqual(term._kd_scale.shape, (8, 29))
        for i in range(8):
            np.testing.assert_allclose(term._kp_scale.arr[i], rec[str(i)]["kp_scale"], rtol=0, atol=1e-6)
            np.testing.assert_allclose(term._kd_scale.arr[i], rec[str(i)]["kd_scale"], rtol=0, atol=1e-6)
        for row in rec.values():
            kp = np.asarray(row["kp_scale"])
            if row["perturbed"]:
                self.assertTrue(np.all((kp[:12] >= 0.96) & (kp[:12] <= 1.04)))
                self.assertTrue(np.all(kp[12:] == 1.0))

    def test_push_nominal_val_and_native_zero(self):
        jobs = [
            make_job(dr=False, scenario="straight"),
            make_job(split="val", dr=True, scenario="flat"),
            make_job(split="train", dr=True, scenario="stairs_up", n=16),
            make_job(split="train", dr=True, scenario="gap", n=16),
            make_job(split="train", dr=True, scenario="slopes", n=16),
            make_job(split="train", dr=True, scenario="low_platforms", n=16),
            make_job(split="train", dr=True, scenario="stepping_stones_columns", n=16),
        ]
        for job in jobs:
            n = int(job["n"])
            sim = FakeSim(n, seed=7)
            live = np.ones(n, dtype=bool)
            v0 = sim.robot_root_states.copy()
            for step in range(0, 61):
                out = rp.push(job, sim, step, live)
                self.assertEqual(out.shape, (n, 2))
                self.assertEqual(out.dtype, np.float32)
                self.assertTrue(np.all(out == 0.0))
            np.testing.assert_array_equal(sim.robot_root_states, v0)
            self.assertEqual(sim.set_actor_calls, 0)

    def test_push_stairs_5_of_32_flat_1_of_32_and_sync(self):
        total_stairs = 0
        for seed, dr in ((82710000, False), (82711000, True), (82712000, True), (82713000, True)):
            for scenario in ("straight", "turn"):
                job = make_job(seed=seed, scenario=scenario, dr=dr, n=32)
                seen, sim = push_lanes(job, sim_seed=7)
                want = 5 if dr else 0
                self.assertEqual(len(seen), want)
                total_stairs += len(seen)
                if dr:
                    mask = rp._perturbed_mask(int(seed), "train", 32, True)
                    self.assertTrue(all(bool(mask[lane]) for lane in seen))
                    self.assertEqual(sim.set_actor_calls, 1)
                    for dv in seen.values():
                        mag = float(np.linalg.norm(dv))
                        self.assertTrue(0.30 - 1e-6 <= mag <= 0.50 + 1e-6)
                else:
                    self.assertEqual(sim.set_actor_calls, 0)
        self.assertEqual(total_stairs, 2 * 3 * 5)
        self.assertAlmostEqual(total_stairs / (2 * 4 * 32), 0.1171875, places=12)

        flat_total = 0
        for seed in (82718000, 82719000, 82720000):
            job = make_job(seed=seed, scenario="flat", dr=True, n=32)
            seen, sim = push_lanes(job, sim_seed=7)
            self.assertEqual(len(seen), 1)
            mask = rp._perturbed_mask(int(seed), "train", 32, True)
            self.assertTrue(all(bool(mask[lane]) for lane in seen))
            self.assertEqual(sim.set_actor_calls, 1)
            flat_total += len(seen)
        self.assertEqual(flat_total, 3)
        self.assertAlmostEqual(flat_total / (3 * 32), 0.03125, places=12)

    def test_push_plan_cached_and_deterministic(self):
        job_a = make_job(seed=82713000, scenario="straight", dr=True, n=32)
        job_b = make_job(seed=82713000, scenario="straight", dr=True, n=32)
        p1 = rp._push_plan(int(job_a["seed"]), job_a["scenario"], job_a["split"], int(job_a["n"]), bool(job_a["dr"]))
        p2 = rp._push_plan(int(job_b["seed"]), job_b["scenario"], job_b["split"], int(job_b["n"]), bool(job_b["dr"]))
        self.assertIs(p1, p2)
        self.assertEqual(len(p1), 5)
        seen1, sim1 = push_lanes(job_a, sim_seed=7)
        seen2, sim2 = push_lanes(job_b, sim_seed=7)
        self.assertEqual(seen1.keys(), seen2.keys())
        for lane in seen1:
            np.testing.assert_array_equal(seen1[lane], seen2[lane])
        # Only one random plan per job; per-step calls do not redraw lanes.
        sim = FakeSim(32, seed=7)
        live = np.ones(32, dtype=bool)
        for step in range(0, 61):
            rp.push(job_a, sim, step, live)
        self.assertIs(p1, rp._push_plan(82713000, "straight", "train", 32, True))

    def test_push_live_mask_zeros_dead_lanes_without_replanning(self):
        job = make_job(seed=82713000, scenario="straight", dr=True, n=32)
        args = (int(job["seed"]), job["scenario"], job["split"], int(job["n"]), bool(job["dr"]))
        plan = rp._push_plan(*args)
        lanes = sorted(plan)
        self.assertEqual(len(lanes), 5)
        dead = lanes[0]
        live = np.ones(32, dtype=bool)
        live[dead] = False
        sim = FakeSim(32, seed=7)
        before = sim.robot_root_states.copy()
        out = rp.push(job, sim, rp.PUSH_TICK, live)
        self.assertEqual(out.shape, (32, 2))
        self.assertEqual(out.dtype, np.float32)
        self.assertTrue(np.all(out[dead] == 0.0))
        for lane in lanes:
            if lane == dead:
                continue
            np.testing.assert_array_equal(out[lane], plan[lane][1])
        active = np.flatnonzero(np.any(out != 0.0, axis=1))
        self.assertEqual(set(active.tolist()), set(lanes) - {dead})
        np.testing.assert_allclose(
            sim.robot_root_states[:, 7:9] - before[:, 7:9], out, rtol=0, atol=1e-7
        )
        np.testing.assert_array_equal(sim.robot_root_states[:, 9:], before[:, 9:])
        self.assertEqual(sim.set_actor_calls, 1)
        self.assertIs(plan, rp._push_plan(*args))

        # All planned lanes dead: plan stays fixed, returned delta and state stay zero.
        no_planned = np.ones(32, dtype=bool)
        no_planned[lanes] = False
        sim2 = FakeSim(32, seed=7)
        before2 = sim2.robot_root_states.copy()
        out2 = rp.push(job, sim2, rp.PUSH_TICK, no_planned)
        self.assertTrue(np.all(out2 == 0.0))
        np.testing.assert_array_equal(sim2.robot_root_states, before2)
        self.assertEqual(sim2.set_actor_calls, 0)
        self.assertIs(plan, rp._push_plan(*args))

        # All live reproduces the cached lane ids and magnitudes unchanged.
        sim3 = FakeSim(32, seed=7)
        out3 = rp.push(job, sim3, rp.PUSH_TICK, np.ones(32, dtype=bool))
        for lane in lanes:
            np.testing.assert_array_equal(out3[lane], plan[lane][1])

        for bad in (np.zeros(31, dtype=bool), np.ones((32, 1), dtype=bool)):
            with self.assertRaises(ValueError):
                rp.push(job, FakeSim(32), rp.PUSH_TICK, bad)


if __name__ == "__main__":
    unittest.main()
