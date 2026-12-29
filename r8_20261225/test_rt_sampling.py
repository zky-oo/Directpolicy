import json
import os
import unittest
from unittest.mock import patch

import numpy as np

import bc_scene
import rt_scene
from rt_sampling import (
    ARM_JOINT_ORDER,
    EVENT_PROBS,
    TERRAIN_WEIGHTS,
    VALIDATION_GROUPS,
    Sampler,
    _pool_mixture,
    fit_scales,
)


class FakeRunData:
    def __init__(self, ticks):
        self.ticks = ticks


class FakeData:
    def __init__(self, runs, run_data, splits):
        self._runs = runs
        self._run_data = run_data
        self._splits = splits


TRAIN_SCENARIOS = (
    "straight", "turn", "flat", "stairs_up", "gap", "slopes",
    "low_platforms", "stepping_stones_columns",
)

SHOULDER_ELBOW_REL = (0, 1, 2, 3, 7, 8, 9, 10)
WRIST_REL = (4, 5, 6, 11, 12, 13)


def _turn_source():
    """Use SHA-checked R7 commands when supplied, otherwise reproduce event boundaries."""
    if "R8_TEST_COMMAND_DIR" in os.environ:
        with patch.object(bc_scene, "OLD_COMMAND_DIR", os.environ["R8_TEST_COMMAND_DIR"]):
            return bc_scene._old_stop_requests()
    if any((bc_scene.OLD_COMMAND_DIR / name).exists() for name in
           ("commands.npz", "commands.json", "route_commands.npz", "route_commands.json")):
        return bc_scene._old_stop_requests()
    # The R7 binary is outside the source tree on a clean checkout. rt_scene
    # applies full-stick restart at 460 and appends the tail to this source.
    req = np.zeros((bc_scene.TURN_TICKS, 3), dtype=np.float32)
    req[100:168, 2] = -0.30
    req[130:415, 0] = 0.55
    req[301:378, 2] = -0.30
    req[415:420, 0] = [0.5, 0.4, 0.3, 0.2, 0.1]
    return req


def make_train_data(scenarios=TRAIN_SCENARIOS):
    """Two lanes per actual training job, with BCData's history/horizon bounds."""
    runs, run_data = [], {}
    run_idx, ts, envs = [], [], []
    jobs = [j for j in rt_scene.jobs() if j["split"] == "train" and j["scenario"] in scenarios]
    turn_source = _turn_source()
    for ridx, job in enumerate(jobs):
        scenario = job["scenario"]
        runs.append({"scenario": scenario})
        with patch.object(bc_scene, "_old_stop_requests", return_value=turn_source):
            req = np.repeat(rt_scene.requests(job)[:, None, :], 2, axis=1)
        if scenario in ("turn", "flat"):
            req[:, 1, 2] *= -1
        run_data[ridx] = FakeRunData({"req": req})
        for e in range(2):
            for t in range(9, len(req) - 20):
                run_idx.append(ridx)
                ts.append(t)
                envs.append(e)
    split = {
        "run_idx": np.asarray(run_idx, dtype=np.int64),
        "t": np.asarray(ts, dtype=np.int64),
        "env": np.asarray(envs, dtype=np.int64),
        "n": len(run_idx),
        "pools": {},
    }
    return FakeData(runs, run_data, {"train": split})


def make_validation_data():
    runs, run_data = [], {}
    run_idx, ts, envs = [], [], []
    val_scenarios = ("straight", "turn", "flat", "stairs_up")
    T, N = 520, 2
    for ridx, scenario in enumerate(val_scenarios):
        runs.append({
            "scenario": scenario,
            "terrain_specs": [
                {"riser_x": [10.0, 14.0], "level": 2,
                 "stair_section_sha": "shape-%d-%d" % (ridx, e)}
                for e in range(N)
            ],
        })
        req = np.zeros((T, N, 3), dtype=np.float32)
        req[30:, :, 0] = 0.55
        if scenario == "straight":
            req[30:, :, 2] = 0.01  # tiny heading trim, not a turn
        elif scenario == "turn":
            req[100:200, :, 2] = -0.30  # real turn segment
        root = np.zeros((T, N, 13), dtype=np.float32)
        for e in range(N):
            root[:, e, 0] = 9.0 + (np.arange(T) % 10)
            for t in range(9, 500):
                run_idx.append(ridx)
                ts.append(t)
                envs.append(e)
        run_data[ridx] = FakeRunData({"req": req, "root": root})
    split = {
        "run_idx": np.asarray(run_idx, dtype=np.int64),
        "t": np.asarray(ts, dtype=np.int64),
        "env": np.asarray(envs, dtype=np.int64),
        "n": len(run_idx),
        "pools": {},
    }
    return FakeData(runs, run_data, {"val": split})


class TestFitScales(unittest.TestCase):
    def test_future_state_audit_is_sorted_read_only_and_serializable(self):
        future = [0.5] * 208
        future[43] = 1.0
        future[192:196] = [1.0] * 4
        for i in range(16):
            future[179 - i] = (i + 1) * 0.0001
        future[207] = future[179]  # ties sort by dimension
        norm = {"fields": {"state": {"std": [1.] * 114}, "action": {"std": [1.] * 29},
                           "future_state": {"std": list(future)}}}
        out = json.loads(json.dumps(fit_scales(norm)))
        self.assertEqual(norm["fields"]["future_state"]["std"], future)
        self.assertEqual(out["fields"]["future_state"]["std"], future)
        self.assertEqual(out["std_floor"]["future_state_unit_std_dims"], [43])
        self.assertEqual(out["std_floor"]["future_state_min_stds"],
                         [{"dim": i, "raw_std": future[i]}
                          for i in [179, 207] + list(range(178, 165, -1))])

    def test_gentle_group_floors_recorded_and_untouched_dimensions(self):
        state_std = [0.7] * 114
        state_std[0:12] = [0.002] * 12
        state_std[12:15] = [0.001] * 3
        state_std[15:29] = [0.01] * 14
        state_std[29:44] = [0.003] * 15
        state_std[44:58] = [0.20] * 14
        state_std[44] = 0.60
        state_std[58:61] = [0.004] * 3
        state_std[61:67] = [0.005] * 6
        state_std[67:82] = [0.006] * 15
        state_std[82:96] = [0.02] * 14
        state_std[96:102] = [0.007] * 6
        state_std[102:108] = [0.008] * 6
        state_std[108:114] = [0.01, 0.02, 0.03, 0.04, 0.05, 0.06]
        action_std = [0.7] * 29
        action_std[12:15] = [0.03] * 3
        action_std[15:29] = [0.01] * 14
        command_std = [0.2, 0.2, 1.0]
        future_std = [0.001] * 208
        norm = {
            "format": "r8_bc_normalizer_v1",
            "fit_split": "train",
            "fields": {
                "state": {"mean": [0.0] * 114, "std": list(state_std), "count": 1234},
                "action": {"mean": [0.0] * 29, "std": list(action_std), "count": 1234},
                "command": {"mean": [0.0] * 3, "std": list(command_std), "count": 5},
                "future_state": {"mean": [1.0] * 208, "std": list(future_std), "count": 99},
            },
        }
        raw_state = list(state_std)
        raw_action = list(action_std)
        out = fit_scales(norm)

        # Original object is not mutated.
        self.assertEqual(norm["fields"]["state"]["std"], raw_state)
        self.assertEqual(norm["fields"]["action"]["std"], raw_action)

        st = out["fields"]["state"]["std"]
        ac = out["fields"]["action"]["std"]
        q_se = [15 + i for i in SHOULDER_ELBOW_REL]
        q_wr = [15 + i for i in WRIST_REL]
        last_se = [82 + i for i in SHOULDER_ELBOW_REL]
        last_wr = [82 + i for i in WRIST_REL]
        act_se = [15 + i for i in SHOULDER_ELBOW_REL]
        act_wr = [15 + i for i in WRIST_REL]
        for i in q_se:
            self.assertAlmostEqual(st[i], 0.12)
        for i in q_wr:
            self.assertAlmostEqual(st[i], 0.06)
        self.assertAlmostEqual(st[44], 0.60)
        for i in range(45, 58):
            self.assertAlmostEqual(st[i], 0.30)
        for i in last_se:
            self.assertAlmostEqual(st[i], 0.12)
        for i in last_wr:
            self.assertAlmostEqual(st[i], 0.06)
        np.testing.assert_allclose(st[108:114], [0.05, 0.05, 0.05, 0.05, 0.05, 0.06])
        for i in act_se:
            self.assertAlmostEqual(ac[i], 0.12)
        for i in act_wr:
            self.assertAlmostEqual(ac[i], 0.06)

        # Untouched limbs/waist/gravity/feet/other state, action trunk, command, future.
        np.testing.assert_allclose(st[0:12], [0.002] * 12)
        np.testing.assert_allclose(st[12:15], [0.001] * 3)
        np.testing.assert_allclose(st[29:44], [0.003] * 15)
        np.testing.assert_allclose(st[58:61], [0.004] * 3)
        np.testing.assert_allclose(st[61:67], [0.005] * 6)
        np.testing.assert_allclose(st[67:82], [0.006] * 15)
        np.testing.assert_allclose(st[96:102], [0.007] * 6)
        np.testing.assert_allclose(st[102:108], [0.008] * 6)
        np.testing.assert_allclose(ac[12:15], [0.03] * 3)
        self.assertEqual(out["fields"]["command"]["std"], command_std)
        self.assertEqual(out["fields"]["future_state"]["std"], future_std)

        meta = out["std_floor"]
        self.assertEqual(meta["version"], 2)
        self.assertEqual(meta["raw_std"]["state"], raw_state)
        self.assertEqual(meta["raw_std"]["action"], raw_action)
        self.assertEqual(meta["applied_std"]["state"], st)
        self.assertEqual(meta["applied_std"]["action"], ac)
        self.assertEqual(meta["hands_slice"], [108, 114])
        self.assertEqual(meta["hands_source"],
                         "left_wrist_yaw_link xyz then right_wrist_yaw_link xyz")
        self.assertEqual(meta["arm_joint_order"], list(ARM_JOINT_ORDER))
        self.assertEqual(meta["arm_joint_order"][0], "left_shoulder_pitch_joint")
        self.assertEqual(meta["arm_joint_order"][4], "left_wrist_roll_joint")
        self.assertEqual(meta["arm_joint_order"][7], "right_shoulder_pitch_joint")
        self.assertEqual(meta["arm_joint_order"][13], "right_wrist_yaw_joint")
        self.assertEqual(meta["arm_shoulder_elbow_relative_indices"],
                         list(SHOULDER_ELBOW_REL))
        self.assertEqual(meta["arm_wrist_relative_indices"], list(WRIST_REL))
        by_name = {r["name"]: r for r in meta["rules"]}
        self.assertEqual(set(by_name), {
            "state_arm_q_shoulder_elbow", "state_arm_q_wrist", "state_arm_dq",
            "state_last_arm_shoulder_elbow", "state_last_arm_wrist",
            "state_hands", "action_arm_shoulder_elbow", "action_arm_wrist",
        })
        self.assertEqual(by_name["state_arm_q_shoulder_elbow"]["indices"], q_se)
        self.assertEqual(by_name["state_arm_q_wrist"]["indices"], q_wr)
        self.assertEqual(by_name["state_arm_q_shoulder_elbow"]["applied_std"],
                         [0.12] * 8)
        self.assertEqual(by_name["state_arm_q_wrist"]["applied_std"], [0.06] * 6)
        self.assertEqual(by_name["state_arm_dq"]["raw_std"][0], 0.60)
        self.assertEqual(by_name["state_arm_dq"]["applied_std"][0], 0.60)
        self.assertEqual(by_name["state_hands"]["raw_std"], raw_state[108:114])
        self.assertEqual(by_name["state_hands"]["applied_std"],
                         [0.05, 0.05, 0.05, 0.05, 0.05, 0.06])
        json.loads(json.dumps(out))


class TestSampler(unittest.TestCase):
    def test_draw_contract_and_strict_same_lane_t_plus_one(self):
        data = make_train_data()
        sampler = Sampler(data)
        d = data._splits["train"]
        rng = np.random.default_rng(11)
        for _ in range(5):
            ids, pair_rows, next_ids = sampler.draw(64, rng)
            self.assertEqual(ids.dtype, np.int64)
            self.assertEqual(pair_rows.dtype, np.int64)
            self.assertEqual(next_ids.dtype, np.int64)
            self.assertEqual(ids.shape, (64,))
            self.assertEqual(pair_rows.shape, (32,))
            self.assertEqual(next_ids.shape, (32,))
            self.assertTrue(np.all((ids >= 0) & (ids < d["n"])))
            self.assertEqual(len(np.unique(pair_rows)), 32)
            self.assertTrue(np.all((pair_rows >= 0) & (pair_rows < 64)))

            pos_by_key = {
                (int(d["run_idx"][i]), int(d["env"][i]), int(d["t"][i])): i
                for i in range(d["n"])
            }
            for row, nxt in zip(pair_rows, next_ids):
                anchor = int(ids[int(row)])
                ri = int(d["run_idx"][anchor])
                env = int(d["env"][anchor])
                t = int(d["t"][anchor])
                self.assertEqual(int(d["run_idx"][nxt]), ri)
                self.assertEqual(int(d["env"][nxt]), env)
                self.assertEqual(int(d["t"][nxt]), t + 1)
                self.assertEqual(nxt, pos_by_key[(ri, env, t + 1)])

        ids_odd, rows_odd, next_odd = sampler.draw(5, np.random.default_rng(12))
        self.assertEqual(ids_odd.shape, (5,))
        self.assertEqual(rows_odd.shape, (2,))
        self.assertEqual(next_odd.shape, (2,))
        with self.assertRaises(ValueError):
            sampler.draw(0, rng)

    def test_explicit_interleaved_lane_next_mapping(self):
        t = np.array([10, 10, 11, 11], dtype=np.int64)
        env = np.array([0, 1, 0, 1], dtype=np.int64)
        split = {
            "run_idx": np.zeros(4, dtype=np.int64),
            "t": t,
            "env": env,
            "n": 4,
            "pools": {},
        }
        data = FakeData(
            [{"scenario": "straight"}],
            {0: FakeRunData({"req": np.zeros((20, 2, 3), dtype=np.float32)})},
            {"train": split},
        )
        sampler = Sampler(data)
        for seed in range(20):
            ids, rows, nxt = sampler.draw(2, np.random.default_rng(seed))
            self.assertEqual(rows.shape, (1,))
            anchor = int(ids[int(rows[0])])
            self.assertEqual(int(env[anchor]), int(env[int(nxt[0])]))
            self.assertEqual(int(t[int(nxt[0])]), int(t[anchor]) + 1)
            if anchor == 0:
                self.assertEqual(int(nxt[0]), 2)  # not the interleaved lane-1 row 1

    def test_realized_terrain_and_event_quotas_recorded(self):
        data = make_train_data()
        sampler = Sampler(data)
        maneuvers = {"brake_hold", "stop_go", "turn"}
        for scenario in TRAIN_SCENARIOS:
            events = set(sampler.event[sampler.scenario == scenario])
            expected = {"ordinary", "startup_stand"}
            if scenario in ("turn", "flat"):
                expected |= maneuvers
            self.assertEqual(events, expected, scenario)

        self.assertEqual(TERRAIN_WEIGHTS, {
            "flat": 0.16, "stairs_down": 0.14, "stairs_up": 0.14, "gap": 0.14,
            "slopes": 0.14, "low_platforms": 0.14, "stepping_stones_columns": 0.14,
        })
        self.assertEqual(EVENT_PROBS, {
            "ordinary": 0.85, "startup_stand": 0.04, "brake_hold": 0.035,
            "stop_go": 0.035, "turn": 0.04,
        })
        analytic = sampler.expected_marginal_fractions()
        self.assertEqual(sampler.stats["rows"], 0)
        for joint in (sampler._mixture, sampler._pair_mixture):
            for ev in maneuvers:
                self.assertAlmostEqual(joint[ev, "stairs_down"], EVENT_PROBS[ev] * 9/22)
                self.assertAlmostEqual(joint[ev, "flat"], EVENT_PROBS[ev] * 13/22)
            for t, weight in TERRAIN_WEIGHTS.items():
                self.assertAlmostEqual(joint["startup_stand", t], 0.04 * weight)
            self.assertAlmostEqual(joint["ordinary", "stairs_down"], 0.0894)
            self.assertAlmostEqual(joint["ordinary", "flat"], 0.0886)
        rng = np.random.default_rng(12345)
        for start in range(0, 100_000, 64):
            sampler.draw(min(64, 100_000 - start), rng)
        frac = sampler.actual_fractions()
        self.assertEqual(frac["rows"], 100_000)
        self.assertAlmostEqual(frac["pair_rows_fraction"], 0.5, places=12)
        for kind, targets in (("terrain", TERRAIN_WEIGHTS), ("event", EVENT_PROBS)):
            self.assertEqual(set(frac[kind]), set(targets))
            for key, target in targets.items():
                self.assertAlmostEqual(analytic[kind][key], target, places=14)
                self.assertLess(abs(frac[kind][key] - target), 0.005, key)
        self.assertEqual(sum(sampler.stats["terrain_counts"].values()), frac["rows"])
        self.assertEqual(sum(sampler.stats["event_counts"].values()), frac["rows"])

    def test_maneuver_single_terrain_and_missing_terrain_fallback(self):
        for missing, remaining in (("turn", "flat"), ("flat", "stairs_down")):
            sampler = Sampler(make_train_data(set(TRAIN_SCENARIOS) - {missing}))
            expected = sampler.expected_marginal_fractions()
            for ev in ("brake_hold", "stop_go", "turn"):
                self.assertAlmostEqual(sampler._mixture[ev, remaining], EVENT_PROBS[ev])
            for t, weight in TERRAIN_WEIGHTS.items():
                if missing == "flat":
                    weight = 0.0 if t == "flat" else weight / 0.84
                self.assertAlmostEqual(expected["terrain"][t], weight, places=14)
            sampler.draw(64, np.random.default_rng(3))

    def test_incomplete_smoke_pools_cannot_give_negative_ordinary_mass(self):
        # All special events forced onto stairs_down already use 15%, so its
        # 14% target is infeasible. No negative weights or lost event quota.
        pools = {ev: {"stairs_down": [0]} for ev in EVENT_PROBS}
        pools["ordinary"] = {t: [0] for t in TERRAIN_WEIGHTS}
        joint = _pool_mixture(pools)
        self.assertEqual(joint.get(("ordinary", "stairs_down"), 0.0), 0.0)
        self.assertGreaterEqual(min(joint.values()), 0.0)
        for event, p in EVENT_PROBS.items():
            self.assertAlmostEqual(sum(v for (ev, _), v in joint.items() if ev == event), p)

    def test_odd_batch_audit_accounts_for_pair_pool_support(self):
        # The only flat anchor is terminal, so it can only enter unpaired draws.
        split = {"run_idx": np.array([0, 0, 1]), "t": np.array([31, 32, 31]),
                 "env": np.zeros(3, dtype=np.int64), "n": 3}
        req = np.zeros((33, 1, 3))
        req[30:, 0, 0] = 0.55
        data = FakeData([{"scenario": "straight"}, {"scenario": "flat"}],
                        {i: FakeRunData({"req": req}) for i in (0, 1)}, {"train": split})
        sampler = Sampler(data)
        expected = sampler.expected_marginal_fractions(5)
        self.assertAlmostEqual(expected["pair_rows_fraction"], 0.4)
        self.assertAlmostEqual(expected["terrain"]["flat"], 0.6 * 16 / 30)
        self.assertAlmostEqual(expected["event"]["ordinary"], 1.0)
        self.assertAlmostEqual(sampler.expected_marginal_fractions(1)["terrain"]["flat"], 16 / 30)

    def test_b4_brake_restart_and_micro_yaw_turn_classification(self):
        T, N = 120, 1
        req = np.zeros((T, N, 3), dtype=np.float32)
        req[30:40, 0, 0] = 0.55
        req[40:43, 0, 0] = np.array([0.50, 0.40, 0.30], dtype=np.float32)
        req[80:86, 0, 0] = np.array(
            [0.022, 0.12, 0.28, 0.40, 0.47, 0.51], dtype=np.float32
        )
        req[86:, 0, 0] = 0.55
        split = {
            "run_idx": np.zeros(T - 9, dtype=np.int64),
            "t": np.arange(9, T, dtype=np.int64),
            "env": np.zeros(T - 9, dtype=np.int64),
            "n": T - 9,
            "pools": {},
        }
        data = FakeData([{"scenario": "flat"}], {0: FakeRunData({"req": req})},
                        {"train": split})
        sampler = Sampler(data)
        ev = {9 + i: str(v) for i, v in enumerate(sampler.event)}
        self.assertEqual(ev[9], "startup_stand")
        self.assertEqual(ev[29], "startup_stand")
        self.assertEqual(ev[30], "ordinary")       # initial start is not restart
        self.assertEqual(ev[38], "ordinary")
        self.assertEqual(ev[39], "brake_hold")     # release onset/full tick
        self.assertEqual(ev[40], "brake_hold")     # release ramp
        self.assertEqual(ev[42], "brake_hold")     # release ramp
        self.assertEqual(ev[43], "brake_hold")     # first zero tick
        self.assertEqual(ev[73], "brake_hold")     # first zero + 30 ticks
        self.assertEqual(ev[74], "startup_stand")  # beyond 30 tick hold
        self.assertEqual(ev[79], "startup_stand")
        self.assertEqual(ev[80], "stop_go")        # restart first nonzero
        self.assertEqual(ev[86], "stop_go")        # first full-stick tick
        self.assertEqual(ev[94], "stop_go")        # +8 ticks after full
        self.assertEqual(ev[95], "ordinary")

        T2 = 80
        req2 = np.zeros((T2, 1, 3), dtype=np.float32)
        req2[30:50, 0, 0] = 0.55
        req2[30:50, 0, 2] = 0.01   # tiny straight heading trim
        req2[50:70, 0, 0] = 0.55
        req2[50:70, 0, 2] = 0.30   # real manual turn
        req2[70:, 0, 0] = 0.55
        split2 = {
            "run_idx": np.zeros(T2 - 9, dtype=np.int64),
            "t": np.arange(9, T2, dtype=np.int64),
            "env": np.zeros(T2 - 9, dtype=np.int64),
            "n": T2 - 9,
            "pools": {},
        }
        data2 = FakeData([{"scenario": "straight"}],
                         {0: FakeRunData({"req": req2})}, {"train": split2})
        sampler2 = Sampler(data2)
        ev2 = {9 + i: str(v) for i, v in enumerate(sampler2.event)}
        self.assertEqual(ev2[35], "ordinary")  # micro heading trim is not turn
        self.assertEqual(ev2[55], "turn")
        self.assertEqual(ev2[75], "ordinary")

    def test_validation_groups_are_fixed_and_use_terrain_specs(self):
        data = make_validation_data()
        train_split = {
            "run_idx": np.zeros(4, dtype=np.int64),
            "t": np.array([10, 11, 12, 13], dtype=np.int64),
            "env": np.zeros(4, dtype=np.int64),
            "n": 4,
            "pools": {},
        }
        data._splits["train"] = train_split
        sampler = Sampler(data)

        v1 = sampler.validation(2026, per_group=4)
        v2 = sampler.validation(2026, per_group=4)
        self.assertEqual(set(v1), set(VALIDATION_GROUPS))
        for name in VALIDATION_GROUPS:
            self.assertEqual(v1[name].dtype, np.int64)
            self.assertEqual(v1[name].shape, (4,))
            np.testing.assert_array_equal(v1[name], v2[name])

        val = data._splits["val"]
        ri, tt, ee = val["run_idx"], val["t"], val["env"]
        scen = np.array([data._runs[int(i)]["scenario"] for i in ri], dtype=object)
        for i in v1["startup_stand"]:
            t = int(tt[int(i)])
            e = int(ee[int(i)])
            req = data._run_data[int(ri[int(i)])].ticks["req"][t, e]
            self.assertTrue(t < 30 or float(np.max(np.abs(req))) <= 1e-4)
        for i in v1["turn"]:
            self.assertEqual(scen[int(i)], "turn")
            t = int(tt[int(i)])
            self.assertTrue(100 <= t <= 199)
            e = int(ee[int(i)])
            req_yaw = abs(float(data._run_data[int(ri[int(i)])].ticks["req"][t, e, 2]))
            self.assertGreaterEqual(req_yaw, 0.05)
        for i in v1["stop_go_460_468"]:
            self.assertEqual(scen[int(i)], "turn")
            self.assertTrue(460 <= int(tt[int(i)]) <= 468)
        for i in v1["stairs_down_on_stairs"]:
            self.assertIn(scen[int(i)], ("straight", "turn"))
            root_x = float(data._run_data[int(ri[int(i)])].ticks["root"][
                int(tt[int(i)]), int(ee[int(i)]), 0])
            self.assertTrue(10.0 <= root_x <= 14.0)
        self.assertTrue(any(ri[int(i)] == 1 for i in v1["turn"]))
        with self.assertRaises(ValueError):
            sampler.validation(2026, per_group=100)


if __name__ == "__main__":
    unittest.main()
