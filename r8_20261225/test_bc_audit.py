#!/usr/bin/env python3
"""CPU-only tests for the read-only seven-terrain R8 BC auditor (tiny fixtures)."""
from __future__ import annotations

import json
import shutil
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np

import bc_audit
import bc_native


DT = 0.02
DELAY = 1.0 / 30.0
TEACHER_FILE = {
    "stairs_down": "stairs_down.pt",
    "flat": "stairs_up.pt",
    "stairs_up": "stairs_up.pt",
    "slopes": "slopes.pt",
    "gap": "gap.pt",
    "low_platforms": "low_platforms_v3.pt",
    "stepping_stones_columns": "stepping_stones_columns.pt",
}


class AuditTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name)
        self.accepted = self.root / "accepted"
        self.accepted.mkdir()
        # Unique bytes per teacher file; flat deliberately shares stairs_up.pt.
        for name in set(TEACHER_FILE.values()):
            data = ("test teacher " + name).encode()
            (self.accepted / name).write_bytes(data)
        self.teacher_sha = {
            t: bc_audit._sha256_file(self.accepted / n) for t, n in TEACHER_FILE.items()
        }
        old = np.zeros((int(bc_native.bc_scene.TURN_TICKS), 3), np.float32)
        old[40:80, 0] = 0.55
        old[80:120, 2] = 0.25          # manual turn in place
        old[120:160, 0] = 0.55
        old[120:160, 2] = -0.25        # manual turn while moving
        old[160:200] = 0.0             # stop
        old[200:260, 0] = 0.55
        self.old_stop = old
        self.stop_patch = patch.object(
            bc_native.bc_scene, "_old_stop_requests", side_effect=lambda: self.old_stop.copy()
        )
        self.stop_patch.start()
        self.turn_schedule = bc_native.bc_scene.requests("turn")

    def tearDown(self):
        self.stop_patch.stop()
        self.tmp.cleanup()

    def _extended_turn(self):
        tail = np.zeros((200, 3), np.float32)
        tail[:, 0] = 0.55
        return np.concatenate([self.turn_schedule[:793], tail], axis=0)

    def _schedule(self, terrain, motion, expected_override=None):
        if expected_override is not None:
            return expected_override
        if terrain == "stairs_down":
            if motion == "turn":
                return self.turn_schedule
            return bc_native.bc_scene.requests("straight")
        if terrain == "flat":
            return bc_native.bc_scene.requests("turn")
        return bc_native.requests_for(terrain)

    def write_run(self, root: Path, split: str, terrain: str, motion: str, seed: int,
                  *, n: int = 1, T: int | None = None, mutate=None,
                  expected_override=None) -> Path:
        if T is None:
            T = 540 if motion == "turn" else 120
        sched = np.asarray(self._schedule(terrain, motion, expected_override), np.float32)
        if sched.ndim == 2:
            base = sched[:T]
            req = np.broadcast_to(base[:, None, :], (T, n, 3)).astype(np.float32).copy()
            if split == "train" and motion == "turn":
                req[:, 1::2, 2] *= np.float32(-1.0)
        elif sched.ndim == 3:
            if sched.shape != (T, n, 3):
                raise ValueError(f"per-lane override shape {sched.shape} != {(T, n, 3)}")
            req = sched.copy()
        else:
            raise ValueError(f"bad schedule ndim {sched.ndim}")
        cmd = req.copy()
        root_arr = np.zeros((T, n, 13), np.float32)
        post = np.zeros((T, n, 13), np.float32)
        root_arr[:, :, 2] = 0.8
        post[:, :, 2] = 0.8
        root_arr[:, :, 6] = 1.0
        post[:, :, 6] = 1.0
        off = seed * 1e-6
        for i in range(n):
            root_arr[:, i, 1] = i * 10.0
            post[:, i, 1] = i * 10.0
            root_arr[:, i, 0] = 0.011 * np.arange(T) + off
            post[:, i, 0] = 0.011 * (np.arange(T) + 1) + off
        times = np.arange(T, dtype=np.float32) * DT
        # Simulate the actual 1/30 s depth delay: k0/1 have no available capture;
        # from k2 onward the selected frames are two ticks old (0.04 s >= 1/30 s).
        slots = np.full((T, n, 4), -1.0, np.float32)
        age = np.zeros((T, n, 4), np.float32)
        ready = np.ones((T, n), bool)
        ready[:2, :] = False
        for t in range(2, T):
            cap = np.float32((t - 2) * DT)
            slots[t, :, :] = cap
            age[t, :, :] = np.float32(np.clip(t * DT - float(cap), 0.0, 1.5))
        ticks = {
            "state": np.zeros((T, n, 114), np.float32),
            "root": root_arr, "post": post,
            "cmd": cmd, "req": req, "scheduled": req.copy(),
            "teacher_target": np.zeros((T, n, 29), np.float32),
            "teacher_cmd": cmd.copy(), "teacher_input": cmd.copy(),
            "live": np.ones((T, n), bool), "ready": ready,
            "bad": np.zeros((T, n), bool),
            "slots": slots, "age": age,
            "odom": np.zeros((T, n, 3), np.float32),
            "estimate": np.zeros((T, n), np.float32),
            "floor": np.zeros((T, n), np.float32),
            "force": np.zeros((T, n, 4), np.float32),
            "feet": np.zeros((T, n, 2, 3), np.float32),
            "body_pos": np.zeros((T, n, 30, 3), np.float32),
            "body_lin_vel": np.zeros((T, n, 30, 3), np.float32),
            "foot_sole_rot": np.zeros((T, n, 2, 6), np.float32),
            "foot_contact": np.zeros((T, n, 4), np.uint8),
        }
        sensors = {
            "upper": np.zeros(14, np.float32),
            "scales": np.ones(29, np.float32),
            "defaults": np.zeros((n, 29), np.float32),
        }
        eye3 = np.eye(3, dtype=np.float32)[None, :, :].repeat(T, axis=0)
        avail_times = (times + np.float32(DELAY)).astype(np.float32)
        for i in range(n):
            sensors[f"depth_{i}"] = np.zeros((T, 54, 96), np.uint8)
            sensors[f"depth_valid_{i}"] = np.ones((T, 54, 96), np.uint8)
            sensors[f"depth_time_{i}"] = times.copy()
            sensors[f"depth_available_time_{i}"] = avail_times.copy()
            sensors[f"depth_intrinsics_{i}"] = eye3.copy()
        if terrain == "stairs_down":
            meta = {
                "format": "r8_teacher_bc_v1", "split": split, "seed": int(seed),
                "scenario": motion, "teacher_sha256": self.teacher_sha[terrain],
                "student_executed": 0, "cfg_mode": "off", "full_stick": True,
                "n": n, "steps": T, "requested_steps": T,
                "yaw_signs": [-1.0 if (split == "train" and motion == "turn" and i % 2 == 1) else 1.0
                              for i in range(n)],
            }
        else:
            tpath = bc_native.teacher_path_for(terrain, accepted_dir=self.accepted)
            meta = {
                "format": "r8_teacher_bc_v1", "split": split, "seed": int(seed),
                "scenario": terrain, "terrain": terrain, "motion": motion,
                "teacher_path": str(tpath), "teacher_sha256": self.teacher_sha[terrain],
                "student_executed": 0, "cfg_mode": "off", "full_stick": True,
                "n": n, "steps": T, "requested_steps": T,
                "yaw_signs": [-1.0 if (split == "train" and motion == "turn" and i % 2 == 1) else 1.0
                              for i in range(n)],
            }
        if mutate is not None:
            mutate(meta, ticks, sensors)
        out = root / split / f"{terrain}-{motion}-{seed}-{'a' * 10}"
        out.mkdir(parents=True)
        (out / "bc.json").write_text(json.dumps(meta))
        np.savez_compressed(out / "ticks.npz", **ticks)
        np.savez_compressed(out / "sensors.npz", **sensors)
        return out

    def audit(self, root: Path, *, expected_requests=None, accepted=None):
        return bc_audit.audit_directory(
            root, expected_requests=expected_requests,
            accepted_dir=self.accepted if accepted is None else accepted,
        )

    def make_clean_seven(self, root: Path):
        for t in bc_native.SCENARIOS:
            m = bc_native.motion_scenario(t)
            idx = list(bc_native.SCENARIOS).index(t)
            self.write_run(root, "train", t, m, 100 + idx)
            self.write_run(root, "val", t, m, 200 + idx)
        self.write_run(root, "train", "stairs_down", "straight", 300)
        self.write_run(root, "val", "stairs_down", "turn", 301)

    def test_clean_seven_terrains_warmup_and_bcdata_windows(self):
        self.make_clean_seven(self.root)
        r = self.audit(self.root, expected_requests={"stairs_down:turn": self.turn_schedule})
        self.assertTrue(r["summary"]["all_passed"], r["summary"])
        self.assertTrue(r["summary"]["all_seven_terrains_present"])
        self.assertEqual(r["summary"]["trajectory_count"], 14)
        self.assertEqual(r["summary"]["trajectories_passed"], 14)
        self.assertEqual(len(r["terrains_supported"]), 7)
        for t in bc_audit.ALL_TERRAINS:
            self.assertEqual(r["summary"]["independent_trajectory_counts"][t], 2, t)
        straight = [tr for run in r["runs"] if run["motion"] == "straight"
                    for tr in run["trajectories"]]
        for tr in straight[:3]:
            self.assertEqual(tr["warmup_ticks"], 9)
            self.assertEqual(tr["warmup_ready_false_ticks"], 2)
            self.assertEqual(tr["legal_ticks"], tr["live_ticks"] - 9)
            self.assertEqual(tr["qualified_ticks"], tr["legal_ticks"])
            self.assertEqual(tr["previous_tick_live_qualified_ticks"], tr["legal_ticks"])
            self.assertEqual(tr["trainable_20_windows"], 91)
            self.assertEqual(tr["first_trainable_window"], 9)
            self.assertEqual(tr["last_trainable_window"], 99)
            self.assertEqual(tr["trainable_20_windows_previous_tick_live"], 91)
            self.assertEqual(tr["trainable_20_windows_after_restart"], 70)
            self.assertTrue(tr["depth_causality_ok"])
            self.assertTrue(tr["passed"])
        turn = [tr for run in r["runs"] if run["motion"] == "turn"
                for tr in run["trajectories"]]
        for tr in turn[:2]:
            self.assertEqual(tr["warmup_ticks"], 9)
            self.assertEqual(tr["legal_ticks"], tr["live_ticks"] - 9)
            self.assertEqual(tr["trainable_20_windows"], 511)
            self.assertEqual(tr["first_trainable_window"], 9)
            self.assertEqual(tr["last_trainable_window"], 519)
            self.assertEqual(tr["trainable_20_windows_after_restart"], 60)
            self.assertTrue(tr["passed"])
        by_terrain = {run["terrain"]: run for run in r["runs"]}
        self.assertTrue(by_terrain["flat"]["expected_teacher_path"].endswith("accepted/stairs_up.pt"))
        self.assertTrue(by_terrain["low_platforms"]["expected_teacher_path"].endswith("accepted/low_platforms_v3.pt"))
        self.assertTrue(by_terrain["slopes"]["expected_teacher_path"].endswith("accepted/slopes.pt"))
        self.assertTrue(by_terrain["stairs_down"]["expected_teacher_path"].endswith("accepted/stairs_down.pt"))

    def test_turn_train_odd_lane_signed_requests_and_per_lane_override(self):
        self.write_run(self.root, "train", "flat", "turn", 100, n=2, T=540)
        self.write_run(self.root, "val", "flat", "turn", 200, n=2, T=540)
        self.write_run(self.root, "train", "stairs_down", "turn", 300, n=2, T=540)
        r = self.audit(self.root, expected_requests={"stairs_down:turn": self.turn_schedule})
        self.assertTrue(r["summary"]["all_passed"], r["summary"])
        flat_train = [x for x in r["runs"] if x["terrain"] == "flat" and x["split"] == "train"][0]
        flat_val = [x for x in r["runs"] if x["terrain"] == "flat" and x["split"] == "val"][0]
        sd_train = [x for x in r["runs"] if x["terrain"] == "stairs_down" and x["split"] == "train"][0]
        self.assertEqual(flat_train["derived_yaw_signs"], [1, -1])
        self.assertEqual(flat_val["derived_yaw_signs"], [1, 1])
        self.assertEqual(sd_train["derived_yaw_signs"], [1, -1])
        for run in (flat_train, sd_train):
            with np.load(Path(run["path"]) / "ticks.npz") as z:
                req = z["req"]
            self.assertTrue(np.allclose(req[:, 1, 0], req[:, 0, 0]))
            self.assertTrue(np.allclose(req[:, 1, 1], 0.0))
            self.assertTrue(np.allclose(req[460:, 0, 0], 0.55))
            self.assertTrue(np.allclose(req[460:, 0, 2], 0.0))
            self.assertTrue(np.any(np.abs(req[:, 0, 2]) > 0.01))
            self.assertTrue(np.allclose(req[:, 1, 2], -req[:, 0, 2]))
        with np.load(Path(flat_val["path"]) / "ticks.npz") as z:
            val_req = z["req"]
        self.assertTrue(np.allclose(val_req[:, 1, 2], val_req[:, 0, 2]))

        # An explicit [T,N,3] per-lane expectation is compared exactly as passed.
        other = self.root / "perlane"
        template = self._schedule("flat", "turn")
        unsigned = np.broadcast_to(template[:540, None, :], (540, 2, 3)).astype(np.float32).copy()
        self.write_run(other, "train", "flat", "turn", 101, n=2, T=540, expected_override=unsigned)
        r_bad = self.audit(other)
        self.assertFalse(r_bad["summary"]["all_passed"])
        self.assertTrue(r_bad["runs"][0]["trajectories"][0]["raw_schedule_ok"])
        self.assertFalse(r_bad["runs"][0]["trajectories"][1]["raw_schedule_ok"])
        r_ok = self.audit(other, expected_requests={"flat:turn": unsigned})
        self.assertTrue(r_ok["summary"]["all_passed"], r_ok["summary"])
        self.assertTrue(all(tr["raw_schedule_ok"] for tr in r_ok["runs"][0]["trajectories"]))

    def test_non_stairs_teacher_and_request_are_terrain_specific(self):
        def wrong_teacher(m, x, s):
            m["teacher_sha256"] = self.teacher_sha["slopes"]
        self.write_run(self.root, "train", "flat", "turn", 100, n=1, mutate=wrong_teacher)
        r = self.audit(self.root)
        self.assertFalse(r["summary"]["all_passed"])
        self.assertFalse(r["runs"][0]["teacher_identity_ok"])
        self.assertEqual(r["summary"]["trajectories_passed"], 0)

        other = self.root / "other"
        def wrong_request(m, x, s):
            straight = bc_native.bc_scene.requests("straight")[:120]
            req = np.broadcast_to(straight[:, None, :], (120, 1, 3)).astype(np.float32)
            for k in ("req", "scheduled", "cmd", "teacher_cmd", "teacher_input"):
                x[k][:120] = req
        self.write_run(other, "train", "flat", "turn", 101, n=1, T=540, mutate=wrong_request)
        r2 = self.audit(other)
        self.assertFalse(r2["summary"]["all_passed"])
        tr = r2["runs"][0]["trajectories"][0]
        self.assertFalse(tr["raw_schedule_ok"])
        self.assertFalse(tr["passed"])

        other2 = self.root / "lowp"
        def wrong_low_teacher(m, x, s):
            m["teacher_sha256"] = self.teacher_sha["stairs_up"]
        self.write_run(other2, "train", "low_platforms", "straight", 102,
                       n=1, T=120, mutate=wrong_low_teacher)
        r3 = self.audit(other2)
        self.assertFalse(r3["runs"][0]["teacher_identity_ok"])
        self.assertFalse(r3["summary"]["all_passed"])

    def test_straight_cmd_yaw_feedback_allowed_but_stop_turn_exact(self):
        def straight_yaw(m, x, s):
            t = 70
            x["cmd"][t, 0, 2] = np.float32(0.15)
            x["teacher_cmd"][t, 0, 2] = np.float32(0.15)
            x["teacher_input"][t, 0, 2] = np.float32(0.15)
        self.write_run(self.root, "train", "stairs_up", "straight", 100, n=1, T=120, mutate=straight_yaw)
        r = self.audit(self.root)
        self.assertTrue(r["summary"]["all_passed"], r["summary"])
        tr = r["runs"][0]["trajectories"][0]
        self.assertEqual(tr["straight_yaw_feedback_ticks"], 1)
        self.assertTrue(tr["teacher_command_ok"])

        other = self.root / "other"
        def turn_yaw(m, x, s):
            t = 90  # raw manual-turn tick (vx=0, yaw=0.25)
            x["cmd"][t, 0, 2] = np.float32(0.30)
            x["teacher_cmd"][t, 0, 2] = np.float32(0.30)
            x["teacher_input"][t, 0, 2] = np.float32(0.30)
        self.write_run(other, "train", "flat", "turn", 101, T=540, n=1, mutate=turn_yaw)
        r2 = self.audit(other)
        tr2 = r2["runs"][0]["trajectories"][0]
        self.assertFalse(r2["summary"]["all_passed"])
        self.assertFalse(tr2["nonstraight_request_exact_ok"])
        self.assertFalse(tr2["teacher_command_ok"])
        self.assertFalse(tr2["passed"])

        other2 = self.root / "missing"
        self.write_run(other2, "train", "flat", "turn", 102, T=540, n=1)
        r3 = self.audit(other2, expected_requests={"flat:turn": None})
        self.assertFalse(r3["summary"]["all_passed"])
        self.assertEqual(r3["summary"]["trajectories_passed"], 0)
        self.assertIn("flat:turn", r3["expected_schedule_errors"])

    def test_bad_last_tick_and_requested_steps_truncation_fail(self):
        self.write_run(self.root, "train", "gap", "straight", 100, n=1, T=120)
        r0 = self.audit(self.root)
        tr0 = r0["runs"][0]["trajectories"][0]
        self.assertEqual(tr0["qualified_ticks"], 111)
        self.assertEqual(tr0["previous_tick_live_qualified_ticks"], 111)
        self.assertTrue(tr0["steps_complete"])
        self.assertTrue(tr0["passed"])

        other = self.root / "bad"
        def bad_last(m, x, s):
            x["bad"][-1, 0] = True
        self.write_run(other, "train", "gap", "straight", 101, n=1, T=120, mutate=bad_last)
        r = self.audit(other)
        tr = r["runs"][0]["trajectories"][0]
        self.assertFalse(r["summary"]["all_passed"])
        self.assertTrue(tr["terminated_early"])
        self.assertTrue(tr["bad_terminated"])
        self.assertFalse(tr["passed"])
        self.assertEqual(tr["qualified_ticks"], 110)
        self.assertEqual(tr["previous_tick_live_qualified_ticks"], 110)
        self.assertEqual(tr["trainable_20_windows"], 91)
        self.assertEqual(r["summary"]["bad_terminated_trajectories"], 1)

        truncated = self.root / "truncated"
        def short_requested(m, x, s):
            m["requested_steps"] = 200
        self.write_run(truncated, "train", "gap", "straight", 102, n=1, T=120,
                       mutate=short_requested)
        rt = self.audit(truncated)
        tt = rt["runs"][0]["trajectories"][0]
        self.assertFalse(rt["summary"]["all_passed"])
        self.assertFalse(tt["steps_complete"])
        self.assertTrue(tt["terminated_early"])
        self.assertFalse(tt["passed"])
        self.assertEqual(rt["summary"]["steps_incomplete_trajectories"], 1)

    def test_bcdata_window_2777_and_anchor_ready_only(self):
        # User regression: 2-lane turn T=793 with lane 2 bad k619/live False from k620,
        # plus 2-lane straight T=740; expected windows 764+591 + 711*2 = 2777.
        def turn_second_lane_bad(m, x, s):
            x["bad"][619, 1] = True
            x["live"][620:, 1] = False
        self.write_run(self.root, "train", "stairs_down", "turn", 400, n=2, T=793,
                       mutate=turn_second_lane_bad)
        self.write_run(self.root, "train", "stairs_up", "straight", 401, n=2, T=740)
        r = self.audit(self.root, expected_requests={"stairs_down:turn": self.turn_schedule})
        turn_run = [x for x in r["runs"] if x["terrain"] == "stairs_down"][0]
        straight_run = [x for x in r["runs"] if x["terrain"] == "stairs_up"][0]
        self.assertEqual([tr["trainable_20_windows"] for tr in turn_run["trajectories"]], [764, 591])
        self.assertEqual([tr["trainable_20_windows"] for tr in straight_run["trajectories"]], [711, 711])
        self.assertEqual(r["summary"]["trainable_20_windows"], 2777)
        self.assertTrue(turn_run["trajectories"][1]["bad_terminated"])
        self.assertFalse(turn_run["trajectories"][1]["passed"])
        self.assertTrue(all(tr["passed"] for tr in straight_run["trajectories"]))

        # ready/causal depth is checked only at anchor ticks: a non-anchor tail tick may be unready.
        other = self.root / "tail_unready"
        def tail_unready(m, x, s):
            x["ready"][-1, :] = False
            x["slots"][-1, :, :] = -1.0
        self.write_run(other, "train", "stairs_up", "straight", 402, n=2, T=740,
                       mutate=tail_unready)
        r2 = self.audit(other)
        self.assertTrue(r2["summary"]["all_passed"], r2["summary"])
        self.assertEqual(r2["summary"]["trainable_20_windows"], 1422)
        for tr in r2["runs"][0]["trajectories"]:
            self.assertTrue(tr["depth_causality_ok"])
            self.assertEqual(tr["qualified_ticks"], 731)

    def test_stairs_down_turn_train_extended_993_collected_and_bad_tail(self):
        extended = self._extended_turn()
        with patch.object(bc_audit, "expected_turn_requests",
                          side_effect=lambda *a, **k: self.turn_schedule.copy()):
            self.write_run(self.root, "train", "stairs_down", "turn", 500, n=1, T=993,
                           expected_override=extended)
            r = self.audit(self.root)
            self.assertTrue(r["summary"]["all_passed"], r["summary"])
            tr = r["runs"][0]["trajectories"][0]
            self.assertEqual(tr["requested_steps"], 993)
            self.assertEqual(tr["recorded_steps"], 993)
            self.assertTrue(tr["steps_complete"])
            self.assertEqual(tr["live_ticks"], 993)
            self.assertEqual(tr["legal_ticks"], 984)
            self.assertTrue(tr["raw_schedule_ok"])
            self.assertTrue(tr["teacher_command_ok"])
            self.assertTrue(tr["full_stick_055_ok"])
            self.assertTrue(tr["all_tick_checks_ok"])
            self.assertTrue(tr["passed"])
            self.assertEqual(tr["trainable_20_windows"], 964)
            self.assertEqual(tr["trainable_20_windows_after_restart"], 513)
            self.assertEqual(tr["last_trainable_window"], 972)

            def tail_bad(m, x, s):
                for k in ("req", "scheduled", "cmd", "teacher_cmd", "teacher_input"):
                    x[k][850, 0] = np.array([0.0, 0.0, 0.0], np.float32)

            bad_root = self.root / "tail_bad"
            self.write_run(bad_root, "train", "stairs_down", "turn", 501, n=1, T=993,
                           expected_override=extended, mutate=tail_bad)
            rb = self.audit(bad_root)
            self.assertFalse(rb["summary"]["all_passed"])
            tb = rb["runs"][0]["trajectories"][0]
            self.assertFalse(tb["raw_schedule_ok"])
            self.assertFalse(tb["full_stick_055_ok"])
            self.assertFalse(tb["all_tick_checks_ok"])
            self.assertFalse(tb["passed"])
            self.assertEqual(tb["qualified_ticks"], 983)

    def test_depth_capture_fails_and_no_tilt_threshold(self):
        def late_depth(m, x, s):
            # Tick 40 selects the frame captured at tick 38; make that frame arrive late.
            s["depth_available_time_0"][38] = np.float32(40 * DT + 1.0)
        self.write_run(self.root, "train", "slopes", "straight", 100, n=1, T=120, mutate=late_depth)
        r = self.audit(self.root)
        tr = r["runs"][0]["trajectories"][0]
        self.assertFalse(r["summary"]["all_passed"])
        self.assertFalse(tr["depth_causality_ok"])
        # Only anchor t=40 loses its causal graph; BCData window count drops by one.
        self.assertEqual(tr["trainable_20_windows"], 90)

        other = self.root / "tip"
        def tip(m, x, s):
            x["post"][80:, 0, 3:7] = np.array([0.0, np.sin(np.pi / 4), 0.0, np.cos(np.pi / 4)], np.float32)
        self.write_run(other, "train", "slopes", "straight", 101, n=1, T=120, mutate=tip)
        r2 = self.audit(other)
        tr2 = r2["runs"][0]["trajectories"][0]
        self.assertGreater(tr2["max_tilt_deg"], 60.0)
        self.assertNotIn("tipped", tr2)
        self.assertTrue(tr2["passed"])
        self.assertTrue(r2["summary"]["all_passed"])

    def test_duplicate_seed_and_trajectory_fail(self):
        self.write_run(self.root, "train", "gap", "straight", 100, n=1, T=120)
        self.write_run(self.root, "val", "gap", "straight", 100, n=1, T=120)
        r = self.audit(self.root)
        self.assertFalse(r["summary"]["all_passed"])
        self.assertFalse(r["split_seed_checks"]["seed_ok"])
        self.assertEqual(len(r["split_seed_checks"]["split_seed_overlap"]), 1)
        self.assertEqual(len(r["trajectory_duplicates"]), 1)
        self.assertEqual(r["summary"]["independent_trajectory_counts"]["gap"], 1)
        self.assertEqual(r["summary"]["trajectories_passed"], 0)

        other = self.root / "other"
        src = self.write_run(other, "train", "gap", "straight", 200, n=1, T=120)
        dst = other / "val" / ("gap-straight-201-" + "b" * 10)
        shutil.copytree(src, dst)
        meta = json.loads((dst / "bc.json").read_text())
        meta["seed"] = 201
        meta["split"] = "val"
        (dst / "bc.json").write_text(json.dumps(meta))
        r2 = self.audit(other)
        self.assertTrue(r2["split_seed_checks"]["seed_ok"])
        self.assertEqual(len(r2["trajectory_duplicates"]), 1)
        self.assertFalse(r2["summary"]["all_passed"])
        self.assertEqual(r2["summary"]["independent_trajectory_counts"]["gap"], 1)

    def test_structure_student_and_three_file_contract_fail(self):
        run = self.write_run(self.root, "train", "stepping_stones_columns", "straight", 100, n=1, T=120)
        (run / "extra.json").write_text("{}")
        r = self.audit(self.root)
        self.assertFalse(r["summary"]["all_passed"])
        self.assertTrue(r["runs"][0]["errors"])

        other = self.root / "student"
        def student_field(m, x, s):
            x["student"] = np.zeros((120, 1, 29), np.float32)
        self.write_run(other, "train", "stepping_stones_columns", "straight", 101, n=1, T=120, mutate=student_field)
        r2 = self.audit(other)
        self.assertFalse(r2["summary"]["all_passed"])
        self.assertFalse(r2["runs"][0]["no_student_action_ok"])


if __name__ == "__main__":
    unittest.main(verbosity=2)
