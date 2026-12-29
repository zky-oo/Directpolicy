"""Minimal CPU tests for bc_motion.py reusing acceptance.py kinematics/score."""
from __future__ import annotations

import json
import math
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

import numpy as np

HERE = Path(__file__).resolve().parent


def _quat_yaw(yaw_rad: float) -> np.ndarray:
    return np.array([0.0, 0.0, math.sin(yaw_rad / 2.0), math.cos(yaw_rad / 2.0)], dtype=np.float32)


def _alternating_force(T: int, period: int = 4) -> np.ndarray:
    f = np.zeros((T, 4), dtype=np.float32)
    for t in range(T):
        if (t // period) % 2 == 0:
            f[t, 0] = 150.0
        else:
            f[t, 2] = 150.0
    return f


def _write_run(
    run_dir: Path,
    scenario: str,
    T: int,
    N: int,
    start: int,
    yaw_signs,
    last_riser_x: float,
    root: np.ndarray,
    post: np.ndarray,
    feet: np.ndarray,
    force: np.ndarray,
    req: np.ndarray,
    cmd: np.ndarray,
    live: np.ndarray,
    bad: np.ndarray,
) -> Path:
    run_dir.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        run_dir / "ticks.npz",
        root=root, post=post, feet=feet, force=force, req=req, cmd=cmd, live=live, bad=bad,
    )
    meta = {
        "format": "r8_teacher_bc_v1",
        "split": "train",
        "seed": 82500000,
        "scenario": scenario,
        "n": N,
        "steps": T,
        "requested_steps": T,
        "yaw_signs": list(yaw_signs),
        "terrain_specs": [
            {"level": 8, "riser_x": [2.0, last_riser_x]} for _ in range(N)
        ],
    }
    (run_dir / "bc.json").write_text(json.dumps(meta), encoding="utf-8")
    return run_dir


class TestBCMotion(unittest.TestCase):
    def test_turn_distinguishes_walking_stepping_in_place_and_early_exit(self):
        T, N, start = 620, 4, 460
        last_riser_x = 1.5
        root = np.zeros((T, N, 13), dtype=np.float32)
        post = np.zeros((T, N, 13), dtype=np.float32)
        root[:, :, 3:7] = _quat_yaw(0.0)
        post[:, :, 3:7] = _quat_yaw(0.0)
        feet = np.zeros((T, N, 2, 3), dtype=np.float32)
        force = np.stack([_alternating_force(T) for _ in range(N)], axis=1)
        req = np.zeros((T, N, 3), dtype=np.float32)
        req[start:, :, 0] = 0.55
        cmd = req.copy()
        live = np.ones((T, N), dtype=bool)
        bad = np.zeros((T, N), dtype=bool)

        # Lane 1 (original): steady full-stick walk, reaches last riser.
        step_dx = 0.55 * 0.02
        xs = np.arange(T - start, dtype=np.float32) * step_dx
        root[start:, 0, 0] = xs
        post[start:, 0, 0] = xs + step_dx
        feet[start - 1, 0, 1, 0] = 0.06  # right minus left = +0.06 m

        # Lane 2 (reversed): alive & switching feet, but stalled with persistent right-foot lead.
        stall_dx = 0.001
        xs2 = np.arange(T - start, dtype=np.float32) * stall_dx
        root[start:, 1, 0] = xs2
        post[start:, 1, 0] = xs2 + stall_dx
        feet[:, 1, 1, 0] = 0.20  # persistent >0.16 m right-foot lead

        # Lane 3 (original): terminates before start (k399); auto-reset jump ignored.
        bad[399, 2] = True
        live[400:, 2] = False
        root[400:, 2, 0] = 50.0
        post[400:, 2, 0] = 60.0

        # Lane 4 (reversed): terminates after start but before 1.5 s (k499).
        bad[499, 3] = True
        live[500:, 3] = False
        feet[start - 1, 3, 1, 0] = -0.08  # right minus left = -0.08 m
        root[500:, 3, 0] = 50.0
        post[500:, 3, 0] = 60.0

        with tempfile.TemporaryDirectory() as td:
            turn_dir = _write_run(
                Path(td) / "turn_run", "turn", T, N, start, [1.0, -1.0, 1.0, -1.0],
                last_riser_x, root, post, feet, force, req, cmd, live, bad,
            )
            proc = subprocess.run(
                [sys.executable, "-B", str(HERE / "bc_motion.py"), str(turn_dir)],
                capture_output=True, text=True, check=False,
            )
            self.assertEqual(proc.returncode, 0, proc.stderr)
            out = json.loads(proc.stdout)["runs"][0]
            l1, l2, l3, l4 = out["lanes"]

            self.assertEqual(l1["direction"], "original")
            self.assertFalse(l1["terminated"])
            self.assertGreater(l1["switches"], 0)
            self.assertAlmostEqual(l1["pre_start_right_minus_left_m"], 0.06, places=5)
            self.assertTrue(l1["first_1p5s_complete"])
            self.assertAlmostEqual(l1["first_1p5s_ratio"], 1.0, places=5)
            self.assertEqual((l1["slow"], l1["stall_windows"]), (0, 0))
            self.assertIs(l1["reached_last_riser_root_only"], True)

            self.assertEqual(l2["direction"], "reversed")
            self.assertFalse(l2["terminated"])
            self.assertGreater(l2["switches"], 0)
            self.assertTrue(l2["first_1p5s_complete"])
            self.assertLess(l2["first_1p5s_ratio"], 0.15)
            self.assertGreaterEqual(l2["slow"], 1)
            self.assertGreater(l2["stall_windows"], 0)
            self.assertIs(l2["reached_last_riser_root_only"], False)

            self.assertTrue(l3["terminated"])
            self.assertEqual(l3["termination_tick"], 399)
            self.assertEqual(l3["missing_reason"], "ended_before_start")
            self.assertIsNone(l3["pre_start_right_minus_left_m"])
            self.assertFalse(l3["first_1p5s_complete"])
            self.assertIsNone(l3["first_1p5s_actual_m"])
            self.assertIsNone(l3["first_1p5s_ratio"])
            self.assertIsNone(l3["switches"])
            self.assertIsNone(l3["reached_last_riser_root_only"])

            self.assertTrue(l4["terminated"])
            self.assertEqual(l4["termination_tick"], 499)
            self.assertEqual(l4["missing_reason"], "ended_before_1p5s")
            self.assertEqual(l4["active_ticks"], 40)
            self.assertAlmostEqual(l4["pre_start_right_minus_left_m"], -0.08, places=5)
            self.assertFalse(l4["first_1p5s_complete"])
            self.assertIsNone(l4["first_1p5s_actual_m"])
            self.assertIsNone(l4["first_1p5s_ratio"])

            s = out["summary"]
            self.assertEqual(
                (s["n"], s["terminated"], s["missing_start"], s["missing_first_1p5s"]),
                (4, 2, 1, 2),
            )
            self.assertEqual((s["slow_lanes"], s["stalled_lanes"], s["reached_last_riser_root_only"]), (1, 1, 1))
            self.assertEqual(set(s["by_direction"].keys()), {"original", "reversed"})

    def test_straight_k30_uses_req_not_cmd_body_dx_and_multi_dir_cli(self):
        T, N, start = 130, 2, 30
        yaw = math.radians(30.0)
        q = _quat_yaw(yaw)
        heading = np.array([math.cos(yaw), math.sin(yaw)], dtype=np.float32)
        step_dx = 0.55 * 0.02

        root = np.zeros((T, N, 13), dtype=np.float32)
        post = np.zeros((T, N, 13), dtype=np.float32)
        root[:, :, 3:7] = q
        post[:, :, 3:7] = q
        for t in range(start, T):
            root[t, :, :2] = (t - start) * step_dx * heading
            post[t, :, :2] = (t - start + 1) * step_dx * heading
        feet = np.zeros((T, N, 2, 3), dtype=np.float32)
        force = np.stack([_alternating_force(T) for _ in range(N)], axis=1)
        req = np.zeros((T, N, 3), dtype=np.float32)
        req[start:, :, 0] = 0.55
        # Deliberately corrupted feedback-modified cmd; scorer must ignore cmd and use req.
        cmd = np.zeros((T, N, 3), dtype=np.float32)
        cmd[:, :, 0] = 0.10
        cmd[:, :, 2] = 0.25
        live = np.ones((T, N), dtype=bool)
        bad = np.zeros((T, N), dtype=bool)

        with tempfile.TemporaryDirectory() as td:
            d1 = _write_run(
                Path(td) / "straight_a", "straight", T, N, start, [1.0, 1.0],
                10.0, root, post, feet, force, req, cmd, live, bad,
            )
            d2 = _write_run(
                Path(td) / "straight_b", "straight", T, N, start, [1.0, 1.0],
                0.5, root, post, feet, force, req, cmd, live, bad,
            )
            before_files = {str(p): p.read_bytes() for p in sorted(d1.iterdir())}
            proc = subprocess.run(
                [sys.executable, "-B", str(HERE / "bc_motion.py"), str(d1), str(d2)],
                capture_output=True, text=True, check=False,
            )
            self.assertEqual(proc.returncode, 0, proc.stderr)
            payload = json.loads(proc.stdout)
            self.assertEqual(len(payload["runs"]), 2)
            r1, r2 = payload["runs"]
            self.assertEqual(r1["request_source"], "req")
            self.assertEqual(r1["last_riser_basis"], "root_x_only")
            lane = r1["lanes"][0]
            self.assertAlmostEqual(lane["first_1p5s_expected_m"], 0.825, places=5)
            # Body-frame dx sum = 0.825 m (whereas world x displacement is 0.825 * cos(30 deg) ~= 0.7145 m).
            self.assertAlmostEqual(lane["first_1p5s_actual_m"], 0.825, places=4)
            self.assertAlmostEqual(lane["first_1p5s_ratio"], 1.0, places=4)
            self.assertIs(lane["reached_last_riser_root_only"], False)
            self.assertIs(r2["lanes"][0]["reached_last_riser_root_only"], True)
            for forbidden in ("passed", "accepted", "above_90", "straight", "legacy"):
                self.assertNotIn(forbidden, lane)
                self.assertNotIn(forbidden, r1["summary"])
            after_files = {str(p): p.read_bytes() for p in sorted(d1.iterdir())}
            self.assertEqual(before_files, after_files)


if __name__ == "__main__":
    unittest.main(verbosity=2)
