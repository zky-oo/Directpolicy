"""CPU unit tests for R8 bc_data.py using temporary synthetic data only."""
import hashlib
import json
from pathlib import Path
import shutil
import sys
import tempfile
import unittest

import numpy as np

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

import bc_data  # noqa: E402
from bc_data import BCData, STATE_DIM, ACTION_DIM, FUTURE_DIM, HISTORY, HORIZON, PM_H, PM_W  # noqa: E402


def _make_run(root, split, name, seed, scenario, T=48, N=2, dead=None, future_avail=False):
    rd = Path(root) / split / name
    rd.mkdir(parents=True)
    rng = np.random.default_rng(seed + 1000)
    bc = dict(format="r8_teacher_bc_v1", split=split, seed=seed, scenario=scenario,
              teacher_sha256="a" * 64, student_executed=0, cfg_mode="off",
              full_stick=True, n=N, steps=T, stats={"survived": [True] * N})
    (rd / "bc.json").write_text(json.dumps(bc), encoding="utf-8")

    live = np.ones((T, N), dtype=np.bool_)
    if dead is not None:
        live[dead[0], dead[1]] = False
    state = np.zeros((T, N, STATE_DIM), np.float32)
    state += rng.normal(0.0, 0.1, size=(T, N, STATE_DIM)).astype(np.float32)
    state[:, :, 61:64] = rng.normal(5.0, 2.0, size=(T, N, 3)).astype(np.float32)
    if split == "val":
        state[:, :, :30] += 1000.0
    root13 = np.zeros((T, N, 13), np.float32)
    root13[:, :, 0] = np.linspace(0, T * 0.01, T)[:, None]
    root13[:, :, 1] = np.arange(N)[None, :] * 0.3
    root13[:, :, 2] = 0.9
    root13[:, :, 3:7] = np.array([0.0, 0.0, 0.0, 1.0], np.float32)
    root13[:, :, 7:10] = 0.5
    root13[:, :, 10:13] = 0.1
    post = root13.copy()
    root13[:, :, 0] += rng.normal(0, 0.001, size=(T, N)).astype(np.float32)
    post[:, :, 0] = root13[:, :, 0] + 0.01

    cmd = np.zeros((T, N, 3), np.float32)
    cmd[:, :, 0] = 0.55
    if scenario == "turn":
        cmd[:, :, 2] = 0.3
    if scenario == "straight":
        cmd[:15, :, :] = 0.0
    req = cmd.copy()
    teacher_target = rng.normal(0.0, 0.2, size=(T, N, ACTION_DIM)).astype(np.float32)
    teacher_cmd = cmd.copy()
    slots = np.zeros((T, N, 4), np.float32)
    age = np.zeros((T, N, 4), np.float32)
    for t in range(T):
        for off in range(4):
            tt = max(0, t - (3 - off))
            slots[t, :, off] = tt * bc_data.DT
            age[t, :, off] = t * bc_data.DT - tt * bc_data.DT
    odom = np.zeros((T, N, 2), np.float32)
    odom[:, :, 0] = np.arange(T)[:, None] * 0.01
    odom[:, :, 1] = np.arange(N)[None, :] * 0.1
    estimate = np.zeros((T, N), np.float32)
    floor = np.zeros((T, N), np.float32)
    force = np.full((T, N, 4), 20.0, np.float32)
    feet = rng.normal(0.0, 0.05, size=(T, N, 2, 3)).astype(np.float32)
    ready = np.ones((T, N), dtype=np.bool_)
    body_pos = rng.normal(0.0, 0.2, size=(T, N, 30, 3)).astype(np.float32)
    body_lin_vel = rng.normal(0.0, 0.1, size=(T, N, 30, 3)).astype(np.float32)
    foot_rot = np.zeros((T, N, 2, 6), np.float32)
    foot_rot[..., 0] = 1.0
    foot_rot[..., 4] = 1.0
    foot_contact = np.zeros((T, N, 4), np.float32)
    foot_contact[:, :, 0] = 1.0
    foot_contact[:, :, 3] = (np.arange(T)[:, None] % 2).astype(np.float32)

    np.savez_compressed(
        rd / "ticks.npz",
        state=state, root=root13, cmd=cmd, req=req, live=live,
        teacher_target=teacher_target, teacher_cmd=teacher_cmd,
        slots=slots, age=age, odom=odom, estimate=estimate, floor=floor,
        force=force, feet=feet, ready=ready, post=post,
        body_pos=body_pos, body_lin_vel=body_lin_vel,
        foot_sole_rot=foot_rot, foot_contact=foot_contact,
    )
    sensors = dict(upper=np.arange(14, dtype=np.float32) / 14.0)
    for i in range(N):
        depth = np.full((T, PM_H, PM_W), 1000, dtype=np.uint16)
        valid = np.ones((T, PM_H, PM_W), dtype=np.bool_)
        times = (np.arange(T, dtype=np.float64) * bc_data.DT)
        avail = times.copy()
        if future_avail and i == 0:
            avail = avail + 1.0
        K = np.tile(np.array([70.0, 70.0, 47.5, 26.5], np.float32), (T, 1))
        suffix = "_" + str(i)
        sensors["depth" + suffix] = depth
        sensors["depth_valid" + suffix] = valid
        sensors["depth_time" + suffix] = times
        sensors["depth_available_time" + suffix] = avail
        sensors["depth_intrinsics" + suffix] = K
    np.savez_compressed(rd / "sensors.npz", **sensors)
    return rd


def _make_root(tmp, dead=None, future_avail=False):
    root = Path(tmp)
    _make_run(root, "train", "train_straight", 11, "straight", dead=dead)
    _make_run(root, "train", "train_turn", 12, "turn")
    _make_run(root, "val", "val_straight", 21, "straight", future_avail=future_avail)
    return root


class TestBCData(unittest.TestCase):
    def test_normalizer_train_only_and_shapes(self):
        with tempfile.TemporaryDirectory() as td:
            root = _make_root(td)
            # A pre-existing file named normalizer.json must never be reused.
            (root / "normalizer.json").write_text(json.dumps({
                "format": "old", "fit_split": "train", "fit_episode_ids": ["old"],
                "fit_seeds": [999], "fields": {"state": {"mean": [999.0]}}
            }), encoding="utf-8")
            data = BCData(root)
            self.assertTrue(data.norm_path.is_file())
            norm = json.loads(data.norm_path.read_text())
            self.assertEqual(norm["fit_split"], "train")
            self.assertEqual(norm["fit_episode_ids"], ["train_straight", "train_turn"])
            self.assertEqual(norm["fit_seeds"], [11, 12])
            for key, dim in (("state", STATE_DIM), ("command", 3),
                             ("action", ACTION_DIM), ("future_state", FUTURE_DIM)):
                f = norm["fields"][key]
                self.assertEqual(len(f["mean"]), dim)
                self.assertEqual(len(f["std"]), dim)
                self.assertTrue(np.isfinite(f["mean"]).all())
                self.assertTrue(np.isfinite(f["std"]).all())
                self.assertGreater(f["count"], 0)
            # Val raw state mean is ~1000, train ~0: stats must not absorb val.
            self.assertLess(abs(np.mean(norm["fields"]["state"]["mean"][:30])), 5.0)
            self.assertGreater(abs(float(np.mean(np.array(norm["fields"]["state"]["mean"][:30])))), 0.0)
            contact_mean = np.asarray(norm["fields"]["future_state"]["mean"])[192:196]
            contact_std = np.asarray(norm["fields"]["future_state"]["std"])[192:196]
            np.testing.assert_array_equal(contact_mean, np.zeros(4))
            np.testing.assert_array_equal(contact_std, np.ones(4))

            rng = np.random.default_rng(3)
            obs, action = data.batch(8, "train", rng)
            self.assertEqual(sorted(obs), sorted([
                "state", "base_velocity_valid", "command", "upper_reference",
                "pointmap", "depth_age"]))
            self.assertEqual(obs["state"].shape, (8, HISTORY, STATE_DIM))
            self.assertEqual(obs["command"].shape, (8, HISTORY, 3))
            self.assertEqual(obs["upper_reference"].shape, (8, HISTORY, 15))
            self.assertEqual(obs["base_velocity_valid"].shape, (8, HISTORY))
            self.assertEqual(obs["base_velocity_valid"].dtype, np.bool_)
            self.assertEqual(obs["pointmap"].shape, (8, 4, 4, PM_H, PM_W))
            self.assertEqual(obs["depth_age"].shape, (8, 4))
            self.assertEqual(action.shape, (8, HORIZON, ACTION_DIM))
            self.assertEqual(action.dtype, np.float32)
            for k, v in obs.items():
                self.assertTrue(v.flags.c_contiguous)
                self.assertTrue(np.isfinite(v).all())
            self.assertTrue(action.flags.c_contiguous)
            # Masked state channels are independent of raw values and stats are fitted after mask.
            self.assertTrue(np.allclose(np.asarray(norm["fields"]["state"]["mean"][61:64]), 0.0))
            self.assertTrue(np.allclose(np.asarray(norm["fields"]["state"]["std"][61:64]), 1.0))
            expect = (0.0 - data.mean_state[61:64]) / data.std_state[61:64]
            np.testing.assert_allclose(
                obs["state"][:, :, 61:64],
                np.broadcast_to(expect[None, None, :], (8, HISTORY, 3)), atol=1e-5)
            self.assertTrue(np.allclose(expect, 0.0))
            # Pointmap has valid returns and finite values.
            self.assertGreater(float(obs["pointmap"][..., 3, :, :].sum()), 0.0)

            sup = data.supervised(4, "val", np.random.default_rng(4))
            self.assertEqual(sorted(sup), ["action", "future_state", "obs"])
            self.assertEqual(sup["future_state"].shape, (4, HORIZON, FUTURE_DIM))
            self.assertEqual(sup["future_state"].dtype, np.float32)
            c = sup["future_state"][..., 192:196]
            self.assertTrue(np.all((c == 0.0) | (c == 1.0)))

    def test_qualification_live_window_and_pools(self):
        with tempfile.TemporaryDirectory() as td:
            root = _make_root(td, dead=(20, 0))
            data = BCData(root)
            # T=48 -> anchors t=9..27 (19); dead tick covers all windows in env 0.
            self.assertEqual(data._splits["train"]["n"], 19 + 19 * 2)
            self.assertEqual(data._splits["val"]["n"], 19 * 2)
            pools = data._splits["train"]["pools"]
            self.assertGreater(len(pools["stop_go"]), 0)
            self.assertGreater(len(pools["turn"]), 0)
            self.assertGreater(len(pools["straight"]), 0)
            # A dead window must never appear in selected indices.
            dead_list = np.flatnonzero((data._splits["train"]["env"] == 0) &
                                       (data._splits["train"]["run_idx"] == 0))
            self.assertEqual(len(dead_list), 0)
            # Every pool is represented in a sufficiently large batch.
            rng = np.random.default_rng(8)
            for _ in range(4):
                ri, ts, es = data._draw(6, "train", rng)
                self.assertEqual(len(ri), 6)
                # decode pools through masks
                ids = np.flatnonzero(
                    (data._splits["train"]["run_idx"] == ri[0]) &
                    (data._splits["train"]["t"] == ts[0]) &
                    (data._splits["train"]["env"] == es[0]))
                self.assertGreaterEqual(len(ids), 1)

    def test_future_contact_and_indexing(self):
        with tempfile.TemporaryDirectory() as td:
            root = _make_root(td)
            data = BCData(root)
            rng = np.random.default_rng(9)
            ri, ts, es = data._draw(3, "train", rng)
            fut = data._future_normalized_for_samples(ri, ts, es)
            self.assertEqual(fut.shape, (3, HORIZON, FUTURE_DIM))
            for j in range(3):
                run = data._run_data[int(ri[j])]
                raw_contact = run.ticks["foot_contact"][int(ts[j]) + 1:int(ts[j]) + 1 + HORIZON,
                                                        int(es[j])]
                np.testing.assert_array_equal(fut[j, :, 192:196], raw_contact.astype(np.float32))
            # Future-state continuous dimensions are normalized, contacts are raw.
            self.assertTrue(np.isfinite(fut[..., :192]).all())
            self.assertTrue(np.isfinite(fut[..., 196:]).all())
            self.assertTrue(np.all((fut[..., 192:196] == 0) | (fut[..., 192:196] == 1)))

    def test_upstream_helpers_and_slot_cache(self):
        with tempfile.TemporaryDirectory() as td:
            root = _make_root(td)
            data = BCData(root)
            self.assertEqual(bc_data.depth_to_pointmap_np.__module__, "pointmap_3d")
            self.assertEqual(bc_data.align_np.__module__, "pointmap_sparse")
            self.assertTrue(Path(data.camera_path).is_file())
            rng = np.random.default_rng(10)
            ri, ts, es = data._draw(1, "train", rng)
            calls = []
            original = bc_data.depth_to_pointmap_np

            def counted(*args, **kwargs):
                calls.append(1)
                return original(*args, **kwargs)

            bc_data.depth_to_pointmap_np = counted
            try:
                obs1 = data._obs_for_samples(ri, ts, es)
                first = len(calls)
                obs2 = data._obs_for_samples(ri, ts, es)
                second = len(calls)
            finally:
                bc_data.depth_to_pointmap_np = original
            self.assertGreater(first, 0)
            self.assertEqual(second, first)
            np.testing.assert_array_equal(obs1["pointmap"], obs2["pointmap"])
            self.assertTrue(np.isfinite(obs1["pointmap"]).all())
            self.assertGreater(float(obs1["pointmap"][..., 3, :, :].sum()), 0.0)

    def test_restart_and_turn_classification(self):
        # Synthetic original request: zero -> full stick at k=60, manual yaw 20..30.
        T, N = 100, 2
        req = np.zeros((T, N, 3), np.float32)
        req[60:, :, 0] = 0.55
        req[20:31, :, 2] = 0.30
        ts = np.arange(9, T - 20, dtype=np.int64)
        e0 = np.zeros(len(ts), dtype=np.int64)
        stop_go, turn, straight = BCData._classify_anchors(req, ts, e0)
        by_t = dict(zip(ts.tolist(), zip(stop_go.tolist(), turn.tolist(), straight.tolist())))
        for k in range(60, 69):
            self.assertTrue(by_t[k][0], k)
            self.assertFalse(by_t[k][1], k)
        self.assertFalse(by_t[69][0])
        self.assertFalse(by_t[50][0])
        for k in range(20, 31):
            self.assertTrue(by_t[k][1], k)
        self.assertFalse(by_t[50][1])
        self.assertTrue(by_t[50][2])
        # Real R7-v2 stop/turn request regression (uses bc_scene.requests if available).
        real_dirs = [
            HERE.parent.parent / "2026-12-16" / "agy-unitree-g1-sim2real-dr-finetuning" / "outputs" / "R7-v2",
            Path("/Users/zky/Documents/Codex/2026-12-16/agy-unitree-g1-sim2real-dr-finetuning/outputs/R7-v2"),
        ]
        real = next((p for p in real_dirs if (p / "commands.npz").is_file()), None)
        if real is None:
            self.skipTest("real R7-v2 commands.npz not available")
        import bc_scene
        old = getattr(bc_scene, "OLD_COMMAND_DIR", None)
        try:
            bc_scene.OLD_COMMAND_DIR = real
            rreq = bc_scene.requests("turn")
        finally:
            if old is not None:
                bc_scene.OLD_COMMAND_DIR = old
        self.assertLessEqual(abs(float(rreq[459, 0])), 1e-4)
        self.assertGreaterEqual(float(rreq[460, 0]), 0.55 - 1e-3)
        rr = rreq[:, None, :]
        rts = np.arange(9, rreq.shape[0] - 20, dtype=np.int64)
        re = np.zeros(len(rts), dtype=np.int64)
        rs, rt, _ = BCData._classify_anchors(rr, rts, re)
        rmap = dict(zip(rts.tolist(), zip(rs.tolist(), rt.tolist())))
        for k in range(460, 469):
            self.assertTrue(rmap[k][0], k)
            self.assertFalse(rmap[k][1], k)
        for k in (469, 500, 720):
            self.assertFalse(rmap[k][0], k)
            self.assertFalse(rmap[k][1], k)
        self.assertTrue(rmap[150][1])
        self.assertFalse(rmap[500][1])
        self.assertFalse(rmap[720][1])

    def test_train_sampling_ratios_and_val_natural(self):
        with tempfile.TemporaryDirectory() as td:
            root = _make_root(td)
            data = BCData(root)
            d = data._splits["train"]
            rng = np.random.default_rng(11)
            B = 3000
            ri, ts, es = data._draw(B, "train", rng)
            ids = np.empty(B, np.int64)
            for j in range(B):
                hit = np.flatnonzero((d["run_idx"] == ri[j]) & (d["t"] == ts[j]) & (d["env"] == es[j]))
                ids[j] = int(hit[0])
            is_stop = np.isin(ids, d["pools"]["stop_go"])
            is_turn = np.isin(ids, d["pools"]["turn"])
            # Stop/turn are oversampled at 10% each, not forced to 1/3.
            self.assertGreater(is_stop.mean(), 0.06)
            self.assertLess(is_stop.mean(), 0.35)
            self.assertGreater(is_turn.mean(), 0.06)
            # Val draws from all qualified samples uniformly (natural distribution).
            dv = data._splits["val"]
            rv, tv, ev = data._draw(4000, "val", np.random.default_rng(12))
            vids = np.empty(len(rv), np.int64)
            for j in range(len(rv)):
                hit = np.flatnonzero((dv["run_idx"] == rv[j]) & (dv["t"] == tv[j]) & (dv["env"] == ev[j]))
                vids[j] = int(hit[0])
            counts = np.bincount(vids, minlength=dv["n"])
            self.assertLess(counts.max() - counts.min(), 1000)

    def test_two_lane_supervised_pose_and_alignment(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            _make_run(root, "train", "align_train", 31, "straight", T=48, N=2)
            _make_run(root, "val", "align_val", 32, "straight", T=48, N=2)
            rd = root / "train" / "align_train"
            with np.load(rd / "ticks.npz") as z:
                ticks = {k: z[k].copy() for k in z.files}
            T, N = 48, 2
            odom = np.zeros((T, N, 2), np.float32)
            odom[:, 0, 0] = np.arange(T) * 0.01
            odom[:, 0, 1] = 0.05
            odom[:, 1, 0] = 1.5 + np.arange(T) * 0.02
            odom[:, 1, 1] = -0.40
            est = np.zeros((T, N), np.float32)
            est[:, 0] = np.arange(T) * 0.01
            est[:, 1] = -0.20 + np.arange(T) * 0.02
            flr = np.zeros((T, N), np.float32)
            flr[:, 0] = 0.10 + np.arange(T) * 0.001
            flr[:, 1] = 0.25 + np.arange(T) * 0.002
            ticks["odom"] = odom
            ticks["estimate"] = est
            ticks["floor"] = flr
            np.savez_compressed(rd / "ticks.npz", **ticks)
            with np.load(rd / "sensors.npz") as z:
                sensors = {k: z[k].copy() for k in z.files}
            for lane, base in ((0, 900), (1, 1200)):
                vals = base + np.arange(T, dtype=np.int32)[:, None, None] * 10
                sensors["depth_" + str(lane)] = np.broadcast_to(
                    vals, (T, PM_H, PM_W)).astype(np.uint16).copy()
                sensors["depth_valid_" + str(lane)] = np.ones((T, PM_H, PM_W), dtype=np.bool_)
            np.savez_compressed(rd / "sensors.npz", **sensors)

            data = BCData(root)
            # k=15 would be out of bounds as lane index on N=2; each lane returns its own pose.
            p0 = data._pad_pose(odom, 15, 0)
            p1 = data._pad_pose(odom, 15, 1)
            np.testing.assert_allclose(p0, [0.15, 0.05, 0.0], atol=1e-6)
            np.testing.assert_allclose(p1, [1.80, -0.40, 0.0], atol=1e-6)
            self.assertAlmostEqual(data._scalar_field(est, 15, 0), 0.15, places=6)
            self.assertAlmostEqual(data._scalar_field(est, 15, 1), 0.10, places=6)

            B = 64
            seed = 777
            ri, ts, es = data._draw(B, "train", np.random.default_rng(seed))
            sup = data.supervised(B, "train", np.random.default_rng(seed))
            self.assertEqual(sup["future_state"].shape, (B, HORIZON, FUTURE_DIM))
            self.assertTrue(set(es.tolist()) == {0, 1})
            run = data._run_data[0]
            checked = {}
            for j in range(B):
                e = int(es[j])
                if e in checked:
                    continue
                checked[e] = j
                t = int(ts[j])
                lane = run.lanes[e]
                slots = np.asarray(ticks["slots"][t, e], np.float64)
                raw_frames = []
                cap_pos = np.zeros((4, 3), np.float64)
                cap_yaw = np.zeros(4, np.float64)
                for s in range(4):
                    fi = int(np.flatnonzero(np.isclose(lane["depth_time"], slots[s], atol=1e-7))[0])
                    ftime = float(lane["depth_time"][fi])
                    ktick = int(round(ftime / bc_data.DT))
                    depth = np.asarray(lane["depth"][fi], np.float32) * 0.001
                    valid = np.asarray(lane["depth_valid"][fi], np.bool_)
                    k = np.asarray(lane["depth_intrinsics"])[fi]
                    raw_frames.append(bc_data.depth_to_pointmap_np(
                        depth, valid, k, np.zeros((2, 3), np.float32),
                        ticks["root"][ktick, e, 3:7], ticks["state"][ktick, e, :29],
                        camera=data.camera_path))
                    cap_pos[s] = [odom[ktick, e, 0], odom[ktick, e, 1], 0.0]
                    cap_yaw[s] = est[ktick, e]
                pos = np.array([odom[t, e, 0], odom[t, e, 1], 0.0], np.float64)
                ref = bc_data.align_np(np.stack(raw_frames), cap_pos, cap_yaw,
                                       pos, float(est[t, e]), float(flr[t, e]))
                np.testing.assert_allclose(sup["obs"]["pointmap"][j], ref, atol=1e-5, rtol=1e-5)
                # Using anchor tick for every capture pose is wrong (frame time matters).
                wrong_pos = pos[None, :].repeat(4, axis=0)
                wrong = bc_data.align_np(np.stack(raw_frames), wrong_pos,
                                         np.full(4, float(est[t, e])), pos,
                                         float(est[t, e]), float(flr[t, e]))
                self.assertFalse(np.allclose(ref, wrong, atol=1e-4))
            self.assertEqual(set(checked), {0, 1})
            self.assertFalse(np.allclose(
                sup["obs"]["pointmap"][checked[0]],
                sup["obs"]["pointmap"][checked[1]], atol=1e-4))

    def test_small_t_anchor_floor_and_draw_pairing(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            _make_run(root, "train", "small_train", 41, "straight", T=31, N=2)
            _make_run(root, "val", "small_val", 42, "straight", T=31, N=2)
            data = BCData(root)
            # T=31 -> only anchors t=9..10 (future up to t+20 <= 30).
            for split in ("train", "val"):
                d = data._splits[split]
                self.assertGreater(d["n"], 0)
                self.assertGreaterEqual(int(d["t"].min()), 9)
                self.assertLessEqual(int(d["t"].max()), 31 - 21)
            rng = np.random.default_rng(123)
            for _ in range(20):
                ri, ts, es = data._draw(8, "train", rng)
                d = data._splits["train"]
                for j in range(8):
                    self.assertTrue(np.any((d["run_idx"] == ri[j]) &
                                           (d["t"] == ts[j]) & (d["env"] == es[j])))
            sup = data.supervised(6, "train", np.random.default_rng(9))
            self.assertEqual(sup["action"].shape, (6, HORIZON, ACTION_DIM))
            self.assertEqual(sup["future_state"].shape, (6, HORIZON, FUTURE_DIM))
            self.assertTrue(np.isfinite(sup["obs"]["pointmap"]).all())

    def test_future_normalizer_covers_all_lanes(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            _make_run(root, "train", "lanes_train", 51, "straight", T=48, N=8)
            _make_run(root, "val", "lanes_val", 52, "straight", T=48, N=2)
            rd = root / "train" / "lanes_train"
            with np.load(rd / "ticks.npz") as z:
                ticks = {k: z[k].copy() for k in z.files}
            ticks["root"][:, :, 0:3] = 0.0
            envs = np.arange(8, dtype=np.float32)
            ticks["body_pos"][:, :, :, 0] = envs[None, :, None] * 10.0
            np.savez_compressed(rd / "ticks.npz", **ticks)

            old_limit = bc_data.FUTURE_FIT_LIMIT
            bc_data.FUTURE_FIT_LIMIT = 17
            try:
                data = BCData(root)
                d = data._splits["train"]
                p1 = data._future_fit_positions(0, d)
                p2 = data._future_fit_positions(0, d)
            finally:
                bc_data.FUTURE_FIT_LIMIT = old_limit
            np.testing.assert_array_equal(p1, p2)
            self.assertEqual(len(p1), 17)
            # Every lane must be covered; old flattened [::8] kept only lane 0.
            self.assertEqual(set(d["env"][p1].tolist()), set(range(8)))
            norm = json.loads(data.norm_path.read_text(encoding="utf-8"))
            fut_mean = norm["fields"]["future_state"]["mean"]
            fut_std = norm["fields"]["future_state"]["std"]
            # Lane values are 0,10,...,70; lane-0-only would give mean ~0.
            self.assertGreater(fut_mean[0], 20.0)
            self.assertGreater(fut_std[0], 10.0)

    def test_train_teacher_survived_excludes_failed_lane(self):
        with tempfile.TemporaryDirectory() as td:
            root = _make_root(td)
            rd = root / "train" / "train_straight"
            meta = json.loads((rd / "bc.json").read_text(encoding="utf-8"))
            meta["stats"]["survived"] = [True, False]
            (rd / "bc.json").write_text(json.dumps(meta), encoding="utf-8")
            tpath = rd / "ticks.npz"
            with np.load(tpath) as z:
                ticks = {k: z[k].copy() for k in z.files}
            ticks["state"][:, 1, :30] = 1000.0
            ticks["teacher_target"][:, 1, :] = 1000.0
            ticks["body_pos"][:, 1, :, 0] = 1000.0
            np.savez_compressed(tpath, **ticks)
            raw_sha = hashlib.sha256(tpath.read_bytes()).hexdigest()
            with np.load(tpath) as z:
                raw_live = z["live"].copy()
            data = BCData(root)
            # On-disk record stays untouched; only training memory is intersected with survived.
            self.assertEqual(hashlib.sha256(tpath.read_bytes()).hexdigest(), raw_sha)
            with np.load(tpath) as z:
                np.testing.assert_array_equal(z["live"], raw_live)
            self.assertTrue(raw_live.all())
            d = data._splits["train"]
            names = [r["name"] for r in data._runs]
            for ri, t, e in zip(d["run_idx"], d["t"], d["env"]):
                self.assertFalse(names[int(ri)] == "train_straight" and int(e) == 1)
            norm = json.loads(data.norm_path.read_text(encoding="utf-8"))
            self.assertLess(abs(float(norm["fields"]["state"]["mean"][0])), 5.0)
            self.assertLess(max(abs(float(v)) for v in norm["fields"]["action"]["mean"]), 5.0)
            self.assertLess(abs(float(norm["fields"]["future_state"]["mean"][0])), 5.0)

    def test_future_depth_is_rejected(self):
        with tempfile.TemporaryDirectory() as td:
            root = _make_root(td, future_avail=True)
            data = BCData(root)
            with self.assertRaises(ValueError):
                data.batch(4, "val", np.random.default_rng(1))

    def test_invalid_metadata_and_seed_leakage(self):
        with tempfile.TemporaryDirectory() as td:
            root = _make_root(td)
            p = root / "train" / "train_straight" / "bc.json"
            meta = json.loads(p.read_text())
            meta["format"] = "legacy"
            p.write_text(json.dumps(meta), encoding="utf-8")
            with self.assertRaises(ValueError):
                BCData(root)
        with tempfile.TemporaryDirectory() as td:
            root = _make_root(td)
            p = root / "val" / "val_straight" / "bc.json"
            meta = json.loads(p.read_text())
            meta["seed"] = 11
            p.write_text(json.dumps(meta), encoding="utf-8")
            with self.assertRaises(ValueError):
                BCData(root)
        with tempfile.TemporaryDirectory() as td:
            root = _make_root(td)
            tp = root / "train" / "train_straight" / "bc.json"
            tmeta = json.loads(tp.read_text())
            tmeta["terrain_seeds"] = [777]
            tp.write_text(json.dumps(tmeta), encoding="utf-8")
            vp = root / "val" / "val_straight" / "bc.json"
            vmeta = json.loads(vp.read_text())
            vmeta["terrain_seeds"] = [777]
            vp.write_text(json.dumps(vmeta), encoding="utf-8")
            with self.assertRaises(ValueError):
                BCData(root)
        with tempfile.TemporaryDirectory() as td:
            root = _make_root(td)
            zpath = root / "train" / "train_straight" / "ticks.npz"
            with np.load(zpath) as z:
                d = {k: z[k] for k in z.files if k not in ("body_pos",)}
            np.savez_compressed(zpath, **d)
            with self.assertRaises(ValueError):
                BCData(root)


if __name__ == "__main__":
    unittest.main(verbosity=2)
