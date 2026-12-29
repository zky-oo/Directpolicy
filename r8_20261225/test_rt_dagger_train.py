"""CPU tests for the P1/P2/P3/P3B/P4 classic DAgger training stack.

All tests run without a GPU. Dagger sampling tests use a synthetic but
contract-shaped BC fixture sized to the real 46-run schema, including the two
old turn batches whose protected restart windows must stay capped.
"""
from __future__ import annotations

import ast
import copy
import hashlib
import json
import os
import random
import shutil
import sys
import tempfile
import unittest
from collections import Counter
from pathlib import Path
from unittest import mock

import numpy as np
import torch

torch.set_num_threads(1)

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

import bc_data  # noqa: E402
import bc_train  # noqa: E402
import pointmap_cmdcfg  # noqa: E402
import rt_data  # noqa: E402
import rt_dagger_data  # noqa: E402
import rt_dagger_loss  # noqa: E402
import rt_dagger_sampling  # noqa: E402
import rt_dagger_scene  # noqa: E402
import rt_dagger_train  # noqa: E402
import rt_loss  # noqa: E402
import rt_sampling  # noqa: E402
import rt_scene  # noqa: E402


def _tmpdir(prefix):
    base = Path(tempfile.gettempdir()).resolve()
    return Path(tempfile.mkdtemp(prefix=prefix, dir=str(base)))


def _sha(path):
    return bc_train.file_sha256(Path(path))


# ---------------------------------------------------------------------------
# Sampling fixture (real BC-v2 schema size, synthetic arrays)
# ---------------------------------------------------------------------------

class _FakeRunData:
    def __init__(self, ticks):
        self.ticks = ticks


class _FakeBC:
    def __init__(self, runs, run_data, split):
        self._runs = runs
        self._run_data = run_data
        self._splits = {"train": split}


def _turn_req(T):
    req = np.zeros((T, 3), np.float32)
    req[100:168, 2] = -0.30
    req[130:415, 0] = 0.55
    req[301:378, 2] = -0.30
    req[415:420, 0] = [0.5, 0.4, 0.3, 0.2, 0.1]
    req[460:, 0] = 0.55
    return req


def _straight_req(T):
    req = np.zeros((T, 3), np.float32)
    req[30:, 0] = 0.55
    return req


def _make_sampling_bc(drop_old_tick=False, extra_jobs=()):
    runs, run_data = [], {}
    run_idx, ts, envs = [], [], []
    jobs = [j for j in rt_scene.jobs() if j["split"] == "train"]
    jobs.extend(extra_jobs)
    for ri, job in enumerate(jobs):
        scenario, n = job["scenario"], job["n"]
        T = 2100 if scenario == "straight" else 793
        if scenario == "straight":
            base = _straight_req(T)
        elif scenario == "turn":
            base = _turn_req(T)
        else:
            base = _straight_req(T)
        req = np.repeat(base[:, None, :], n, axis=1)
        if scenario in ("turn", "flat"):
            req[:, 1::2, 2] *= -1
        if drop_old_tick and job["seed"] == 82714000:
            req[468, :, 0] = 0.0
            req[468, :, 2] = 0.0
        runs.append({
            "name": "run{:02d}".format(ri), "scenario": scenario, "split": "train",
            "seed": job["seed"], "n": n, "variant": job["variant"],
            "delay_substeps": job["delay_substeps"], "dr": job["dr"],
        })
        run_data[ri] = _FakeRunData({"req": req})
        for e in range(n):
            tt = np.arange(9, T - 20, dtype=np.int64)
            run_idx.append(np.full(len(tt), ri, np.int32))
            ts.append(tt.astype(np.int32))
            envs.append(np.full(len(tt), e, np.int32))
    split = {
        "run_idx": np.concatenate(run_idx),
        "t": np.concatenate(ts),
        "env": np.concatenate(envs),
    }
    split["n"] = int(len(split["t"]))
    return _FakeBC(runs, run_data, split)


def _make_dagger_rows():
    rows = []
    # Straight: 32 lanes (16 L8 + 16 L4), enough capacity for every event.
    for lane in range(32):
        level = 8 if lane < 16 else 4
        digest = "straight_digest_{}".format(lane // 16)
        sub_lane = lane % 16
        T, b, e = 800, 50, 500
        for k in range(10, T):
            event, priority = rt_dagger_data.event_at("straight", level, k, b, e)
            rows.append(rt_dagger_data.Row(
                lane // 16, digest, sub_lane, k, "straight", level, 0, b, e, T,
                event, priority))
    # Turn: 16 batches x 8 lanes = 128 lanes covering the full 793-tick range.
    for bi in range(16):
        direction = bi % 2
        for lane in range(8):
            level = 6 + 2 * (lane % 2)
            digest = "turn_digest_{}".format(bi)
            for k in range(10, 793):
                event, priority = rt_dagger_data.event_at("turn", level, k, None, None)
                rows.append(rt_dagger_data.Row(
                    bi, digest, lane, k, "turn", level, direction, None, None, 793,
                    event, priority))
    return rows


class SamplingTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.data = _make_sampling_bc()
        cls.sampler = rt_sampling.Sampler(cls.data)
        cls.rows = _make_dagger_rows()
        cls.digests = ["bc-run-{:02d}".format(i) for i in range(len(cls.data._runs))]
        cls.plan = rt_dagger_sampling.Plan(cls.sampler, cls.rows, cls.digests, 123456)
        # Old turn runs are the two BC turn batches with n=32.
        old_runs = [ri for ri, run in enumerate(cls.data._runs)
                    if run["split"] == "train" and run["scenario"] == "turn"
                    and run["seed"] in (82714000, 82715000)]
        cls.old_run_indices = old_runs
        expected = []
        for ri in old_runs:
            for lane in range(cls.data._runs[ri]["n"]):
                for k in range(460, 469):
                    expected.append((cls.digests[ri], lane, k))
        cls.expected_keys = set(expected)

    def _expanded_stairs(self):
        return self.rows + [r._replace(digest="extra8") for r in self.rows
                            if r.motion == "straight" and r.level == 8]

    def _multiterrain_rows(self):
        rows = self._expanded_stairs()
        for terrain, levels in (("stairs_up", (2, 4, 6, 8)), ("low_platforms", (2, 4, 6, 8)),
                                ("stepping_stones_columns", range(1, 7))):
            for level in levels:
                for k in range(10, 2010):
                    event, priority = rt_dagger_data.event_at(
                        "native", level, k, None, None, terrain, 2010, 2100)
                    rows.append(rt_dagger_data.Row(99, terrain, level, k, "native", level, 0,
                                                   None, None, 2010, event, priority))
        return rows

    def test_legacy_four_segment_hashes(self):
        # Recorded before P3B with the same fixtures, row order and seed.
        self.assertEqual(self.plan.sha256,
                         "82f6aa53ae73c6f613be2e19dc13cdcf416c73a8bf7f8b718b77e7cb9d0e2892")
        plan = rt_dagger_sampling.Plan(self.sampler, self._expanded_stairs(), self.digests,
                                       123456, budget_profile="p2")
        self.assertEqual(plan.sha256,
                         "c14f97698436e4c81512696c1fd0c2871ce8fe27a96c623e1dd985a907115920")

    def test_p3b_budgets_caps_and_native_startup_filter(self):
        sampling = rt_dagger_sampling
        rows = self._multiterrain_rows()
        plan = sampling.Plan(self.sampler, rows, self.digests, 123456, budget_profile="p3b")
        self.assertEqual(plan.sha256,
                         "292f258c08519e82afa8924d113f8280717db4269aab3a4a2ad53a649395ab6c")
        self.assertEqual(plan.table.shape, (2000, 3, 87))
        self.assertEqual([seg["end"] for seg in plan.ledger], [500, 1000, 1500, 2000])
        self.assertEqual([sum(seg["old"][0]) for seg in plan.ledger], [80] * 4)
        direct, follower, touch = plan.exposure_totals
        self.assertEqual(len(direct), 576)
        self.assertEqual((direct.sum(), direct.max(), follower.sum()), (320, 1, 0))
        self.assertEqual((touch.sum(), touch.max()), (2880, 5))
        self.assertLessEqual(plan.max_d, 5)
        bc, follow, ids = plan.indices(0, 2000)
        self.assertEqual((len(bc), len(follow), len(ids)), (268800, 134400, 115200))
        self.assertEqual(Counter(rows[i].motion for i in ids),
                         {"straight": 43200, "turn": 43200, "native": 28800})
        self.assertEqual(Counter(rows[i].event for i in ids), sampling.BUDGET_PROFILES["p3b"][2])
        self.assertEqual(Counter(rows[i].terrain for i in ids if rows[i].motion == "native"),
                         {"stairs_up": 9600, "low_platforms": 9600, "stepping_stones_columns": 9600})
        self.assertFalse(any(rows[i].motion == "native" and rows[i].k < 30 for i in ids))
        self.assertTrue(any(rows[i].motion == "turn" and rows[i].k < 30 for i in ids))
        pools, _, _ = sampling.allocate_d(rows, "p3b")
        kept = {i for pool in pools.values() for i in pool}
        self.assertEqual(kept, {i for i, row in enumerate(rows) if row.motion != "native" or row.k >= 30})
        frozen = sampling.FrozenPlan(plan.table, plan.sha256, plan.index_sha256, plan.report())
        np.testing.assert_array_equal(frozen.batch(2000, 2)[3], plan.batch(2000, 2)[3])

    def test_p4_balanced_six_segments_with_extra_bc(self):
        extra = [dict(scenario=terrain, seed=89000000 + i * 1000, n=8, variant="normal",
                      delay_substeps=5, dr=True)
                 for i, terrain in enumerate(rt_dagger_train.EXTRA_BC_SCENARIOS * 6)]
        sampler = rt_sampling.Sampler(_make_sampling_bc(extra_jobs=extra))
        digests = self.digests + ["extra-{}".format(i) for i in range(18)]
        rows = self._multiterrain_rows()
        # Add enough L4 exits and complete restarts to meet P4 without transfers.
        rows += [r._replace(digest="more-" + r.digest) for r in self.rows
                 if (r.motion == "straight" and r.level == 4)
                 or (r.motion == "turn" and r.run < 4)]
        plan = rt_dagger_sampling.Plan(sampler, rows, digests, 123456, budget_profile="p4")
        self.assertEqual(plan.table.shape, (3000, 3, 87))
        self.assertEqual([s["end"] for s in plan.ledger], list(range(500, 3001, 500)))
        self.assertEqual([sum(s["old"][0]) for s in plan.ledger], [54, 54, 53, 53, 53, 53])
        self.assertEqual(set(plan.bc.keys), self.expected_keys)
        direct, follower, touch = plan.exposure_totals
        self.assertEqual((direct.sum(), direct.max(), follower.sum()), (320, 1, 0))
        self.assertEqual((touch.sum(), touch.max()), (2880, 5))
        self.assertLessEqual(plan.max_d, 5)
        bc, follow, ids = plan.indices(0, 3000)
        self.assertEqual((len(bc), len(follow), len(ids)), (403200, 201600, 172800))
        self.assertEqual(len(set(sampler.run_idx[bc]) - set(range(38))), 18)
        self.assertEqual(Counter(rows[i].motion for i in ids),
                         {"straight": 64800, "turn": 64800, "native": 43200})
        self.assertEqual(Counter(rows[i].event for i in ids), rt_dagger_sampling.BUDGET_PROFILES["p4"][2])
        self.assertFalse(any(rows[i].motion == "native" and rows[i].k < 30 for i in ids))
        for seg in plan.ledger:
            self.assertEqual((seg["bc"], seg["pairs"], seg["d"]), (67200, 33600, 28800))
            self.assertEqual(sum(seg["d_events"][k] for k in rt_dagger_sampling.STRAIGHT_P4), 10800)
            self.assertEqual(sum(seg["d_events"][k] for k in rt_dagger_sampling.TURN_P4), 10800)
        with self.assertRaisesRegex(ValueError, "capacity gate"):
            rt_dagger_sampling.allocate_d([r for r in rows if r.event != "t460"], "p4")

    def test_p3_global_schedule_ledger_and_caps(self):
        sampling = rt_dagger_sampling
        rows = self._multiterrain_rows()
        plan = sampling.Plan(self.sampler, rows, self.digests, 123456, budget_profile="p3")
        self.assertEqual(plan.sha256,
                         "fc16b63b5fc6a0ce42d67941f39faabed1613d0faa4ffa8e7d476ec4a8e0e135")
        self.assertEqual(plan.table.shape, (3000, 3, 87))
        self.assertEqual(len(plan.ledger), 6)
        self.assertEqual([sum(seg["old"][0]) for seg in plan.ledger], [54, 54, 53, 53, 53, 53])
        direct, followers, touches = plan.exposure_totals
        self.assertEqual((direct.sum(), direct.max(), followers.sum()), (320, 1, 0))
        self.assertEqual((touches.sum(), touches.max()), (2880, 5))
        self.assertLessEqual(plan.max_d, 5)
        bc, follow, ids = plan.indices(0, 3000)
        self.assertEqual((len(bc), len(follow), len(ids)), (403200, 201600, 172800))
        self.assertEqual(Counter(rows[i].event for i in ids), sampling.BUDGET_PROFILES["p3"][2])
        self.assertEqual(Counter(rows[i].motion for i in ids),
                         {"straight": 43200, "turn": 51840, "native": 77760})
        frozen = sampling.FrozenPlan(plan.table, plan.sha256, plan.index_sha256, plan.report())
        for segment in range(6):
            start = segment * 500
            per_rank = [dict(bc=[], follow=[], d=[]) for _ in range(3)]
            for step in range(start + 1, start + 501):
                for rank, actual in enumerate(per_rank):
                    anchors, _, pairs, d = frozen.batch(step, rank)
                    actual["bc"].append(anchors)
                    actual["follow"].append(pairs)
                    actual["d"].append(d)
            verified = rt_dagger_train.verify_segment_ledger(plan, segment, per_rank)
            self.assertEqual(Counter(rows[i].terrain for i in verified["d_ids"]),
                             {"stairs_down": 15840, "stairs_up": 4320, "low_platforms": 4320,
                              "stepping_stones_columns": 4320})
        with self.assertRaises(ValueError):
            frozen.batch(3001, 0)
        self.assertEqual(rt_dagger_train._prefix_ledger(plan, 3000)["d_total"], 172800)
        # Force a high-to-low transfer despite ample capacity on the other terrains.
        sparse = [r for r in rows if r.event != "up_high" or r.k < 1810]
        _, _, report = sampling.allocate_d(sparse, "p3")
        transfers = report["transfers"]
        self.assertTrue(any(a[0] == "up_high" and b[0] == "up_low" for a, b, _ in transfers))
        self.assertTrue(all(sampling._family(a[0]) == sampling._family(b[0])
                            for a, b, _ in transfers))
        with self.assertRaisesRegex(ValueError, "capacity gate"):
            sampling.allocate_d([r for r in sparse if r.event != "up_low"], "p3")
        with self.assertRaisesRegex(ValueError, "cross-terrain"):
            sampling._nearness(("up_high", 6, 0), ("lp_high", 6, 0))

    def test_exact_protected_keys_and_cap_ledger(self):
        bc = self.plan.bc
        self.assertEqual(len(bc.keys), 576)
        self.assertEqual(len(set(bc.keys)), 576)
        self.assertEqual(set(bc.keys), self.expected_keys)
        self.assertEqual(int(self.plan.exposure_totals[0].sum()), 320)
        self.assertEqual(int(self.plan.exposure_totals[1].sum()), 0)
        self.assertEqual(int(self.plan.exposure_totals[2].sum()), 2880)
        self.assertEqual(int(self.plan.exposure_totals[0].max()), 1)
        self.assertEqual(int(self.plan.exposure_totals[2].max()), 5)
        self.assertLessEqual(int(self.plan.max_d), 5)
        # 320 distinct direct keys: k in {460,462,464,466,468}, once per lane.
        direct = self.plan.exposure_totals[0].reshape(64, 9)
        lane_counts = direct.reshape(64, 9).sum(axis=1)
        self.assertTrue(np.all(lane_counts == 5))
        matrix = self.plan.exposure_totals[0].reshape(64, 9)
        for lane in range(64):
            self.assertTrue(np.all(matrix[lane, ::2] == 1))
            self.assertTrue(np.all(matrix[lane, 1::2] == 0))
        # Four 500-step segments each expose exactly 80 direct keys and 720 touches.
        for entry in self.plan.ledger:
            old = np.asarray(entry["old"], dtype=np.int64)
            self.assertEqual(old.shape, (3, 576))
            self.assertEqual(int(old[0].sum()), 80)
            self.assertEqual(int(old[1].sum()), 0)
            self.assertEqual(int(old[2].sum()), 720)
            self.assertLessEqual(int(old[2].max()), 2)
        self.assertEqual(len(self.plan.ledger), 4)

    def test_bc_windows_forbid_old_restart_zone(self):
        bc = self.plan.bc
        s = bc.s
        for seg in range(4):
            lo, hi = seg * 500, (seg + 1) * 500
            block = self.plan.table[lo:hi]
            for step_offset in range(block.shape[0]):
                cyc = rt_dagger_sampling.CYCLE[(lo + step_offset) % 5]
                b, m = cyc[0], cyc[2]
                for rank in range(block.shape[1]):
                    row = block[step_offset, rank]
                    for pos, idx in enumerate(row[:b]):
                        idx = int(idx)
                        if not bc.old[idx]:
                            continue
                        key = bc.key(idx)
                        if pos < m:
                            self.assertTrue(bc.pair_ok[idx],
                                            "old pair anchor intersects protected window")
                        else:
                            self.assertTrue(bc.single_ok[idx] or key in self.expected_keys)
                    for idx in row[64:64 + m]:
                        idx = int(idx)
                        if bc.old[idx]:
                            t = int(s.t[idx])
                            self.assertFalse(460 <= t <= 468,
                                             "old follower enters restart ticks")
        # Explicitly verify forbidden anchor ranges.
        old_ids = np.flatnonzero(bc.old)
        self.assertGreater(len(old_ids), 0)
        for idx in old_ids:
            t = int(s.t[idx])
            if 440 <= t <= 477:
                self.assertFalse(bc.single_ok[idx])
            if 439 <= t <= 477:
                self.assertFalse(bc.pair_ok[idx])

    def test_old_key_count_fail_closed(self):
        broken = _make_sampling_bc(drop_old_tick=True)
        sampler = rt_sampling.Sampler(broken)
        with self.assertRaises(ValueError):
            rt_dagger_sampling.BCIndex(sampler, self.digests)

    def test_exposure_cap_fail_closed(self):
        good = np.zeros((3, 576), dtype=np.int64)
        good[0, :320] = 1
        good[2, :] = 5
        rt_dagger_sampling.check_exposure(good)
        duplicate = good.copy()
        duplicate[0, 0] = 2
        with self.assertRaises(ValueError):
            rt_dagger_sampling.check_exposure(duplicate)
        follower = good.copy()
        follower[1, 0] = 1
        with self.assertRaises(ValueError):
            rt_dagger_sampling.check_exposure(follower)
        overflow = good.copy()
        overflow[2, 0] = 6
        with self.assertRaises(ValueError):
            rt_dagger_sampling.check_exposure(overflow)
        total = good.copy()
        total[2, 1] += 1
        with self.assertRaises(ValueError):
            rt_dagger_sampling.check_exposure(total)

    def test_d_capacity_gate_fail_closed(self):
        tiny = [rt_dagger_data.Row(0, "x", 0, 10, "straight", 8, 0, 5, 50, 793,
                                   "approach", 2)]
        with self.assertRaises(ValueError):
            rt_dagger_sampling.allocate_d(tiny)

    def test_frozen_plan_matches_and_detects_digest_drift(self):
        table = self.plan.table.copy()
        report = rt_dagger_train._json_safe(self.plan.report())
        frozen = rt_dagger_sampling.FrozenPlan(
            table, self.plan.sha256, self.plan.index_sha256, report)
        self.assertFalse(frozen.table.flags.writeable)
        for step in (1, 2, 5, 500, 1000, 2000):
            for rank in range(3):
                a = self.plan.batch(step, rank)
                b = frozen.batch(step, rank)
                for x, y in zip(a, b):
                    np.testing.assert_array_equal(x, y)
        self.assertEqual(frozen.prefix(2000), self.plan.prefix(2000))
        bad = copy.deepcopy(report)
        bad["sha256"] = "0" * 64
        with self.assertRaises(ValueError):
            rt_dagger_sampling.FrozenPlan(
                table, self.plan.sha256, self.plan.index_sha256, bad)

    def test_segment_ledger_verifies_actual_rank_slices(self):
        per_rank = [{"bc": [], "follow": [], "d": []} for _ in range(3)]
        for step in range(1, 501):
            for rank in range(3):
                row_bc, _, row_follow, row_d = self.plan.batch(step, rank)
                per_rank[rank]["bc"].append(row_bc)
                per_rank[rank]["follow"].append(row_follow)
                per_rank[rank]["d"].append(row_d)
        # _gather_object returns one entry per rank, each with arrays per step.
        per_rank_packed = [
            {k: [np.asarray(x, dtype=np.int64) for x in per_rank[r][k]] for k in ("bc", "follow", "d")}
            for r in range(3)
        ]
        out = rt_dagger_train.verify_segment_ledger(self.plan, 0, per_rank_packed)
        self.assertEqual(out["segment"], 0)
        self.assertEqual(out["bc_primary"], 67200)
        self.assertEqual(out["bc_followers"], 33600)
        self.assertEqual(out["d_anchors"], 28800)
        drifted = copy.deepcopy(per_rank_packed)
        drifted[1]["d"][0] = drifted[1]["d"][0].copy()
        drifted[1]["d"][0][0] = drifted[1]["d"][0][0] + 1
        with self.assertRaises(ValueError):
            rt_dagger_train.verify_segment_ledger(self.plan, 0, drifted)

    def test_final_step_duplicate_d_anchor_partitions_cleanly(self):
        segments = []
        for seg in range(4):
            ids = self.plan.indices(seg * 500, (seg + 1) * 500)[2]
            segments.append(np.array(ids, dtype=np.int64))
        arr = segments[0].copy()
        bounds = rt_dagger_sampling._segment_slices(len(arr))
        last_start, last_end = bounds[-1]
        last_counts = Counter(arr[last_start:last_end].tolist())
        earlier = set(arr[:last_start].tolist())
        common = sorted(k for k in last_counts if k in earlier)
        self.assertTrue(common)
        dup_key = common[0]
        prev_pos = int(np.flatnonzero(arr[:last_start] == dup_key)[0])
        other_pos = int(np.flatnonzero(arr[last_start:last_end] != dup_key)[0]) + last_start
        arr[prev_pos], arr[other_pos] = arr[other_pos], arr[prev_pos]
        self.assertGreaterEqual(max(Counter(arr[last_start:last_end].tolist()).values()), 2)
        before = Counter(arr.tolist())
        partitioned = arr.copy()
        rt_dagger_sampling._partition_segment_d(partitioned)
        self.assertEqual(Counter(partitioned.tolist()), before)
        self.assertLessEqual(max(Counter(partitioned.tolist()).values()), 5)
        for start, end in bounds:
            self.assertEqual(len(set(partitioned[start:end].tolist())), end - start)
        segments[0] = arr
        with mock.patch.object(rt_dagger_sampling, "d_segments",
                               return_value=(segments, self.plan.capacity)):
            rebuilt = rt_dagger_sampling.Plan(
                self.sampler, self.rows, self.digests, 123456)
        np.testing.assert_array_equal(rebuilt.d_counts, self.plan.d_counts)
        self.assertLessEqual(int(rebuilt.max_d), 5)


# ---------------------------------------------------------------------------
# DaggerData synthetic on-disk batch
# ---------------------------------------------------------------------------

def _normalizer_fields():
    fields = {}
    for key, size in (("state", 114), ("command", 3), ("action", 29), ("future_state", 208)):
        fields[key] = {
            "mean": [0.0] * size,
            "std": [2.0 if key == "action" else 1.0] * size,
        }
    return fields


def _floor_obs_digest(ticks, norm_fields, upper, slots, lane_zero_frames=None):
    state = ticks["state"]
    cmd = ticks["cmd"]
    mean_s = np.asarray(norm_fields["state"]["mean"], np.float32)
    std_s = np.asarray(norm_fields["state"]["std"], np.float32)
    mean_c = np.asarray(norm_fields["command"]["mean"], np.float32)
    std_c = np.asarray(norm_fields["command"]["std"], np.float32)
    from pointmap_sparse import align_np
    for lane in range(state.shape[1]):
        for t in np.flatnonzero(ticks["valid_row"][:, lane]):
            ids = slots[t, lane].astype(np.int64)
            frames = (lane_zero_frames[ids] if lane == 0 and lane_zero_frames is not None
                      else np.zeros((4, 4, 54, 96), np.float32))
            pm = align_np(frames, ticks["odom"][ids, lane], ticks["estimate"][ids, lane],
                          ticks["odom"][t, lane], ticks["estimate"][t, lane],
                          ticks["floor"][t, lane])
            st = state[t - 9:t + 1, lane].astype(np.float32).copy()
            st[:, 61:64] = 0.0
            cm = cmd[t - 9:t + 1, lane].astype(np.float32)
            obs = {
                "state": (st - mean_s) / std_s,
                "base_velocity_valid": np.zeros(10, bool),
                "command": (cm - mean_c) / std_c,
                "upper_reference": upper,
                "pointmap": pm.astype(np.float32),
                "depth_age": ticks["age"][t, lane].astype(np.float32),
            }
            ticks["obs_digest"][t, lane] = rt_dagger_data.observation_digest(obs)


def _make_dagger_fixture(base, *, future=False, bad_valid_row=False, native_job=None, turn_job=None):
    """Create one valid or intentionally broken turn or native batch under base."""
    base = Path(base)
    base.mkdir(parents=True, exist_ok=True)
    norm = base / "bc" / "normalizer.json"
    norm.parent.mkdir(parents=True, exist_ok=True)
    fields = _normalizer_fields()
    norm.write_text(json.dumps({"format": "test_normalizer", "fields": fields}))
    norm_sha = _sha(norm)
    root = base / "dagger"
    p3_job = native_job or turn_job
    job = p3_job or next(j for j in rt_dagger_scene.jobs("train") if j["seed"] == 83200000)
    native = job["motion"] == "native"
    prefix = job["terrain"] if native else job["motion"]
    batch = root / "train" / "{}-{}-0123456789".format(prefix, job["seed"])
    batch.mkdir(parents=True, exist_ok=True)
    T, N, kfail = job["ticks"], job["n"], 90 if p3_job else 15
    rng = np.random.default_rng(7)
    k = np.arange(T)[:, None]
    lanes = np.arange(N)[None, :]
    survived_col = lanes == 1
    fail_col = np.where(survived_col, T, kfail)
    pre_live = np.where(survived_col, True, k <= kfail)
    bad_post = np.zeros((T, N), bool)
    for lane in range(N):
        if lane != 1:
            bad_post[kfail, lane] = True
    term = np.zeros((T, N), bool)
    reset = np.zeros((T, N), bool)
    ready = np.broadcast_to(k >= 9, (T, N)).copy()
    policy_called = pre_live & ready
    student_executed = pre_live
    alpha = np.broadcast_to(np.clip((k - 9) / 20.0, 0, 1), (T, N)).astype(np.float32)
    valid_row = (pre_live & (k < fail_col) & ready & policy_called
                 & student_executed & (alpha > 0))
    if bad_valid_row:
        valid_row[kfail, 0] = True
    state = rng.normal(size=(T, N, 114)).astype(np.float32)
    state[:, :, 61:64] = 5.0
    target = rng.normal(size=(T, N, 29)).astype(np.float32)
    state[1:, :, 67:96] = target[:-1]
    cmd = rng.normal(size=(T, N, 3)).astype(np.float32)
    req = cmd.copy()
    teacher_cmd = cmd.copy()
    teacher_input = cmd.copy()
    teacher_target = target.copy()
    teacher_raw_target = target.copy()
    student_target = target.copy()
    root_arr = np.zeros((T, N, 13), np.float32)
    root_arr[..., 3] = 1.0
    post = rng.normal(size=(T, N, 13)).astype(np.float32)
    post[..., 0] = np.linspace(0, 3, T)[:, None]
    feet = rng.normal(size=(T, N, 2, 3)).astype(np.float32)
    force = rng.normal(size=(T, N, 4)).astype(np.float32)
    fused4 = rng.normal(size=(T, N, 4, 29)).astype(np.float32)
    raw4 = rng.normal(size=(T, N, 4, 29)).astype(np.float32)
    odom = rng.normal(size=(T, N, 3)).astype(np.float32)
    estimate = rng.normal(size=(T, N)).astype(np.float32)
    floor = rng.normal(size=(T, N)).astype(np.float32)
    slots = np.zeros((T, N, 4), np.int64)
    age = np.zeros((T, N, 4), np.float32)
    for t in range(T):
        if t >= 3:
            st = np.array([t - 3, t - 2, t - 1, t], np.int64)
        else:
            st = np.array([0] * (3 - t) + list(range(t + 1)), np.int64)
        for lane in range(N):
            slots[t, lane] = st
            age[t, lane] = np.clip(t * 0.02 - st.astype(np.float32) * 0.02, 0, 1.5)
    upper = np.zeros((10, 15), np.float32)
    upper[:, 14] = 1.0
    ticks = dict(
        state=state, cmd=cmd, req=req, teacher_cmd=teacher_cmd, teacher_input=teacher_input,
        teacher_target=teacher_target, teacher_raw_target=teacher_raw_target,
        student_target=student_target, target=target, alpha=alpha, pre_live=pre_live,
        bad_post=bad_post, term=term, reset=reset, ready=ready, policy_called=policy_called,
        student_executed=student_executed, valid_row=valid_row, root=root_arr, post=post,
        feet=feet, force=force, fused4=fused4, raw4=raw4, slots=slots,
        slot_time=slots.astype(np.float64) * 0.02, age=age,
        obs_digest=np.zeros((T, N), np.uint64), odom=odom, estimate=estimate, floor=floor,
    )
    if p3_job:
        ticks["teacher_target"] = ticks["teacher_target"] + .125
        # All four captures are available at tick 10. Reuse them to keep the fixture small.
        slots[:] = np.minimum(slots, 10)
        ticks["slot_time"] = slots.astype(np.float64) * .02
        age[:] = np.clip(.02 * k[..., None] - ticks["slot_time"], 0, 1.5)
    sensors = {"upper": np.zeros(14, np.float32)}
    nf = 11 if p3_job else T
    for lane in range(N):
        sensors["depth_{}".format(lane)] = np.zeros((nf, 54, 96), np.uint16)
        sensors["depth_valid_{}".format(lane)] = np.zeros((nf, 54, 96), bool)
        cap = np.arange(nf) * 0.02
        sensors["depth_time_{}".format(lane)] = cap
        avail = cap.copy()
        if future and lane == 1:
            avail[10:] = 100.0
        sensors["depth_available_time_{}".format(lane)] = avail
        sensors["depth_intrinsics_{}".format(lane)] = np.broadcast_to(
            np.eye(3, dtype=np.float32), (nf, 3, 3)).copy()
        sensors["depth_camera_pos_w_{}".format(lane)] = np.zeros((nf, 3), np.float32)
        sensors["depth_camera_quat_xyzw_{}".format(lane)] = np.broadcast_to(
            np.array([0, 0, 0, 1], np.float32), (nf, 4)).copy()
    frames = None
    if p3_job:
        # Project distinct real depth frames using the reference camera. Zero
        # odometry makes frame order and the camera axes easy to check on fetch.
        odom[:, 0] = 0
        estimate[:, 0] = floor[:, 0] = 0
        root_arr[:, 0, 3:7] = (0, 0, 0, 1)
        state[:, 0, :29] = 0
        sensors["depth_0"][:] = (700 + 10 * np.arange(nf))[:, None, None]
        sensors["depth_valid_0"][:] = True
        sensors["depth_intrinsics_0"][:] = [[60, 0, 48], [0, 60, 27], [0, 0, 1]]
        frames = np.stack([rt_dagger_data.pointmap_3d.depth_to_pointmap_np(
            sensors["depth_0"][i].astype(np.float32) * .001, sensors["depth_valid_0"][i],
            sensors["depth_intrinsics_0"][i], np.zeros((2, 3)), root_arr[i, 0, 3:7],
            state[i, 0, :29], camera=str(bc_data._camera_path())) for i in range(nf)])
    _floor_obs_digest(ticks, fields, upper, slots, frames)
    meta = {
        "format": "r8_p1_dagger_v1", "split": "train", "motion": "turn",
        "variant": job["variant"], "seed": job["seed"], "n": N, "ticks": T,
        "levels": job["levels"], "student_sha256": rt_dagger_data.PARENT,
        "normalizer_sha256": norm_sha, "teacher_sha256": rt_dagger_data.TEACHER,
        "student_only": True, "beta": 0.0, "teacher_authority": False,
        "cfg_mode": "off", "cfg_scale": 1.0, "delay_ms": 30, "full_stick": True,
        "first_riser_x": [1.0] * N, "last_riser_x": [2.0] * N,
        "lane_stats": [
            {"k_fail": int(T if lane == 1 else kfail), "survived": bool(lane == 1)}
            for lane in range(N)
        ],
    }
    np.savez_compressed(batch / "ticks.npz", **ticks)
    np.savez_compressed(batch / "sensors.npz", **sensors)
    if p3_job:
        meta.update(job, student_sha256=rt_dagger_data.P2_1K,
                    teacher_sha256=rt_dagger_data.TEACHERS_BY_TERRAIN[job["terrain"]])
        if native:
            meta.pop("first_riser_x")
            meta.pop("last_riser_x")
            meta.update(format="r8_p3_native_dagger_v1", full_stick=False)
    (batch / ("dagger.json" if native else "dagger_meta.json")).write_text(json.dumps(meta))
    return norm, norm_sha, root, batch, ticks, fields, upper


class DaggerDataTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.base = _tmpdir("p1dagger_data_")
        fixture = _make_dagger_fixture(cls.base / "valid")
        cls.norm, cls.norm_sha, cls.root, cls.batch, cls.ticks, cls.fields, cls.upper = fixture
        cls.real_project = staticmethod(rt_dagger_data._project)
        cls.proj_patch = mock.patch.object(
            rt_dagger_data, "_project",
            lambda depth, valid, intr, quat, joints: np.zeros((4, 54, 96), np.float32))
        cls.proj_patch.start()

    @classmethod
    def tearDownClass(cls):
        cls.proj_patch.stop()
        shutil.rmtree(cls.base, ignore_errors=True)

    def _open(self, root, norm, sha):
        with mock.patch.object(rt_dagger_data, "NORMALIZER", sha):
            return rt_dagger_data.DaggerData(
                root, norm, expected_normalizer_sha256=sha, complete=False)

    def _complete_manifests(self, work):
        import bc_eval
        import rt_p3_scene
        root = work / "r8" / "dagger"
        norm = work / "r8" / "retrain" / "data" / "normalizer.json"
        norm.parent.mkdir(parents=True)
        norm.write_bytes(self.norm.read_bytes())
        prior = rt_dagger_scene.jobs("train")
        phases = [
            (19, [j for j in prior if j["job_id"].startswith("p1_")], rt_dagger_data.PARENT,
             "retrain/formal_60k/student_step30000.pt", 30000),
            (28, [j for j in prior if j["job_id"].startswith("p2_")], rt_dagger_data.P1_2K,
             "p1_dagger/run_p1_2k/student_step2000.pt", 2000),
            (58, rt_p3_scene.jobs(), rt_dagger_data.P2_1K, "p1_dagger/run_p2_2k/student_step1000.pt", 1000),
        ]
        for count, jobs, student, checkpoint, step in phases:
            for job in jobs:
                terrain = job.get("terrain", "stairs_down")
                native = job["motion"] == "native"
                teacher = "low_platforms_v3.pt" if terrain == "low_platforms" else terrain + ".pt"
                ids = dict(student_checkpoint=str(work / "r8" / checkpoint), student_sha256=student,
                           teacher_sha256=rt_dagger_data.TEACHERS_BY_TERRAIN[terrain],
                           teacher_checkpoint=str(work / "multiskill_20261206/teachers/accepted" / teacher),
                           normalizer_path=str(norm), normalizer_sha256=self.norm_sha)
                tag = bc_eval.sha256_json(dict(job, **ids))[:10]
                prefix = terrain if native else job["motion"]
                batch = root / "train" / "{}-{}-{}".format(prefix, job["seed"], tag)
                batch.mkdir(parents=True)
                payload = {}
                for name in ("ticks.npz", "sensors.npz"):
                    np.savez(batch / name, seed=job["seed"], name=name)
                    payload[name] = _sha(batch / name)
                meta = dict(**job, **ids, student_only=True, teacher_authority=False,
                            format="r8_p3_native_dagger_v1" if native else "r8_p1_dagger_v1",
                            beta=0., cfg_mode="off", cfg_scale=1., full_stick=not native,
                            delay_ms=30, delay_ticks=15, step=step, det_z0=True, use_fusion=True,
                            official_acceptance=False, slot_units="capture_index",
                            sensor_format="bc_lane_uint16_mm_v1",
                            obs_digest_algorithm="classic_data.encoded", payload_sha256=payload)
                if not native:
                    records = []
                    for i, (seed, level) in enumerate(zip(job["terrain_seeds"], job["levels"])):
                        grid = rt_dagger_scene.expected_grid(job, i)
                        edges = ((i // 8) * 620 + np.flatnonzero(np.diff(grid[:, 80]) < 0)) * .05
                        tile = rt_dagger_scene.reference_native(seed, level)
                        records.append(dict(seed=seed, level=level, first=edges[0], last=edges[-1],
                                            grid_sha=rt_dagger_scene.digest(grid),
                                            native_sha=rt_dagger_scene.digest(tile)))
                    meta.update(profile_records=records, first_riser_x=[p["first"] for p in records],
                                last_riser_x=[p["last"] for p in records])
                (batch / ("dagger.json" if native else "dagger_meta.json")).write_text(json.dumps(meta))
            yield count, root, norm, batch

    def test_complete_manifests_and_payload_binding(self):
        import bc_eval
        # Isolate the manifest layer from row decoding, tested separately with full NPZ streams.
        def record(dataset, job, meta, digest, x, cam):
            dataset.rows.append((job["seed"], digest))
        with mock.patch.object(rt_dagger_data, "NORMALIZER", self.norm_sha), \
                mock.patch.object(rt_dagger_data.DaggerData, "_index", record):
            for count, root, norm, batch in self._complete_manifests(self.base / "work"):
                data = rt_dagger_data.DaggerData(root, norm, self.norm_sha, complete=True)
                self.assertEqual(len(data), count)
                self.assertEqual(data.manifest_sha256, bc_eval.sha256_json(data.manifest))
            (batch / "ticks.npz").write_bytes(b"drift")
            with self.assertRaisesRegex(ValueError, "D payload"):
                rt_dagger_data.DaggerData(root, norm, self.norm_sha, complete=True, expected_runs=58)

    def _check_complete_p3_batch(self, seed):
        import rt_p3_scene
        job = rt_p3_scene.job(seed)
        work = self.base / ("contract_" + str(seed))
        _, root, norm, _ = list(self._complete_manifests(work))[-1]
        batch, = (root / "train").glob("*-{}-*".format(seed))
        meta_path, = batch.glob("*.json")
        meta = json.loads(meta_path.read_text())
        fixture_args = {"native_job" if job["motion"] == "native" else "turn_job": job}
        _, _, _, fixture, ticks, _, _ = _make_dagger_fixture(work / "sample", **fixture_args)
        sensors = rt_dagger_data._load(fixture / "sensors.npz")
        meta["lane_stats"] = []
        for lane, level in enumerate(job["levels"]):
            valid = np.flatnonzero(ticks["valid_row"][:, lane])
            fail = np.flatnonzero(ticks["bad_post"][:, lane])
            meta["lane_stats"].append(dict(
                lane=lane, level=level, k_fail=int(fail[0]) if fail.size else job["ticks"],
                survived=not fail.size, valid_rows=len(valid), queries=int(ticks["pre_live"][:, lane].sum()),
                last_valid_k=int(valid[-1]) if valid.size else None))

        # Exercise the full reader on the target batch, using manifest-only
        # placeholders for the other 57 runs. Re-sign each mutated NPZ file.
        original_index = rt_dagger_data.DaggerData._index
        def index(dataset, entry, m, digest, x, cam):
            if entry["seed"] == seed:
                original_index(dataset, entry, m, digest, x, cam)

        def read(record):
            meta_path.write_text(json.dumps(record))
            return rt_dagger_data.DaggerData(root, norm, self.norm_sha, complete=True, expected_runs=58)

        for name in ("ticks.npz", "sensors.npz"):
            shutil.copyfile(fixture / name, batch / name)
            meta["payload_sha256"][name] = _sha(batch / name)
        with mock.patch.object(rt_dagger_data, "NORMALIZER", self.norm_sha), \
                mock.patch.object(rt_dagger_data.DaggerData, "_index", index):
            self.assertEqual(len(read(meta)), int(ticks["valid_row"].sum()))
            with self.assertRaisesRegex(ValueError, "sensor_format"):
                read(dict(meta, sensor_format="invalid"))
            for key in ("valid_rows", "lane", "level", "queries", "last_valid_k"):
                with self.subTest(seed=seed, field=key):
                    changed = copy.deepcopy(meta)
                    changed["lane_stats"][0][key] += 1
                    with self.assertRaisesRegex(ValueError, "lane_stats mismatch " + key):
                        read(changed)
            for key in ("depth_0", "slots", "slot_time", "obs_digest"):
                with self.subTest(seed=seed, field=key):
                    name, arrays = ("sensors.npz", sensors) if key == "depth_0" else ("ticks.npz", ticks)
                    changed = copy.deepcopy(meta)
                    np.savez(batch / name, **dict(arrays, **{key: arrays[key].astype(np.float32)}))
                    changed["payload_sha256"][name] = _sha(batch / name)
                    with self.assertRaisesRegex(ValueError, "dtype " + key):
                        read(changed)
                    shutil.copyfile(fixture / name, batch / name)

    def test_complete_native_rejects_metadata_and_dtype_drift(self):
        self._check_complete_p3_batch(83600000)

    def test_complete_turn993_rejects_metadata_and_dtype_drift(self):
        self._check_complete_p3_batch(83800000)

    def test_p3_manifest_and_native_roundtrip(self):
        import rt_p3_scene
        for n in (19, 28, 58):
            self.assertEqual(len(rt_dagger_data._train_jobs(n)), n)
        for seed, prefix, threshold in ((83500000, "up", 6), (83600000, "lp", 6),
                                        (83700000, "stone", 4)):
            job = rt_p3_scene.job(seed)
            norm, sha, root, batch, ticks, _, _ = _make_dagger_fixture(
                self.base / prefix, native_job=job)
            data = self._open(root, norm, sha)
            self.assertEqual(data.manifest_sha256, rt_dagger_sampling.digest(data.manifest))
            self.assertEqual({r.event for r in data.rows}, {prefix + "_high", prefix + "_low"})
            for row in data.rows:
                self.assertEqual((row.b, row.e, row.direction, row.terrain),
                                 (None, None, 0, job["terrain"]))
                self.assertEqual(row.event, prefix + ("_high" if row.level >= threshold else "_low"))
                self.assertEqual(row.priority, 1 if row.lane != 1 and 30 <= row.k < 90 else 2)
                self.assertLess(row.k, row.k_fail)
            with mock.patch.object(rt_dagger_data, "_project", self.real_project):
                obs, y, info = data.fetch([0, 79], "cpu")
            self.assertEqual(tuple(obs["pointmap"].shape), (2, 4, 4, 54, 96))
            self.assertTrue(obs["pointmap"][:, :, 3].any())
            self.assertTrue(torch.all(torch.diff(obs["pointmap"][0, :, 0, 27, 48]) > 0))
            for idx, row in enumerate(info["row"]):
                k = row.k
                state = ticks["state"][k-9:k+1, row.lane].copy()
                state[:, 61:64] = 0.
                np.testing.assert_array_equal(obs["state"][idx].numpy(), state)
                np.testing.assert_array_equal(obs["command"][idx].numpy(),
                                              ticks["cmd"][k-9:k+1, row.lane])
                np.testing.assert_array_equal(y[idx].numpy(), ticks["teacher_target"][k, row.lane] / 2)
            meta_file = batch / "dagger.json"
            meta = json.loads(meta_file.read_text())
            other = "stairs_up" if prefix != "up" else "low_platforms"
            meta["teacher_sha256"] = rt_dagger_data.TEACHERS_BY_TERRAIN[other]
            meta_file.write_text(json.dumps(meta))
            with self.assertRaisesRegex(ValueError, "teacher_sha256"):
                self._open(root, norm, sha)

    def test_p3_rejects_invalid_masks_depth_and_incomplete_manifest(self):
        import rt_p3_scene
        for key, error in (("future", "future depth"), ("bad_valid_row", "valid_row")):
            norm, sha, root, _, _, _, _ = _make_dagger_fixture(
                self.base / ("native_" + key), native_job=rt_p3_scene.job(83500000), **{key: True})
            with self.assertRaisesRegex(ValueError, error):
                self._open(root, norm, sha)
            with mock.patch.object(rt_dagger_data, "NORMALIZER", sha):
                with self.assertRaisesRegex(ValueError, "run count"):
                    rt_dagger_data.DaggerData(root, norm, sha, complete=True, expected_runs=58)

    def test_failed_lanes_retained_before_kfail_only(self):
        with mock.patch.object(rt_dagger_data, "NORMALIZER", self.norm_sha):
            data = rt_dagger_data.DaggerData(
                self.root, self.norm, expected_normalizer_sha256=self.norm_sha,
                complete=False)
        self.assertEqual(len(data.rows), 818)
        for row in data.rows:
            self.assertLess(row.k, row.k_fail)
        for lane in (0, 2, 3, 4, 5, 6, 7):
            ks = [row.k for row in data.rows if row.lane == lane]
            self.assertEqual(ks, [10, 11, 12, 13, 14])
        survived = [row.k for row in data.rows if row.lane == 1]
        self.assertEqual((min(survived), max(survived), len(survived)), (10, 792, 783))
        # Fetch one row and verify normalization/causal history contract.
        obs, y, meta = data[0]
        row = meta["row"]
        self.assertEqual(row.lane, 0)
        self.assertEqual(row.k, 10)
        self.assertEqual(obs["state"].shape, (10, 114))
        self.assertEqual(obs["command"].shape, (10, 3))
        self.assertEqual(obs["upper_reference"].shape, (10, 15))
        self.assertEqual(obs["pointmap"].shape, (4, 4, 54, 96))
        self.assertEqual(obs["depth_age"].shape, (4,))
        self.assertTrue(np.all(obs["base_velocity_valid"] == False))
        self.assertTrue(np.all(obs["state"][:, 61:64] == 0.0))
        self.assertTrue(np.all(obs["upper_reference"][:, 14] == 1.0))
        self.assertEqual(y.shape, (29,))
        std_act = np.asarray(self.fields["action"]["std"], np.float32)
        expected_y = self.ticks["target"][row.k, row.lane] / std_act
        np.testing.assert_allclose(y, expected_y, rtol=0, atol=1e-6)
        self.assertEqual(meta["prev_fused4"].shape, (4, 29))
        self.assertEqual(meta["cmd"].shape, (3,))
        self.assertIn("prev_ready", meta)
        # No PM_AUG: repeated fetch is identical.
        obs2, y2, _ = data[0]
        np.testing.assert_array_equal(obs["pointmap"], obs2["pointmap"])
        np.testing.assert_array_equal(obs["state"], obs2["state"])

    def test_rejects_retired_dev_symlink_and_write(self):
        with self.assertRaises(ValueError):
            self._open(self.base / "dev" / "dagger", self.norm, self.norm_sha)
        with self.assertRaises(ValueError):
            self._open(self.base / "eval_dagger", self.norm, self.norm_sha)
        link = self.base / "link_root"
        if not link.exists():
            os.symlink(str(self.root), str(link))
        with self.assertRaises(ValueError):
            self._open(link, self.norm, self.norm_sha)
        with mock.patch.object(rt_dagger_data, "NORMALIZER", self.norm_sha):
            with self.assertRaises(ValueError):
                rt_dagger_data.DaggerData(
                    self.root, self.norm, expected_normalizer_sha256=self.norm_sha,
                    write_stats=True, complete=False)

    def test_rejects_future_depth(self):
        fixture = _make_dagger_fixture(self.base / "future", future=True)
        norm, norm_sha, root = fixture[0], fixture[1], fixture[2]
        with self.assertRaisesRegex(ValueError, "future depth"):
            self._open(root, norm, norm_sha)

    def test_rejects_k_at_or_after_kfail(self):
        fixture = _make_dagger_fixture(self.base / "badrow", bad_valid_row=True)
        norm, norm_sha, root = fixture[0], fixture[1], fixture[2]
        with self.assertRaisesRegex(ValueError, "valid_row disagrees"):
            self._open(root, norm, norm_sha)


# ---------------------------------------------------------------------------
# Differentiable two-pass loss and trainer gates
# ---------------------------------------------------------------------------

class LossAndTrainerTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.model = pointmap_cmdcfg.PointMapCommandCFGDenoiser(
            width=32, layers=2, heads=4, num_steps=100, history_window=4)
        cls.diffusion = bc_train.Diffusion(torch.device("cpu"), **bc_train.SCHEDULE)
        cls.obs = rt_dagger_train.fixed_gate_obs(batch=2, device="cpu", seed=85100000)
        gen = torch.Generator().manual_seed(11)
        cls.y = torch.randn((2, 29), generator=gen, dtype=torch.float32)
        cls.meta = {
            "cmd": torch.randn((2, 3), generator=gen, dtype=torch.float32),
            "prev_cmd": torch.randn((2, 3), generator=gen, dtype=torch.float32),
            "prev_ready": torch.tensor([True, False]),
            "prev_fused4": torch.randn((2, 4, 29), generator=gen, dtype=torch.float32) * 0.1,
            "student_target": torch.randn((2, 29), generator=gen, dtype=torch.float32),
        }
        cls.std = torch.full((29,), 2.0, dtype=torch.float32)
        cls.mean = torch.zeros(29, dtype=torch.float32)

    def _zero_model(self):
        self.model.train()
        self.model.requires_grad_(True)
        self.model.zero_grad(set_to_none=True)

    def test_configured_weights_mix_live_branch_gradients(self):
        self._zero_model()
        norm = {"fields": _normalizer_fields()}
        batch = _MiniRTData(Path("."), write_stats=False).fetch([0, 1], "train", "cpu")
        batch["obs"]["command_valid"] = torch.ones_like(batch["obs"]["base_velocity_valid"])
        pairs = torch.tensor([0, 1])
        dagger = self.obs, self.y, self.meta
        args = (self.model, self.diffusion, batch, pairs, batch, dagger, 1)
        objective_cls = rt_dagger_train.load_components()["DaggerObjective"]
        frozen = rt_dagger_loss.DaggerObjective(norm, d_beta=.5)
        noise = rt_loss.training_noise(batch, self.diffusion)
        params = tuple(self.model.action_out.parameters())
        with mock.patch.object(rt_loss, "training_noise", return_value=noise):
            base, _ = frozen(*args)
            same, _ = objective_cls(norm, d_beta=.5)(*args)
            self.assertTrue(torch.equal(base, same))
            for g, h in zip(torch.autograd.grad(base, params), torch.autograd.grad(same, params)):
                self.assertTrue(torch.equal(g, h))
            bc, _ = frozen.bc(self.model, self.diffusion, batch, pairs, batch, 30001)
            d, _ = rt_dagger_loss.dagger_loss(self.model, self.diffusion, dagger,
                                               frozen.std, frozen.mean, beta=.5)
            expected = .78 * bc + .22 * d
            actual, terms = objective_cls(norm, d_beta=.5, d_weight=.22)(*args, audit=True)
            self.assertTrue(torch.equal(actual.detach(), expected.detach()))
            self.assertTrue(torch.equal(terms["loss"], actual.detach()))
            self.assertGreater(float(terms["d_grad_norm"]), 0.)
            self.assertGreater(float(terms["bc_grad_norm"]), 0.)
            for g, h in zip(torch.autograd.grad(expected, params), torch.autograd.grad(actual, params)):
                self.assertTrue(torch.equal(g, h))

    def test_two_pass_matches_denoise_and_loss_definition(self):
        self._zero_model()
        two = rt_dagger_loss.two_pass(self.model, self.diffusion, self.obs, amp=False)
        two_value = two.detach()
        loss, stats = rt_dagger_loss.dagger_loss(
            self.model, self.diffusion, (self.obs, self.y, self.meta),
            self.std, self.mean, amp=False)
        manual = torch.nn.functional.smooth_l1_loss(
            two_value[:, 0, :], self.y, beta=1.0, reduction="mean")
        self.assertLessEqual(float((loss.detach() - manual.detach()).abs().max()),
                             1e-6)
        wrapper = pointmap_cmdcfg.TwoPassPointMapCmdCFG(
            self.model, self.diffusion, "off", 1.0).eval()
        zeros_a = torch.zeros((2, 20, 29))
        zeros_s = torch.zeros((2, 20, 204))
        was_training = self.model.training
        with torch.no_grad():
            dep_a, dep_s = wrapper.denoise(self.obs, zeros_a, zeros_s)
        self.model.train(was_training)
        self.assertLessEqual(float((two_value[:, 0] - dep_a[:, 0]).abs().max()), 1e-5)
        self.assertLessEqual(float((two_value[:, :4] - dep_a[:, :4]).abs().max()), 1e-5)
        self.assertEqual(tuple(dep_a.shape), (2, 20, 29))
        self.assertEqual(tuple(dep_s.shape), (2, 20, 204))
        self.assertIn("d_raw_mae_rad", stats)
        self.assertIn("d_fused_mae_rad", stats)
        for value in stats.values():
            self.assertTrue(torch.isfinite(value).all().item())
            self.assertFalse(value.requires_grad)
        self.assertTrue(loss.requires_grad)

    def _assert_param_grads(self, model, label):
        modules = (
            ("action_out", model.action_out),
            ("transformer", model.transformer),
            ("pointmap_encoder", model.pointmap_encoder),
        )
        for name, module in modules:
            grads = [p.grad for p in module.parameters() if p.grad is not None]
            self.assertTrue(grads, label + " missing grads on " + name)
            for grad in grads:
                self.assertTrue(bool(torch.isfinite(grad).all().item()),
                                label + " non-finite grad on " + name)
            total = sum(float(g.abs().sum().item()) for g in grads)
            self.assertGreater(total, 0.0, label + " zero grad on " + name)

    def test_grads_fp32_and_bf16_and_cache_disabled(self):
        for amp in (False, True):
            self._zero_model()
            calls = []
            orig_autocast = torch.autocast

            def spy(*args, **kwargs):
                calls.append((args, dict(kwargs)))
                return orig_autocast(*args, **kwargs)

            with mock.patch.object(rt_dagger_loss.torch, "autocast", spy):
                loss, stats = rt_dagger_loss.dagger_loss(
                    self.model, self.diffusion, (self.obs, self.y, self.meta),
                    self.std, self.mean, amp=amp)
            loss.backward()
            label = "bf16" if amp else "fp32"
            self._assert_param_grads(self.model, label)
            self.assertGreaterEqual(len(calls), 3)
            for _, kwargs in calls:
                self.assertIs(kwargs.get("cache_enabled"), False,
                              "autocast cache must be disabled")
            if amp:
                self.assertTrue(any(kwargs.get("dtype") == torch.bfloat16
                                    for _, kwargs in calls))

    def test_unused_action_tail_has_zero_grad(self):
        self._zero_model()
        obs_cond = dict(self.obs, command_valid=torch.ones_like(
            self.obs["base_velocity_valid"], dtype=torch.bool))
        B = obs_cond["state"].shape[0]
        with torch.no_grad():
            memory = self.model.encode_pointmap(obs_cond)
        a99 = torch.zeros((B, 20, 29), dtype=torch.float32)
        s99 = torch.zeros((B, 20, 204), dtype=torch.float32)
        t99 = torch.full((B, 20), 99, dtype=torch.long)
        t49 = torch.full((B, 20), 49, dtype=torch.long)
        with torch.no_grad():
            p, q, _ = self.model(obs_cond, a99, s99, t99, t99, pm_condition=memory)
            c = self.diffusion.alpha_bar[49].float().sqrt()
        a49 = (c * p.float()).detach().requires_grad_(True)
        s49 = (c * q.float()).detach().requires_grad_(True)
        self.model.zero_grad(set_to_none=True)
        u, _, _ = self.model(obs_cond, a49, s49, t49, t49, pm_condition=memory)
        loss = torch.nn.functional.smooth_l1_loss(u[:, 0, :], self.y, beta=1.0)
        loss.backward()
        self.assertEqual(float(a49.grad[:, 1:].abs().max()), 0.0)
        self.assertGreater(float(a49.grad[:, 0].abs().max()), 0.0)
        self.assertGreater(float(s49.grad[:, 1:].abs().max()), 0.0)
        self.assertTrue(bool(torch.isfinite(s49.grad).all().item()))
        # Section 2.2 counterexample: first-slot query ignores input action tail,
        # but with layers>=2 it reads the state tail through S0.
        a_in = torch.zeros((B, 20, 29), requires_grad=True)
        s_in = torch.zeros((B, 20, 204), requires_grad=True)
        self.model.zero_grad(set_to_none=True)
        out, _, _ = self.model(obs_cond, a_in, s_in, t99, t99, pm_condition=memory)
        out[:, 0].sum().backward()
        self.assertEqual(float(a_in.grad[:, 1:].abs().max()), 0.0)
        self.assertGreater(float(a_in.grad[:, 0].abs().max()), 0.0)
        self.assertGreater(float(s_in.grad[:, 1:].abs().max()), 0.0)
        self.assertTrue(bool(torch.isfinite(s_in.grad).all().item()))

    def test_zero_update_gate_and_parent_loading(self):
        self._zero_model()
        ema = copy.deepcopy(self.model)
        ema.eval()
        ema.requires_grad_(False)
        raw = {k: v.detach().clone() for k, v in self.model.state_dict().items()}
        sha = bc_train.state_dict_sha256(self.model.state_dict())
        gate = rt_dagger_train.verify_zero_update_gate(
            self.model, ema, expected_sha=sha, raw_weights=raw)
        self.assertTrue(gate["online_equals_ema_bit_identical"])
        self.assertTrue(gate["online_equals_checkpoint_bit_identical"])
        self.assertEqual(gate["online_sha256"], sha)
        broken = copy.deepcopy(ema)
        with torch.no_grad():
            param = next(broken.parameters())
            param.add_(1.0)
        with self.assertRaises(ValueError):
            rt_dagger_train.verify_zero_update_gate(self.model, broken)
        # Synthetic parent checkpoint through load_parent_checkpoint.
        base = _tmpdir("p1dagger_parent_")
        try:
            norm = base / "normalizer.json"
            fields = _normalizer_fields()
            norm.write_text(json.dumps({"format": "test_normalizer", "fields": fields}))
            ckpt = base / "student_step30000.pt"
            payload = {
                "format": bc_train.POLICY_FORMAT,
                "step": 30000,
                "total_steps": 30000,
                "seed": 1,
                "model": raw,
                "ema": raw,
                "model_config": rt_dagger_train._json_safe(self.model.model_config),
                "diffusion": rt_dagger_train._json_safe(self.diffusion.config()),
                "normalizer_sha256": _sha(norm),
                "normalizer_sha": _sha(norm),
                "cfg_inference_mode": "off",
            }
            torch.save(payload, str(ckpt))
            loaded, loaded_ema, info = rt_dagger_train.load_parent_checkpoint(
                ckpt, norm, torch.device("cpu"),
                expected_sha=_sha(ckpt), expected_ema_sha=sha,
                expected_norm_sha=_sha(norm),
                model_class=pointmap_cmdcfg.PointMapCommandCFGDenoiser)
            self.assertTrue(all(p.requires_grad for p in loaded.parameters()))
            self.assertTrue(all(not p.requires_grad for p in loaded_ema.parameters()))
            self.assertFalse(loaded_ema.training)
            self.assertTrue(info["bit_identical_to_checkpoint"])
            self.assertEqual(info["ema_param_sha256"], sha)
            rt_dagger_train.verify_zero_update_gate(loaded, loaded_ema, expected_sha=sha)
            with self.assertRaises(ValueError):
                rt_dagger_train.load_parent_checkpoint(
                    ckpt, norm, torch.device("cpu"),
                    expected_sha="0" * 64, expected_ema_sha=sha,
                    expected_norm_sha=_sha(norm),
                    model_class=pointmap_cmdcfg.PointMapCommandCFGDenoiser)
            # Step-0 two-pass equivalence gate on the tiny model.
            eq = rt_dagger_train.verify_two_pass_equivalence(
                loaded, self.diffusion,
                rt_dagger_train.fixed_gate_obs(batch=1, seed=85100000),
                atol=1e-5, rtol=1e-5)
            self.assertTrue(eq["passed"])
            self.assertLessEqual(eq["max_abs_diff"], 1e-5)
            # Saved pure-EMA checkpoint is weights_only safe and strictly reloads.
            saved = base / "student_step1000.pt"
            ckpt_sha = rt_dagger_train.save_ema_checkpoint(
                saved, loaded_ema, self.diffusion, 1000, 2000, 85100000, _sha(norm),
                0.15, "milestone")
            self.assertEqual(ckpt_sha, _sha(saved))
            raw_saved = torch.load(str(saved), map_location="cpu", weights_only=True)
            self.assertEqual(raw_saved["step"], 1000)
            self.assertEqual(raw_saved["loss_weights"], {"bc": .7, "d": .3})
            self.assertNotIn("module.", next(iter(raw_saved["ema"])))
            check = rt_dagger_train.verify_saved_checkpoint(
                saved, loaded_ema, norm, _sha(norm), 1000, self.diffusion,
                check_predict=False)
            self.assertTrue(check["strict_reload"])
            self.assertTrue(check["passed"])
            self.assertEqual(check["ema_param_sha256"], sha)
            raw_saved.pop("loss_weights")
            torch.save(raw_saved, str(saved))
            legacy = rt_dagger_train.verify_saved_checkpoint(
                saved, loaded_ema, norm, _sha(norm), 1000, self.diffusion, check_predict=False)
            self.assertTrue(legacy["passed"])
            with self.assertRaisesRegex(ValueError, "loss_weights"):
                rt_dagger_train.verify_saved_checkpoint(
                    saved, loaded_ema, norm, _sha(norm), 1000, self.diffusion,
                    check_predict=False, d_weight=.3)
        finally:
            shutil.rmtree(base, ignore_errors=True)


# ---------------------------------------------------------------------------
# Validation auto-stop, RTData immutability, AST, DDP
# ---------------------------------------------------------------------------

def _val_result(overall=0.027, sg_mse=0.045, sg_leg=0.027):
    groups = {
        "stop_go_460_468": {
            "prefix4_mse_norm": sg_mse,
            "prefix4_leg_mae_rad": sg_leg,
        }
    }
    for terrain in rt_dagger_train.NATIVE_TERRAINS:
        groups["native_" + terrain] = {"prefix4_mse_norm": 0.03}
    return {"overall": {"prefix4_mse_norm": overall}, "groups": groups}


def _tiny_bc_run(run, seed, scenario="flat", split="train"):
    run.mkdir(parents=True, exist_ok=True)
    T, N = 30, 1
    zeros = lambda *shape: np.zeros(shape, np.float32)
    ticks = {
        "state": zeros(T, N, 114),
        "root": np.tile(np.array([0, 0, 0, 0, 0, 0, 1, 0, 0, 0, 0, 0, 0], np.float32),
                        (T, N, 1)),
        "cmd": zeros(T, N, 3), "req": zeros(T, N, 3),
        "live": np.ones((T, N), bool),
        "teacher_target": zeros(T, N, 29), "teacher_cmd": zeros(T, N, 3),
        "slots": zeros(T, N, 4), "age": zeros(T, N, 4),
        "odom": zeros(T, N, 3), "estimate": zeros(T, N), "floor": zeros(T, N),
        "force": zeros(T, N, 4), "feet": zeros(T, N, 2, 3),
        "ready": np.ones((T, N), bool), "post": zeros(T, N, 13),
        "body_pos": zeros(T, N, 30, 3), "body_lin_vel": zeros(T, N, 30, 3),
        "foot_sole_rot": zeros(T, N, 2, 6), "foot_contact": zeros(T, N, 4),
        "height_scan": zeros(T, N, 16, 10),
    }
    ticks["foot_sole_rot"][...] = [1, 0, 0, 0, 1, 0]
    sensors = {"upper": np.zeros(14, np.float32)}
    sensors["depth_0"] = np.zeros((1, 54, 96), np.uint16)
    sensors["depth_valid_0"] = np.zeros((1, 54, 96), bool)
    sensors["depth_time_0"] = np.array([0.0], np.float64)
    sensors["depth_available_time_0"] = np.array([0.0], np.float64)
    sensors["depth_intrinsics_0"] = np.eye(3, dtype=np.float32)
    meta = {
        "format": bc_data.FORMAT, "split": split, "scenario": scenario,
        "student_executed": 0, "cfg_mode": "off", "full_stick": True,
        "seed": seed, "teacher_sha256": "a" * 64, "n": N, "steps": T,
        "stats": {"survived": [True]},
        "rt_job": {"seed": seed, "scenario": scenario, "split": split,
                   "n": N, "variant": "normal", "delay_substeps": 4, "dr": False},
        "rt_physics": {"parameters": {}, "initial": {}},
        "depth_augment_at_capture": False,
    }
    np.savez_compressed(run / "ticks.npz", **ticks)
    np.savez_compressed(run / "sensors.npz", **sensors)
    (run / "bc.json").write_text(json.dumps(meta))


class GuardAndMiscTests(unittest.TestCase):
    def test_auto_stop_guard_spike_and_consecutive(self):
        baseline = _val_result()
        ok = rt_dagger_train.check_auto_stop(baseline, _val_result())
        self.assertFalse(ok["stop"])
        for kwargs in ({"overall": 0.027 * 1.26},
                       {"sg_mse": 0.045 * 1.26},
                       {"sg_leg": 0.027 * 1.26}):
            bad = rt_dagger_train.check_auto_stop(baseline, _val_result(**kwargs))
            self.assertTrue(bad["stop"], str(kwargs))
            self.assertTrue(bad["exceeded_1_25"])
            self.assertTrue(bad["reasons"])
        mild = _val_result(overall=0.027 * 1.16)
        first = rt_dagger_train.check_auto_stop(baseline, mild, None)
        self.assertFalse(first["stop"])
        second = rt_dagger_train.check_auto_stop(baseline, mild, first["ratios"])
        self.assertTrue(second["stop"])
        self.assertIn("overall_mse", second["consecutive_over_1_15"])
        gate = rt_dagger_train.candidate_gate(baseline, _val_result())
        self.assertTrue(gate["qualified"])

    def test_rtdata_write_stats_false_normalizer_immutability(self):
        base = _tmpdir("p1dagger_bcroot_")
        try:
            (base / "val").mkdir()
            run = base / "train" / "flat-83100000-tiny"
            _tiny_bc_run(run, 83100000)
            norm = base / "normalizer.json"
            norm.write_text(json.dumps({"format": "test_normalizer",
                                        "fields": _normalizer_fields()}))
            before_bytes = norm.read_bytes()
            before_sha = _sha(norm)
            data = rt_data.RTData(base, write_stats=False)
            self.assertFalse(data.provenance["normalizer_written"])
            self.assertEqual(norm.read_bytes(), before_bytes)
            self.assertEqual(_sha(norm), before_sha)
            self.assertGreater(data._splits["train"]["n"], 0)
        finally:
            shutil.rmtree(base, ignore_errors=True)

    def test_extra_bc_rejects_unsafe_or_invalid_runs(self):
        base = _tmpdir("p4_extra_guard_")
        self.addCleanup(shutil.rmtree, base)
        bc, extra = base / "bc", base / "extra"
        _tiny_bc_run(bc / "train" / "old", 1)
        _tiny_bc_run(bc / "val" / "val", 2, split="val")
        extra.mkdir()
        link = base / "link"
        link.symlink_to(extra)
        for path in (link, extra / ".." / "extra", bc / "train", extra):
            with self.subTest(path=path), self.assertRaises(ValueError):
                root = rt_dagger_train._extra_bc_root(path, bc, base / "dag", base / "out")
                rt_dagger_train._load_bc_data(rt_data.RTData, bc, root)

        def reject(reason):
            with self.assertRaisesRegex(ValueError, reason):
                rt_dagger_train._load_bc_data(rt_data.RTData, bc, extra)

        run = extra / "run"
        run.symlink_to(bc / "train" / "old")
        reject("symlink")
        run.unlink()
        for seed, scenario, split, reason in (
                (1, "stairs_up", "train", "duplicate BC seed"),
                (2, "stairs_up", "train", "duplicate BC seed"),
                (3, "stairs_up", "val", "Split mismatch"),
                (3, "turn", "train", "native extra BC")):
            _tiny_bc_run(run, seed, scenario, split)
            reject(reason)
        _tiny_bc_run(run, 3, "stairs_up")
        _tiny_bc_run(extra / "old", 4, "low_platforms")
        reject("duplicate BC run name")
        (extra / "old").rename(extra / "z")
        _tiny_bc_run(extra / "z", 3, "low_platforms")
        reject("duplicate BC seed")
        path = run / "ticks.npz"
        path.unlink()
        path.symlink_to(bc / "train" / "old" / path.name)
        reject("symlink")

    def test_profile_cli_defaults_and_fail_closed_steps(self):
        common = ["--bc-data", "bc", "--dagger-root", "dag", "--out", "out"]
        for profile, steps in (("p1", 2000), ("p2", 2000), ("p3", 3000), ("p3b", 2000), ("p4", 3000)):
            argv = common + ["--budget-profile", profile]
            args = rt_dagger_train.parse_args(argv)
            self.assertEqual(args.steps, steps)
            self.assertIsNone(args.extra_bc_train_dir)
            self.assertEqual(args.milestone_steps, list(range(1000, steps+1, 1000)))
            self.assertEqual(args.d_beta, 1.)
            self.assertEqual(args.d_weight, .30)
            rt_dagger_train._validate_args(args)
            args.steps = 5000 - steps
            with self.assertRaisesRegex(ValueError, "budget profile"):
                rt_dagger_train._validate_args(args)
            with mock.patch("sys.stderr"), self.assertRaises(SystemExit):
                rt_dagger_train.parse_args(argv + ["--steps", str(args.steps)])
        args = rt_dagger_train.parse_args(common + ["--budget-profile", "p3", "--d-beta", "0.5",
                                                    "--milestone-steps", "500,1500,3000"])
        self.assertEqual(args.milestone_steps, [500, 1500, 3000])
        self.assertEqual(args.d_beta, .5)

    def test_p3b_weight_cli(self):
        common = ["--bc-data", "bc", "--dagger-root", "dag", "--out", "out",
                  "--budget-profile", "p3b", "--d-weight"]
        args = rt_dagger_train.parse_args(common + ["0.22"])
        self.assertEqual(args.d_weight, .22)
        self.assertEqual(rt_dagger_train.PROFILE_RUNS[args.budget_profile], 58)
        self.assertEqual(args.milestone_steps, [1000, 2000])
        for value in ("0", "1", "-.1", "1.1", "nan", "inf"):
            with self.subTest(value=value), mock.patch("sys.stderr"), self.assertRaises(SystemExit):
                rt_dagger_train.parse_args(common + [value])
            args.d_weight = float(value)
            with self.assertRaisesRegex(ValueError, "d-weight"):
                rt_dagger_train._validate_args(args)

    def test_python38_ast_compatibility(self):
        files = [
            "rt_dagger_data.py", "rt_dagger_sampling.py", "rt_dagger_loss.py",
            "rt_dagger_train.py", "test_rt_dagger_train.py",
        ]
        for name in files:
            source = (HERE / name).read_text(encoding="utf-8")
            tree = ast.parse(source, filename=name, feature_version=(3, 8))
            for node in ast.walk(tree):
                self.assertNotEqual(type(node).__name__, "Match", name + " uses match")
                if isinstance(node, (ast.arg, ast.AnnAssign)):
                    annotation = node.annotation
                elif isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
                    annotation = node.returns
                else:
                    continue
                if annotation is not None:
                    for sub in ast.walk(annotation):
                        if isinstance(sub, ast.BinOp) and isinstance(sub.op, ast.BitOr):
                            self.fail(name + " uses PEP604 union annotation")
                        if isinstance(sub, ast.Subscript) and isinstance(sub.value, ast.Name):
                            self.assertNotIn(sub.value.id, ("dict", "list", "set", "tuple",
                                                            "frozenset", "type"), name)


    def test_manifest_normalizer_policy_contract_helpers(self):
        info = rt_dagger_train.verify_policy_identity()
        self.assertEqual(info["runtime_policy_sha256"], rt_dagger_train.POLICY_SHA)
        self.assertEqual(rt_dagger_train.POLICY_SHA,
                         "1f4a47eca50377f8f4fbb18e787801191ef7e4a24d2ed9818615fca11666096f")
        self.assertEqual(rt_dagger_train.BC_MANIFEST_SHA,
                         "777129b636417f3f893eb59578c8b7715b36365fe52dce0637cb2e036de478e5")
        base = _tmpdir("p1dagger_contract_")
        try:
            target = base / "target"
            target.mkdir()
            (target / "normalizer.json").write_text("{}")
            link = base / "link"
            os.symlink(str(target), str(link))
            with self.assertRaises(ValueError):
                rt_dagger_train.require_no_symlink(link, "--bc-data")
            self.assertEqual(rt_dagger_train.require_no_symlink(target, "--bc-data"),
                             target.resolve())
            norm = target / "normalizer.json"
            other = target / "other.json"
            other.write_text("{}")

            class FakeBC:
                norm_path = str(norm)

            binding = rt_dagger_train.verify_normalizer_binding(FakeBC(), norm)
            self.assertTrue(binding["normalizer_binding_match"])
            with self.assertRaises(ValueError):
                rt_dagger_train.verify_normalizer_binding(FakeBC(), other)

            class Prov:
                provenance = {"counts": {"train": 512073, "val": 66488}}

            metas = {i: {"split": "train" if i < 38 else "val"} for i in range(46)}
            info = rt_dagger_train.verify_bc_manifest(
                target, lambda root: metas, "d" * 64, {"train": 38, "val": 8},
                {"train": 512073, "val": 66488}, Prov())
            self.assertEqual(info["bc_batches"], 46)
            with self.assertRaises(ValueError):
                rt_dagger_train.verify_bc_manifest(
                    target, lambda root: metas, "d" * 64, {"train": 38, "val": 8},
                    {"train": 512073, "val": 1}, Prov())
            with self.assertRaises(ValueError):
                rt_dagger_train.verify_bc_manifest(
                    target, lambda root: dict(list(metas.items())[:45]), "d" * 64,
                    {"train": 38, "val": 8}, {"train": 512073, "val": 66488}, Prov())
            with self.assertRaises(ValueError):
                rt_dagger_train.verify_bc_manifest(
                    target, lambda root: metas, "short", {"train": 38, "val": 8},
                    {"train": 512073, "val": 66488}, Prov())
        finally:
            shutil.rmtree(base, ignore_errors=True)


class ValidationSplitTests(unittest.TestCase):
    def _eval(self, native_scale):
        per = 2
        core = tuple(rt_sampling.VALIDATION_GROUPS)
        self.assertEqual(len(core), 4)
        groups = {name: np.arange(i * per, (i + 1) * per, dtype=np.int64)
                  for i, name in enumerate(core)}
        for ti, terrain in enumerate(rt_dagger_train.NATIVE_TERRAINS):
            groups["native_" + terrain] = np.arange(
                100 + ti * per, 100 + (ti + 1) * per, dtype=np.int64)
        scale = float(native_scale)

        class FakeData:
            def fetch(self, ids, split, device, augment=False):
                ids = np.asarray(ids, dtype=np.int64)
                b = len(ids)
                vals = torch.where(torch.as_tensor(ids >= 100), scale, 0.0).float()
                action = torch.zeros((b, 20, 29), dtype=torch.float32)
                action[:, :, :] = vals[:, None, None]
                obs = {
                    "state": torch.zeros((b, 10, 114)),
                    "upper_reference": torch.zeros((b, 10, 15)),
                }
                return {"obs": obs, "action": action}

        model = torch.nn.Module()
        model.eval()
        diffusion = bc_train.Diffusion(torch.device("cpu"), **bc_train.SCHEDULE)
        predict = lambda m, d, obs: torch.zeros((obs["state"].shape[0], 20, 29))
        result = rt_dagger_train.evaluate_validation(
            predict, model, diffusion, FakeData(), groups,
            torch.zeros(29), torch.ones(29), torch.device("cpu"), 4)
        return result, core

    def test_overall_is_core_4_groups_and_native_errors_do_not_dilute(self):
        v1, core = self._eval(1.0)
        v3, _ = self._eval(3.0)
        self.assertEqual(v1["overall"]["samples"], 4 * 2)
        self.assertEqual(v3["overall"]["samples"], 4 * 2)
        self.assertEqual(v1["overall"]["core_groups"], list(core))
        self.assertAlmostEqual(v1["overall"]["prefix4_mse_norm"], 0.0)
        self.assertAlmostEqual(v3["overall"]["prefix4_mse_norm"], 0.0)
        self.assertEqual(v1["overall"], v3["overall"])
        self.assertEqual(set(v1["native_groups"]),
                         {"native_" + t for t in rt_dagger_train.NATIVE_TERRAINS})
        for terrain in rt_dagger_train.NATIVE_TERRAINS:
            self.assertAlmostEqual(
                v1["native_groups"]["native_" + terrain]["prefix4_mse_norm"], 1.0)
            self.assertAlmostEqual(
                v3["native_groups"]["native_" + terrain]["prefix4_mse_norm"], 9.0)
        self.assertAlmostEqual(v1["overall_native"]["prefix4_mse_norm"], 1.0)
        self.assertAlmostEqual(v3["overall_native"]["prefix4_mse_norm"], 9.0)
        self.assertAlmostEqual(v1["overall_all10"]["prefix4_mse_norm"], 0.6)
        self.assertAlmostEqual(v3["overall_all10"]["prefix4_mse_norm"], 5.4)
        gate = rt_dagger_train.candidate_gate(v1, v3)
        self.assertFalse(gate["checks"]["native6_prefix4_mse_le_1.20"])
        self.assertFalse(gate["qualified"])
        self.assertEqual(gate["ratios"]["overall_mse"], 1.0)


class _MiniBC:
    def exposure(self, anchors, followers):
        return np.zeros((3, 576), dtype=np.int64)


class _MiniPlan:
    def __init__(self, world=1, rows_count=4096):
        self.table = np.zeros((rt_dagger_sampling.STEPS, world, 87), dtype="<i4")
        self.rows = [
            rt_dagger_data.Row(
                i % 64, "mini-%d" % (i % 64), i % 8, 10 + i,
                "straight" if i % 2 == 0 else "turn", 8 if i % 2 == 0 else 6,
                i % 2, None, None, 10000, "approach" if i % 2 == 0 else "t0", 2)
            for i in range(rows_count)
        ]
        for step in range(rt_dagger_sampling.STEPS):
            b, n, m = rt_dagger_sampling.CYCLE[step % 5]
            for rank in range(world):
                row = self.table[step, rank]
                row[:m] = 0
                row[m:b] = 0
                base = (step * 997 + rank * (rows_count // world)) % (rows_count - n)
                row[b:64] = (base + np.arange(n)) % rows_count
                row[64:64 + m] = 0
        self.bc = _MiniBC()
        self.capacity = {}
        self.sha256 = hashlib.sha256(
            b"mini-plan-table" + self.table.tobytes()).hexdigest()
        self.index_sha256 = hashlib.sha256(
            b"mini-plan-index" + self.table.tobytes()).hexdigest()
        self.max_d = 5

    def prefix(self, end):
        return hashlib.sha256(self.table[:end].tobytes()).hexdigest()

    def batch(self, step, rank):
        row = self.table[step - 1, rank]
        b, n, m = rt_dagger_sampling.CYCLE[(step - 1) % 5]
        return row[:b], np.arange(m), row[64:64 + m], row[b:64]

    def indices(self, start, end):
        block = self.table[start:end]
        b = np.array([rt_dagger_sampling.CYCLE[i % 5][0] for i in range(start, end)])
        mask = np.broadcast_to(np.arange(64) < b[:, None, None], block[:, :, :64].shape)
        f = block[:, :, 64:]
        return block[:, :, :64][mask], f[f >= 0], block[:, :, :64][~mask]

    def report(self):
        return {"seed_scope": "mini", "sha256": self.sha256,
                "index_sha256": self.index_sha256, "seeds": [], "bc_runs": ["mini"],
                "protected": [], "segments": [], "capacity": {},
                "max_d": 5, "old_direct_total": 0, "old_follower_total": 0,
                "old_window_touch_total": 0, "old_window_touch_max": 0,
                "d_draw_histogram": {}}


class _MiniRTData:
    def __init__(self, root, write_stats=True):
        if write_stats is not False:
            raise ValueError("write_stats must be False")
        self.norm_path = Path(root) / "normalizer.json"
        self.provenance = {"normalizer_written": False,
                           "counts": {"train": 1, "val": 1},
                           "train": ["mini"], "val": ["mini"]}
        self._runs = []

    def fetch(self, ids, split, device, augment=False):
        ids = np.asarray(ids, dtype=np.int64)
        b = len(ids)
        if augment:
            _ = torch.rand(3)
            _ = np.random.rand(2)
            _ = random.random()
        mean = float(ids.mean()) if b else 0.0
        obs = {
            "state": torch.full((b, 10, 114), mean),
            "base_velocity_valid": torch.zeros((b, 10), dtype=torch.bool),
            "command": torch.zeros((b, 10, 3)),
            "upper_reference": torch.zeros((b, 10, 15)),
            "pointmap": torch.zeros((b, 4, 4, 54, 96)),
            "depth_age": torch.zeros((b, 4)),
        }
        return {
            "obs": obs,
            "action": torch.zeros((b, 20, 29)),
            "future_state": torch.zeros((b, 20, 208)),
            "height_scan": torch.zeros((b, 16, 10)),
            "cmd_raw": torch.zeros((b, 3)),
        }


class _MiniSampler:
    def __init__(self, data):
        self.data = data


class _MiniDaggerData:
    def __init__(self, *args, **kwargs):
        self.manifest = {}
        self.lane_report = []
        self.rows = ()

    def fetch(self, ids, device):
        ids = np.asarray(ids, dtype=np.int64)
        v = float(ids.mean()) if len(ids) else 0.0
        return {"y": torch.full((len(ids), 29), v, dtype=torch.float32, device=device),
                "meta": {}}


class _MiniObjective(torch.nn.Module):
    def __init__(self, norm, d_beta=1.0):
        super().__init__()
        self.d_beta = d_beta

    def forward(self, model, diffusion, batch, pair_rows, following, dagger,
                step, audit=False):
        loss = sum(p.float().pow(2).sum() for p in model.parameters()) * 1e-4
        terms = {
            "loss_bc": loss.detach(),
            "loss_d": loss.detach() * 0.3,
            "d_raw_mae_rad": torch.tensor(0.0),
            "d_fused_mae_rad": torch.tensor(0.0),
        }
        return loss, terms


def _mini_components():
    metas = {i: {"split": "train" if i < 38 else "val"} for i in range(46)}

    def manifest(root):
        return {k: dict(v) for k, v in metas.items()}

    return {
        "RTData": _MiniRTData,
        "Sampler": _MiniSampler,
        "DaggerData": _MiniDaggerData,
        "DaggerObjective": _MiniObjective,
        "DaggerTrainModule": rt_dagger_loss.DaggerTrainModule,
        "predict": lambda model, diffusion, obs: torch.zeros(
            (obs["state"].shape[0], 20, 29), device=obs["state"].device),
        "PointMapCommandCFGDenoiser": pointmap_cmdcfg.PointMapCommandCFGDenoiser,
        "TwoPassPointMapCmdCFG": pointmap_cmdcfg.TwoPassPointMapCmdCFG,
        "bc_manifest": manifest,
        "bc_manifest_sha256": "c" * 64,
        "bc_batch_counts": {"train": 38, "val": 8},
        "bc_counts": {"train": 1, "val": 1},
    }


class PauseResumeTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.base = _tmpdir("p1dagger_pause_")
        cls.bc = cls.base / "bc"
        cls.bc.mkdir()
        cls.dag = cls.base / "dagger"
        cls.dag.mkdir()
        cls.norm = cls.bc / "normalizer.json"
        cls.norm.write_text(json.dumps({"format": "test_normalizer",
                                        "fields": _normalizer_fields()}))
        cls.norm_sha = _sha(cls.norm)
        model = pointmap_cmdcfg.PointMapCommandCFGDenoiser(
            width=32, layers=1, heads=4, num_steps=100, history_window=4)
        raw = {k: v.detach().cpu().contiguous() for k, v in model.state_dict().items()}
        cls.ema_sha = bc_train.state_dict_sha256(raw)
        cls.ckpt = cls.base / "student_step30000.pt"
        payload = {
            "format": bc_train.POLICY_FORMAT,
            "step": 30000,
            "total_steps": 30000,
            "seed": 1,
            "model": raw,
            "ema": raw,
            "model_config": rt_dagger_train._json_safe(model.model_config),
            "diffusion": rt_dagger_train._json_safe(bc_train.SCHEDULE),
            "normalizer_sha256": cls.norm_sha,
            "normalizer_sha": cls.norm_sha,
            "cfg_inference_mode": "off",
        }
        torch.save(payload, str(cls.ckpt))
        cls.ckpt_sha = _sha(cls.ckpt)
        cls.plan = _MiniPlan()

    @classmethod
    def tearDownClass(cls):
        shutil.rmtree(cls.base, ignore_errors=True)

    def _run(self, out, extra=None, components=None):
        argv = [
            "--bc-data", str(self.bc), "--dagger-root", str(self.dag),
            "--init", str(self.ckpt), "--normalizer", str(self.norm),
            "--out", str(out), "--steps", "3", "--warmup", "0",
            "--val-every", "0", "--milestone-steps", "", "--device", "cpu",
        ]
        if extra:
            argv.extend(extra)
        # Use a three-step miniature schedule with the same profile validation.
        with mock.patch.dict(rt_dagger_sampling.PROFILE_STEPS, p1=3, p2=3, p3=3, p3b=3, p4=3), \
                mock.patch.object(rt_dagger_train, "PARENT_SHA", self.ckpt_sha), \
                mock.patch.object(rt_dagger_train, "EMA_PARAM_SHA", self.ema_sha), \
                mock.patch.object(rt_dagger_train, "NORMALIZER_SHA", self.norm_sha), \
                mock.patch.object(rt_dagger_train, "load_components", return_value={}):
            args = rt_dagger_train.parse_args(argv)
            return rt_dagger_train.train(
                args, components=components or _mini_components(), plan=self.plan,
                world_size=1, rank=0, local_rank=0)

    def _assert_equivalent(self, cont_metrics, resumed_metrics, cont_out, resumed_out):
        for key in ("plan_sha256", "plan_index_sha256", "plan_prefix_sha256",
                    "steps_completed", "committed_cursor", "final_online_param_sha256",
                    "final_ema_param_sha256", "optimizer_state_sha256",
                    "rng_by_rank", "ledger_prefix_summary", "train_final"):
            self.assertEqual(cont_metrics[key], resumed_metrics[key], key)
        self.assertEqual(cont_metrics["rng_by_rank"], resumed_metrics["rng_by_rank"])
        ledger_c = json.loads((Path(cont_out) / "ledger.json").read_text())
        ledger_r = json.loads((Path(resumed_out) / "ledger.json").read_text())
        self.assertEqual(ledger_c, ledger_r)
        ckpt_c = torch.load(str(Path(cont_out) / "student_step3.pt"),
                            map_location="cpu", weights_only=True)
        ckpt_r = torch.load(str(Path(resumed_out) / "student_step3.pt"),
                            map_location="cpu", weights_only=True)
        ema_c = bc_train.state_dict_sha256(ckpt_c["ema"])
        ema_r = bc_train.state_dict_sha256(ckpt_r["ema"])
        self.assertEqual(ema_c, ema_r)
        self.assertEqual(ema_c, cont_metrics["final_ema_param_sha256"])
        self.assertEqual(ema_r, resumed_metrics["final_ema_param_sha256"])

    def test_pause_until_2_resume_to_3_matches_continuous_3(self):
        cont_out = self.base / "continuous"
        split_out = self.base / "split"
        cont = self._run(cont_out)
        self.assertFalse(cont["metrics"]["paused"])
        self.assertFalse(cont["metrics"]["resumed"])
        self.assertEqual(cont["metrics"]["steps_completed"], 3)
        self.assertTrue((cont_out / "student_step3.pt").is_file())
        self.assertFalse((cont_out / "student_pause.pt").exists())
        self.assertFalse((cont_out / "resume_state.pt").exists())

        paused = self._run(split_out, ["--until", "2"])
        self.assertTrue(paused["metrics"]["paused"])
        self.assertEqual(paused["metrics"]["committed_cursor"], 2)
        pause_file = split_out / "student_pause.pt"
        state_file = split_out / "resume_state.pt"
        self.assertTrue(pause_file.is_file())
        self.assertTrue(state_file.is_file())
        self.assertEqual(paused["metrics"]["resume_state_sha256"], _sha(state_file))
        raw_pause = torch.load(str(pause_file), map_location="cpu", weights_only=True)
        self.assertEqual(raw_pause["step"], 2)
        self.assertEqual(raw_pause["training_status"], "paused")
        self.assertIs(raw_pause["model"], raw_pause["ema"])
        raw_state = torch.load(str(state_file), map_location="cpu", weights_only=True)
        self.assertEqual(raw_state["committed_cursor"], 2)
        self.assertEqual(raw_state["plan_sha256"], self.plan.sha256)
        self.assertEqual(raw_state["plan_index_sha256"], self.plan.index_sha256)
        self.assertEqual(len(raw_state["rng_by_rank"]), 1)
        self.assertEqual(raw_state["ledger_prefix"]["committed_cursor"], 2)
        self.assertEqual(raw_state["segment_entries"], [])

        resumed = self._run(split_out, [
            "--resume", str(state_file),
            "--resume-state-sha256", _sha(state_file),
        ])
        self.assertFalse(resumed["metrics"]["paused"])
        self.assertTrue(resumed["metrics"]["resumed"])
        self.assertEqual(resumed["metrics"]["status"], "completed")
        self.assertEqual(resumed["metrics"]["steps_completed"], 3)
        self.assertFalse(pause_file.exists())
        self.assertFalse(state_file.exists())
        self.assertTrue((split_out / "student_step3.pt").is_file())
        self._assert_equivalent(cont["metrics"], resumed["metrics"], cont_out, split_out)

    def test_resume_rejects_plan_ledger_sha_and_world_drift(self):
        out = self.base / "drift_base"
        paused = self._run(out, ["--until", "2"])
        self.assertTrue(paused["metrics"]["paused"])
        state_file = out / "resume_state.pt"
        good_sha = _sha(state_file)
        with self.assertRaises(ValueError):
            self._run(out, ["--resume", str(state_file),
                            "--resume-state-sha256", "0" * 64])

        def _drift(name, mutate, needle):
            copy_dir = self.base / ("drift_" + name)
            shutil.copytree(out, copy_dir)
            for report in ("metrics.json", "provenance.json"):
                (copy_dir / report).unlink(missing_ok=True)
            state = torch.load(str(copy_dir / "resume_state.pt"),
                               map_location="cpu", weights_only=True)
            mutate(state)
            torch.save(state, str(copy_dir / "resume_state.pt"))
            with self.assertRaisesRegex(ValueError, needle):
                self._run(copy_dir, ["--resume", str(copy_dir / "resume_state.pt")])

        _drift("plan", lambda s: s.__setitem__("plan_sha256", "0" * 64), "plan_sha256")
        _drift("world", lambda s: s.__setitem__("world_size", 2), "world_size")
        _drift("ledger", lambda s: s["ledger_prefix"].__setitem__(
            "d_total", s["ledger_prefix"]["d_total"] + 1), "D cursor budget")
        self.assertEqual(_sha(state_file), good_sha)

    def test_three_rank_segmented_early_stop(self):
        import torch.distributed as dist
        import torch.multiprocessing as mp
        if not dist.is_gloo_available():
            self.skipTest("gloo not available")
        out = self.base / "early_stop"
        mp.spawn(_early_stop_worker, args=(str(self.base), self.ema_sha), nprocs=3, join=True)
        metrics = json.loads((out / "metrics.json").read_text())
        self.assertEqual(metrics["status"], "auto_stopped")
        self.assertTrue(metrics["auto_stop"]["triggered"])
        self.assertFalse(metrics["paused"])
        self.assertEqual((metrics["steps_requested"], metrics["until"], metrics["steps_completed"]),
                         (3000, 1000, 500))
        self.assertEqual([(r["rank"], r["step"], r["status"]) for r in metrics["resources"]],
                         [(rank, 500, "auto_stopped") for rank in range(3)])
        self.assertFalse(any("pause" in path.name or "resume" in path.name or
                             path.name.endswith(".pending") for path in out.iterdir()))

    def test_p3b_real_objective_weight_provenance_and_resume(self):
        class SyntheticDagger(_MiniDaggerData):
            def fetch(self, ids, device):
                b = len(ids)
                obs = rt_dagger_train.fixed_gate_obs(b, device)
                meta = dict(cmd=obs["command"][:, -1], prev_cmd=obs["command"][:, -2],
                            prev_ready=torch.ones(b, dtype=torch.bool),
                            prev_fused4=torch.zeros(b, 4, 29))
                return obs, torch.zeros(b, 29), meta

        components = _mini_components()
        components.update(DaggerData=SyntheticDagger, DaggerObjective=rt_dagger_train.DaggerObjective)
        out = self.base / "p3b_split"
        continuous = self.base / "p3b_continuous"
        argv = ["--budget-profile", "p3b", "--d-weight", "0.22", "--d-beta", "0.5",
                "--milestone-steps", "2,3"]
        weights = {"bc": .78, "d": .22}
        baseline = self._run(continuous, argv, components)
        self._run(out, argv + ["--until", "2"], components)
        for name in ("student_pause.pt", "resume_state.pt", "student_step2.pt"):
            artifact = torch.load(str(out / name), map_location="cpu", weights_only=True)
            self.assertEqual(artifact["loss_weights"], weights)
            if name == "resume_state.pt":
                self.assertEqual(artifact["config"]["loss_weights"], weights)
        resume = ["--resume", str(out / "resume_state.pt")]
        with self.assertRaisesRegex(ValueError, "loss_weights"):
            self._run(out, argv + resume + ["--d-weight", "0.3"], components)
        resumed = self._run(out, argv + resume, components)
        self._assert_equivalent(baseline["metrics"], resumed["metrics"], continuous, out)
        for name in ("metrics.json", "provenance.json"):
            artifact = json.loads((out / name).read_text())
            self.assertEqual(artifact["loss_weights"], weights)
            if name == "provenance.json":
                self.assertEqual(artifact["config"]["loss_weights"], weights)
        final = torch.load(str(out / "student_step3.pt"), map_location="cpu", weights_only=True)
        self.assertEqual(final["loss_weights"], weights)
        terms = resumed["metrics"]["train_final"]
        self.assertAlmostEqual(terms["loss"], .78 * terms["loss_bc"] + .22 * terms["loss_d"], places=5)

    def test_legacy_default_resume_without_weight_metadata(self):
        out = self.base / "legacy"
        self._run(out, ["--until", "2"])
        payload, state, sha = rt_dagger_train._read_resume(out / "resume_state.pt")
        for record in (payload, state, state["config"]):
            self.assertEqual(record.pop("loss_weights"), {"bc": .7, "d": .3})
        argv = ["--resume", str(out / "resume_state.pt")]
        with mock.patch.object(rt_dagger_train, "_read_resume", return_value=(payload, state, sha)):
            with self.assertRaisesRegex(ValueError, "config mismatch"):
                self._run(out, argv + ["--d-weight", ".22"])
            resumed = self._run(out, argv)
        self.assertEqual(resumed["metrics"]["loss_weights"], {"bc": .7, "d": .3})

    def test_p4_extra_bc_frozen_splits_manifest_and_resume(self):
        self.bc = self.base / "p4_bc"
        extra, out = self.base / "p4_extra", self.base / "p4_out"
        for i, job in enumerate(rt_scene.jobs()):
            _tiny_bc_run(self.bc / job["split"] / str(i), job["seed"], job["scenario"], job["split"])
        self.norm = Path(shutil.copy(self.norm, self.bc))
        for i, scenario in enumerate(rt_dagger_train.EXTRA_BC_SCENARIOS * 6):
            _tiny_bc_run(extra / str(100 - i), 89000000 + i, scenario)
        before = {p: _sha(p) for p in self.bc.rglob("*") if p.is_file()}
        original = rt_data.RTData(self.bc, write_stats=False)
        combined = rt_dagger_train._load_bc_data(rt_data.RTData, self.bc, extra)
        self.assertIsInstance(combined, rt_data.RTData)
        self.assertEqual(combined.provenance["val"], original.provenance["val"])
        self.assertEqual(combined.provenance["counts"], {"train": 56, "val": 8})
        for key in ("run_idx", "t", "env"):
            np.testing.assert_array_equal(combined._splits["val"][key], original._splits["val"][key])
        for key, pool in original._splits["val"]["pools"].items():
            np.testing.assert_array_equal(combined._splits["val"]["pools"][key], pool)
        np.testing.assert_array_equal(combined._splits["train"]["run_idx"][-18:], np.arange(46, 64))
        batch = combined.fetch([55], "train", "cpu")
        self.assertEqual(tuple(batch["action"].shape), (1, 20, 29))
        self.assertEqual(tuple(batch["future_state"].shape), (1, 20, 208))
        lines = "".join("{}  {}\n".format(_sha(p), p.relative_to(extra).as_posix())
                        for p in sorted(extra.glob("*/*")))
        expected = dict(path=str(extra), run_count=18, run_names=sorted(p.name for p in extra.iterdir()),
                        sha256=hashlib.sha256(lines.encode()).hexdigest())
        self.assertEqual(combined.extra_bc_manifest, expected)
        self.assertEqual(combined.provenance["train"], original.provenance["train"] + expected["run_names"])
        components = _mini_components()
        components.update(RTData=rt_data.RTData, bc_counts={"train": 38, "val": 8})
        components["bc_manifest"] = mock.Mock(wraps=components["bc_manifest"])
        components["DaggerData"] = mock.Mock(wraps=_MiniDaggerData)
        profile = ["--budget-profile", "p4"]
        argv = profile + ["--extra-bc-train-dir", str(extra)]
        paused = self._run(out, argv + ["--until", "2"], components)
        components["bc_manifest"].assert_called_once_with(self.bc)
        self.assertEqual(components["DaggerData"].call_args.kwargs["expected_runs"], 58)
        self.assertEqual(paused["metrics"]["bc_manifest"]["bc_counts"], {"train": 38, "val": 8})
        state = out / "resume_state.pt"
        self.assertEqual(torch.load(str(state), map_location="cpu", weights_only=True)["extra_bc_manifest"],
                         expected)
        resume = ["--resume", str(state)]
        moved = self.base / "p4_moved"
        extra.rename(moved)
        for args in (profile, profile + ["--extra-bc-train-dir", str(moved)]):
            with self.assertRaisesRegex(ValueError, "Resume extra_bc_manifest"):
                self._run(out, args + resume, components)
        moved.rename(extra)
        meta = extra / "100" / "bc.json"
        content = meta.read_bytes()
        meta.write_bytes(content + b"\n")
        with self.assertRaisesRegex(ValueError, "Resume extra_bc_manifest"):
            self._run(out, argv + resume, components)
        meta.write_bytes(content)
        resumed = self._run(out, argv + resume, components)
        self.assertTrue(resumed["metrics"]["resumed"])
        for name in ("metrics.json", "provenance.json"):
            self.assertEqual(json.loads((out / name).read_text())["extra_bc_manifest"], expected)
        self.assertEqual(before, {p: _sha(p) for p in self.bc.rglob("*") if p.is_file()})

    def test_p3_provenance_weights_only_and_resume(self):
        out = self.base / "p3_split"
        continuous = self.base / "p3_continuous"
        argv = ["--budget-profile", "p3", "--d-beta", "0.5", "--milestone-steps", "2,3"]
        baseline = self._run(continuous, argv)
        self._run(out, argv + ["--until", "2"])
        def check(record):
            self.assertIs(type(record["d_beta"]), float)
            self.assertIs(type(record["budget_profile"]), str)
            self.assertEqual((record["d_beta"], record["budget_profile"]), (.5, "p3"))
        for filename in ("student_pause.pt", "resume_state.pt", "student_step2.pt"):
            check(torch.load(str(out / filename), map_location="cpu", weights_only=True))
        resume = ["--resume", str(out / "student_pause.pt")]
        with self.assertRaisesRegex(ValueError, "D config"):
            self._run(out, argv + resume + ["--d-beta", "1.0"])
        resumed = self._run(out, argv + resume)
        self._assert_equivalent(baseline["metrics"], resumed["metrics"], continuous, out)
        for name in ("metrics.json", "provenance.json", "plan.json"):
            artifact = json.loads((out / name).read_text())
            check(artifact)
            if name == "plan.json":
                check(artifact["report"])
            if name == "provenance.json":
                check(artifact["config"])
                check(artifact["plan"])
        check(torch.load(str(out / "student_step3.pt"), map_location="cpu", weights_only=True))

    def test_milestones_saved_when_val_every_zero(self):
        out = self.base / "milestone_only"
        res = self._run(out, ["--milestone-steps", "2"])
        self.assertEqual(res["metrics"]["status"], "completed")
        self.assertEqual(res["metrics"]["steps_completed"], 3)
        self.assertIsNone(res["metrics"]["val_before"])
        self.assertTrue((out / "student_step2.pt").is_file())
        self.assertTrue((out / "student_step3.pt").is_file())
        by_step = {entry["step"]: entry for entry in res["metrics"]["checkpoints"]}
        self.assertEqual(by_step[2]["status"], "milestone")
        self.assertEqual(by_step[3]["status"], "completed")
        self.assertEqual(rt_dagger_train._resolve_device("cpu"), torch.device("cpu"))


def _early_stop_worker(rank, base, ema_sha):
    from datetime import timedelta
    import torch.distributed as dist

    base = Path(base)
    torch.set_num_threads(1)
    dist.init_process_group("gloo", init_method="file://" + str(base / "early_stop_init"),
                            rank=rank, world_size=3, timeout=timedelta(seconds=90))
    try:
        checkpoint = base / "student_step30000.pt"
        norm = base / "bc" / "normalizer.json"
        args = rt_dagger_train.parse_args([
            "--bc-data", str(norm.parent), "--dagger-root", str(base / "dagger"),
            "--init", str(checkpoint), "--normalizer", str(norm), "--device", "cpu",
            "--out", str(base / "early_stop"), "--budget-profile", "p3", "--d-beta", "0.5",
            "--steps", "3000", "--until", "1000", "--val-every", "500", "--val-per-group", "1",
        ])
        # Unique synthetic indices exercise the real 500-step cross-rank slice audit.
        table = np.arange(3000 * 3 * 87, dtype="<i4").reshape(3000, 3, 87)
        digest = hashlib.sha256(table.tobytes()).hexdigest()
        plan = rt_dagger_sampling.FrozenPlan(
            table, digest, "index", dict(sha256=digest, index_sha256="index", budget_profile="p3"))
        groups = {str(i): [0] for i in range(10)}
        with mock.patch.object(rt_dagger_train, "PARENT_SHA", _sha(checkpoint)), \
                mock.patch.object(rt_dagger_train, "EMA_PARAM_SHA", ema_sha), \
                mock.patch.object(rt_dagger_train, "NORMALIZER_SHA", _sha(norm)), \
                mock.patch.object(rt_dagger_train, "load_components", return_value={}), \
                mock.patch.object(rt_dagger_train, "evaluate_validation",
                                  side_effect=[_val_result(), _val_result(overall=.05)]):
            rt_dagger_train.train(args, components=_mini_components(), plan=plan, world_size=3,
                                  rank=rank, local_rank=rank, initial_val_groups=groups)
    finally:
        dist.destroy_process_group()


def _ddp_worker(rank, world_size, rendezvous, out_dir):
    import torch.distributed as dist
    from torch.nn.parallel import DistributedDataParallel as DDP
    import rt_dagger_loss as rdl

    torch.set_num_threads(1)
    dist.init_process_group("gloo", init_method="file://" + rendezvous,
                            rank=rank, world_size=world_size)
    try:
        if world_size == 3:
            plan = None
            if rank == 0:
                table = np.arange(3000 * 3 * 87, dtype="<i4").reshape(3000, 3, 87)
                report = dict(sha256="test", index_sha256="index", budget_profile="p3")
                plan = rt_dagger_sampling.FrozenPlan(table, "test", "index", report)
            plan = rt_dagger_train.broadcast_plan(plan, rank, world_size)
            assert plan.batch(3000, rank)[0][0] == (2999 * 3 + rank) * 87
            assert not plan.table.flags.writeable
            digests = rt_dagger_train._gather_object(plan.prefix(3000), world_size)
            assert len(set(digests)) == 1
        torch.manual_seed(123)
        model = torch.nn.Linear(3, 2)
        objective = torch.nn.Module()

        def objective_forward(model_arg, x, y):
            pred = model_arg(x)
            loss = ((pred - y) ** 2).mean()
            return loss, {"loss": loss.detach()}

        objective.forward = objective_forward
        train_module = rdl.DaggerTrainModule(model, objective)
        ddp = DDP(train_module)
        x = torch.full((4, 3), float(rank + 1))
        y = torch.zeros((4, 2))
        loss, terms = ddp(x, y)
        loss.backward()
        grad = model.weight.grad.detach().clone()
        gathered = [torch.empty_like(grad) for _ in range(world_size)]
        dist.all_gather(gathered, grad)
        equal = bool(all(torch.allclose(gathered[0], g) for g in gathered))
        result = {
            "rank": int(rank),
            "grads_equal": equal,
            "raw_keys": list(model.state_dict().keys()),
            "wrapper_keys": list(ddp.state_dict().keys()),
            "loss": float(loss.detach().item()),
        }
        Path(out_dir, "rank{}.json".format(rank)).write_text(json.dumps(result))
    finally:
        dist.destroy_process_group()


class DdpGlooTests(unittest.TestCase):
    def test_two_process_gloo_single_module_boundary(self):
        self._check_ranks(2)

    def test_three_process_gloo_p3_broadcast_and_gradients(self):
        self._check_ranks(3)

    def _check_ranks(self, world):
        import torch.distributed as dist
        import torch.multiprocessing as mp
        if not dist.is_gloo_available():
            self.skipTest("gloo not available")
        base = _tmpdir("p1dagger_ddp_")
        try:
            rendezvous = str(base / "rendezvous")
            ctx = mp.get_context("spawn")
            procs = [ctx.Process(target=_ddp_worker, args=(rank, world, rendezvous, str(base)))
                     for rank in range(world)]
            for proc in procs:
                proc.start()
            for proc in procs:
                proc.join(120)
                self.assertEqual(proc.exitcode, 0)
            results = [json.loads((base / "rank{}.json".format(r)).read_text())
                       for r in range(world)]
            self.assertTrue(all(r["grads_equal"] for r in results))
            self.assertTrue(all(all(not k.startswith("module.") for k in r["raw_keys"])
                                for r in results))
            self.assertTrue(all(any(k.startswith("module.") for k in r["wrapper_keys"])
                                for r in results))
        finally:
            shutil.rmtree(base, ignore_errors=True)


if __name__ == "__main__":
    unittest.main()
