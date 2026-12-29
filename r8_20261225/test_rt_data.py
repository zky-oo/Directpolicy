"""CPU unit tests for R8-v2 rt_data.py using temporary synthetic data only."""
from pathlib import Path
import json
import sys
import tempfile
import types
import unittest
from unittest import mock

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

import bc_train  # noqa: E402
import rt_data  # noqa: E402
import test_bc_data  # noqa: E402
from bc_data import HISTORY, HORIZON, STATE_DIM, ACTION_DIM, FUTURE_DIM, PM_H, PM_W  # noqa: E402


def _make_rt_root(tmp, *, dead=None, future_avail=False):
    root = test_bc_data._make_root(tmp, dead=dead, future_avail=future_avail)
    for split in ("train", "val"):
        for rd in sorted((root / split).iterdir()):
            meta = json.loads((rd / "bc.json").read_text(encoding="utf-8"))
            meta["rt_job"] = dict(
                seed=meta["seed"], scenario=meta["scenario"], split=split, n=meta["n"],
                variant="normal", delay_substeps=6, dr=False)
            meta["rt_physics"] = dict(
                parameters=dict(static=1.0, dynamic=0.85, foot_mu_left=1.0, foot_mu_right=1.0),
                initial={})
            meta["delay_substeps"] = 6
            meta["delay_ticks"] = 15
            meta["delay_ms"] = 30.0
            meta["delay_nominal_ms"] = 30.0
            meta["depth_augment_at_capture"] = False
            (rd / "bc.json").write_text(json.dumps(meta), encoding="utf-8")
            with np.load(rd / "ticks.npz", allow_pickle=False) as z:
                ticks = {k: z[k] for k in z.files}
            T, N = ticks["live"].shape
            base = (meta["seed"] % 100) * 1e-3
            scan = (np.arange(160, dtype=np.float32).reshape(16, 10)[None, None] * 1e-3
                    + base
                    + np.arange(T, dtype=np.float32)[:, None, None, None] * 1e-5
                    + np.arange(N, dtype=np.float32)[None, :, None, None] * 1e-5)
            ticks["height_scan"] = scan.astype(np.float32)
            np.savez_compressed(rd / "ticks.npz", **ticks)
    return root


def _stub_sampling(calls, marker_std=0.25):
    mod = types.ModuleType("rt_sampling")

    def fit_scales(norm):
        calls.append("fit_scales")
        out = json.loads(json.dumps(norm))
        out["fit_scales_applied"] = True
        out["fields"]["action"]["std"][15:29] = [marker_std] * 14
        return out

    mod.fit_scales = fit_scales
    return mod


class TestRTData(unittest.TestCase):
    def test_rank_normalizer_write_read_and_lineage(self):
        with tempfile.TemporaryDirectory() as td:
            root = _make_rt_root(td)
            (root / "normalizer.json").write_text(json.dumps({"format": "stale"}), encoding="utf-8")
            calls = []
            stub = _stub_sampling(calls)
            with mock.patch.dict(sys.modules, {"rt_sampling": stub}):
                data = rt_data.RTData(root, write_stats=True)
            self.assertEqual(calls, ["fit_scales"])
            norm_raw = (root / "normalizer.json").read_bytes()
            norm = json.loads(norm_raw)
            self.assertTrue(norm["fit_scales_applied"])
            self.assertEqual(norm["fit_split"], "train")
            self.assertEqual(norm["fit_episode_ids"], ["train_straight", "train_turn"])
            self.assertEqual(norm["fit_seeds"], [11, 12])
            self.assertAlmostEqual(float(data.std_act[15]), 0.25)
            self.assertEqual(data.provenance["normalizer_written"], True)
            data_root, norm_path, norm_sha, manifest_path, manifest_sha = bc_train.verify_data_lineage(root, data)
            self.assertEqual(data_root, root.resolve())
            self.assertEqual(norm_path, (root / "normalizer.json").resolve())
            self.assertIsNone(manifest_path)
            self.assertIsNone(manifest_sha)
            self.assertEqual(len(norm_sha), 64)
            mtime = (root / "normalizer.json").stat().st_mtime_ns
            calls.clear()
            stub2 = _stub_sampling(calls)
            def fail(_):
                raise AssertionError("write_stats=False must not fit or call fit_scales")
            stub2.fit_scales = fail
            with mock.patch.dict(sys.modules, {"rt_sampling": stub2}):
                data_ro = rt_data.RTData(root, write_stats=False)
            self.assertEqual(calls, [])
            self.assertEqual((root / "normalizer.json").read_bytes(), norm_raw)
            self.assertEqual((root / "normalizer.json").stat().st_mtime_ns, mtime)
            self.assertEqual(data_ro.provenance["normalizer_written"], False)
            np.testing.assert_array_equal(data_ro.mean_state, data.mean_state)
            np.testing.assert_array_equal(data_ro.std_act, data.std_act)

    def test_strict_rt_job_height_scan_contract(self):
        def check(mutator, regex):
            with tempfile.TemporaryDirectory() as td:
                root = _make_rt_root(td)
                mutator(root)
                with mock.patch.dict(sys.modules, {"rt_sampling": _stub_sampling([])}):
                    with self.assertRaisesRegex(ValueError, regex):
                        rt_data.RTData(root, write_stats=True)

        def drop_job(root):
            p = root / "train" / "train_straight" / "bc.json"
            m = json.loads(p.read_text()); m.pop("rt_job"); p.write_text(json.dumps(m))
        check(drop_job, "rt_job")

        def bad_seed(root):
            p = root / "train" / "train_straight" / "bc.json"
            m = json.loads(p.read_text()); m["rt_job"]["seed"] = 999; p.write_text(json.dumps(m))
        check(bad_seed, "rt_job seed mismatch")

        def drop_physics(root):
            p = root / "val" / "val_straight" / "bc.json"
            m = json.loads(p.read_text()); m.pop("rt_physics"); p.write_text(json.dumps(m))
        check(drop_physics, "rt_physics")

        def drop_scan(root):
            p = root / "train" / "train_straight" / "ticks.npz"
            with np.load(p, allow_pickle=False) as z:
                arrs = {k: z[k] for k in z.files if k != "height_scan"}
            np.savez_compressed(p, **arrs)
        check(drop_scan, "height_scan")

        def bad_scan_shape(root):
            p = root / "val" / "val_turn" if (root / "val" / "val_turn").exists() else root / "val" / "val_straight"
            p = p / "ticks.npz"
            with np.load(p, allow_pickle=False) as z:
                arrs = {k: z[k] for k in z.files}
            arrs["height_scan"] = arrs["height_scan"][..., :8]
            np.savez_compressed(p, **arrs)
        check(bad_scan_shape, "height_scan shape")

        def missing_depth_flag(root):
            p = root / "train" / "train_straight" / "bc.json"
            m = json.loads(p.read_text()); m.pop("depth_augment_at_capture"); p.write_text(json.dumps(m))
        check(missing_depth_flag, "depth_augment_at_capture")

        def baked_depth_flag(root):
            p = root / "train" / "train_straight" / "bc.json"
            m = json.loads(p.read_text()); m["depth_augment_at_capture"] = True; p.write_text(json.dumps(m))
        check(baked_depth_flag, "depth_augment_at_capture")

    def test_fetch_contract_and_parent_equivalent_pointmaps(self):
        with tempfile.TemporaryDirectory() as td:
            root = _make_rt_root(td)
            with mock.patch.dict(sys.modules, {"rt_sampling": _stub_sampling([])}):
                data = rt_data.RTData(root, write_stats=True)
            for split in ("train", "val"):
                data._frame_cache.clear()
                d = data._splits[split]
                ids = np.unique(np.linspace(0, d["n"] - 1, min(5, d["n"])).astype(np.int64))
                ri = d["run_idx"][ids]; ts = d["t"][ids]; es = d["env"][ids]
                with mock.patch.object(
                        rt_data, "depth_to_pointmap_torch",
                        wraps=rt_data.depth_to_pointmap_torch) as proj:
                    out = data.fetch(ids, split, "cpu", augment=False)
                self.assertEqual(proj.call_count, 1)
                self.assertEqual(len(data._frame_cache), 0)
                ref = data._obs_for_samples(ri, ts, es)
                B = len(ids)
                self.assertEqual(set(out), {"obs", "action", "future_state", "height_scan", "cmd_raw"})
                self.assertEqual(set(out["obs"]), set(ref))
                self.assertEqual(out["obs"]["state"].shape, (B, HISTORY, STATE_DIM))
                self.assertEqual(out["obs"]["base_velocity_valid"].dtype, torch.bool)
                self.assertFalse(bool(out["obs"]["base_velocity_valid"].any()))
                self.assertEqual(out["obs"]["command"].shape, (B, HISTORY, 3))
                self.assertEqual(out["obs"]["upper_reference"].shape, (B, HISTORY, 15))
                self.assertEqual(out["obs"]["pointmap"].shape, (B, 4, 4, PM_H, PM_W))
                self.assertEqual(out["obs"]["depth_age"].shape, (B, 4))
                self.assertEqual(out["action"].shape, (B, HORIZON, ACTION_DIM))
                self.assertEqual(out["future_state"].shape, (B, HORIZON, FUTURE_DIM))
                self.assertEqual(out["height_scan"].shape, (B, 16, 10))
                self.assertEqual(out["cmd_raw"].shape, (B, 3))
                for key in ("state", "command", "upper_reference", "depth_age"):
                    np.testing.assert_allclose(out["obs"][key].numpy(), ref[key], atol=1e-6)
                p = out["obs"]["pointmap"].numpy()
                r = ref["pointmap"]
                self.assertLess(float(np.max(np.abs(p - r))), 1e-4)
                self.assertTrue(np.isfinite(p).all())
                np.testing.assert_allclose(p[..., 3, :, :], r[..., 3, :, :], atol=1e-6)
                np.testing.assert_allclose(out["action"].numpy(),
                                           data._action_for_samples(ri, ts, es), atol=0)
                np.testing.assert_allclose(out["future_state"].numpy(),
                                           data._future_normalized_for_samples(ri, ts, es), atol=0)
                for j, idx in enumerate(ids):
                    rd = data._run_data[int(ri[j])]
                    t = int(ts[j]); e = int(es[j])
                    np.testing.assert_array_equal(out["height_scan"][j].numpy(),
                                                  rd.ticks["height_scan"][t, e])
                    np.testing.assert_array_equal(out["cmd_raw"][j].numpy(),
                                                  rd.ticks["cmd"][t, e, :3])
                    np.testing.assert_array_equal(out["obs"]["depth_age"][j].numpy(),
                                                  rd.ticks["age"][t, e])
                c = out["future_state"][..., 192:196]
                self.assertTrue(bool(((c == 0) | (c == 1)).all()))
                # Single-sample fetch matches the corresponding batch row.
                for j in (0, B - 1):
                    one = data.fetch(ids[j:j + 1], split, "cpu", augment=False)
                    np.testing.assert_allclose(one["obs"]["pointmap"].numpy(),
                                               out["obs"]["pointmap"][j:j + 1].numpy(), atol=1e-6)
                    np.testing.assert_allclose(one["action"].numpy(),
                                               out["action"][j:j + 1].numpy(), atol=0)
                    np.testing.assert_allclose(one["height_scan"].numpy(),
                                               out["height_scan"][j:j + 1].numpy(), atol=0)

    def test_visibility_check_matches_parent(self):
        with tempfile.TemporaryDirectory() as td:
            root = _make_rt_root(td, future_avail=True)
            with mock.patch.dict(sys.modules, {"rt_sampling": _stub_sampling([])}):
                data = rt_data.RTData(root, write_stats=True)
            d = data._splits["val"]
            idx = int(np.flatnonzero(d["env"] == 0)[0])
            with self.assertRaisesRegex(ValueError, "Future depth"):
                data.fetch(np.array([idx], np.int64), "val", "cpu", augment=False)

    def test_augment_single_layer_reproducible_no_drift(self):
        with tempfile.TemporaryDirectory() as td:
            root = _make_rt_root(td)
            with mock.patch.dict(sys.modules, {"rt_sampling": _stub_sampling([])}):
                data = rt_data.RTData(root, write_stats=True)
            self.assertEqual(set(rt_data.PM_AUG_RECIPE),
                             {"depth_noise_std_m", "pixel_dropout_p", "pitch_jitter_deg", "z_jitter_m"})
            self.assertFalse(hasattr(data, "_odom_distance"))
            ids = np.arange(min(4, data._splits["train"]["n"]), dtype=np.int64)
            base = data.fetch(ids, "train", "cpu", augment=False)
            torch.manual_seed(123)
            a1 = data.fetch(ids, "train", "cpu", augment=True)
            torch.manual_seed(123)
            a2 = data.fetch(ids, "train", "cpu", augment=True)
            self.assertTrue(torch.equal(a1["obs"]["pointmap"], a2["obs"]["pointmap"]))
            self.assertFalse(torch.equal(a1["obs"]["pointmap"], base["obs"]["pointmap"]))
            for key in base["obs"]:
                if key == "pointmap":
                    continue
                self.assertTrue(torch.equal(a1["obs"][key], base["obs"][key]))
            for key in ("action", "future_state", "height_scan", "cmd_raw"):
                self.assertTrue(torch.equal(a1[key], base[key]))
            pm = a1["obs"]["pointmap"]
            self.assertTrue(bool(torch.isfinite(pm).all()))
            valid = pm[..., 3, :, :]
            self.assertTrue(bool(((valid == 0) | (valid == 1)).all()))

            orig_proj = rt_data.depth_to_pointmap_torch
            orig_align = rt_data.align_torch
            orig_rand = rt_data.randomize_pointmap
            captured = {}

            def proj_spy(*args, **kwargs):
                captured["depth_t"] = args[0].detach().clone()
                return orig_proj(*args, **kwargs)

            def align_spy(*args, **kwargs):
                captured["align_drift"] = kwargs.get("drift")
                return orig_align(*args, **kwargs)

            def rand_spy(pm_arg):
                captured["rand_calls"] = captured.get("rand_calls", 0) + 1
                return orig_rand(pm_arg)

            with mock.patch.object(rt_data, "depth_to_pointmap_torch", side_effect=proj_spy) as p1, \
                    mock.patch.object(rt_data, "align_torch", side_effect=align_spy) as al1, \
                    mock.patch.object(rt_data, "randomize_pointmap", side_effect=rand_spy) as rp1:
                torch.manual_seed(0)
                clean = data.fetch(ids, "train", "cpu", augment=False)
            clean_depth = captured.pop("depth_t")
            self.assertTrue(torch.equal(clean["obs"]["pointmap"], base["obs"]["pointmap"]))
            with mock.patch.object(rt_data, "depth_to_pointmap_torch", side_effect=proj_spy) as p2, \
                    mock.patch.object(rt_data, "align_torch", side_effect=align_spy) as al2, \
                    mock.patch.object(rt_data, "randomize_pointmap", side_effect=rand_spy) as rp2:
                torch.manual_seed(7)
                data.fetch(ids, "train", "cpu", augment=True)
            aug_depth = captured["depth_t"]
            self.assertEqual((p1.call_count, al1.call_count, rp1.call_count), (1, 1, 0))
            self.assertEqual((p2.call_count, al2.call_count, rp2.call_count), (1, 1, 1))
            self.assertIsNone(captured["align_drift"])
            self.assertEqual(captured["rand_calls"], 1)
            self.assertFalse(torch.equal(clean_depth, aug_depth))
            noise = aug_depth - clean_depth
            self.assertGreater(float(noise.std()), 0.003)
            self.assertLess(float(noise.std()), 0.005)
            # Clean train/val fetch is deterministic and has no augmentation call.
            for split in ("train", "val"):
                d = data._splits[split]
                sids = np.arange(min(3, d["n"]), dtype=np.int64)
                with mock.patch.object(rt_data, "randomize_pointmap",
                                       side_effect=AssertionError("no augmentation in eval/val")):
                    c1 = data.fetch(sids, split, "cpu", augment=False)
                    c2 = data.fetch(sids, split, "cpu", augment=False)
                self.assertTrue(torch.equal(c1["obs"]["pointmap"], c2["obs"]["pointmap"]))
                self.assertTrue(torch.equal(c1["action"], c2["action"]))


if __name__ == "__main__":
    unittest.main()
