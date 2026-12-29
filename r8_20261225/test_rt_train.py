"""CPU unit/integration tests for rt_train.py with synthetic collaborators."""
from __future__ import annotations

import json
import os

os.environ["CUDA_VISIBLE_DEVICES"] = ""

import random
import socket
import subprocess
import sys
import tempfile
import unittest
from unittest import mock
from pathlib import Path

import numpy as np
import torch
import torch.multiprocessing as mp

torch.set_num_threads(1)

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

import bc_train  # noqa: E402
import rt_train  # noqa: E402
from bc_train import (  # noqa: E402
    ACTION_DIM, CONTINUOUS_DIM, HISTORY, HORIZON, POINTMAP_SHAPE, PROPRIO_DIM,
    STATE_DIM,
)

INIT_CALLS = []
DRAW_TRACE = []
VAL_CALLS = []
STEP_HASHES = []
NORMALIZER = {
    "format": "rt_test_normalizer_v1",
    "fit_split": "train",
    "fields": {
        "state": {"mean": [0.0] * PROPRIO_DIM, "std": [1.0] * PROPRIO_DIM},
        "command": {"mean": [0.0] * 3, "std": [1.0] * 3},
        "action": {"mean": [0.0] * ACTION_DIM, "std": [1.0] * ACTION_DIM},
        "future_state": {"mean": [0.0] * STATE_DIM, "std": [1.0] * STATE_DIM},
    },
}


class FakeRTData:
    def __init__(self, root, *, write_stats=True):
        self.root = Path(root)
        self.root.mkdir(parents=True, exist_ok=True)
        self.norm_path = self.root / "normalizer.json"
        self.manifest_path = self.root / "manifest.json"
        INIT_CALLS.append((int(os.environ.get("RANK", "0")), bool(write_stats)))
        if write_stats:
            self.norm_path.write_text(json.dumps(NORMALIZER), encoding="utf-8")
            self.manifest_path.write_text(json.dumps({"synthetic_rt": True}), encoding="utf-8")
        elif not self.norm_path.is_file() or not self.manifest_path.is_file():
            raise FileNotFoundError("rank 0 did not write synthetic normalizer/manifest")
        self.provenance = {"source": "test_rt_train_synthetic", "write_stats": bool(write_stats),
                           "train": ["a", "b"], "val": ["c", "d"],
                           "counts": {"train": 100, "val": 8}}

    def fetch(self, ids, split, device, augment=False):
        ids = np.asarray(ids, dtype=np.int64)
        b = len(ids)
        if augment:
            scale = torch.rand(b, device=device)
            _ = np.random.rand(2)
            _ = random.random()
        else:
            scale = torch.zeros(b, device=device)
        state = torch.zeros((b, HISTORY, PROPRIO_DIM), device=device, dtype=torch.float32)
        state[:, :, 0] = scale[:, None]
        obs = {
            "state": state,
            "base_velocity_valid": torch.zeros((b, HISTORY), device=device, dtype=torch.bool),
            "command": torch.zeros((b, HISTORY, 3), device=device, dtype=torch.float32),
            "upper_reference": torch.cat((
                torch.zeros((b, HISTORY, 14), device=device, dtype=torch.float32),
                torch.ones((b, HISTORY, 1), device=device, dtype=torch.float32),
            ), dim=-1),
            "pointmap": torch.zeros((b,) + tuple(POINTMAP_SHAPE), device=device,
                                    dtype=torch.float32),
            "depth_age": torch.zeros((b, 4), device=device, dtype=torch.float32),
        }
        action = torch.full((b, HORIZON, ACTION_DIM), 0.25, device=device, dtype=torch.float32)
        action[:, :, 0] = 0.1 + scale[:, None]
        future = torch.zeros((b, HORIZON, STATE_DIM), device=device, dtype=torch.float32)
        future[..., 192:196] = 1.0
        return {
            "obs": obs,
            "action": action,
            "future_state": future,
            "height_scan": torch.zeros((b, 16, 10), device=device, dtype=torch.float32),
            "cmd_raw": torch.zeros((b, 3), device=device, dtype=torch.float32),
        }


class FakeSampler:
    def __init__(self, data):
        self.data = data
        self.stats = {"draw_calls": 0, "rows": 0, "pair_rows": 0,
                      "terrain_counts": {}, "event_counts": {}}

    def expected_marginal_fractions(self, batch_size):
        return {"terrain": {"flat": 0.25, "down": 0.75},
                "event": {"ordinary": 1.0},
                "pair_rows_fraction": (batch_size // 2) / batch_size}

    def draw(self, batch_size, rng):
        ids = rng.integers(0, 100, size=batch_size).astype(np.int64)
        pair_rows = rng.choice(batch_size, size=batch_size // 2, replace=False).astype(np.int64)
        next_ids = ids[pair_rows] + 10000
        rank = int(os.environ.get("RANK", "0"))
        self.stats["draw_calls"] += 1
        self.stats["rows"] += batch_size
        self.stats["pair_rows"] += len(pair_rows)
        # Disjoint rank distributions reveal rank-zero-only or repeated rank counts.
        for field, name in (("terrain_counts", "flat" if rank else "down"),
                            ("event_counts", "turn" if rank else "ordinary")):
            counts = self.stats[field]
            counts[name] = counts.get(name, 0) + batch_size
        DRAW_TRACE.append((rank, ids.tolist(), pair_rows.tolist(), next_ids.tolist()))
        return ids, pair_rows, next_ids

    def validation(self, seed, per_group=64):
        VAL_CALLS.append((int(os.environ.get("RANK", "0")), int(seed), int(per_group)))
        return {
            "startup_stand": np.asarray([200, 201], dtype=np.int64),
            "turn": np.asarray([202, 203], dtype=np.int64),
            "restart_460_468": np.asarray([204, 205], dtype=np.int64),
            "stairs_down": np.asarray([206, 207], dtype=np.int64),
        }


class FakeObjective(torch.nn.Module):
    def __init__(self, norm):
        super().__init__()
        self.norm = norm
        self.register_buffer("dummy", torch.zeros(1))

    def forward(self, model, diffusion, batch, pair_rows, following, step):
        total, terms = bc_train.losses(model, diffusion, batch)
        zero = total.detach() * 0.0
        return total, {"base": total.detach(), "adj": zero, "geom": zero}


def fake_predict(model, diffusion, obs):
    b = obs["state"].shape[0]
    device = obs["state"].device
    za = torch.zeros((b, HORIZON, ACTION_DIM), device=device, dtype=torch.float32)
    zs = torch.zeros((b, HORIZON, CONTINUOUS_DIM), device=device, dtype=torch.float32)
    wrapper = bc_train.TwoPassPointMapCmdCFG(model, diffusion, "off", 1.0).to(device).eval()
    return wrapper.denoise(obs, za, zs)[0]


def _components():
    return FakeRTData, FakeSampler, FakeObjective, fake_predict


def _args(data_root, out_dir, *, steps=4, until=None, batch_size=2, seed=123,
          warmup=2, resume=None, save_every=1, val_every=2, val_per_group=64, milestones="",
          resume_sha=None):
    argv = [
        "--data", str(data_root), "--out", str(out_dir),
        "--steps", str(steps), "--batch-size", str(batch_size), "--seed", str(seed),
        "--warmup", str(warmup), "--lr", "0.001", "--ema-rate", "0.9",
        "--p-uncond", "0.15", "--weight-decay", "0.0", "--grad-clip", "1.0",
        "--save-every", str(save_every), "--val-every", str(val_every),
        "--log-every", "1", "--val-per-group", str(val_per_group),
        "--milestone-steps", milestones,
    ]
    if until is not None:
        argv += ["--until", str(until)]
    if resume is not None:
        argv += ["--resume", str(resume)]
    if resume_sha is not None:
        argv += ["--resume-state-sha256", resume_sha]
    return rt_train.parse_args(argv)


def _run_single(args, components=_components):
    original = rt_train.load_components
    rt_train.load_components = components
    try:
        with mock.patch.dict(os.environ, {
            "WORLD_SIZE": "1", "RANK": "0", "LOCAL_RANK": "0",
        }, clear=False):
            return rt_train.run(args, width=16, layers=1, heads=2, history_window=4)
    finally:
        rt_train.load_components = original


def _assert_single_ema(test, path):
    raw = torch.load(path, map_location="cpu", weights_only=True)
    def check_types(value):
        if isinstance(value, dict):
            for child in value.values():
                check_types(child)
        elif isinstance(value, list):
            for child in value:
                check_types(child)
        else:
            test.assertIsInstance(value, (torch.Tensor, str, int, float, bool, type(None)))

    check_types(raw)
    test.assertFalse({"resume", "optimizer", "online_model", "rng_by_rank",
                      "sampler_stats_by_rank", "resources"} & raw.keys())
    test.assertEqual(set(raw["model"]), set(raw["ema"]))
    for key in raw["ema"]:
        test.assertEqual(raw["ema"][key].untyped_storage().data_ptr(),
                         raw["model"][key].untyped_storage().data_ptr())
    test.assertEqual(raw["cfg_inference_mode"], "off")
    test.assertEqual(raw["init_mode"], rt_train.INIT_MODE)
    return raw


class TestRTTrain(unittest.TestCase):
    def setUp(self):
        INIT_CALLS.clear()
        DRAW_TRACE.clear()
        VAL_CALLS.clear()

    def test_parse_args_and_help_without_collaborators(self):
        args = rt_train.parse_args([
            "--data", "/tmp/data", "--out", "/tmp/out", "--steps", "40000",
            "--until", "15000", "--batch-size", "64", "--seed", "8272026",
        ])
        self.assertEqual((args.steps, args.until, args.batch_size, args.seed),
                         (40000, 15000, 64, 8272026))
        self.assertEqual((args.warmup, args.lr, args.ema_rate, args.p_uncond),
                         (1000, 3e-4, 0.995, 0.15))
        self.assertIsNone(args.resume)
        self.assertEqual(args.val_per_group, 64)
        self.assertEqual(args.milestone_steps, [])
        proc = subprocess.run([sys.executable, "-B", str(HERE / "rt_train.py"), "--help"],
                              capture_output=True, text=True, check=False)
        self.assertEqual(proc.returncode, 0, msg=proc.stdout + proc.stderr)
        self.assertIn("--batch-size", proc.stdout)
        self.assertIn("--resume", proc.stdout)
        self.assertIn("--val-per-group", proc.stdout)
        self.assertIn("--milestone-steps", proc.stdout)

    def test_invalid_validation_size_and_milestones(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            with self.assertRaisesRegex(ValueError, "--val-per-group"):
                _run_single(_args(root, root / "run", val_per_group=0))
            with self.assertRaisesRegex(ValueError, "--milestone-steps"):
                _run_single(_args(root, root / "run", milestones="1,5"))
            for value in ("0", "-1", "1,,2", "not-a-step"):
                with self.subTest(value=value), mock.patch("sys.stderr"), self.assertRaises(SystemExit):
                    _args(root, root / "run", milestones=value)
            self.assertFalse((root / "run").exists())

    def test_single_cpu_pause_resume_matches_uninterrupted(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            data_root = root / "data"
            data_root.mkdir()
            cont_out = root / "cont"
            pause_out = root / "pause"

            cont = _run_single(_args(data_root, cont_out, steps=4, until=4,
                                     seed=321, warmup=2, save_every=1, val_every=2))
            self.assertEqual(cont["metrics"]["status"], "completed")
            cont_final = cont_out / "student_final.pt"
            self.assertEqual([p.name for p in cont_out.glob("*.pt")], ["student_final.pt"])
            cont_raw = _assert_single_ema(self, cont_final)
            self.assertEqual(cont_raw["step"], 4)
            self.assertIn("reload_check", cont["metrics"])
            self.assertTrue(cont["metrics"]["reload_check"]["passed"])
            self.assertEqual(cont["metrics"]["reload_check"]["pre_post_off_max_diff"], 0.0)
            self.assertIn("overall", cont["metrics"]["val_after"])
            for key in ("leg_mae_rad", "waist_mae_rad", "shoulder_elbow_mae_rad",
                        "wrist_mae_rad", "prefix4_wrist_mae_rad",
                        "wrist_touch_limit_rate", "prefix4_wrist_touch_limit_rate"):
                self.assertIn(key, cont["metrics"]["val_after"]["overall"])
            self.assertTrue(0.0 <= cont["metrics"]["val_after"]["overall"]["wrist_touch_limit_rate"] <= 1.0)
            self.assertTrue(0.0 <= cont["metrics"]["val_after"]["overall"]["prefix4_wrist_touch_limit_rate"] <= 1.0)
            self.assertEqual(cont["provenance"]["normalizer_refit"], True)
            self.assertEqual(VAL_CALLS[0][2], 64)
            self.assertEqual(len(VAL_CALLS), 1)  # only rank 0, groups computed once
            self.assertEqual(cont["provenance"]["init_mode"], rt_train.INIT_MODE)
            self.assertEqual(cont["provenance"]["resumed"], False)
            self.assertEqual(cont["provenance"]["output_hashes"]["checkpoint_sha256"],
                             cont["metrics"]["checkpoint_sha256"])

            paused = _run_single(_args(data_root, pause_out, steps=4, until=2,
                                       seed=321, warmup=2, save_every=1, val_every=2))
            self.assertEqual(paused["metrics"]["status"], "paused")
            self.assertEqual(paused["metrics"]["step"], 2)
            pause_path = pause_out / "student_pause.pt"
            state_path = pause_out / "resume_state.pt"
            self.assertEqual({p.name for p in pause_out.glob("*.pt")},
                             {"student_pause.pt", "resume_state.pt"})
            state_sha = bc_train.file_sha256(state_path)
            for report in ("metrics", "provenance"):
                self.assertEqual(paused[report]["resume_state_sha256"], state_sha)
            self.assertEqual(paused["provenance"]["output_hashes"]["resume_state_sha256"],
                             state_sha)
            pause_raw = _assert_single_ema(self, pause_path)
            self.assertEqual(pause_raw["step"], 2)
            self.assertEqual(pause_raw["training_status"], "paused")
            self.assertEqual(set(pause_raw), set(cont_raw))
            state = torch.load(state_path, map_location="cpu", weights_only=True)
            self.assertEqual(state["train_runs"], ["a", "b"])
            self.assertEqual(state["val_runs"], ["c", "d"])
            self.assertEqual(state["split_window_counts"], {"train": 100, "val": 8})
            self.assertEqual(state["pause_ema_sha256"], bc_train.file_sha256(pause_path))
            self.assertEqual(state["ema_param_sha256"], bc_train.state_dict_sha256(pause_raw["ema"]))
            self.assertNotIn("ema", state)
            self.assertTrue(state["online_model"])
            self.assertTrue(state["optimizer"]["state"])
            self.assertEqual(len(state["rng_by_rank"]), 1)
            self.assertEqual(state["sampler_stats_by_rank"], [paused["metrics"]["sampler_stats"]])
            self.assertEqual(state["resources"], paused["metrics"]["resources"])
            self.assertEqual(state["init_param_sha256"],
                             cont["provenance"]["init_param_sha256"])

            norm_path = data_root / "normalizer.json"
            norm_before = norm_path.read_bytes()
            norm_mtime = norm_path.stat().st_mtime_ns
            resumed = _run_single(_args(data_root, pause_out, steps=4, until=4,
                                        seed=321, warmup=2, save_every=1, val_every=2,
                                        resume=pause_path, resume_sha=state_sha))
            self.assertEqual(resumed["metrics"]["status"], "completed")
            self.assertEqual(resumed["metrics"]["resumed"], True)
            self.assertEqual(resumed["metrics"]["step"], 4)
            self.assertEqual(len(resumed["metrics"]["resume_lineage"]), 1)
            self.assertEqual(resumed["metrics"]["resume_state_sha256"], state_sha)
            self.assertEqual([p.name for p in pause_out.glob("*.pt")], ["student_final.pt"])
            resumed_path = pause_out / "student_final.pt"
            resumed_raw = _assert_single_ema(self, resumed_path)
            resumed_sha = bc_train.state_dict_sha256(resumed_raw["ema"])
            cont_sha = bc_train.state_dict_sha256(cont_raw["ema"])
            self.assertEqual(resumed_sha, cont_sha)
            self.assertEqual(resumed["metrics"]["final_ema_param_sha256"],
                             cont["metrics"]["final_ema_param_sha256"])
            self.assertEqual(resumed["provenance"]["init_param_sha256"],
                             cont["provenance"]["init_param_sha256"])
            self.assertEqual(norm_path.read_bytes(), norm_before)
            self.assertEqual(norm_path.stat().st_mtime_ns, norm_mtime)
            self.assertEqual(resumed["provenance"]["normalizer_refit"], False)
            self.assertEqual(resumed["metrics"]["val_after"]["overall"]["prefix4_leg_mae_rad"],
                             cont["metrics"]["val_after"]["overall"]["prefix4_leg_mae_rad"])
            self.assertEqual(resumed["metrics"]["val_after"]["overall"]["prefix4_arm_mae_rad"],
                             cont["metrics"]["val_after"]["overall"]["prefix4_arm_mae_rad"])

            self.assertEqual(resumed["metrics"]["sampler_stats"], cont["metrics"]["sampler_stats"])
            self.assertEqual(resumed["metrics"]["actual_fractions"], cont["metrics"]["actual_fractions"])
            info = bc_train.load_pointmap_cmdcfg_policy(
                resumed_path, data_root / "normalizer.json", device="cpu")[2]
            self.assertEqual(info["step"], 4)
            self.assertEqual(info["normalizer_sha256"],
                             bc_train.file_sha256(data_root / "normalizer.json"))

    def test_milestones_validation_and_repeat_pause(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            out = root / "run"
            state_path = out / "resume_state.pt"
            pause_path = out / "student_pause.pt"
            options = dict(val_per_group=2, milestones="1,2,3,4")
            first = _run_single(_args(root, out, until=2, **options))
            self.assertEqual(VAL_CALLS, [(0, 123, 2)])
            self.assertEqual(first["provenance"]["config"]["val_per_group"], 2)
            self.assertEqual(first["metrics"]["milestone_steps"], [1, 2, 3, 4])
            self.assertFalse((out / "student_step3.pt").exists())
            self.assertFalse((out / "student_rolling_ema.pt").exists())
            first_sha = bc_train.file_sha256(state_path)
            second = _run_single(_args(root, out, until=3, resume=state_path, **options))
            state = torch.load(state_path, map_location="cpu", weights_only=True)
            self.assertEqual(state["resume_lineage"][0]["sha256"], first_sha)
            self.assertEqual(second["metrics"]["resume_state_sha256"], bc_train.file_sha256(state_path))
            self.assertFalse(list(out.glob("*.prev")))
            self.assertFalse(list(out.glob("*.pending")))
            self.assertEqual(state["sampler_stats_by_rank"][0]["rows"], 6)
            self.assertEqual(state["pause_ema_sha256"], bc_train.file_sha256(pause_path))
            final = _run_single(_args(root, out, resume=pause_path, **options))
            self.assertEqual(len(final["metrics"]["resume_lineage"]), 2)
            self.assertEqual({p.name for p in out.glob("*.pt")},
                             {"student_final.pt"} | {f"student_step{i}.pt" for i in range(1, 5)})
            for i, run in enumerate((None, first, second, final), 1):
                raw = _assert_single_ema(self, out / f"student_step{i}.pt")
                self.assertEqual(raw["step"], i)
                stats = json.loads((out / f"milestone_step{i}_stats.json").read_text())
                self.assertEqual(stats["step"], i)
                self.assertEqual(stats["checkpoint_sha256"], bc_train.file_sha256(out / f"student_step{i}.pt"))
                self.assertEqual(stats["actual_fractions"]["rows"], 2 * i)
                self.assertEqual(stats["expected_marginal_fractions"], FakeSampler(None).expected_marginal_fractions(2))
                if run:
                    self.assertEqual(stats["actual_fractions"], run["metrics"]["actual_fractions"])
                    self.assertEqual(bc_train.state_dict_sha256(raw["ema"]),
                                     run["metrics"]["final_ema_param_sha256"])
            continuous = _run_single(_args(root, root / "continuous"))
            self.assertEqual(final["metrics"]["final_ema_param_sha256"],
                             continuous["metrics"]["final_ema_param_sha256"])

    def test_reject_missing_or_mismatched_pause_pair(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            out = root / "run"
            _run_single(_args(root, out, until=2))
            pause_path = out / "student_pause.pt"
            state_path = out / "resume_state.pt"
            raw = _assert_single_ema(self, pause_path)
            state = torch.load(state_path, map_location="cpu", weights_only=True)
            next(iter(raw["ema"].values())).add_(1)
            torch.save(raw, pause_path)
            for path in (pause_path, state_path):
                with self.assertRaisesRegex(ValueError, "pause_ema_sha256"):
                    _run_single(_args(root, out, resume=path))
            state["pause_ema_sha256"] = bc_train.file_sha256(pause_path)
            torch.save(state, state_path)
            with self.assertRaisesRegex(ValueError, "resume_state_sha256"):
                _run_single(_args(root, out, resume=state_path))
            # A standalone pair without reports must still check the EMA tensor digest.
            (out / "metrics.json").unlink()
            (out / "provenance.json").unlink()
            with self.assertRaisesRegex(ValueError, "EMA weights"):
                _run_single(_args(root, out, resume=state_path))
            state_path.unlink()
            with self.assertRaisesRegex(FileNotFoundError, "resume_state.pt"):
                _run_single(_args(root, out, resume=pause_path))

    def test_resume_checks_state_digest_before_load(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            out = root / "run"
            _run_single(_args(root, out, until=2))
            path = out / "resume_state.pt"
            with mock.patch.object(torch, "load", side_effect=AssertionError("premature load")):
                with self.assertRaisesRegex(ValueError, "--resume-state-sha256"):
                    _run_single(_args(root, out, resume=path, resume_sha="0" * 64))
            state = torch.load(path, map_location="cpu", weights_only=True)
            next(iter(state["online_model"].values())).add_(1)
            torch.save(state, path)
            with mock.patch.object(torch, "load", side_effect=AssertionError("premature load")):
                for report in ("metrics.json", "provenance.json"):
                    with self.assertRaisesRegex(ValueError, report):
                        _run_single(_args(root, out, resume=out / "student_pause.pt"))
                    (out / report).unlink()

    def test_resume_freezes_order_names_and_split_sizes(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            out = root / "run"
            _run_single(_args(root, out, until=2))
            state_path = out / "resume_state.pt"
            for split in ("train", "val"):
                for change in ("rename", "reverse", "count"):
                    with self.subTest(split=split, change=change):
                        class ChangedData(FakeRTData):
                            def __init__(self, *args, **kwargs):
                                super().__init__(*args, **kwargs)
                                if change == "rename":
                                    self.provenance[split][0] = "different"
                                elif change == "reverse":
                                    self.provenance[split].reverse()
                                else:
                                    self.provenance["counts"][split] += 1

                        field = "split_window_counts" if change == "count" else split + "_runs"
                        with self.assertRaisesRegex(ValueError, field):
                            _run_single(_args(root, out, resume=state_path),
                                        lambda: (ChangedData, FakeSampler, FakeObjective, fake_predict))

    def test_real_sampler_reports_and_disk_run_rename(self):
        from test_rt_data import _make_rt_root
        with tempfile.TemporaryDirectory() as td:
            root = _make_rt_root(td)
            out = root / "run"
            # The small disk fixture has no val/turn restart windows.
            options = dict(val_every=0, steps=3, milestones="2")
            components = rt_train.load_components
            first = _run_single(_args(root, out, until=2, **options), components)
            data_cls, sampler_cls, _, _ = components()
            data = data_cls(root, write_stats=False)
            expected = sampler_cls(data).expected_marginal_fractions(2)
            self.assertEqual(first["metrics"]["expected_marginal_fractions"], expected)
            state_path = out / "resume_state.pt"
            state = torch.load(state_path, map_location="cpu", weights_only=True)
            self.assertEqual(state["split_window_counts"], data.provenance["counts"])
            for split in ("train", "val"):
                run = root / split / state[split + "_runs"][0]
                renamed = run.rename(run.with_name("renamed"))
                with self.assertRaisesRegex(ValueError, split + "_runs"):
                    _run_single(_args(root, out, resume=state_path, **options), components)
                renamed.rename(run)
            final = _run_single(_args(root, out, resume=state_path, **options), components)
            self.assertEqual(final["provenance"]["expected_marginal_fractions"], expected)
            self.assertEqual(final["metrics"]["actual_fractions"]["rows"], 6)

    def test_failed_repeat_pause_restores_pair_and_reports(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            out = root / "run"
            _run_single(_args(root, out, until=2))
            paths = [out / name for name in rt_train.PAUSE_FILES]
            original = [bc_train.file_sha256(p) for p in paths]
            args = _args(root, out, until=3, resume=out / "resume_state.pt")
            save = torch.save

            def fail_state_save(payload, path):
                if path.name == "resume_state.pt.pending":
                    self.assertTrue((out / "student_pause.pt.pending").exists())
                    raise OSError("injected state failure")
                save(payload, path)

            with mock.patch.object(torch, "save", fail_state_save):
                with self.assertRaisesRegex(OSError, "state failure"):
                    _run_single(args)
            self.assertEqual([bc_train.file_sha256(p) for p in paths], original)
            read = rt_train._read_resume

            def fail_verification(path, expected):
                if (out / rt_train.PAUSE_JOURNAL).exists():
                    self.assertTrue(all(p.with_name(p.name + ".prev").is_file() for p in paths))
                    self.assertEqual(read(path, expected)[1]["step"], 3)
                    raise ValueError("injected verification failure")
                return read(path, expected)

            with mock.patch.object(rt_train, "_read_resume", fail_verification):
                with self.assertRaisesRegex(ValueError, "verification failure"):
                    _run_single(args)
            self.assertEqual([bc_train.file_sha256(p) for p in paths], original)
            self.assertFalse((out / rt_train.PAUSE_JOURNAL).exists())
            self.assertFalse(list(out.glob("*.prev")))

    def test_process_exit_mid_replace_rolls_back_on_restart(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            out = root / "run"
            first = _run_single(_args(root, out, until=2))
            script = """
import os, sys
from pathlib import Path
from test_rt_train import _args, _run_single
root = Path(sys.argv[1])
out = root / 'run'
replace = Path.replace
def interrupt(path, dest):
    if path.name == 'resume_state.pt.pending':
        os._exit(73)
    return replace(path, dest)
Path.replace = interrupt
_run_single(_args(root, out, resume=out / 'resume_state.pt', until=3))
"""
            proc = subprocess.run([sys.executable, "-B", "-c", script, str(root)], cwd=HERE,
                                  capture_output=True, text=True, timeout=90)
            self.assertEqual(proc.returncode, 73, proc.stderr)
            self.assertEqual(_assert_single_ema(self, out / "student_pause.pt")["step"], 3)
            self.assertEqual(_assert_single_ema(self, out / "student_pause.pt.prev")["step"], 2)
            self.assertTrue((out / "resume_state.pt.pending").exists())
            self.assertTrue((out / "resume_state.pt.prev").exists())
            (out / "student_rolling_ema.pt.pending").touch()
            (out / "student_final.pt.prev").touch()
            (out / "unrelated.pending").touch()
            resumed = _run_single(_args(root, out, resume=out / "student_pause.pt",
                                        resume_sha=first["metrics"]["resume_state_sha256"]))
            self.assertEqual(resumed["metrics"]["resume_lineage"][0]["step"], 2)
            self.assertFalse(list(out.glob("*.prev")))
            self.assertEqual(list(out.glob("*.pending")), [out / "unrelated.pending"])
            self.assertFalse((out / rt_train.PAUSE_JOURNAL).exists())

    def test_failed_final_reload_preserves_restart_files(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            out = root / "run"
            _run_single(_args(root, out, until=2))
            paths = [out / "student_pause.pt", out / "resume_state.pt"]
            hashes = [bc_train.file_sha256(path) for path in paths]
            with mock.patch.object(rt_train, "_verify_checkpoint", side_effect=RuntimeError("reload")):
                with self.assertRaisesRegex(RuntimeError, "reload"):
                    _run_single(_args(root, out, resume=paths[1]))
            self.assertEqual([bc_train.file_sha256(path) for path in paths], hashes)

    def test_resume_rejects_progress_or_config_mismatch(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            data_root = root / "data"
            data_root.mkdir()
            out = root / "out"
            _run_single(_args(data_root, out, steps=4, until=2, seed=7, warmup=2))
            pause_path = out / "student_pause.pt"
            with self.assertRaises(ValueError):
                _run_single(_args(data_root, root / "bad_steps", steps=5, until=5,
                                  seed=7, warmup=2, resume=pause_path))
            with self.assertRaises(ValueError):
                _run_single(_args(data_root, root / "bad_seed", steps=4, until=4,
                                  seed=8, warmup=2, resume=pause_path))
            with self.assertRaises(ValueError):
                _run_single(_args(data_root, root / "bad_until", steps=4, until=2,
                                  seed=7, warmup=2, resume=pause_path))
            norm_path = data_root / "normalizer.json"
            changed = norm_path.read_text(encoding="utf-8") + "\n "
            norm_path.write_text(changed, encoding="utf-8")
            with self.assertRaises(ValueError):
                _run_single(_args(data_root, root / "bad_norm", steps=4, until=4,
                                  seed=7, warmup=2, resume=pause_path))
            self.assertEqual(norm_path.read_text(encoding="utf-8"), changed)

    def test_validation_wrist_and_group_metric_definitions(self):
        with tempfile.TemporaryDirectory() as td:
            data = FakeRTData(Path(td), write_stats=True)

            def wrist_predict(model, diffusion, obs):
                b = obs["state"].shape[0]
                out = torch.zeros((b, HORIZON, ACTION_DIM), dtype=torch.float32)
                vals = torch.tensor([0.20, 0.19, 0.25, 0.0, 0.21, 0.18], dtype=torch.float32)
                out[:, :, list(rt_train.WRIST_JOINTS)] = vals[None, None, :]
                return out

            mean = torch.zeros(ACTION_DIM)
            std = torch.ones(ACTION_DIM)
            result = rt_train.evaluate_validation(
                wrist_predict, torch.nn.Identity(), object(), data, {"g": np.asarray([1, 2])},
                mean, std, torch.device("cpu"), chunk_size=2)
            overall = result["overall"]
            self.assertAlmostEqual(overall["wrist_touch_limit_rate"], 3.0 / 6.0, places=6)
            self.assertAlmostEqual(overall["prefix4_wrist_touch_limit_rate"], 3.0 / 6.0, places=6)
            for key in ("leg_mae_rad", "waist_mae_rad", "shoulder_elbow_mae_rad",
                        "wrist_mae_rad", "prefix4_leg_mae_rad", "prefix4_waist_mae_rad",
                        "prefix4_shoulder_elbow_mae_rad", "prefix4_wrist_mae_rad"):
                self.assertIn(key, overall)
                self.assertTrue(np.isfinite(overall[key]))

    def _assert_ddp_runtime(self, out, step):
        metrics = json.loads((out / "metrics.json").read_text(encoding="utf-8"))
        provenance = json.loads((out / "provenance.json").read_text(encoding="utf-8"))
        for key in ("sampler_stats", "actual_fractions", "resources", "expected_marginal_fractions"):
            self.assertEqual(metrics[key], provenance[key])
        self.assertEqual(metrics["expected_marginal_fractions"], FakeSampler(None).expected_marginal_fractions(2))
        milestone = json.loads((out / f"milestone_step{step}_stats.json").read_text())
        self.assertEqual(milestone["actual_fractions"], metrics["actual_fractions"])
        self.assertEqual(milestone["sampler_stats"], metrics["sampler_stats"])
        self.assertEqual(metrics["sampler_stats"], {
            "draw_calls": 2 * step, "rows": 4 * step, "pair_rows": 2 * step,
            "terrain_counts": {"down": 2 * step, "flat": 2 * step},
            "event_counts": {"ordinary": 2 * step, "turn": 2 * step},
        })
        self.assertEqual(metrics["actual_fractions"], {
            "draw_calls": 2 * step, "rows": 4 * step, "pair_rows_fraction": 0.5,
            "terrain": {"down": 0.5, "flat": 0.5},
            "event": {"ordinary": 0.5, "turn": 0.5},
        })
        resources = metrics["resources"]
        self.assertEqual(resources["steps_completed"], step)
        self.assertEqual([r["rank"] for r in resources["by_rank"]], [0, 1])
        self.assertEqual([r["segment_steps"] for r in resources["by_rank"]], [2, 2])
        self.assertGreater(resources["total_rss_bytes"], 0)
        self.assertGreater(resources["steps_per_s"], 0)
        self.assertAlmostEqual(resources["samples_per_s"], 4 * step / resources["elapsed_s"])
        self.assertEqual(resources["peak_gpu_allocated_bytes"], 101)
        self.assertEqual(resources["peak_gpu_reserved_bytes"], 201)
        self.assertEqual(resources["peak_rss_bytes"], 10000000001)
        self.assertEqual(resources["total_peak_rss_bytes"], 20000000001)
        return resources

    def test_ddp_cpu_sync_and_pause_resume(self):
        world_size = 2
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            data_root = root / "data"
            data_root.mkdir()
            out = root / "ddp_out"
            trace_dir = root / "trace"
            trace_dir.mkdir()
            port1 = _free_port()
            mp.spawn(_ddp_worker, args=(world_size, port1, data_root, out, trace_dir,
                                       4, 2, 2, 123, 2, 2, 2, None),
                     nprocs=world_size, join=True)
            traces = [json.loads((trace_dir / f"rank{r}.json").read_text(encoding="utf-8"))
                      for r in range(world_size)]
            self.assertEqual(traces[0]["init_calls"], [[0, True]])
            self.assertEqual(traces[1]["init_calls"], [[1, False]])
            self.assertEqual(traces[0]["val_calls"], [[0, 123, 64]])
            self.assertEqual(traces[1]["val_calls"], [])
            self.assertNotEqual(traces[0]["draws"][0][1], traces[1]["draws"][0][1])
            self.assertEqual(len(traces[0]["step_hashes"]), 2)
            self.assertEqual(traces[0]["step_hashes"], traces[1]["step_hashes"])
            pause_path = out / "student_pause.pt"
            state_path = out / "resume_state.pt"
            self.assertEqual({p.name for p in out.glob("*.pt")},
                             {"student_pause.pt", "resume_state.pt", "student_step2.pt"})
            paused_resources = self._assert_ddp_runtime(out, 2)
            state = torch.load(state_path, map_location="cpu", weights_only=True)
            self.assertEqual(state["resources"], paused_resources)
            self.assertEqual([s["terrain_counts"] for s in state["sampler_stats_by_rank"]],
                             [{"down": 4}, {"flat": 4}])
            self.assertEqual([s["rank"] for s in state["rng_by_rank"]], [0, 1])
            self.assertTrue(pause_path.is_file())
            self.assertEqual(traces[0]["result_is_none"], False)
            self.assertEqual(traces[1]["result_is_none"], True)

            port2 = _free_port()
            mp.spawn(_ddp_worker, args=(world_size, port2, data_root, out, trace_dir,
                                       4, 4, 2, 123, 2, 2, 1, state_path),
                     nprocs=world_size, join=True)
            traces = [json.loads((trace_dir / f"rank{r}.json").read_text(encoding="utf-8"))
                      for r in range(world_size)]
            self.assertEqual(traces[0]["step_hashes"], traces[1]["step_hashes"])
            self.assertEqual(len(traces[0]["step_hashes"]), 2)
            self.assertEqual({p.name for p in out.glob("*.pt")},
                             {"student_final.pt", "student_step2.pt", "student_step4.pt"})
            metrics = json.loads((out / "metrics.json").read_text(encoding="utf-8"))
            provenance = json.loads((out / "provenance.json").read_text(encoding="utf-8"))
            self.assertEqual(metrics["status"], "completed")
            self.assertEqual(metrics["global_batch_size"], 4)
            resources = self._assert_ddp_runtime(out, 4)
            self.assertGreater(resources["elapsed_s"], paused_resources["elapsed_s"])
            for item in resources["by_rank"]:
                self.assertAlmostEqual(item["overall_elapsed_s"],
                                       paused_resources["elapsed_s"] + item["segment_elapsed_s"])
            self.assertEqual(metrics["resumed"], True)
            self.assertEqual(provenance["resumed"], True)
            self.assertEqual(len(provenance["resume_lineage"]), 1)
            raw = _assert_single_ema(self, out / "student_final.pt")
            self.assertEqual(raw["step"], 4)


def _free_port():
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        return sock.getsockname()[1]


def _ddp_worker(rank, world_size, port, data_root, out_dir, trace_dir,
                steps, until, batch_size, seed, warmup, save_every, val_every, resume):
    os.environ["MASTER_ADDR"] = "127.0.0.1"
    os.environ["MASTER_PORT"] = str(port)
    os.environ["RANK"] = str(rank)
    os.environ["WORLD_SIZE"] = str(world_size)
    os.environ["LOCAL_RANK"] = str(rank)
    os.environ["CUDA_VISIBLE_DEVICES"] = ""
    INIT_CALLS.clear()
    DRAW_TRACE.clear()
    VAL_CALLS.clear()
    STEP_HASHES.clear()
    rt_train.load_components = lambda: _components()

    orig_step = torch.optim.AdamW.step

    def _step(self, *args, **kwargs):
        result = orig_step(self, *args, **kwargs)
        STEP_HASHES.append(bc_train.state_dict_sha256({
            "p{}".format(i): p.detach().cpu()
            for i, p in enumerate(self.param_groups[0]["params"])
        }))
        return result

    torch.optim.AdamW.step = _step
    try:
        args = _args(data_root, out_dir, steps=steps, until=until,
                     batch_size=batch_size, seed=seed, warmup=warmup,
                     resume=resume, save_every=save_every, val_every=val_every, milestones="2,4")
        # Inject larger peaks before restart, keeping real CPU RSS and timing measurements.
        original_snapshot = rt_train._resource_snapshot

        def snapshot(*args, **kwargs):
            item = original_snapshot(*args, **kwargs)
            if resume is None:
                item.update(gpu_peak_allocated_bytes=100 + rank,
                            gpu_peak_reserved_bytes=200 + rank, rss_peak_bytes=10000000000 + rank)
            return item

        with mock.patch.object(rt_train, "_resource_snapshot", snapshot):
            result = rt_train.run(args, width=16, layers=1, heads=2, history_window=4)
    finally:
        torch.optim.AdamW.step = orig_step
        if torch.distributed.is_initialized():
            torch.distributed.destroy_process_group()
    trace = {
        "rank": rank,
        "world_size": world_size,
        "init_calls": list(INIT_CALLS),
        "draws": list(DRAW_TRACE),
        "val_calls": list(VAL_CALLS),
        "step_hashes": list(STEP_HASHES),
        "result_is_none": result is None,
    }
    (Path(trace_dir) / "rank{}.json".format(rank)).write_text(
        json.dumps(trace), encoding="utf-8")


if __name__ == "__main__":
    unittest.main()
