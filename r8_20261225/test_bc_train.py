"""Standalone CPU unit tests for R8 bc_train.py (synthetic data, no GPU)."""
from __future__ import annotations

import csv, json, os, subprocess, sys, tempfile, unittest, zipfile
from pathlib import Path

import numpy as np
import torch

torch.set_num_threads(4)
HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

import bc_train  # noqa: E402
import test_bc_data  # noqa: E402
from bc_data import BCData  # noqa: E402
from checkpoint_io import file_sha256  # noqa: E402
from pointmap_cmdcfg import (  # noqa: E402
    ARCH, POINTMAP_SHAPE, SCHEDULE, TwoPassPointMapCmdCFG, load_pointmap_cmdcfg_policy,
)
from policy import ACTION_DIM, CONTINUOUS_DIM, HISTORY, HORIZON, POLICY_FORMAT, PROPRIO_DIM, STATE_DIM  # noqa: E402


def _write_mock_normalizer(path: Path) -> Path:
    dims = {"state": PROPRIO_DIM, "command": 3, "action": ACTION_DIM, "future_state": STATE_DIM}
    norm = {"fields": {k: {"mean": [0.0] * d, "std": [1.0] * d} for k, d in dims.items()}}
    path.write_text(json.dumps(norm), encoding="utf-8")
    return path


class MockBCData:
    def __init__(self, root: Path, watch_out_dir: Path = None):
        self.root = Path(root)
        self.norm_path = _write_mock_normalizer(self.root / "normalizer.json")
        self.manifest_path = self.root / "manifest.json"
        self.manifest_path.write_text(json.dumps({"synthetic": True}), encoding="utf-8")
        self.provenance = {"source": "unit_test_synthetic"}
        self.watch_out_dir = Path(watch_out_dir) if watch_out_dir is not None else None
        self.observed_tmp_saves = []

    def supervised(self, batch_size: int, split: str, rng: np.random.Generator):
        if split not in ("train", "val"):
            raise ValueError("Invalid split: {}".format(split))
        if split == "train" and self.watch_out_dir is not None:
            tmp_ckpt = self.watch_out_dir / "student_ema_latest.pt"
            if tmp_ckpt.is_file():
                pt_names = sorted(p.name for p in self.watch_out_dir.glob("*.pt"))
                info = load_pointmap_cmdcfg_policy(tmp_ckpt, self.norm_path, device="cpu")[2]
                entry = (info["step"], pt_names)
                if not self.observed_tmp_saves or self.observed_tmp_saves[-1] != entry:
                    self.observed_tmp_saves.append(entry)
        cmd = np.zeros((batch_size, HISTORY, 3), dtype=np.float32)
        cmd[:, :, 0] = rng.uniform(0.0, 0.55, size=(batch_size, 1)).astype(np.float32)
        upper = np.concatenate([
            np.zeros((batch_size, HISTORY, 14), dtype=np.float32),
            np.ones((batch_size, HISTORY, 1), dtype=np.float32),
        ], axis=-1)
        obs = {
            "state": rng.normal(0.0, 0.1, size=(batch_size, HISTORY, PROPRIO_DIM)).astype(np.float32),
            "base_velocity_valid": np.zeros((batch_size, HISTORY), dtype=np.bool_),
            "command": cmd, "upper_reference": upper,
            "pointmap": rng.normal(0.0, 0.05, size=(batch_size,) + tuple(POINTMAP_SHAPE)).astype(np.float32),
            "depth_age": np.full((batch_size, POINTMAP_SHAPE[0]), 0.1, dtype=np.float32),
        }
        action = np.zeros((batch_size, HORIZON, ACTION_DIM), dtype=np.float32)
        action[:, :, 0] = cmd[:, -1:, 0] * 0.8
        action[:, :, 3] = 0.25
        future = np.zeros((batch_size, HORIZON, STATE_DIM), dtype=np.float32)
        future[:, :, 180:183] = 0.2
        future[:, :, 192:194] = 1.0
        return {"obs": obs, "action": action, "future_state": future}


def _assert_shared_ema_storage(test: unittest.TestCase, ckpt_path: Path) -> dict:
    raw = torch.load(ckpt_path, weights_only=True)
    test.assertEqual(set(raw["model"].keys()), set(raw["ema"].keys()))
    payload_bytes = 0
    unique_ema_ptrs = set()
    for k, t_ema in raw["ema"].items():
        t_mod = raw["model"][k]
        test.assertEqual(t_mod.device.type, "cpu")
        test.assertEqual(t_ema.device.type, "cpu")
        ema_ptr = t_ema.untyped_storage().data_ptr()
        test.assertEqual(t_mod.untyped_storage().data_ptr(), ema_ptr)
        unique_ema_ptrs.add(ema_ptr)
        payload_bytes += t_ema.numel() * t_ema.element_size()
    with zipfile.ZipFile(ckpt_path) as zf:
        data_blobs = [n for n in zf.namelist() if "/data/" in n]
    test.assertEqual(len(data_blobs), len(unique_ema_ptrs))
    test.assertLess(ckpt_path.stat().st_size, int(1.3 * payload_bytes) + 65536)
    return raw


class TestBCTrain(unittest.TestCase):
    def test_supervised_converges_shared_ema_tmp_save_and_strict_off_reload(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            data_dir, out_dir, out_dir2 = root / "r8_data", root / "r8_out", root / "r8_out_seed2"
            data_dir.mkdir()
            data = MockBCData(data_dir, watch_out_dir=out_dir)
            res = bc_train.train_bc(
                data, data_dir, out_dir, steps=24, batch_size=4, seed=123, lr=3e-3,
                warmup=4, ema_rate=0.9, p_uncond=0.15, save_every=8, log_every=6,
                val_every=12, val_batches=2, device_str="cpu", no_amp=True, width=64, layers=2, heads=4,
            )
            self.assertEqual(data.observed_tmp_saves,
                             [(8, ["student_ema_latest.pt"]), (16, ["student_ema_latest.pt"])])
            metrics, prov = res["metrics"], res["provenance"]
            self.assertEqual(metrics["cfg_inference_mode"], "off")
            self.assertEqual(metrics["save_every"], 8)
            for k in ("loss", "action", "state", "contact", "off_prefix4_smooth_l1"):
                self.assertLess(metrics["val_after"][k], metrics["val_before"][k])
            self.assertLessEqual(metrics["reload_check"]["val_reloaded_prefix4_diff"], 1e-6)
            self.assertTrue(metrics["reload_check"]["passed"])

            self.assertEqual(sorted(p.name for p in out_dir.glob("*.pt")), ["student_final.pt"])
            ckpt_path = out_dir / "student_final.pt"
            raw_ckpt = _assert_shared_ema_storage(self, ckpt_path)
            self.assertEqual(raw_ckpt["format"], POLICY_FORMAT)
            self.assertEqual(raw_ckpt["diffusion"], SCHEDULE)
            self.assertEqual(raw_ckpt["normalizer_sha"], raw_ckpt["normalizer_sha256"])
            self.assertEqual(raw_ckpt["normalizer_sha256"], prov["normalizer_sha256"])
            self.assertEqual(raw_ckpt["cfg_inference_mode"], "off")
            self.assertEqual(raw_ckpt["init_mode"], "random_scratch_r8")
            self.assertTrue(all(torch.isfinite(v).all().item() for v in raw_ckpt["ema"].values()))

            reloaded, diff, info = load_pointmap_cmdcfg_policy(ckpt_path, data.norm_path, device="cpu")
            self.assertEqual(info["command_cfg_arch"], ARCH)
            wrapper = TwoPassPointMapCmdCFG(reloaded, diff, "off", 1.0).eval()
            obs_t = {k: torch.from_numpy(v) for k, v in data.supervised(2, "val", np.random.default_rng(77))["obs"].items()}
            za, zs = torch.zeros(2, HORIZON, ACTION_DIM), torch.zeros(2, HORIZON, CONTINUOUS_DIM)
            with torch.no_grad():
                out4 = wrapper(obs_t["state"], obs_t["base_velocity_valid"].float(), obs_t["command"],
                               obs_t["upper_reference"], obs_t["pointmap"], obs_t["depth_age"], za, zs)
            self.assertEqual(tuple(out4.shape), (2, 4, ACTION_DIM))
            self.assertTrue(torch.isfinite(out4).all().item())

            tampered_norm = root / "tampered_normalizer.json"
            tampered_norm.write_text(data.norm_path.read_text(encoding="utf-8") + "\n ", encoding="utf-8")
            with self.assertRaises(ValueError):
                load_pointmap_cmdcfg_policy(ckpt_path, tampered_norm, device="cpu")

            res2 = bc_train.train_bc(
                MockBCData(data_dir), data_dir, out_dir2, steps=1, batch_size=2, seed=456, lr=1e-3,
                val_batches=1, device_str="cpu", no_amp=True, width=64, layers=2, heads=4,
            )
            self.assertNotEqual(prov["init_param_sha256"], prov["final_ema_param_sha256"])
            self.assertNotEqual(prov["init_param_sha256"], res2["provenance"]["init_param_sha256"])

            with (out_dir / "loss_curve.csv").open("r", encoding="utf-8") as f:
                self.assertEqual({r["event"] for r in csv.DictReader(f)}, {"ic", "train", "val"})
            saved_m = json.loads((out_dir / "metrics.json").read_text(encoding="utf-8"))
            saved_p = json.loads((out_dir / "provenance.json").read_text(encoding="utf-8"))
            self.assertEqual(saved_m["checkpoint_sha256"], saved_p["checkpoint_sha256"])
            self.assertEqual(saved_p["normalizer_sha256"], prov["normalizer_sha256"])

    def test_cosine_lr_schedule(self):
        for args, expected in (
            ((1, 10, 100), 0.1), ((10, 10, 100), 1.0), ((55, 10, 100), 0.55),
            ((100, 10, 100), 0.1), ((1, 0, 10), 1.0), ((10, 0, 10), 0.1), ((1, 0, 1), 1.0),
        ):
            self.assertAlmostEqual(bc_train.lr_factor(*args), expected, places=6)

    def test_cli_full_architecture_512(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            data_dir, out_dir = root / "cli_data", root / "cli_out"
            test_bc_data._make_root(data_dir)
            env = dict(os.environ, CUDA_VISIBLE_DEVICES="", OMP_NUM_THREADS="4", MKL_NUM_THREADS="4")
            cmd = [sys.executable, "-B", str(HERE / "bc_train.py"),
                   "--data", str(data_dir), "--out", str(out_dir), "--steps", "2", "--batch", "2",
                   "--seed", "42", "--lr", "3e-4", "--save-every", "1", "--device", "cpu",
                   "--val-batches", "1", "--log-every", "1", "--val-every", "2"]
            proc = subprocess.run(cmd, env=env, capture_output=True, text=True, check=False)
            self.assertEqual(proc.returncode, 0, msg="stdout:\n{}\nstderr:\n{}".format(proc.stdout, proc.stderr))

            norm_path = data_dir / "normalizer.json"
            self.assertTrue(norm_path.is_file())
            self.assertEqual(json.loads(norm_path.read_text(encoding="utf-8"))["fit_split"], "train")
            self.assertEqual(sorted(p.name for p in out_dir.glob("*.pt")), ["student_final.pt"])

            ckpt_path = out_dir / "student_final.pt"
            raw_ckpt = _assert_shared_ema_storage(self, ckpt_path)
            metrics = json.loads((out_dir / "metrics.json").read_text(encoding="utf-8"))
            prov = json.loads((out_dir / "provenance.json").read_text(encoding="utf-8"))
            reloaded, reloaded_diff, info = load_pointmap_cmdcfg_policy(ckpt_path, norm_path, device="cpu")

            self.assertEqual(prov["device"], "cpu")
            self.assertEqual(prov["device_name"], "cpu")
            self.assertTrue(all(p.device.type == "cpu" for p in reloaded.parameters()))

            actual_ckpt_sha = file_sha256(ckpt_path)
            self.assertEqual(actual_ckpt_sha, metrics["checkpoint_sha256"])
            self.assertEqual(actual_ckpt_sha, prov["checkpoint_sha256"])
            self.assertEqual(actual_ckpt_sha, metrics["reload_check"]["checkpoint_sha256"])
            self.assertEqual(actual_ckpt_sha, info["checkpoint_sha256"])

            actual_norm_sha = file_sha256(norm_path)
            self.assertEqual(actual_norm_sha, raw_ckpt["normalizer_sha256"])
            self.assertEqual(actual_norm_sha, raw_ckpt["normalizer_sha"])
            self.assertEqual(actual_norm_sha, metrics["normalizer_sha256"])
            self.assertEqual(actual_norm_sha, prov["normalizer_sha256"])
            self.assertEqual(actual_norm_sha, metrics["reload_check"]["normalizer_sha256"])
            self.assertEqual(actual_norm_sha, info["normalizer_sha256"])

            ema_sha = bc_train.state_dict_sha256(raw_ckpt["ema"])
            self.assertEqual(ema_sha, bc_train.state_dict_sha256(reloaded.state_dict()))
            self.assertEqual(ema_sha, prov["final_ema_param_sha256"])
            self.assertNotEqual(ema_sha, prov["init_param_sha256"])
            self.assertEqual(prov["script_sha256"], file_sha256(HERE / "bc_train.py"))

            self.assertEqual([prov["model_config"][k] for k in ("width", "layers", "heads", "history_window")], [512, 6, 8, 4])
            self.assertEqual((info["step"], reloaded.model_config["width"]), (2, 512))
            self.assertTrue(metrics["reload_check"]["passed"])

            sup_val = BCData(data_dir).supervised(2, "val", np.random.default_rng(7))
            obs_t = {k: torch.from_numpy(v) for k, v in sup_val["obs"].items()}
            za, zs = torch.zeros(2, HORIZON, ACTION_DIM), torch.zeros(2, HORIZON, CONTINUOUS_DIM)
            wrapper = TwoPassPointMapCmdCFG(reloaded, reloaded_diff, "off", 1.0).eval()
            with torch.no_grad():
                out4 = wrapper(obs_t["state"], obs_t["base_velocity_valid"].float(), obs_t["command"],
                               obs_t["upper_reference"], obs_t["pointmap"], obs_t["depth_age"], za, zs)
            self.assertEqual(tuple(out4.shape), (2, 4, ACTION_DIM))
            self.assertEqual(out4.device.type, "cpu")
            self.assertTrue(torch.isfinite(out4).all().item())

    def test_lineage_contract_and_no_cfg_inference_branches(self):
        src = (HERE / "bc_train.py").read_text(encoding="utf-8")
        for forbidden in ("run_gate4b", "cfg_step1", "cfg_step2", "cfg_both", "FORBIDDEN_LEGACY_MARKERS"):
            self.assertNotIn(forbidden, src)
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            data_dir, outside_dir = root / "data", root / "outside"
            data_dir.mkdir()
            outside_dir.mkdir()
            outside_norm = _write_mock_normalizer(outside_dir / "normalizer.json")
            with self.assertRaises(ValueError):
                bc_train.verify_data_lineage(data_dir, type("O", (), {"norm_path": outside_norm})())
            bad_norm = data_dir / "normalizer.json"
            bad_norm.write_text(json.dumps({"fields": {"state": {}}}), encoding="utf-8")
            with self.assertRaises(ValueError):
                bc_train.verify_data_lineage(data_dir, type("B", (), {"norm_path": bad_norm})())
            sup = MockBCData(data_dir).supervised(2, "train", np.random.default_rng(0))
            bad_obs = {k: v for k, v in sup["obs"].items() if k != "pointmap"}
            nan_act = sup["action"].copy(); nan_act[0, 0, 0] = np.nan
            bad_fut = sup["future_state"].copy(); bad_fut[0, 0, 192] = 0.5
            for invalid in (
                (sup["obs"], sup["action"]),
                {"obs": sup["obs"], "action": sup["action"]},
                {"obs": bad_obs, "action": sup["action"], "future_state": sup["future_state"]},
                {"obs": sup["obs"], "action": sup["action"][:, :10, :], "future_state": sup["future_state"]},
                {"obs": sup["obs"], "action": sup["action"].astype(np.float64), "future_state": sup["future_state"]},
                {"obs": sup["obs"], "action": nan_act, "future_state": sup["future_state"]},
                {"obs": sup["obs"], "action": sup["action"], "future_state": bad_fut},
            ):
                with self.assertRaises(ValueError):
                    bc_train.validate_supervised_batch(invalid, 2)


if __name__ == "__main__":
    unittest.main(verbosity=2)
