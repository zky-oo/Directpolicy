"""Pure-Python CPU unit tests for r8_20261225/rt_eval_native6.py.

These tests do not require torch, numpy or IsaacGym: the remote evaluation
backend (eval_multiskill_dp / PointMapStudentAdapter / eval_unified) is replaced
with small local fakes that reproduce the constructor call and return shape.
"""
from __future__ import annotations

import ast
import contextlib
import io
import json
import sys
import tempfile
import types
import unittest
from pathlib import Path
from unittest import mock

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

import rt_eval_native6 as rt  # noqa: E402


class FakeArray:
    def __init__(self, raw):
        self._raw = raw

    def tobytes(self):
        return self._raw


class FakeTensor:
    """Minimal torch.Tensor subset used by state_dict_sha256."""

    def __init__(self, raw, shape=(1,), dtype="torch.float32"):
        self.raw = raw
        self.shape = tuple(shape)
        self.dtype = dtype

    def detach(self):
        return self

    def to(self, device=None):
        return self

    def contiguous(self):
        return self

    def numpy(self):
        return FakeArray(self.raw)


class FakeModel:
    def __init__(self, state_dict):
        self._state = dict(state_dict)

    def state_dict(self):
        return dict(self._state)


class FakeBaseAdapter:
    """Stand-in for pointmap_student_runtime.PointMapStudentAdapter."""

    DEFAULT_NORMALIZER = "/data/g1_stairs_work/g1_hardware_dp_20261123/normalizer.json"
    model_state_dict = {}
    instances = []

    def __init__(self, checkpoint, online, **kwargs):
        self.checkpoint = Path(checkpoint)
        self.online = online
        self.kwargs = dict(kwargs)
        self.received_normalizer_arg = kwargs.get("normalizer")
        if self.received_normalizer_arg is not None:
            self.received_normalizer = Path(self.received_normalizer_arg)
        else:
            self.received_normalizer = Path(self.DEFAULT_NORMALIZER)
        self.cfg_mode = kwargs.get("cfg_mode", "cfg_step2")
        self.cfg_scale = kwargs.get("cfg_scale", 1.25)
        self.det_z0 = kwargs.get("det_z0", True)
        self.seed = kwargs.get("seed", 901)
        self.count = kwargs.get("count", 1)
        self.use_fusion = kwargs.get("use_fusion", True)
        if self.received_normalizer.is_file():
            self.stats = json.loads(
                self.received_normalizer.read_text(encoding="utf-8")
            )["fields"]
            norm_sha = rt.sha256_file(self.received_normalizer)
        else:
            self.stats = {"state": {}, "action": {}, "command": {}, "future_state": {}}
            norm_sha = "missing"
        self.info = {
            "checkpoint_sha256": (
                rt.sha256_file(self.checkpoint) if self.checkpoint.is_file() else "missing"
            ),
            "normalizer_sha256": norm_sha,
            "command_cfg_mode": self.cfg_mode,
            "command_cfg_scale": self.cfg_scale,
            "det_z0": bool(self.det_z0),
            "step": 60000,
            "seed": 424242,
            "sampler_seed": self.seed,
            "runtime_version": "v2_2_command_conditioned",
        }
        self.model = FakeModel(FakeBaseAdapter.model_state_dict)
        FakeBaseAdapter.instances.append(self)


def make_fake_backend():
    state = {
        "worker_calls": [],
        "flat_schedule_during": None,
        "cmd_flat_schedule_during": None,
    }
    eu = types.SimpleNamespace()
    eu.TERRAINS_ORDER = [
        "stairs_up",
        "stairs_down",
        "slopes",
        "stepping_stones_columns",
        "gap",
        "low_platforms_single",
        "low_platforms",
        "flat",
    ]

    def _build_flat_4mode(n, steps, dt, seed, *args, **kwargs):
        state["flat_schedule_called"] = (n, steps, dt, seed)
        return "flat-4mode-schedule"

    eu._build_flat_4mode = _build_flat_4mode

    cmd_mod = types.SimpleNamespace()
    cmd_mod.build_flat_schedule = lambda *a, **k: "orig-cmd-flat-schedule"
    dp = types.SimpleNamespace()
    dp.build_flat_schedule = lambda *a, **k: "orig-dp-flat-schedule"
    dp.PointMapStudentAdapter = FakeBaseAdapter

    def eval_worker(args):
        adapter = dp.PointMapStudentAdapter(
            args.checkpoint,
            None,
            count=args.num_envs,
            device="cuda:0",
            cfg_mode=args.cfg_mode,
            cfg_scale=(1.0 if args.cfg_mode == "off" else args.cfg_scale),
            det_z0=True,
            default_upper_reference=None,
            use_fusion=(not args.no_fuse),
            seed=args.seed + 11,
        )
        state["worker_calls"].append({"args": args, "adapter": adapter})
        if args.terrain == "flat":
            state["flat_schedule_during"] = dp.build_flat_schedule
            state["cmd_flat_schedule_during"] = cmd_mod.build_flat_schedule
        n = int(args.num_envs)
        rows = [
            dict(
                env=i,
                level=2,
                survived=True,
                passed=(i % 2 == 0),
                dx_m=7.0,
                min_h=0.45,
                excess_deg=0.5,
                knee_max_dq=10.0,
            )
            for i in range(n)
        ]
        passed = sum(1 for row in rows if row["passed"])
        return dict(
            terrain=args.terrain,
            delay_ms=args.delay_substeps * 5,
            vx=args.vx,
            episodes=n,
            survived=n,
            passed=passed,
            pass_rate=round(passed / float(n), 4),
            vx_rmse=0.1,
            max_excess_deg=0.5,
            knee_max_dq=10.0,
            median_dx_m=7.0,
            rows=rows,
        )

    dp.eval_worker = eval_worker
    return {
        "dp": dp,
        "cmd_mod": cmd_mod,
        "eu": eu,
        "adapter_cls": FakeBaseAdapter,
        "_state": state,
    }


class TestRtEvalNative6(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name)
        self.checkpoint = self.root / "student_final.pt"
        self.checkpoint.write_bytes(b"r8v2-fake-checkpoint-payload")
        self.normalizer = self.root / "normalizer.json"
        self.fields = {
            "state": {"mean": [0.0], "std": [1.0], "count": 1},
            "command": {"mean": [0.0, 0.0, 0.0], "std": [1.0, 1.0, 1.0], "count": 1},
            "action": {"mean": [0.0], "std": [1.0], "count": 1},
            "future_state": {"mean": [0.0], "std": [1.0], "count": 1},
        }
        self.normalizer.write_text(
            json.dumps({"fields": self.fields}, sort_keys=True), encoding="utf-8"
        )
        self.ckpt_sha = rt.sha256_file(self.checkpoint)
        self.norm_sha = rt.sha256_file(self.normalizer)
        self.fields_sha = rt.sha256_json(self.fields)
        self.ema_state = {
            "layer.weight": FakeTensor(
                b"\x00\x00\x80\x3f\x00\x00\x00\x40", shape=(2,), dtype="torch.float32"
            )
        }
        FakeBaseAdapter.model_state_dict = dict(self.ema_state)
        FakeBaseAdapter.instances = []
        self.ema_sha = rt.state_dict_sha256(self.ema_state)

    def tearDown(self):
        self.tmp.cleanup()

    def _main(self, argv, backend):
        with mock.patch.object(rt, "load_backend", return_value=backend), mock.patch.object(
            rt, "load_ema_state_dict", return_value=dict(FakeBaseAdapter.model_state_dict)
        ), contextlib.redirect_stdout(io.StringIO()):
            return rt.main(argv)

    def _base_argv(self, out, terrain=None, extra=None):
        argv = [
            "--checkpoint",
            str(self.checkpoint),
            "--normalizer",
            str(self.normalizer),
            "--expected-normalizer-sha256",
            self.norm_sha,
            "--output",
            str(out),
        ]
        if terrain is not None:
            argv += ["--terrain", terrain]
        if extra:
            argv += list(extra)
        return argv

    def test_single_flat_result_and_summary_identity_complete(self):
        backend = make_fake_backend()
        out = self.root / "single_flat"
        argv = self._base_argv(out, terrain="flat", extra=["--num-envs", "4"])
        summary = self._main(argv, backend)

        self.assertEqual(len(FakeBaseAdapter.instances), 1)
        adapter = FakeBaseAdapter.instances[0]
        # Exact normalizer injection overrides the hardware default NORM_PATH.
        self.assertEqual(adapter.received_normalizer, self.normalizer.resolve())
        self.assertNotEqual(str(adapter.received_normalizer), FakeBaseAdapter.DEFAULT_NORMALIZER)
        self.assertEqual(adapter.kwargs.get("normalizer"), self.normalizer.resolve())

        call = backend["_state"]["worker_calls"][0]
        ns = call["args"]
        self.assertEqual(ns.terrain, "flat")
        self.assertEqual(ns.delay_substeps, 6)
        self.assertEqual(ns.num_envs, 4)
        self.assertEqual(ns.seed, 20261206 + 7 * 100)
        self.assertEqual(ns.vx, 0.5)
        self.assertEqual(ns.levels, "")
        self.assertIsNone(ns.seconds)
        self.assertIsNone(ns.goal_distance)
        self.assertEqual(ns.cfg_mode, "off")
        self.assertEqual(ns.cfg_scale, 1.0)
        self.assertFalse(ns.noisy_depth)
        self.assertFalse(ns.no_fuse)
        self.assertFalse(ns.legacy_sent_last_target)
        self.assertEqual(ns.static, 1.2)
        self.assertEqual(ns.dynamic, 1.0)
        self.assertTrue(ns.worker)
        self.assertIs(backend["_state"]["flat_schedule_during"], backend["eu"]._build_flat_4mode)
        self.assertIs(
            backend["_state"]["cmd_flat_schedule_during"], backend["eu"]._build_flat_4mode
        )
        # Restored after the run.
        self.assertEqual(backend["dp"].build_flat_schedule(), "orig-dp-flat-schedule")
        self.assertEqual(backend["cmd_mod"].build_flat_schedule(), "orig-cmd-flat-schedule")
        self.assertIs(backend["dp"].PointMapStudentAdapter, FakeBaseAdapter)

        result_path = out / "result.json"
        summary_path = out / "summary.json"
        self.assertTrue(result_path.is_file())
        self.assertTrue(summary_path.is_file())
        result = json.loads(result_path.read_text(encoding="utf-8"))
        summary_disk = json.loads(summary_path.read_text(encoding="utf-8"))
        self.assertEqual(summary, summary_disk)

        script_sha = rt.script_sha256()
        for container_name, container in (
            ("result.identity", result["identity"]),
            ("summary.identity", summary["identity"]),
            ("summary.flat.identity", summary["flat"]["identity"]),
        ):
            for key in rt.REQUIRED_IDENTITY_KEYS:
                self.assertIn(key, container, "%s missing %s" % (container_name, key))
            self.assertEqual(container["actual_ckpt_sha256"], self.ckpt_sha)
            self.assertEqual(container["ema_param_sha256"], self.ema_sha)
            self.assertEqual(container["normalizer_sha256"], self.norm_sha)
            self.assertEqual(container["normalizer_fields_sha256"], self.fields_sha)
            self.assertEqual(container["adapter_cfg_mode"], "off")
            self.assertEqual(container["adapter_cfg_scale"], 1.0)
            self.assertIs(container["det_z0"], True)
            self.assertEqual(container["script_sha256"], script_sha)
            self.assertEqual(container["cli_args"], argv)
            self.assertEqual(container["delay_substeps"], 6)
            self.assertEqual(container["delay_ms"], 30)
            self.assertEqual(container["seed"], 20261906)

        # Top-level identity metadata on both artifacts.
        for top in (result, summary):
            self.assertEqual(top["script_sha256"], script_sha)
            self.assertEqual(top["cli_args"], argv)
            self.assertEqual(top["delay_substeps"], 6)
            self.assertEqual(top["delay_ms"], 30)
            self.assertEqual(top["seed"], 20261906)
        self.assertEqual(result["r8v2_normalizer_sha256"], self.norm_sha)
        self.assertEqual(len(result["rows"]), 4)
        self.assertEqual(result["pass_rate"], 0.5)
        self.assertEqual(summary["terrains"]["flat"]["passed"], 2)
        self.assertNotIn("rows", summary["terrains"]["flat"])
        self.assertNotIn("rows", summary["flat"])

    def test_all_six_multi_terrain_summary_and_seeds(self):
        backend = make_fake_backend()
        out = self.root / "all6"
        argv = self._base_argv(out, extra=["--all-6", "--num-envs", "2"])
        summary = self._main(argv, backend)

        self.assertEqual(len(FakeBaseAdapter.instances), 6)
        for adapter in FakeBaseAdapter.instances:
            self.assertEqual(adapter.received_normalizer, self.normalizer.resolve())

        expected_seeds = {}
        for terrain in rt.ALL_TERRAINS:
            t_idx = backend["eu"].TERRAINS_ORDER.index(terrain)
            expected_seeds[terrain] = 20261206 + t_idx * 100
        self.assertEqual(
            expected_seeds,
            {
                "flat": 20261906,
                "stairs_up": 20261206,
                "slopes": 20261406,
                "gap": 20261606,
                "low_platforms": 20261806,
                "stepping_stones_columns": 20261506,
            },
        )

        calls = {entry["args"].terrain: entry["args"] for entry in backend["_state"]["worker_calls"]}
        self.assertEqual(set(calls), set(rt.ALL_TERRAINS))
        self.assertIs(
            backend["_state"]["flat_schedule_during"], backend["eu"]._build_flat_4mode
        )
        for terrain in rt.ALL_TERRAINS:
            ns = calls[terrain]
            self.assertEqual(ns.seed, expected_seeds[terrain])
            self.assertEqual(ns.vx, 0.45 if terrain == "stepping_stones_columns" else 0.5)
            self.assertEqual(ns.cfg_mode, "off")
            self.assertEqual(ns.cfg_scale, 1.0)
            self.assertEqual(ns.delay_substeps, 6)
            self.assertEqual(ns.num_envs, 2)
            terrain_dir = out / ("%s_d6" % terrain)
            result = json.loads((terrain_dir / "result.json").read_text(encoding="utf-8"))
            self.assertEqual(result["terrain"], terrain)
            self.assertEqual(result["seed"], expected_seeds[terrain])
            self.assertEqual(result["identity"]["seed"], expected_seeds[terrain])
            self.assertEqual(result["vx"], 0.45 if terrain == "stepping_stones_columns" else 0.5)
            for key in rt.REQUIRED_IDENTITY_KEYS:
                self.assertIn(key, result["identity"])

        summary_disk = json.loads((out / "summary.json").read_text(encoding="utf-8"))
        self.assertEqual(summary_disk["schema"], "rt_eval_native6.v1")
        self.assertEqual(set(summary_disk["terrains"]), set(rt.ALL_TERRAINS))
        for key in rt.REQUIRED_IDENTITY_KEYS:
            self.assertIn(key, summary_disk["identity"])
        self.assertEqual(summary_disk["identity"]["seed"], expected_seeds)
        self.assertEqual(summary_disk["seed"], expected_seeds)
        self.assertEqual(summary_disk["delay_ms"], 30)
        self.assertEqual(summary_disk["cli_args"], argv)
        for terrain in rt.ALL_TERRAINS:
            entry = summary_disk["terrains"][terrain]
            self.assertEqual(entry["identity"]["seed"], expected_seeds[terrain])
            self.assertEqual(entry["identity"]["adapter_cfg_mode"], "off")
            self.assertEqual(entry["identity"]["normalizer_sha256"], self.norm_sha)
            self.assertEqual(summary_disk[terrain], entry)

    def test_comma_separated_terrain_list(self):
        backend = make_fake_backend()
        out = self.root / "comma"
        argv = self._base_argv(out, terrain="flat,slopes", extra=["--num-envs", "1"])
        summary = self._main(argv, backend)
        self.assertEqual(set(summary["terrains"]), set(["flat", "slopes"]))
        self.assertTrue((out / "flat_d6" / "result.json").is_file())
        self.assertTrue((out / "slopes_d6" / "result.json").is_file())
        self.assertFalse((out / "result.json").is_file())

    def test_mismatched_expected_normalizer_sha_raises_loudly(self):
        backend = make_fake_backend()
        out = self.root / "bad_norm_sha"
        argv = [
            "--checkpoint",
            str(self.checkpoint),
            "--normalizer",
            str(self.normalizer),
            "--expected-normalizer-sha256",
            "0" * 64,
            "--output",
            str(out),
            "--terrain",
            "flat",
        ]
        with self.assertRaises(ValueError) as ctx:
            self._main(argv, backend)
        self.assertIn("normalizer SHA-256 mismatch", str(ctx.exception))
        self.assertEqual(FakeBaseAdapter.instances, [])
        self.assertEqual(backend["_state"]["worker_calls"], [])
        self.assertFalse((out / "result.json").is_file())
        with self.assertRaises(ValueError):
            rt.validate_expected_normalizer(self.normalizer, "1" * 64)
        self.assertEqual(rt.validate_expected_normalizer(self.normalizer, self.norm_sha), self.norm_sha)

    def test_non_off_cfg_is_rejected(self):
        self.assertEqual(rt.validate_protocol("off", 1.0), 1.0)
        self.assertEqual(rt.validate_protocol("off", 1), 1.0)
        for mode, scale in (
            ("cfg_step2", 1.0),
            ("cfg_step2", 1.25),
            ("off", 1.25),
            ("off", 0.0),
            ("off", float("nan")),
            ("off", "not-a-number"),
            ("off", None),
        ):
            with self.assertRaises(ValueError):
                rt.validate_protocol(mode, scale)

        backend = make_fake_backend()
        out = self.root / "bad_cfg"
        argv = self._base_argv(out, terrain="flat", extra=["--cfg-mode", "cfg_step2"])
        with self.assertRaises(ValueError) as ctx:
            self._main(argv, backend)
        self.assertIn("cfg_mode", str(ctx.exception))
        argv = self._base_argv(out, terrain="flat", extra=["--cfg-scale", "1.25"])
        with self.assertRaises(ValueError) as ctx:
            self._main(argv, backend)
        self.assertIn("cfg_scale", str(ctx.exception))
        self.assertEqual(FakeBaseAdapter.instances, [])
        self.assertEqual(backend["_state"]["worker_calls"], [])

    def test_capture_identity_fails_closed_on_runtime_mismatches(self):
        def make_adapter():
            return FakeBaseAdapter(
                self.checkpoint,
                None,
                count=1,
                device="cpu",
                cfg_mode="off",
                cfg_scale=1.0,
                det_z0=True,
                normalizer=self.normalizer,
                seed=20261217,
            )

        with mock.patch.object(rt, "load_ema_state_dict", return_value=dict(self.ema_state)):
            adapter = make_adapter()
            identity = rt.capture_runtime_identity(
                adapter,
                self.checkpoint,
                self.normalizer,
                "flat",
                6,
                20261906,
                cli_args=["--x"],
            )
            self.assertEqual(identity["ema_param_sha256"], self.ema_sha)
            self.assertEqual(identity["normalizer_fields_sha256"], self.fields_sha)
            self.assertEqual(identity["adapter_sampler_seed"], 20261217)

            # Wrong adapter checkpoint hash.
            bad = make_adapter()
            bad.info["checkpoint_sha256"] = "f" * 64
            with self.assertRaises(ValueError):
                rt.capture_runtime_identity(bad, self.checkpoint, self.normalizer, "flat", 6, 1)

            # Wrong adapter normalizer hash.
            bad = make_adapter()
            bad.info["normalizer_sha256"] = "e" * 64
            with self.assertRaises(ValueError):
                rt.capture_runtime_identity(bad, self.checkpoint, self.normalizer, "flat", 6, 1)

            # Normalizer stats mismatch.
            bad = make_adapter()
            bad.stats = dict(bad.stats, state={"mean": [9.0], "std": [1.0]})
            with self.assertRaises(ValueError):
                rt.capture_runtime_identity(bad, self.checkpoint, self.normalizer, "flat", 6, 1)

            # CFG mode / scale / det_z0 readback violations.
            bad = make_adapter()
            bad.info["command_cfg_mode"] = "cfg_step2"
            with self.assertRaises(ValueError):
                rt.capture_runtime_identity(bad, self.checkpoint, self.normalizer, "flat", 6, 1)

            bad = make_adapter()
            bad.info["command_cfg_scale"] = 1.25
            with self.assertRaises(ValueError):
                rt.capture_runtime_identity(bad, self.checkpoint, self.normalizer, "flat", 6, 1)

            bad = make_adapter()
            bad.info["det_z0"] = False
            with self.assertRaises(ValueError):
                rt.capture_runtime_identity(bad, self.checkpoint, self.normalizer, "flat", 6, 1)

            # Missing adapter metadata.
            bad = make_adapter()
            bad.info = None
            with self.assertRaises(ValueError):
                rt.capture_runtime_identity(bad, self.checkpoint, self.normalizer, "flat", 6, 1)

        # Loaded runtime EMA weights differ from checkpoint EMA weights.
        adapter = make_adapter()
        wrong_ema = {
            "layer.weight": FakeTensor(b"\x01\x02\x03\x04", shape=(2,), dtype="torch.float32")
        }
        with mock.patch.object(rt, "load_ema_state_dict", return_value=wrong_ema):
            with self.assertRaises(ValueError) as ctx:
                rt.capture_runtime_identity(adapter, self.checkpoint, self.normalizer, "flat", 6, 1)
        self.assertIn("EMA parameter hash", str(ctx.exception))

    def test_state_dict_sha256_rule_and_ema_loader_checks(self):
        expected = rt.state_dict_sha256(self.ema_state)
        self.assertEqual(expected, self.ema_sha)
        self.assertNotEqual(
            expected, rt.state_dict_sha256({"layer.weight": FakeTensor(b"\x00", shape=(1,))})
        )
        self.assertNotEqual(
            expected,
            rt.state_dict_sha256(
                {"layer.weight": FakeTensor(b"\x00\x00\x00\x40\x00\x00\x00\x40", shape=(2,))}
            ),
        )
        self.assertNotEqual(
            expected,
            rt.state_dict_sha256(
                {
                    "layer.weight": FakeTensor(
                        b"\x00\x00\x80\x3f\x00\x00\x00\x40", shape=(2,), dtype="torch.float64"
                    )
                }
            ),
        )

        class FakeTorch:
            def __init__(self, payload):
                self.payload = payload
                self.calls = []

            def load(self, path, **kwargs):
                self.calls.append((path, kwargs))
                return self.payload

        fake_torch = FakeTorch({"normalizer_sha256": self.norm_sha, "ema": {"w": 1}})
        with mock.patch.dict(sys.modules, {"torch": fake_torch}):
            weights = rt.load_ema_state_dict(self.checkpoint, self.normalizer)
        self.assertEqual(weights, {"w": 1})
        self.assertEqual(fake_torch.calls[0][1], {"map_location": "cpu", "weights_only": True})

        fake_torch = FakeTorch({"normalizer_sha256": "bad", "ema": {"w": 1}})
        with mock.patch.dict(sys.modules, {"torch": fake_torch}):
            with self.assertRaises(ValueError):
                rt.load_ema_state_dict(self.checkpoint, self.normalizer)

        fake_torch = FakeTorch({"normalizer_sha256": self.norm_sha})
        with mock.patch.dict(sys.modules, {"torch": fake_torch}):
            with self.assertRaises(ValueError):
                rt.load_ema_state_dict(self.checkpoint, self.normalizer)

    def test_normalizer_validation_and_terrain_helpers(self):
        with self.assertRaises((ValueError, FileNotFoundError)):
            rt.normalizer_fields(self.root / "missing.json")
        broken = self.root / "broken.json"
        broken.write_text(json.dumps({"fields": {"state": {}, "action": {}, "command": {}}}),
                          encoding="utf-8")
        with self.assertRaises(ValueError) as ctx:
            rt.normalizer_fields(broken)
        self.assertIn("future_state", str(ctx.exception))
        broken.write_text(json.dumps({"not_fields": {}}), encoding="utf-8")
        with self.assertRaises(ValueError):
            rt.normalizer_fields(broken)
        self.assertEqual(rt.normalizer_fields(self.normalizer), self.fields)

        self.assertEqual(rt.terrain_seed("flat"), 20261906)
        self.assertEqual(rt.terrain_seed("stairs_up"), 20261206)
        self.assertEqual(rt.terrain_seed("stepping_stones_columns"), 20261506)
        self.assertEqual(rt.terrain_vx("stepping_stones_columns"), 0.45)
        self.assertEqual(rt.terrain_vx("stairs_up"), 0.5)

        self.assertEqual(rt.resolve_terrains("flat"), ["flat"])
        self.assertEqual(rt.resolve_terrains("flat,slopes"), ["flat", "slopes"])
        self.assertEqual(rt.resolve_terrains(all_six=True), list(rt.ALL_TERRAINS))
        for terrain_arg, all_six in (
            (None, False),
            ("", False),
            ("unknown", False),
            ("flat,flat", False),
            ("flat", True),
        ):
            with self.assertRaises(ValueError):
                rt.resolve_terrains(terrain_arg, all_six)

    def test_missing_files_and_bad_runtime_args_rejected(self):
        backend = make_fake_backend()
        out = self.root / "missing_ckpt"
        argv = self._base_argv(out, terrain="flat")
        argv[1] = str(self.root / "does_not_exist.pt")
        with self.assertRaises(FileNotFoundError):
            self._main(argv, backend)
        argv = self._base_argv(out, terrain="flat", extra=["--num-envs", "0"])
        with self.assertRaises(ValueError):
            self._main(argv, backend)
        argv = self._base_argv(out, terrain="flat", extra=["--delay-substeps", "-1"])
        with self.assertRaises(ValueError):
            self._main(argv, backend)

    def test_load_backend_wires_remote_modules(self):
        fake_isaacgym = types.ModuleType("isaacgym")
        fake_dp = types.ModuleType("eval_multiskill_dp")
        fake_cmd = types.ModuleType("collect_multiskill_depth")
        fake_eu = types.ModuleType("eval_unified")
        fake_psr = types.ModuleType("pointmap_student_runtime")

        class SentinelAdapter(object):
            pass

        fake_psr.PointMapStudentAdapter = SentinelAdapter
        modules = {
            "isaacgym": fake_isaacgym,
            "eval_multiskill_dp": fake_dp,
            "collect_multiskill_depth": fake_cmd,
            "eval_unified": fake_eu,
            "pointmap_student_runtime": fake_psr,
        }
        with mock.patch.dict(sys.modules, modules), mock.patch.object(sys, "path", list(sys.path)):
            backend = rt.load_backend()
        self.assertIs(backend["dp"], fake_dp)
        self.assertIs(backend["cmd_mod"], fake_cmd)
        self.assertIs(backend["eu"], fake_eu)
        self.assertIs(backend["adapter_cls"], SentinelAdapter)

    def test_python38_syntax_compatibility(self):
        paths = [Path(rt.__file__), Path(__file__)]
        for path in paths:
            source = path.read_text(encoding="utf-8")
            tree = ast.parse(source, filename=str(path), feature_version=(3, 8))
            for node in ast.walk(tree):
                if isinstance(node, ast.JoinedStr):
                    for child in ast.walk(node):
                        if isinstance(child, ast.Constant) and isinstance(child.value, str):
                            self.assertNotIn(
                                "\\", child.value, "backslash in f-string in %s" % path
                            )

            def check_annotation(annotation):
                if annotation is None:
                    return
                for sub in ast.walk(annotation):
                    if isinstance(sub, ast.BinOp) and isinstance(sub.op, ast.BitOr):
                        self.fail("PEP 604 union annotation in %s" % path)
                    if isinstance(sub, ast.Subscript) and isinstance(sub.value, ast.Name):
                        if sub.value.id in ("list", "dict", "tuple", "set", "frozenset", "type"):
                            self.fail("PEP 585 builtin generic annotation in %s" % path)

            for node in ast.walk(tree):
                if isinstance(node, ast.arg):
                    check_annotation(node.annotation)
                elif isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
                    check_annotation(node.returns)
                elif isinstance(node, ast.AnnAssign):
                    check_annotation(node.annotation)


if __name__ == "__main__":
    unittest.main()
