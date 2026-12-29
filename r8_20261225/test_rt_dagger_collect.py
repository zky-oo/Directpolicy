"""CPU tests for the P1 classic DAgger scene, collector and dev evaluator."""
import ast
import copy
import hashlib
import importlib
import json
import os
from pathlib import Path
import sys
import tempfile
import textwrap
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np

import bc_eval
import rt_dagger_collect as collector
import rt_dagger_eval as evaluator
import rt_dagger_scene as scene

HERE = Path(__file__).resolve().parent
FILES = ("rt_dagger_scene.py", "rt_dagger_collect.py", "rt_dagger_eval.py",
         "test_rt_dagger_collect.py")


def sha_bytes(value):
    return hashlib.sha256(np.ascontiguousarray(value).tobytes()).hexdigest()


def _install_torch_stub():
    if "torch" in sys.modules:
        return

    class _NoGrad:
        def __call__(self, fn):
            return fn

        def __enter__(self):
            return self

        def __exit__(self, *args):
            return False

    torch = type(sys)("torch")
    torch.__version__ = "0.0-stub"
    nn = type(sys)("torch.nn")
    functional = type(sys)("torch.nn.functional")
    torch.nn = nn
    nn.functional = functional
    torch.Tensor = type("Tensor", (), {})
    torch.float32 = np.float32
    torch.float64 = np.float64
    torch.bool = np.bool_
    torch.long = np.int64
    torch.int64 = np.int64
    torch.uint8 = np.uint8
    torch.no_grad = lambda: _NoGrad()
    torch.inference_mode = lambda: _NoGrad()
    torch.autocast = lambda *args, **kwargs: _NoGrad()
    torch.as_tensor = lambda value, device=None, dtype=None: (
        np.asarray(value, dtype=dtype) if dtype is not None else np.asarray(value))
    torch.tensor = lambda value, **kwargs: np.asarray(value)
    torch.zeros = lambda *shape, **kwargs: np.zeros(shape, dtype=kwargs.get("dtype", np.float32))
    torch.zeros_like = lambda value, **kwargs: np.zeros_like(
        np.asarray(value), dtype=kwargs.get("dtype", np.asarray(value).dtype))
    torch.ones_like = lambda value, **kwargs: np.ones_like(
        np.asarray(value), dtype=kwargs.get("dtype", np.asarray(value).dtype))
    torch.cat = lambda values, dim=0: np.concatenate([np.asarray(v) for v in values], axis=dim)
    torch.stack = lambda values, dim=0: np.stack([np.asarray(v) for v in values], axis=dim)
    torch.clamp = np.clip
    torch.isfinite = np.isfinite
    sys.modules["torch"] = torch
    sys.modules["torch.nn"] = nn
    sys.modules["torch.nn.functional"] = functional


def _load_dagger_data():
    """Import the real rt_dagger_data module; use a tiny torch stub only when torch is absent."""
    try:
        import torch  # noqa: F401
    except ImportError:
        _install_torch_stub()
    return importlib.import_module("rt_dagger_data")


def _to_np(value):
    if hasattr(value, "detach"):
        return value.detach().cpu().numpy()
    return np.asarray(value)


def normalizer_json():
    fields = {}
    for key, dim in (("state", 114), ("command", 3), ("action", 29)):
        fields[key] = dict(mean=[0.0]*dim, std=[1.0]*dim)
    return {"fields": fields}


def make_trial_tree(root):
    """Create a temporary directory tree with the locked path names (tiny fake files)."""
    root = Path(root).resolve()
    base = root / "r8_20261225" / "retrain"
    norm = base / "data" / "normalizer.json"
    norm.parent.mkdir(parents=True)
    norm.write_bytes(json.dumps(normalizer_json()).encode())
    parent = base / "formal_60k" / "student_step30000.pt"
    parent.parent.mkdir(parents=True)
    parent.write_bytes(b"parent")
    teacher = root / "multiskill_20261206" / "teachers" / "accepted" / "stairs_down.pt"
    teacher.parent.mkdir(parents=True)
    teacher.write_bytes(b"teacher")
    return root, base, norm, parent, teacher


class Py38CompatibilityTests(unittest.TestCase):
    def _annotation_bitor(self, node):
        if node is None:
            return False
        for child in ast.walk(node):
            if isinstance(child, ast.BinOp) and isinstance(child.op, ast.BitOr):
                return True
        return False

    def test_four_files_are_python38_clean(self):
        for name in FILES:
            path = HERE / name
            with self.subTest(file=name):
                src = path.read_text()
                tree = ast.parse(src, filename=name, feature_version=(3, 8))
                for node in ast.walk(tree):
                    self.assertFalse(isinstance(node, getattr(ast, "Match", ())),
                                     "match statement in " + name)
                    if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
                        args = list(node.args.args)+list(node.args.kwonlyargs)
                        if node.args.vararg:
                            args.append(node.args.vararg)
                        if node.args.kwarg:
                            args.append(node.args.kwarg)
                        for arg in args:
                            self.assertFalse(self._annotation_bitor(arg.annotation),
                                             "PEP604 union in " + name)
                        self.assertFalse(self._annotation_bitor(node.returns),
                                         "PEP604 union in " + name)
                    if isinstance(node, ast.AnnAssign):
                        self.assertFalse(self._annotation_bitor(node.annotation),
                                         "PEP604 union in " + name)
                # Python 3.8 also forbids backslashes inside f-string expressions.
                compile(src, name, "exec", ast.PyCF_ONLY_AST)

    def test_no_shared_contract_names_changed(self):
        self.assertEqual(collector.FORMAT, "r8_p1_dagger_v1")
        self.assertEqual(collector.STUDENT_SHA,
                         "41a493d228526ca6bb44635a3db825cbaf43b7f677f705295da56669ba7ba036")
        self.assertEqual(collector.NORMALIZER_SHA,
                         "0dc690c0501982168f4c254b1d5e09692f167c7c3eeca09ffb55f8bca4eb4430")
        self.assertEqual(collector.TEACHER_SHA,
                         "e89febf95b6e35e7de1ee5cf82531b068db3a7d5603d0d8fb3eddb538cb1c7a5")


class SeedTableTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.plan = scene.jobs()
        cls.profiles = scene.audit_profiles()

    def test_job_groups_seeds_and_variants(self):
        groups = {
            "p1_train_straight": ("train", "straight", 83100000, 2, 32, 2100),
            "p1_sup_train_straight": ("train", "straight", 83102000, 1, 32, 2100),
            "p2_train_straight": ("train", "straight", 83300000, 3, 32, 2100),
            "p1_train_turn": ("train", "turn", 83200000, 16, 8, 793),
            "p2_train_turn": ("train", "turn", 83400000, 6, 8, 793),
            "dev_straight": ("dev", "straight", 84100000, 1, 32, 2100),
            "dev_turn": ("dev", "turn", 84200000, 2, 8, 793),
        }
        self.assertEqual(len(self.plan), sum(v[3] for v in groups.values()))
        self.assertEqual(len(self.plan), 31)
        order = []
        for job in self.plan:
            order.append(job["job_id"])
            self.assertIn(job["job_id"], groups)
            role, motion, base, count, n, ticks = groups[job["job_id"]]
            j = job["batch_index"]
            self.assertEqual(job["split"], role)
            self.assertEqual(job["motion"], motion)
            self.assertEqual(job["seed"], base + 1000*j)
            self.assertEqual(job["adapter_seed"], job["seed"] + 11)
            self.assertEqual(job["n"], n)
            self.assertEqual(job["ticks"], ticks)
            self.assertEqual(job["terrain_seeds"], list(range(job["seed"]+101, job["seed"]+101+n)))
            self.assertEqual(job["camera_seeds"], list(range(job["seed"]+301, job["seed"]+301+n)))
            levels = [2+2*(i % 4) for i in range(n)] if motion == "straight" else [6+2*(i % 2) for i in range(n)]
            self.assertEqual(job["levels"], levels)
            if job["job_id"] in ("p1_train_turn", "p2_train_turn"):
                self.assertEqual(job["variant"], scene.VARIANTS[j % 4])
            else:
                self.assertEqual(job["variant"], "nominal")
            self.assertEqual(job["profile_manifest_sha256"], scene.GROUPS[job["job_id"]][2])
        # Group-major, batch-index order.
        self.assertEqual(order, ["p1_train_straight"]*2 + ["p1_sup_train_straight"] +
                         ["p2_train_straight"]*3 + ["p1_train_turn"]*16 + ["p2_train_turn"]*6 +
                         ["dev_straight"] + ["dev_turn"]*2)
        self.assertEqual([j["variant"] for j in self.plan if j["job_id"] == "p1_train_turn"][:4],
                         ["orig_0", "flip_0", "orig_m04", "flip_m04"])
        self.assertEqual(scene.GROUPS["p1_train_turn"][2],
                         "248ab6aa3d56ff65226e63dcf5e144367a2bd17642dcac084a052c3dc2861ff8")

    def test_select_job_requires_exactly_one_match(self):
        self.assertEqual(scene.select_job("p1_train_straight", "train", 1)["seed"], 83101000)
        self.assertEqual(scene.select_job("p1_train_straight", "train", 0)["seed"], 83100000)
        self.assertEqual(scene.select_job("p1_sup_train_straight", "train", 0)["seed"], 83102000)
        self.assertEqual(scene.select_job("83203000", "train")["variant"], "flip_m04")
        self.assertEqual(scene.select_job("p1_train_turn", "train", 2)["variant"], "orig_m04")
        self.assertEqual(scene.select_job("dev_straight", "dev")["seed"], 84100000)
        with self.assertRaises(ValueError):
            scene.select_job("straight", "train")
        with self.assertRaises(ValueError):
            scene.select_job("p1_train_turn", "train", 16)
        with self.assertRaises(ValueError):
            scene.select_job("p1_train_straight", "dev", 0)

    def test_profile_fingerprints_and_locked_manifest_hashes(self):
        for group, (_, count, expected) in scene.GROUPS.items():
            rows = []
            for job in self.plan:
                if job["job_id"] != group:
                    continue
                for seed, level in zip(job["terrain_seeds"], job["levels"]):
                    rows.append(scene.profile_fingerprint(seed, level,
                                                          scene.reference_native(seed, level)))
            self.assertEqual(scene.manifest_sha(rows), expected)
            self.assertEqual(len(rows), 32*count if "straight" in group else 8*count)
        native = scene.reference_native(83100101, 2)
        fp = scene.profile_fingerprint(83100101, 2, native)
        self.assertEqual(fp["native_sha"], sha_bytes(native))
        self.assertEqual(fp["descent"], sha_bytes(native[80:, 80]))
        line = "%d,%d,%s,%s\n" % (83100101, 2, fp["native_sha"], fp["descent"])
        self.assertEqual(scene.manifest_sha([fp]), hashlib.sha256(line.encode()).hexdigest())
        with self.assertRaises(ValueError):
            scene.profile_fingerprint(1, 2, native.astype(np.int32))
        bad = native.copy()
        bad[90, 80] = bad[80, 80] + 5
        with self.assertRaises(ValueError):
            scene.profile_fingerprint(1, 2, bad)

    def test_reserved_seed_blacklist_includes_hidden_fixed_and_bc(self):
        reserved = scene.reserved_seeds()
        for value in range(72520000, 72520064):
            self.assertIn(value, reserved)
        for value in (72521000, 72521011, 72540000):
            self.assertIn(value, reserved)
        for value in list(range(71223001, 71223009)) + list(range(71223011, 71223019)):
            self.assertIn(value, reserved)
        for value in range(72512000, 72512008):
            self.assertIn(value, reserved)
        for value in (72514000, 72514011, 72533000):
            self.assertIn(value, reserved)
        for value in (71223000, 71223011, 71242000):
            self.assertIn(value, reserved)
        bc = scene.rt_scene.jobs()
        self.assertEqual(len(bc), 46)
        for job in bc:
            base = job["seed"]
            for value in (base, base+9001, base+19000):
                self.assertIn(value, reserved)
            for i in range(job["n"]):
                self.assertIn(base+1+i, reserved)
                self.assertIn(base+11+i, reserved)

    def test_p1_seeds_disjoint_from_all_reserved(self):
        reserved = scene.reserved_seeds()
        p1 = set()
        for job in self.plan:
            for value in [job["seed"], job["adapter_seed"]] + job["terrain_seeds"] + job["camera_seeds"]:
                self.assertNotIn(value, reserved)
                p1.add(value)
        self.assertEqual(len(p1), 7*66 + 24*18)
        scene.check_seeds(self.plan)

    def test_check_seeds_fails_closed_on_any_collision(self):
        original = scene.reserved_seeds()
        with patch.object(scene, "reserved_seeds", lambda: set(original) | {83100000}):
            with self.assertRaises(ValueError):
                scene.check_seeds(self.plan)
        with patch.object(scene, "reserved_seeds", lambda: set(original) | {84100000}):
            with self.assertRaises(ValueError):
                scene.check_seeds(self.plan)
        broken = copy.deepcopy(self.plan)
        broken[0]["terrain_seeds"][0] = 83100000
        with self.assertRaises(ValueError):
            scene.check_seeds(broken)
        broken = copy.deepcopy(self.plan)
        broken[0]["adapter_seed"] = True
        with self.assertRaises(ValueError):
            scene.check_seeds(broken)
        broken = copy.deepcopy(self.plan)
        broken[1]["camera_seeds"][-1] = broken[0]["camera_seeds"][0]
        with self.assertRaises(ValueError):
            scene.check_seeds(broken)
        with self.assertRaises(ValueError):
            scene.check_seeds(self.plan[:-1])

    def test_656_profile_collision_guard(self):
        self.assertEqual(len(self.profiles), 656)
        scene.check_profiles(self.profiles)
        for key in ("seed", "native_sha", "descent", "drops"):
            self.assertEqual(len({r[key] for r in self.profiles}), 656)
        rows = copy.deepcopy(self.profiles)
        rows[1]["native_sha"] = rows[0]["native_sha"]
        with self.assertRaises(ValueError):
            scene.check_profiles(rows)
        with self.assertRaises(ValueError):
            scene.check_profiles(rows[:655])


class ValidRowsTests(unittest.TestCase):
    def _inputs(self):
        t, n = 12, 3
        k = np.arange(t)
        fail_at = [t, 6, 4]
        live = np.zeros((t, n), bool)
        bad = np.zeros((t, n), bool)
        term = np.zeros((t, n), bool)
        reset = np.zeros((t, n), bool)
        for lane, stop in enumerate(fail_at):
            live[:, lane] = k <= stop
        bad[6, 1] = True
        term[4, 2] = True
        reset[4, 2] = True
        ready = k >= 2
        policy = live & ready[:, None]
        executed = live.copy()
        alpha = np.ones((t, n), np.float32)
        alpha[3, 0] = 0.0
        return live, bad, term, reset, ready, policy, executed, alpha, fail_at

    def test_mask_keeps_pre_failure_rows_and_failed_lanes(self):
        live, bad, term, reset, ready, policy, executed, alpha, fail_at = self._inputs()
        mask, fail = collector.valid_rows(live, bad, term, reset, ready, policy, executed, alpha)
        self.assertEqual(fail.tolist(), fail_at)
        self.assertEqual(mask.shape, (12, 3))
        # Lane 0 survives; alpha==0 at k=3 and ready==False at k<2 are dropped.
        self.assertEqual(np.flatnonzero(mask[:, 0]).tolist(), [2] + list(range(4, 12)))
        # Lane 1 failed at k=6: k<6 pre-failure rows remain, k>=6 are dropped.
        self.assertEqual(np.flatnonzero(mask[:, 1]).tolist(), [2, 3, 4, 5])
        # Lane 2 failed at k=4: reset/term rows are dropped, earlier rows remain.
        self.assertEqual(np.flatnonzero(mask[:, 2]).tolist(), [2, 3])
        self.assertFalse(mask[6, 1])
        self.assertFalse(mask[4, 2])
        full, fail = collector.valid_rows(live, bad, term, reset, ready[:, None].repeat(3, 1),
                                         policy, executed, alpha)
        np.testing.assert_array_equal(full, mask)
        np.testing.assert_array_equal(fail, fail_at)

    def test_policy_and_execution_gates_drop_rows(self):
        live, bad, term, reset, ready, policy, executed, alpha, _ = self._inputs()
        policy[5, 0] = False
        executed[6, 0] = False
        mask, fail = collector.valid_rows(live, bad, term, reset, ready, policy, executed, alpha)
        self.assertFalse(mask[5, 0])
        self.assertFalse(mask[6, 0])
        self.assertTrue(mask[7, 0])

    def test_failure_on_first_tick_and_last_row(self):
        t, n = 5, 2
        live = np.ones((t, n), bool)
        live[1:, 0] = False
        bad = np.zeros((t, n), bool)
        bad[0, 0] = True
        term = np.zeros((t, n), bool)
        reset = np.zeros((t, n), bool)
        ready = np.ones(t, bool)
        mask, fail = collector.valid_rows(live, bad, term, reset, ready, live, live.copy(),
                                          np.ones((t, n), np.float32))
        self.assertEqual(fail.tolist(), [0, t])
        self.assertFalse(mask[:, 0].any())
        self.assertTrue(mask[:, 1].all())

    def test_bad_masks_and_revival_fail_closed(self):
        live, bad, term, reset, ready, policy, executed, alpha, _ = self._inputs()
        broken = live.copy()
        broken[5, 0] = False
        with self.assertRaises(ValueError):
            collector.valid_rows(broken, bad, term, reset, ready, policy, executed, alpha)
        revival = live.copy()
        revival[8, 1] = True
        with self.assertRaises(ValueError):
            collector.valid_rows(revival, bad, term, reset, ready, policy, executed, alpha)
        with self.assertRaises(ValueError):
            collector.valid_rows(live.astype(int), bad, term, reset, ready, policy, executed, alpha)
        with self.assertRaises(ValueError):
            collector.valid_rows(live, bad, term, reset, ready, policy, executed, alpha[:, :2])
        with self.assertRaises(ValueError):
            collector.valid_rows(live, bad, term, reset, ready, policy, executed, alpha*2.)


class LabelAndShadowTests(unittest.TestCase):
    def test_labels_clip_arms_then_joint_bounds_preserve_raw(self):
        defaults = np.zeros(29, np.float32)
        scales = np.ones(29, np.float32)
        ref = np.zeros(14, np.float32)
        limits = np.stack((-np.ones(29), np.ones(29)), axis=1).astype(np.float32)
        expert = np.zeros((2, 29), np.float32)
        expert[:, :15] = 0.5
        expert[0, 0] = 200.0
        expert[0, 15] = 100.0
        expert[0, 16] = -100.0
        expert[0, 17] = 0.35
        expert[1, 15:] = 0.05
        raw, target = collector.labels(expert, defaults, scales, ref, limits)
        self.assertEqual(raw.dtype, np.float32)
        self.assertEqual(target.dtype, np.float32)
        self.assertEqual(float(raw[0, 0]), 100.0)
        self.assertEqual(float(raw[0, 15]), 100.0)
        self.assertAlmostEqual(float(target[0, 0]), 0.975, places=6)
        self.assertAlmostEqual(float(target[0, 15]), 0.2, places=6)
        self.assertAlmostEqual(float(target[0, 16]), -0.2, places=6)
        self.assertAlmostEqual(float(target[0, 17]), 0.2, places=6)
        self.assertTrue(abs(float(raw[0, 17])-0.35) < 1e-6)
        self.assertTrue(np.all(target <= limits[:, 1]-.025))
        self.assertTrue(np.all(target >= limits[:, 0]+.025))
        with self.assertRaises(ValueError):
            collector.labels(expert, defaults, np.zeros(29), ref, limits)
        with self.assertRaises(ValueError):
            collector.labels(expert, defaults, scales, ref, limits[:20])
        bad = expert.copy()
        bad[0, 3] = np.nan
        with self.assertRaises(ValueError):
            collector.labels(bad, defaults, scales, ref, limits)

    def test_shadow_query_never_uses_expert_for_student_return(self):
        n = 4
        cmd = np.zeros((n, 3), np.float32)
        cmd[:, 0] = 0.55
        target = np.arange(n*29, dtype=np.float32).reshape(n, 29)*0.01
        live = np.ones(n, bool)

        class Fake:
            def __init__(self, expert, command):
                self.expert = expert
                self.command = command
                self.calls = 0

            def action(self):
                self.calls += 1
                return self.expert.copy(), self.command.copy()

        expert = np.full((n, 29), 0.125, np.float32)
        fake = Fake(expert, cmd)
        chosen, act, tcmd = collector.shadow_query(fake, cmd, cmd.copy(), cmd.copy(), live, target)
        np.testing.assert_array_equal(chosen, target)
        np.testing.assert_array_equal(act, expert)
        np.testing.assert_array_equal(tcmd, cmd)
        chosen2, act2, tcmd2 = collector.shadow_query(fake, cmd, cmd.copy(), cmd.copy(), live, target,
                                                      substitute=True)
        np.testing.assert_array_equal(chosen2, target)
        self.assertFalse(np.array_equal(act, act2))
        expected = np.broadcast_to(np.linspace(-99., 99., 29, dtype=np.float32), expert.shape)
        np.testing.assert_array_equal(act2, expected)
        np.testing.assert_array_equal(tcmd2, cmd)
        self.assertTrue(np.isfinite(act2).all())

        # Dynamics driven only by the returned student target cannot change.
        state_a, state_b = 0.0, 0.0
        for step in range(6):
            c = cmd.copy()
            c[:, 0] += 0.01*step
            f = Fake(expert, c)
            a = collector.shadow_query(f, c, c.copy(), c.copy(), live, target, False)[0]
            b = collector.shadow_query(f, c, c.copy(), c.copy(), live, target, True)[0]
            state_a = 0.5*state_a + float(a.sum())
            state_b = 0.5*state_b + float(b.sum())
        self.assertEqual(state_a, state_b)

    def test_shadow_query_rejects_mismatch_or_nonfinite(self):
        n = 2
        cmd = np.zeros((n, 3), np.float32)
        target = np.zeros((n, 29), np.float32)
        live = np.ones(n, bool)

        class Fake:
            def __init__(self, expert, command):
                self.expert = expert
                self.command = command

            def action(self):
                return self.expert.copy(), self.command.copy()

        good = Fake(np.zeros((n, 29)), cmd)
        bad_input = cmd.copy()
        bad_input[0, 0] = 0.02
        with self.assertRaises(ValueError):
            collector.shadow_query(good, cmd, cmd, bad_input, live, target)
        with self.assertRaises(ValueError):
            collector.shadow_query(good, cmd, bad_input, cmd, live, target)
        bad_expert = np.zeros((n, 29))
        bad_expert[0, 0] = np.nan
        with self.assertRaises(ValueError):
            collector.shadow_query(Fake(bad_expert, cmd), cmd, cmd, cmd, live, target)
        with self.assertRaises(ValueError):
            collector.shadow_query(Fake(np.zeros((n, 28)), cmd), cmd, cmd, cmd, live, target)
        with self.assertRaises(ValueError):
            collector.shadow_query(Fake(np.zeros((n, 29)), cmd+0.05), cmd, cmd, cmd, live, target)

    def test_target_student_assertion_and_raw_exec(self):
        defaults = np.zeros(29, np.float32)
        scales = np.ones(29, np.float32)
        student = np.full((2, 29), 0.25, np.float32)
        raw_exec = np.clip((student-defaults)/scales, -100, 100).astype(np.float32)
        collector.check_action(student.copy(), student, raw_exec, defaults, scales)
        with self.assertRaises(ValueError):
            collector.check_action(student.copy()+0.01, student, raw_exec, defaults, scales)
        with self.assertRaises(ValueError):
            collector.check_action(student.copy(), student, raw_exec+0.01, defaults, scales)

    def test_evidence_ignores_expert_only_fields(self):
        t, n = 3, 2
        x = {}
        for key, shape in (("root", (t, n, 13)), ("post", (t, n, 13)), ("state", (t, n, 114)),
                           ("feet", (t, n, 2, 3)), ("force", (t, n, 4)), ("target", (t, n, 29)),
                           ("raw_exec", (t, n, 29)), ("sent", (t, n, 29)),
                           ("cmd", (t, n, 3)), ("req", (t, n, 3)), ("raw4", (t, n, 4, 29)),
                           ("fused4", (t, n, 4, 29)), ("slots", (t, n, 4)), ("age", (t, n, 4)),
                           ("odom", (t, n, 3)), ("estimate", (t, n)), ("floor", (t, n)),
                           ("teacher_target", (t, n, 29)), ("teacher_raw_target", (t, n, 29)),
                           ("expert_raw", (t, n, 29))):
            x[key] = np.zeros(shape, np.float32)
        for key in ("live", "bad", "term", "reset"):
            x[key] = np.ones((t, n), bool)
        x["queue"] = np.zeros(t, np.uint64)
        x["drive"] = np.zeros(t, np.uint64)
        x["rng"] = np.zeros((t, 32), np.uint8)
        x["obs_digest"] = np.zeros((t, n), np.uint64)
        images = {"upper": np.zeros(14, np.float32), "depth_0": np.zeros((2, 4), np.uint16)}
        a = collector.evidence(x, images)
        y = {k: v.copy() for k, v in x.items()}
        y["teacher_target"][:] = 9.
        y["teacher_raw_target"][:] = 7.
        y["expert_raw"][:] = 5.
        b = collector.evidence(y, images)
        self.assertEqual(a, b)
        y["target"][0, 0, 0] = 1.
        self.assertNotEqual(a, collector.evidence(y, images))


def checked_fixture(t=40, n=2, fail_lane1=True, levels=(8, 4)):
    defaults = np.linspace(-0.5, 0.5, 29).astype(np.float32)
    scales = np.linspace(0.5, 1.5, 29).astype(np.float32)
    ref = np.linspace(-0.1, 0.1, 14).astype(np.float32)
    limits = np.stack((-1.2*np.ones(29), 1.2*np.ones(29)), axis=1).astype(np.float32)
    base = np.linspace(-50, 50, 29).astype(np.float32)
    expert_raw = np.tile(base, (t, n, 1)).astype(np.float32)
    expert_raw[:, :, 15:] *= 2.
    raw, label = collector.labels(expert_raw, defaults, scales, ref, limits)
    target = label.copy()
    raw_exec = np.clip((target-defaults)/scales, -100, 100).astype(np.float32)
    k = np.arange(t)
    live = np.ones((t, n), bool)
    bad = np.zeros((t, n), bool)
    term = np.zeros((t, n), bool)
    reset = np.zeros((t, n), bool)
    failed = bool(fail_lane1 and t > 20)
    if failed:
        live[:, 1] = k <= 20
        bad[20, 1] = True
        term[20, 1] = True
    ready = k >= 9
    alpha = (np.clip((k[:, None]-9)/20., 0, 1)*np.ones((1, n), np.float32)).astype(np.float32)
    policy = live & ready[:, None]
    executed = live.copy()
    state = np.zeros((t, n, 114), np.float32)
    state[:, :, :29] = 0.
    state[:, :, 3:7] = [0., 0., 0., 1.]
    state[0, :, 67:96] = target[0]
    state[1:, :, 67:96] = target[:-1]
    out_first = np.zeros((t, n, 29), np.float32)
    out_last = np.zeros((t, n, 29), np.float32)
    out_first[0] = target[0]
    out_first[1] = target[0]
    out_first[2:] = target[:-2]
    out_last[0] = target[0]
    out_last[1:] = target[:-1]
    post = np.zeros((t, n, 13), np.float32)
    post[:, :, 0] = (np.arange(t)[:, None]*0.01).astype(np.float32)
    root = np.zeros((t, n, 13), np.float32)
    root[:, :, 3:7] = [0., 0., 0., 1.]
    cmd = np.zeros((t, n, 3), np.float32)
    cmd[:, :, 0] = 0.55
    x = dict(state=state, cmd=cmd, req=cmd.copy(), teacher_cmd=cmd.copy(),
             teacher_input=cmd.copy(), student_cmd=cmd.copy(), teacher_target=label,
             teacher_raw_target=raw, student_target=target.copy(), target=target.copy(),
             raw_exec=raw_exec, out_first=out_first, out_last=out_last,
             expert_raw=expert_raw, alpha=alpha, live=live, bad=bad, term=term, reset=reset,
             teacher=np.zeros((t, n), bool), ready=ready, policy_called=policy,
             student_executed=executed, root=root, post=post,
             feet=np.zeros((t, n, 2, 3), np.float32), force=np.zeros((t, n, 4), np.float32),
             fused4=np.zeros((t, n, 4, 29), np.float32),
             raw4=np.zeros((t, n, 4, 29), np.float32), age=np.zeros((t, n, 4), np.float32),
             slots=np.zeros((t, n, 4), np.float32),
             sent=np.zeros((t, n, 29), np.float32), odom=np.zeros((t, n, 3), np.float32),
             estimate=np.zeros((t, n), np.float32), floor=np.zeros((t, n), np.float32),
             obs_digest=np.zeros((t, n), np.uint64))
    trial = type("Trial", (), {})()
    trial.cfg = type("Cfg", (), {"n": n})()
    trial.defaults, trial.scales, trial.ref, trial.limits = defaults, scales, ref, limits
    trial.job = dict(ticks=t, levels=list(levels))
    trial.profiles = [dict(first=0.1, last=0.15), dict(first=0.1, last=0.15)]
    result = dict(rows=[dict(level=levels[0], survived=True,
                             term_reasons=["bad"] if failed else []),
                        dict(level=levels[-1], survived=not failed,
                             term_reasons=["bad"] if failed else [])])
    return x, trial, result


class CheckedTicksAndLabelsTests(unittest.TestCase):
    def test_checked_ticks_accepts_consistent_stream_and_keeps_pre_failure(self):
        x, trial, result = checked_fixture()
        stats, audit = collector.checked_ticks(x, trial, result)
        self.assertEqual(stats[0]["lane"], 0)
        self.assertEqual(stats[0]["k_fail"], 40)
        self.assertTrue(stats[0]["survived"])
        self.assertEqual(stats[0]["valid_rows"], 30)
        self.assertEqual(stats[0]["queries"], 40)
        self.assertEqual(stats[0]["cold_start_rows"], 10)
        self.assertEqual(stats[1]["k_fail"], 20)
        self.assertFalse(stats[1]["survived"])
        self.assertEqual(stats[1]["valid_rows"], 10)
        self.assertEqual(stats[1]["last_valid_k"], 19)
        self.assertEqual(audit["failed_lane_rows"], 10)
        self.assertLessEqual(audit["max_label_recompute_err"], 1e-6)
        self.assertGreater(audit["startup_clip_peak"], 0.)
        self.assertFalse(audit["shadow_invariance_checked"])
        valid = x["valid_row"]
        self.assertEqual(valid.dtype, np.bool_)
        self.assertTrue(valid[10, 0])
        self.assertFalse(valid[20, 1])
        self.assertTrue(valid[19, 1])
        self.assertFalse(valid[9, 0])  # alpha == 0 on the first ready tick

    def test_label_recompute_mismatch_is_rejected(self):
        x, trial, result = checked_fixture()
        y = {k: v.copy() for k, v in x.items()}
        y["teacher_target"][12, 0, 15] += 1e-3
        with self.assertRaisesRegex(ValueError, "label mismatch"):
            collector.checked_ticks(y, trial, result)
        y = {k: v.copy() for k, v in x.items()}
        y["teacher_raw_target"][12, 0, 3] += 2e-3
        with self.assertRaisesRegex(ValueError, "label mismatch"):
            collector.checked_ticks(y, trial, result)

    def test_other_contract_violations_are_rejected(self):
        x, trial, result = checked_fixture()
        y = {k: v.copy() for k, v in x.items()}
        y["target"][11, 0, 0] += 0.01
        with self.assertRaisesRegex(ValueError, "target != student_target"):
            collector.checked_ticks(y, trial, result)
        y = {k: v.copy() for k, v in x.items()}
        y["raw_exec"][11, 0, 0] += 0.01
        with self.assertRaisesRegex(ValueError, "raw_exec mismatch"):
            collector.checked_ticks(y, trial, result)
        y = {k: v.copy() for k, v in x.items()}
        y["cmd"][3, 0, 0] = np.nan
        with self.assertRaisesRegex(ValueError, "non-finite cmd"):
            collector.checked_ticks(y, trial, result)
        y = {k: v.copy() for k, v in x.items()}
        y["state"][5, 0, 67] += 1.
        with self.assertRaisesRegex(ValueError, "previous target history"):
            collector.checked_ticks(y, trial, result)
        y = {k: v.copy() for k, v in x.items()}
        y["teacher"][10, 0] = True
        with self.assertRaisesRegex(ValueError, "student authority/call count"):
            collector.checked_ticks(y, trial, result)
        y = {k: v.copy() for k, v in x.items()}
        y["out_last"][8] = y["target"][8]
        y["out_last"][9] = y["target"][8] + 0.01
        with self.assertRaisesRegex(ValueError, "delay endpoint out_last"):
            collector.checked_ticks(y, trial, result)

    def test_compact_ticks_dtypes_padding_and_shapes(self):
        x, trial, result = checked_fixture(t=40)
        collector.checked_ticks(x, trial, result)
        slots = np.zeros((40, 2, 4), np.int64)
        out = collector.compact_ticks(x, slots, 60)
        for key, value in out.items():
            self.assertEqual(len(value), 60, key)
        self.assertEqual(out["slots"].dtype, np.int64)
        self.assertEqual(out["obs_digest"].dtype, np.uint64)
        self.assertEqual(out["state"].dtype, np.float32)
        self.assertEqual(out["ready"].dtype, np.bool_)
        self.assertTrue(np.all(out["slots"][40:] == -1))
        self.assertTrue(np.all(out["pre_live"][40:] == False))
        self.assertFalse(out["valid_row"][40:].any())
        for key in ("pre_live", "bad_post", "valid_row", "teacher_target",
                    "teacher_raw_target", "student_target", "target", "slots"):
            self.assertIn(key, out)


class DefaultsAndRoundTripTests(unittest.TestCase):
    def test_row_defaults_handles_upstream_repeated_rows_and_camera_shape(self):
        defaults = np.linspace(-0.5, 0.5, 29).astype(np.float32)
        repeated = np.tile(defaults, (5, 1))
        out = collector.row_defaults(repeated, 5)
        self.assertEqual(out.shape, (29,))
        self.assertEqual(out.dtype, np.float32)
        np.testing.assert_array_equal(out, defaults)
        out[0] = 7.
        self.assertNotEqual(float(defaults[0]), 7.)
        np.testing.assert_array_equal(collector.row_defaults(defaults, 5), defaults)
        broken = repeated.copy()
        broken[3, 4] += 0.1
        with self.assertRaisesRegex(ValueError, "defaults rows differ"):
            collector.row_defaults(broken, 5)
        with self.assertRaisesRegex(ValueError, "defaults shape"):
            collector.row_defaults(repeated, 4)
        with self.assertRaisesRegex(ValueError, "defaults shape"):
            collector.row_defaults(defaults[:28], 5)
        with self.assertRaisesRegex(ValueError, "defaults shape"):
            collector.row_defaults(np.zeros((2, 5, 29), np.float32), 2)
        bad = defaults.copy()
        bad[0] = np.nan
        with self.assertRaisesRegex(ValueError, "non-finite defaults"):
            collector.row_defaults(bad, 5)
        trial = SimpleNamespace(ref=np.zeros(14, np.float32), defaults=repeated,
                                scales=np.ones(29, np.float32),
                                limits=np.stack((-np.ones(29), np.ones(29)), 1).astype(np.float32),
                                stream=SimpleNamespace(data=[]))
        with self.assertRaisesRegex(ValueError, "sensor calibration shape"):
            collector.camera_data(trial, {})

    def _roundtrip_tree(self, temp, data_mod):
        temp = Path(temp).resolve()
        work = temp / "work"
        root, base, norm, parent, teacher = make_trial_tree(work)
        norm_sha = bc_eval.sha256_file(norm)
        job = dict(job_id="p1_train_straight", batch_index=0, seed=83100000, split="train",
                   motion="straight", variant="nominal", n=2, ticks=12, adapter_seed=83100011,
                   levels=[2, 4], terrain_seeds=[83100101, 83100102],
                   camera_seeds=[83100301, 83100302], profile_manifest_sha256="c"*64)
        profiles = []
        for i, (seed, level) in enumerate(zip(job["terrain_seeds"], job["levels"])):
            grid = scene.expected_grid(job, i)
            drops = np.flatnonzero(np.diff(grid[:, 80]) < 0)
            edges = ((i // 8) * 620 + drops) * .05
            profiles.append(dict(
                seed=seed, level=level,
                native_sha=scene.digest(scene.reference_native(seed, level)),
                grid_sha=scene.digest(grid), first=float(edges[0]), last=float(edges[-1]),
                center_y=float((i * 200 + 80) * .05)))
        x, trial, result = checked_fixture(t=12, n=2, fail_lane1=False, levels=job["levels"])
        trial.job, trial.profiles = job, profiles
        times = np.array([0., .02, .04, .06], np.float64)
        x["slots"] = np.full((12, 2, 4), -1., np.float64)
        x["age"] = np.zeros((12, 2, 4), np.float32)
        for tick in range(9, 12):
            x["slots"][tick, :, :] = times
            x["age"][tick, :, :] = np.clip(.02*tick - times, 0, 1.5).astype(np.float32)
        simulator_defaults = np.tile(trial.defaults, (2, 1))
        policy_file = work / "policy_stub.py"
        policy_file.write_text("# policy identity stub\n")
        fake_student = SimpleNamespace(
            use_fusion=True, det_z0=True, ddim_steps=2, replan_frames=1, rolling=False,
            guidance_scale=0., stats=bc_eval.normalizer_fields(norm),
            info=dict(sampler_seed=job["adapter_seed"],
                      checkpoint_sha256=collector.STUDENT_SHA,
                      normalizer_sha256=collector.NORMALIZER_SHA,
                      command_cfg_mode="off", command_cfg_scale=1.0, step=30000),
            sampler=SimpleNamespace(denoise=lambda *args, **kwargs: None))
        prime_ids = dict(student_checkpoint=str(parent), student_sha256=collector.STUDENT_SHA,
                         normalizer_path=str(norm), normalizer_sha256=collector.NORMALIZER_SHA,
                         teacher_checkpoint=str(teacher), teacher_sha256=collector.TEACHER_SHA)
        Dagger = collector.trial_type(object, None, job, np.zeros((12, 3), np.float32),
                                      prime_ids, False)
        prime_self = SimpleNamespace()
        with patch.dict(sys.modules, {"policy": SimpleNamespace(__file__=str(policy_file))}), \
                patch.object(bc_eval, "sha256_file", return_value=collector.POLICY_SHA):
            Dagger.prime(prime_self, fake_student, None, None, None, None, None, None,
                         simulator_defaults, trial.scales, trial.ref)
        trial.defaults = prime_self.defaults
        self.assertEqual(trial.defaults.shape, (29,))
        self.assertEqual(trial.defaults.dtype, np.float32)
        np.testing.assert_array_equal(trial.defaults, simulator_defaults[0])
        stats, audit = collector.checked_ticks(x, trial, result)
        normalizer = normalizer_json()["fields"]
        sm, ss = (np.asarray(normalizer["state"][k], np.float32) for k in ("mean", "std"))
        cm, cs = (np.asarray(normalizer["command"][k], np.float32) for k in ("mean", "std"))
        am, sd = (np.asarray(normalizer["action"][k], np.float32) for k in ("mean", "std"))
        upper = np.ones((10, 15), np.float32)
        upper[:, :14] = trial.ref
        pointmap = np.zeros((4, 4, 54, 96), np.float32)
        for lane in range(2):
            for tick in np.flatnonzero(x["valid_row"][:, lane]):
                state = x["state"][tick-9:tick+1, lane].astype(np.float32).copy()
                state[:, 61:64] = 0
                cmd = x["cmd"][tick-9:tick+1, lane].astype(np.float32)
                obs = dict(state=(state-sm)/ss, base_velocity_valid=np.zeros(10, bool),
                           command=(cmd-cm)/cs, upper_reference=upper,
                           pointmap=pointmap.astype(np.float32),
                           depth_age=x["age"][tick, lane].astype(np.float32))
                x["obs_digest"][tick, lane] = data_mod.observation_digest(obs)
        cap_times = np.array([0., .02, .04, .06, .08, .10], np.float64)
        lanes = []
        for _ in range(2):
            lanes.append(dict(
                depth=np.zeros((6, 54, 96), np.uint16),
                depth_valid=np.zeros((6, 54, 96), np.uint8),
                depth_time=cap_times.copy(), depth_available_time=cap_times + 1/30.,
                depth_intrinsics=np.tile(np.eye(3, dtype=np.float32), (6, 1, 1)),
                depth_camera_pos_w=np.zeros((6, 3), np.float32),
                depth_camera_quat_xyzw=np.tile(np.array([0, 0, 0, 1], np.float32), (6, 1))))
        trial.stream = SimpleNamespace(data=lanes, settings=[[.004, .008], [.005, .007]])
        trial.policy_path = "/x/ref_runtime/src/policy.py"
        trial.student = SimpleNamespace(info={"step": 30000})
        trial.grid_sha, trial.mesh_sha = "g"*64, "m"*64
        trial.initial = np.zeros((2, 13), np.float32)
        trial.req = np.zeros((12, 3), np.float32)
        trial.layout = {}
        images, slots = collector.camera_data(trial, x)
        self.assertEqual(images["defaults"].shape, (29,))
        self.assertEqual(images["upper"].shape, (14,))
        self.assertEqual(images["scales"].shape, (29,))
        self.assertEqual(images["limits"].shape, (29, 2))
        ids = dict(student_checkpoint=str(parent), student_sha256=collector.STUDENT_SHA,
                   normalizer_path=str(norm), normalizer_sha256=norm_sha,
                   teacher_checkpoint=str(teacher), teacher_sha256=collector.TEACHER_SHA)
        trial.data = dict(live=x["live"])
        meta = collector.batch_meta(job, ids, trial, {}, stats, audit)
        out_root = temp / "batches"
        name = "%s-%d-%s" % (job["motion"], job["seed"],
                             bc_eval.sha256_json(dict(job, **ids))[:10])
        dest = out_root / "train" / name
        dest.mkdir(parents=True)
        np.savez_compressed(dest / "ticks.npz", **collector.compact_ticks(x, slots, 12))
        np.savez_compressed(dest / "sensors.npz", **images)
        meta["payload_sha256"] = {file: bc_eval.sha256_file(dest / file)
                                  for file in ("ticks.npz", "sensors.npz")}
        (dest / "dagger_meta.json").write_text(collector.encode(meta))
        return dict(x=x, trial=trial, out_root=out_root, norm=norm, norm_sha=norm_sha,
                    job=job, am=am, sd=sd)

    def test_roundtrip_complete_daggerdata_and_fetch_with_repeated_defaults(self):
        data_mod = _load_dagger_data()
        with tempfile.TemporaryDirectory() as temp:
            ctx = self._roundtrip_tree(temp, data_mod)
            x, trial, job = ctx["x"], ctx["trial"], ctx["job"]
            with patch.object(scene, "jobs", lambda split=None: [] if split == "dev" else [job]), \
                    patch.object(data_mod, "NORMALIZER", ctx["norm_sha"]):
                data = data_mod.DaggerData(ctx["out_root"], ctx["norm"],
                                           expected_normalizer_sha256=ctx["norm_sha"],
                                           complete=True)
                self.assertEqual(len(data), 4)
                obs, y, meta = data[0]
                row = meta["row"]
                self.assertEqual(meta["defaults"].shape, (29,))
                self.assertEqual(meta["scales"].shape, (29,))
                self.assertEqual(meta["limits"].shape, (29, 2))
                self.assertEqual(meta["upper"].shape, (14,))
                self.assertEqual(meta["stand"].shape, (29,))
                self.assertEqual(obs["pointmap"].shape, (4, 4, 54, 96))
                self.assertEqual(obs["depth_age"].shape, (4,))
                np.testing.assert_allclose(
                    meta["defaults"], trial.defaults, rtol=0, atol=0)
                np.testing.assert_allclose(
                    y, (x["teacher_target"][row.k, row.lane].astype(np.float32) -
                        ctx["am"]) / ctx["sd"], rtol=0, atol=1e-6)
                expected = x["teacher_raw_target"][row.k, row.lane].astype(np.float32).copy()
                expected[15:] = np.clip(expected[15:], trial.ref - .2, trial.ref + .2)
                expected = np.clip(expected, trial.limits[:, 0] + .025,
                                   trial.limits[:, 1] - .025)
                np.testing.assert_allclose(
                    expected, x["teacher_target"][row.k, row.lane], rtol=0, atol=1e-6)
                fobs, fy, finfo = data.fetch([0, 1], device="cpu")
                fy = _to_np(fy)
                self.assertEqual(fy.shape, (2, 29))
                self.assertEqual(_to_np(finfo["defaults"]).shape, (2, 29))
                self.assertEqual(_to_np(finfo["scales"]).shape, (2, 29))
                self.assertEqual(_to_np(finfo["limits"]).shape, (2, 29, 2))
                self.assertEqual(_to_np(finfo["stand"]).shape, (2, 29))
                self.assertEqual(_to_np(fobs["pointmap"]).shape, (2, 4, 4, 54, 96))
                self.assertEqual(_to_np(fobs["state"]).shape, (2, 10, 114))
                np.testing.assert_allclose(
                    _to_np(finfo["defaults"])[0], trial.defaults, rtol=0, atol=0)


class TerminationAndSourceTests(unittest.TestCase):
    def test_termination_hook_captures_pre_reset_and_patched_source_compiles(self):
        import study as r7study
        job = scene.select_job("p1_train_straight", "train", 0)
        opt = SimpleNamespace(
            name="p1_test", policy=bc_eval.STUDENT_POLICY, pose=False, tread=None,
            teacher_history=False, teacher_actor=None, hold=False, curvature=False,
            warm=True, warm_seed=83100101, shadow=None, trim=True, loop=True, capture=False,
            gain=.5, lateral_gain=.25, lateral_phase=None, cap=.28, seed=83100000,
            n=32, seconds=42., full_stick=True, swap_at=None, take_at=None, compile=False,
            student_checkpoint="x", tile_length=28.)
        orig = HERE.parent / "multiskill_20261206/scripts/eval_multiskill_dp.py"
        captured = {}
        real_compile = compile

        def spy(src, name, mode, *args, **kwargs):
            captured["src"] = src
            return real_compile(src, name, mode, *args, **kwargs)

        with patch.object(r7study.upstream.base_ev, "ORIG_EVAL", orig), \
                patch.object(r7study, "compile", spy, create=True):
            r7study.build(opt, collector.modify(job, None))
        src = captured["src"]
        snippet = ("        post['term'] = (npcopy(this.termination_manager.terminated).astype(bool)\n"
                   "                       if getattr(this, 'termination_manager', None) is not None\n"
                   "                       else np.zeros(len(this.reset_buf), dtype=bool))")
        self.assertIn("        post['bad'] = npcopy(this.reset_buf).astype(bool)\n"+snippet, src)
        manager = SimpleNamespace(terminated=np.array([True, False, True]))
        env = SimpleNamespace(reset_buf=np.array([True, False, False]),
                              termination_manager=manager)
        post = {}
        ns = {"np": np, "npcopy": lambda value: np.asarray(value).copy(),
              "this": env, "post": post}
        exec(textwrap.dedent(snippet), ns)
        np.testing.assert_array_equal(post["term"], [True, False, True])
        # Simulate env.step() calling termination_manager.reset() before returning.
        manager.terminated[:] = False
        post["bad"] = env.reset_buf.astype(bool)
        np.testing.assert_array_equal(manager.terminated, [False, False, False])
        recorded = {}

        class FakeSelf:
            def record(self, **entries):
                recorded.update(entries)

        Dagger = collector.trial_type(object, None, job, np.zeros((1, 3), np.float32), {}, False)
        Dagger.termination(FakeSelf(), post)
        np.testing.assert_array_equal(recorded["term"], [True, False, True])
        np.testing.assert_array_equal(recorded["reset"], [True, False, False])
        self.assertEqual(recorded["term"].dtype, np.bool_)
        self.assertEqual(recorded["reset"].dtype, np.bool_)


class IdentityAndPreflightTests(unittest.TestCase):
    def test_identity_fails_closed_on_hashes_and_paths(self):
        with tempfile.TemporaryDirectory() as temp:
            root, base, norm, parent, teacher = make_trial_tree(temp)
            with self.assertRaisesRegex(ValueError, "SHA-256 mismatch"):
                collector.identity(parent, norm, teacher)
            other_teacher = root / "multiskill_20261206" / "teachers" / "accepted" / "other.pt"
            other_teacher.write_bytes(b"other")
            with self.assertRaisesRegex(ValueError, "official teacher path"):
                collector.identity(parent, norm, other_teacher)
            wrong_norm = base / "data" / "other.json"
            wrong_norm.write_bytes(norm.read_bytes())
            with self.assertRaisesRegex(ValueError, "normalizer path"):
                collector.identity(parent, wrong_norm, teacher)
            link = base / "data" / "link.json"
            os.symlink(str(norm), str(link))
            with self.assertRaisesRegex(ValueError, "symlink or traversal"):
                collector.identity(parent, link, teacher)
            candidate = root / "p1_train" / "student_1000.pt"
            candidate.parent.mkdir(parents=True)
            candidate.write_bytes(b"candidate")
            with self.assertRaisesRegex(ValueError, "untrusted candidate"):
                collector.identity(candidate, norm, teacher, None)
            with self.assertRaisesRegex(ValueError, "untrusted candidate"):
                collector.identity(candidate, norm, teacher, collector.STUDENT_SHA)
            retired = root / "r7_review_20261225" / "student.pt"
            retired.parent.mkdir(parents=True)
            retired.write_bytes(b"old")
            with self.assertRaisesRegex(ValueError, "retired candidate path"):
                collector.identity(retired, norm, teacher, "a"*64)
            hidden = root / "eval" / "student.pt"
            hidden.parent.mkdir(parents=True)
            hidden.write_bytes(b"old")
            with self.assertRaisesRegex(ValueError, "retired candidate path"):
                collector.identity(hidden, norm, teacher, "a"*64)

    def test_identity_accepts_locked_candidate_and_rejects_retired_hash(self):
        with tempfile.TemporaryDirectory() as temp:
            root, base, norm, parent, teacher = make_trial_tree(temp)
            candidate = root / "p1_train" / "student_1000.pt"
            candidate.parent.mkdir(parents=True)
            candidate.write_bytes(b"candidate")
            cand_sha = "b"*64
            table = {str(parent): collector.STUDENT_SHA, str(norm): collector.NORMALIZER_SHA,
                     str(teacher): collector.TEACHER_SHA, str(candidate): cand_sha}
            with patch.object(bc_eval, "sha256_file", side_effect=lambda p: table[str(Path(p))]):
                ids = collector.identity(candidate, norm, teacher, cand_sha)
                self.assertEqual(ids["student_sha256"], cand_sha)
                self.assertEqual(ids["normalizer_sha256"], collector.NORMALIZER_SHA)
                self.assertEqual(ids["teacher_sha256"], collector.TEACHER_SHA)
                self.assertEqual(ids["student_checkpoint"], str(candidate.resolve()))
            table[str(candidate)] = bc_eval.RETIRED_S400_SHA256
            with patch.object(bc_eval, "sha256_file", side_effect=lambda p: table[str(Path(p))]):
                with self.assertRaisesRegex(ValueError, "retired|Retired|refus|old"):
                    collector.identity(candidate, norm, teacher, bc_eval.RETIRED_S400_SHA256)

    def test_identity_accepts_official_symlinked_teacher_and_rejects_escape(self):
        with tempfile.TemporaryDirectory() as temp:
            work = Path(temp).resolve() / "work"
            root, base, norm, parent, teacher = make_trial_tree(work)
            target = (root / "ref_runtime" / "rpl_training" / "data" / "models" /
                      "stairs_up" / "20261016_222329" / "model_74998.pt")
            target.parent.mkdir(parents=True)
            target.write_bytes(b"official-teacher")
            teacher.unlink()
            os.symlink(str(target), str(teacher))
            table = {str(parent): collector.STUDENT_SHA,
                     str(norm): collector.NORMALIZER_SHA,
                     str(target.resolve()): collector.TEACHER_SHA}
            with patch.object(bc_eval, "sha256_file",
                              side_effect=lambda p: table[str(Path(p).resolve())]):
                ids = collector.identity(parent, norm, teacher)
            self.assertEqual(ids["teacher_checkpoint"], str(teacher))
            self.assertEqual(ids["teacher_sha256"], collector.TEACHER_SHA)
            with patch.object(bc_eval, "sha256_file", side_effect=lambda p:
                              "0"*64 if Path(p).resolve() == target.resolve()
                              else table[str(Path(p).resolve())]):
                with self.assertRaisesRegex(ValueError, "SHA-256 mismatch"):
                    collector.identity(parent, norm, teacher)
            outside = Path(temp).resolve() / "outside_teacher.pt"
            outside.write_bytes(b"outside")
            teacher.unlink()
            os.symlink(str(outside), str(teacher))
            with self.assertRaisesRegex(ValueError, "outside work root"):
                collector.identity(parent, norm, teacher)
            traversal = teacher.parent / ".." / "accepted" / "stairs_down.pt"
            with self.assertRaisesRegex(ValueError, "teacher traversal"):
                collector.identity(parent, norm, traversal)

    def test_preflight_output_isolation_is_role_aware(self):
        train_job = scene.select_job("p1_train_straight", "train", 0)
        dev_job = scene.select_job("dev_straight", "dev")
        with patch.object(scene, "audit_profiles", lambda root: []):
            with tempfile.TemporaryDirectory() as temp:
                temp = Path(temp)
                norm = temp / "work" / "r8_20261225" / "retrain" / "data" / "normalizer.json"
                ids = dict(student_checkpoint="/x/y.pt", student_sha256=collector.STUDENT_SHA,
                           normalizer_path=str(norm), normalizer_sha256=collector.NORMALIZER_SHA,
                           teacher_checkpoint="/x/multiskill_20261206/teachers/accepted/stairs_down.pt",
                           teacher_sha256=collector.TEACHER_SHA)
                good = temp / "batches"
                with self.assertRaisesRegex(ValueError, "output isolation"):
                    collector.preflight(train_job, ids, temp, temp / "train")
                with self.assertRaisesRegex(ValueError, "output isolation"):
                    collector.preflight(train_job, ids, temp, temp / "dev")
                with self.assertRaisesRegex(ValueError, "output isolation"):
                    collector.preflight(train_job, ids, temp,
                                        norm.parent.parent / "x")
                req = collector.preflight(train_job, ids, temp, good)
                self.assertEqual(req.shape, (2100, 3))
                self.assertTrue(np.all(req[:30] == 0.))
                self.assertTrue(np.all(req[30:, 0] == np.float32(.55)))
                # Dev evaluation may live under a dev-named directory but not train/val/fixed.
                dev_ids = dict(ids, student_sha256="c"*64)
                self.assertEqual(collector.preflight(dev_job, dev_ids, temp,
                                                     temp / "dev").shape, (2100, 3))
                with self.assertRaisesRegex(ValueError, "output isolation"):
                    collector.preflight(dev_job, dev_ids, temp, temp / "train" / "x")
                with self.assertRaisesRegex(ValueError, "output isolation"):
                    collector.preflight(dev_job, dev_ids, temp, temp / "val" / "x")
                with self.assertRaisesRegex(ValueError, "collection parent"):
                    collector.preflight(train_job, dev_ids, temp, good)
                with self.assertRaisesRegex(ValueError, "unregistered job"):
                    collector.preflight(dict(train_job, seed=1), ids, temp, good)


def _straight_batch_and_rows(job, passes, survive=None):
    rows = []
    for i in range(job["n"]):
        ok = bool(passes[i])
        alive = bool(ok if survive is None else survive[i])
        rows.append(dict(
            seed=job["seed"], lane=i, level=job["levels"][i], passed=ok, survived=alive,
            exited=alive, terminated=not alive, not_entered=not alive, not_exited=not alive,
            insufficient_e20=False, observed_e20=True, survived_e20=alive,
            terminated_6_20=False, boundary_failed=False, whole_course_pass=ok,
            tail_course_pass=ok, course_pass=ok, edge_margin=0.5, fail_class=None,
            ticks=2100 if alive else 1500, k_fail=2100 if alive else 1500))
    batch = dict(**job, official_acceptance=False, rows=rows, runtime={}, audit={},
                 student_checkpoint="/x/retrain/formal_60k/student_step30000.pt",
                 student_sha256=collector.STUDENT_SHA,
                 normalizer_path="/x/retrain/data/normalizer.json",
                 normalizer_sha256=collector.NORMALIZER_SHA,
                 teacher_checkpoint="/x/multiskill_20261206/teachers/accepted/stairs_down.pt",
                 teacher_sha256=collector.TEACHER_SHA, policy_path="/x/ref_runtime/src/policy.py",
                 policy_sha256=collector.POLICY_SHA, step=30000,
                 grid_sha256="grid", mesh_sha256="mesh",
                 initial_sha256="initial-"+job["motion"], request_sha256="req-"+str(job["seed"]),
                 camera_noise=[[0.004, 0.008] for _ in range(job["n"])],
                 use_fusion=True, det_z0=True)
    return batch


def _turn_batch_and_rows(job, passes, survive=None):
    rows = []
    for i in range(job["n"]):
        ok = bool(passes[i])
        alive = bool(ok if survive is None else survive[i])
        n = 793 if alive else 461
        rows.append(dict(
            seed=job["seed"], lane=i, level=job["levels"][i], passed=ok, survived=alive,
            exited=alive, terminated=not alive, reached_460=alive, pre_cross=False,
            k100_dx=0.05, k130_drift=0.08, brake_slide=0.05, brake_yaw_deg=-2.0,
            yaw415_460_deg=3.0, yaw415_deg=1.0, yaw420_deg=0.2, yaw460_deg=4.0,
            k460_margin=1.2, k460_vx=0.55, axis_speed=0.40, required_axis_speed=0.35,
            axis_speed_gap=0.05, advance_460_534=0.30,
            stair_direction=dict(max_abs_y=0.1, max_abs_yaw_deg=5., first_limit=None),
            restart_direction=dict(max_abs_y=0.1, max_abs_yaw_deg=5., first_limit=None),
            ticks=n, k_fail=793 if alive else 461, term_reasons=[]))
    batch = dict(**job, official_acceptance=False, rows=rows, runtime={}, audit={},
                 student_checkpoint="/x/retrain/formal_60k/student_step30000.pt",
                 student_sha256=collector.STUDENT_SHA,
                 normalizer_path="/x/retrain/data/normalizer.json",
                 normalizer_sha256=collector.NORMALIZER_SHA,
                 teacher_checkpoint="/x/multiskill_20261206/teachers/accepted/stairs_down.pt",
                 teacher_sha256=collector.TEACHER_SHA, policy_path="/x/ref_runtime/src/policy.py",
                 policy_sha256=collector.POLICY_SHA, step=30000,
                 grid_sha256="grid", mesh_sha256="mesh",
                 initial_sha256="initial-"+job["motion"], request_sha256="req-"+str(job["seed"]),
                 camera_noise=[[0.004, 0.008] for _ in range(job["n"])],
                 use_fusion=True, det_z0=True)
    return batch


class DevEvalTests(unittest.TestCase):
    def _matrix(self, straight_passes, turn_passes, straight_survive=None, turn_survive=None):
        jobs = scene.jobs("dev")
        sb = _straight_batch_and_rows(jobs[0], straight_passes, straight_survive)
        batches = [sb]
        for idx in (1, 2):
            base = 8*(idx-1)
            batches.append(_turn_batch_and_rows(jobs[idx], turn_passes[base:base+8],
                                                None if turn_survive is None else turn_survive[base:base+8]))
        return batches

    def test_evaluate_batch_refuses_train_and_sets_official_false(self):
        train_job = scene.jobs("train")[0]
        with tempfile.TemporaryDirectory() as temp:
            with self.assertRaisesRegex(ValueError, "non-dev batch"):
                evaluator.evaluate_batch(train_job, {}, None, Path(temp))
            jobs = scene.jobs("dev")
            ids = dict(student_checkpoint="/x/retrain/formal_60k/student_step30000.pt",
                       student_sha256=collector.STUDENT_SHA,
                       normalizer_path="/x/retrain/data/normalizer.json",
                       normalizer_sha256=collector.NORMALIZER_SHA,
                       teacher_checkpoint="/x/multiskill_20261206/teachers/accepted/stairs_down.pt",
                       teacher_sha256=collector.TEACHER_SHA)
            r7 = bc_eval.locate_r7_dir()
            for job, motion in ((jobs[0], "straight"), (jobs[1], "turn")):
                fake_trial = type("Trial", (), {})()
                fake_trial.student = type("S", (), {"info": {"step": 30000}})()
                fake_trial.stream = type("Stream", (), {"settings": [[0.004, 0.008]]*job["n"]})()
                fake_trial.initial = np.zeros((job["n"], 13), np.float32)
                fake_trial.grid_sha = "grid"
                fake_trial.mesh_sha = "mesh"
                fake_trial.policy_path = "/x/ref_runtime/src/policy.py"
                x = dict(live=np.zeros((0, job["n"]), bool))
                req = np.zeros((30, 3), np.float32)
                target = "score_straight" if motion == "straight" else "score_turn"
                with patch.object(collector, "preflight", return_value=req) as pre, \
                        patch.object(collector, "run_study",
                                     return_value=(fake_trial, {}, {}, x)), \
                        patch.object(collector, "checked_ticks", return_value=([], {})), \
                        patch.object(collector, "camera_data", return_value=({}, None)), \
                        patch.object(evaluator, target, return_value=[dict(lane=0)]) as score:
                    batch = evaluator.evaluate_batch(job, ids, r7, Path(temp))
                pre.assert_called_once()
                score.assert_called_once()
                self.assertIs(batch["official_acceptance"], False)
                self.assertEqual(batch["split"], "dev")
                self.assertEqual(batch["rows"][0]["seed"], job["seed"])
                self.assertEqual(batch["student_sha256"], collector.STUDENT_SHA)
                self.assertFalse(batch["use_fusion"] is False)
                self.assertTrue(batch["det_z0"])

    def test_report_requires_official_false_and_emits_gate7b_metrics(self):
        straight_ok = [i < 29 for i in range(32)]
        turns = [i < 15 for i in range(16)]
        batches = self._matrix(straight_ok, turns,
                               straight_survive=[True]*32, turn_survive=[True]*16)
        report = evaluator.report(batches)
        self.assertIs(report["official_acceptance"], False)
        self.assertEqual(report["protocol"], "r8_p1_dev_7b")
        s, t = report["straight32"], report["turn16"]
        self.assertEqual(s["n"], 32)
        self.assertEqual(s["passed"], 29)
        self.assertEqual(s["survived"], 32)
        self.assertEqual(s["exited"], 32)
        self.assertEqual(s["L8"]["n"], 8)
        self.assertEqual(s["L8"]["passed"], 7)
        for key in ("not_entered", "not_exited", "insufficient_e20", "observed_e20",
                    "survived_e20", "terminated_6_20", "boundary_failed",
                    "whole_course_fails", "tail_course_fails", "course_fails", "terminated"):
            self.assertIn(key, s)
        self.assertEqual(t["n"], 16)
        self.assertEqual(t["passed"], 15)
        self.assertEqual(t["survived"], 16)
        self.assertEqual(t["reached_460"], 16)
        self.assertEqual(t["pre_cross"], 0)
        for key in ("max_abs_k100_dx", "max_abs_k130_drift", "max_abs_brake_slide",
                    "max_abs_brake_yaw_deg", "max_abs_yaw415_460_deg",
                    "axis_speed_min", "axis_speed_max", "required_axis_speed_min",
                    "axis_speed_gap_max", "advance_460_534_min", "yaw415_deg_max",
                    "yaw420_deg_max", "yaw460_deg_max",
                    "stair_direction_max_abs_y", "stair_direction_max_abs_yaw_deg",
                    "restart_direction_max_abs_y", "restart_direction_max_abs_yaw_deg",
                    "guard_pass"):
            self.assertIn(key, t)
        self.assertTrue(t["guard_pass"])

        bad = copy.deepcopy(batches)
        bad[0]["official_acceptance"] = True
        with self.assertRaisesRegex(ValueError, "dev protocol drift"):
            evaluator.report(bad)
        bad = copy.deepcopy(batches)
        bad[1]["official_acceptance"] = True
        with self.assertRaisesRegex(ValueError, "dev protocol drift"):
            evaluator.report(bad)
        bad = copy.deepcopy(batches)
        bad[1]["rows"][0]["level"] = 2
        with self.assertRaisesRegex(ValueError, "dev protocol drift"):
            evaluator.report(bad)
        with self.assertRaisesRegex(ValueError, "incomplete/mixed dev matrix"):
            evaluator.report(batches[:2])

    def test_compare_pairs_batches_and_qualifies_candidate(self):
        jobs = scene.jobs("dev")
        base_straight = [i < 29 for i in range(32)]
        base_turns = [i < 15 for i in range(16)]
        baseline = evaluator.report(self._matrix(base_straight, base_turns,
                                                 straight_survive=[True]*32, turn_survive=[True]*16))
        # Candidate gains one straight lane and one turn lane, never regresses.
        cand_straight = [i < 30 for i in range(32)]
        cand_turns = [i < 16 for i in range(16)]
        cand_batches = self._matrix(cand_straight, cand_turns,
                                    straight_survive=[True]*32, turn_survive=[True]*16)
        for b in cand_batches:
            b["student_checkpoint"] = "/x/p1_train/student_1000.pt"
            b["student_sha256"] = "d"*64
            b["step"] = 1000
        candidate = evaluator.report(cand_batches)
        result = evaluator.compare(candidate, baseline)
        self.assertTrue(result["gate_7b"])
        self.assertEqual(result["straight_delta"], 1)
        self.assertEqual(result["turn_delta"], 1)
        self.assertEqual(result["paired"][0]["seed"], jobs[0]["seed"])
        self.assertEqual(result["paired"][0]["both"], list(range(29)))
        self.assertEqual(result["paired"][0]["candidate_only"], [29])
        self.assertEqual(result["paired"][0]["baseline_only"], [])
        self.assertEqual(result["paired"][0]["neither"], [30, 31])
        self.assertEqual(result["rank_key"][0], 16)
        self.assertEqual(result["rank_key"][1], 30)
        self.assertEqual(result["rank_key"][2], 7)
        self.assertEqual(result["rank_key"][-1], -1000)
        # Baseline with official_acceptance=True or wrong SHA is refused.
        bad_base = copy.deepcopy(baseline)
        bad_base["official_acceptance"] = True
        with self.assertRaisesRegex(ValueError, "invalid dev baseline"):
            evaluator.compare(candidate, bad_base)
        bad_base = copy.deepcopy(baseline)
        bad_base["student_sha256"] = "d"*64
        with self.assertRaisesRegex(ValueError, "invalid dev baseline"):
            evaluator.compare(candidate, bad_base)
        # Paired env identity mismatch is refused.
        bad_cand = copy.deepcopy(candidate)
        bad_cand["batches"][0]["grid_sha256"] = "other"
        with self.assertRaisesRegex(ValueError, "unpaired dev grid_sha256"):
            evaluator.compare(bad_cand, baseline)

    def test_turn_metrics_use_initial_heading_and_max_windows(self):
        n = 500
        root = np.zeros((n, 13), np.float64)
        heading = 0.75
        root[:160, 3:7] = [0., 0., np.sin(heading/2), np.cos(heading/2)]
        root[160:, 3:7] = [0., 0., 0., 1.]
        # Forward drift along the initial heading peaks at k=60 then relaxes.
        steps = np.arange(n)
        forward = np.where(steps < 60, 0.004*steps, 0.24 - 0.002*(steps-60))
        forward = np.clip(forward, 0, None)
        root[:, 0] = forward*np.cos(heading)
        root[:, 1] = forward*np.sin(heading)
        # A lateral excursion at k=120 that returns by k=130.
        root[120, 1] += 0.5
        root[130, 1] -= 0.25
        post = root.copy()
        post[:, 0] += 0.02
        edge = np.array([2.0, 0.0])
        metrics = evaluator.turn_metrics(root, post, edge, last=1.5)
        self.assertTrue(metrics["reached_460"])
        self.assertFalse(metrics["pre_cross"])
        self.assertAlmostEqual(metrics["k100_dx"], 0.24, places=6)
        self.assertGreaterEqual(metrics["k130_drift"], 0.25)
        self.assertIsNotNone(metrics["stair_direction"])
        self.assertIsNotNone(metrics["restart_direction"])
        short = evaluator.turn_metrics(root[:120], post[:120], edge, last=1.5)
        self.assertFalse(short["reached_460"])
        self.assertIsNone(short["k130_drift"])
        self.assertIsNotNone(short["k100_dx"])


if __name__ == "__main__":
    unittest.main(verbosity=2)
