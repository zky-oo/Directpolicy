import json
import tempfile
import unittest
from pathlib import Path

import numpy as np

import bc_eval


class TestBCEval(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name)
        self.student = self.root / "student.pt"
        self.student.write_bytes(b"r8-fresh-bc-student")
        self.normalizer = self.root / "normalizer.json"
        self.fields = {
            "state": {"mean": [0.0], "std": [1.0]},
            "action": {"mean": [0.0], "std": [1.0]},
            "command": {"mean": [0.0, 0.0, 0.0], "std": [1.0, 1.0, 1.0]},
            "future_state": {"mean": [0.0], "std": [1.0]},
        }
        self.normalizer.write_text(json.dumps({"fields": self.fields}))
        self.sha = bc_eval.sha256_file(self.student)
        self.nsha = bc_eval.sha256_file(self.normalizer)
        self.fsha = bc_eval.sha256_json(self.fields)
        self.cfg = dict(full_stick=True, n=8, warm=False, policy=bc_eval.STUDENT_POLICY,
                        loop=True, take_at=None, swap_at=None)
        self.result = dict(actual_ckpt_sha256=self.sha, actor_sha256=self.sha,
                           actor_checkpoint=str(self.student), policy=bc_eval.STUDENT_POLICY,
                           cfg_mode="off", cfg_scale=1.0, delay_ms=30)
        self.meta = dict(checkpoint_sha256=self.sha, normalizer_sha256=self.nsha,
                         stats=self.fields, command_cfg_mode="off", command_cfg_scale=1.0)

    def tearDown(self):
        self.tmp.cleanup()

    def test_identity_accepts_only_matching_student_and_normalizer(self):
        got = bc_eval.validate_identity(
            self.student, self.normalizer, self.result, self.cfg, self.meta, "turn", 8)
        self.assertEqual(got["student"]["sha256"], self.sha)
        self.assertEqual(got["normalizer"]["sha256"], self.nsha)
        self.assertTrue(got["matches_student"] and got["matches_normalizer"])
        self.assertFalse(got["runtime"]["teacher_authority"])

    def test_retired_s400_hash_is_rejected(self):
        for sha in bc_eval.RETIRED_LEGACY_SHA256:
            with self.assertRaises(ValueError):
                bc_eval.check_not_retired(sha)
        self.assertIn(bc_eval.RETIRED_S400_SHA256, bc_eval.RETIRED_LEGACY_SHA256)

    def test_identity_rejects_wrong_loaded_model_normalizer_and_cfg(self):
        bad = dict(self.result, actual_ckpt_sha256="0" * 64)
        with self.assertRaises(ValueError):
            bc_eval.validate_identity(self.student, self.normalizer, bad, self.cfg, self.meta, "turn", 8)
        bad = dict(self.result, policy="teacher")
        with self.assertRaises(ValueError):
            bc_eval.validate_identity(self.student, self.normalizer, bad, self.cfg, self.meta, "turn", 8)
        bad = dict(self.result, cfg_mode="cfg_step2", cfg_scale=1.25)
        with self.assertRaises(ValueError):
            bc_eval.validate_identity(self.student, self.normalizer, bad, self.cfg, self.meta, "turn", 8)
        bad = dict(self.result, delay_ms=20)
        with self.assertRaises(ValueError):
            bc_eval.validate_identity(self.student, self.normalizer, bad, self.cfg, self.meta, "turn", 8)
        badmeta = dict(self.meta, normalizer_sha256="1" * 64)
        with self.assertRaises(ValueError):
            bc_eval.validate_identity(self.student, self.normalizer, self.result, self.cfg, badmeta, "turn", 8)
        badmeta = dict(self.meta, command_cfg_mode="cfg_step2", command_cfg_scale=1.25)
        with self.assertRaises(ValueError):
            bc_eval.validate_identity(self.student, self.normalizer, self.result, self.cfg, badmeta, "turn", 8)
        with self.assertRaises(ValueError):
            bc_eval.validate_identity(self.student, self.normalizer, self.result, self.cfg, [], "turn", 8)
        badcfg = dict(self.cfg, take_at=10)
        with self.assertRaises(ValueError):
            bc_eval.validate_identity(self.student, self.normalizer, self.result, badcfg, self.meta, "turn", 8)
        badcfg = dict(self.cfg, student_checkpoint=str(self.root / "other.pt"))
        with self.assertRaises(ValueError):
            bc_eval.validate_identity(self.student, self.normalizer, self.result, badcfg, self.meta, "turn", 8)

    def test_real_r6e_source_compiles_for_turn_and_straight(self):
        import importlib.util
        import sys
        import types
        repo = bc_eval.R8_DIR.parent
        needed = [
            repo / "r6_allterrain_20261219/r6d/scripts/eval_r6d_onboard.py",
            repo / "r6_allterrain_20261219/r6e/scripts/eval_r6e_diag.py",
            repo / "multiskill_20261206/scripts/eval_multiskill_dp.py",
            repo / "r7_review_20261225/study.py",
        ]
        if not all(p.is_file() for p in needed):
            self.skipTest("local R6/R7 source tree not available")
        old_path = list(sys.path)
        old_modules = {k: sys.modules.get(k) for k in ("scene", "recorder", "study", "route", "eval_r6e_diag")}
        try:
            for sub in ("r6_allterrain_20261219/r6d/scripts",
                        "r6_allterrain_20261219/r6e/scripts",
                        "multiskill_20261206/scripts", "r7_review_20261225"):
                sys.path.insert(0, str(repo / sub))
            import eval_r6e_diag as upstream
            upstream.base_ev.ORIG_EVAL = repo / "multiskill_20261206/scripts/eval_multiskill_dp.py"
            scene = types.ModuleType("scene")
            scene.install = lambda: None
            recorder = types.ModuleType("recorder")
            recorder.Bank = object
            recorder.hashes = lambda *a, **k: None
            sys.modules["scene"] = scene
            sys.modules["recorder"] = recorder
            study = __import__("study")
            route = __import__("route")
            original = study.upstream.build_diag_patched_source
            study.upstream.build_diag_patched_source = (
                lambda: bc_eval.patch_student_source(original(), self.normalizer))
            turn_code = study.build(bc_eval.turn_options("compile_turn", 8, self.student), route.modify)
            straight_code = study.build(bc_eval.straight_options("compile_straight", 8, self.student), None)
            fault_code = study.build(bc_eval.fault_options("compile_fault", 64, self.student), None)
            self.assertEqual(turn_code.co_filename, "<r7-intervention>")
            self.assertEqual(straight_code.co_filename, "<r7-intervention>")
            self.assertEqual(fault_code.co_filename, "<r7-intervention>")
        finally:
            sys.path[:] = old_path
            for k, v in old_modules.items():
                if v is None:
                    sys.modules.pop(k, None)
                else:
                    sys.modules[k] = v

    def test_request_prefix_checks_short_early_run(self):
        ref = np.zeros((793, 3), dtype=np.float32)
        ref[200:280, 2] = .28
        x = {
            "scheduled": ref[:100, None, :].repeat(2, axis=1).copy(),
            "live": np.ones((100, 2), dtype=bool),
        }
        for k in ("req", "cmd", "student_cmd"):
            x[k] = x["scheduled"].copy()
        self.assertEqual(bc_eval._check_request_prefix(x, 460, ref), 0)
        x["scheduled"][5, 0, 0] = .55
        with self.assertRaises(AssertionError):
            bc_eval._check_request_prefix(x, 460, ref)

    def test_patch_student_source_passes_path_normalizer_and_records_identity(self):
        src = """    student = PointMapStudentAdapter(
        args.checkpoint,
        online,
        count=n,
        device='cuda:0',
        cfg_mode=args.cfg_mode,
        cfg_scale=(1.0 if args.cfg_mode == 'off' else args.cfg_scale),
        det_z0=True,
        default_upper_reference=ref_upper,
        use_fusion=(not args.no_fuse),
        seed=args.seed + 11,
    )
"""
        out = bc_eval.patch_student_source(src, self.normalizer)
        self.assertIn("normalizer=Path(%r)" % str(self.normalizer.resolve()), out)
        self.assertNotIn('normalizer="', out)
        self.assertIn("adapter_identity.json", out)
        self.assertIn("command_cfg_scale=student.info.get('command_cfg_scale')", out)
        with self.assertRaises(ValueError):
            bc_eval.patch_student_source("no adapter block", self.normalizer)

    def test_scenario_boundaries(self):
        self.assertTrue(bc_eval.validate_scenario("turn", 8)["official_acceptance"])
        self.assertTrue(bc_eval.validate_scenario("straight", 64)["official_acceptance"])
        for n in (8, 16):
            v = bc_eval.validate_scenario("straight", n)
            self.assertTrue(v["development_probe"])
            self.assertFalse(v["official_acceptance"])
        with self.assertRaises(ValueError):
            bc_eval.validate_scenario("turn", 16)
        with self.assertRaises(ValueError):
            bc_eval.validate_scenario("straight", 32)
        self.assertTrue(bc_eval.validate_scenario("fault", 64)["official_acceptance"])
        with self.assertRaises(ValueError):
            bc_eval.validate_scenario("fault", 8)

    def test_fault_log_checks_ready_history_and_stop_replay(self):
        n, t = 64, 100
        x = {
            "live": np.ones((t, n), dtype=bool),
            "ready": np.ones((t, n), dtype=bool),
            "scheduled": np.zeros((t, n, 3), np.float32),
            "req": np.zeros((t, n, 3), np.float32),
        }
        x["scheduled"][:, :, 0] = .55
        x["req"][:, :, 0] = .55
        audit = dict(prime_history_max_error=0., prime_ready=False,
                     history_errors=0, histories=t * n,
                     prime_commands=np.full((n, 9, 3), [.55, 0., 0.]).tolist(),
                     prime_stop_frames=0)
        self.assertEqual(bc_eval._check_fault_log(x, audit, n), t * n)
        for bad in (dict(audit, prime_history_max_error=1e-3),
                    dict(audit, prime_ready=True),
                    dict(audit, history_errors=1),
                    dict(audit, histories=t * n - 1),
                    dict(audit, prime_stop_frames=1)):
            with self.assertRaises(ValueError):
                bc_eval._check_fault_log(x, bad, n)
        badx = dict(x, ready=np.zeros((t, n), bool))
        with self.assertRaises(ValueError):
            bc_eval._check_fault_log(badx, audit, n)
        badx = dict(x, teacher_cmd=x["req"].copy())
        with self.assertRaises(ValueError):
            bc_eval._check_fault_log(badx, audit, n)

    def test_fault_score_keeps_short_early_rows_in_denominator(self):
        n, t = 64, 10
        run = self.root / "fault_run"
        run.mkdir()
        root = np.zeros((t, n, 13), np.float32)
        root[..., 3] = 1.0
        root[..., 0] = np.arange(t)[:, None] * .01
        post = root.copy()
        feet = np.zeros((t, n, 2, 3), np.float32)
        feet[..., 1, 0] = .3
        ticks = dict(
            live=np.ones((t, n), bool), ready=np.ones((t, n), bool),
            root=root, post=post, feet=feet, force=np.zeros((t, n, 2, 2), np.float32),
            height=np.ones((t, n), np.float32),
            scheduled=np.broadcast_to([.55, 0., 0.], (t, n, 3)).astype(np.float32),
            cmd=np.broadcast_to([.55, 0., 0.], (t, n, 3)).astype(np.float32))
        ticks["req"] = ticks["scheduled"].copy()
        ticks["student_cmd"] = ticks["cmd"].copy()
        np.savez_compressed(run / "ticks.npz", **ticks)
        np.savez_compressed(run / "placement.npz", source=np.arange(n) % 8,
                            time=np.zeros(n), right_support=np.zeros(n, bool),
                            clearance=np.zeros((n, 4)))
        cfg = dict(full_stick=True, n=n, warm=False, policy=bc_eval.STUDENT_POLICY, loop=True,
                   pose=True, seconds=3.0, seed=72514000, gain=.5, cap=.28,
                   lateral_gain=0., teacher_history=False, teacher_actor=None)
        (run / "config.json").write_text(json.dumps(cfg))
        (run / "result.json").write_text(json.dumps(dict(
            rows=[dict(level=6, survived=False, passed=False, term_reasons=["early"])
                  for _ in range(n)])))
        prime = np.broadcast_to([.55, 0., 0.], (n, 9, 3)).astype(np.float32)
        (run / "command_audit.json").write_text(json.dumps(dict(
            prime_history_max_error=0., prime_ready=False, history_errors=0,
            histories=t * n, prime_commands=prime.tolist(), prime_stop_frames=0)))
        cfg, result, summary, audit = bc_eval.score_fault(run, bc_eval.R8_DIR.parent / "r7_review_20261225", n)
        self.assertEqual(summary["all"]["n"], n)
        self.assertEqual(summary["all"]["observed"], 0)
        self.assertEqual(summary["all"]["recovered"], 0)
        self.assertTrue((run / "recovery.json").is_file())

    def test_fault_identity_and_report_use_recovered_not_survival(self):
        cfg = dict(full_stick=True, n=64, warm=False, policy=bc_eval.STUDENT_POLICY, loop=True,
                   take_at=None, swap_at=None, pose=True, seconds=3.0, seed=72514000,
                   gain=.5, cap=.28, lateral_gain=0., teacher_history=False, teacher_actor=None,
                   student_checkpoint=str(self.student))
        result = dict(self.result, actor_checkpoint=str(self.student))
        identity = bc_eval.validate_identity(
            self.student, self.normalizer, result, cfg, self.meta, "fault", 64)
        for key, bad in (("pose", False), ("seconds", 2.0), ("seed", 72514001),
                         ("gain", .4), ("cap", .2), ("lateral_gain", .25),
                         ("teacher_history", True), ("teacher_actor", "off")):
            with self.assertRaises(ValueError):
                bc_eval.validate_identity(self.student, self.normalizer, result,
                                          dict(cfg, **{key: bad}), self.meta, "fault", 64)
        def summary(rec, surv, cont):
            rows = [dict(scene=i + 1, pose=1722 + i % 8, level=6, observed=rec >= 0,
                         survived=surv >= i, recovered=i < rec, continued=i < cont)
                    for i in range(64)]
            return dict(all=dict(n=64, observed=64, survived=surv, recovered=rec, continued=cont),
                        full_window=dict(n=64), right_fit=dict(n=48), right_loaded=dict(n=60),
                        by_pose={"1722": dict(n=8)}, rows=rows, student_cmd_error=0.0)
        report = bc_eval.build_fault_report(identity, summary(58, 64, 30), 64, {})
        self.assertTrue(report["above_90"])
        self.assertEqual(report["recovered"], 58)
        self.assertEqual(report["continued"], 30)
        self.assertEqual(report["acceptance_metric"], "recovered")
        self.assertFalse(bc_eval.build_fault_report(
            identity, summary(57, 64, 64), 64, {})["above_90"])
        self.assertTrue(bc_eval.build_fault_report(
            identity, summary(58, 40, 10), 64, {})["above_90"])

    def test_cli_contract(self):
        a = bc_eval.parse_args(["--student", "s", "--normalizer", "n", "--out", "o",
                                "--scenario", "turn", "--n", "8"])
        self.assertEqual((a.student, a.normalizer, a.out, a.scenario, a.n), ("s", "n", "o", "turn", 8))
        with self.assertRaises(SystemExit):
            bc_eval.parse_args(["--student", "s", "--normalizer", "n", "--out", "o",
                                "--scenario", "bad"])
        f = bc_eval.parse_args(["--student", "s", "--normalizer", "n", "--out", "o",
                                "--scenario", "fault"])
        self.assertEqual((f.scenario, f.n), ("fault", 64))

    def test_r7_import_path_is_restored(self):
        import sys
        before = list(sys.path)
        with bc_eval._r7_imports(self.root):
            self.assertEqual(sys.path[0], str(self.root))
        self.assertEqual(sys.path, before)

    def test_normalizer_requires_runtime_sections(self):
        bad = self.root / "bad_norm.json"
        bad.write_text(json.dumps({"fields": {"state": {"mean": [0.0], "std": [1.0]}}}))
        with self.assertRaises(ValueError):
            bc_eval.normalizer_fields(bad)

    def test_report_identity_and_strict_rate(self):
        identity = bc_eval.validate_identity(
            self.student, self.normalizer, self.result, self.cfg, self.meta, "turn", 8)

        def rows(passed):
            return [dict(scene=i + 1, level=2 + 2 * (i % 4), passed=i < passed, survived=True,
                         exited=True, original_pass=i < passed, axis_speed=.5, edge_margin=5.)
                    for i in range(64)]

        report = bc_eval.build_report(identity, "straight", 64, rows(58), {}, 30, False, True)
        self.assertEqual(report["actor"], self.sha)
        self.assertEqual(report["student_sha256"], self.sha)
        self.assertEqual(report["normalizer_sha256"], self.nsha)
        self.assertTrue(report["model_identity_matches"])
        self.assertTrue(report["above_90"])          # 58/64 = 90.625% > 90%
        report57 = bc_eval.build_report(identity, "straight", 64, rows(57), {}, 30, False, True)
        self.assertFalse(report57["above_90"])        # 57/64 = 89.0625%
        self.assertNotEqual(report["actor"], bc_eval.RETIRED_S400_SHA256)

    def test_early_straight_rows_keep_denominator(self):
        identity = bc_eval.validate_identity(
            self.student, self.normalizer, self.result, dict(self.cfg, warm=True),
            self.meta, "straight", 8)
        result = {"rows": [dict(level=2 + 2 * (i % 4), survived=False, passed=False)
                           for i in range(8)]}
        x = {"live": np.zeros((100, 8), dtype=bool)}
        rows = bc_eval._early_straight_rows(result, [2 + 2 * (i % 4) for i in range(8)], x)
        report = bc_eval.build_report(identity, "straight", 8, rows, {}, 30, True, False)
        self.assertEqual(report["counts"]["n"], 8)
        self.assertEqual(report["counts"]["passed"], 0)
        self.assertTrue(report["development_probe"])
        self.assertFalse(report["official_acceptance"])

    def test_early_turn_row_is_counted_as_failure(self):
        identity = bc_eval.validate_identity(
            self.student, self.normalizer, self.result, self.cfg, self.meta, "turn", 8)
        rows = [dict(scene=i + 1, level=6, passed=False, survived=False, exited=False,
                     original_pass=False, edge_margin=None) for i in range(8)]
        report = bc_eval.build_report(identity, "turn", 8, rows, {}, 460, False, True)
        self.assertEqual(report["counts"]["n"], 8)
        self.assertEqual(report["counts"]["passed"], 0)
        self.assertFalse(report["above_90"])
        self.assertIsNone(report["min_edge_margin"])


if __name__ == "__main__":
    unittest.main()
