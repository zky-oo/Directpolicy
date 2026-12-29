#!/usr/bin/env python3
"""Lightweight tests for stage2_analyze R8-v3 filename and provenance support."""
from __future__ import annotations

import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path


HERE = Path(__file__).resolve().parent
SCRIPT = HERE / "stage2_analyze.py"
CKPT = "/models/directpolicy_r8_v3_frozen/student_final.pt"
NORM = "/models/directpolicy_r8_v3_frozen/normalizer.json"
CKPT_SHA = "a1b2c3d4" * 8


def _write(path, obj):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, indent=2) + "\n", encoding="utf-8")


def _make_new_layout(root):
    prov = dict(
        checkpoint=CKPT,
        normalizer=NORM,
        cfg_mode="off",
        cfg_scale=1.0,
    )
    w1 = {
        "schema": "rss2027_stage2_w1w2.v1",
        "arm_name": "live30_replan50",
        "frontend": "sparse",
        "cfg_mode": "off",
        "cfg_scale": 1.0,
        "ascent_080_passed": 1,
        "total_trials": 1,
        "ascent_080_rate": 1.0,
        "survived": 1,
        "first_tread_support": 1,
        "distinct_installed_geometries": 1,
        "audits": [{"unintended_revisions": 0, "plan_calls": 1}],
        "rows": [{"geom_id": "g0", "ascent_080": 1}],
        "ckpt": CKPT,
        "normalizer": NORM,
        "checkpoint_sha256": CKPT_SHA.upper(),
        "file_path": str(root / "w1w2" / "sparse_live30_replan50.json"),
    }
    _write(root / "w1w2" / "sparse_live30_replan50.json", w1)

    rows = []
    for disturbed in (False, True):
        for arm in ("OrigChunk", "NominalReplay", "Fresh50Hz"):
            rows.append({
                "phase": "approach",
                "branch_tick": 80,
                "geom_id": "g0",
                "arm": arm,
                "disturbed": disturbed,
                "alive_at_btick": True,
                "alive_at_h10": True,
                "alive_at_h30": True,
                "survived": True,
                "ascent_080": arm != "OrigChunk",
                "dz_m": 0.9,
                "clearance_err_m": 0.0,
                "first_corr_latency_ticks": 1 if (disturbed and arm == "Fresh50Hz") else -1,
            })
    w3 = dict(
        prov,
        schema="rss2027_stage2_w3w4.v3",
        frontend="sparse",
        phases=[{"name": "approach", "tick": 80}],
        horizon_disagreement={"approach": {"branch_tick": 80, "l2_by_h": [0.0]}},
        replay_audit=[],
        rows=rows,
        ckpt=CKPT,
        actual_ckpt_sha256=CKPT_SHA,
        file_path=str(root / "w3w4" / "sparse_w3w4_branch_v3.json"),
    )
    w3.pop("checkpoint", None)
    _write(root / "w3w4" / "sparse_w3w4_branch_v3.json", w3)

    def tracker_arm(name):
        return {
            "schema": "rss2027_stage2_w4w5_tracker.v1",
            "arm_name": name,
            "frontend": "sparse",
            "manifest_sha256": "m",
            "refresh_ticks": 1,
            "reference_commit_ticks": 10,
            "total_trials": 1,
            "ascent_080_passed": 1,
            "ascent_080_rate": 1.0,
            "survived": 1,
            "first_tread_support": 1,
            "generator_calls_per_s": 1.0,
            "tracker_calls_per_s": 1.0,
            "gen_ms_p50": 1.0,
            "tracker_ms_p50": 1.0,
            "total_ms_p50": 1.0,
            "total_ms_p95": 1.0,
            "deadline_miss_20ms_rate": 0.0,
            "intermediate_ticks_revised_fraction": 0.0,
            "rows": [{"geom_id": "g0", "ascent_080": 1}],
        }

    w4 = dict(
        prov,
        frontend="sparse",
        tracker_ckpt="tracker_sparse.pt",
        tracker_sha256="tsha",
        param_count=1,
        dev_r2_live_rate=1.0,
        dev_r2_vis200_rate=1.0,
        live30=tracker_arm("tracker50_live30"),
        vis200=tracker_arm("tracker50_vis200"),
        identity={"runtime": {"actual_ckpt_sha256": CKPT_SHA}},
        file_path=str(root / "w4w5" / "sparse_eval_heldout.json"),
    )
    _write(root / "w4w5" / "sparse_eval_heldout.json", w4)
    batch = dict(
        prov,
        schema="rss2027_stage2_batch1_timing.v1",
        sparse_cfg_off={"frontend": "sparse"},
        ckpt=CKPT,
        checkpoint_sha256=CKPT_SHA,
        file_path=str(root / "w4w5" / "batch1_timing_r8v3.json"),
    )
    batch.pop("checkpoint", None)
    _write(root / "w4w5" / "batch1_timing_r8v3.json", batch)

    w7 = dict(
        prov,
        schema="rss2027_stage2_w7_endpoint_replay.v1",
        simulation_replay=True,
        physical_actuated_latency_verified=False,
        compute_deadline_miss_20ms_rate=0.0,
        delay_ladder=[{"label": "act_20ms", "rows": [{"x": 1}]}],
        ckpt=CKPT,
        identity={
            "checkpoint_sha256": CKPT_SHA,
            "normalizer": {"checkpoint_sha256": "normalizer-decoy"},
        },
        file_path=str(root / "w7" / "w7_r8v3_delay_curve.json"),
    )
    w7.pop("checkpoint", None)
    _write(root / "w7" / "w7_r8v3_delay_curve.json", w7)


class Stage2AnalyzeR8v3Test(unittest.TestCase):
    def _run(self, root, *extra):
        out = root / "summary.json"
        cmd = [
            sys.executable, str(SCRIPT),
            "--results-dir", str(root),
            "--output-json", str(out),
        ] + list(extra)
        proc = subprocess.run(cmd, capture_output=True, text=True, check=False)
        self.assertEqual(proc.returncode, 0, proc.stderr)
        return json.loads(out.read_text(encoding="utf-8"))

    def test_new_filenames_and_clean_provenance(self):
        with tempfile.TemporaryDirectory(prefix="rss_stage2_r8v3_") as td:
            root = Path(td)
            _make_new_layout(root)
            summary = self._run(
                root, "--expect-cfg-mode", "off",
                "--expect-ckpt-substr", "directpolicy_r8_v3_frozen",
            )
            self.assertIn("sparse", summary["w3w4"])
            self.assertIn("sparse", summary["w4w5"])
            self.assertIn("batch1_timing", summary["w4w5"])
            self.assertEqual(summary["w7"]["ladder"][0]["label"], "act_20ms")
            audit = summary["provenance_audit"]
            self.assertTrue(audit["all_clean"])
            self.assertEqual(audit["violations"], [])
            self.assertEqual(len(audit["files"]), 5)
            by_file = {Path(e["source_file"]).name: e for e in audit["files"]}
            self.assertIn("sparse_w3w4_branch_v3.json", by_file)
            self.assertIn("sparse_eval_heldout.json", by_file)
            self.assertIn("batch1_timing_r8v3.json", by_file)
            self.assertIn("w7_r8v3_delay_curve.json", by_file)
            for name in (
                "sparse_w3w4_branch_v3.json", "sparse_eval_heldout.json",
                "batch1_timing_r8v3.json", "w7_r8v3_delay_curve.json",
                "sparse_live30_replan50.json",
            ):
                e = by_file[name]
                self.assertEqual(e["cfg_mode"], "off")
                self.assertEqual(e["cfg_scale"], 1.0)
                self.assertEqual(e["normalizer"], NORM)
                self.assertEqual(e["file_path"], e["recorded_file_path"])
                self.assertTrue(e["ckpt"] == CKPT or e["checkpoint"] == CKPT)
                self.assertEqual(str(e["checkpoint_sha256"]).lower(), CKPT_SHA)

    def test_provenance_violations_detected(self):
        with tempfile.TemporaryDirectory(prefix="rss_stage2_r8v3_bad_") as td:
            root = Path(td)
            _make_new_layout(root)
            w3_path = root / "w3w4" / "sparse_w3w4_branch_v3.json"
            w3 = json.loads(w3_path.read_text(encoding="utf-8"))
            w3["cfg_mode"] = "cfg_step2"
            _write(w3_path, w3)
            w7_path = root / "w7" / "w7_r8v3_delay_curve.json"
            w7 = json.loads(w7_path.read_text(encoding="utf-8"))
            w7["ckpt"] = "/models/old_student_final.pt"
            _write(w7_path, w7)
            summary = self._run(
                root, "--expect-cfg-mode", "off",
                "--expect-ckpt-substr", "directpolicy_r8_v3_frozen",
            )
            audit = summary["provenance_audit"]
            self.assertFalse(audit["all_clean"])
            checks = {(Path(v["file"]).name, v["check"]) for v in audit["violations"]}
            self.assertIn(("sparse_w3w4_branch_v3.json", "cfg_mode"), checks)
            self.assertIn(("w7_r8v3_delay_curve.json", "ckpt_substr"), checks)

    def test_ckpt_sha256_case_insensitive_and_violations(self):
        with tempfile.TemporaryDirectory(prefix="rss_stage2_r8v3_sha_") as td:
            root = Path(td)
            _make_new_layout(root)
            summary = self._run(root, "--expect-ckpt-sha256", CKPT_SHA.upper())
            audit = summary["provenance_audit"]
            self.assertTrue(audit["all_clean"], audit["violations"])
            by_file = {Path(e["source_file"]).name: e for e in audit["files"]}
            self.assertEqual(
                by_file["sparse_w3w4_branch_v3.json"]["field_instances"]["checkpoint_sha256"][0]["path"],
                "actual_ckpt_sha256",
            )
            self.assertEqual(
                by_file["sparse_eval_heldout.json"]["field_instances"]["checkpoint_sha256"][0]["path"],
                "identity.runtime.actual_ckpt_sha256",
            )
            self.assertEqual(
                by_file["w7_r8v3_delay_curve.json"]["field_instances"]["checkpoint_sha256"][0]["path"],
                "identity.checkpoint_sha256",
            )

            # Missing SHA in one file and mismatched SHA in another are violations.
            batch_path = root / "w4w5" / "batch1_timing_r8v3.json"
            batch = json.loads(batch_path.read_text(encoding="utf-8"))
            batch.pop("checkpoint_sha256", None)
            _write(batch_path, batch)
            w7_path = root / "w7" / "w7_r8v3_delay_curve.json"
            w7 = json.loads(w7_path.read_text(encoding="utf-8"))
            w7["identity"]["checkpoint_sha256"] = "0" * 64
            _write(w7_path, w7)
            summary = self._run(root, "--expect-ckpt-sha256", CKPT_SHA)
            audit = summary["provenance_audit"]
            self.assertFalse(audit["all_clean"])
            checks = {(Path(v["file"]).name, v["check"]) for v in audit["violations"]}
            self.assertIn(("batch1_timing_r8v3.json", "ckpt_sha256"), checks)
            self.assertIn(("w7_r8v3_delay_curve.json", "ckpt_sha256"), checks)


if __name__ == "__main__":
    unittest.main(verbosity=2)
