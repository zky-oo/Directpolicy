#!/usr/bin/env python3
"""CPU boundary, negative, stale-string, and training-lock unit tests for r6e_fix Phase 2."""
from __future__ import annotations

import copy
import json
from pathlib import Path
import subprocess
import sys

import numpy as np

ROOT = Path("/data/g1_stairs_work/r6_allterrain_20261219/r6e_fix")
SCRIPTS = ROOT / "scripts"
sys.path.insert(0, str(SCRIPTS))

import r6e_fix_deploy_candidate_sampler as cs
import r6e_fix_phase2_gpu_queue as p2q
import r6e_fix_sampler as fs
from train_r6e_fix_single_gpu import SKILL_WEIGHTS


def _make_base_cmp(full_vals: dict[str, tuple[int, int]], new_vals: dict[str, tuple[int, int]] | None = None,
                   *, capped: int = 8, glob: int = 10, gt12: int = 0, overall: str = "PASS") -> dict:
    if new_vals is None:
        new_vals = {"slopes": (17, 17), "low_platforms": (14, 14), "gap": (11, 11)}
    return {
        "status": "R6E_FIX_DEPLOY_CANDIDATE_COMPARISON_OK",
        "cand": {
            "full": {"cat_a_cat_b": {"cat_a": {k: {"available_unique": v[0], "plan_hit_unique": v[1]} for k, v in full_vals.items()}}},
            "new": {"cat_a_cat_b": {"cat_a": {k: {"available_unique": v[0], "plan_hit_unique": v[1]} for k, v in new_vals.items()}}},
        },
        "candidate_repeat_caps": {
            "max_repeat_capped_buckets": capped,
            "max_repeat_global": glob,
            "starts_with_global_repeats_gt_12": gt12,
        },
        "constraints": {
            "repeat_caps": {
                "capped_bucket_pass": 0 <= capped <= 8,
                "global_cap_pass": 0 <= glob <= 12 and gt12 == 0,
            }
        },
        "verdict": {"overall": overall},
        "deploy_acceptance_verdict": {"status": "DEPLOY_VY0_GATES_PASSED", "passed": True},
    }


def _make_deploy_gate_inputs():
    s400 = Path("/data/g1_stairs_work/r6_allterrain_20261219/r6d/train_p10_s400_v2/student_final.pt")
    s400_sha = "f01ec85b8a72c87e3f44cb671fab45231254a71e67b9d82c1bbcbb1c15e44546"
    pools = {
        "pool_stats": {
            "r6e_episodes_by_skill": {sk: 10 for sk in SKILL_WEIGHTS},
            "r6e_windows_by_skill": {sk: 100 for sk in SKILL_WEIGHTS},
            "r6e_strict_full4_unique_starts": {sk: 30 for sk in fs.RECOVERY_KEY_TERRAINS},
        }
    }
    audit = {
        "total_draws": 1000,
        "by_skill": {sk: int(round(w * 1000)) for sk, w in SKILL_WEIGHTS.items()},
        "r6e_by_skill": {sk: 50 for sk in SKILL_WEIGHTS},
        "skill_weights": dict(SKILL_WEIGHTS),
        "lat_axis_flat_prob": 0.0,
        "lat_axis_other_prob": 0.0,
        "turn_combo_pools": "deployment_vy0_pure_turn_and_fwd_yaw_full_window",
        "r6e_draw_frac": 0.25,
        "strict_bucket_non_strict_leaks": 0,
        "deploy_rec_leaks_non_strict": 0,
        "r6e_strict_full4_unique_starts_drawn": {sk: 25 for sk in fs.RECOVERY_KEY_TERRAINS},
        "r6e_strict_any_unique_starts_drawn": {sk: 100 for sk in fs.RECOVERY_KEY_TERRAINS},
        "r6e_strict_any_draws": {sk: 120 for sk in fs.RECOVERY_KEY_TERRAINS},
        "r6e_full4_by_cat": {"confirmed_strict_window": 100, "scheduled": 100, "confirmed_event_onset_only": 40, "unconfirmed_non_scheduled": 5},
        "pure_turn_draws": {"flat": 10},
        "fwd_lat_yaw_draws": {"flat": 10},
        "deploy_turn_draws": {"flat": 10},
        "max_repeat_capped_buckets": 8,
        "max_repeat_global": 10,
    }
    ctx = {
        "idx_vy0_main": np.ones(10, dtype=bool),
        "deploy_new_pools": {"gen": {"flat": np.array([0, 1])}},
        "turn_all_pools": {"pure": {"flat": np.array([2])}},
    }
    cand_full = {
        "cat_a_cat_b": {"cat_a": {sk: {"available_unique": 18, "plan_hit_unique": 18} for sk in SKILL_WEIGHTS}},
        "main_window_vy0": {"__global__": {"total": 1000, "vy0": 850}},
        "aux_window_vy0": {"__global__": {"total": 500, "vy0": 420}},
        "repeat_distribution": {"unique_with_repeats_gt_12": 0},
    }
    cand_new = {
        "cat_a_cat_b": {"cat_a": {"slopes": {"available_unique": 17, "plan_hit_unique": 17}, "low_platforms": {"available_unique": 14, "plan_hit_unique": 14}, "gap": {"available_unique": 11, "plan_hit_unique": 11}}}
    }
    return s400, s400_sha, pools, audit, ctx, cand_full, cand_new


def main() -> None:
    results: dict[str, bool] = {}

    def _check_part_c(name: str, cmp_d: dict, expect_ok: bool) -> None:
        v = p2q.evaluate_part_c_deploy_verification(
            cmp_d, cand_rc=0, c_rc=0, d_rc=0, parity={"status": "PLAN_4ARRAY_PARITY_OK"},
            orig_gate={"status": "R6E_FIX_GATES_PASSED", "passed": True},
            rec={"status": "PHASE2_REAL_R6DDATASET_RECOGNITION_OK"},
        )
        got = (v["status"] == "PHASE2_PART_C_VERIFICATION_OK")
        assert got is expect_ok, f"{name}: expected {expect_ok}, got {v['status']}"
        results[name] = True

    # Real v2 cand.full
    real_cmp = json.loads((ROOT / "cpu_audit/deploy_candidate_v2/candidate_vs_orig_comparison.json").read_text())
    _check_part_c("real_v2_cand_full_pass", real_cmp, True)
    # Boundary & negatives
    _check_part_c("boundary_15_15_pass", _make_base_cmp({"slopes": (15, 15), "low_platforms": (15, 15), "gap": (15, 15)}), True)
    _check_part_c("neg_pool_14_14_fail", _make_base_cmp({"slopes": (15, 15), "low_platforms": (14, 14), "gap": (15, 15)}), False)
    _check_part_c("neg_pool_14_15_fail", _make_base_cmp({"slopes": (15, 15), "low_platforms": (15, 15), "gap": (14, 15)}), False)
    _check_part_c("neg_hit_15_14_fail", _make_base_cmp({"slopes": (15, 15), "low_platforms": (15, 14), "gap": (15, 15)}), False)
    _check_part_c("neg_hit_18_14_fail", _make_base_cmp({"slopes": (18, 18), "low_platforms": (17, 17), "gap": (18, 14)}), False)
    _check_part_c("neg_repeat_capped_9_fail", _make_base_cmp({"slopes": (18, 18), "low_platforms": (17, 17), "gap": (18, 18)}, capped=9), False)
    _check_part_c("neg_repeat_global_13_fail", _make_base_cmp({"slopes": (18, 18), "low_platforms": (17, 17), "gap": (18, 18)}, glob=13), False)
    _check_part_c("neg_repeat_gt12_1_fail", _make_base_cmp({"slopes": (18, 18), "low_platforms": (17, 17), "gap": (18, 18)}, gt12=1), False)

    # Independent deploy gate tests
    s400, s400_sha, pools, audit, ctx, cand_full, cand_new = _make_deploy_gate_inputs()
    v_ok = cs.validate_deploy_vy0_acceptance_gates(
        init_from=s400, expected_init_sha256=s400_sha, allow_legacy_init=False,
        pools=pools, audit=audit, ctx=ctx, cand_full=cand_full, cand_new=cand_new,
        run_old_gate_diagnostic=False,
    )
    assert v_ok["passed"] is True and v_ok["status"] == "DEPLOY_VY0_GATES_PASSED", v_ok
    results["deploy_gate_synthetic_pass"] = True

    def _neg_dg(name: str, mutate) -> None:
        p2, a2, c2, cf2, cn2 = copy.deepcopy(pools), copy.deepcopy(audit), copy.deepcopy(ctx), copy.deepcopy(cand_full), copy.deepcopy(cand_new)
        mutate(p2, a2, c2, cf2, cn2)
        v = cs.validate_deploy_vy0_acceptance_gates(
            init_from=s400, expected_init_sha256=s400_sha, allow_legacy_init=False,
            pools=p2, audit=a2, ctx=c2, cand_full=cf2, cand_new=cn2,
            run_old_gate_diagnostic=False,
        )
        assert v["passed"] is False, f"{name}: unexpectedly passed"
        results[name] = True

    _neg_dg("neg_dg_implicit_lat_prob", lambda p, a, c, cf, cn: a.update(lat_axis_flat_prob=0.05))
    _neg_dg("neg_dg_non_vy0_in_deploy_pool", lambda p, a, c, cf, cn: c["idx_vy0_main"].__setitem__(0, False))
    _neg_dg("neg_dg_strict_leak", lambda p, a, c, cf, cn: a.update(strict_bucket_non_strict_leaks=1))
    _neg_dg("neg_dg_unconf_high", lambda p, a, c, cf, cn: a["r6e_full4_by_cat"].update(unconfirmed_non_scheduled=50))
    _neg_dg("neg_dg_terrain_zero", lambda p, a, c, cf, cn: a["r6e_by_skill"].update(gap=0))
    _neg_dg("neg_dg_cat_a_below_15", lambda p, a, c, cf, cn: cf["cat_a_cat_b"]["cat_a"].update(gap={"available_unique": 14, "plan_hit_unique": 14}))
    _neg_dg("neg_dg_skill_weight_drift", lambda p, a, c, cf, cn: a["skill_weights"].update(flat=0.30, slopes=0.02))

    # Stale string scan on v2 MD and JSON (word-boundary to avoid real counts like 3770;
    # R6E_FIX_TRAINING_BLOCKED allowed ONLY inside live old_gate_diagnostic for active +-vy clauses).
    import re
    stale_patterns = [r"\b4,618\b", r"\b4618\b", r"\b377\b", r"gap 13", r"13<15", r"rc=2", r"\b6,290\b", r"\b3,119\b"]
    md_txt = (ROOT / "cpu_audit/deploy_candidate_v2/CANDIDATE_VS_ORIG_REPORT.md").read_text()
    for pat in stale_patterns + [r"R6E_FIX_TRAINING_BLOCKED"]:
        assert not re.search(pat, md_txt), f"Stale pattern {pat!r} found in CANDIDATE_VS_ORIG_REPORT.md"
    json_obj = json.loads((ROOT / "cpu_audit/deploy_candidate_v2/candidate_vs_orig_comparison.json").read_text())
    json_no_diag = copy.deepcopy(json_obj)
    old_diag = json_no_diag.get("deploy_acceptance_verdict", {}).pop("old_gate_diagnostic", None)
    json_txt = json.dumps(json_no_diag)
    for pat in stale_patterns + [r"R6E_FIX_TRAINING_BLOCKED"]:
        assert not re.search(pat, json_txt), f"Stale pattern {pat!r} found in candidate_vs_orig_comparison.json (outside old_gate_diagnostic)"
    assert old_diag is not None and old_diag.get("blocking_reasons") == [
        "flat_lat_pos_drawn_uniq_low:67<150",
        "flat_lat_neg_drawn_uniq_low:82<150",
    ], f"Unexpected live old_gate_diagnostic blocking reasons: {old_diag}"
    results["stale_string_scan_clean"] = True

    # Fail-closed trainer lock negative (must fail before CUDA without --audit-plan-only or --allow-deploy-candidate-train)
    cmd = [
        "bash", "/data/g1_stairs_work/multiskill_20261206/scripts/run_3090_data.sh",
        "/data/g1_stairs_work/hsgym/bin/python3",
        str(SCRIPTS / "train_r6e_fix_single_gpu.py"),
        "--merged-index", str(ROOT / "dataset_index_v2/r6e_fix_merged_index.json"),
        "--init-from", str(s400),
        "--expected-init-sha256", s400_sha,
        "--output", str(ROOT / "cpu_audit/deploy_candidate_v2/_lock_neg_unused"),
        "--sampler-mode", "deploy_candidate",
    ]
    env = dict(__import__("os").environ)
    env["CUDA_VISIBLE_DEVICES"] = ""
    proc = subprocess.run(cmd, env=env, capture_output=True, text=True)
    assert proc.returncode != 0 and "DEPLOY_CANDIDATE_TRAINING_LOCKED" in (proc.stdout + proc.stderr), (
        f"Training lock failed: rc={proc.returncode}, stderr={proc.stderr[-300:]}"
    )
    assert not (ROOT / "cpu_audit/deploy_candidate_v2/_lock_neg_unused").exists()
    results["trainer_deploy_lock_negative"] = True

    report = {"status": "PHASE2_CPU_TESTS_PASSED", "tests_count": len(results), "tests": results}
    out_p = ROOT / "cpu_audit/deploy_candidate_v2/phase2_cpu_verification_tests.json"
    out_p.write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
