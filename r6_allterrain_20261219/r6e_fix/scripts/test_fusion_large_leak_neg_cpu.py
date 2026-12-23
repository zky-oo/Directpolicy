#!/usr/bin/env python3
"""Standalone CPU negative tests for strict terrain_seed leak enforcement."""
from __future__ import annotations

import copy
import hashlib
import json
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile

ROOT = Path("/data/g1_stairs_work/r6_allterrain_20261219/r6e_fix")
SCRIPTS = ROOT / "scripts"
for _p in (str(SCRIPTS),):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import train_r6e_fix_single_gpu as trainer

RUN_SH = "/data/g1_stairs_work/multiskill_20261206/scripts/run_3090_data.sh"
PYBIN = "/data/g1_stairs_work/hsgym/bin/python3"
BASE_IDX = ROOT / "dataset_index_v2/r6e_fix_merged_index.json"
S400_CKPT = Path("/data/g1_stairs_work/r6_allterrain_20261219/r6d/train_p10_s400_v2/student_final.pt")
S400_SHA = "f01ec85b8a72c87e3f44cb671fab45231254a71e67b9d82c1bbcbb1c15e44546"
R5_REF = Path("/data/g1_stairs_work/multiskill_20261206/dp_final_r5_distill/student_final.pt")
FORB_SPEC = "61221101..61221107,61222101..61222107,61223101..61223107,61224101..61224107,61225101..61225107"
FORB_SET = trainer.parse_seed_spec(FORB_SPEC)
OUT_JSON = ROOT / "cpu_audit/fusion_plus1600_v3/terrain_seed_negative_tests.json"


def _expect_raises(fn, label: str) -> dict:
    try:
        fn()
    except AssertionError as exc:
        return {"name": label, "passed": True, "error": str(exc)}
    except Exception as exc:
        return {"name": label, "passed": False, "error": f"Unexpected {type(exc).__name__}: {exc}"}
    return {"name": label, "passed": False, "error": "Did not raise AssertionError"}


def _run_cli_neg(tmp_idx: Path, out_dir: Path, label: str) -> dict:
    cmd = [
        "bash", RUN_SH, PYBIN, str(SCRIPTS / "train_r6e_fix_single_gpu.py"),
        "--audit-plan-only",
        "--merged-index", str(tmp_idx),
        "--init-from", str(S400_CKPT),
        "--expected-init-sha256", S400_SHA,
        "--r5-ref", str(R5_REF),
        "--output", str(out_dir),
        "--steps", "1600",
        "--batch-size", "64",
        "--grad-accum", "2",
        "--seed", "20261223",
        "--sampler-mode", "deploy_candidate",
        "--allow-deploy-candidate-train",
        "--adj-fusion-mode", "deploy_recursive",
        "--forbidden-eval-seeds", FORB_SPEC,
    ]
    res = subprocess.run(cmd, capture_output=True, text=True, timeout=180)
    combined = (res.stdout + "\n" + res.stderr).strip()
    passed = (res.returncode != 0) and ("terrain_seed" in combined or "Forbidden eval seed" in combined)
    return {
        "name": label,
        "passed": bool(passed),
        "returncode": int(res.returncode),
        "stderr_tail": combined[-600:],
    }


def main() -> None:
    idx = json.loads(BASE_IDX.read_text())
    sample_key = sorted(idx.keys())[0]
    sample_row = copy.deepcopy(idx[sample_key])

    tests = []
    # Positive check on clean 4803 index
    trainer.validate_index_exclusions(
        idx,
        probe_h5=trainer.DEFAULT_PROBE_H5,
        expected_split="train",
        forbidden_eval_seeds=FORB_SET,
        merged_index_path=BASE_IDX,
    )
    tests.append({"name": "clean_4803_index_passes", "passed": True, "count": len(idx)})

    # 1. Missing terrain_seed key
    r_miss = copy.deepcopy(sample_row)
    r_miss.pop("terrain_seed", None)
    tests.append(_expect_raises(
        lambda: trainer.validate_index_exclusions({sample_key: r_miss}, forbidden_eval_seeds=FORB_SET),
        "unit_missing_terrain_seed",
    ))

    # 2. terrain_seed=None
    r_none = copy.deepcopy(sample_row)
    r_none["terrain_seed"] = None
    tests.append(_expect_raises(
        lambda: trainer.validate_index_exclusions({sample_key: r_none}, forbidden_eval_seeds=FORB_SET),
        "unit_none_terrain_seed",
    ))

    # 3. Injected terrain_seed=61225101
    r_hit = copy.deepcopy(sample_row)
    r_hit["terrain_seed"] = 61225101
    tests.append(_expect_raises(
        lambda: trainer.validate_index_exclusions({sample_key: r_hit}, forbidden_eval_seeds=FORB_SET),
        "unit_injected_terrain_seed_61225101",
    ))

    # 4. Injected path/key containing 61225101
    r_path = copy.deepcopy(sample_row)
    r_path["h5_path"] = "/tmp/fake_61225101/episode_000.h5"
    tests.append(_expect_raises(
        lambda: trainer.validate_index_exclusions({sample_key: r_path}, forbidden_eval_seeds=FORB_SET),
        "unit_injected_path_61225101",
    ))
    tests.append(_expect_raises(
        lambda: trainer.validate_index_exclusions({"bad_key_61225101": copy.deepcopy(sample_row)}, forbidden_eval_seeds=FORB_SET),
        "unit_injected_key_61225101",
    ))

    # 5. Non-int / bool terrain_seed
    r_bool = copy.deepcopy(sample_row)
    r_bool["terrain_seed"] = True
    tests.append(_expect_raises(
        lambda: trainer.validate_index_exclusions({sample_key: r_bool}, forbidden_eval_seeds=FORB_SET),
        "unit_bool_terrain_seed",
    ))
    r_str = copy.deepcopy(sample_row)
    r_str["terrain_seed"] = "61225101.0"
    tests.append(_expect_raises(
        lambda: trainer.validate_index_exclusions({sample_key: r_str}, forbidden_eval_seeds=FORB_SET),
        "unit_nonint_str_terrain_seed",
    ))

    # 6. Real CLI --audit-plan-only negative tests with temp cleanup
    tmp_root = Path(tempfile.mkdtemp(prefix="r6e_neg_test_"))
    try:
        idx_inj = {sample_key: r_hit}
        p_inj = tmp_root / "idx_injected_61225101.json"
        p_inj.write_text(json.dumps(idx_inj))
        tests.append(_run_cli_neg(p_inj, tmp_root / "out_inj", "cli_audit_plan_injected_61225101"))

        idx_miss = {sample_key: r_miss}
        p_miss = tmp_root / "idx_missing_ts.json"
        p_miss.write_text(json.dumps(idx_miss))
        tests.append(_run_cli_neg(p_miss, tmp_root / "out_miss", "cli_audit_plan_missing_terrain_seed"))
    finally:
        shutil.rmtree(tmp_root, ignore_errors=True)

    all_ok = all(t["passed"] for t in tests)
    out = {
        "status": "TERRAIN_SEED_NEGATIVE_TESTS_PASSED" if all_ok else "TERRAIN_SEED_NEGATIVE_TESTS_FAILED",
        "passed": bool(all_ok),
        "forbidden_eval_seeds_spec": FORB_SPEC,
        "trainer_sha256": hashlib.sha256((SCRIPTS / "train_r6e_fix_single_gpu.py").read_bytes()).hexdigest(),
        "build_index_sha256": hashlib.sha256((SCRIPTS / "build_r6e_fix_indices.py").read_bytes()).hexdigest(),
        "fusion_sha256": hashlib.sha256((SCRIPTS / "r6e_fix_action_fusion.py").read_bytes()).hexdigest(),
        "temp_dir_cleaned": not tmp_root.exists(),
        "tests": tests,
    }
    OUT_JSON.parent.mkdir(parents=True, exist_ok=True)
    OUT_JSON.write_text(json.dumps(out, indent=2) + "\n")
    print(json.dumps(out, indent=2))
    if not all_ok:
        sys.exit(1)


if __name__ == "__main__":
    main()
