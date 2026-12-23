#!/usr/bin/env python3
"""Pure-CPU audit for +1600 feasibility, 4803-pool support, and terrain_seed leak checks."""

from __future__ import annotations

from collections import Counter, defaultdict
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
from typing import Any

import h5py
import numpy as np

os.environ["CUDA_VISIBLE_DEVICES"] = ""

ROOT = Path("/data/g1_stairs_work/r6_allterrain_20261219/r6e_fix")
SCRIPTS = ROOT / "scripts"
OUT_DIR = ROOT / "cpu_audit" / "fusion_plus1600_feasibility"
MERGED_INDEX = ROOT / "dataset_index_v2" / "r6e_fix_merged_index.json"
S400_CKPT = Path("/data/g1_stairs_work/r6_allterrain_20261219/r6d/train_p10_s400_v2/student_final.pt")
S400_SHA = "f01ec85b8a72c87e3f44cb671fab45231254a71e67b9d82c1bbcbb1c15e44546"
NORM_PATH = Path("/data/g1_stairs_work/g1_hardware_dp_20261123/normalizer.json")
PROBE_H5 = Path("/data/g1_stairs_work/g1_waist_d455_20261201/flat_clean_81301/episode_000.h5")

FORBIDDEN_SPEC = (
    "61221101..61221107,"
    "61222101..61222107,"
    "61223101..61223107,"
    "61224101..61224107,"
    "61225101..61225107"
)
NEW_SEEDS = list(range(61225101, 61225108))

sys.path.insert(0, str(SCRIPTS))
import r6e_fix_sampler as fs
import r6e_fix_deploy_candidate_sampler as dcs
import train_r6e_fix_single_gpu as tr


def _sha_arr(a: np.ndarray) -> str:
    return hashlib.sha256(np.ascontiguousarray(a).tobytes()).hexdigest()


def strict_validate_index_seeds(
    index: dict[str, Any],
    *,
    forbidden_eval_seeds: set[int],
    probe_h5: Path | None = None,
    expected_split: str = "train",
) -> dict[str, Any]:
    """Fail-closed index validator requiring valid integer terrain_seed + path/key checks."""
    forb_ints = set(forbidden_eval_seeds)
    forb_strs = tuple(str(s) for s in sorted(forb_ints))
    probe_resolved = str(probe_h5.resolve()) if probe_h5 is not None else None
    seen_seeds = Counter()
    for k, row in index.items():
        if not isinstance(row, dict):
            raise AssertionError(f"Non-dict entry for key={k}")
        hp = str(row.get("h5_path", ""))
        sp = str(row.get("split", ""))
        ks = str(k)
        if not hp:
            raise AssertionError(f"Missing h5_path for key={k}")
        if sp != expected_split:
            raise AssertionError(f"Non-{expected_split} split in key={k}: split={sp!r}")
        if "61219201" in hp or "61219201" in ks:
            raise AssertionError(f"Purged 61219201 leaked in key={k}: {hp}")
        if "r6c_r2" in hp or "r6c_r2" in ks:
            raise AssertionError(f"Excluded r6c_r2 leaked in key={k}: {hp}")
        if probe_resolved is not None and str(Path(hp).resolve()) == probe_resolved:
            raise AssertionError(f"probe_h5 leaked in key={k}: {hp}")
        if "terrain_seed" not in row or row["terrain_seed"] is None:
            raise AssertionError(f"Missing terrain_seed in key={k}")
        ts_raw = row["terrain_seed"]
        if isinstance(ts_raw, bool):
            raise AssertionError(f"Boolean terrain_seed in key={k}: {ts_raw!r}")
        try:
            ts_val = int(ts_raw)
        except Exception as exc:
            raise AssertionError(f"Non-integer terrain_seed in key={k}: {ts_raw!r}") from exc
        if str(ts_val) != str(ts_raw).strip():
            raise AssertionError(f"Ambiguous terrain_seed in key={k}: {ts_raw!r}")
        seen_seeds[ts_val] += 1
        if ts_val in forb_ints:
            raise AssertionError(f"Forbidden eval seed {ts_val} leaked via terrain_seed in key={k}: {hp}")
        for ss in forb_strs:
            if ss in hp or ss in ks:
                raise AssertionError(f"Forbidden eval seed {ss} leaked via path/key in key={k}: {hp}")
    return {
        "entries_checked": len(index),
        "unique_terrain_seeds": len(seen_seeds),
        "forbidden_count": len(forb_ints),
        "new_seed_hits": 0,
    }


def run_negative_seed_tests(index: dict[str, Any], forb: set[int]) -> dict[str, Any]:
    first_k = next(iter(index.keys()))
    results = {}

    def _expect_fail(name: str, fn) -> None:
        try:
            fn()
        except AssertionError as exc:
            results[name] = {"passed": True, "caught": str(exc)[:220]}
            return
        raise RuntimeError(f"Negative test {name} FAILED to raise AssertionError!")

    # (a) Missing terrain_seed
    bad_a = {first_k: {k: v for k, v in index[first_k].items() if k != "terrain_seed"}}
    _expect_fail("missing_terrain_seed", lambda: strict_validate_index_seeds(bad_a, forbidden_eval_seeds=forb))

    # (b) None terrain_seed
    bad_b = {first_k: {**index[first_k], "terrain_seed": None}}
    _expect_fail("none_terrain_seed", lambda: strict_validate_index_seeds(bad_b, forbidden_eval_seeds=forb))

    # (c) Injected terrain_seed = 61225101
    bad_c = {first_k: {**index[first_k], "terrain_seed": 61225101}}
    _expect_fail("injected_terrain_seed_61225101", lambda: strict_validate_index_seeds(bad_c, forbidden_eval_seeds=forb))

    # (d) Injected path containing 61225101
    bad_d = {first_k: {**index[first_k], "h5_path": "/tmp/fake_61225101_ep.h5"}}
    _expect_fail("injected_path_61225101", lambda: strict_validate_index_seeds(bad_d, forbidden_eval_seeds=forb))

    # (e) Injected key containing 61225101
    bad_e = {"fake_61225101_env0": dict(index[first_k])}
    _expect_fail("injected_key_61225101", lambda: strict_validate_index_seeds(bad_e, forbidden_eval_seeds=forb))

    # (f) Real trainer CLI --audit-plan-only negative test with temp mutated index (cleaned up immediately)
    with tempfile.NamedTemporaryFile(mode="w", suffix=".json", dir=str(OUT_DIR), delete=False) as tf:
        tmp_idx = Path(tf.name)
        mut = {first_k: {**index[first_k], "terrain_seed": 61225101}}
        json.dump(mut, tf)
    try:
        cmd = [
            sys.executable,
            str(SCRIPTS / "train_r6e_fix_single_gpu.py"),
            "--merged-index", str(tmp_idx),
            "--init-from", str(S400_CKPT),
            "--expected-init-sha256", S400_SHA,
            "--output", str(OUT_DIR / "_neg_tmp_out"),
            "--steps", "10",
            "--sampler-mode", "deploy_candidate",
            "--forbidden-eval-seeds", FORBIDDEN_SPEC,
            "--audit-plan-only",
        ]
        proc = subprocess.run(cmd, capture_output=True, text=True)
        out_txt = (proc.stdout + "\n" + proc.stderr).strip()
        ok = (proc.returncode != 0) and ("61225101" in out_txt)
        results["trainer_cli_injected_61225101"] = {
            "passed": ok,
            "rc": int(proc.returncode),
            "msg_tail": out_txt[-300:],
        }
        if not ok:
            raise RuntimeError(f"Trainer CLI negative test failed: rc={proc.returncode} out={out_txt[-300:]}")
    finally:
        tmp_idx.unlink(missing_ok=True)
        tmp_out = OUT_DIR / "_neg_tmp_out"
        if tmp_out.exists():
            import shutil
            shutil.rmtree(tmp_out, ignore_errors=True)

    # Also check real trainer default bug disclosure (missing terrain_seed skipped in old validate_index_exclusions)
    try:
        tr.validate_index_exclusions(bad_a, probe_h5=PROBE_H5, expected_split="train", forbidden_eval_seeds=forb)
        results["trainer_old_skips_missing_terrain_seed_disclosure"] = True
    except AssertionError:
        results["trainer_old_skips_missing_terrain_seed_disclosure"] = False

    return results


def scan_historical_evals_for_new_seeds() -> dict[str, Any]:
    r6_root = Path("/data/g1_stairs_work/r6_allterrain_20261219")
    hits = []
    n_files = 0
    for p in r6_root.rglob("result.json"):
        n_files += 1
        try:
            d = json.loads(p.read_text())
            sd = d.get("seed")
            if sd in NEW_SEEDS:
                hits.append({"file": str(p), "seed": sd})
        except Exception:
            continue
    return {"result_json_scanned": n_files, "new_seed_hits": hits}


def audit_h5_friction_and_support(index: dict[str, Any]) -> dict[str, Any]:
    by_terrain = Counter()
    by_group = Counter()
    by_terr_delay = defaultdict(Counter)
    by_terr_level = defaultdict(Counter)
    by_terr_fric = defaultdict(Counter)
    asym_by_terr = Counter()
    fric_attrs_seen = set()
    missing_fric = 0
    h5_read_errors = 0

    for k, row in index.items():
        terr = str(row.get("terrain", "unk"))
        grp = str(row.get("source_group", "unk"))
        dly = str(row.get("delay_substeps", "unk"))
        lvl = str(row.get("terrain_level", "unk"))
        by_terrain[terr] += 1
        by_group[grp] += 1
        by_terr_delay[terr][dly] += 1
        by_terr_level[terr][lvl] += 1
        hp = row["h5_path"]
        try:
            with h5py.File(hp, "r") as hf:
                attrs = {ak: hf.attrs[ak] for ak in hf.attrs.keys()}
                fk_found = sorted(ak for ak in attrs if any(w in ak.lower() for w in ("fric", "mu", "static", "dynamic")))
                fric_attrs_seen.update(fk_found)
                def _gv(*names):
                    for nm in names:
                        if nm in attrs:
                            v = attrs[nm]
                            if isinstance(v, (np.ndarray, list)):
                                return float(np.asarray(v).reshape(-1)[0])
                            return float(v)
                    return None
                gs = _gv("ground_static_friction", "static_friction", "friction_static", "terrain_static_friction")
                gd = _gv("ground_dynamic_friction", "dynamic_friction", "friction_dynamic", "terrain_dynamic_friction")
                ml = _gv("foot_mu_left", "mu_left", "left_foot_mu", "left_foot_friction")
                mr = _gv("foot_mu_right", "mu_right", "right_foot_mu", "right_foot_friction")
                if gs is None and ml is None and mr is None:
                    missing_fric += 1
                    tag = "no_fric_attr"
                else:
                    gs_s = "NA" if gs is None else f"{gs:.2f}"
                    gd_s = "NA" if gd is None else f"{gd:.2f}"
                    ml_s = "NA" if ml is None else f"{ml:.3f}"
                    mr_s = "NA" if mr is None else f"{mr:.3f}"
                    tag = f"G({gs_s},{gd_s})_F({ml_s},{mr_s})"
                    if ml is not None and mr is not None and abs(ml - mr) > 1e-4:
                        asym_by_terr[terr] += 1
                by_terr_fric[terr][tag] += 1
        except Exception:
            h5_read_errors += 1
            by_terr_fric[terr]["read_err"] += 1

    return {
        "total_episodes": len(index),
        "by_terrain": dict(sorted(by_terrain.items())),
        "by_source_group": dict(sorted(by_group.items())),
        "by_terrain_delay": {t: dict(sorted(c.items())) for t, c in sorted(by_terr_delay.items())},
        "by_terrain_level": {t: dict(sorted(c.items())) for t, c in sorted(by_terr_level.items())},
        "fric_attr_names_seen": sorted(fric_attrs_seen),
        "missing_fric_attr_episodes": missing_fric,
        "h5_read_errors": h5_read_errors,
        "asym_foot_mu_episodes_by_terrain": dict(sorted(asym_by_terr.items())),
        "by_terrain_friction_combo_top": {
            t: dict(c.most_common(12)) for t, c in sorted(by_terr_fric.items())
        },
    }


def _summarize_plan(steps: int, ds, pools, ctx) -> dict[str, Any]:
    batch_size = 64
    grad_accum = 2
    num_batches = steps * grad_accum
    seed = 20261223
    sampler_seed = seed + 101
    audit, plan = dcs.make_deploy_candidate_batches(
        ds, pools, ctx,
        batch_size=batch_size,
        pair_ratio=0.5,
        num_batches=num_batches,
        sampler_seed=sampler_seed,
        skill_weights=tr.SKILL_WEIGHTS,
        max_repeat_per_window=8,
        max_global_repeat=12,
        deploy_rec_share=0.35,
        deploy_turn_share=0.25,
        deploy_gen_share=0.40,
    )
    cand_full, cand_new = dcs._summarize_candidate_cat_a(audit, pools, ctx) if hasattr(dcs, "_summarize_candidate_cat_a") else ({}, {})
    # Compute plan SHAs and repeat stats directly
    plan_sha = {k: _sha_arr(plan[k]) for k in ("primary_ids", "want_pair", "episode_idx", "anchor_tick")}
    counts = Counter(int(x) for x in plan["primary_ids"])
    vals = np.asarray(list(counts.values()), dtype=np.int32)
    gt8 = int(np.sum(vals > 8))
    gt12 = int(np.sum(vals > 12))
    return {
        "steps": int(steps),
        "num_batches": int(num_batches),
        "total_draws": int(len(plan["primary_ids"])),
        "unique_primary_starts_drawn": int(len(counts)),
        "mean_repeat_factor": round(float(audit.get("mean_repeat_factor", vals.mean())), 4),
        "max_repeat_capped_buckets": int(audit.get("max_repeat_capped_buckets", -1)),
        "max_repeat_global": int(audit.get("max_repeat_global", vals.max())),
        "starts_gt_8": gt8,
        "starts_gt_12": gt12,
        "repeat_cap_exhausted": dict(audit.get("repeat_cap_exhausted", {})),
        "by_skill": dict(audit.get("by_skill", {})),
        "r6e_fix_draw_frac": round(float(audit.get("r6e_fix_draw_frac", 0.0)), 4),
        "plan_array_sha256": plan_sha,
        "gate_verdict_from_audit": audit.get("gate_verdict"),
        "deploy_rec_draws": dict(audit.get("deploy_rec_draws", {})),
        "deploy_turn_draws": dict(audit.get("deploy_turn_draws", {})),
        "deploy_gen_draws": dict(audit.get("deploy_gen_draws", {})),
    }


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    index = json.loads(MERGED_INDEX.read_text())
    norm = json.loads(NORM_PATH.read_text())
    forb = tr.parse_seed_spec(FORBIDDEN_SPEC)
    assert len(forb) == 35, len(forb)

    print("1/4 Running strict terrain_seed + path/key validation...", flush=True)
    seed_check = strict_validate_index_seeds(index, forbidden_eval_seeds=forb, probe_h5=PROBE_H5, expected_split="train")
    neg_tests = run_negative_seed_tests(index, forb)
    hist_scan = scan_historical_evals_for_new_seeds()

    print("2/4 Scanning 4803-pool H5 friction & metadata support...", flush=True)
    pool_support = audit_h5_friction_and_support(index)

    print("3/4 Building R6DDataset & pools for 600 vs 1600 plan feasibility...", flush=True)
    ds = tr.R6DDataset(index, "train", norm)
    pools = fs.build_r6e_fix_pools(ds, read_h5_extras=True)
    ctx = dcs._load_dataset_context(ds, pools, merged_index=MERGED_INDEX)
    avail_by_skill = {sk: int(len(v)) for sk, v in sorted(ds.skill_pools.items())}
    r6e_ep_by_skill = dict(pools.get("r6e_episodes_by_skill", {}))
    r6e_win_by_skill = dict(pools.get("r6e_windows_by_skill", {}))

    plan_600 = _summarize_plan(600, ds, pools, ctx)
    plan_1600 = _summarize_plan(1600, ds, pools, ctx)

    # Also run official validate_deploy_vy0_acceptance_gates for 1600 steps via CLI subprocess
    print("4/4 Running train_r6e_fix_single_gpu.py --audit-plan-only for 1600 steps...", flush=True)
    audit_1600_dir = OUT_DIR / "plan_1600_cli"
    audit_1600_dir.mkdir(parents=True, exist_ok=True)
    cmd = [
        sys.executable,
        str(SCRIPTS / "train_r6e_fix_single_gpu.py"),
        "--merged-index", str(MERGED_INDEX),
        "--init-from", str(S400_CKPT),
        "--expected-init-sha256", S400_SHA,
        "--output", str(audit_1600_dir),
        "--steps", "1600",
        "--batch-size", "64",
        "--grad-accum", "2",
        "--peak-lr", "5e-06",
        "--warmup", "40",
        "--p-uncond", "0.15",
        "--pair-ratio", "0.5",
        "--probe-interval", "400",
        "--seed", "20261223",
        "--sampler-mode", "deploy_candidate",
        "--allow-deploy-candidate-train",
        "--adj-fusion-mode", "deploy_recursive",
        "--forbidden-eval-seeds", FORBIDDEN_SPEC,
        "--audit-plan-only",
    ]
    proc = subprocess.run(cmd, capture_output=True, text=True)
    cli_1600 = {
        "rc": int(proc.returncode),
        "stdout_tail": proc.stdout[-1500:],
        "stderr_tail": proc.stderr[-1500:],
    }
    verdict_p = audit_1600_dir / "deploy_acceptance_verdict.json"
    if verdict_p.exists():
        cli_1600["deploy_acceptance_verdict"] = json.loads(verdict_p.read_text())

    out = {
        "forbidden_spec": FORBIDDEN_SPEC,
        "seed_check_4803": seed_check,
        "negative_seed_tests": neg_tests,
        "historical_eval_new_seed_scan": hist_scan,
        "pool_support_4803": pool_support,
        "dataset_total_valid_windows": int(ds.total),
        "available_windows_by_skill": avail_by_skill,
        "r6e_episodes_by_skill": r6e_ep_by_skill,
        "r6e_windows_by_skill": r6e_win_by_skill,
        "plan_600_summary": plan_600,
        "plan_1600_summary": plan_1600,
        "cli_audit_plan_only_1600": cli_1600,
    }
    out_p = OUT_DIR / "feasibility_and_pool_audit.json"
    out_p.write_text(json.dumps(out, indent=2) + "\n")
    print(f"FUSION_PLUS1600_CPU_AUDIT_OK out={out_p}", flush=True)
    print(f"  plan_600:  max_cap={plan_600['max_repeat_capped_buckets']} max_glob={plan_600['max_repeat_global']} gt12={plan_600['starts_gt_12']} exhausted={len(plan_600['repeat_cap_exhausted'])}")
    print(f"  plan_1600: max_cap={plan_1600['max_repeat_capped_buckets']} max_glob={plan_1600['max_repeat_global']} gt12={plan_1600['starts_gt_12']} exhausted={len(plan_1600['repeat_cap_exhausted'])}")
    print(f"  cli_1600 rc={cli_1600['rc']}")
    print(f"  neg_tests all passed={all(v['passed'] for k, v in neg_tests.items() if isinstance(v, dict))}")
    print(f"  asym_foot_mu_by_terrain={pool_support['asym_foot_mu_episodes_by_terrain']}")
    print(f"  missing_fric_attrs={pool_support['missing_fric_attr_episodes']}")


if __name__ == "__main__":
    main()
