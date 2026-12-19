"""Strict Gate 1 & +50 early-stop evaluator with full protocol/schema/consistency verification."""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
from typing import Any, Dict, List


EXPECTED_SCHEMA = "gate1_teacher_stress_v2_1"
EXPECTED_TERRAINS = ("stairs_down", "stairs_up")
EXPECTED_REGIMES = (("clean", 16), ("harsh", 24))
CLEAN_MIN_PASS_RATE = 0.9375
HARSH_MIN_PASS_RATE = 0.90

# Experimental +50 early-stop reference values from outputs/Run3E-diagnostics.md Section 4.3
P50_REF_CLEAN_SAT_HITS = {"stairs_down": 553, "stairs_up": 268}
P50_MIN_HARSH_TOTAL_PASSED = 47


def _is_finite_numbers(obj: Any) -> bool:
    if isinstance(obj, bool):
        return True
    if isinstance(obj, (int, float)):
        return math.isfinite(float(obj))
    if isinstance(obj, dict):
        return all(_is_finite_numbers(v) for v in obj.values())
    if isinstance(obj, (list, tuple)):
        return all(_is_finite_numbers(v) for v in obj)
    return True


def _is_exact_int(val: Any) -> bool:
    return isinstance(val, int) and not isinstance(val, bool)


def _matches_serialized_rate(reported: Any, passed: int, total: int) -> bool:
    if isinstance(reported, bool) or not isinstance(reported, (int, float)):
        return False
    rep_f = float(reported)
    if not math.isfinite(rep_f):
        return False
    exact = passed / float(total)
    return (abs(rep_f - exact) <= 1e-9) or (abs(rep_f - round(exact, 4)) <= 1e-9)


def check_checkpoint(
    eval_json: Path,
    checkpoint_key: str,
    *,
    mode: str = "formal-gate1",
    baseline_label: str = "baseline",
    p50_clean_sat_down: int = P50_REF_CLEAN_SAT_HITS["stairs_down"],
    p50_clean_sat_up: int = P50_REF_CLEAN_SAT_HITS["stairs_up"],
    p50_min_harsh_passed: int = P50_MIN_HARSH_TOTAL_PASSED,
    require_pass: bool = True,
) -> Dict[str, Any]:
    if mode not in ("formal-gate1", "p50-early-stop"):
        raise ValueError(f"Unsupported check mode: {mode!r}")

    data = json.loads(eval_json.read_text())
    failures: List[str] = []
    if data.get("schema_version") != EXPECTED_SCHEMA:
        failures.append(f"bad_schema:{data.get('schema_version')!r}")

    terrains = data.get("terrains")
    if not isinstance(terrains, dict):
        failures.append("missing_terrains_dict")
        return {
            "mode": mode,
            "checkpoint_key": checkpoint_key,
            "is_formal_gate1": mode == "formal-gate1",
            "gate1_passed": False,
            "passed": False,
            "failures": failures,
            "terrains": {},
            "decision": "FAIL" if mode == "formal-gate1" else "EARLY_STOP",
        }

    p50_ref_sat = {"stairs_down": int(p50_clean_sat_down), "stairs_up": int(p50_clean_sat_up)}
    p50_clean_sat_hits: Dict[str, int] = {}
    p50_harsh_passed: Dict[str, int] = {}

    summary: Dict[str, Any] = {}
    for terrain in EXPECTED_TERRAINS:
        t_block = terrains.get(terrain)
        if not isinstance(t_block, dict):
            failures.append(f"missing_terrain:{terrain}")
            continue
        ckpts = t_block.get("checkpoints") or {}
        cand = ckpts.get(checkpoint_key)
        base = ckpts.get(baseline_label)
        pc_map = (t_block.get("paired_comparisons") or {}).get(checkpoint_key)
        if cand is None:
            failures.append(f"missing_checkpoint:{terrain}:{checkpoint_key}")
            continue
        if base is None:
            failures.append(f"missing_baseline:{terrain}:{baseline_label}")
            continue
        if mode == "formal-gate1" and not isinstance(pc_map, dict):
            failures.append(f"missing_paired_comparisons:{terrain}:{checkpoint_key}")
            continue

        cand_regs = cand.get("regimes") or {}
        base_regs = base.get("regimes") or {}
        dir_ok = True
        reg_summary: Dict[str, Any] = {}

        for regime, expected_total in EXPECTED_REGIMES:
            reg = cand_regs.get(regime)
            breg = base_regs.get(regime)
            pc = pc_map.get(regime) if isinstance(pc_map, dict) else None
            r_fail: List[str] = []

            if not isinstance(reg, dict):
                r_fail.append("missing_cand_regime")
            if not isinstance(breg, dict):
                r_fail.append("missing_base_regime")
            if mode == "formal-gate1" and not isinstance(pc, dict):
                r_fail.append("missing_paired_regime")

            if not r_fail:
                if not _is_finite_numbers(reg) or not _is_finite_numbers(breg) or (
                    isinstance(pc, dict) and not _is_finite_numbers(pc)
                ):
                    r_fail.append("nonfinite_numeric_field")

                cand_total = reg.get("total")
                base_total = breg.get("total")
                if not _is_exact_int(cand_total) or cand_total != expected_total or not _is_exact_int(base_total) or base_total != expected_total:
                    r_fail.append(f"denominator_mismatch:{cand_total}/{base_total}!={expected_total}")

                cand_passed = reg.get("passed")
                base_passed = breg.get("passed")
                if not _is_exact_int(cand_passed) or not (0 <= cand_passed <= expected_total):
                    r_fail.append(f"invalid_cand_passed:{cand_passed!r}")
                if not _is_exact_int(base_passed) or not (0 <= base_passed <= expected_total):
                    r_fail.append(f"invalid_base_passed:{base_passed!r}")

                cand_nf = reg.get("nonfinite_steps")
                base_nf = breg.get("nonfinite_steps")
                if not _is_exact_int(cand_nf) or cand_nf != 0 or not _is_exact_int(base_nf) or base_nf != 0:
                    r_fail.append(f"nonfinite_steps:{cand_nf}/{base_nf}")

                if reg.get("terrain") != terrain or reg.get("regime") != regime:
                    r_fail.append("cand_label_mismatch")

                for sha_k in ("schedule_sha256", "realized_env_sha256"):
                    c_sha, b_sha = reg.get(sha_k), breg.get(sha_k)
                    p_sha = pc.get(sha_k) if isinstance(pc, dict) else c_sha
                    if not c_sha or not b_sha or not p_sha or not (c_sha == b_sha == p_sha):
                        r_fail.append(f"sha_mismatch:{sha_k}")

            if not r_fail:
                if mode == "formal-gate1":
                    assert isinstance(pc, dict)
                    if "num_envs" in pc and (not _is_exact_int(pc["num_envs"]) or pc["num_envs"] != expected_total):
                        r_fail.append(f"paired_num_envs_mismatch:{pc.get('num_envs')}!={expected_total}")
                    if pc.get("terrain") != terrain or pc.get("regime") != regime or pc.get("candidate_label") != checkpoint_key:
                        r_fail.append("paired_label_mismatch")

                    # Raw pass-rate consistency vs regime thresholds
                    min_rate = CLEAN_MIN_PASS_RATE if regime == "clean" else HARSH_MIN_PASS_RATE
                    if cand_passed / float(expected_total) + 1e-12 < min_rate:
                        r_fail.append(f"raw_pass_rate_below_gate:{cand_passed}/{expected_total}")

                    # Internal count/per-episode/paired summary consistency checks
                    episodes = reg.get("episodes")
                    if episodes is not None:
                        if not isinstance(episodes, list) or len(episodes) != expected_total:
                            r_fail.append(f"episodes_len_mismatch:{len(episodes) if isinstance(episodes, list) else type(episodes).__name__}!={expected_total}")
                        else:
                            ep_pass_cnt = sum(1 for ep in episodes if isinstance(ep, dict) and ep.get("passed") is True)
                            if ep_pass_cnt != cand_passed:
                                r_fail.append(f"episodes_passed_mismatch:{ep_pass_cnt}!={cand_passed}")

                    if reg.get("pass_rate") is not None:
                        if not _matches_serialized_rate(reg["pass_rate"], cand_passed, expected_total):
                            r_fail.append(f"pass_rate_mismatch:{reg['pass_rate']}!={cand_passed / float(expected_total)}")

                    if pc.get("candidate_passed") is not None:
                        if not _is_exact_int(pc["candidate_passed"]) or pc["candidate_passed"] != cand_passed:
                            r_fail.append(f"paired_cand_passed_mismatch:{pc['candidate_passed']}!={cand_passed}")

                    if pc.get("baseline_passed") is not None:
                        if not _is_exact_int(pc["baseline_passed"]) or pc["baseline_passed"] != base_passed:
                            r_fail.append(f"paired_base_passed_mismatch:{pc['baseline_passed']}!={base_passed}")

                    if pc.get("candidate_pass_rate") is not None:
                        if not _matches_serialized_rate(pc["candidate_pass_rate"], cand_passed, expected_total):
                            r_fail.append(f"paired_cand_pass_rate_mismatch:{pc['candidate_pass_rate']}")

                    pc_counts = pc.get("paired_counts")
                    if isinstance(pc_counts, dict) and all(k in pc_counts for k in ("both_pass", "cand_only", "base_only", "both_fail")):
                        bp = pc_counts["both_pass"]
                        co = pc_counts["cand_only"]
                        bo = pc_counts["base_only"]
                        bf = pc_counts["both_fail"]
                        if not all(_is_exact_int(v) and v >= 0 for v in (bp, co, bo, bf)):
                            r_fail.append("paired_counts_nonint")
                        elif (bp + co + bo + bf) != expected_total:
                            r_fail.append(f"paired_counts_sum_mismatch:{bp + co + bo + bf}!={expected_total}")
                        elif (bp + co) != cand_passed:
                            r_fail.append(f"paired_counts_cand_mismatch:{bp + co}!={cand_passed}")

                    # Strict boolean gate flags
                    pc_passed = pc.get("passed")
                    if not isinstance(pc_passed, bool):
                        r_fail.append(f"non_bool_paired_passed:{type(pc_passed).__name__}")
                    elif not pc_passed:
                        r_fail.append("paired_passed_false")

                    paired_checks = pc.get("paired_checks") or {}
                    if not isinstance(paired_checks, dict) or "passed" not in paired_checks:
                        r_fail.append("missing_paired_checks")
                    else:
                        for ck, cv in paired_checks.items():
                            if not isinstance(cv, bool):
                                r_fail.append(f"non_bool_paired_check:{ck}")
                            elif not cv:
                                r_fail.append(f"paired_check_false:{ck}")

                    g1_checks = reg.get("gate1_checks") or {}
                    if not isinstance(g1_checks, dict) or not isinstance(g1_checks.get("passed"), bool):
                        r_fail.append("missing_or_nonbool_gate1_checks")
                    else:
                        if not g1_checks.get("passed"):
                            r_fail.append("gate1_checks_passed_false")
                        for gk, gv in g1_checks.items():
                            if isinstance(gv, bool) and not gv:
                                r_fail.append(f"gate1_check_false:{gk}")
                else:
                    # Experimental +50 early-stop check per outputs/Run3E-diagnostics.md Section 4.3:
                    # Stop if Clean has any behavior failure or nonfinite values, OR if BOTH directions'
                    # Clean lower_torque_sat_hits > Run 3D formal reference (553 / 268) AND Harsh total < 47/48.
                    if regime == "clean":
                        if cand_passed < expected_total:
                            r_fail.append(f"p50_clean_behavior_fail:{cand_passed}/{expected_total}")
                        sat_hits = reg.get("lower_torque_sat_hits")
                        if not _is_exact_int(sat_hits) or sat_hits < 0:
                            r_fail.append(f"p50_missing_or_invalid_clean_sat_hits:{sat_hits!r}")
                        else:
                            p50_clean_sat_hits[terrain] = sat_hits
                    else:
                        p50_harsh_passed[terrain] = cand_passed

            r_ok = len(r_fail) == 0
            if not r_ok:
                dir_ok = False
                failures.extend([f"{terrain}/{regime}:{msg}" for msg in r_fail])
            reg_summary[regime] = {
                "passed": r_ok,
                "cand_pass_count": reg.get("passed") if isinstance(reg, dict) else None,
                "cand_total": reg.get("total") if isinstance(reg, dict) else None,
                "paired_passed": pc.get("passed") if isinstance(pc, dict) else None,
                "failed_reasons": r_fail,
            }
        summary[terrain] = {"passed": dir_ok, "regimes": reg_summary}

    if mode == "p50-early-stop" and len(p50_clean_sat_hits) == 2 and len(p50_harsh_passed) == 2:
        both_sat_worse = (
            p50_clean_sat_hits["stairs_down"] > p50_ref_sat["stairs_down"]
            and p50_clean_sat_hits["stairs_up"] > p50_ref_sat["stairs_up"]
        )
        harsh_total = p50_harsh_passed["stairs_down"] + p50_harsh_passed["stairs_up"]
        if both_sat_worse and harsh_total < int(p50_min_harsh_passed):
            failures.append(
                f"p50_both_clean_sat_worse_and_harsh_lt_{int(p50_min_harsh_passed)}:"
                f"sat=({p50_clean_sat_hits['stairs_down']}>{p50_ref_sat['stairs_down']},"
                f"{p50_clean_sat_hits['stairs_up']}>{p50_ref_sat['stairs_up']}),"
                f"harsh={harsh_total}/{int(p50_min_harsh_passed)}"
            )

    ok = len(failures) == 0
    if mode == "formal-gate1":
        decision = "PASS" if ok else ("FAIL" if require_pass else "WARN_ONLY")
        gate1_passed = ok
    else:
        decision = "CONTINUE_TO_100" if ok else ("EARLY_STOP" if require_pass else "WARN_ONLY")
        gate1_passed = False

    out = {
        "mode": mode,
        "checkpoint_key": checkpoint_key,
        "is_formal_gate1": mode == "formal-gate1",
        "gate1_passed": gate1_passed,
        "passed": ok,
        "failures": failures,
        "terrains": summary,
        "decision": decision,
        "note": (
            "Strict Gate 1 paired validation (with raw count/episode/paired-summary consistency checks)."
            if mode == "formal-gate1"
            else (
                "Experimental +50 early-stop screen per outputs/Run3E-diagnostics.md Section 4.3 ONLY "
                "(stops on Clean fail/nonfinite OR both-dir Clean sat > 553/268 with Harsh total < 47/48; "
                "NOT formal Gate 1 acceptance)."
            )
        ),
    }
    if mode == "p50-early-stop":
        out["p50_early_stop_metrics"] = {
            "clean_sat_hits": p50_clean_sat_hits,
            "clean_sat_ref": p50_ref_sat,
            "harsh_passed": p50_harsh_passed,
            "harsh_total_passed": sum(p50_harsh_passed.values()) if p50_harsh_passed else None,
            "min_harsh_total_passed": int(p50_min_harsh_passed),
        }
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--eval-json", type=Path, required=True)
    ap.add_argument("--checkpoint-key", default="r3e_50")
    ap.add_argument("--mode", choices=("formal-gate1", "p50-early-stop"), default="formal-gate1")
    ap.add_argument("--baseline-label", default="baseline")
    ap.add_argument("--p50-clean-sat-down", type=int, default=P50_REF_CLEAN_SAT_HITS["stairs_down"])
    ap.add_argument("--p50-clean-sat-up", type=int, default=P50_REF_CLEAN_SAT_HITS["stairs_up"])
    ap.add_argument("--p50-min-harsh-passed", type=int, default=P50_MIN_HARSH_TOTAL_PASSED)
    ap.add_argument("--no-strict", action="store_true")
    args = ap.parse_args()

    try:
        rep = check_checkpoint(
            args.eval_json,
            args.checkpoint_key,
            mode=args.mode,
            baseline_label=args.baseline_label,
            p50_clean_sat_down=args.p50_clean_sat_down,
            p50_clean_sat_up=args.p50_clean_sat_up,
            p50_min_harsh_passed=args.p50_min_harsh_passed,
            require_pass=not args.no_strict,
        )
    except Exception as exc:
        print(json.dumps({"error": f"{type(exc).__name__}: {exc}", "passed": False, "decision": "ERROR"}))
        raise SystemExit(3)

    print(json.dumps(rep, indent=2))
    if not rep["passed"] and not args.no_strict:
        raise SystemExit(2)


if __name__ == "__main__":
    main()
