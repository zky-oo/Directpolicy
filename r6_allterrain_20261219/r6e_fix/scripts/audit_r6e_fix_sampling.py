"""CPU-only sampling audit & before/after comparison for r6e_fix using REAL train_r6e_fix_single_gpu.R6DDataset.

Must be invoked via bash /data/g1_stairs_work/multiskill_20261206/scripts/run_3090_data.sh
so isaacgym runtime libraries resolve cleanly; never initializes CUDA or loads model weights.
"""

from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import hashlib
import json
from pathlib import Path
import sys
from typing import Any

import numpy as np

R6E_FIX_SCRIPTS = Path("/data/g1_stairs_work/r6_allterrain_20261219/r6e_fix/scripts")
if str(R6E_FIX_SCRIPTS) not in sys.path:
    sys.path.insert(0, str(R6E_FIX_SCRIPTS))

import r6e_fix_sampler as fs
from train_r6e_fix_single_gpu import NORM_PATH, R6DDataset, SKILL_WEIGHTS


def _summarize_existing_plan(plan_path: Path, pools: dict[str, Any]) -> dict[str, Any]:
    plan = np.load(plan_path)
    ep_ids = np.asarray(plan["episode_idx"], dtype=np.int64)
    ticks = np.asarray(plan["anchor_tick"], dtype=np.int64)

    key_to_idx: dict[tuple[int, int], int] = {}
    idx_ep = pools["idx_ep_id"]
    idx_tk = pools["idx_anchor_tick"]
    for gi in range(len(idx_ep)):
        key_to_idx[(int(idx_ep[gi]), int(idx_tk[gi]))] = gi

    idx_grp = pools["idx_group"]
    idx_rc = pools["idx_rec_cat"]
    idx_f4 = pools["idx_full4"]
    idx_lp = pools["idx_lat_pos"]
    idx_ln = pools["idx_lat_neg"]
    idx_pt = pools["idx_pure_turn"]
    idx_fly = pools["idx_fwd_lat_yaw"]
    ep_skill = {r["episode_idx"]: r["terrain"] for r in pools["source_rows"]}

    r6e_f4_cat = Counter()
    r6e_f4_sk_cat: dict[str, Counter] = defaultdict(Counter)
    r6e_f4_uniq_sk_cat: dict[str, dict[str, set[int]]] = defaultdict(lambda: defaultdict(set))
    r6e_strict_any = Counter()
    r6e_strict_any_u = defaultdict(set)
    r6e_onset_any = Counter()
    r6e_onset_any_u = defaultdict(set)
    lp_draws = Counter()
    ln_draws = Counter()
    pt_draws = Counter()
    fly_draws = Counter()
    lp_u = defaultdict(set)
    ln_u = defaultdict(set)
    matched = 0
    for eid, tk in zip(ep_ids.tolist(), ticks.tolist()):
        gi = key_to_idx.get((eid, tk))
        if gi is None:
            continue
        matched += 1
        sk = ep_skill[eid]
        if str(idx_grp[gi]).startswith("r6e_"):
            rc = str(idx_rc[gi])
            if rc == "confirmed_strict_window":
                r6e_strict_any[sk] += 1
                r6e_strict_any_u[sk].add(gi)
            elif rc == "confirmed_event_onset_only":
                r6e_onset_any[sk] += 1
                r6e_onset_any_u[sk].add(gi)
            if idx_f4[gi]:
                r6e_f4_cat[rc] += 1
                r6e_f4_sk_cat[sk][rc] += 1
                r6e_f4_uniq_sk_cat[sk][rc].add(gi)
        if idx_lp[gi]:
            lp_draws[sk] += 1
            lp_u[sk].add(gi)
        if idx_ln[gi]:
            ln_draws[sk] += 1
            ln_u[sk].add(gi)
        if idx_pt[gi]:
            pt_draws[sk] += 1
        if idx_fly[gi]:
            fly_draws[sk] += 1
    return {
        "plan_path": str(plan_path),
        "total_draws": int(len(ep_ids)),
        "matched_draws": matched,
        "r6e_full4_by_cat": dict(r6e_f4_cat),
        "r6e_full4_by_skill_cat": {k: dict(v) for k, v in sorted(r6e_f4_sk_cat.items())},
        "r6e_full4_uniq_by_skill_cat": {k: {ck: len(cv) for ck, cv in v.items()} for k, v in sorted(r6e_f4_uniq_sk_cat.items())},
        "r6e_strict_any_draws": dict(r6e_strict_any),
        "r6e_strict_any_uniq_drawn": {k: len(v) for k, v in r6e_strict_any_u.items()},
        "r6e_onset_any_draws": dict(r6e_onset_any),
        "r6e_onset_any_uniq_drawn": {k: len(v) for k, v in r6e_onset_any_u.items()},
        "lat_pos_draws": dict(lp_draws),
        "lat_neg_draws": dict(ln_draws),
        "lat_pos_uniq_drawn": {k: len(v) for k, v in lp_u.items()},
        "lat_neg_uniq_drawn": {k: len(v) for k, v in ln_u.items()},
        "pure_turn_draws": dict(pt_draws),
        "fwd_lat_yaw_draws": dict(fly_draws),
    }


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--merged-index", type=Path, required=True)
    ap.add_argument("--init-from", type=Path, required=True)
    ap.add_argument("--expected-init-sha256", type=str, required=True)
    ap.add_argument("--allow-legacy-init", action="store_true")
    ap.add_argument("--output-dir", type=Path, required=True)
    ap.add_argument("--before-plan", type=Path, default=None)
    ap.add_argument("--steps", type=int, default=600)
    ap.add_argument("--batch-size", type=int, default=64)
    ap.add_argument("--grad-accum", type=int, default=2)
    ap.add_argument("--pair-ratio", type=float, default=0.5)
    ap.add_argument("--seed", type=int, default=20261223)
    ap.add_argument("--forbidden-eval-seeds", type=str, default=fs.DEFAULT_FORBIDDEN_EVAL_SEEDS)
    ap.add_argument("--probe-h5", type=Path, default=Path("/data/g1_stairs_work/g1_waist_d455_20261201/flat_clean_81301/episode_000.h5"))
    ap.add_argument("--min-r6e-terrains", type=int, default=7)
    ap.add_argument("--min-r6e-draw-frac", type=float, default=0.05)
    ap.add_argument("--allow-blocked-audit", action="store_true")
    args = ap.parse_args()

    args.output_dir.mkdir(parents=True, exist_ok=True)
    forb = fs.parse_seed_spec(args.forbidden_eval_seeds)
    index = json.loads(args.merged_index.read_text())
    fs.validate_index_exclusions(
        index, probe_h5=args.probe_h5, expected_split="train",
        forbidden_eval_seeds=forb, merged_index_path=args.merged_index,
    )
    norm = json.loads(NORM_PATH.read_text())
    ds = R6DDataset(index, "train", norm)
    pools = fs.build_r6e_fix_pools(ds, read_h5_extras=True)
    sampler_seed = args.seed + 101
    _, audit, plan = fs.make_r6e_fix_batches(
        ds, pools, args.batch_size, args.pair_ratio, args.steps * args.grad_accum,
        sampler_seed, SKILL_WEIGHTS,
    )
    plan_array_sha256 = {
        k: hashlib.sha256(np.asarray(plan[k]).tobytes()).hexdigest()
        for k in ("primary_ids", "want_pair", "episode_idx", "anchor_tick")
    }
    verdict = fs.validate_r6e_fix_training_gates(
        init_from=args.init_from,
        expected_init_sha256=args.expected_init_sha256,
        allow_legacy_init=args.allow_legacy_init,
        pools=pools,
        audit=audit,
        min_r6e_terrains=args.min_r6e_terrains,
        min_r6e_draw_frac=args.min_r6e_draw_frac,
        strict=False,
    )
    audit["merged_index"] = str(args.merged_index.resolve())
    audit["forbidden_eval_seeds"] = sorted(forb)
    audit["dataset_loader"] = "train_r6e_fix_single_gpu.R6DDataset"
    audit["steps"] = int(args.steps)
    audit["seed"] = int(args.seed)
    audit["sampler_seed"] = int(sampler_seed)
    audit["plan_array_sha256"] = plan_array_sha256
    audit["gate_verdict"] = verdict
    if args.before_plan is not None and args.before_plan.is_file():
        audit["before_plan_comparison"] = _summarize_existing_plan(args.before_plan, pools)

    (args.output_dir / "sampling_audit.json").write_text(json.dumps(audit, indent=2) + "\n")
    (args.output_dir / "dataset_sources_map.json").write_text(json.dumps(pools["source_rows"], indent=2) + "\n")
    np.savez_compressed(args.output_dir / "sampling_plan.npz", **plan)

    print(json.dumps({
        "status": verdict["status"],
        "passed": verdict["passed"],
        "dataset_loader": audit["dataset_loader"],
        "steps": audit["steps"],
        "seed": audit["seed"],
        "sampler_seed": audit["sampler_seed"],
        "total_draws": audit["total_draws"],
        "r6e_draws": audit["r6e_draws"],
        "r6e_full4_by_cat": audit["r6e_full4_by_cat"],
        "strict_bucket_draws": audit["strict_bucket_draws"],
        "r6e_strict_any_draws": audit["r6e_strict_any_draws"],
        "onset_bucket_draws": audit["onset_bucket_draws"],
        "lat_pos_draws": audit["lat_pos_draws"],
        "lat_neg_draws": audit["lat_neg_draws"],
        "plan_array_sha256": plan_array_sha256,
        "blocking_reasons": verdict["blocking_reasons"],
    }, indent=2))
    if (not args.allow_blocked_audit) and (not verdict["passed"]):
        sys.exit(2)


if __name__ == "__main__":
    main()
