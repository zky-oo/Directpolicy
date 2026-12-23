"""CPU-only sampling replay & R6E training gate audit (writes sampling_plan.npz & sampling_audit.json)."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

import numpy as np

R6E_SCRIPTS = Path("/data/g1_stairs_work/r6_allterrain_20261219/r6e/scripts")
if str(R6E_SCRIPTS) not in sys.path:
    sys.path.insert(0, str(R6E_SCRIPTS))

import train_r6e_single_gpu as tr


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--merged-index", type=Path, required=True)
    ap.add_argument("--init-from", type=Path, required=True)
    ap.add_argument("--expected-init-sha256", type=str, required=True)
    ap.add_argument("--allow-legacy-init", action="store_true")
    ap.add_argument("--output-dir", type=Path, required=True)
    ap.add_argument("--steps", type=int, default=600)
    ap.add_argument("--batch-size", type=int, default=64)
    ap.add_argument("--grad-accum", type=int, default=2)
    ap.add_argument("--pair-ratio", type=float, default=0.5)
    ap.add_argument("--r6d-full4-prob", type=float, default=0.06)
    ap.add_argument("--r6d-gen-prob", type=float, default=0.15)
    ap.add_argument("--r6-old-prob", type=float, default=0.15)
    ap.add_argument("--flat-onset-ratio", type=float, default=0.65)
    ap.add_argument("--r6b-sd-share", type=float, default=0.50)
    ap.add_argument("--r6b-warn-onset-prob", type=float, default=0.15)
    ap.add_argument("--seed", type=int, default=20261223)
    ap.add_argument("--forbidden-eval-seeds", type=str, default=tr.DEFAULT_FORBIDDEN_EVAL_SEEDS)
    ap.add_argument("--min-r6e-terrains", type=int, default=7)
    ap.add_argument("--min-r6e-episodes-per-terrain", type=int, default=1)
    ap.add_argument("--min-r6e-draw-frac", type=float, default=0.05)
    ap.add_argument("--probe-h5", type=Path, default=tr.DEFAULT_PROBE_H5)
    args = ap.parse_args()

    args.output_dir.mkdir(parents=True, exist_ok=True)
    norm = json.loads(tr.NORM_PATH.read_text())
    forb = tr.parse_seed_spec(args.forbidden_eval_seeds)
    index = json.loads(args.merged_index.read_text())
    tr.validate_index_exclusions(
        index,
        probe_h5=args.probe_h5,
        expected_split="train",
        forbidden_eval_seeds=forb,
        merged_index_path=args.merged_index,
    )
    ds = tr.R6DDataset(index, "train", norm)
    pools = tr.build_r6d_pools(ds)
    sampler_seed = args.seed + 101
    _, audit, plan = tr.make_r6d_batches(
        ds, pools, args.batch_size, args.pair_ratio, args.steps * args.grad_accum, sampler_seed, tr.SKILL_WEIGHTS,
        r6d_full4_prob=args.r6d_full4_prob, r6d_gen_prob=args.r6d_gen_prob, r6_old_prob=args.r6_old_prob,
        flat_onset_ratio=args.flat_onset_ratio, r6b_sd_share=args.r6b_sd_share, r6b_warn_onset_prob=args.r6b_warn_onset_prob,
    )
    gate = tr.validate_r6e_training_gates(
        args.init_from,
        args.expected_init_sha256,
        args.allow_legacy_init,
        pools,
        audit,
        min_r6e_terrains=args.min_r6e_terrains,
        min_r6e_episodes_per_terrain=args.min_r6e_episodes_per_terrain,
        min_r6e_draw_frac=args.min_r6e_draw_frac,
    )
    audit["merged_index"] = str(args.merged_index.resolve())
    audit["forbidden_eval_seeds"] = sorted(forb)
    audit["gate_verdict"] = gate
    # Unique sample & repeat stats
    pids = plan["primary_ids"]
    uniq = int(np.unique(pids).size)
    audit["unique_windows_drawn"] = uniq
    audit["mean_repeat_factor"] = round(float(len(pids)) / max(1, uniq), 3)

    (args.output_dir / "sampling_audit.json").write_text(json.dumps(audit, indent=2) + "\n")
    (args.output_dir / "dataset_sources_map.json").write_text(json.dumps(pools["source_rows"], indent=2) + "\n")
    np.savez_compressed(args.output_dir / "sampling_plan.npz", **plan)
    print(json.dumps({
        "status": gate["status"],
        "total_draws": audit["total_draws"],
        "unique_windows_drawn": uniq,
        "mean_repeat_factor": audit["mean_repeat_factor"],
        "r6e_draws": audit["r6e_draws"],
        "r6e_draw_frac": round(audit["r6e_draw_frac"], 4),
        "r6e_full4_draws": audit["r6e_full4_draws"],
        "r6e_by_skill": audit["r6e_by_skill"],
        "by_group": audit["by_group"],
    }, indent=2))


if __name__ == "__main__":
    main()
