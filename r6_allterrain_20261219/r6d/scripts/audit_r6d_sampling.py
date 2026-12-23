"""CPU-only 10/20/30% sampling pre-check matching R1-history.md / sampler.py metrics verbatim.

Replays train_r6d_single_gpu.make_r6d_batches() at r6d_full4_prob in {0.10, 0.20, 0.30}
for both 51,200 (400 steps x 128) and 128,000 (1,000 steps x 128) main draws.
Saves reproducible .npz sampling plans and dataset_sources_map.json for independent audit.
"""

from __future__ import annotations

import argparse
import ast
from collections import Counter
import json
from pathlib import Path
import sys
import textwrap
from types import SimpleNamespace

import h5py
import numpy as np

R6D_SCRIPTS = Path("/data/g1_stairs_work/r6_allterrain_20261219/r6d/scripts")
if str(R6D_SCRIPTS) not in sys.path:
    sys.path.insert(0, str(R6D_SCRIPTS))

PARENT_TRAIN = Path("/data/g1_stairs_work/multiskill_20261206/scripts/train_dp_ddp_r5.py")
DEFAULT_INDEX = Path("/data/g1_stairs_work/r6_allterrain_20261219/r6d/datasets/r6d_merged_index.json")
DEFAULT_OUT = Path("/data/g1_stairs_work/r6_allterrain_20261219/r6d/train_verify")
DEFAULT_PROBE_H5 = Path("/data/g1_stairs_work/g1_waist_d455_20261201/flat_clean_81301/episode_000.h5")


def _load_fn(file_path: Path, fn_name: str):
    tree = ast.parse(file_path.read_text())
    node = next(x for x in tree.body if isinstance(x, ast.FunctionDef) and x.name == fn_name)
    mod = ast.Module(body=[node], type_ignores=[])
    ns = {"np": np, "json": json, "h5py": h5py, "Counter": Counter, "defaultdict": __import__("collections").defaultdict}
    exec(compile(mod, str(file_path), "exec", flags=__import__("__future__").annotations.compiler_flag), ns)
    return ns[fn_name]


def _build_light_dataset(index: dict, probe_h5: Path) -> SimpleNamespace:
    canonical_skill = _load_fn(PARENT_TRAIN, "canonical_skill")
    probe_resolved = str(probe_h5.resolve())
    ds = SimpleNamespace(episodes=[], skills=[], anchors=[], sparse=[], counts=[], handoff_masks=[])
    for key, row in sorted(index.items()):
        hp = str(row["h5_path"])
        if "61219201" in hp or "61219201" in key:
            raise AssertionError(f"Purged 61219201 in {key}")
        if "r6c_r2" in hp or "r6c_r2" in key:
            raise AssertionError(f"Excluded r6c_r2 in {key}")
        if row.get("split") != "train":
            raise AssertionError(f"Non-train split in {key}: {row.get('split')}")
        if str(Path(hp).resolve()) == probe_resolved:
            raise AssertionError(f"probe_h5 leaked into train split: {probe_resolved}")
        with h5py.File(hp, "r") as h:
            assert str(h.attrs["split"]) == "train", key
            a = np.flatnonzero(h["train_window_valid"][:])
            a = a[(a >= 9) & (a + 20 < len(h["state"]))]
            if len(a) == 0:
                continue
            c = h["command"][:, :3].astype(np.float32)
            s = (h["student_executed"][:] > 0) if "student_executed" in h else np.zeros(len(c), bool)
        ds.skills.append(canonical_skill(row["terrain"]))
        ds.anchors.append(a)
        ds.counts.append(len(a))
        ds.episodes.append(row)
        ds.sparse.append((None, None, None, None, c))
        ds.handoff_masks.append(s[np.maximum(0, a[:, None] + np.arange(-15, 0))].any(1))

    self = ds
    snippet = textwrap.dedent(
        PARENT_TRAIN.read_text()
        .split("            self.handoff_masks.append(handoff)")[1]
        .split("    def __len__")[0]
    )
    exec(snippet, {"self": self, "np": np, "defaultdict": __import__("collections").defaultdict})
    return ds


def _summarize_plan(ids: np.ndarray, pools: dict, ds: SimpleNamespace) -> dict:
    idx_ep = pools["idx_ep_id"]
    idx_grp = pools["idx_group"]
    idx_f4 = pools["idx_full4"]
    idx_a4 = pools["idx_any4"]
    idx_a1 = pools["idx_after1"]
    idx_nz = pools["idx_nonzero_yaw"]
    ep_skills = np.asarray(ds.skills, dtype=object)

    f4_hits = idx_f4[ids]
    f4_ids = ids[f4_hits]
    f4_counts = np.bincount(f4_ids, minlength=ds.total) if len(f4_ids) else np.zeros(ds.total, dtype=np.int64)
    f4_nz = f4_counts[f4_counts > 0]

    per_terrain = {}
    for sk in sorted(set(ds.skills)):
        m_all = (ep_skills[idx_ep[ids]] == sk)
        z = ids[m_all]
        zf4 = z[idx_f4[z]]
        avail_m = (ep_skills[idx_ep] == sk)
        avail_f4 = int(idx_f4[avail_m].sum())
        avail_r6d_f4 = int((avail_m & (idx_grp == "r6d_full4")).sum())
        avail_r6d_all = int((avail_m & np.isin(idx_grp, ["r6d_full4", "r6d_general"])).sum())
        z_r6d = z[np.isin(idx_grp[z], ["r6d_full4", "r6d_general"])]
        z_r6d_f4 = z[idx_grp[z] == "r6d_full4"]
        c_f4 = np.bincount(z_r6d_f4, minlength=ds.total) if len(z_r6d_f4) else np.zeros(ds.total, dtype=np.int64)
        nz_f4 = c_f4[c_f4 > 0]
        per_terrain[sk] = {
            "avail_total": int(avail_m.sum()),
            "avail_r6d_all": avail_r6d_all,
            "avail_r6d_full4": avail_r6d_f4,
            "avail_any_full4": avail_f4,
            "draws": int(len(z)),
            "global_pct": round(100.0 * len(z) / max(1, len(ids)), 3),
            "r6d_draws": int(len(z_r6d)),
            "r6d_pct_of_skill": round(100.0 * len(z_r6d) / max(1, len(z)), 2),
            "any4_draws": int(idx_a4[z].sum()),
            "full4_draws": int(len(zf4)),
            "full4_unique": int(len(np.unique(zf4))),
            "r6d_full4_draws": int(len(z_r6d_f4)),
            "r6d_full4_unique": int(len(nz_f4)),
            "r6d_full4_mean_reuse": round(float(nz_f4.mean()), 2) if len(nz_f4) else 0.0,
            "r6d_full4_max_reuse": int(nz_f4.max()) if len(nz_f4) else 0,
            "after1_draws": int(idx_a1[z].sum()),
            "nonzero_yaw_draws": int(idx_nz[z].sum()),
            "group_counts": dict(Counter(str(x) for x in idx_grp[z])),
        }

    return {
        "total_draws": int(len(ids)),
        "unique_anchors": int(len(np.unique(ids))),
        "any4_draws": int(idx_a4[ids].sum()),
        "any4_pct": round(100.0 * float(idx_a4[ids].mean()), 2),
        "full4_draws": int(f4_hits.sum()),
        "full4_pct": round(100.0 * float(f4_hits.mean()), 2),
        "full4_unique": int(len(nz := f4_nz)),
        "full4_mean_reuse": round(float(nz.mean()), 2) if len(nz) else 0.0,
        "full4_max_reuse": int(nz.max()) if len(nz) else 0,
        "after1_draws": int(idx_a1[ids].sum()),
        "by_group": {k: {"draws": int(v), "pct": round(100.0 * v / max(1, len(ids)), 2)} for k, v in Counter(str(x) for x in idx_grp[ids]).items()},
        "per_terrain": per_terrain,
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--merged-index", type=Path, default=DEFAULT_INDEX)
    ap.add_argument("--output-dir", type=Path, default=DEFAULT_OUT)
    ap.add_argument("--probe-h5", type=Path, default=DEFAULT_PROBE_H5)
    ap.add_argument("--seed", type=int, default=20261221)
    ap.add_argument("--r6d-gen-prob", type=float, default=0.15)
    ap.add_argument("--r6-old-prob", type=float, default=0.15)
    ap.add_argument("--flat-onset-ratio", type=float, default=0.65)
    args = ap.parse_args()

    args.output_dir.mkdir(parents=True, exist_ok=True)
    # Parse trainer pool/batch functions cleanly without importing isaacgym/torch
    trainer_py = R6D_SCRIPTS / "train_r6d_single_gpu.py"
    tree = ast.parse(trainer_py.read_text())
    src_ns = {"np": np, "json": json, "h5py": h5py, "Counter": Counter, "defaultdict": __import__("collections").defaultdict}
    for name in ("_pick_from", "build_r6d_pools", "make_r6d_batches"):
        node = next(x for x in tree.body if isinstance(x, ast.FunctionDef) and x.name == name)
        exec(compile(ast.Module(body=[node], type_ignores=[]), str(trainer_py), "exec", flags=__import__("__future__").annotations.compiler_flag), src_ns)
    skill_weights = ast.literal_eval(trainer_py.read_text().split("SKILL_WEIGHTS = ")[1].split("\n\n")[0])

    index = json.loads(args.merged_index.read_text())
    ds = _build_light_dataset(index, args.probe_h5)
    pools = src_ns["build_r6d_pools"](ds)
    (args.output_dir / "dataset_sources_map.json").write_text(json.dumps(pools["source_rows"], indent=2) + "\n")

    pool_inventory = {}
    for sk in sorted(skill_weights.keys()):
        pool_inventory[sk] = {
            "total": int(len(ds.skill_pools.get(sk, []))),
            "r6d_full4": int(len(pools["r6d_full4_pools"].get(sk, []))),
            "r6d_all": int(len(pools["r6d_all_pools"].get(sk, []))),
            "r6b": int(len(pools["r6b_pools"].get(sk, []))),
            "r6b_warn_onset": int(len(pools["r6b_warn_onset_pools"].get(sk, []))),
            "r6_old": int(len(pools["r6_pools"].get(sk, []))),
            "r5_dagger": int(len(pools["r5_dag_pools"].get(sk, []))),
            "base": int(len(pools["base_pools"].get(sk, []))),
        }

    runs = {}
    for p_f4 in (0.10, 0.20, 0.30):
        p_tag = int(round(p_f4 * 100))
        for n_steps in (400, 1000):
            n_batches = n_steps * 2  # grad_accum=2, batch_size=64 -> 128 draws/step
            n_draws = n_batches * 64
            _, audit, plan = src_ns["make_r6d_batches"](
                ds, pools, 64, 0.5, n_batches, args.seed + 101, skill_weights,
                r6d_full4_prob=p_f4, r6d_gen_prob=args.r6d_gen_prob, r6_old_prob=args.r6_old_prob,
                flat_onset_ratio=args.flat_onset_ratio,
            )
            plan_path = args.output_dir / f"sampling_plan_p{p_tag}_n{n_draws}.npz"
            np.savez_compressed(plan_path, **plan)
            key = f"p{p_tag}_n{n_draws}"
            summary = _summarize_plan(plan["primary_ids"], pools, ds)
            summary["flat_step_onset_draws"] = int(audit["flat_step_onset_draws"])
            summary["flat_transition_draws"] = int(audit["flat_transition_draws"])
            summary["r6b_warn_onset_explicit_draws"] = int(audit["r6b_warn_onset_explicit_draws"])
            summary["r6b_warn_onset_total_hits"] = int(audit["r6b_warn_onset_total_hits"])
            summary["nonzero_yaw_draws"] = int(audit["nonzero_yaw_draws"])
            summary["plan_npz"] = str(plan_path)
            runs[key] = summary

    report = {
        "merged_index": str(args.merged_index),
        "train_episodes": int(len(ds.episodes)),
        "total_anchors": int(ds.total),
        "skill_weights": skill_weights,
        "r6d_gen_prob": float(args.r6d_gen_prob),
        "r6_old_prob": float(args.r6_old_prob),
        "flat_onset_ratio": float(args.flat_onset_ratio),
        "sampler_seed": int(args.seed + 101),
        "pool_inventory": pool_inventory,
        "runs": runs,
    }
    out_json = args.output_dir / "sampling_precheck_10_20_30.json"
    out_json.write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps({
        "status": "SAMPLING_PRECHECK_OK",
        "train_episodes": report["train_episodes"],
        "total_anchors": report["total_anchors"],
        "pool_inventory": pool_inventory,
        "summary": {
            k: {
                "full4_draws": v["full4_draws"],
                "full4_pct": v["full4_pct"],
                "full4_unique": v["full4_unique"],
                "full4_mean_reuse": v["full4_mean_reuse"],
                "any4_pct": v["any4_pct"],
                "by_group_pct": {gk: gv["pct"] for gk, gv in v["by_group"].items()},
            }
            for k, v in runs.items()
        },
    }, indent=2))


if __name__ == "__main__":
    main()
