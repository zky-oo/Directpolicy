"""Run paired pre-create-friction + 500 Hz onboard_r2 closed-loop eval suite for one model."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import time

PYBIN = "/data/g1_stairs_work/hsgym/bin/python3"
RUN_SH = "/data/g1_stairs_work/multiskill_20261206/scripts/run_3090_data.sh"
EVAL_SCRIPT = "/data/g1_stairs_work/r6_allterrain_20261219/r6d/scripts/eval_r6d_onboard.py"
MERGED_INDEX = Path("/data/g1_stairs_work/r6_allterrain_20261219/r6d/datasets/r6d_merged_index.json")

# Fresh non-training seeds for all 7 terrains
TERRAIN_SEEDS = {
    "flat": 61221101,
    "stairs_down": 61221102,
    "stairs_up": 61221103,
    "slopes": 61221104,
    "gap": 61221105,
    "low_platforms": 61221106,
    "stepping_stones_columns": 61221107,
}
ALL7 = list(TERRAIN_SEEDS.keys())

CONDS = [
    ("nom_d4_20ms", dict(d=4, gs=1.00, gd=0.85, ml=1.00, mr=1.00, cfg_mode="off", cfg_scale=1.0, terrains=ALL7)),
    ("nom_d6_30ms", dict(d=6, gs=1.00, gd=0.85, ml=1.00, mr=1.00, cfg_mode="off", cfg_scale=1.0, terrains=ALL7)),
    ("lowfric_asym_d6_30ms", dict(d=6, gs=0.65, gd=0.50, ml=0.55, mr=0.70, cfg_mode="off", cfg_scale=1.0, terrains=ALL7)),
    ("lowfric_asym_d4_20ms", dict(d=4, gs=0.65, gd=0.50, ml=0.55, mr=0.70, cfg_mode="off", cfg_scale=1.0, terrains=ALL7)),
    ("cfg_d6_30ms", dict(d=6, gs=1.00, gd=0.85, ml=1.00, mr=1.00, cfg_mode="cfg_step2", cfg_scale=1.25, terrains=["flat", "stairs_down"])),
]


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--tag", required=True)
    ap.add_argument("--checkpoint", type=Path, required=True)
    ap.add_argument("--output", type=Path, required=True)
    ap.add_argument("--gpu", type=str, required=True, choices=("0", "2"))
    ap.add_argument("--num-envs", type=int, default=16)
    ap.add_argument("--conds", type=str, default="")
    ap.add_argument("--seed-base", type=int, default=61221101)
    args = ap.parse_args()

    terrain_seeds = {t: int(args.seed_base) + i for i, t in enumerate(ALL7)}
    # Verify fresh eval seeds never collide with training index
    idx = json.loads(MERGED_INDEX.read_text())
    used = {int(r.get("terrain_seed", -1)) for r in idx.values()}
    overlap = sorted(set(terrain_seeds.values()) & used)
    assert not overlap, f"Eval seed collision with training index: {overlap}"
    if int(args.seed_base) != 61221101:
        prev_eval = set(range(61221101, 61221108))
        assert not (set(terrain_seeds.values()) & prev_eval), "Collision with previous eval seeds!"

    ckpt_path = args.checkpoint.resolve()
    assert ckpt_path.is_file(), f"Missing checkpoint: {ckpt_path}"
    expected_sha = sha256_file(ckpt_path)
    args.output.mkdir(parents=True, exist_ok=True)
    wanted = set(args.conds.split(",")) if args.conds else {c[0] for c in CONDS}

    env = dict(os.environ)
    env["CUDA_VISIBLE_DEVICES"] = args.gpu

    suite_out = {
        "tag": args.tag,
        "checkpoint": str(ckpt_path),
        "expected_ckpt_sha256": expected_sha,
        "gpu": args.gpu,
        "num_envs": args.num_envs,
        "terrain_seeds": terrain_seeds,
        "conditions": {},
    }

    t_start = time.time()
    for cname, spec in CONDS:
        if cname not in wanted:
            continue
        cond_dir = args.output / cname
        cond_dir.mkdir(parents=True, exist_ok=True)
        cond_res = {}
        tot_pass = 0
        tot_surv = 0
        tot_eps = 0
        for terrain in spec["terrains"]:
            out_dir = cond_dir / terrain
            res_file = out_dir / "result.json"
            if res_file.is_file():
                r = json.loads(res_file.read_text())
                assert r["actual_ckpt_sha256"] == expected_sha, f"SHA mismatch in cached {res_file}"
            else:
                out_dir.mkdir(parents=True, exist_ok=True)
                cmd = [
                    "bash", RUN_SH, PYBIN, EVAL_SCRIPT, "--worker",
                    "--checkpoint", str(ckpt_path),
                    "--output", str(out_dir),
                    "--terrain", terrain,
                    "--delay-substeps", str(spec["d"]),
                    "--num-envs", str(args.num_envs),
                    "--static", str(spec["gs"]),
                    "--dynamic", str(spec["gd"]),
                    "--foot-mu-left", str(spec["ml"]),
                    "--foot-mu-right", str(spec["mr"]),
                    "--seed", str(terrain_seeds[terrain]),
                    "--cfg-mode", spec["cfg_mode"],
                    "--cfg-scale", str(spec["cfg_scale"]),
                    "--noisy-depth",
                ]
                if terrain == "stepping_stones_columns":
                    cmd.extend(["--levels", "1,2,3,4,5,6"])
                t0 = time.time()
                log_path = out_dir / "run.log"
                with log_path.open("w") as lf:
                    subprocess.run(cmd, env=env, stdout=lf, stderr=subprocess.STDOUT, check=True)
                r = json.loads(res_file.read_text())
                r["elapsed_s"] = round(time.time() - t0, 2)
                res_file.write_text(json.dumps(r, indent=2) + "\n")

            # Fail-closed verification on every batch
            assert r["actual_ckpt_sha256"] == expected_sha, (terrain, r["actual_ckpt_sha256"], expected_sha)
            assert r["friction_injection_mode"] == "precreate_asset_rigid_shape_properties"
            assert r["foot_mu_left_readback_eq_precreate"] and r["foot_mu_right_readback_eq_precreate"]
            assert r["non_foot_max_diff"] == 0.0
            assert r["ground_static_readback"] + 1e-9 >= r["ground_dynamic_readback"] > 0.0
            assert abs(r["ground_static_readback"] - spec["gs"]) < 1e-5
            assert abs(r["ground_dynamic_readback"] - spec["gd"]) < 1e-5
            assert r["onboard_harness"] is True

            cond_res[terrain] = {k: v for k, v in r.items() if k != "rows"}
            tot_pass += int(r["passed"])
            tot_surv += int(r["survived"])
            tot_eps += int(r["episodes"])
            print(f"[{args.tag}|{cname}|{terrain}] pass={r['passed']}/{r['episodes']} surv={r['survived']} d={r['delay_ms']}ms fric=({r['ground_static_readback']}/{r['ground_dynamic_readback']}|L={spec['ml']},R={spec['mr']}) vx_rmse={r['vx_rmse']}", flush=True)

        suite_out["conditions"][cname] = {
            "spec": spec,
            "total_passed": tot_pass,
            "total_survived": tot_surv,
            "total_episodes": tot_eps,
            "pass_rate": round(tot_pass / max(1, tot_eps), 4),
            "by_terrain": cond_res,
        }
        (args.output / "suite_summary.json").write_text(json.dumps(suite_out, indent=2) + "\n")

    suite_out["total_elapsed_s"] = round(time.time() - t_start, 2)
    (args.output / "suite_summary.json").write_text(json.dumps(suite_out, indent=2) + "\n")
    print(f"EVAL_SUITE_DONE {args.tag} elapsed={suite_out['total_elapsed_s']}s", flush=True)


if __name__ == "__main__":
    main()
