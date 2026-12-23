"""Run 3-GPU parallel Suite R-36 (s1.2 det_z0 and s1.25 det_z0) for dagger_r1 on InterHuman."""
from concurrent.futures import ThreadPoolExecutor
import json
import math
import os
from pathlib import Path
import shutil
import statistics
import subprocess
import sys
import tempfile

PLAN_B_DIR = Path("/data/g1_stairs_work/g1_waist_heightmap_20261201/plan_b_pointmap")
OUT_DIR = PLAN_B_DIR / "eval_shards" / "r36_detz0_s12_s125"
MERGED_OUT = PLAN_B_DIR / "waist_pm3d_sparse_dagger_r1_r36_s12_s125_detz0.json"
VARIANTS = ("cfg_step2_s1.2", "cfg_step2_s1.25")


def disk(report=False):
    data_free = shutil.disk_usage("/data/g1_stairs_work").free / 2**30
    root_free = shutil.disk_usage("/").free / 2**30
    if report:
        print(f"DISK /data={data_free:.2f}GiB /={root_free:.2f}GiB", flush=True)
    if data_free < 10.0:
        raise RuntimeError(f"/data/g1_stairs_work disk reserve reached: {data_free:.2f} GiB")
    if root_free < 3.3:
        raise RuntimeError(f"/ disk reserve reached: {root_free:.2f} GiB")
    return data_free


def read(path):
    return json.loads(Path(path).read_text())


def wilson_ci(k, n, z=1.96):
    if n <= 0:
        return [0.0, 0.0]
    p = k / n
    d = 1.0 + z * z / n
    c = (p + z * z / (2.0 * n)) / d
    h = z * math.sqrt(p * (1.0 - p) / n + z * z / (4.0 * n * n)) / d
    return [round(max(0.0, c - h), 4), round(min(1.0, c + h), 4)]


def r36_batches():
    out = []
    for idx, seed in enumerate(range(501, 513)):
        levels = (4, 5, 6) if idx % 2 == 0 else (5, 6, 7)
        vx = 0.45 if idx < 6 else 0.50
        out.append(dict(seed=seed, batch=idx, levels=levels, vx=vx))
    assert len(out) == 12
    return out


def all_specs():
    specs = []
    for variant in VARIANTS:
        for b in r36_batches():
            specs.append((variant, b))
    assert len(specs) == 24
    return specs


def run_shard(shard_idx, num_shards=3):
    disk(True)
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    specs = all_specs()
    env = dict(os.environ, CUDA_VISIBLE_DEVICES=str(shard_idx))
    for i, (variant, spec) in enumerate(specs):
        if i % num_shards != shard_idx:
            continue
        batch_file = OUT_DIR / f"{variant}_seed{spec['seed']}_b{spec['batch']}.json"
        if batch_file.is_file():
            print(f"SKIP shard={shard_idx} {batch_file.name}", flush=True)
            continue
        disk()
        print(f"START shard={shard_idx} {variant}/{spec['seed']}/{spec['batch']}", flush=True)
        with tempfile.TemporaryDirectory(prefix=f"r36d0_sh{shard_idx}_", dir=PLAN_B_DIR) as tmpd:
            out_tmp = Path(tmpd) / "result.json"
            cmd = [
                "./run_3090.sh", "python", "-u", "eval_waist_pm3d_sparse_dagger_r1.py",
                "--model", "dagger_r1",
                "--suite", "R36",
                "--variant", variant,
                "--seed", str(spec["seed"]),
                "--batch", str(spec["batch"]),
                "--num-envs", "3",
                "--vx", str(spec["vx"]),
                "--delay-substeps", "4",
                "--levels", ",".join(map(str, spec["levels"])),
                "--kp-scale", "1.0",
                "--kd-scale", "1.0",
                "--det-z0",
                "--output", str(out_tmp),
            ]
            subprocess.run(cmd, cwd=PLAN_B_DIR, env=env, check=True, timeout=1200)
            run = json.loads(out_tmp.read_text())
        assert run["model_tag"] == "dagger_r1" and run["det_z0"] is True
        assert run["capture_pose_unavailable"] == [0, 0, 0]
        assert run["exact_capture_tick_matches"] == run["tracker_capture_updates"]
        replans = [ep["replans"] for ep in run["episodes"].values()]
        assert all(replans) and sorted(replans) == sorted(run["zero_denoise_calls"])
        for ep in run["episodes"].values():
            assert abs(ep["lead_in_m"] - 2.0) < 0.002
        batch_file.write_text(json.dumps(run, indent=2) + "\n")
        print(f"DONE shard={shard_idx} {batch_file.name}", flush=True)


def main():
    disk(True)
    with ThreadPoolExecutor(max_workers=3) as pool:
        futs = [pool.submit(run_shard, g, 3) for g in range(3)]
        for f in futs:
            f.result()

    runs = {}
    summary = {}
    for variant in VARIANTS:
        eps = []
        for spec in r36_batches():
            batch_file = OUT_DIR / f"{variant}_seed{spec['seed']}_b{spec['batch']}.json"
            run = read(batch_file)
            key = f"dagger_r1/{variant}/nominal_det_z0/{spec['seed']}/{spec['batch']}"
            runs[key] = run
            eps.extend(run["episodes"].values())
        assert len(eps) == 36
        passes = sum(1 for r in eps if r["stair_criterion"])
        one_t = sum(r.get("one_step_transitions", 0) for r in eps)
        tot_t = sum(r.get("total_climb_transitions", 0) for r in eps)
        all_clean = sum(
            1 for r in eps
            if r["stair_criterion"] and r.get("total_climb_transitions", 0) >= 8 and r.get("one_step_per_stair_ratio") == 1.0
        )
        mean_dz = statistics.mean(r["dz_m"] for r in eps)
        scuffs = sum(r.get("swing_riser_scuff_count", 0) for r in eps)
        summary[variant] = dict(
            model="dagger_r1",
            variant=variant,
            condition="nominal_det_z0",
            episodes=36,
            passes=passes,
            pass_rate=round(passes / 36.0, 4),
            pass_ci95=wilson_ci(passes, 36),
            mean_dz_m=round(mean_dz, 4),
            one_step_per_stair_ratio=round(one_t / tot_t, 4) if tot_t else None,
            one_step_transitions=one_t,
            total_climb_transitions=tot_t,
            all_one_step_passes=all_clean,
            all_one_step_rate=round(all_clean / 36.0, 4),
            all_one_step_ci95=wilson_ci(all_clean, 36),
            scuff_count=scuffs,
        )

    out = dict(
        model="waist_pm3d_sparse_dagger_r1",
        condition="nominal_det_z0",
        runs=runs,
        summary=summary,
        complete=len(runs) == 24,
        pose_unavailable=sum(sum(r["capture_pose_unavailable"]) for r in runs.values()),
        data_free_gib=disk(True),
        root_free_gib=round(shutil.disk_usage("/").free / 2**30, 4),
    )
    MERGED_OUT.write_text(json.dumps(out, indent=2) + "\n")
    print("MERGED_OK:", json.dumps(summary, indent=2), flush=True)


if __name__ == "__main__":
    main()
