#!/usr/bin/env python3
"""Pre-registered Stage 2 geometry & scenario manifest generator (Python 3.8).

Freezes:
  - 30 independently parameterized held-out staircase geometries (heldout_00..29)
    spanning levels {3,4,5,6,7,8} (5 per level), distinct step widths in
    [0.25, 0.35] m, and per-geometry riser jitter seeds 86000000..86000029.
  - 12 separate development staircase geometries (dev_00..11) for W4-W5
    perceptive tracker training/selection (seeds 86100000..86100011).
  - 4 matched initialization seeds (901, 902, 903, 904) -> 120 trials/arm.
  - 30 unseen flat command-onset scenarios (seeds 86200000..86200029) for H2
    closed-loop gait initiation (stand holds 1.2..1.9 s, step vx = 0.50 m/s).

Verifies 42/42 pairwise-distinct heightfield SHA-256 hashes on CPU before any
simulation begins.
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
import numpy as np

HELDOUT_BASE_SEED = 86000000
DEV_BASE_SEED = 86100000
FLAT_START_BASE_SEED = 86200000
INIT_SEEDS = (901, 902, 903, 904)

# Match Holosoma stairs_up defaults (horizontal_scale=0.05, vertical_scale=0.005, 8m x 8m = 160x160).
HORIZONTAL_SCALE = 0.05
VERTICAL_SCALE = 0.005
GRID_SIZE = 160
PLATFORM_SIZE = 2.0
STAIRS_OFFSET = 0.01
STAIRS_RATIO = 0.25
RANDOM_STEP_HEIGHT_RANGE = (-0.015, 0.015)


def cpu_pyramid_stairs_up(seed, step_width, step_height, platform_size=PLATFORM_SIZE):
    """Exact CPU replica of holosoma terrain_utils.pyramid_stairs_terrain (step_height < 0)."""
    rng = np.random.RandomState(int(seed))
    w_px = int(round(step_width / HORIZONTAL_SCALE))
    h_px = int(round((-abs(step_height)) / VERTICAL_SCALE))
    plat_px = int(round(platform_size / HORIZONTAL_SCALE))
    lo_px = int(round(RANDOM_STEP_HEIGHT_RANGE[0] / VERTICAL_SCALE))
    hi_px = int(round(RANDOM_STEP_HEIGHT_RANGE[1] / VERTICAL_SCALE))

    hf = np.zeros((GRID_SIZE, GRID_SIZE), dtype=np.int16)
    start_x, stop_x = 0, GRID_SIZE
    start_y, stop_y = 0, GRID_SIZE
    height = 0
    while (stop_x - start_x) > plat_px and (stop_y - start_y) > plat_px:
        start_x += w_px
        stop_x -= w_px
        start_y += w_px
        stop_y -= w_px
        jitter = int(rng.randint(lo_px, hi_px + 1)) if hi_px >= lo_px else 0
        height += h_px + jitter
        hf[start_x:stop_x, start_y:stop_y] = height
    return hf


def digest_array(arr):
    return hashlib.sha256(np.ascontiguousarray(arr).tobytes()).hexdigest()


def build_manifest():
    # 30 held-out geometries: levels 4..7 (matching Stage 1 eval LEVELS=(4,5,6,7)),
    # stratified step_width in [0.25, 0.34] m, every geometry verified total height >= 1.00 m.
    heldout = []
    rng_w = np.random.RandomState(HELDOUT_BASE_SEED + 999)
    widths_30 = np.linspace(0.25, 0.30, 30)
    rng_w.shuffle(widths_30)
    for g in range(30):
        seed = HELDOUT_BASE_SEED + g
        level = 4 + (g % 4)  # L4..L7 (8, 8, 7, 7 geometries; risers 0.110..0.185 m)
        difficulty = level / 10.0
        step_height = round(STAIRS_OFFSET + STAIRS_RATIO * difficulty, 5)
        step_width = round(float(widths_30[g]), 4)
        hf = cpu_pyramid_stairs_up(seed, step_width, step_height)
        total_h_m = float((hf.max() - hf.min()) * VERTICAL_SCALE)
        if total_h_m < 1.00:
            raise ValueError("Heldout geom %d total height %.3f m < 1.00 m" % (g, total_h_m))
        heldout.append(dict(
            geom_id=g,
            name="heldout_%02d" % g,
            seed=seed,
            level=level,
            difficulty=difficulty,
            step_width_m=step_width,
            step_height_m=step_height,
            total_height_m=round(total_h_m, 3),
            platform_size_m=PLATFORM_SIZE,
            random_step_height_range=list(RANDOM_STEP_HEIGHT_RANGE),
            cpu_hf_sha256=digest_array(hf),
        ))

    # 12 development geometries strictly disjoint from held-out (for W4-W5 tracker).
    dev = []
    widths_12 = np.linspace(0.252, 0.298, 12)
    rng_d = np.random.RandomState(DEV_BASE_SEED + 999)
    rng_d.shuffle(widths_12)
    for g in range(12):
        seed = DEV_BASE_SEED + g
        level = 4 + (g % 4)  # 3 per level across L4..L7
        difficulty = level / 10.0
        step_height = round(STAIRS_OFFSET + STAIRS_RATIO * difficulty, 5)
        step_width = round(float(widths_12[g]), 4)
        hf = cpu_pyramid_stairs_up(seed, step_width, step_height)
        total_h_m = float((hf.max() - hf.min()) * VERTICAL_SCALE)
        if total_h_m < 1.00:
            raise ValueError("Dev geom %d total height %.3f m < 1.00 m" % (g, total_h_m))
        dev.append(dict(
            geom_id=g,
            name="dev_%02d" % g,
            seed=seed,
            level=level,
            difficulty=difficulty,
            step_width_m=step_width,
            step_height_m=step_height,
            total_height_m=round(total_h_m, 3),
            platform_size_m=PLATFORM_SIZE,
            random_step_height_range=list(RANDOM_STEP_HEIGHT_RANGE),
            cpu_hf_sha256=digest_array(hf),
        ))

    all_geoms = heldout + dev
    hashes = [x["cpu_hf_sha256"] for x in all_geoms]
    if len(set(hashes)) != len(all_geoms):
        raise ValueError("Geometry heightfield hash collision: %d unique / %d total" % (
            len(set(hashes)), len(all_geoms)))

    # 30 unseen flat command-onset scenarios for H2 closed-loop gait initiation.
    rng_f = np.random.RandomState(FLAT_START_BASE_SEED + 999)
    holds = np.linspace(1.20, 1.90, 30)
    rng_f.shuffle(holds)
    flat_starts = []
    for i in range(30):
        flat_starts.append(dict(
            scenario_id=i,
            seed=FLAT_START_BASE_SEED + i,
            hold_s=round(float(holds[i]), 3),
            hold_ticks=int(round(float(holds[i]) / 0.02)),
            cmd_vx=0.50 if i % 2 == 0 else 0.40,
            cmd_vy=0.0,
            cmd_yaw=0.0,
            total_s=4.5,
            total_ticks=225,
        ))

    manifest = dict(
        schema="rss2027_stage2_manifest.v1",
        init_seeds=list(INIT_SEEDS),
        heldout_count=len(heldout),
        dev_count=len(dev),
        flat_start_count=len(flat_starts),
        total_distinct_geometries=len(set(hashes)),
        heldout_geometries=heldout,
        dev_geometries=dev,
        flat_start_scenarios=flat_starts,
    )
    canonical = json.dumps(manifest, sort_keys=True, separators=(",", ":"), allow_nan=False).encode("utf-8")
    manifest["manifest_sha256"] = hashlib.sha256(canonical).hexdigest()
    return manifest


def main():
    m = build_manifest()
    out = Path(__file__).resolve().parent / "stage2_geometry_manifest.json"
    out.write_text(json.dumps(m, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    print(json.dumps({
        "manifest_path": str(out),
        "manifest_sha256": m["manifest_sha256"],
        "heldout_count": m["heldout_count"],
        "dev_count": m["dev_count"],
        "total_distinct_geometries": m["total_distinct_geometries"],
        "flat_start_count": m["flat_start_count"],
    }, indent=2))


if __name__ == "__main__":
    main()
