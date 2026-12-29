#!/usr/bin/env python3
"""R8-v2 collection scenes (Hermes 0).

Stair-down tiles are extended from 16 m to 22 m by adding a 3 m platform at
each end while preserving the original descent profile; row step becomes 24 m.
requests(job) returns raw [T,3] float32 requests; rt_collect applies the
per-lane train-turn yaw signs.  Native terrains are left to bc_native.
"""
from __future__ import annotations

import types

import numpy as np

import bc_native
import bc_scene

DT = 0.02
FULL_STICK_MPS = 0.55
TURN_EXTRA_TICKS = 200
STRAIGHT_LONG_EXTRA_TICKS = 300
LONG_BACK_MIN_M = 4.0
LONG_BACK_MAX_M = 6.0

# R8-v2 stair tile extension (never mutate bc_scene's module constants).
TOP_PAD_M = 3.0
BOTTOM_PAD_M = 3.0
TOP_PAD_ROWS = int(round(TOP_PAD_M / bc_scene.HS))
BOTTOM_PAD_ROWS = int(round(BOTTOM_PAD_M / bc_scene.HS))
TILE_LENGTH_M = bc_scene.TILE_LENGTH_M + TOP_PAD_M + BOTTOM_PAD_M
TILE_LENGTH_CELLS = bc_scene.TILE_LENGTH_CELLS + TOP_PAD_ROWS + BOTTOM_PAD_ROWS
ROW_STEP_M = TILE_LENGTH_M + 2.0
# Only the leading pad shifts the two boundaries of the original descent.
STAIR_START_ROW = bc_scene.STAIR_START_ROW + TOP_PAD_ROWS
STAIR_END_ROW = bc_scene.STAIR_END_ROW + TOP_PAD_ROWS
STAIR_START_M = STAIR_START_ROW * bc_scene.HS
STAIR_END_M = STAIR_END_ROW * bc_scene.HS
LOWER_LANDING_M = TILE_LENGTH_M - STAIR_END_M

SCENARIOS = (
    "straight", "turn", "flat", "stairs_up", "gap", "slopes",
    "low_platforms", "stepping_stones_columns",
)

# The collector's 2 ms physics substeps: substeps 5 is nominally 25 ms in the
# old 5 ms paper unit but is 13 physical ticks = 26 ms in this simulator.
PHYSICS_SUBSTEP_MS = 2.0
ACTUAL_DELAY_TICKS = {4: 10, 5: 13, 6: 15}
ACTUAL_DELAY_MS = {4: 20.0, 5: 26.0, 6: 30.0}

# Each batch owns its seed, independent of iteration order. The two nominal
# downstairs jobs are already collected. The first two DR jobs on each native
# terrain keep their old seeds and settings for the pilot.
# Entries are (seed, variant, delay_substeps, dr, n).
TRAIN_PLAN = {
    "straight": (
        (82710000, "normal", 6, False, 32),
        (82711000, "long", 4, True, 32),
    ),
    "turn": (
        (82714000, "normal", 6, False, 32),
        (82715000, "normal", 5, True, 32),
    ),
    "flat": (
        (82718000, "normal", 6, True, 32),
        (82719000, "long", 5, True, 32),
        (82720000, "cycle", 4, True, 32),
        (82731000, "normal", 6, False, 16),
    ),
    "stairs_up": (
        (82721000, "normal", 6, True, 16),
        (82722000, "normal", 6, True, 16),
        (82732000, "normal", 5, True, 16),
        (82733000, "normal", 5, True, 16),
        (82734000, "normal", 4, True, 16),
        (82735000, "normal", 6, False, 16),
    ),
    "gap": (
        (82723000, "normal", 6, True, 16),
        (82724000, "normal", 5, True, 16),
        (82736000, "normal", 6, True, 16),
        (82737000, "normal", 5, True, 16),
        (82738000, "normal", 4, True, 16),
        (82739000, "normal", 6, False, 16),
    ),
    "slopes": (
        (82725000, "normal", 6, True, 16),
        (82726000, "normal", 5, True, 16),
        (82740000, "normal", 6, True, 16),
        (82741000, "normal", 5, True, 16),
        (82742000, "normal", 4, True, 16),
        (82743000, "normal", 6, False, 16),
    ),
    "low_platforms": (
        (82727000, "normal", 6, True, 16),
        (82728000, "normal", 4, True, 16),
        (82744000, "normal", 6, True, 16),
        (82745000, "normal", 5, True, 16),
        (82746000, "normal", 4, True, 16),
        (82747000, "normal", 6, False, 16),
    ),
    "stepping_stones_columns": (
        (82729000, "normal", 6, True, 16),
        (82730000, "normal", 4, True, 16),
        (82748000, "normal", 6, True, 16),
        (82749000, "normal", 5, True, 16),
        (82750000, "normal", 4, True, 16),
        (82751000, "normal", 6, False, 16),
    ),
}
VAL_PLAN = {
    "straight": ((82810000, "normal", 6, False, 16),),
    "turn": ((82811000, "normal", 6, False, 16),),
    "flat": ((82812000, "normal", 6, False, 16),),
    "stairs_up": ((82813000, "normal", 6, False, 8),),
    "gap": ((82814000, "normal", 6, False, 8),),
    "slopes": ((82815000, "normal", 6, False, 8),),
    "low_platforms": ((82816000, "normal", 6, False, 8),),
    "stepping_stones_columns": ((82817000, "normal", 6, False, 8),),
}


def jobs() -> list[dict]:
    return [
        dict(seed=seed, scenario=scenario, split=split, n=n, variant=variant,
             delay_substeps=delay_substeps, dr=dr)
        for split, plan in (("train", TRAIN_PLAN), ("val", VAL_PLAN))
        for scenario in SCENARIOS
        for seed, variant, delay_substeps, dr, n in plan[scenario]
    ]


# ---------------------------------------------------------------------------
# Requests


def _flat_train_request(seed: int, variant: str) -> np.ndarray:
    """2-3 go-stop-go cycles with 30-35% sustained-zero time after go starts.

    Leading zeros (40/45/50 ticks for normal/long/cycle) cover startup and
    match the old flat k40-50 first-nonzero window.  Start and every restart
    use .30-.55 ramps.  The first stop is a direct .55 -> 0 brake; the second
    has a .50/.40/.30 release.  Manual turns alternate -0.30/+0.30;
    rt_collect still multiplies lane yaw signs.  The 30-35% sustained-zero
    fraction excludes the leading prefix from the numerator but includes the
    full request length in the denominator.
    """
    config = {
        "normal": (2, 0.330, 20, (60, 106), 40),
        "long": (3, 0.325, 30, (50, 101), 45),
        "cycle": (3, 0.335, 25, (55, 111), 50),
    }[variant]
    cycles, target_zero_fraction, turn_ticks, (stop_lo, stop_hi), lead_ticks = config
    rng = np.random.default_rng(int(seed) + 9001)
    stops = [int(rng.integers(stop_lo, stop_hi)) for _ in range(cycles)]
    total_zero = sum(stops)
    total_ticks = int(round(total_zero / target_zero_fraction))
    nonzero = total_ticks - lead_ticks - total_zero
    if nonzero <= 0:
        raise ValueError("flat schedule has insufficient nonzero ticks")
    ramp = (0.30, 0.35, 0.40, 0.45, 0.50, 0.55)
    release = (0.50, 0.40, 0.30)
    ramp_ticks = 2
    release_ticks = 2
    go_count = cycles + 1
    rampdown_stops = [i for i in range(cycles) if i % 2 == 1]
    base_nonzero = (
        go_count * (len(ramp) * ramp_ticks + turn_ticks)
        + len(rampdown_stops) * len(release) * release_ticks
    )
    if nonzero < base_nonzero:
        raise ValueError("flat schedule has insufficient nonzero ticks")
    extra = nonzero - base_nonzero
    per_go, remainder = divmod(extra, go_count)
    # Leading zero command includes the startup/enabling segment.  The
    # sustained-zero ratio excludes this prefix but keeps it in the denominator.
    rows: list[list[float]] = [[0.0, 0.0, 0.0]] * lead_ticks
    for g in range(go_count):
        for vx in ramp:
            rows.extend([[vx, 0.0, 0.0]] * ramp_ticks)
        yaw = -0.30 if g % 2 == 0 else 0.30
        rows.extend([[FULL_STICK_MPS, 0.0, yaw]] * turn_ticks)
        rows.extend([[FULL_STICK_MPS, 0.0, 0.0]] * (per_go + (remainder if g == go_count - 1 else 0)))
        if g < cycles:
            if g in rampdown_stops:
                for vx in release:
                    rows.extend([[vx, 0.0, 0.0]] * release_ticks)
            rows.extend([[0.0, 0.0, 0.0]] * stops[g])
    out = np.asarray(rows, dtype=np.float32)
    assert out.shape == (total_ticks, 3), (out.shape, total_ticks)
    return out


def _extend_tail(base: np.ndarray, extra_ticks: int) -> np.ndarray:
    tail = np.repeat(base[-1:], int(extra_ticks), axis=0)
    return np.vstack((base, tail)).astype(np.float32, copy=False)


def requests(job: dict) -> np.ndarray:
    scenario = job["scenario"]
    variant = job["variant"]
    split = job["split"]
    if scenario == "straight":
        base = np.asarray(bc_scene.requests("straight"), dtype=np.float32)
        if variant == "normal":
            return base.copy()
        if variant == "long":
            return _extend_tail(base, STRAIGHT_LONG_EXTRA_TICKS)
        raise ValueError(f"unsupported straight variant {variant!r}")
    if scenario == "turn":
        if variant != "normal":
            raise ValueError(f"unsupported turn variant {variant!r}")
        base = np.asarray(bc_scene.requests("turn"), dtype=np.float32)
        return _extend_tail(base, TURN_EXTRA_TICKS)
    if scenario == "flat":
        if split == "val":
            if variant != "normal":
                raise ValueError(f"unsupported val flat variant {variant!r}")
            return np.asarray(bc_scene.requests("turn"), dtype=np.float32).copy()
        if variant in ("normal", "long", "cycle"):
            return _flat_train_request(int(job["seed"]), variant)
        raise ValueError(f"unsupported flat variant {variant!r}")
    if scenario in bc_native.NONFLAT_SCENARIOS:
        if variant != "normal":
            raise ValueError(f"unsupported native variant {variant!r}")
        return np.asarray(bc_native.requests_for(scenario), dtype=np.float32).copy()
    raise ValueError(f"unsupported scenario {scenario!r}")


# ---------------------------------------------------------------------------
# Extended 22 m stair terrain installation


def _tile_v2(tu, cfg, row, col, level, terrain_seed, noise_seed, index,
             straight_back, turn_extra):
    """Reuse bc_scene._tile's original 16 m profile, then pad 3 m each end."""
    old_heights, old_rec = bc_scene._tile(
        tu, cfg, row, col, level, terrain_seed, noise_seed, index,
        straight_back, turn_extra,
    )
    old_heights = np.asarray(old_heights)
    top = int(old_heights[0, 0])
    bottom = int(old_heights[-1, 0])
    pad_top = np.full((TOP_PAD_ROWS, bc_scene.TILE_WIDTH_CELLS), top, dtype=old_heights.dtype)
    pad_bottom = np.full((BOTTOM_PAD_ROWS, bc_scene.TILE_WIDTH_CELLS), bottom, dtype=old_heights.dtype)
    heights = np.concatenate([pad_top, old_heights, pad_bottom], axis=0)
    centerline = heights[:, 80]
    drops = np.flatnonzero(np.diff(centerline) < 0)
    if len(drops) == 0:
        raise ValueError("extended stair tile has no descending step")
    edges_local = (drops * bc_scene.HS).astype(float)
    row_x0 = row * ROW_STEP_M
    riser_x_world = (row_x0 + edges_local).round(5)
    spawn_y = col * bc_scene.COL_STEP_M + bc_scene.COL_CENTER_M
    spawn_x = row_x0 + float(edges_local[0]) - straight_back
    spawn = [float(spawn_x), float(spawn_y), float(top * bc_scene.VS)]
    stair_section = centerline[STAIR_START_ROW:STAIR_END_ROW]
    rec = dict(old_rec)
    rec.update(
        row=int(row),
        col=int(col),
        level=int(level),
        seed=int(terrain_seed),
        noise_seed=int(noise_seed),
        spawn=spawn,
        riser_x=riser_x_world.tolist(),
        drops_m=((-np.diff(centerline)[drops]) * bc_scene.VS).round(5).tolist(),
        top_m=float(top * bc_scene.VS),
        range_m=float(straight_back),
        straight_back_m=float(straight_back),
        turn_extra_m=float(turn_extra),
        original_extended_sha=old_rec.get("extended_sha"),
        extended_sha=bc_scene._digest(heights),
        centerline_sha=bc_scene._digest(centerline),
        stair_section_sha=bc_scene._digest(stair_section),
        descent_sha=bc_scene._digest(stair_section),
        tile_length_m=float(TILE_LENGTH_M),
        row_step_m=float(ROW_STEP_M),
        tile_length_cells=int(TILE_LENGTH_CELLS),
        upper_platform_m=float(STAIR_START_M),
        stair_start_m=float(STAIR_START_M),
        stair_end_m=float(STAIR_END_M),
        lower_landing_m=float(LOWER_LANDING_M),
        pad_top_m=float(TOP_PAD_M),
        pad_bottom_m=float(BOTTOM_PAD_M),
        x_shift_m=float(TOP_PAD_M),
    )
    rec["stair_section_preserved"] = bool(
        rec["stair_section_sha"] == old_rec.get("stair_section_sha")
    )
    return heights, rec


def install(n, seed, scenario):
    """Install 22 m extended stair-down terrains; native terrains untouched."""
    n = bc_scene._validate_n(n)
    scenario = bc_scene._scenario(scenario)  # only straight/turn; reject native
    seed = int(seed)
    layout = bc_scene._layout(n, seed, scenario)
    rows = n // 8
    from holosoma.simulator.shared.terrain import Terrain, terrain_utils

    def populate(self):
        self.r7_specs = []
        seen_centers = set()
        for i, (
            row, col, level, terrain_seed, noise_seed, straight_back, turn_extra,
        ) in enumerate(layout):
            heights, rec = _tile_v2(
                terrain_utils, self._cfg, row, col, level, terrain_seed,
                noise_seed, i, straight_back, turn_extra,
            )
            if rec["centerline_sha"] in seen_centers:
                raise RuntimeError("duplicate extended terrain profile generated")
            seen_centers.add(rec["centerline_sha"])
            tile = types.SimpleNamespace(
                height_field_raw=heights,
                horizontal_scale=bc_scene.HS,
                vertical_scale=bc_scene.VS,
            )
            self.add_terrain_to_map(tile, int(row), int(col))
            self._env_origins[row, col] = rec["spawn"]
            self._terrain_type_grid[row, col] = 0
            self.r7_specs.append(rec)
        assert len(self.r7_specs) == n
        print("PROFILES", len(seen_centers), n)

    Terrain.curriculum_terrain = populate
    return dict(
        n=n, seed=seed, scenario=scenario, rows=rows, cols=8,
        tile_length_m=float(TILE_LENGTH_M), row_step_m=float(ROW_STEP_M),
        stair_start_m=float(STAIR_START_M), stair_end_m=float(STAIR_END_M),
        lower_landing_m=float(LOWER_LANDING_M),
    )


# ---------------------------------------------------------------------------
# Placement


def place(sim, terrain, job: dict) -> dict:
    scenario = job["scenario"]
    if scenario in ("straight", "turn"):
        if scenario == "straight" and job["variant"] == "long":
            holder = getattr(terrain, "terrain", terrain)
            specs = holder.r7_specs
            if len(specs) != int(job["n"]):
                raise ValueError(f"terrain specs {len(specs)} != job n {job['n']}")
            backs = np.linspace(LONG_BACK_MIN_M, LONG_BACK_MAX_M, len(specs))
            for spec, back in zip(specs, backs):
                spec["straight_back_m"] = float(back)
            rec = dict(bc_scene.place(sim, terrain, scenario, split=job["split"]))
            for spec, back, xy in zip(specs, backs, rec["xy"]):
                spec["spawn"][0] = float(xy[0])
                spec["range_m"] = float(back)
            rec["variant"] = "long"
            rec["straight_back_m"] = [float(v) for v in backs]
            return rec
        if job["variant"] != "normal":
            raise ValueError(f"unsupported {scenario} placement variant {job['variant']!r}")
        return dict(bc_scene.place(sim, terrain, scenario, split=job["split"]))
    if scenario not in bc_native.SCENARIOS:
        raise ValueError(f"unsupported scenario {scenario!r}")
    # Preserve native eval placement exactly (bc_native.Native.place).
    stub = object.__new__(bc_native.Native)
    stub.terrain = scenario
    stub.motion = bc_native.motion_scenario(scenario)
    return stub.place(sim, terrain)


__all__ = [
    "SCENARIOS", "TRAIN_PLAN", "VAL_PLAN", "TILE_LENGTH_M", "ROW_STEP_M",
    "ACTUAL_DELAY_TICKS", "ACTUAL_DELAY_MS", "jobs", "requests", "install",
    "place",
]
