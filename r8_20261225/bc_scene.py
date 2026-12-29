"""R8 BC collection scenes: fresh teacher-only stairs, straight and turn/stop.

Distances are measured relative to the first riser and deliberately crossed
with the four stair levels (2/4/6/8).  The module imports simulator/Torch only
when their helpers are called.
"""
from __future__ import annotations

import hashlib
import json
import types
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
R7_DIR = HERE.parent / "r7_review_20261225"
OLD_COMMAND_DIR = R7_DIR

HS = 0.05
VS = 0.005
TILE_LENGTH_M = 16.0          # 320 cells, the reviewed 16 x 8 m stair tile
TILE_WIDTH_M = 8.0            # 160 cells
TILE_LENGTH_CELLS = 320
TILE_WIDTH_CELLS = 160
ROW_STEP_M = 18.0             # 16 m tile + 2 m physical gap
COL_STEP_M = 10.0             # 8 m tile + 2 m physical gap
COL_CENTER_M = 4.0
NATIVE_STAIR_START_ROW = 80
OLD_STAIR_START_ROW = 240     # 12 m in the reviewed 16 m tile
STAIR_SHIFT_CELLS = 100       # move the whole descent 5 m toward smaller x
STAIR_SHIFT_M = STAIR_SHIFT_CELLS * HS
STAIR_START_ROW = OLD_STAIR_START_ROW - STAIR_SHIFT_CELLS  # 140 = 7.0 m
STAIR_ROWS = TILE_WIDTH_CELLS - NATIVE_STAIR_START_ROW      # 80 rows = 4.0 m
STAIR_END_ROW = STAIR_START_ROW + STAIR_ROWS               # 220 = 11.0 m
LOWER_LANDING_ROWS = TILE_LENGTH_CELLS - STAIR_END_ROW     # 100 rows = 5.0 m
STRAIGHT_BACK_MIN_M = 1.6
STRAIGHT_BACK_MAX_M = 2.7
TURN_EXTRA_MIN_M = 0.05
TURN_EXTRA_MAX_M = 0.45
STRAIGHT_TICKS = 740
STRAIGHT_START_TICK = 30
TURN_TICKS = 793
TURN_START_TICK = 460
FULL_STICK_MPS = 0.55
OLD_STOP_SHA256 = "d749800b9edb14753634eca187e14e7177d9ea7c3660602ff07bfe7e12110860"

# One simple blacklist replacing the earlier hashed-seed ranges.  New terrain
# seeds are seed+1+i and sensor/noise seeds seed+11+i, matching R7 conventions.
OLD_ACCEPTANCE_LO = 72520000
OLD_ACCEPTANCE_HI = 72521000
LEVELS_BY_COL = (2, 4, 6, 8, 8, 6, 4, 2)


def _scenario(scenario):
    if scenario not in ("straight", "turn"):
        raise ValueError("scenario must be 'straight' or 'turn', got %r" % (scenario,))
    return scenario


def _validate_n(n):
    n = int(n)
    if n < 8 or n % 8:
        raise ValueError("n must be a positive multiple of 8 (8/16/32), got %r" % (n,))
    return n


def yaw_signs(motion, n, split):
    """Signed yaw convention for training turns; all other cases are +1.

    Only training-split turn motion gets alternating signs on odd zero-based
    lanes: [+1, -1, +1, -1, ...].  Validation and every other motion/split
    retain the original +1 request template.
    """
    count = int(n)
    if count < 0:
        raise ValueError("n must be non-negative")
    signs = np.ones(count, dtype=np.float32)
    if split == "train" and motion == "turn":
        signs[1::2] = np.float32(-1.0)
    return signs


def _layout(n, seed, scenario):
    """Row-major n//8 x 8 layout with level/distance crossing.

    Levels are palindromic across the 8 columns, while straight/turn distances
    increase continuously with lane index.  Each level therefore receives both
    a near and a far standoff in every row.
    """
    n = _validate_n(n)
    scenario = _scenario(scenario)
    base = int(seed)
    if base < 0:
        raise ValueError("seed must be non-negative")
    specs = []
    for i in range(n):
        row, col = i // 8, i % 8
        frac = i / float(n - 1)
        straight_back = STRAIGHT_BACK_MIN_M + (STRAIGHT_BACK_MAX_M - STRAIGHT_BACK_MIN_M) * frac
        turn_extra = TURN_EXTRA_MIN_M + (TURN_EXTRA_MAX_M - TURN_EXTRA_MIN_M) * frac
        terrain_seed = base + 1 + i
        noise_seed = base + 11 + i
        for value in (terrain_seed, noise_seed):
            if OLD_ACCEPTANCE_LO <= value < OLD_ACCEPTANCE_HI:
                raise ValueError(
                    "seed %d (derived %d) overlaps old acceptance 72520xxx" % (base, value)
                )
        specs.append(
            (
                row,
                col,
                LEVELS_BY_COL[col],
                terrain_seed,
                noise_seed,
                straight_back,
                turn_extra,
            )
        )
    assert len(specs) == n and len({s[3] for s in specs}) == n
    return specs


def _hill(tu, cfg, seed, level):
    """Same generator as R7 tiles.hill; preserves caller's RNG state."""
    state = np.random.get_state()
    try:
        np.random.seed(int(seed))
        hf = tu.SubTerrain(
            "terrain", width=160, length=160, horizontal_scale=HS, vertical_scale=VS
        )
        depth = np.random.uniform(*cfg.step_width_range)
        tu.pyramid_stairs_terrain(
            hf,
            step_width=depth,
            step_height=cfg.stairs_offset + cfg.stairs_ratio * int(level) / 10.0,
            platform_size=cfg.platform_size,
            random_step_height_range=tuple(cfg.random_step_height_range),
        )
        return hf.height_field_raw, float(depth)
    finally:
        np.random.set_state(state)


def _digest(array):
    return hashlib.sha256(np.ascontiguousarray(array).tobytes()).hexdigest()


def _tile(
    tu,
    cfg,
    row,
    col,
    level,
    terrain_seed,
    noise_seed,
    index,
    straight_back,
    turn_extra,
):
    native, requested_step_width = _hill(tu, cfg, terrain_seed, level)
    native = np.asarray(native)
    assert native.shape == (TILE_WIDTH_CELLS, TILE_WIDTH_CELLS), native.shape
    top = int(native[80, 80])
    heights = np.full((TILE_LENGTH_CELLS, TILE_WIDTH_CELLS), top, dtype=np.int16)
    heights[STAIR_START_ROW:STAIR_END_ROW] = native[NATIVE_STAIR_START_ROW:]
    heights[STAIR_END_ROW:] = native[-1:]
    centerline = heights[:, 80]
    stair_centerline = centerline[STAIR_START_ROW:STAIR_END_ROW]
    drops = np.flatnonzero(np.diff(centerline) < 0)
    if len(drops) == 0:
        raise ValueError("generated stair tile has no descending step")
    edges_local = (drops * HS).astype(float)
    row_x0 = row * ROW_STEP_M
    riser_x_world = (row_x0 + edges_local).round(5)
    spawn_y = col * COL_STEP_M + COL_CENTER_M
    spawn_x = row_x0 + float(edges_local[0]) - straight_back
    spawn = [float(spawn_x), float(spawn_y), float(top * VS)]
    record = dict(
        index=int(index),
        row=int(row),
        col=int(col),
        level=int(level),
        seed=int(terrain_seed),
        noise_seed=int(noise_seed),
        requested_step_width_m=float(requested_step_width),
        spawn=spawn,
        riser_x=riser_x_world.tolist(),
        drops_m=((-np.diff(centerline)[drops]) * VS).round(5).tolist(),
        top_m=float(top * VS),
        range_m=float(straight_back),
        straight_back_m=float(straight_back),
        turn_extra_m=float(turn_extra),
        native_sha=_digest(native),
        extended_sha=_digest(heights),
        centerline_sha=_digest(centerline),
        stair_section_sha=_digest(stair_centerline),
        descent_sha=_digest(stair_centerline),
    )
    return heights, record


def install(n, seed, scenario):
    """Install n fresh stair terrains only; cache trimming is owned by prime."""
    n = _validate_n(n)
    scenario = _scenario(scenario)
    seed = int(seed)
    layout = _layout(n, seed, scenario)
    rows = n // 8
    from holosoma.simulator.shared.terrain import Terrain, terrain_utils

    def populate(self):
        self.r7_specs = []
        seen_centers = set()
        for i, (
            row,
            col,
            level,
            terrain_seed,
            noise_seed,
            straight_back,
            turn_extra,
        ) in enumerate(layout):
            heights, rec = _tile(
                terrain_utils,
                self._cfg,
                row,
                col,
                level,
                terrain_seed,
                noise_seed,
                i,
                straight_back,
                turn_extra,
            )
            if rec["centerline_sha"] in seen_centers:
                raise RuntimeError("duplicate terrain profile generated")
            seen_centers.add(rec["centerline_sha"])
            tile = types.SimpleNamespace(
                height_field_raw=heights, horizontal_scale=HS, vertical_scale=VS
            )
            self.add_terrain_to_map(tile, int(row), int(col))
            self._env_origins[row, col] = rec["spawn"]
            self._terrain_type_grid[row, col] = 0
            self.r7_specs.append(rec)
        assert len(self.r7_specs) == n
        print("PROFILES", len(seen_centers), n)

    Terrain.curriculum_terrain = populate
    return dict(n=n, seed=seed, scenario=scenario, rows=rows, cols=8)


def load_stop(npz_path, meta_path):
    """Read and SHA-verify the original stop command from R7-v2/R7 files."""
    meta = json.loads(Path(meta_path).read_bytes())
    saved = meta.get("sha256_le_float32", {}).get("stop")
    if saved != OLD_STOP_SHA256:
        raise ValueError("metadata stop SHA mismatch: %r" % (saved,))
    with np.load(npz_path) as z:
        x = np.asarray(z["stop"], dtype=np.float32)
    if x.shape != (TURN_TICKS, 3):
        raise ValueError("old stop commands must have shape %s, got %s" % ((TURN_TICKS, 3), x.shape))
    actual = hashlib.sha256(np.ascontiguousarray(x).tobytes()).hexdigest()
    if actual != OLD_STOP_SHA256:
        raise ValueError("stop SHA mismatch: %s != %s" % (actual, OLD_STOP_SHA256))
    return x.copy()


def _old_stop_requests():
    """Load old R7 route_commands (Mac R7-v2 or training-host names)."""
    base = Path(OLD_COMMAND_DIR)
    pairs = (
        ("route_commands.npz", "route_commands.json"),
        ("commands.npz", "commands.json"),
    )
    for npz_name, meta_name in pairs:
        npz_path, meta_path = base / npz_name, base / meta_name
        if npz_path.exists() and meta_path.exists():
            return load_stop(npz_path, meta_path)
        if npz_path.exists() != meta_path.exists():
            raise FileNotFoundError(
                "incomplete old command files in %s: need both %s and %s"
                % (base, npz_name, meta_name)
            )
    raise FileNotFoundError(
        "old stop commands not found in %s (expected route_commands.npz/json or commands.npz/json)"
        % base
    )


def requests(scenario):
    """Return the original float32 [T, 3] request sequence."""
    scenario = _scenario(scenario)
    if scenario == "straight":
        req = np.zeros((STRAIGHT_TICKS, 3), dtype=np.float32)
        req[STRAIGHT_START_TICK:, 0] = np.float32(FULL_STICK_MPS)
        return req
    req = np.array(_old_stop_requests(), dtype=np.float32, copy=True)
    if req.shape != (TURN_TICKS, 3):
        raise ValueError("old route stop request must have shape %s" % ((TURN_TICKS, 3),))
    req[TURN_START_TICK:, 0] = np.float32(FULL_STICK_MPS)
    return req


def approach_pose(request):
    """Reuse the R7 route framing: align at BRANCH and integrate heading."""
    branch = 415
    u = np.asarray(request[:branch], dtype=float)
    if not np.all(u[:, 1] == 0.0):
        raise ValueError("turn framing expects zero lateral request before branch")
    increments = 0.02 * u[:, 2]
    initial = -increments.sum()
    heading = initial + np.cumsum(increments) - increments / 2.0
    xy = -0.02 * (
        u[:, 0] @ np.stack([np.cos(heading), np.sin(heading)], axis=1)
    )
    return xy, float(initial)


def _assign(dst, values):
    try:
        import torch  # type: ignore
    except ImportError:
        dst[...] = np.asarray(values, dtype=getattr(dst, "dtype", None))
        return
    if hasattr(dst, "device"):
        dst[...] = torch.as_tensor(values, dtype=dst.dtype, device=dst.device)
    else:
        dst[...] = np.asarray(values, dtype=getattr(dst, "dtype", None))


def place(sim, terrain, scenario, split="val"):
    """Place all envs on the upper landing, facing down the stairs.

    For training-only stair turns, odd zero-based lanes mirror the initial
    yaw and the entrance-relative y offset, so the teacher follows a left-turn
    request in simulation as well.  Validation and all other cases are
    unchanged.
    """
    scenario = _scenario(scenario)
    holder = getattr(terrain, "terrain", terrain)
    specs = holder.r7_specs
    n = len(specs)
    if n == 0:
        raise ValueError("terrain has no r7_specs; call install first")
    riser_x = np.array([float(s["riser_x"][0]) for s in specs], dtype=float)
    spawn_y = np.array([float(s["spawn"][1]) for s in specs], dtype=float)
    if scenario == "straight":
        back = np.array([float(s["straight_back_m"]) for s in specs], dtype=float)
        start_xy = np.c_[riser_x - back, spawn_y]
        yaw = np.zeros(n, dtype=float)
    else:
        delta, azimuth = approach_pose(requests("turn"))
        extra = np.array([float(s["turn_extra_m"]) for s in specs], dtype=float)
        signs = yaw_signs("turn", n, split)
        start_xy = np.c_[
            riser_x + float(delta[0]) - extra,
            spawn_y + np.float64(delta[1]) * signs.astype(np.float64),
        ]
        yaw = float(azimuth) * signs.astype(np.float64)
    root = sim.robot_root_states
    _assign(root[:, :2], start_xy.astype(np.float32))
    quat = np.c_[
        np.zeros(n),
        np.zeros(n),
        np.sin(yaw / 2.0),
        np.cos(yaw / 2.0),
    ].astype(np.float32)
    _assign(root[:, 3:7], quat)
    sim.set_actor_root_state_tensor_robots()
    if hasattr(sim, "refresh_sim_tensors"):
        sim.refresh_sim_tensors()
    return dict(
        scenario=scenario,
        xy=start_xy.tolist(),
        azimuth_deg=float(np.degrees(yaw[0])) if n else 0.0,
    )


__all__ = ["install", "requests", "place", "yaw_signs"]
