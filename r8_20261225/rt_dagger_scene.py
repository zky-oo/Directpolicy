"""P1 manifests and independent CPU reference for the pinned Holosoma stairs."""
import hashlib
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np

import bc_scene
import rt_scene

GROUPS = {
    "p1_train_straight": (83100000, 2, "69af7b21bdb6ad78cc3091e5ad0ca34c16603da9a0d0f6512276a029ffe278b0"),
    "p1_sup_train_straight": (83102000, 1, "5709eb5b9b5674eecfa725e28b26c2f6b1d0790c25f9ca280ced157d27117dd0"),
    "p2_train_straight": (83300000, 3, "2d836a5b87f861bf85648f1c651c77f7609361adda2744b147d1dbf3dff8eec7"),
    "p1_train_turn": (83200000, 16, "248ab6aa3d56ff65226e63dcf5e144367a2bd17642dcac084a052c3dc2861ff8"),
    "p2_train_turn": (83400000, 6, "a83a9ea96d3570388061ff0d22f4a3178f8c2b3dde3f6bdfbdab84c2cec2accc"),
    "dev_straight": (84100000, 1, "3ed74402dc922787a1add432833b722968de80290f91c06c36bb198630ac7e7c"),
    "dev_turn": (84200000, 2, "8f20399362cab0456153f5c44d3804f1b0de83ed513e95305ba5f2cc418dc233"),
}
VARIANTS = ("orig_0", "flip_0", "orig_m04", "flip_m04")
STOP_SHA = "d749800b9edb14753634eca187e14e7177d9ea7c3660602ff07bfe7e12110860"
BC_SHA = "777129b636417f3f893eb59578c8b7715b36365fe52dce0637cb2e036de478e5"


def jobs(split=None):
    if split not in (None, "train", "dev"):
        raise ValueError("unknown split")
    result = []
    for group, (base, count, sha) in GROUPS.items():
        role, motion = group.split("_")[-2:]
        if split and role != split:
            continue
        straight = motion == "straight"
        n = 32 if straight else 8
        for j in range(count):
            b = base + 1000*j
            result.append(dict(
                job_id=group, batch_index=j, seed=b, split=role, motion=motion,
                variant=VARIANTS[j % 4] if group in ("p1_train_turn", "p2_train_turn") else "nominal",
                n=n, ticks=2100 if straight else 793, adapter_seed=b+11,
                levels=[2+2*(i % 4) if straight else 6+2*(i % 2) for i in range(n)],
                terrain_seeds=list(range(b+101, b+101+n)),
                camera_seeds=list(range(b+301, b+301+n)), profile_manifest_sha256=sha))
    return result


def select_job(job_id, split, batch_index=None):
    hits = [j for j in jobs(split) if str(job_id) in
            (j["motion"], j["job_id"], str(j["seed"])) and
            (batch_index is None or j["batch_index"] == batch_index)]
    if len(hits) != 1:
        raise ValueError("select exactly one frozen group/index or run seed within split")
    return hits[0]


def reserved_seeds():
    seeds = set(range(72520000, 72520064)) | set(range(72512000, 72512008))
    seeds.update(range(71223001, 71223009))
    seeds.update(range(71223011, 71223019))
    for b in (72521000, 72514000, 71223000):
        seeds.update((b, b+11, b+19000))
    bc = rt_scene.jobs()
    if len(bc) != 46 or len({j["seed"] for j in bc}) != 46:
        raise ValueError("BC-v2 job count")
    for j in bc:
        b = j["seed"]
        seeds.update((b, b+9001, b+19000))
        for i in range(j["n"]):
            seeds.update((b+1+i, b+11+i))
    return seeds


def check_seeds(plan):
    seen = reserved_seeds()
    for j in plan:
        for seed in [j["seed"], j["adapter_seed"]] + j["terrain_seeds"] + j["camera_seeds"]:
            if type(seed) is not int or seed in seen:
                raise ValueError("seed collision or invalid seed %s" % seed)
            seen.add(seed)
    if plan != jobs():
        raise ValueError("incomplete or altered P1 seed table")


def digest(a):
    return hashlib.sha256(np.ascontiguousarray(a).tobytes()).hexdigest()


def reference_native(seed, level):
    """CPU replica of tiles.hill, isolated MT19937 and the official discrete cfg."""
    rng = np.random.RandomState(seed)
    step = int(rng.uniform(.25, .30) / .05)
    rise = int((.01 + .25 * level / 10.) / .005)
    a = np.zeros((160, 160), np.int16)
    top = 0
    for start in range(0, (160-40)//2, step):
        top += rise + rng.randint(-2, 7)
        s = start + step
        a[s:-s, s:-s] = top
    return a


def profile_fingerprint(seed, level, native):
    if native.shape != (160, 160) or native.dtype != np.int16:
        raise ValueError("expected original int16 160x160 grid")
    center = native[80:, 80]
    diff = np.diff(center.astype(np.int32))
    drops = tuple(map(int, -diff[diff < 0]))
    if not drops or (diff > 0).any():
        raise ValueError("invalid descent")
    return dict(seed=seed, level=level, native_sha=digest(native),
                descent=digest(center), drops=drops)


def manifest_sha(rows):
    lines = ("%d,%d,%s,%s\n" % (r["seed"], r["level"], r["native_sha"], r["descent"])
             for r in rows)
    return hashlib.sha256("".join(lines).encode("utf-8")).hexdigest()


def check_profiles(rows):
    if len(rows) != 656:
        raise ValueError("expected 656 profiles")
    for key in ("seed", "native_sha", "descent", "drops"):
        if len({r[key] for r in rows}) != 656:
            raise ValueError("profile collision: " + key)


def bc_manifest(root):
    """Read only the original 46 manifests and stream the 138 file checksums."""
    from bc_eval import sha256_file
    metas, lines = {}, []
    for role in ("train", "val"):
        for p in (root / role).glob("*/*"):
            if p.name not in ("bc.json", "ticks.npz", "sensors.npz"):
                continue
            if p.resolve() != p or not p.is_file():
                raise ValueError("BC path or symlink")
            lines.append((p.relative_to(root).as_posix(), sha256_file(p)))
            if p.name == "bc.json":
                m = json.loads(p.read_bytes())
                if m["seed"] in metas or m["split"] != role:
                    raise ValueError("duplicate/misplaced BC batch")
                metas[m["seed"]] = m
    payload = "".join("%s  %s\n" % (sha, key) for key, sha in sorted(lines))
    if len(lines) != 138 or hashlib.sha256(payload.encode()).hexdigest() != BC_SHA:
        raise ValueError("BC-v2 manifest drift")
    if set(metas) != {j["seed"] for j in rt_scene.jobs()}:
        raise ValueError("BC-v2 seed mismatch")
    return metas


def audit_profiles(bc_root=None):
    plan = jobs()
    check_seeds(plan)
    metas = bc_manifest(Path(bc_root)) if bc_root is not None else None
    rows = []

    def add(seed, level):
        r = profile_fingerprint(seed, level, reference_native(seed, level))
        rows.append(r)
        return r

    for j in rt_scene.jobs():
        b, n = j["seed"], j["n"]
        m = metas[b] if metas is not None else None
        if m is not None and (m["rt_job"] != j or m["camera_seeds"] != list(range(b+11, b+11+n))):
            raise ValueError("BC-v2 seed readback")
        if j["scenario"] in ("straight", "turn"):
            for i, (_, _, level, seed, noise, _, _) in enumerate(bc_scene._layout(n, b, j["scenario"])):
                r = add(seed, level)
                if m is not None and (seed != m["terrain_seeds"][i] or
                                      noise != m["terrain_noise_seeds"][i] or level != m["levels"][i] or
                                      r["native_sha"] != m["terrain_specs"][i]["native_sha"]):
                    raise ValueError("BC-v2 stair profile readback")
    for i in range(64):
        add(72520000+i, 2+2*(i % 4))
    for i in range(8):
        add(71223001+i, 6+2*(i % 2))
        add(72512000+i, 6+2*(i % 2))
    for group, (_, _, expected) in GROUPS.items():
        start = len(rows)
        for j in plan:
            if j["job_id"] == group:
                for seed, level in zip(j["terrain_seeds"], j["levels"]):
                    add(seed, level)
        if manifest_sha(rows[start:]) != expected:
            raise ValueError(group + " profile manifest drift")
    check_profiles(rows)
    return rows


def requests(job, r7):
    if job["motion"] == "straight":
        req = np.zeros((2100, 3), np.float32)
        req[30:, 0] = .55
        return req
    p = Path(r7) / "route_commands.npz"
    if p.is_symlink():
        raise ValueError("symlinked route")
    with np.load(p, allow_pickle=False) as f:
        req = f["stop"]
    if req.dtype != np.float32 or req.shape != (793, 3) or digest(req) != STOP_SHA:
        raise ValueError("unexpected public stop request")
    if job["variant"].startswith("flip"):
        manual = req[:, 2] != 0
        req[manual, 2] *= -1
    req[460:, 0] = .55
    return req


def expected_grid(job, i):
    a = reference_native(job["terrain_seeds"][i], job["levels"][i])
    straight = job["motion"] == "straight"
    start = 320 if straight else 240
    grid = np.zeros((560 if straight else 320, 160), np.int16)
    grid[:start] = a[80, 80]
    grid[start:start+80] = a[80:]
    return grid


def install_turn(job):
    """rev2.scene.tile geometry, with no import of its fixed seeds or protocol."""
    from holosoma.simulator.shared.terrain import Terrain, terrain_utils

    def populate(self):
        if (self._num_rows, self._num_cols, self._spacing_pixels) != (1, 8, 40):
            raise ValueError("unexpected turn terrain grid geometry")
        self.r7_specs = []
        ranges = (6.95, 7.55, 7.15, 7.35, 7.35, 7.15, 7.55, 6.95)
        for i, (seed, level) in enumerate(zip(job["terrain_seeds"], job["levels"])):
            native, width = bc_scene._hill(terrain_utils, self._cfg, seed, level)
            if not np.array_equal(native, reference_native(seed, level)):
                raise ValueError("runtime turn native mismatch")
            grid = np.full((320, 160), native[80, 80], np.int16)
            grid[240:] = native[80:]
            self.add_terrain_to_map(SimpleNamespace(height_field_raw=grid, horizontal_scale=.05,
                                                   vertical_scale=.005), 0, i)
            centerline = grid[:, 80]
            drops = np.flatnonzero(np.diff(centerline) < 0)
            edges = drops*.05
            origin = [float(edges[0]-ranges[i]), i*10.+4., float(grid[0, 80]*.005)]
            self._env_origins[0, i] = origin
            self._terrain_type_grid[0, i] = 0
            self.r7_specs.append(dict(
                index=i, seed=seed, level=level, noise_seed=job["camera_seeds"][i],
                native_sha=digest(native), extended_sha=digest(grid),
                centerline_sha=digest(centerline),
                drops_m=((-np.diff(centerline)[drops])*.005).round(5).tolist(),
                top_m=float(grid[0, 80]*.005), spawn=origin, range_m=float(ranges[i]),
                requested_step_width_m=width, riser_x=edges.round(5).tolist()))

    Terrain.curriculum_terrain = populate


def verify_grid(job, td):
    straight = job["motion"] == "straight"
    length = 560 if straight else 320
    spacing = 60 if straight else 40
    if (td._length_per_env_pixels, td._width_per_env_pixels, td._spacing_pixels,
            td._horizontal_scale, td._vertical_scale) != (length, 160, spacing, .05, .005):
        raise ValueError("unexpected grid geometry")
    rows = []
    for i, (seed, level) in enumerate(zip(job["terrain_seeds"], job["levels"])):
        grid = expected_grid(job, i)
        x, y = (i//8)*(length+spacing), (i % 8)*(160+spacing)
        b = td._border
        actual = td.height_field_raw[b+x:b+x+length, b+y:b+y+160]
        if not np.array_equal(actual, grid):
            raise ValueError("installed 2D tile mismatch lane %d" % i)
        edges = (x + np.flatnonzero(np.diff(actual[:, 80]) < 0))*.05
        rows.append(dict(seed=seed, level=level, native_sha=digest(reference_native(seed, level)),
                         descent=digest(actual[320:400 if straight else None, 80]) if straight
                         else digest(actual[240:, 80]), grid_sha=digest(actual),
                         first=float(edges[0]), last=float(edges[-1]), center_y=(y+80)*.05))
    return rows
