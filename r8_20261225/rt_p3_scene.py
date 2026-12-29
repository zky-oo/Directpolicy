"""Frozen P3 training manifest, including independent CPU stair fingerprints."""
import numpy as np

import rt_dagger_scene as prior


TURN_SHA = "a5bba77788394a47b52658e4c5029d5586649f8e9b1f27c05d5460e171817234"
GROUPS = {
    "p3_train_stairs_up": (83500000, "stairs_up", 700,
                           (2, 4, 6, 6, 6, 6, 8, 8, 8, 8, 6, 6, 8, 8, 4, 2)),
    "p3_train_low_platforms": (83600000, "low_platforms", 750,
                               (2, 4, 4, 6, 6, 6, 6, 8, 8, 8, 8, 6, 6, 8, 4, 2)),
    "p3_train_stepping_stones": (83700000, "stepping_stones_columns", 750,
                                 (1, 2, 3, 3, 4, 4, 4, 5, 5, 5, 5, 6, 6, 6, 4, 3)),
    "p3_train_turn": (83800000, "stairs_down", 993, (6, 8)*4),
}


def jobs(group=None):
    if group is not None and group not in GROUPS:
        raise ValueError("unknown P3 group")
    plan = []
    for name, (base, terrain, ticks, levels) in GROUPS.items():
        if group is not None and name != group:
            continue
        turn = terrain == "stairs_down"
        n = len(levels)
        for j in range(6 if turn else 8):
            seed = base + 1000*j
            vx, variant = {
                "stairs_down": (.55, "flip" if j % 2 else "orig"),
                "stairs_up": (.55, "vx55") if j % 2 else (.50, "vx50"),
                "low_platforms": (.50, "sp1_vx50"),
                "stepping_stones_columns": (.45, "vx45"),
            }[terrain]
            row = dict(job_id=name, batch_index=j, seed=seed, split="train", n=n,
                       motion="turn" if turn else "native", terrain=terrain, ticks=ticks,
                       levels=list(levels), vx=vx, variant=variant, adapter_seed=seed+11,
                       terrain_seeds=list(range(seed+101, seed+101+n)),
                       camera_seeds=list(range(seed+301, seed+301+n)))
            if turn:
                row["profile_manifest_sha256"] = TURN_SHA
            plan.append(row)
    return plan


def job(seed):
    for row in jobs():
        if row["seed"] == seed and type(seed) is int:
            return row
    raise ValueError("unregistered P3 seed %r" % seed)


def seeds(row):
    return [row["seed"], row["adapter_seed"]] + row["terrain_seeds"] + row["camera_seeds"]


def verify_no_collisions():
    # Includes all 46 BC runs and their derived seeds, plus the fixed protocols.
    reserved = prior.reserved_seeds()
    reserved.update(20261206 + 100*k for k in range(10))
    for row in prior.jobs():
        reserved.update(seeds(row))
    rows = prior.audit_profiles()
    plan = jobs()
    if len(plan) != 30 or len(rows) != 656:
        raise ValueError("incomplete reference or P3 manifest")
    for row in plan:
        for value in seeds(row):
            if type(value) is not int or value in reserved:
                raise ValueError("seed collision %r" % value)
            reserved.add(value)
        if row["motion"] == "turn":
            for seed, level in zip(row["terrain_seeds"], row["levels"]):
                rows.append(prior.profile_fingerprint(seed, level, prior.reference_native(seed, level)))
    if len(rows) != 704 or prior.manifest_sha(rows[656:]) != TURN_SHA:
        raise ValueError("P3 stair manifest drift")
    for key in ("seed", "native_sha", "descent", "drops"):
        if len({r[key] for r in rows}) != 704:
            raise ValueError("stair profile collision " + key)
    return rows


def columns(levels):
    seen, cols = {}, []
    for level in levels:
        cols.append(seen.get(level, 0))
        seen[level] = cols[-1] + 1
    return cols


def requests(row, r7=None):
    """Unbatched float32 request. Route.schedule broadcasts it once across lanes."""
    req = np.zeros((row["ticks"], 3), dtype=np.float32)
    if row["motion"] == "native":
        req[30:, 0] = row["vx"]
    elif row["motion"] == "turn" and len(req) == 993:
        req[:793] = prior.requests(row, r7)
        req[793:, 0] = .55
        if not (np.all(req[460:, 0] == np.float32(.55)) and not req[460:, 1:].any()):
            raise ValueError("unexpected post-restart request")
    else:
        raise ValueError("unsupported P3 request")
    return req
