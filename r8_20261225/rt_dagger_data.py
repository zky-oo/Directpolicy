"""Read-only single-decision P1/P2/P3 dataset. Never fit statistics or construct successors."""
from functools import lru_cache
from hashlib import blake2b, sha256
import json
from pathlib import Path
import re
from typing import NamedTuple, Optional

import numpy as np
import torch

import bc_data  # upstream camera/module locations only
import pointmap_3d
from pointmap_sparse import project_capture_np, align_np

NORMALIZER = "0dc690c0501982168f4c254b1d5e09692f167c7c3eeca09ffb55f8bca4eb4430"
PARENT = "41a493d228526ca6bb44635a3db825cbaf43b7f677f705295da56669ba7ba036"
TEACHER = "e89febf95b6e35e7de1ee5cf82531b068db3a7d5603d0d8fb3eddb538cb1c7a5"
TEACHERS_BY_TERRAIN = {
    "stairs_down": TEACHER,
    "stairs_up": TEACHER,
    "low_platforms": "15265b2e0a3e2173a2962d67c78f78e5105aad144ef857385d7a74d33a67ba25",
    "stepping_stones_columns": "7d78faa7d6ae6a516223e0993d4dd9ce275ce2e969369d1d1bc91cfbf4ea00e0",
}
P1_2K = "a24e16676dbb9eb563ce3c94432f6b843218b39548d1767421e876321a7b4499"
P2_1K = "a216b2feb9bbfc673044741ffc64caf17c537e9a6e62baea481a5aae6125503c"
NATIVE_EVENTS = {"stairs_up": ("up", 6), "low_platforms": ("lp", 6),
                 "stepping_stones_columns": ("stone", 4)}
EVENT_TERRAIN = {prefix: terrain for terrain, (prefix, _) in NATIVE_EVENTS.items()}
FORBIDDEN = re.compile(r"(?:^|[^a-z0-9])(?:r[1-7][a-z]?|s400|1600|classic01|retired|"
                       r"dev|eval|evaluation|val|fixed|acceptance|round1|60k)(?:$|[^a-z0-9])", re.I)


def require(ok, message):
    if not ok:
        raise ValueError(message)


def file_sha(path):
    h = sha256()
    with Path(path).open("rb") as f:
        for block in iter(lambda: f.read(1048576), b""):
            h.update(block)
    return h.hexdigest()


def safe_path(path):
    p = Path(path).expanduser().absolute()
    require(".." not in p.parts and not any(FORBIDDEN.search(v) for v in p.parts),
            "forbidden source path: " + str(p))
    require(p.resolve() == p and not p.is_symlink(), "symlink or escape: " + str(p))
    return p


class Row(NamedTuple):
    run: int
    digest: str
    lane: int
    k: int
    motion: str
    level: int
    direction: int
    b: Optional[int]
    e: Optional[int]
    k_fail: int
    event: str
    priority: int

    @property
    def terrain(self):
        # Keep tuple serialization (and the P1/P2 plan index hash) unchanged.
        return EVENT_TERRAIN[self.event.split("_")[0]] if self.motion == "native" else "stairs_down"

    @property
    def key(self):
        return self.digest, self.lane, self.k


def event_at(motion, level, k, b, e, terrain="stairs_down", k_fail=None, ticks=None):
    if motion == "native":
        require(terrain in NATIVE_EVENTS, "invalid native terrain")
        prefix, threshold = NATIVE_EVENTS[terrain]
        pre_fail = (k_fail is not None and ticks is not None and k_fail < ticks
                    and k_fail - 60 <= k < k_fail)
        return prefix + ("_high" if level >= threshold else "_low"), 1 if pre_fail else 2
    if motion == "turn":
        for start in (535, 469, 460, 420, 350, 130, 100, 0):
            if k >= start:
                return "t" + str(start), 2
    if e is not None:
        dt = k - e
        if level in (4, 8):
            if -80 <= dt <= 5:
                return "landing" + str(level), 1 if dt >= -30 else 2
            if 6 <= dt <= 55:
                return "exit" + str(level), 1 if dt <= 20 else 2
        if dt >= 56:
            return "platform", 2
    if b is None or k < b:
        return "approach", 2
    if level == 8 and (e is None or k < e):
        return "flight8", 2
    return "other", 2


def first(mask):
    hit = np.flatnonzero(mask)
    return int(hit[0]) if hit.size else None


def _flags(x, name, shape):
    a = np.asarray(x[name])
    if name == "ready" and a.shape == shape[:1]:
        a = np.broadcast_to(a[:, None], shape)
    require(a.shape == shape and np.isin(a, (0, 1)).all(), "invalid flag " + name)
    x[name] = a.astype(bool)


def valid_mask(x, m):
    T, N = m["ticks"], m["n"]
    for name in ("pre_live", "bad_post", "term", "reset", "ready", "policy_called",
                 "student_executed", "valid_row"):
        _flags(x, name, (T, N))
    live = x["pre_live"]
    bad = x["bad_post"] | x["term"] | x["reset"]
    fail = np.where(bad.any(0), bad.argmax(0), T)
    k = np.arange(T)[:, None]
    require(np.array_equal(live, k <= fail), "non-monotone live, lost episode or reset revival")
    stats = m["lane_stats"]
    if isinstance(stats, dict) and "k_fail" not in stats:
        stats = stats["lanes"]
    for key, expected in (("k_fail", fail), ("survived", fail == T)):
        recorded = stats[key] if isinstance(stats, dict) else [s[key] for s in stats]
        require(np.array_equal(recorded, expected), "lane_stats mismatch " + key)
    alpha = x["alpha"]
    require(alpha.shape == live.shape and ((alpha[live] >= 0) & (alpha[live] <= 1)).all(),
            "invalid alpha")
    ready = x["ready"]
    require(np.all(ready[live] == np.broadcast_to(k >= 9, live.shape)[live]), "invalid ready")
    require(np.allclose(alpha[live], np.broadcast_to(np.clip((k-9)/20., 0, 1), live.shape)[live],
                        rtol=0, atol=1.e-6), "startup alpha")
    require(not np.any(live & (alpha > 0) & ~ready), "alpha without ready")
    require(not np.any(live & (x["policy_called"] != ready)), "ready/policy disagreement")
    require(np.all(x["student_executed"][live & ready & (alpha > 0)]), "student not executed")
    if "episode" in x:
        require(np.all((x["episode"] == x["episode"][0]) | ~live), "cross-episode history")
    mask = live & (k < fail) & ready & x["policy_called"] & x["student_executed"] & (alpha > 0)
    require(np.array_equal(x["valid_row"], mask), "valid_row disagrees with causal k_fail mask")
    for name in ("teacher_cmd", "teacher_input", "student_cmd"):
        if name == "student_cmd" and name not in x:
            continue
        require(np.allclose(x[name][live], x["cmd"][live], atol=1.e-5, rtol=0), name + " mismatch")
    require(np.array_equal(x["student_target"][live], x["target"][live]), "student authority")
    if "teacher" in x:
        require(not x["teacher"][live].any(), "teacher intervention")
    for name, lag in (("out_first", 2), ("out_last", 1)):
        if name in x:
            require(np.allclose(x[name][lag:][live[lag:]], x["target"][:-lag][live[lag:]],
                                rtol=0, atol=1.e-6), "delay mismatch " + name)
    require(np.array_equal(x["state"][1:, :, 67:96][live[1:]], x["target"][:-1][live[1:]]),
            "previous target history")
    return mask, fail


def _sensor(cam, lane, names, n, shared=False):
    for name in names:
        key = name + "_" + str(lane)
        if key in cam:
            return cam[key]
        if name in cam:
            a = cam[name]
            if shared and (a.ndim == 1 or a.shape == (3, 3)):
                return a
            if a.ndim >= 2 and a.shape[1] == n:
                return a[:, lane]
            if a.shape[0] == n:
                return a[lane]
    raise ValueError("missing camera field " + str(names))


def camera_stream(cam, lane, n, slots, ticks):
    depth = _sensor(cam, lane, ("depth",), n)
    valid = _sensor(cam, lane, ("depth_valid", "valid"), n)
    cap = _sensor(cam, lane, ("depth_time", "capture_time"), n).astype(np.float64)
    avail = _sensor(cam, lane, ("depth_available_time", "available_time"), n).astype(np.float64)
    intr = _sensor(cam, lane, ("depth_intrinsics", "intrinsics"), n, shared=True)
    require(cap.ndim == 1 and depth.shape == valid.shape == (len(cap), 54, 96)
            and cap.shape == avail.shape and np.isfinite(intr).all(), "camera shapes/intrinsics")
    require(np.isfinite(cap).all() and np.isfinite(avail).all() and (np.diff(cap) > 0).all()
            and (np.diff(avail) >= 0).all() and (cap <= avail).all() and (cap >= 0).all(),
            "duplicate, noncausal or nonfinite capture")
    require(np.isfinite(slots).all() and (np.diff(slots, axis=1) >= 0).all(), "invalid slots")
    idx = np.searchsorted(cap, slots - 1.e-6)
    require((idx < len(cap)).all() and np.allclose(cap[idx], slots, rtol=0, atol=1.e-6),
            "missing capture")
    require((avail[idx] <= ticks[:, None] * .02 + 1.e-7).all(), "future depth")
    kt = np.rint(cap / .02).astype(np.int64)
    require(np.allclose(kt * .02, cap, rtol=0, atol=1.e-6), "missing capture pose tick")
    return (depth, valid, intr, kt), idx


def _upper(upper):
    a = np.asarray(upper, np.float32)
    require(a.shape in ((14,), (15,), (10, 14), (10, 15)) and np.isfinite(a).all(),
            "invalid upper reference")
    result = np.ones((10, 15), np.float32)
    result[:, :14] = a[..., :14]
    return result


def _validate_meta(m, path, jobs):
    job = jobs.get(m["seed"])
    require(job is not None, "unlisted train seed")
    terrain = m.get("terrain", "stairs_down")
    native = m.get("format") == "r8_p3_native_dagger_v1"
    if native:
        require(terrain in NATIVE_EVENTS and m["motion"] == "native", "invalid native metadata")
    else:
        require(m.get("format") == "r8_p1_dagger_v1" and terrain == "stairs_down"
                and m["motion"] in ("straight", "turn"), "invalid stair metadata")
    require(terrain == job.get("terrain", "stairs_down"), "terrain differs from manifest")
    phase = job["job_id"].split("_")[0]
    expected = dict(student_sha256={"p1": PARENT, "p2": P1_2K, "p3": P2_1K}[phase],
                    teacher_sha256=TEACHERS_BY_TERRAIN[terrain],
                    normalizer_sha256=NORMALIZER, student_only=True, beta=0., teacher_authority=False,
                    cfg_mode="off", cfg_scale=1., delay_ms=30, full_stick=not native)
    for key, value in job.items():
        if key in m or key in ("motion", "variant", "ticks", "n", "split", "levels"):
            expected[key] = value
    for key, value in expected.items():
        require(m.get(key) == value and (not isinstance(value, bool) or m[key] is value),
                "untrusted D field " + key)
    prefix = terrain if native else m["motion"]
    require(re.fullmatch("{}-{}-[0-9a-f]{{10}}".format(prefix, m["seed"]), path.name),
            "unlisted batch directory")
    if not native and "profile_records" in m:
        import rt_dagger_scene as scene
        require(len(m["profile_records"]) == job["n"], "profile count")
        for i, record in enumerate(m["profile_records"]):
            seed, level = job["terrain_seeds"][i], job["levels"][i]
            grid = scene.expected_grid(job, i)
            edges = ((i // 8) * 620 + np.flatnonzero(np.diff(grid[:, 80]) < 0)) * .05
            require(record["seed"] == seed and record["level"] == level
                    and record["native_sha"] == scene.digest(scene.reference_native(seed, level))
                    and record["grid_sha"] == scene.digest(grid)
                    and record["first"] == edges[0] == m["first_riser_x"][i]
                    and record["last"] == edges[-1] == m["last_riser_x"][i], "scene drift")
    return job


@lru_cache(maxsize=1)
def _default_camera():
    if not Path(pointmap_3d.DEFAULT_CAMERA).is_file():
        return False
    require(file_sha(pointmap_3d.DEFAULT_CAMERA) == file_sha(bc_data._camera_path()),
            "camera mount drift")
    return True


def _project(depth, valid, intr, quat, joints):
    # The upstream helper hard-codes /var/tmp. On local mirrors use precisely
    # its underlying projection with the repository's frozen mount instead.
    args = (np.asarray(depth, np.float32) * .001, valid, intr)
    if _default_camera():
        return project_capture_np(*args, quat, joints)
    return pointmap_3d.depth_to_pointmap_np(*args, np.zeros((2, 3)), quat, joints,
                                           camera=str(bc_data._camera_path()))


def observation_digest(obs):
    def sig(a):
        return int.from_bytes(blake2b(np.ascontiguousarray(a), digest_size=8).digest(), "little")
    return sig(np.asarray([sig(obs[k]) for k in sorted(obs)], np.uint64))


def _load(path):
    with np.load(path, allow_pickle=False) as z:
        return {k: z[k] for k in z.files}


def _p3_jobs():
    import rt_p3_scene as p3
    p3.verify_no_collisions()
    return p3.jobs()


def _train_jobs(expected_runs):
    import rt_dagger_scene as scene
    scene.check_seeds(scene.jobs())
    jobs = scene.jobs("train")
    if expected_runs == 19:
        jobs = [j for j in jobs if j["job_id"].startswith("p1_")]
    elif expected_runs == 58:
        jobs += _p3_jobs()
    by_seed = {j["seed"]: j for j in jobs}
    require(len(by_seed) == len(jobs) and (expected_runs is None or len(jobs) == expected_runs),
            "incomplete or duplicate D job manifest")
    return by_seed


def _check_p3_schema(m, x, cam):
    """Check the collector's on-disk representation before any conversions."""
    require(m.get("sensor_format") == "bc_lane_uint16_mm_v1", "invalid P3 sensor_format")
    n = m["n"]
    for key, dtype in (("slots", np.int64), ("slot_time", np.float64), ("obs_digest", np.uint64)):
        require(key in x and x[key].dtype == dtype, "missing or invalid P3 dtype " + key)
    require(x["slot_time"].shape == (m["ticks"], n, 4), "invalid P3 slot_time shape")
    for lane in range(n):
        key = "depth_{}".format(lane)
        require(key in cam and cam[key].dtype == np.uint16, "missing or invalid P3 dtype " + key)
    stats = m.get("lane_stats")
    require(isinstance(stats, list) and len(stats) == n, "invalid P3 lane_stats")
    for row in stats:
        require(isinstance(row, dict) and type(row.get("k_fail")) is int
                and type(row.get("survived")) is bool, "invalid P3 lane_stats")


class DaggerData:
    def __init__(self, dagger_root, normalizer_path, expected_normalizer_sha256=NORMALIZER,
                 *, write_stats=False, complete=False, expected_runs=None):
        require(write_stats is False, "D normalizer is read-only")
        self.complete = complete
        self.root, self.norm_path = safe_path(dagger_root), safe_path(normalizer_path)
        require(self.norm_path.name == "normalizer.json" and self.norm_path != self.root
                and self.root not in self.norm_path.parents, "separate BC and D sources")
        require(expected_normalizer_sha256 == NORMALIZER == file_sha(self.norm_path),
                "frozen normalizer SHA mismatch")
        fields = json.loads(self.norm_path.read_bytes())["fields"]
        self.stats = {}
        for key, size in (("state", 114), ("command", 3), ("action", 29)):
            mean, std = [np.asarray(fields[key][n], np.float32) for n in ("mean", "std")]
            if key == "command":
                mean, std = mean[:3], std[:3]
            require(mean.shape == std.shape == (size,) and np.isfinite(mean).all()
                    and np.isfinite(std).all() and (std > 0).all(), "invalid stats " + key)
            self.stats[key] = mean, std
        paths = sorted(safe_path(self.root / "train").iterdir())
        if complete and expected_runs is None:
            expected_runs = len(paths)
        if expected_runs is not None:
            require(expected_runs in (19, 28, 58) and len(paths) == expected_runs,
                    "unexpected D train run count")
        # Partial reads can contain a single batch from any phase. Consult the
        # registered job table instead of inferring the phase from seed ranges.
        jobs = _train_jobs(expected_runs)
        partial_p3 = False
        self.rows, self.runs, self.manifest, self.lane_report = [], [], {}, []
        seen = set()
        for path in paths:
            require(safe_path(path).is_dir(), "unexpected train entry")
            meta_files = [name for name in ("dagger_meta.json", "dagger.json")
                          if (path / name).is_file()]
            require(len(meta_files) == 1, "missing or ambiguous D metadata")
            files = (meta_files[0], "ticks.npz", "sensors.npz")
            if complete:
                require({p.name for p in path.iterdir()} == set(files), "unexpected D batch file")
            hashes = {k: file_sha(safe_path(path / k)) for k in files}
            m = json.loads((path / files[0]).read_bytes())
            if expected_runs is None and not partial_p3 and m["seed"] not in jobs:
                jobs.update({j["seed"]: j for j in _p3_jobs()})
                partial_p3 = True
            job = _validate_meta(m, path, jobs)
            native = m["motion"] == "native"
            require(native or files[0] == "dagger_meta.json", "invalid stair metadata filename")
            del jobs[m["seed"]]
            if complete:
                import bc_eval
                fields = ("student_checkpoint", "student_sha256", "teacher_checkpoint",
                          "teacher_sha256", "normalizer_path", "normalizer_sha256")
                ids = {k: m[k] for k in fields}
                phase = job["job_id"].split("_")[0]
                exp_ckpt, exp_step = {
                    "p1": (self.norm_path.parents[1] / "formal_60k/student_step30000.pt", 30000),
                    "p2": (self.norm_path.parents[2] / "p1_dagger/run_p1_2k/student_step2000.pt", 2000),
                    "p3": (self.norm_path.parents[2] / "p1_dagger/run_p2_2k/student_step1000.pt", 1000),
                }[phase]
                terrain = job.get("terrain", "stairs_down")
                teacher = "low_platforms_v3.pt" if terrain == "low_platforms" else terrain + ".pt"
                require(path.name.endswith(bc_eval.sha256_json(dict(job, **ids))[:10])
                        and m["normalizer_path"] == str(self.norm_path)
                        and m["student_checkpoint"] == str(exp_ckpt)
                        and m["teacher_checkpoint"] == str(self.norm_path.parents[3] /
                              "multiskill_20261206/teachers/accepted" / teacher),
                        "untrusted D source paths")
                require(all(m[k] == v for k, v in job.items()) and (native or m["profile_records"])
                        and m["det_z0"] and m["use_fusion"] and m["delay_ticks"] == 15
                        and not m["official_acceptance"] and m["step"] == exp_step
                        and m["slot_units"] == "capture_index"
                        and m["obs_digest_algorithm"] == "classic_data.encoded", "D metadata")
            if complete or "payload_sha256" in m:
                require(m.get("payload_sha256") == {k: hashes[k] for k in files[1:]}, "D payload")
            for name in files[1:]:
                require(hashes[name] not in seen, "duplicate D content")
                seen.add(hashes[name])
                key = name.split(".")[0] + "_sha256"
                require(m.get(key, hashes[name]) == hashes[name], "D content drift " + name)
            self.manifest[path.name] = hashes
            self._index(job, m, hashes["ticks.npz"], _load(path / files[1]), _load(path / files[2]))
        require(self.rows and (expected_runs is None or not jobs), "empty or incomplete D train manifest")
        self.manifest_sha256 = sha256(json.dumps(self.manifest, sort_keys=True,
                                                 separators=(",", ":")).encode()).hexdigest()
        self.rows = tuple(self.rows)
        self.project = lru_cache(maxsize=192)(self._project)

    def _index(self, job, m, digest, x, cam):
        run = len(self.runs)
        T, N = m["ticks"], m["n"]
        # P3 turns retain the old stair format. Use the trusted manifest phase.
        strict_p3 = self.complete and job["job_id"].startswith("p3_")
        if strict_p3:
            _check_p3_schema(m, x, cam)
        mask, fail = valid_mask(x, m)
        live = x["pre_live"]
        for name in ("odom", "estimate", "floor"):
            if name not in x:
                x[name] = cam[name]
        for key, shape in dict(state=(114,), cmd=(3,), req=(3,), teacher_cmd=(3,),
                               teacher_input=(3,), teacher_target=(29,), teacher_raw_target=(29,),
                               student_target=(29,), target=(29,), root=(13,), post=(13,),
                               feet=(2, 3), force=(4,), fused4=(4, 29), raw4=(4, 29), slots=(4,),
                               age=(4,), odom=(3,), estimate=(), floor=(), obs_digest=()).items():
            require(x[key].shape == (T, N) + shape, "invalid shape " + key)
            if key != "obs_digest":
                check = live & x["ready"] if key in ("fused4", "raw4", "slots", "age") else live
                require(np.isfinite(x[key][check]).all(), "nonfinite " + key)
        upper = _upper(cam["upper"])
        aux = {}
        for name in ("defaults", "scales", "stand", "limits"):
            if name in cam:
                aux[name] = np.asarray(cam[name], dtype=np.float32)
                require(np.isfinite(aux[name]).all(), "invalid " + name)
        if "limits" in aux and "stand" not in aux:
            aux["stand"] = x["target"][0, 0].astype(np.float32)
        if "scales" in aux:
            require((aux["scales"] > 0).all(), "invalid scales")
        if "limits" in aux:
            label = x["teacher_raw_target"][live].copy()
            if "expert_raw" in x:
                raw = aux["defaults"] + np.clip(x["expert_raw"][live], -100, 100) * aux["scales"]
                require(np.allclose(raw, label, atol=1.e-6, rtol=0), "raw label")
            ref = upper[-1, :14]
            label[:, 15:] = np.clip(label[:, 15:], ref - .2, ref + .2)
            label = np.clip(label, aux["limits"][:, 0] + .025, aux["limits"][:, 1] - .025)
            require(np.allclose(label, x["teacher_target"][live], rtol=0, atol=1.e-6), "label clip")
        frame_ids = np.full((T, N, 4), -1, np.int64)
        streams = []
        motion = m["motion"]
        for i, level in enumerate(m["levels"]):
            ticks = np.flatnonzero(mask[:, i])
            if strict_p3:
                row = m["lane_stats"][i]
                expected = dict(lane=i, level=job["levels"][i], valid_rows=len(ticks),
                                queries=int(live[:, i].sum()),
                                last_valid_k=int(ticks[-1]) if ticks.size else None)
                for key, value in expected.items():
                    require(key in row and type(row[key]) is type(value) and row[key] == value,
                            "P3 lane_stats mismatch {} at lane {}".format(key, i))
            slots = x.get("slot_time", x["slots"])[ticks, i]
            stream, ids = camera_stream(cam, i, N, slots, ticks)
            if "slot_time" in x:
                require(np.array_equal(ids, x["slots"][ticks, i]), "slot index drift")
            for key in ("depth_camera_pos_w_", "depth_camera_quat_xyzw_"):
                if key + str(i) in cam:
                    pose = cam[key + str(i)]
                    require(len(pose) == len(stream[0]) and np.isfinite(pose).all(), "capture pose")
            streams.append(stream)
            frame_ids[ticks, i] = ids
            require(np.allclose(np.clip(.02 * ticks[:, None] - slots, 0., 1.5),
                                x["age"][ticks, i], atol=1.e-6, rtol=0), "slot age mismatch")
            b = e = None
            if motion != "native":
                entry, last = (m[name][i] for name in ("first_riser_x", "last_riser_x"))
                require(np.isfinite([entry, last]).all() and entry < last, "invalid risers")
                px = x["post"][live[:, i], i, 0].astype(np.float64)
                b, e = first(px >= entry), first(px > last)
            k_fail = int(fail[i])
            tail = set(ticks[-25:]) if motion != "native" and k_fail < T else set()
            terrain = m.get("terrain", "stairs_down")
            for tick in ticks:
                k = int(tick)
                event, priority = event_at(motion, level, k, b, e, terrain, k_fail, T)
                self.rows.append(Row(run, digest, i, k, motion, level, job["batch_index"] % 2
                                     if motion == "turn" else 0, b, e, k_fail, event,
                                     0 if k in tail else priority))
            self.lane_report.append(dict(run=run, lane=i, seed=m["seed"], level=level,
                                         terrain=terrain, motion=motion,
                                         k_fail=k_fail, survived=k_fail == T, b=b, e=e,
                                         queries=int(live[:, i].sum()), valid=len(ticks),
                                         cold=int((live[:, i] & ~x["ready"][:, i]).sum()),
                                         zero_alpha=int((live[:, i] & x["ready"][:, i] &
                                                         (x["alpha"][:, i] == 0)).sum()),
                                         last=int(ticks[-1]) if ticks.size else None))
        self.runs.append((x, streams, frame_ids, upper, aux))

    def _project(self, run, lane, frame):
        x, streams = self.runs[run][:2]
        depth, valid, intr, kt = streams[lane]
        if intr.ndim >= 2 and intr.shape != (3, 3):
            intr = intr[frame]
        t = kt[frame]
        return _project(depth[frame], valid[frame], intr, x["root"][t, lane, 3:7],
                        x["state"][t, lane, :29])

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, index):
        require(0 <= index < len(self.rows), "D index out of range")
        r = self.rows[index]
        x, streams, frames, upper, aux = self.runs[r.run]
        i, k = r.lane, r.k
        require(x["valid_row"][k, i] and k < r.k_fail, "invalid D row")
        ids = frames[k, i]
        kt = streams[i][3][ids]
        points = np.stack([self.project(r.run, i, int(f)) for f in ids])
        pm = align_np(points, x["odom"][kt, i], x["estimate"][kt, i],
                      x["odom"][k, i], x["estimate"][k, i], x["floor"][k, i])
        state = x["state"][k - 9:k + 1, i].astype(np.float32)
        state[:, 61:64] = 0
        cmd = x["cmd"][k - 9:k + 1, i].astype(np.float32)
        sm, ss = self.stats["state"]
        cm, cs = self.stats["command"]
        am, sd = self.stats["action"]
        obs = dict(state=(state - sm) / ss, base_velocity_valid=np.zeros(10, bool),
                   command=(cmd - cm) / cs, upper_reference=upper, pointmap=pm.astype(np.float32),
                   depth_age=x["age"][k, i].astype(np.float32))
        expected = x["obs_digest"][k, i]
        require(observation_digest(obs) == expected, "observation drift " + str(r.key))
        y = (x["teacher_target"][k, i].astype(np.float32) - am) / sd
        require(np.isfinite(y).all() and all(np.isfinite(v).all() for v in obs.values()),
                "nonfinite normalized D data")
        meta = dict(aux, row=r, cmd=cmd[-1], prev_cmd=cmd[-2], prev_ready=x["ready"][k - 1, i],
                    prev_fused4=x["fused4"][k - 1, i].astype(np.float32) if x["ready"][k - 1, i]
                    else np.zeros((4, 29), np.float32), upper=upper[-1, :14],
                    alpha=np.float32(x["alpha"][k, i]), student_target=x["student_target"][k, i])
        return obs, y, meta

    def fetch(self, ids, device):
        obs, y, meta = zip(*(self[int(i)] for i in ids))
        def stack(values):
            return torch.as_tensor(np.stack(values), device=device)
        observations = {k: stack([o[k] for o in obs]) for k in obs[0]}
        info = {k: stack([m[k] for m in meta]) for k in meta[0] if k != "row"}
        info["row"] = [m["row"] for m in meta]
        return observations, stack(y), info

