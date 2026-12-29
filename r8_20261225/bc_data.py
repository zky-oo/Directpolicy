"""R8 pure-teacher BC data reader using upstream pointmap projection/alignment.

Data interface: DATA/{train,val}/<unique-run>/{bc.json,ticks.npz,sensors.npz}.
New data only; normalizer statistics are always fitted from the new train split.
"""
from collections import OrderedDict
import json
import os
from pathlib import Path
import sys
import numpy as np

FORMAT = "r8_teacher_bc_v1"
NORMALIZER_FORMAT = "r8_bc_normalizer_v1"
SCENARIOS = (
    "straight", "turn", "flat", "stairs_up", "gap", "slopes",
    "low_platforms", "stepping_stones_columns",
)
HISTORY = 10
HORIZON = 20
DT = 0.02
STATE_DIM = 114
ACTION_DIM = 29
FUTURE_DIM = 208
CONTACT_SLICE = slice(192, 196)
SLOTS = 4
PM_H = 54
PM_W = 96
FULL_STICK_MPS = 0.55
REQ_ZERO_EPS = 1e-4
REQ_FULL_EPS = 1e-3
TURN_YAW_EPS = 1e-4
FUTURE_FIT_LIMIT = 20000
FUTURE_FIT_SEED = 20261225
TICKS_KEYS = (
    "state", "root", "cmd", "req", "live", "teacher_target", "teacher_cmd",
    "slots", "age", "odom", "estimate", "floor", "force", "feet", "ready",
    "post", "body_pos", "body_lin_vel", "foot_sole_rot", "foot_contact",
)
SENSOR_KEYS = ("depth", "depth_valid", "depth_time", "depth_available_time", "depth_intrinsics")

HERE = Path(__file__).resolve().parent


def _setup_upstream_paths():
    for base in (HERE.parent, Path("/data/g1_stairs_work")):
        plan = base / "g1_waist_heightmap_20261201" / "plan_b_pointmap"
        root = base / "g1_waist_heightmap_20261201"
        for candidate in (root, plan):
            if candidate.is_dir() and str(candidate) not in sys.path:
                sys.path.insert(0, str(candidate))


_setup_upstream_paths()
from pointmap_3d import depth_to_pointmap_np  # noqa: E402
from pointmap_sparse import align_np  # noqa: E402


def _camera_path():
    for base in (HERE.parent, Path("/data/g1_stairs_work")):
        p = base / "g1_waist_d455_20261201" / "camera_waist_d455.json"
        if p.is_file():
            return p
    raise FileNotFoundError("camera_waist_d455.json not found next to repo/workspace")


def _quat_to_mat(q):
    q = np.asarray(q, dtype=np.float64)
    n = np.linalg.norm(q, axis=-1, keepdims=True)
    if not np.isfinite(n).all() or np.any(n == 0):
        raise ValueError("Invalid quaternion")
    q = q / n
    x, y, z, w = np.moveaxis(q, -1, 0)
    out = np.empty(q.shape[:-1] + (3, 3), dtype=np.float64)
    out[..., 0, 0] = 1 - 2 * (y * y + z * z)
    out[..., 0, 1] = 2 * (x * y - z * w)
    out[..., 0, 2] = 2 * (x * z + y * w)
    out[..., 1, 0] = 2 * (x * y + z * w)
    out[..., 1, 1] = 1 - 2 * (x * x + z * z)
    out[..., 1, 2] = 2 * (y * z - x * w)
    out[..., 2, 0] = 2 * (x * z - y * w)
    out[..., 2, 1] = 2 * (y * z + x * w)
    out[..., 2, 2] = 1 - 2 * (x * x + y * y)
    return out


def _rot6d(m):
    m = np.asarray(m)
    return m[..., :, :2].swapaxes(-1, -2).reshape(m.shape[:-2] + (6,))


def _future_target_batch(root_anchor, root_future, body_pos_future, body_vel_future,
                         foot_rot_future, foot_contact_future):
    """train_dp_ddp_r5.py:100-130 future_target_from_h5 formula, vectorized."""
    origin = np.asarray(root_anchor[:, :3], dtype=np.float64)
    rot_a = _quat_to_mat(root_anchor[:, 3:7])
    yaw = np.arctan2(rot_a[:, 1, 0], rot_a[:, 0, 0])
    c, s = np.cos(yaw), np.sin(yaw)
    heading = np.zeros((len(origin), 3, 3), dtype=np.float64)
    heading[:, 0, 0] = c; heading[:, 0, 1] = -s
    heading[:, 1, 0] = s; heading[:, 1, 1] = c
    heading[:, 2, 2] = 1.0
    inverse = np.swapaxes(heading, -1, -2)
    b = len(origin)
    body_pos = np.einsum("btij,bjk->btik",
                         body_pos_future - origin[:, None, None, :], heading).reshape(b, HORIZON, 90)
    body_vel = np.einsum("btij,bjk->btik", body_vel_future, heading).reshape(b, HORIZON, 90)
    root_pos = np.einsum("btj,bjk->btk", root_future[..., :3] - origin[:, None, :], heading)
    root_rot = np.einsum("bij,btjk->btik", inverse, _quat_to_mat(root_future[..., 3:7]))
    root_omega = np.einsum("btj,bjk->btk", root_future[..., 10:13], heading)
    foot6d = np.asarray(foot_rot_future, dtype=np.float64)
    c1, c2 = foot6d[..., :3], foot6d[..., 3:]
    n1 = np.linalg.norm(c1, axis=-1, keepdims=True)
    if np.any(n1 == 0):
        raise ValueError("Degenerate foot_sole_rot first column")
    c1 = c1 / n1
    c2 = c2 - c1 * np.sum(c1 * c2, axis=-1, keepdims=True)
    n2 = np.linalg.norm(c2, axis=-1, keepdims=True)
    if np.any(n2 == 0):
        raise ValueError("Degenerate foot_sole_rot second column")
    c2 = c2 / n2
    foot_rot = np.stack((c1, c2, np.cross(c1, c2)), axis=-1)
    foot_local = np.einsum("bij,btfjk->btfik", inverse, foot_rot)
    foot_contact = np.asarray(foot_contact_future, dtype=np.float64)
    target = np.concatenate([
        body_pos,
        body_vel,
        root_pos,
        _rot6d(root_rot),
        root_omega,
        foot_contact,
        _rot6d(foot_local).reshape(b, HORIZON, 12),
    ], axis=2).astype(np.float32)
    return target


def _future_for_samples(ticks, t_idx, env_idx):
    t_idx = np.asarray(t_idx, dtype=np.int64)
    env_idx = np.asarray(env_idx, dtype=np.int64)
    ar = np.arange(1, HORIZON + 1, dtype=np.int64)
    fut = t_idx[:, None] + ar[None, :]
    root_a = np.asarray(ticks["root"][t_idx, env_idx], dtype=np.float64)
    root_f = np.asarray(ticks["root"][fut, env_idx[:, None]], dtype=np.float64)
    body_p = np.asarray(ticks["body_pos"][fut, env_idx[:, None]], dtype=np.float64)
    body_v = np.asarray(ticks["body_lin_vel"][fut, env_idx[:, None]], dtype=np.float64)
    foot_r = np.asarray(ticks["foot_sole_rot"][fut, env_idx[:, None]], dtype=np.float64)
    contact = np.asarray(ticks["foot_contact"][fut, env_idx[:, None]], dtype=np.float64)
    return _future_target_batch(root_a, root_f, body_p, body_v, foot_r, contact)


def _read_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def _write_json_atomic(path, obj):
    path = Path(path)
    tmp = path.with_name(path.name + ".tmp.{}".format(os.getpid()))
    tmp.write_text(json.dumps(obj, indent=2, allow_nan=False), encoding="utf-8")
    os.replace(str(tmp), str(path))


def _check_finite(name, arr):
    if not np.isfinite(arr).all():
        raise ValueError("{} contains non-finite values".format(name))


class _RunData:
    """All ticks and raw depth/valid frames for one run, loaded once."""

    def __init__(self, meta, ticks, sensors, name):
        self.meta = meta
        self.name = name
        self.T = int(meta["T"])
        self.N = int(meta["N"])
        self.ticks = ticks
        upper = np.asarray(sensors["upper"], dtype=np.float32)
        if upper.ndim == 1:
            if upper.size == 14:
                upper = np.r_[upper, np.float32(1.0)]
            elif upper.size != 15:
                raise ValueError("sensors upper must have 14 or 15 values")
            self.upper_ref = np.tile(upper[None, :], (HISTORY, 1)).astype(np.float32)
        elif upper.ndim == 2:
            if upper.shape == (HISTORY, 14):
                upper = np.concatenate([upper, np.ones((HISTORY, 1), np.float32)], axis=1)
            if upper.shape != (HISTORY, 15):
                raise ValueError("sensors upper must be (14,), (15,) or (10,14/15)")
            self.upper_ref = upper.astype(np.float32)
        else:
            raise ValueError("Bad sensors upper shape {}".format(upper.shape))
        _check_finite("sensors upper", self.upper_ref)
        self.lanes = []
        for i in range(self.N):
            lane = {}
            suffix = "_" + str(i)
            for base in SENSOR_KEYS:
                key = base + suffix
                if key not in sensors:
                    raise ValueError("sensors missing lane key {} in {}".format(key, name))
                lane[base] = sensors[key]
            depth = np.asarray(lane["depth"])
            if depth.ndim != 3 or depth.shape[1:] != (PM_H, PM_W):
                raise ValueError("Bad depth_{} shape {} in {}".format(i, depth.shape, name))
            nf = depth.shape[0]
            for base in ("depth_valid", "depth_time", "depth_available_time"):
                arr = np.asarray(lane[base])
                if arr.ndim < 1 or arr.shape[0] != nf:
                    raise ValueError("sensors {}{} length differs from depth_{} in {}".format(
                        base, suffix, i, name))
            if np.asarray(lane["depth_valid"]).shape != depth.shape:
                raise ValueError("Bad depth_valid_{} shape in {}".format(i, name))
            k = np.asarray(lane["depth_intrinsics"])
            if not ((k.ndim == 1 and k.size >= 4) or k.shape == (3, 3) or
                    (k.ndim >= 2 and k.shape[0] == nf)):
                raise ValueError("Bad depth_intrinsics_{} shape {} in {}".format(i, k.shape, name))
            times = np.asarray(lane["depth_time"], dtype=np.float64)
            if not np.all(np.diff(times) >= 0):
                raise ValueError("depth_time_{} is not sorted in {}".format(i, name))
            avail = np.asarray(lane["depth_available_time"], dtype=np.float64)
            if np.any(avail < times - 1e-7):
                raise ValueError("depth_available_time_{} precedes capture in {}".format(i, name))
            lane["depth_time"] = times
            lane["_lookup"] = {float(v): j for j, v in enumerate(times)}
            self.lanes.append(lane)


class BCData:
    """Reader for new R8 teacher BC data; only train fits statistics."""

    FRAME_CACHE = 100000

    def __init__(self, root):
        self.root = Path(root).resolve()
        self.norm_path = self.root / "normalizer.json"
        self.manifest_path = None
        self.camera_path = str(_camera_path())
        self._runs = []
        self._run_data = {}
        self._splits = {}
        self._frame_cache = OrderedDict()
        self._discover()
        self._build_index()
        self._normalizer = self._fit_normalizer()
        _write_json_atomic(self.norm_path, self._normalizer)
        self._set_stats(self._normalizer)
        self.provenance = {
            "format": "r8_bc_data",
            "train": [r["name"] for r in self._runs if r["split"] == "train"],
            "val": [r["name"] for r in self._runs if r["split"] == "val"],
            "counts": {k: int(v["n"]) for k, v in self._splits.items()},
            "pools": {k: {p: int(len(x)) for p, x in v["pools"].items()}
                      for k, v in self._splits.items()},
            "normalizer_path": str(self.norm_path),
            "camera_path": self.camera_path,
        }

    # ---------------- discovery / validation ----------------
    @staticmethod
    def _seed_tokens(meta):
        tokens = {"seed": {int(meta["seed"])}}
        for key, label in (("terrain_seeds", "terrain"), ("terrain_noise_seeds", "noise"),
                           ("camera_seeds", "camera")):
            vals = meta.get(key)
            if isinstance(vals, (list, tuple)):
                got = set()
                for v in vals:
                    if isinstance(v, (int, np.integer)) and not isinstance(v, bool):
                        got.add(int(v))
                tokens[label] = got
            else:
                tokens[label] = set()
        specs = meta.get("terrain_specs")
        if isinstance(specs, list):
            for s in specs:
                if isinstance(s, dict):
                    if isinstance(s.get("seed"), (int, np.integer)) and not isinstance(s.get("seed"), bool):
                        tokens["terrain"].add(int(s["seed"]))
                    if isinstance(s.get("noise_seed"), (int, np.integer)) and not isinstance(s.get("noise_seed"), bool):
                        tokens["noise"].add(int(s["noise_seed"]))
        return tokens

    def _discover(self):
        if not self.root.is_dir():
            raise FileNotFoundError("R8 data root not found: {}".format(self.root))
        seen_names = set()
        seed_owner = {}
        for split in ("train", "val"):
            d = self.root / split
            if not d.is_dir():
                raise FileNotFoundError("Missing split directory: {}".format(d))
            for rd in sorted(p for p in d.iterdir() if p.is_dir()):
                if rd.name in seen_names:
                    raise ValueError("Duplicate run directory name: {}".format(rd.name))
                seen_names.add(rd.name)
                meta = self._validate_meta(rd, split)
                tokens = self._seed_tokens(meta)
                for kind, values in tokens.items():
                    owner = seed_owner.setdefault(kind, {})
                    overlap = values & set(owner.keys())
                    if overlap and any(owner[v] != split for v in overlap):
                        raise ValueError(
                            "Val/train trajectory leak: {} seeds {} appear in both splits".format(
                                kind, sorted(overlap)))
                    if split == "val" and (values & set(owner.keys())):
                        raise ValueError("Duplicate {} seed in val: {}".format(kind, sorted(values)))
                    for v in values:
                        owner[int(v)] = split
                meta["name"] = rd.name
                meta["path"] = str(rd)
                meta["ticks_path"] = str(rd / "ticks.npz")
                meta["sensors_path"] = str(rd / "sensors.npz")
                self._runs.append(meta)
        if not any(r["split"] == "train" for r in self._runs):
            raise ValueError("No train runs found under {}".format(self.root))

    def _validate_meta(self, rd, split):
        for fn in ("bc.json", "ticks.npz", "sensors.npz"):
            if not (rd / fn).is_file():
                raise FileNotFoundError("Run {} missing {}".format(rd, fn))
        meta = _read_json(rd / "bc.json")
        if not isinstance(meta, dict):
            raise ValueError("bc.json must be an object: {}".format(rd))
        if meta.get("format") != FORMAT:
            raise ValueError("Bad format in {}: {!r}".format(rd, meta.get("format")))
        if meta.get("split") != split:
            raise ValueError("Split mismatch in {}: {}".format(rd, meta.get("split")))
        if meta.get("scenario") not in SCENARIOS:
            raise ValueError("Bad scenario in {}: {!r}".format(rd, meta.get("scenario")))
        if meta.get("student_executed") != 0:
            raise ValueError("student_executed must be 0 in {}".format(rd))
        if meta.get("cfg_mode") != "off":
            raise ValueError("cfg_mode must be off in {}".format(rd))
        if meta.get("full_stick") is not True:
            raise ValueError("full_stick must be true in {}".format(rd))
        if not isinstance(meta.get("seed"), int) or isinstance(meta.get("seed"), bool):
            raise ValueError("Bad seed in {}".format(rd))
        if not isinstance(meta.get("teacher_sha256"), str) or not meta.get("teacher_sha256"):
            raise ValueError("Missing teacher_sha256 in {}".format(rd))
        if not isinstance(meta.get("n"), int) or not isinstance(meta.get("steps"), int):
            raise ValueError("Bad n/steps in {}".format(rd))
        if meta["n"] <= 0 or meta["steps"] <= 0:
            raise ValueError("n/steps must be positive in {}".format(rd))
        return meta

    def _load_run(self, meta):
        with np.load(meta["ticks_path"], allow_pickle=False) as z:
            missing = [k for k in TICKS_KEYS if k not in z.files]
            if missing:
                raise ValueError("ticks.npz missing {} in {}".format(missing, meta["name"]))
            ticks = {k: np.asarray(z[k]) for k in TICKS_KEYS}
        live = ticks["live"]
        if live.ndim != 2:
            raise ValueError("live must be [T,N] in {}".format(meta["name"]))
        T, N = live.shape
        if meta["n"] != N or meta["steps"] != T:
            raise ValueError("bc.json n/steps={}/{} but ticks [T,N]=[{},{}] in {}".format(
                meta["n"], meta["steps"], T, N, meta["name"]))
        self._validate_ticks(meta["name"], ticks, T, N)
        if meta["split"] == "train":
            ticks["live"] = ticks["live"].astype(bool) & np.asarray(meta["stats"]["survived"], dtype=bool)[None, :]
        meta["T"], meta["N"] = T, N
        with np.load(meta["sensors_path"], allow_pickle=False) as z:
            if "upper" not in z.files:
                raise ValueError("sensors.npz missing upper in {}".format(meta["name"]))
            sensors = {"upper": np.asarray(z["upper"])}
            for i in range(N):
                for base in SENSOR_KEYS:
                    key = base + "_" + str(i)
                    if key not in z.files:
                        raise ValueError("sensors.npz missing {} in {}".format(key, meta["name"]))
                    sensors[key] = np.asarray(z[key])
        return _RunData(meta, ticks, sensors, meta["name"])

    @staticmethod
    def _validate_ticks(name, d, T, N):
        if d["state"].shape != (T, N, STATE_DIM):
            raise ValueError("Bad state shape {} in {}".format(d["state"].shape, name))
        if d["root"].shape != (T, N, 13) or d["post"].shape != (T, N, 13):
            raise ValueError("root/post must be [T,N,13] in {}".format(name))
        for key in ("cmd", "req", "teacher_cmd"):
            if d[key].shape != (T, N, 3):
                raise ValueError("{} must be [T,N,3] in {}".format(key, name))
        if d["teacher_target"].shape != (T, N, ACTION_DIM):
            raise ValueError("Bad teacher_target shape in {}".format(name))
        if d["slots"].shape != (T, N, SLOTS) or d["age"].shape != (T, N, SLOTS):
            raise ValueError("slots/age must be [T,N,4] in {}".format(name))
        if d["odom"].ndim != 3 or d["odom"].shape[:2] != (T, N) or d["odom"].shape[2] < 2:
            raise ValueError("odom must be [T,N,>=2] in {}".format(name))
        for key in ("estimate", "floor"):
            a = d[key]
            if a.ndim == 3 and a.shape[2] == 1:
                a = a[:, :, 0]
            if a.shape != (T, N):
                raise ValueError("{} must be [T,N] in {}".format(key, name))
        if d["feet"].shape != (T, N, 2, 3):
            raise ValueError("feet must be [T,N,2,3] in {}".format(name))
        if d["body_pos"].shape != (T, N, 30, 3) or d["body_lin_vel"].shape != (T, N, 30, 3):
            raise ValueError("body_pos/body_lin_vel must be [T,N,30,3] in {}".format(name))
        if d["foot_sole_rot"].shape != (T, N, 2, 6):
            raise ValueError("foot_sole_rot must be [T,N,2,6] in {}".format(name))
        if d["foot_contact"].shape != (T, N, 4):
            raise ValueError("foot_contact must be [T,N,4] in {}".format(name))
        if not np.all((d["foot_contact"] == 0) | (d["foot_contact"] == 1)):
            raise ValueError("foot_contact must be binary 0/1 in {}".format(name))
        if d["force"].ndim < 2 or d["force"].shape[:2] != (T, N):
            raise ValueError("force must start [T,N] in {}".format(name))
        ready = d["ready"]
        if ready.shape[:2] != (T, N) or ready.ndim not in (2, 3):
            raise ValueError("ready must start [T,N] in {}".format(name))
        if ready.ndim == 3 and ready.shape[2] not in (1, 4):
            raise ValueError("Bad ready shape in {}".format(name))
        if d["live"].shape != (T, N):
            raise ValueError("live must be [T,N] in {}".format(name))

    # ---------------- qualification ----------------
    @staticmethod
    def _cum_bad(arr):
        out = np.zeros((arr.shape[0] + 1, arr.shape[1]), dtype=np.int32)
        np.cumsum(arr.astype(np.int32), axis=0, out=out[1:])
        return out

    @classmethod
    def _classify_anchors(cls, req, t_idx, e_idx):
        """Original-request stop->full-stick restart and manual yaw only."""
        req_t = req[t_idx, e_idx]
        zero = np.max(np.abs(req), axis=2) <= REQ_ZERO_EPS
        c_zero = cls._cum_bad(zero)
        stopped_before = (c_zero[t_idx, e_idx] - c_zero[t_idx - 9, e_idx]) > 0
        full = req_t[:, 0] >= (FULL_STICK_MPS - REQ_FULL_EPS)
        stop_go = stopped_before & full
        turn = (~stop_go) & (np.abs(req_t[:, 2]) > TURN_YAW_EPS)
        straight = ~(stop_go | turn)
        return stop_go, turn, straight

    def _scan_run(self, rd, run_idx):
        d = rd.ticks
        T, N = rd.T, rd.N
        live = d["live"].astype(bool)
        state = d["state"]; root = d["root"]; cmd = d["cmd"]; req = d["req"]
        teacher_target = d["teacher_target"]; teacher_cmd = d["teacher_cmd"]
        slots = d["slots"]; age = d["age"]; odom = d["odom"]
        estimate = d["estimate"]; floor = d["floor"]; force = d["force"]
        feet = d["feet"]; ready = d["ready"]; body_pos = d["body_pos"]
        body_vel = d["body_lin_vel"]; foot_rot = d["foot_sole_rot"]
        ready_ok = ready.astype(bool)
        if ready_ok.ndim == 3:
            ready_ok = ready_ok.all(axis=2)
        if T < 30:
            return dict(run_idx=np.zeros(0, np.int32), t=np.zeros(0, np.int64),
                        env=np.zeros(0, np.int64), stop_go=np.zeros(0, bool),
                        turn=np.zeros(0, bool), straight=np.zeros(0, bool))
        ts = np.arange(9, T - 20, dtype=np.int64)
        if len(ts) == 0:
            return dict(run_idx=np.zeros(0, np.int32), t=np.zeros(0, np.int64),
                        env=np.zeros(0, np.int64), stop_go=np.zeros(0, bool),
                        turn=np.zeros(0, bool), straight=np.zeros(0, bool))
        lc = self._cum_bad(~live)
        ok = (lc[ts + 21] - lc[ts - 9]) == 0
        cs = self._cum_bad(~np.isfinite(state).all(axis=2))
        ok &= (cs[ts + 1] - cs[ts - 9]) == 0
        for arr in (cmd, req):
            c = self._cum_bad(~np.isfinite(arr).all(axis=2))
            ok &= (c[ts + 1] - c[ts - 9]) == 0
        for arr in (teacher_target, teacher_cmd):
            c = self._cum_bad(~np.isfinite(arr).all(axis=2))
            ok &= (c[ts + 20] - c[ts]) == 0
        cr = self._cum_bad(~np.isfinite(root).all(axis=2))
        ok &= (cr[ts + 21] - cr[ts - 9]) == 0
        for arr in (body_pos, body_vel, foot_rot):
            bad = ~np.isfinite(arr).all(axis=tuple(range(2, arr.ndim)))
            c = self._cum_bad(bad)
            ok &= (c[ts + 21] - c[ts + 1]) == 0
        ok &= np.isfinite(slots[ts]).all(axis=2)
        ok &= np.isfinite(age[ts]).all(axis=2)
        ok &= (slots[ts] >= 0).all(axis=2)
        ok &= np.isfinite(odom[ts]).all(axis=2)
        est = estimate[:, :, 0] if estimate.ndim == 3 else estimate
        flr = floor[:, :, 0] if floor.ndim == 3 else floor
        ok &= np.isfinite(est[ts]) & np.isfinite(flr[ts])
        ok &= ready_ok[ts]
        ok &= np.isfinite(force[ts]).all(axis=tuple(range(2, force.ndim)))
        ok &= np.isfinite(feet[ts]).all(axis=2).all(axis=2)
        ti, ei = np.nonzero(ok)
        if len(ti) == 0:
            return dict(run_idx=np.zeros(0, np.int32), t=np.zeros(0, np.int64),
                        env=np.zeros(0, np.int64), stop_go=np.zeros(0, bool),
                        turn=np.zeros(0, bool), straight=np.zeros(0, bool))
        t_idx = ts[ti].astype(np.int64)
        e_idx = ei.astype(np.int64)
        if t_idx.min() < 9 or t_idx.max() > T - 21:
            raise AssertionError("Anchor tick outside [9, T-21]")
        stop_go, is_turn, is_straight = self._classify_anchors(req, t_idx, e_idx)
        return dict(run_idx=np.full(len(t_idx), int(run_idx), np.int32),
                    t=t_idx, env=e_idx, stop_go=stop_go, turn=is_turn, straight=is_straight)

    def _build_index(self):
        for run_idx, run in enumerate(self._runs):
            self._run_data[run_idx] = self._load_run(run)
        for split in ("train", "val"):
            rows = dict(run_idx=[], t=[], env=[], stop_go=[], turn=[], straight=[])
            for run_idx, run in enumerate(self._runs):
                if run["split"] != split:
                    continue
                r = self._scan_run(self._run_data[run_idx], run_idx)
                for k in rows:
                    rows[k].append(r[k])
            if rows["t"]:
                run_idx_arr = np.concatenate(rows["run_idx"]).astype(np.int32)
                t_arr = np.concatenate(rows["t"]).astype(np.int32)
                env_arr = np.concatenate(rows["env"]).astype(np.int32)
                sg = np.concatenate(rows["stop_go"]).astype(bool)
                tn = np.concatenate(rows["turn"]).astype(bool)
                st = np.concatenate(rows["straight"]).astype(bool)
            else:
                run_idx_arr = np.zeros(0, np.int32); t_arr = np.zeros(0, np.int32)
                env_arr = np.zeros(0, np.int32); sg = tn = st = np.zeros(0, bool)
            self._splits[split] = dict(
                run_idx=run_idx_arr, t=t_arr, env=env_arr, n=int(len(t_arr)),
                pools=dict(stop_go=np.flatnonzero(sg), turn=np.flatnonzero(tn),
                           straight=np.flatnonzero(st)),
            )

    # ---------------- normalizer (always new train) ----------------
    def _future_fit_positions(self, run_idx, train_samples):
        """Fixed-seed per-lane stratified subsample within one run."""
        pos = np.flatnonzero(train_samples["run_idx"] == run_idx)
        total_q = int(train_samples["n"])
        if len(pos) == 0 or total_q <= FUTURE_FIT_LIMIT:
            return pos
        quota = max(1, int(round(float(FUTURE_FIT_LIMIT) * len(pos) / total_q)))
        envs = train_samples["env"][pos]
        lanes = [(int(e), pos[envs == e]) for e in np.unique(envs)]
        quota = min(len(pos), max(quota, len(lanes)))
        sizes = np.array([len(p) for _, p in lanes], np.float64)
        raw = sizes * (quota / sizes.sum())
        alloc = np.maximum(1, np.floor(raw).astype(np.int64))
        alloc = np.minimum(alloc, sizes.astype(np.int64))
        while int(alloc.sum()) < quota:
            room = [i for i in range(len(lanes)) if alloc[i] < len(lanes[i][1])]
            if not room:
                break
            i = max(room, key=lambda k: (raw[k] - alloc[k], k))
            alloc[i] += 1
        while int(alloc.sum()) > quota:
            reducible = [i for i in range(len(lanes)) if alloc[i] > 1]
            if not reducible:
                break
            i = min(reducible, key=lambda k: (raw[k] - alloc[k], k))
            alloc[i] -= 1
        rng = np.random.default_rng(FUTURE_FIT_SEED + int(run_idx))
        parts = []
        for (_, p), k in zip(lanes, alloc):
            k = int(k)
            if k >= len(p):
                parts.append(p)
            else:
                chosen = rng.choice(len(p), size=k, replace=False)
                parts.append(np.sort(p[chosen]))
        out = np.concatenate(parts)
        out.sort()
        return out

    def _fit_normalizer(self):
        totals = {k: None for k in ("state", "command", "action", "future_state")}
        squares = {k: None for k in ("state", "command", "action", "future_state")}
        counts = {k: 0 for k in totals}
        train_samples = self._splits["train"]

        def accum(key, values):
            values = np.asarray(values, dtype=np.float64)
            if not np.isfinite(values).all():
                raise ValueError("Non-finite {} in train normalizer".format(key))
            s = values.sum(axis=0)
            q = np.square(values).sum(axis=0)
            totals[key] = s if totals[key] is None else totals[key] + s
            squares[key] = q if squares[key] is None else squares[key] + q
            counts[key] += int(values.shape[0])

        for run_idx, run in enumerate(self._runs):
            if run["split"] != "train":
                continue
            rd = self._run_data[run_idx]
            d = rd.ticks
            live = d["live"].astype(bool)
            state = d["state"]; cmd = d["cmd"]; target = d["teacher_target"]
            T = state.shape[0]
            for start in range(0, T, 128):
                sl = slice(start, min(T, start + 128))
                mask = live[sl]
                if mask.any():
                    s = np.asarray(state[sl], dtype=np.float64)[mask]
                    s[:, 61:64] = 0.0  # mask base linear velocity before stats
                    accum("state", s)
                    accum("command", np.asarray(cmd[sl], dtype=np.float64)[mask])
                    accum("action", np.asarray(target[sl], dtype=np.float64)[mask])
            pos = self._future_fit_positions(run_idx, train_samples)
            if len(pos):
                t_all = train_samples["t"][pos]
                e_all = train_samples["env"][pos]
                for start in range(0, len(pos), 128):
                    sl = slice(start, min(len(pos), start + 128))
                    fut = _future_for_samples(rd.ticks, t_all[sl], e_all[sl])
                    accum("future_state", fut.reshape(-1, FUTURE_DIM))
        fields = {}
        for key in ("state", "command", "action", "future_state"):
            if totals[key] is None:
                raise ValueError("No train data for normalizer field {}".format(key))
            mean = totals[key] / counts[key]
            var = np.maximum(squares[key] / counts[key] - mean * mean, 0.0)
            std = np.sqrt(var)
            std[std < 1e-5] = 1.0
            if key == "future_state":
                mean[CONTACT_SLICE] = 0.0
                std[CONTACT_SLICE] = 1.0
            fields[key] = dict(mean=mean.tolist(), std=std.tolist(), count=int(counts[key]))
        return dict(
            format=NORMALIZER_FORMAT,
            fit_split="train",
            fit_seeds=[int(r["seed"]) for r in self._runs if r["split"] == "train"],
            fit_episode_ids=[r["name"] for r in self._runs if r["split"] == "train"],
            future_offset_steps=1,
            history=HISTORY,
            horizon=HORIZON,
            fields=fields,
        )

    def _set_stats(self, norm):
        fields = norm["fields"]
        self.mean_state = np.asarray(fields["state"]["mean"], np.float32)
        self.std_state = np.asarray(fields["state"]["std"], np.float32)
        self.mean_cmd = np.asarray(fields["command"]["mean"], np.float32)[:3]
        self.std_cmd = np.asarray(fields["command"]["std"], np.float32)[:3]
        self.mean_act = np.asarray(fields["action"]["mean"], np.float32)
        self.std_act = np.asarray(fields["action"]["std"], np.float32)
        self.mean_fut = np.asarray(fields["future_state"]["mean"], np.float32)
        self.std_fut = np.asarray(fields["future_state"]["std"], np.float32)

    # ---------------- data access ----------------
    def _frame_lookup(self, lane, slot_time, env, run_name, t):
        times = lane["depth_time"]
        idx = lane["_lookup"].get(float(slot_time))
        if idx is None:
            j = int(np.searchsorted(times, slot_time - 1e-6, side="left"))
            cand = [c for c in (j - 1, j, j + 1) if 0 <= c < len(times)]
            if not cand:
                raise ValueError("No depth frame for slot {} in {}".format(slot_time, run_name))
            idx = min(cand, key=lambda c: abs(float(times[c]) - float(slot_time)))
            if abs(float(times[idx]) - float(slot_time)) > 1e-4:
                raise ValueError("Slot {} not found in depth_time for {}".format(slot_time, run_name))
        avail = float(lane["depth_available_time"][idx])
        if avail > t * DT + 1e-7:
            raise ValueError("Future depth at {} env {} tick {}: available {} > {}".format(
                run_name, env, t, avail, t * DT))
        return int(idx)

    def _pad_pose(self, arr, t, env):
        """Pose for tick t, lane env (array axes are [T, N, ...])."""
        a = np.asarray(arr)
        v = np.asarray(a[int(t), int(env)], dtype=np.float64).reshape(-1)
        if v.size == 2:
            return np.array([v[0], v[1], 0.0], dtype=np.float64)
        if v.size >= 3:
            return v[:3].astype(np.float64)
        raise ValueError("Bad odom width {}".format(v.size))

    @staticmethod
    def _scalar_field(arr, t, env):
        """Scalar for tick t, lane env (array axes are [T, N, ...])."""
        a = np.asarray(arr)
        v = np.asarray(a[int(t), int(env)])
        if v.size != 1:
            raise ValueError("Expected scalar field, got shape {}".format(v.shape))
        return float(v.reshape(-1)[0])

    def _project_slot(self, run_idx, rd, env, frame_idx):
        """Reuse upstream depth_to_pointmap_np for one captured slot frame."""
        key = (int(run_idx), int(env), int(frame_idx))
        val = self._frame_cache.get(key)
        if val is not None:
            self._frame_cache.move_to_end(key)
            return val
        lane = rd.lanes[env]
        depth = np.asarray(lane["depth"][frame_idx], dtype=np.float32) * 0.001
        valid = np.asarray(lane["depth_valid"][frame_idx], dtype=bool)
        k = np.asarray(lane["depth_intrinsics"])
        if k.ndim >= 2 and k.shape != (3, 3) and k.shape[0] == lane["depth"].shape[0]:
            K = k[frame_idx]
        else:
            K = k
        ftime = float(lane["depth_time"][frame_idx])
        ktick = int(round(ftime / DT))
        if ktick < 0 or ktick >= rd.T:
            raise ValueError("Captured frame tick {} out of range".format(ktick))
        quat = rd.ticks["root"][ktick, env, 3:7]
        joints = rd.ticks["state"][ktick, env, :29]
        proj = depth_to_pointmap_np(
            depth, valid, K, np.zeros((2, 3), dtype=np.float32),
            quat, joints, camera=self.camera_path)
        self._frame_cache[key] = proj
        if len(self._frame_cache) > self.FRAME_CACHE:
            self._frame_cache.popitem(last=False)
        return proj

    def _obs_for_samples(self, run_ids, t_arr, env_arr):
        B = len(run_ids)
        states = np.empty((B, HISTORY, STATE_DIM), np.float32)
        commands = np.empty((B, HISTORY, 3), np.float32)
        uppers = np.empty((B, HISTORY, 15), np.float32)
        ages = np.empty((B, SLOTS), np.float32)
        pms = np.empty((B, SLOTS, 4, PM_H, PM_W), np.float32)
        for j in range(B):
            ri = int(run_ids[j]); t = int(t_arr[j]); e = int(env_arr[j])
            rd = self._run_data[ri]
            if t < 9 or t >= rd.T:
                raise ValueError("Anchor tick {} out of range".format(t))
            raw_state = np.asarray(rd.ticks["state"][t - 9:t + 1, e], np.float32).copy()
            raw_state[:, 61:64] = 0.0
            states[j] = (raw_state - self.mean_state) / self.std_state
            raw_cmd = np.asarray(rd.ticks["cmd"][t - 9:t + 1, e, :3], np.float32)
            commands[j] = (raw_cmd - self.mean_cmd) / self.std_cmd
            uppers[j] = rd.upper_ref
            slots = np.asarray(rd.ticks["slots"][t, e], np.float64)
            ages[j] = np.asarray(rd.ticks["age"][t, e], np.float32)
            lane = rd.lanes[e]
            frames = []
            cap_pos = np.empty((SLOTS, 3), np.float64)
            cap_yaw = np.empty(SLOTS, np.float64)
            for s in range(SLOTS):
                fi = self._frame_lookup(lane, slots[s], e, rd.name, t)
                frames.append(self._project_slot(ri, rd, e, fi))
                ktick = int(round(float(lane["depth_time"][fi]) / DT))
                if ktick < 0 or ktick >= rd.T:
                    raise ValueError("Capture tick out of range")
                cap_pos[s] = self._pad_pose(rd.ticks["odom"], ktick, e)
                cap_yaw[s] = self._scalar_field(rd.ticks["estimate"], ktick, e)
            pos = self._pad_pose(rd.ticks["odom"], t, e)
            yaw = self._scalar_field(rd.ticks["estimate"], t, e)
            floor = self._scalar_field(rd.ticks["floor"], t, e)
            pms[j] = align_np(np.stack(frames, axis=0), cap_pos, cap_yaw, pos, yaw, floor)
        return dict(
            state=np.ascontiguousarray(states, dtype=np.float32),
            base_velocity_valid=np.zeros((B, HISTORY), dtype=np.bool_),
            command=np.ascontiguousarray(commands, dtype=np.float32),
            upper_reference=np.ascontiguousarray(uppers, dtype=np.float32),
            pointmap=np.ascontiguousarray(pms, dtype=np.float32),
            depth_age=np.ascontiguousarray(ages, dtype=np.float32),
        )

    def _action_for_samples(self, run_ids, t_arr, env_arr):
        B = len(run_ids)
        out = np.empty((B, HORIZON, ACTION_DIM), np.float32)
        for j in range(B):
            rd = self._run_data[int(run_ids[j])]
            t = int(t_arr[j]); e = int(env_arr[j])
            raw = np.asarray(rd.ticks["teacher_target"][t:t + HORIZON, e], np.float32)
            out[j] = (raw - self.mean_act) / self.std_act
        return np.ascontiguousarray(out, dtype=np.float32)

    def _future_normalized_for_samples(self, run_ids, t_arr, env_arr):
        run_ids_arr = np.asarray(run_ids, dtype=np.int64)
        t_arr_i = np.asarray(t_arr, dtype=np.int64)
        env_arr_i = np.asarray(env_arr, dtype=np.int64)
        B = len(run_ids_arr)
        raw = np.empty((B, HORIZON, FUTURE_DIM), np.float32)
        for ri in np.unique(run_ids_arr):
            pos = np.flatnonzero(run_ids_arr == ri)
            raw[pos] = _future_for_samples(
                self._run_data[int(ri)].ticks, t_arr_i[pos], env_arr_i[pos])
        out = (raw - self.mean_fut) / self.std_fut
        out[..., CONTACT_SLICE] = raw[..., CONTACT_SLICE]
        return np.ascontiguousarray(out, dtype=np.float32)

    # ---------------- public API ----------------
    def _draw(self, batch_size, split, rng):
        if split not in ("train", "val"):
            raise ValueError("split must be 'train' or 'val'")
        if not isinstance(batch_size, (int, np.integer)) or int(batch_size) <= 0:
            raise ValueError("batch_size must be positive")
        d = self._splits[split]
        if d["n"] <= 0:
            raise ValueError("No qualified samples in split {!r}".format(split))
        if rng is None:
            rng = np.random.default_rng()
        if not hasattr(rng, "integers"):
            raise TypeError("rng must be numpy.random.Generator")
        B = int(batch_size)
        if split == "val":
            ids = rng.integers(0, d["n"], size=B)
            return d["run_idx"][ids], d["t"][ids], d["env"][ids]
        stop_go = d["pools"]["stop_go"]
        turn = d["pools"]["turn"]
        p_stop = 0.10 if len(stop_go) else 0.0
        p_turn = 0.10 if len(turn) else 0.0
        probabilities = [1.0 - p_stop - p_turn, p_stop, p_turn]
        counts = rng.multinomial(B, probabilities)
        chunks = []
        if counts[0]:
            chunks.append(rng.integers(0, d["n"], size=int(counts[0])))
        if counts[1]:
            chunks.append(stop_go[rng.integers(0, len(stop_go), size=int(counts[1]))])
        if counts[2]:
            chunks.append(turn[rng.integers(0, len(turn), size=int(counts[2]))])
        ids = np.concatenate(chunks)
        ids = ids[rng.permutation(len(ids))]
        return d["run_idx"][ids], d["t"][ids], d["env"][ids]

    def batch(self, batch_size, split="train", rng=None):
        run_ids, ts, envs = self._draw(batch_size, split, rng)
        obs = self._obs_for_samples(run_ids, ts, envs)
        action = self._action_for_samples(run_ids, ts, envs)
        return obs, action

    def supervised(self, batch_size, split="train", rng=None):
        run_ids, ts, envs = self._draw(batch_size, split, rng)
        obs = self._obs_for_samples(run_ids, ts, envs)
        action = self._action_for_samples(run_ids, ts, envs)
        future = self._future_normalized_for_samples(run_ids, ts, envs)
        return {"obs": obs, "action": action, "future_state": future}

    def __len__(self):
        return int(self._splits.get("train", {}).get("n", 0))
