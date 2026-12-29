#!/usr/bin/env python3
"""Read-only auditor for R8 pure-teacher BC datasets.

The input directory contains train/ and val/ split directories, each holding
bc_collect.py run directories with exactly bc.json, ticks.npz and sensors.npz.
The auditor loads only the arrays needed for per-tick checks/statistics and
never writes, copies, deletes or mutates any input file.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
from collections import defaultdict
from pathlib import Path
from typing import Any

import numpy as np

import bc_native

HERE = Path(__file__).resolve().parent
DT = 0.02
FULL_STICK_MPS = np.float32(0.55)
STRAIGHT_TICKS = 740
STRAIGHT_START_TICK = 30
TURN_TICKS = 793
TURN_START_TICK = 460
RESTART_TICK_1_5S = 75          # 1.5 s at 50 Hz
TRAIN_WINDOW_20 = 20
LEGAL_START_TICK = 9            # BCData anchors require 10-frame history t-9..t and t+20<T
LEAD_TICKS = 30
STAIRS_DOWN = "stairs_down"
ALL_TERRAINS = (STAIRS_DOWN,) + tuple(bc_native.SCENARIOS)
REQUIRED_FILES = {"bc.json", "ticks.npz", "sensors.npz"}
REQUIRED_TICKS = {
    "state": (114,), "root": (13,), "cmd": (3,), "req": (3,), "teacher_target": (29,),
    "teacher_cmd": (3,), "teacher_input": (3,), "slots": (4,), "age": (4,), "odom": (3,),
    "estimate": (), "floor": (), "force": (4,), "feet": (2, 3), "post": (13,),
    "body_pos": (30, 3), "body_lin_vel": (30, 3), "foot_sole_rot": (2, 6),
    "foot_contact": (4,), "bad": (),
}


def expected_straight_requests() -> np.ndarray:
    req = np.zeros((STRAIGHT_TICKS, 3), dtype=np.float32)
    req[STRAIGHT_START_TICK:, 0] = FULL_STICK_MPS
    return req


def expected_turn_requests(route_dir: Path | str | None = None) -> np.ndarray:
    """Load the reviewed old stop waveform and enforce the R8 full-stick tail."""
    d = Path(route_dir) if route_dir is not None else HERE.parent / "r7_review_20261225"
    meta_path, npz_path = d / "route_commands.json", d / "route_commands.npz"
    meta = json.loads(meta_path.read_text())
    with np.load(npz_path, allow_pickle=False) as z:
        x = np.asarray(z["stop"], dtype=np.float32).copy()
    if hashlib.sha256(x.tobytes()).hexdigest() != meta["sha256_le_float32"]["stop"]:
        raise ValueError("route_commands stop waveform hash mismatch")
    if x.shape != (TURN_TICKS, 3):
        raise ValueError(f"route_commands stop shape {x.shape}")
    x[TURN_START_TICK:, 0] = FULL_STICK_MPS
    return x


def _sha256_file(path: Path | str) -> str:
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def expected_requests_base(terrain: str, motion: str, n: int, seed: int, steps: int,
                           route_dir: Path | str | None = None,
                           split: str | None = None) -> np.ndarray:
    """Resolve the original [T,3] request template for a terrain."""
    if terrain == STAIRS_DOWN:
        if motion == "straight":
            base = expected_straight_requests()
        elif motion == "turn":
            base = expected_turn_requests(route_dir)
            if split == "train" and int(steps) == 993:
                base = np.concatenate([
                    base,
                    np.full((200, 3), (0.55, 0.0, 0.0), dtype=np.float32),
                ], axis=0)
        else:
            raise ValueError(f"bad stairs_down motion {motion!r}")
        return np.asarray(base, dtype=np.float32)
    if terrain not in bc_native.SCENARIOS:
        raise ValueError(f"unknown terrain {terrain!r}")
    expected_motion = bc_native.motion_scenario(terrain)
    if motion != expected_motion:
        raise ValueError(f"terrain {terrain} motion {motion!r} != {expected_motion!r}")
    return np.asarray(bc_native.requests_for(terrain), dtype=np.float32)


def expected_original_yaw_signs(motion: str, split: str, n: int) -> np.ndarray:
    """Derive per-lane signs from train+turn only; odd zero-based lanes flip yaw."""
    signs = np.ones(int(n), dtype=np.float32)
    if split == "train" and motion == "turn":
        signs[1::2] = np.float32(-1.0)
    return signs


def _broadcast_expected(expected: np.ndarray, T: int, N: int, key: str,
                        motion: str, split: str) -> np.ndarray:
    e = np.asarray(expected, dtype=np.float32)
    if e.ndim == 2:
        if e.shape[1] != 3 or e.shape[0] < T:
            raise ValueError(f"expected request template {key} shape {e.shape} cannot cover T={T}")
        base = e[:T]
        signs = expected_original_yaw_signs(motion, split, N)
        out = np.empty((T, N, 3), dtype=np.float32)
        out[:, :, 0] = base[:, None, 0]
        out[:, :, 1] = base[:, None, 1]
        out[:, :, 2] = base[:, None, 2] * signs[None, :]
        return out
    if e.ndim == 3:
        if e.shape[2] != 3 or e.shape[0] < T or e.shape[1] != N:
            raise ValueError(f"per-lane expected schedule {key} shape {e.shape} cannot cover T={T},N={N}")
        return e[:T]
    raise ValueError(f"expected request schedule {key} bad ndim {e.ndim}")


def _quat_yaw(q: np.ndarray) -> float:
    x, y, z, w = (float(v) for v in q)
    return float(np.arctan2(2.0 * (w * z + x * y), 1.0 - 2.0 * (y * y + z * z)))


def _quat_tilt_deg(q: np.ndarray) -> float:
    q = np.asarray(q, dtype=np.float64)
    n = float(np.dot(q, q))
    if not np.isfinite(n) or n <= 1e-12:
        return 180.0
    c = float(np.clip(1.0 - 2.0 * (q[0] * q[0] + q[1] * q[1]) / n, -1.0, 1.0))
    return float(np.degrees(np.arccos(c)))


def _is_finite(x: np.ndarray) -> bool:
    return bool(np.isfinite(np.asarray(x)).all())


def _shape_ok(arr: np.ndarray, expected: tuple[int, ...], prefix: tuple[int, ...]) -> bool:
    return tuple(arr.shape) == prefix + expected


def _discover_runs(data_dir: Path) -> tuple[list[tuple[str | None, Path]], list[str], list[str]]:
    """Return (runs, splits_present, structure_errors)."""
    errors: list[str] = []
    if not data_dir.is_dir():
        return [], [], [f"input directory not found: {data_dir}"]
    if (data_dir / "bc.json").exists() or (data_dir / "ticks.npz").exists() or (data_dir / "sensors.npz").exists():
        return [(None, data_dir)], [], []
    runs: list[tuple[str | None, Path]] = []
    splits: list[str] = []
    for split in ("train", "val"):
        d = data_dir / split
        if d.exists():
            if not d.is_dir():
                errors.append(f"{split} is not a directory")
                continue
            splits.append(split)
            children = sorted(p for p in d.iterdir() if p.is_dir())
            for p in children:
                runs.append((split, p))
            for p in sorted(d.iterdir()):
                if not p.is_dir():
                    errors.append(f"unexpected non-run file in {split}: {p.name}")
    if not runs:
        errors.append("no run directories found under train/val (or direct run dir)")
    return runs, splits, errors


def _load_run(run_dir: Path, split_dir: str | None,
              expected_overrides: dict[str, np.ndarray | None],
              expected_errors: dict[str, str], accepted_dir: Path,
              cache: dict[str, Any],
              route_commands_dir: Path | str | None) -> dict[str, Any]:
    rel = str(run_dir)
    out: dict[str, Any] = {
        "path": str(run_dir), "relative_path": run_dir.name,
        "split": split_dir, "terrain": None, "motion": None,
        "scenario": None, "seed": None, "n": None, "steps": None,
        "requested_steps": None, "steps_complete": None,
        "teacher_sha256": None, "meta_ok": False, "errors": [], "trajectories": [],
        "teacher_identity_ok": False, "no_student_action_ok": False,
        "expected_teacher_path": None, "expected_teacher_sha256": None,
        "derived_yaw_signs": None,
    }
    errs = out["errors"]

    def err(msg: str) -> None:
        errs.append(msg)

    files = {p.name for p in run_dir.iterdir() if p.is_file()}
    if files != REQUIRED_FILES:
        err(f"three-file contract mismatch: files={sorted(files)}")
        return out
    try:
        meta = json.loads((run_dir / "bc.json").read_text())
    except Exception as exc:
        err(f"bc.json unreadable: {exc}")
        return out
    if not isinstance(meta, dict):
        err("bc.json is not an object")
        return out
    required_meta = ("format", "split", "seed", "scenario", "teacher_sha256",
                     "student_executed", "cfg_mode", "full_stick", "n", "steps", "requested_steps")
    for k in required_meta:
        if k not in meta:
            err(f"bc.json missing {k}")
    if errs:
        return out
    out["split"] = meta["split"]
    out["scenario"] = meta["scenario"]
    out["seed"] = meta["seed"]
    out["n"] = meta["n"]
    out["steps"] = meta["steps"]
    out["requested_steps"] = meta["requested_steps"]
    out["teacher_sha256"] = meta["teacher_sha256"]
    if meta["format"] != "r8_teacher_bc_v1":
        err(f"bad format {meta['format']!r}")
    if meta["split"] not in ("train", "val"):
        err(f"bad split {meta['split']!r}")
    if split_dir is not None and meta["split"] != split_dir:
        err(f"meta split {meta['split']!r} != directory split {split_dir!r}")
    if not isinstance(meta["seed"], int) or isinstance(meta["seed"], bool):
        err("seed must be int")
    if not isinstance(meta["n"], int) or meta["n"] < 1:
        err("n must be positive int")
    if not isinstance(meta["steps"], int) or meta["steps"] < 1:
        err("steps must be positive int")
    if not isinstance(meta["requested_steps"], int) or isinstance(meta["requested_steps"], bool) \
            or meta["requested_steps"] < 1:
        err("requested_steps must be positive int")
    elif isinstance(meta["steps"], int) and meta["steps"] > meta["requested_steps"]:
        err(f"steps {meta['steps']} exceeds requested_steps {meta['requested_steps']}")

    # Resolve terrain and the terrain-specific teacher reference.
    if "terrain" in meta and meta.get("terrain") == STAIRS_DOWN:
        terrain = STAIRS_DOWN
        scen = meta.get("scenario")
        motion = meta.get("motion", scen)
        if scen not in ("straight", "turn") or motion != scen:
            err(f"stairs_down scenario/motion must match straight or turn, got {scen!r}/{motion!r}")
            terrain = None
            motion = None
        out["terrain"] = terrain
        out["motion"] = motion
        tp = accepted_dir / "stairs_down.pt"
        try:
            tkey = str(tp)
            if tkey not in cache["teacher_sha"]:
                cache["teacher_sha"][tkey] = _sha256_file(tp) if tp.is_file() else None
            expected_teacher_sha = cache["teacher_sha"][tkey]
            if expected_teacher_sha is None:
                raise FileNotFoundError(f"teacher checkpoint not found: {tp}")
            out["expected_teacher_path"] = str(tp)
            out["expected_teacher_sha256"] = expected_teacher_sha
        except Exception as exc:
            expected_teacher_sha = None
            err(f"stairs_down teacher reference unavailable: {type(exc).__name__}: {exc}")
    elif "terrain" in meta:
        terrain = meta.get("terrain")
        if terrain not in bc_native.SCENARIOS:
            err(f"bad native terrain {terrain!r}; expected one of {bc_native.SCENARIOS}")
            terrain = None
        motion = meta.get("motion")
        if terrain is not None:
            em = bc_native.motion_scenario(terrain)
            if motion != em:
                err(f"meta motion {motion!r} != terrain motion {em!r}")
            if meta.get("scenario") != terrain:
                err(f"native scenario {meta.get('scenario')!r} != terrain {terrain!r}")
            motion = em
        out["terrain"] = terrain
        out["motion"] = motion
        if terrain is not None:
            try:
                tp = Path(bc_native.teacher_path_for(terrain, accepted_dir=accepted_dir))
                tkey = str(tp)
                if tkey not in cache["teacher_sha"]:
                    cache["teacher_sha"][tkey] = _sha256_file(tp) if tp.is_file() else None
                expected_teacher_sha = cache["teacher_sha"][tkey]
                if expected_teacher_sha is None:
                    raise FileNotFoundError(f"teacher checkpoint not found: {tp}")
                out["expected_teacher_path"] = str(tp)
                out["expected_teacher_sha256"] = expected_teacher_sha
            except Exception as exc:
                expected_teacher_sha = None
                err(f"terrain teacher reference unavailable for {terrain}: {type(exc).__name__}: {exc}")
        else:
            expected_teacher_sha = None
    else:
        # Legacy bc_collect.py produces only stairs_down (meta scenario is straight/turn).
        if meta["scenario"] not in ("straight", "turn"):
            err(f"legacy stairs_down scenario must be straight or turn, got {meta['scenario']!r}")
            terrain = None
            motion = None
        else:
            terrain = STAIRS_DOWN
            motion = meta["scenario"]
        out["terrain"] = terrain
        out["motion"] = motion
        tp = accepted_dir / "stairs_down.pt"
        try:
            tkey = str(tp)
            if tkey not in cache["teacher_sha"]:
                cache["teacher_sha"][tkey] = _sha256_file(tp) if tp.is_file() else None
            expected_teacher_sha = cache["teacher_sha"][tkey]
            if expected_teacher_sha is None:
                raise FileNotFoundError(f"teacher checkpoint not found: {tp}")
            out["expected_teacher_path"] = str(tp)
            out["expected_teacher_sha256"] = expected_teacher_sha
        except Exception as exc:
            expected_teacher_sha = None
            err(f"stairs_down teacher reference unavailable: {type(exc).__name__}: {exc}")

    if expected_teacher_sha is not None and meta["teacher_sha256"] != expected_teacher_sha:
        err(f"teacher_sha256 does not match terrain-specific teacher for {out.get('terrain')}")
    if out.get("terrain") in bc_native.SCENARIOS and meta.get("teacher_path"):
        try:
            if Path(meta["teacher_path"]).expanduser().resolve() != Path(out["expected_teacher_path"]).expanduser().resolve():
                err(f"teacher_path {meta['teacher_path']!r} != terrain-specific {out['expected_teacher_path']!r}")
        except Exception as exc:
            err(f"teacher_path invalid: {type(exc).__name__}: {exc}")
    if meta["student_executed"] != 0 or meta["cfg_mode"] != "off" or meta["full_stick"] is not True:
        err("meta does not declare pure teacher / cfg off / full_stick")
    out["teacher_identity_ok"] = bool(
        expected_teacher_sha is not None and meta["teacher_sha256"] == expected_teacher_sha
    )
    out["no_student_action_ok"] = (meta["student_executed"] == 0 and meta["cfg_mode"] == "off")
    if out["terrain"] is not None and out["motion"] is not None:
        out["derived_yaw_signs"] = [
            int(v) for v in expected_original_yaw_signs(out["motion"], meta["split"], int(meta["n"]))
        ]
    out["meta_ok"] = not errs
    if errs:
        return out

    terrain, motion = out["terrain"], out["motion"]
    N, T = int(meta["n"]), int(meta["steps"])
    try:
        with np.load(run_dir / "ticks.npz", allow_pickle=False) as z:
            tick_keys = set(z.files)
            x = {k: np.asarray(z[k]) for k in tick_keys}
        with np.load(run_dir / "sensors.npz", allow_pickle=False) as z:
            sens_keys = set(z.files)
            # Load metadata/time arrays and valid masks; large depth images are shape-checked lazily.
            tim = {}
            for k in sens_keys:
                if k == "upper" or k == "scales" or k == "defaults" or any(
                    k.startswith(f"{stem}_") for stem in
                    ("depth_valid", "depth_time", "depth_available_time", "depth_intrinsics")
                ):
                    tim[k] = np.asarray(z[k])
            depth_shapes = {k: tuple(z[k].shape) for k in sens_keys if k.startswith("depth_") and not any(
                k.startswith(f"{stem}_") for stem in ("depth_valid", "depth_time", "depth_available_time", "depth_intrinsics")
            )}
    except Exception as exc:
        err(f"npz unreadable: {exc}")
        out["meta_ok"] = False
        return out

    for k in REQUIRED_TICKS:
        if k not in x:
            err(f"ticks missing {k}")
            continue
        if not _shape_ok(x[k], REQUIRED_TICKS[k], (T, N)):
            err(f"ticks {k} shape {x[k].shape} != {(T, N) + REQUIRED_TICKS[k]}")
    if "live" not in x or tuple(x["live"].shape) != (T, N):
        err(f"live shape bad: {None if 'live' not in x else x['live'].shape}")
    if "ready" not in x or tuple(x["ready"].shape) != (T, N):
        err(f"ready shape bad: {None if 'ready' not in x else x['ready'].shape}")
    scheduled_ok = True
    if "scheduled" in x and (tuple(x["scheduled"].shape) != (T, N, 3) or not np.array_equal(x["scheduled"], x["req"])):
        scheduled_ok = False
        err("scheduled must equal req")
    if any("student" in k.lower() for k in tick_keys | sens_keys):
        err("student field present in ticks/sensors")
        out["no_student_action_ok"] = False
    if x.get("live") is not None and x["live"].dtype != bool:
        err("live must be bool")
    if "bad" in x and x["bad"].dtype != bool:
        err(f"bad must be bool [T,N], got {x['bad'].dtype} {x['bad'].shape}")
    if x.get("ready") is not None and x["ready"].dtype != bool:
        err("ready must be bool")
    if "foot_contact" in x and not np.isin(x["foot_contact"], (0, 1)).all():
        err("foot_contact must be 0/1")
    for k in REQUIRED_TICKS:
        if k in x and k not in ("live", "ready") and not _is_finite(x[k]):
            err(f"non-finite ticks {k}")
    if "upper" not in tim or np.asarray(tim["upper"]).shape != (14,) or not _is_finite(tim["upper"]):
        err("sensors upper must be finite (14,)")
    for k in ("scales", "defaults"):
        if k not in tim or not _is_finite(tim[k]):
            err(f"sensors missing/nonfinite {k}")
    lane_sensor: list[dict[str, Any]] = []
    for i in range(N):
        keys = {stem: f"{stem}_{i}" for stem in
                ("depth", "depth_valid", "depth_time", "depth_available_time", "depth_intrinsics")}
        if not keys["depth_valid"] in tim:
            err(f"missing sensor {keys['depth_valid']}")
            lane_sensor.append({})
            continue
        valid = tim[keys["depth_valid"]]
        dtm = tim[keys["depth_time"]]
        dav = tim[keys["depth_available_time"]]
        intr = tim[keys["depth_intrinsics"]]
        dly = depth_shapes.get(keys["depth"], None)
        if dly is None:
            err(f"missing sensor {keys['depth']}")
        elif len(dly) != 3 or dly[1:] != (54, 96):
            err(f"sensor {keys['depth']} shape bad {dly}")
        if tuple(valid.shape) != tuple(dly or ()):
            err(f"sensor {keys['depth_valid']} shape {valid.shape} != {dly}")
        if dtm.ndim != 1 or dav.shape != dtm.shape or intr.shape != (dtm.shape[0], 3, 3):
            err(f"sensor shapes bad lane {i}")
        if not (_is_finite(dtm) and _is_finite(dav) and _is_finite(intr) and np.isfinite(valid.astype(np.float32)).all()):
            err(f"sensor nonfinite lane {i}")
        if dtm.ndim == 1 and len(dtm) > 1 and np.any(np.diff(dtm) < -1e-6):
            err(f"depth_time not sorted lane {i}")
        lane_sensor.append({"valid": valid, "time": dtm, "avail": dav, "intrinsics": intr})
    if errs:
        # Keep structural errors but don't fabricate metrics for malformed data.
        out["meta_ok"] = False
        return out

    key = f"{terrain}:{motion}"
    exp_error = None
    expected_ok = None
    requested_steps = int(meta["requested_steps"])
    split = str(meta["split"])
    cache_key = f"{key}:{split}:{N}:{int(meta['seed'])}:{requested_steps}"
    base = None
    if key in expected_overrides:
        base = expected_overrides[key]
        if base is None:
            exp_error = expected_errors.get(key, "not provided")
    elif cache_key in cache["expected"]:
        base, exp_error = cache["expected"][cache_key]
    elif cache.get("expected_error", {}).get(key):
        base = None
        exp_error = cache["expected_error"][key]
    else:
        try:
            base = expected_requests_base(
                terrain, motion, N, int(meta["seed"]), requested_steps, route_commands_dir,
                split=split,
            )
            cache["expected"][cache_key] = (base, None)
        except Exception as exc:
            base = None
            exp_error = f"{type(exc).__name__}: {exc}"
            cache.setdefault("expected_error", {})[key] = exp_error
    if expected_ok is None:
        if base is not None:
            try:
                expected_ok = _broadcast_expected(base, T, N, key, motion, split)
            except Exception as exc:
                exp_error = f"{type(exc).__name__}: {exc}"
                expected_ok = None
        if expected_ok is None:
            expected_errors[key] = exp_error or "not provided"
            err(f"expected request schedule unavailable for terrain={terrain}, motion={motion}: {expected_errors[key]}")
    if errs:
        out["meta_ok"] = False
        return out

    live = x["live"].astype(bool)
    ready = x["ready"].astype(bool)
    req, cmd = x["req"], x["cmd"]
    tcmd, tin = x["teacher_cmd"], x["teacher_input"]
    root, post = x["root"], x["post"]
    slots, age = x["slots"], x["age"]
    restart_tick = STRAIGHT_START_TICK if motion == "straight" else TURN_START_TICK

    # Exact scenario raw schedule per tick.
    raw_ok = np.zeros((T, N), dtype=bool)
    exp = np.asarray(expected_ok)
    for t in range(T):
        raw_ok[t, :] = np.all(np.isclose(req[t], exp[t], atol=1e-6, rtol=0.0), axis=1)
    # Full-stick forward request/teacher/applied command must be exactly 0.55 after restart
    # (after tick 30 for straight, after tick 460 for turn/flat; exact raw schedule covers earlier stops/turns).
    hold_ok = np.ones((T, N), dtype=bool)
    hold_mask = np.arange(T) >= restart_tick
    if hold_mask.any():
        for arr in (req, cmd, tcmd, tin):
            hold_ok[hold_mask] &= np.isclose(arr[hold_mask, :, 0], FULL_STICK_MPS, atol=1e-6, rtol=0.0)

    # Stop/manual-turn requests must be reproduced exactly by applied/teacher commands.
    # For straight-forward requests, course_command may actively correct cmd yaw via heading feedback;
    # do not require cmd/teacher yaw to equal 0 or equal raw yaw there.
    straight_req = (
        (req[:, :, 0] > 0.0)
        & np.isclose(req[:, :, 1], 0.0, atol=1e-6, rtol=0.0)
        & np.isclose(req[:, :, 2], 0.0, atol=1e-6, rtol=0.0)
    )
    fwd_lat_ok = (
        np.isclose(cmd[:, :, 0], req[:, :, 0], atol=1e-6, rtol=0.0)
        & np.isclose(cmd[:, :, 1], req[:, :, 1], atol=1e-6, rtol=0.0)
    )
    nonstraight_exact = np.all(np.isclose(cmd, req, atol=1e-6, rtol=0.0), axis=2)
    command_shape_ok = fwd_lat_ok & np.where(straight_req, True, nonstraight_exact)
    teacher_ok = (
        np.all(np.isclose(tcmd, cmd, atol=1e-5, rtol=0.0), axis=2)
        & np.all(np.isclose(tin, cmd, atol=1e-5, rtol=0.0), axis=2)
        & command_shape_ok
    )
    nonstraight_cmd_ok = straight_req | nonstraight_exact

    # Current depth captures: selected slot times must exist in this lane's sensors,
    # have capture/availability times <= decision time, and agree with recorded age.
    depth_ok = np.ones((T, N), dtype=bool)
    dec = np.arange(T, dtype=np.float64) * DT
    for i in range(N):
        sd = lane_sensor[i]
        times, avail, valid, intr = (np.asarray(sd[k], dtype=np.float64) for k in ("time", "avail", "valid", "intrinsics"))
        f = len(times)
        if f == 0:
            depth_ok[:, i] = False
            continue
        valid_any = np.asarray(sd["valid"]).reshape(f, -1).any(axis=1)
        s = np.asarray(slots[:, i, :], dtype=np.float64)
        a = np.asarray(age[:, i, :], dtype=np.float64)
        ok = np.isfinite(s).all(axis=1) & np.isfinite(a).all(axis=1) & (s >= 0.0).all(axis=1)
        j = np.searchsorted(times, s)
        j0 = np.clip(j, 0, f - 1)
        j1 = np.clip(j - 1, 0, f - 1)
        m0 = np.abs(times[j0] - s) <= 1e-5
        m1 = np.abs(times[j1] - s) <= 1e-5
        use = np.where(m0, j0, j1)
        match = (np.isfinite(s) & (s >= 0.0) & (m0 | m1)).all(axis=1)
        cap = times[use]
        arr = avail[use]
        intra = intr[use]
        age_exp = np.clip(dec[:, None] - cap, 0.0, 1.5)
        causal = (
            match
            & (cap <= dec[:, None] + 1e-6).all(axis=1)
            & (arr <= dec[:, None] + 1e-6).all(axis=1)
            & (arr >= cap - 1e-6).all(axis=1)
            & (np.abs(a - age_exp) <= 1e-4).all(axis=1)
            & valid_any[use].all(axis=1)
            & np.isfinite(intra).all(axis=(1, 2, 3))
        )
        depth_ok[:, i] = ok & causal & ready[:, i]

    # Physical diagnostics per lane (tilt is reported only; no unauthorized tilt pass threshold).
    tilt_deg = np.zeros((T, N), dtype=np.float64)
    for i in range(N):
        for t in range(T):
            tilt_deg[t, i] = _quat_tilt_deg(post[t, i, 3:7])
    bad = x["bad"].astype(bool)
    bad_any = bad.any(axis=0)

    # Ticks 0..8 are warmup: no 10-frame history; k0/1 also have no available depth.
    # Ready/causal depth is checked only at BCData anchor ticks t=9..T-21 inclusive.
    ticks = np.arange(T)[:, None]
    legal_mask = ticks >= LEGAL_START_TICK
    legal_live = live & legal_mask
    window_candidates = np.arange(LEGAL_START_TICK, T - TRAIN_WINDOW_20, dtype=np.int64) if T >= 30 else np.zeros(0, np.int64)
    anchor_tick_mask = np.zeros(T, dtype=bool)
    anchor_tick_mask[window_candidates] = True
    anchor_mask = anchor_tick_mask[:, None]
    depth_gate_ok = (~anchor_mask) | depth_ok
    valid_tick = legal_live & raw_ok & hold_ok & teacher_ok & depth_gate_ok & ~bad
    if not scheduled_ok:
        valid_tick[:] = False
    prev_live = np.zeros_like(live)
    prev_live[1:] = live[:-1] & ~bad[:-1]
    prev_valid_tick = valid_tick & prev_live

    # BCData._scan_run exact anchor positions:
    # t=9..T-21 inclusive, t+20<T, live[t-9:t+21] all True,
    # ready/causal depth only at t, finite teacher_target/teacher_cmd[t:t+20],
    # finite future state root/body_pos/body_lin_vel/foot_sole_rot/foot_contact[t+1:t+21].
    # Bad at t+20 is allowed (it is the last live physical starting tick; its label is not executed);
    # bad at t+19 makes live[t+20] False.
    future_ok = np.ones((T, N), dtype=bool)
    for name in ("root", "body_pos", "body_lin_vel", "foot_sole_rot", "foot_contact"):
        arr = x[name]
        future_ok &= np.isfinite(arr).all(axis=tuple(range(2, arr.ndim)))
    teacher_window_ok = (
        np.isfinite(x["teacher_target"]).all(axis=2)
        & np.isfinite(x["teacher_cmd"]).all(axis=2)
    )
    live_cum = np.zeros((T + 1, N), dtype=np.int32)
    np.cumsum((~live).astype(np.int32), axis=0, out=live_cum[1:])
    windows_mask = np.zeros((len(window_candidates), N), dtype=bool)
    for wi, t in enumerate(window_candidates):
        live_ok = (live_cum[t + TRAIN_WINDOW_20 + 1] - live_cum[t - LEGAL_START_TICK]) == 0
        target_ok = teacher_window_ok[t:t + TRAIN_WINDOW_20].all(axis=0)
        fut_ok = future_ok[t + 1:t + TRAIN_WINDOW_20 + 1].all(axis=0)
        windows_mask[wi] = live_ok & target_ok & fut_ok & depth_ok[t]


    # Fingerprint for duplicate trajectories (live-prefix content only).
    run_ok = not errs and out["meta_ok"]
    steps_complete = bool(T == requested_steps)
    out["steps_complete"] = steps_complete
    traj_records: list[dict[str, Any]] = []
    for i in range(N):
        lm = live[:, i]
        legal_i = legal_live[:, i]
        live_ticks = int(lm.sum())
        legal_ticks = int(legal_i.sum())
        warmup_ticks = int(live[:LEGAL_START_TICK, i].sum())
        warmup_ready_false_ticks = int((live[:LEGAL_START_TICK, i] & ~ready[:LEGAL_START_TICK, i]).sum())
        resurrect = bool(((~live[:-1, i]) & live[1:, i]).any())
        bad_terminated = bool(bad_any[i])
        terminated_early = bool(live_ticks < T or bad_terminated or not steps_complete)
        live_prefix_ok = bool(live_ticks > 0 and live[0, i] and not resurrect)
        if live_ticks:
            max_tilt = float(np.max(tilt_deg[lm, i]))
            first = int(np.flatnonzero(lm)[0])
            last = int(np.flatnonzero(lm)[-1])
            fwd_yaw = _quat_yaw(root[first, i, 3:7])
            fw = np.array([np.cos(fwd_yaw), np.sin(fwd_yaw)], dtype=np.float64)
            if live_ticks >= 2:
                dxy = post[last, i, :2].astype(np.float64) - root[first, i, :2].astype(np.float64)
                forward_distance = float(np.dot(dxy, fw))
            else:
                forward_distance = 0.0
        else:
            max_tilt, forward_distance = None, None
            first = last = None

        r = restart_tick
        restart_complete = bool(r + RESTART_TICK_1_5S <= T and live[r:r + RESTART_TICK_1_5S, i].all())
        restart_progress = None
        if restart_complete:
            yaw0 = _quat_yaw(root[r, i, 3:7])
            fw = np.array([np.cos(yaw0), np.sin(yaw0)], dtype=np.float64)
            dxy = (post[r + RESTART_TICK_1_5S - 1, i, :2].astype(np.float64)
                   - root[r, i, :2].astype(np.float64))
            restart_progress = float(np.dot(dxy, fw))
        restart_window_ok = bool(restart_complete and valid_tick[r:r + RESTART_TICK_1_5S, i].all())
        windows = [int(t) for wi, t in enumerate(window_candidates) if windows_mask[wi, i]]
        windows_after = [t for t in windows if t >= restart_tick]
        windows_prev_live = [t for t in windows if t > 0 and live[t - 1, i]]
        qualified_ticks = int(valid_tick[:, i].sum())
        prev_live_qualified_ticks = int(prev_valid_tick[:, i].sum())
        raw_traj_ok = bool(live_prefix_ok and legal_ticks > 0 and raw_ok[legal_i, i].all())
        teacher_traj_ok = bool(live_prefix_ok and legal_ticks > 0 and teacher_ok[legal_i, i].all())
        hold_traj_ok = bool(live_prefix_ok and legal_ticks > 0 and hold_ok[legal_i, i].all())
        depth_traj_ok = bool(live_prefix_ok and legal_ticks > 0 and depth_gate_ok[legal_i, i].all())
        all_tick_ok = bool(legal_ticks > 0 and raw_traj_ok and teacher_traj_ok and hold_traj_ok and depth_traj_ok)
        nonstraight_live_ok = bool(live_prefix_ok and legal_ticks > 0 and np.all(nonstraight_cmd_ok[legal_i, i]))
        straight_live_ok = bool(live_prefix_ok and legal_ticks > 0 and np.all(fwd_lat_ok[legal_i, i]))
        yaw_feedback_ticks = int((
            legal_i & straight_req[:, i]
            & (np.abs(cmd[:, i, 2] - req[:, i, 2]) > 1e-6)
            & (np.abs(cmd[:, i, 2]) > 1e-6)
        ).sum())

        fp = None
        if live_ticks:
            hh = hashlib.sha256()
            for arr in (root, post, req, cmd, x["teacher_target"]):
                hh.update(np.ascontiguousarray(arr[lm, i]).tobytes())
            fp = hh.hexdigest()
        profile = {
            "lane": i,
            "teacher_identity_ok": bool(out["teacher_identity_ok"]),
            "live_ticks": live_ticks,
            "warmup_ticks": warmup_ticks,
            "legal_ticks": legal_ticks,
            "warmup_ready_false_ticks": warmup_ready_false_ticks,
            "first_live_tick": first,
            "last_live_tick": last,
            "recorded_steps": T,
            "requested_steps": requested_steps,
            "steps_complete": steps_complete,
            "terminated_early": terminated_early,
            "bad_terminated": bad_terminated,
            "bad_ticks": int(bad[:, i].sum()),
            "crossed_termination": resurrect,
            "live_prefix_ok": live_prefix_ok,
            "raw_schedule_ok": raw_traj_ok,
            "teacher_command_ok": teacher_traj_ok,
            "nonstraight_request_exact_ok": nonstraight_live_ok,
            "straight_forward_cmd_ok": straight_live_ok,
            "straight_yaw_feedback_ticks": yaw_feedback_ticks,
            "full_stick_055_ok": hold_traj_ok,
            "no_student_action_ok": bool(out["no_student_action_ok"] and not any("student" in k.lower() for k in tick_keys | sens_keys)),
            "no_termination_cross_ok": bool(live_prefix_ok and not resurrect and not bad_terminated and steps_complete),
            "depth_causality_ok": depth_traj_ok,
            "all_tick_checks_ok": all_tick_ok,
            "restart_tick": r,
            "restart_1_5s_complete": restart_complete,
            "restart_1_5s_progress_m": restart_progress,
            "restart_1_5s_window_ok": restart_window_ok,
            "restart_1_5s_progress_positive": bool(restart_progress is not None and restart_progress > 0.0),
            "forward_distance_m": forward_distance,
            "max_tilt_deg": max_tilt,
            "qualified_ticks": qualified_ticks,
            "previous_tick_live_qualified_ticks": prev_live_qualified_ticks,
            "trainable_20_windows": len(windows),
            "trainable_20_windows_after_restart": len(windows_after),
            "trainable_20_windows_previous_tick_live": len(windows_prev_live),
            "first_trainable_window": windows[0] if windows else None,
            "last_trainable_window": windows[-1] if windows else None,
            "trajectory_sha256": fp,
            "passed": bool(
                run_ok and out["teacher_identity_ok"] and out["no_student_action_ok"]
                and all_tick_ok and steps_complete
                and not terminated_early and not resurrect
                and restart_complete and restart_progress is not None and restart_progress > 0.0
                and restart_window_ok and len(windows) > 0
            ),
        }
        out["trajectories"].append(profile)

    out["meta_ok"] = bool(out.get("meta_ok") and not errs)
    out["schema_ok"] = not errs
    return out


def _terrain_motion_key(terrain: str | None, motion: str | None) -> str | None:
    if terrain is None or motion is None:
        return None
    return f"{terrain}:{motion}"


def _duplicate_checks(runs: list[dict[str, Any]]) -> dict[str, Any]:
    seed_groups: dict[tuple[str, str, int], list[dict[str, Any]]] = defaultdict(list)
    fp_groups: dict[str, list[tuple[dict[str, Any], dict[str, Any]]]] = defaultdict(list)
    for r in runs:
        if r.get("terrain") and r.get("motion") and isinstance(r.get("seed"), int):
            seed_groups[(r["terrain"], r["motion"], r["seed"])].append(r)
        for tr in r.get("trajectories", []):
            fp = tr.get("trajectory_sha256")
            if fp:
                fp_groups[fp].append((r, tr))
    duplicate_seeds = []
    split_overlap = []
    for (terrain, motion, seed), members in sorted(seed_groups.items()):
        if len(members) > 1:
            splits = sorted({m["split"] for m in members})
            item = {
                "terrain": terrain, "motion": motion, "seed": seed,
                "runs": [m["relative_path"] for m in members], "splits": splits,
            }
            duplicate_seeds.append(item)
            if len(splits) > 1:
                split_overlap.append(item)
    duplicate_trajs = []
    for fp, members in sorted(fp_groups.items()):
        if len(members) > 1:
            for r, tr in members:
                tr["trajectory_duplicate"] = True
                tr["passed"] = False
            duplicate_trajs.append({
                "sha256": fp,
                "members": [{
                    "run": r["relative_path"], "split": r["split"],
                    "terrain": r["terrain"], "motion": r["motion"],
                    "scenario": r["scenario"], "seed": r["seed"], "lane": tr["lane"],
                } for r, tr in members],
                "count": len(members),
            })

    def count_group(predicate) -> dict[str, Any]:
        out: dict[str, Any] = {}
        for split in ("train", "val", "all"):
            selected = [r for r in runs if predicate(r) and (split == "all" or r.get("split") == split)]
            fps = {
                tr["trajectory_sha256"]
                for r in selected for tr in r.get("trajectories", [])
                if tr.get("trajectory_sha256")
            }
            out[split] = {
                "runs": len(selected),
                "live_trajectories": sum(
                    1 for r in selected for tr in r.get("trajectories", []) if tr.get("live_ticks", 0) > 0
                ),
                "independent_trajectories": len(fps),
            }
        return out

    terrain_keys = list(ALL_TERRAINS)
    motion_keys = [f"{STAIRS_DOWN}:straight", f"{STAIRS_DOWN}:turn"] + \
                  [f"{t}:{bc_native.motion_scenario(t)}" for t in bc_native.SCENARIOS]
    by_terrain = {t: count_group(lambda r, t=t: r.get("terrain") == t) for t in terrain_keys}
    by_terrain_motion = {
        k: count_group(lambda r, k=k: _terrain_motion_key(r.get("terrain"), r.get("motion")) == k)
        for k in motion_keys
    }
    return {
        "duplicate_seed_groups": duplicate_seeds,
        "split_seed_overlap": split_overlap,
        "seed_ok": len(duplicate_seeds) == 0,
        "trajectory_duplicate_groups": duplicate_trajs,
        "duplicate_ok": len(duplicate_trajs) == 0,
        "scenario_independent_trajectories": by_terrain,
        "terrain_motion_independent_trajectories": by_terrain_motion,
    }


def audit_directory(data_dir: Path | str, *,
                    expected_requests: dict[str, np.ndarray | None] | None = None,
                    accepted_dir: Path | str | None = None,
                    route_commands_dir: Path | str | None = None) -> dict[str, Any]:
    root = Path(data_dir)
    accepted = Path(accepted_dir) if accepted_dir is not None else Path(bc_native.ACCEPTED_DIR)
    expected_overrides = dict(expected_requests or {})
    expected_errors: dict[str, str] = {}
    cache: dict[str, Any] = {"teacher_sha": {}, "expected": {}, "expected_error": {}}
    runs_raw, splits_present, structure_errors = _discover_runs(root)
    runs = [
        _load_run(run_dir, split_dir, expected_overrides, expected_errors, accepted,
                  cache, route_commands_dir)
        for split_dir, run_dir in runs_raw
    ]
    duplicates = _duplicate_checks(runs)
    errors = list(structure_errors)
    all_trajs = [tr for r in runs for tr in r.get("trajectories", [])]
    terrain_summary = {}
    for t in list(ALL_TERRAINS):
        ts = [tr for r in runs if r.get("terrain") == t for tr in r.get("trajectories", [])]
        terrain_summary[t] = {
            "runs": sum(1 for r in runs if r.get("terrain") == t),
            "trajectories": len(ts),
            "passed": sum(1 for tr in ts if tr.get("passed")),
            "qualified_ticks": sum(tr.get("qualified_ticks", 0) for tr in ts),
            "previous_tick_live_qualified_ticks": sum(
                tr.get("previous_tick_live_qualified_ticks", 0) for tr in ts
            ),
        }
    summary = {
        "run_count": len(runs),
        "terrains_present": sorted({r["terrain"] for r in runs if r.get("terrain")}),
        "all_seven_terrains_present": all(any(r.get("terrain") == t for r in runs) for t in ALL_TERRAINS),
        "terrain_summary": terrain_summary,
        "runs_meta_ok": sum(1 for r in runs if r.get("meta_ok")),
        "teacher_identity_ok_runs": sum(1 for r in runs if r.get("teacher_identity_ok")),
        "trajectory_count": len(all_trajs),
        "trajectories_passed": sum(1 for tr in all_trajs if tr.get("passed")),
        "live_ticks": sum(tr.get("live_ticks", 0) for tr in all_trajs),
        "warmup_ticks": sum(tr.get("warmup_ticks", 0) for tr in all_trajs),
        "legal_ticks": sum(tr.get("legal_ticks", 0) for tr in all_trajs),
        "warmup_ready_false_ticks": sum(tr.get("warmup_ready_false_ticks", 0) for tr in all_trajs),
        "qualified_ticks": sum(tr.get("qualified_ticks", 0) for tr in all_trajs),
        "previous_tick_live_qualified_ticks": sum(
            tr.get("previous_tick_live_qualified_ticks", 0) for tr in all_trajs
        ),
        "trainable_20_windows": sum(tr.get("trainable_20_windows", 0) for tr in all_trajs),
        "trainable_20_windows_after_restart": sum(
            tr.get("trainable_20_windows_after_restart", 0) for tr in all_trajs
        ),
        "trainable_20_windows_previous_tick_live": sum(
            tr.get("trainable_20_windows_previous_tick_live", 0) for tr in all_trajs
        ),
        "restart_1_5s_complete_trajectories": sum(1 for tr in all_trajs if tr.get("restart_1_5s_complete")),
        "terminated_trajectories": sum(1 for tr in all_trajs if tr.get("terminated_early")),
        "steps_incomplete_trajectories": sum(1 for tr in all_trajs if not tr.get("steps_complete")),
        "bad_terminated_trajectories": sum(1 for tr in all_trajs if tr.get("bad_terminated")),
        "bad_ticks": sum(tr.get("bad_ticks", 0) for tr in all_trajs),
        "duplicate_trajectory_groups": len(duplicates["trajectory_duplicate_groups"]),
        "duplicate_seed_groups": len(duplicates["duplicate_seed_groups"]),
        "split_seed_overlap": len(duplicates["split_seed_overlap"]),
        "independent_trajectory_counts": {
            k: v["all"]["independent_trajectories"]
            for k, v in duplicates["scenario_independent_trajectories"].items()
        },
        "terrain_motion_independent_trajectory_counts": {
            k: v["all"]["independent_trajectories"]
            for k, v in duplicates["terrain_motion_independent_trajectories"].items()
        },
        "all_passed": bool(
            not errors
            and runs
            and all_trajs
            and not structure_errors
            and all(r.get("meta_ok") and r.get("schema_ok") for r in runs)
            and all(tr.get("passed") for tr in all_trajs)
            and duplicates["seed_ok"]
            and duplicates["duplicate_ok"]
        ),
    }
    return {
        "schema": "r8_bc_audit_v2",
        "read_only": True,
        "input_directory": str(root),
        "accepted_dir": str(accepted),
        "terrains_supported": list(ALL_TERRAINS),
        "constants": {
            "dt": DT, "full_stick_mps": float(FULL_STICK_MPS),
            "straight_start_tick": STRAIGHT_START_TICK, "turn_start_tick": TURN_START_TICK,
            "restart_1_5s_ticks": RESTART_TICK_1_5S, "train_window_20_ticks": TRAIN_WINDOW_20,
            "legal_start_tick": LEGAL_START_TICK,
        },
        "expected_schedule_errors": expected_errors,
        "structure_errors": structure_errors,
        "runs": runs,
        "split_seed_checks": {
            "splits_present": splits_present,
            "duplicate_seed_groups": duplicates["duplicate_seed_groups"],
            "split_seed_overlap": duplicates["split_seed_overlap"],
            "seed_ok": duplicates["seed_ok"],
        },
        "trajectory_duplicates": duplicates["trajectory_duplicate_groups"],
        "duplicate_ok": duplicates["duplicate_ok"],
        "scenario_independent_trajectories": duplicates["scenario_independent_trajectories"],
        "terrain_motion_independent_trajectories": duplicates["terrain_motion_independent_trajectories"],
        "summary": summary,
    }


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Read-only R8 pure-teacher BC data auditor (seven terrains)")
    ap.add_argument("--data", required=True, type=Path)
    ap.add_argument("--accepted-dir", type=Path, default=None,
                    help="directory containing accepted terrain teacher checkpoints")
    ap.add_argument("--route-commands-dir", type=Path, default=None,
                    help="directory containing route_commands.json/npz for turn schedule reference")
    args = ap.parse_args(argv)
    report = audit_directory(
        args.data, accepted_dir=args.accepted_dir,
        route_commands_dir=args.route_commands_dir,
    )
    json.dump(report, sys.stdout, ensure_ascii=False, indent=1, allow_nan=False)
    sys.stdout.write("\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
