"""Stage 2 -> Stage 3 bridge: validate HDF5 episodes and build dataset_index.json."""
from __future__ import annotations

import argparse
from collections import defaultdict
import json
from pathlib import Path
import shutil
import tempfile
from typing import Any, Dict, Iterable, List, Tuple

import h5py
import numpy as np

from dr_recording_io import (
    SCHEMA_VERSION_V2_1,
    reconstruct_fifo_applied_target,
    save_episode_compat,
    validate_episode_compat,
)


def _decode_attr(val: Any) -> str:
    if isinstance(val, bytes):
        return val.decode("utf-8", errors="replace")
    return str(val)


def parse_expected_shas(items: Iterable[str]) -> Dict[str, str]:
    out: Dict[str, str] = {}
    for item in items:
        item = item.strip()
        if not item:
            continue
        if "=" not in item:
            raise ValueError(f"Expected terrain=sha256 pair, got {item!r}")
        k, v = item.split("=", 1)
        out[k.strip()] = v.strip()
    return out


def build_dataset_index(
    dirs: List[Path],
    *,
    expected_teacher_shas: Dict[str, str] | None = None,
    min_windows_per_direction: Dict[str, int] | None = None,
    require_lt_fixed: bool = True,
) -> Tuple[Dict[str, dict], dict]:
    """Scan Stage 2 recording dirs, validate HDF5 schemas/hashes, and build dataset_index.json."""
    expected_teacher_shas = expected_teacher_shas or {}
    min_windows_per_direction = min_windows_per_direction or {}
    index: Dict[str, dict] = {}
    seen_paths: set[str] = set()
    windows_by_terrain: Dict[str, int] = defaultdict(int)
    windows_by_source: Dict[str, int] = defaultdict(int)
    teacher_shas_by_terrain: Dict[str, set[str]] = defaultdict(set)
    episodes_by_terrain: Dict[str, int] = defaultdict(int)

    for d in dirs:
        d_res = d.resolve()
        if not d_res.is_dir():
            raise FileNotFoundError(f"Missing dataset dir: {d_res}")
        summary_path = d_res / "recording_summary.json"
        summary = json.loads(summary_path.read_text()) if summary_path.is_file() else {}
        h5_files = sorted(d_res.glob("episode_*.h5"))
        if not h5_files:
            raise RuntimeError(f"No episode_*.h5 files found in {d_res}")

        for h5_path in h5_files:
            h5_str = str(h5_path.resolve())
            if h5_str in seen_paths:
                raise ValueError(f"Duplicate h5_path: {h5_str}")
            seen_paths.add(h5_str)

            with h5py.File(h5_path, "r") as f:
                for req in ("state", "command", "action", "train_window_valid", "depth_time", "depth_available_time"):
                    if req not in f:
                        raise ValueError(f"Missing dataset {req!r} in {h5_path}")
                ep_id = _decode_attr(f.attrs.get("episode_id", f"{d_res.name}_{h5_path.stem}"))
                if ep_id in index:
                    raise ValueError(f"Duplicate episode_id key: {ep_id}")
                terrain = _decode_attr(f.attrs.get("terrain_type", summary.get("terrain", "")))
                split = _decode_attr(f.attrs.get("split", summary.get("split", "train")))
                if not terrain or split not in ("train", "val"):
                    raise ValueError(f"Invalid terrain={terrain!r} or split={split!r} in {h5_path}")

                is_dagger = bool(f.attrs.get("dagger_recovery", False)) or ("student_executed" in f)
                source = "dr_dagger" if is_dagger else "dr_teacher"
                if require_lt_fixed and not bool(f.attrs.get("lt_fixed", False)):
                    raise ValueError(f"lt_fixed must be True in {h5_path}")

                t_sha = _decode_attr(
                    f.attrs.get(
                        "teacher_ckpt_sha256",
                        f.attrs.get("checkpoint_sha256", summary.get("teacher_ckpt_sha256", summary.get("teacher_checkpoint_sha256", ""))),
                    )
                )
                if terrain in expected_teacher_shas:
                    if not t_sha or t_sha != expected_teacher_shas[terrain]:
                        raise ValueError(
                            f"Teacher SHA mismatch for {terrain} in {h5_path}: {t_sha!r} != {expected_teacher_shas[terrain]!r}"
                        )
                if t_sha:
                    teacher_shas_by_terrain[terrain].add(t_sha)

                n_frames = int(len(f["state"]))
                anchors = np.flatnonzero(f["train_window_valid"][:])
                anchors = anchors[(anchors >= 9) & (anchors + 20 < n_frames)]
                n_win = int(len(anchors))
                if n_win == 0:
                    raise ValueError(f"Zero valid training windows in {h5_path}")
                schema_ver = _decode_attr(f.attrs.get("schema_version", ""))
                has_full_schema = schema_ver.startswith("rpl_teacher_recording_v2") or ("physics_tau_applied" in f)
                action_delay_ms = float(f.attrs["action_delay_ms"]) if "action_delay_ms" in f.attrs else None
                phys_substeps = int(f["physics_tau_applied"].shape[1]) if "physics_tau_applied" in f else None

            if has_full_schema:
                rec = validate_episode_compat(h5_path, dagger=is_dagger)
                schema_ver = rec["schema_version"]
                phys_substeps = rec["physics_substeps"]
                action_delay_ms = rec.get("action_delay_ms", action_delay_ms)

            row = {
                "episode_id": ep_id,
                "h5_path": h5_str,
                "terrain": terrain,
                "split": split,
                "source": source,
                "teacher_ckpt_sha256": t_sha,
                "valid_windows": n_win,
                "frames": n_frames,
                "lt_fixed": True,
                "schema_version": schema_ver or "legacy",
                "physics_substeps": phys_substeps,
                "action_delay_ms": action_delay_ms,
            }
            index[ep_id] = row
            if split == "train":
                windows_by_terrain[terrain] += n_win
                windows_by_source[source] += n_win
                episodes_by_terrain[terrain] += 1

    for t_name, min_w in min_windows_per_direction.items():
        got = windows_by_terrain.get(t_name, 0)
        if got < int(min_w):
            raise ValueError(f"Insufficient train windows for {t_name}: {got} < {min_w}")

    report = {
        "total_episodes": len(index),
        "train_episodes_by_terrain": dict(episodes_by_terrain),
        "train_windows_by_terrain": dict(windows_by_terrain),
        "train_windows_by_source": dict(windows_by_source),
        "teacher_shas_by_terrain": {k: sorted(v) for k, v in teacher_shas_by_terrain.items()},
    }
    return index, report


def _write_mock_h5(
    path: Path,
    *,
    ep_id: str,
    terrain: str,
    split: str,
    teacher_sha: str,
    dagger: bool = False,
    n_frames: int = 80,
    substeps: int = 10,
) -> None:
    dt = 0.02
    sim_dt = dt / float(substeps)
    rng = np.random.default_rng(1234 if dagger else 5678)
    kp_eff = np.full((29,), 80.0, dtype=np.float32)
    kd_eff = np.full((29,), 2.0, dtype=np.float32)
    limits = np.full((29,), 100.0, dtype=np.float32)
    hard_limits = np.stack([np.full(29, -1.5), np.full(29, 1.5)], axis=1).astype(np.float32)

    q_pre = rng.uniform(-0.2, 0.2, size=(n_frames, substeps, 29)).astype(np.float32)
    dq_pre = rng.uniform(-0.5, 0.5, size=(n_frames, substeps, 29)).astype(np.float32)
    delay_k = 10 if substeps == 10 else 4

    action = rng.uniform(-0.2, 0.2, size=(n_frames, 29)).astype(np.float32)
    executed_action = rng.uniform(-0.2, 0.2, size=(n_frames, 29)).astype(np.float32) if dagger else action.copy()
    q_tgt = reconstruct_fifo_applied_target(executed_action if dagger else action, substeps, delay_k).astype(np.float32)
    unclipped = kp_eff[None, None, :] * (q_tgt - q_pre) - kd_eff[None, None, :] * dq_pre
    tau_applied = np.clip(unclipped, -limits, limits).astype(np.float32)
    state = np.zeros((n_frames, 114), dtype=np.float32)
    state[1:, 67:96] = executed_action[:-1] if dagger else action[:-1]

    d_time = np.arange(0.0, n_frames * dt, 1.0 / 30.0, dtype=np.float64)
    d_avail = d_time + 1.0 / 30.0
    n_depth = len(d_time)
    depth_valid = np.ones((n_depth, 54, 96), dtype=np.uint8)
    depth_valid[:, 0, 0] = 0
    depth = np.full((n_depth, 54, 96), 1200, dtype=np.uint16)
    depth[depth_valid == 0] = 2000
    reason = np.zeros((n_depth, 4), dtype=np.float32)
    valid_frac = float(depth_valid.mean((1, 2))[0])
    reason[:, 0] = 1.0 - valid_frac
    reason[:, -1] = valid_frac
    t_arr = (np.arange(n_frames, dtype=np.float64) * dt).astype(np.float32)
    d_sel = np.full((n_frames, 4), -1, dtype=np.int64)
    for ti in range(n_frames):
        avail_idx = int(np.searchsorted(d_avail, float(t_arr[ti]) + 1e-7, side="right")) - 1
        if avail_idx >= 0:
            d_sel[ti, :] = avail_idx

    fc4 = np.full((n_frames, 4), 20.0, dtype=np.float32)
    win = np.zeros(n_frames, dtype=np.uint8)
    win[12:40] = 1
    se = np.zeros(n_frames, dtype=np.uint8)
    if dagger:
        se[60:70] = 1

    arrays = {
        "time": t_arr,
        "state": state,
        "command": np.full((n_frames, 5), 0.5, dtype=np.float32),
        "action": action,
        "q_target": action,
        "body_pos": np.zeros((n_frames, 30, 3), dtype=np.float32),
        "body_rot": np.zeros((n_frames, 30, 4), dtype=np.float32),
        "foot_contact": (fc4 > 10.0).astype(np.uint8),
        "foot_contact_force4": fc4,
        "foot_sole_pos": np.zeros((n_frames, 2, 3), dtype=np.float32),
        "foot_sole_rot": np.zeros((n_frames, 2, 6), dtype=np.float32),
        "depth_selected_indices": d_sel,
        "base_lin_vel_valid": np.ones(n_frames, dtype=np.uint8),
        "train_window_valid": win,
        "physics_tau_applied": tau_applied,
        "physics_q_pre": q_pre,
        "physics_dq_pre": dq_pre,
        "physics_q_target_applied": q_tgt,
        "physics_tau_saturated": (np.abs(unclipped) > limits).astype(np.uint8),
    }
    if dagger:
        arrays["executed_action"] = executed_action
        arrays["student_executed"] = se
    depth_d = {
        "depth": depth,
        "depth_valid": depth_valid,
        "depth_time": d_time,
        "depth_available_time": d_avail,
        "depth_reason_fraction": reason,
    }
    meta = {
        "schema_version": SCHEMA_VERSION_V2_1,
        "episode_id": ep_id,
        "terrain_type": terrain,
        "terrain_level": 4,
        "terrain_seed": 20261215,
        "terrain_geometry_sha256": "a" * 64,
        "split": split,
        "length": n_frames,
        "success": True,
        "distance_m": 4.0,
        "joint_limit_excess_rad": 0.0,
        "route_goal_reached": True,
        "actual_torque_saturation_fraction": float(arrays["physics_tau_saturated"].mean()),
        "lt_fixed": True,
        "control_dt": dt,
        "physics_dt": sim_dt,
        "physics_substeps_per_control_step": substeps,
        "delay_substeps": delay_k,
        "action_delay_ms": 20.0,
        "action_delay_s": 0.02,
        "hard_joint_limits": hard_limits.tolist(),
        "pd_kp_effective": kp_eff.tolist(),
        "pd_kd_effective": kd_eff.tolist(),
        "effort_limits_Nm": limits.tolist(),
        "push_events": "[]",
    }
    if dagger:
        meta["dagger_recovery"] = True
        meta["teacher_ckpt_sha256"] = teacher_sha
    else:
        meta["checkpoint_sha256"] = teacher_sha
    save_episode_compat(path, arrays, depth_d, meta, dagger=dagger)


def run_self_test() -> dict:
    tmp = Path(tempfile.mkdtemp(prefix="dr_idx_selftest_"))
    try:
        d1 = tmp / "stairs_down_teach"
        d2 = tmp / "stairs_down_dag"
        d1.mkdir(parents=True)
        d2.mkdir(parents=True)
        sha_ok = "a" * 64
        _write_mock_h5(d1 / "episode_000.h5", ep_id="sd_t_000", terrain="stairs_down", split="train", teacher_sha=sha_ok, dagger=False, substeps=4)
        _write_mock_h5(d2 / "episode_000.h5", ep_id="sd_d_000", terrain="stairs_down", split="train", teacher_sha=sha_ok, dagger=True, substeps=10)
        idx, rep = build_dataset_index(
            [d1, d2],
            expected_teacher_shas={"stairs_down": sha_ok},
            min_windows_per_direction={"stairs_down": 50},
        )
        assert rep["total_episodes"] == 2
        assert rep["train_windows_by_terrain"]["stairs_down"] == 56
        assert idx["sd_t_000"]["physics_substeps"] == 4
        assert idx["sd_d_000"]["physics_substeps"] == 10

        # Duplicate key must be rejected
        dup_rejected = False
        _write_mock_h5(d2 / "episode_001.h5", ep_id="sd_t_000", terrain="stairs_down", split="train", teacher_sha=sha_ok, dagger=True, substeps=10)
        try:
            build_dataset_index([d1, d2])
        except ValueError:
            dup_rejected = True
        assert dup_rejected
        (d2 / "episode_001.h5").unlink()

        # Wrong teacher SHA must be rejected
        sha_rejected = False
        try:
            build_dataset_index([d1], expected_teacher_shas={"stairs_down": "b" * 64})
        except ValueError:
            sha_rejected = True
        assert sha_rejected

        out = {
            "self_test": "PASS",
            "dup_rejected": dup_rejected,
            "sha_rejected": sha_rejected,
            "report": rep,
        }
        print(json.dumps(out, indent=2))
        return out
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--dirs", nargs="+", type=Path, default=[])
    ap.add_argument("--output", type=Path)
    ap.add_argument("--expected-teacher-sha", action="append", default=[], help="terrain=sha256")
    ap.add_argument("--min-windows", action="append", default=[], help="terrain=count")
    ap.add_argument("--self-test", action="store_true")
    args = ap.parse_args()

    if args.self_test:
        run_self_test()
        return
    if not args.dirs or args.output is None:
        ap.error("--dirs and --output are required unless --self-test is set")

    shas = parse_expected_shas(args.expected_teacher_sha)
    mins = {k: int(v) for k, v in parse_expected_shas(args.min_windows).items()}
    idx, rep = build_dataset_index(args.dirs, expected_teacher_shas=shas, min_windows_per_direction=mins)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(idx, indent=2) + "\n")
    summary_p = args.output.with_suffix(".summary.json")
    summary_p.write_text(json.dumps(rep, indent=2) + "\n")
    print(json.dumps({"output": str(args.output), **rep}, indent=2))


if __name__ == "__main__":
    main()
