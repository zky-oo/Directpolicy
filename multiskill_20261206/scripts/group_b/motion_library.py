"""Read the original H5 files without copying depth or supervision to disk."""
from __future__ import annotations

import json
from collections import Counter
from pathlib import Path

import h5py
import numpy as np
import torch

PROJECT = Path("/data/g1_stairs_work/multiskill_20261206")
INDICES = (
    PROJECT / "datasets/phase2_raw/dataset_index.json",
    PROJECT / "datasets/dagger_r5/extra_merged_r5_index.json",
)
TERRAINS = (
    "flat", "stairs_up", "stairs_down", "slopes", "stepping_stones_columns",
    "gap", "low_platforms_single", "low_platforms",
)
# Joint targets/velocities and pelvis-local feet can be packed in float16.
# Pelvis position and rotation remain float32 for sub-centimetre alignment.
KIN = slice(0, 64)
Q = slice(0, 29)
DQ = slice(29, 58)
SOLE = slice(58, 64)
MIN_WINDOW = 24
MAX_LOOK = 5


def indexed_episodes():
    index = {}
    for path in INDICES:
        rows = json.loads(path.read_text())
        if index.keys() & rows.keys():
            raise ValueError("Source index episode IDs collide")
        index.update(rows)
    return index


def motion_windows(file, is_dagger):
    valid = file["train_window_valid"][:].astype(bool)
    if not valid.any():
        return []
    if is_dagger:
        # R5 labels valid anchors only when the expert executes the entire
        # 20-frame next window. Join overlapping intervals without including
        # the student's intervening states.
        starts = np.flatnonzero(valid)
        cover = np.zeros(len(valid) + 1, np.int32)
        cover[starts] += 1
        np.add.at(cover, np.minimum(starts + 20, len(valid)), -1)
        valid = np.cumsum(cover[:-1]) > 0
    else:
        # Base clips are entirely expert. Keep the initial stand and tail
        # excluded from train_window_valid only by the diffusion margins.
        valid = (file["joint_limit_excess_physics"][:] <= np.deg2rad(10)
                 if "joint_limit_excess_physics" in file else np.ones(len(valid), bool))
    bounds = np.flatnonzero(np.diff(np.r_[False, valid, False]))
    return [(a, b) for a, b in zip(bounds[::2], bounds[1::2]) if b - a >= MIN_WINDOW + MAX_LOOK]


class MotionLibrary:
    def __init__(self, device, smoke_episodes_per_skill=None, load_teacher_targets=False,
                 load_contacts=False, stair_curriculum=False):
        rows = [r for r in indexed_episodes().values() if r["split"] == "train" and r["train_windows"] > 0]
        if smoke_episodes_per_skill is not None:
            used = Counter()
            subset = []
            for row in rows:
                terrain = row["terrain"]
                if used[terrain] < smoke_episodes_per_skill:
                    subset.append(row)
                    used[terrain] += 1
            rows = subset
        print(f"Opening {len(rows)} indexed candidate H5 episodes", flush=True)
        packed = np.empty((sum(r["frames"] for r in rows), KIN.stop), np.float16)
        roots = np.empty((len(packed), 13), np.float32)
        expert = np.empty((len(packed), 58), np.float16) if load_teacher_targets else None
        contacts = np.empty((len(packed), 2), bool) if load_contacts else None
        self.windows = []
        self.episodes = []
        staircase_frames = []
        next_frame = 0
        dof_names = None
        for i, row in enumerate(rows, start=1):
            if i % 500 == 0:
                print(f"Read {i}/{len(rows)} H5 episode headers and kinematics", flush=True)
            path = Path(row["h5_path"])
            source = path.parent.parent.name
            with h5py.File(path, "r") as file:
                if not file.attrs.get("success", False):
                    continue
                if abs(float(file.attrs["control_dt"]) - 0.02) > 1e-6:
                    raise ValueError(f"Unexpected control rate in {path}")
                names = file.attrs.get("joint_names")
                if isinstance(names, (str, bytes)):
                    names = json.loads(names)
                if names is not None:
                    names = tuple(n.decode() if isinstance(n, bytes) else str(n) for n in names)
                    if dof_names is None:
                        dof_names = names
                    if names != dof_names:
                        raise ValueError(f"Mixed DOF order in {path}")
                windows = motion_windows(file, source.startswith("dagger"))
                if not windows:
                    continue
                q = file["joint_pos"][:]
                dq = file["joint_vel"][:]
                feet = file["foot_sole_pos"][:]
                xyz = file["root_pos"][:]
                quat = file["root_rot"][:]
                vel = file["root_lin_vel_com_native_analysis"][:] if "root_lin_vel_com_native_analysis" in file else np.gradient(xyz, 0.02, axis=0)
                omega = file["root_ang_vel"][:]
                pose = np.concatenate((xyz, quat, vel, omega), axis=1).astype(np.float32)
                kin = np.concatenate((q, dq, feet.reshape(len(q), 6)), axis=1)
                if not np.isfinite(kin).all() or not np.isfinite(pose).all():
                    raise ValueError(f"Nonfinite expert state in {path}")
                if not np.allclose(np.linalg.norm(quat, axis=1), 1, atol=0.002):
                    raise ValueError(f"Invalid XYZW quaternion in {path}")
                end = next_frame + len(q)
                packed[next_frame:end] = kin
                roots[next_frame:end] = pose
                if expert is not None:
                    target = file["action"][:]
                    issued = file["executed_action"][:] if "executed_action" in file else target
                    if not (target.shape == (len(q), 29) and issued.shape == target.shape
                            and np.isfinite(target).all() and np.isfinite(issued).all()):
                        raise ValueError(f"Invalid expert PD targets in {path}")
                    expert[next_frame:end, :29] = target
                    expert[next_frame, 29:] = q[0]
                    expert[next_frame + 1:end, 29:] = issued[:-1]
                if contacts is not None:
                    bits = file["foot_contact"][:]
                    if bits.shape not in {(len(q), 2), (len(q), 4)}:
                        raise ValueError(f"Unexpected foot-contact layout in {path}: {bits.shape}")
                    contacts[next_frame:end] = bits.reshape(len(q), 2, -1).any(axis=-1)
                episode_idx = len(self.episodes)
                self.episodes.append(dict(
                    path=str(path), source=source, terrain=row["terrain"], level=int(row["terrain_level"]),
                    seed=int(row["terrain_seed"]), first_frame=next_frame,
                    root_start=tuple(float(x) for x in xyz[0]),
                    bounds=(xyz[:, :2].min(0), xyz[:, :2].max(0)), meta=dict(
                        checkpoint=file.attrs.get("checkpoint", file.attrs.get("teacher_checkpoint")),
                        tile_column=file.attrs.get("tile_column"),
                        geometry_hash=row.get("terrain_geometry_sha256"),
                    ),
                ))
                if stair_curriculum and row["terrain"] == "stairs_up":
                    future = np.minimum(np.arange(len(xyz)) + 20, len(xyz) - 1)
                    approaching_rise = (xyz[future, 2] - xyz[:, 2]) > 0.09
                    for number, (lo, hi) in enumerate(windows, start=len(self.windows)):
                        frames = np.flatnonzero(approaching_rise[lo:hi - MIN_WINDOW - MAX_LOOK + 1]) + lo
                        if len(frames):
                            staircase_frames.append(np.column_stack((
                                next_frame + frames, np.full(len(frames), number, dtype=np.int64),
                            )))
                self.windows.extend((next_frame + a, next_frame + b, episode_idx) for a, b in windows)
                next_frame = end
        if not next_frame or dof_names is None:
            raise ValueError("No usable named 50 Hz expert trajectories")
        self.dof_names = dof_names
        self.kin = torch.as_tensor(packed[:next_frame], device=device)
        self.root = torch.as_tensor(roots[:next_frame], device=device)
        self.teacher_targets = torch.as_tensor(expert[:next_frame], device=device) if expert is not None else None
        self.contacts = torch.as_tensor(contacts[:next_frame], device=device) if contacts is not None else None
        self.windows = np.asarray(self.windows, dtype=np.int64)
        self.staircase_frames = np.concatenate(staircase_frames) if staircase_frames else np.empty((0, 2), np.int64)
        print("Motion library", len(self.episodes), "episodes,", len(self.windows), "expert windows,",
              next_frame, "frames", Counter((e["source"], e["terrain"]) for e in self.episodes), flush=True)
