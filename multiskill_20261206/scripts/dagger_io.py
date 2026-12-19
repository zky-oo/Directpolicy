"""HDF5 validator for Windowed Teacher-Recovery DAgger episodes."""
from __future__ import annotations

import json
from pathlib import Path
import h5py
import numpy as np


def validate_dagger_episode(path: Path) -> dict:
    with h5py.File(path, "r") as f:
        T = int(f.attrs["length"])
        Td = len(f["depth"])
        for key, shape in [
            ("state", (T, 114)),
            ("command", (T, 5)),
            ("action", (T, 29)),
            ("executed_action", (T, 29)),
            ("student_executed", (T,)),
            ("body_pos", (T, 30, 3)),
            ("body_rot", (T, 30, 4)),
            ("foot_contact", (T, 4)),
            ("foot_sole_pos", (T, 2, 3)),
            ("foot_sole_rot", (T, 2, 6)),
            ("depth", (Td, 54, 96)),
            ("depth_valid", (Td, 54, 96)),
        ]:
            assert f[key].shape == shape, (key, f[key].shape, shape)
        assert f["depth"].dtype == np.uint16
        assert np.all(f["depth"][:][f["depth_valid"][:] == 0] == 2000)
        assert np.all(np.diff(f["time"][:]) > 0) and np.all(np.diff(f["depth_time"][:]) > 0)
        idx = f["depth_selected_indices"][:]
        t_arr = f["time"][:]
        avail = f["depth_available_time"][:]
        for j in range(4):
            valid = idx[:, j] >= 0
            assert np.all(avail[idx[valid, j]] <= t_arr[valid] + 1e-6)
        assert np.allclose(f["action"][:], f["q_target"][:])
        assert np.array_equal(f["foot_contact"][:], (f["foot_contact_force4"][:] > 10).astype(np.uint8))
        assert np.array_equal(f["state"][:, 67:96][1:], f["executed_action"][:-1])
        assert len(f["depth_valid"]) == Td and np.all(f["depth"][:] > 0)
        assert f["physics_tau_applied"].shape == (T, 4, 29)
        assert np.allclose(f["depth_reason_fraction"][:].sum(1), 1, atol=1e-6)
        assert np.allclose(f["depth_reason_fraction"][:, -1], f["depth_valid"][:].mean((1, 2)), atol=1e-6)
        limits = np.asarray(json.loads(f.attrs["hard_joint_limits"]))
        target = f["action"][:]
        target_excess = np.maximum(limits[:, 0] - target, target - limits[:, 1]).clip(0)
        tw = np.flatnonzero(f["train_window_valid"][:])
        se = f["student_executed"][:]
        assert len(tw) > 0, "Empty train_window_valid in DAgger episode"
        for t in tw:
            assert t + 20 <= T and se[t : t + 20].max() == 0, f"Non-teacher tick in window {t}"
        pos_contact = float(f["foot_contact"][:].mean())
        assert pos_contact > 0, "No measured foot contact labels"
        return dict(
            path=str(path),
            frames=T,
            depth_frames=Td,
            success=bool(f.attrs["success"]),
            terrain_level=int(f.attrs["terrain_level"]),
            distance_m=float(f.attrs["distance_m"]),
            joint_limit_excess_deg=float(np.rad2deg(f.attrs["joint_limit_excess_rad"])),
            train_windows=int(len(tw)),
            bytes=Path(path).stat().st_size,
            estimated_velocity_valid_fraction=float(f["base_lin_vel_valid"][:].mean()),
            depth_valid_fraction=float(f["depth_valid"][:].mean()),
            positive_contact_fraction=pos_contact,
            student_executed_fraction=float(se.mean()),
            split=str(f.attrs["split"]),
            terrain_seed=int(f.attrs["terrain_seed"]),
            terrain_geometry_sha256=str(f.attrs["terrain_geometry_sha256"]),
            route_goal_reached=bool(f.attrs["route_goal_reached"]),
            actual_torque_saturation_fraction=float(f.attrs["actual_torque_saturation_fraction"]),
            pd_target_max_excess_deg=float(np.rad2deg(target_excess.max())),
            depth_reason_fraction=f["depth_reason_fraction"][:].mean(0).tolist(),
        )
