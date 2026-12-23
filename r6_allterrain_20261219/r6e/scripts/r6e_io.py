"""Transactional HDF5 writer & validator for r6e (supports full_pass & failed_local_recovery)."""

from __future__ import annotations

from pathlib import Path
import sys
from typing import Any

import h5py
import numpy as np

R6D_SCRIPTS = Path("/data/g1_stairs_work/r6_allterrain_20261219/r6d/scripts")
if str(R6D_SCRIPTS) not in sys.path:
    sys.path.insert(0, str(R6D_SCRIPTS))

from r6d_io import save_and_validate_r6d_episode, validate_r6d_episode


AUDIT_KEYS_R6E = ("audit_base_h", "audit_tilt_deg", "audit_signed_dx")


def _check_r6e_extras(f: h5py.File, path: Path | str) -> dict[str, Any]:
    schema = str(f.attrs.get("schema", ""))
    outcome = str(f.attrs.get("episode_outcome", "full_pass"))
    assert outcome in ("full_pass", "failed_local_recovery"), f"{path}: bad episode_outcome {outcome!r}"
    if schema == "dagger_r6e_500hz_v1":
        T = int(f.attrs["length"])
        for k in AUDIT_KEYS_R6E:
            assert k in f, f"{path}: missing required r6e audit dataset {k}"
            arr = np.asarray(f[k])
            assert arr.shape == (T,), f"{path}: {k} shape {arr.shape} != ({T},)"
            assert np.isfinite(arr).all(), f"{path}: non-finite values in {k}"
        if "success" in f.attrs:
            expected_ok = (outcome == "full_pass")
            attr_ok = bool(f.attrs["success"])
            assert attr_ok == expected_ok, (
                f"{path}: success={attr_ok} != (outcome=='full_pass')={expected_ok}"
            )
    return {
        "episode_outcome": outcome,
        "schedule_mode": str(f.attrs.get("schedule_mode", "legacy_r6d")),
        "physically_recovered_count": int(f.attrs.get("from_student_phys_recovered_count", 0)),
        "timer_return_count": int(f.attrs.get("from_student_timer_return_count", 0)),
        "from_student_total_count": int(f.attrs.get("from_student_total_count", 0)),
        "clamp_leg_diff_gt_1e5": int(f.attrs.get("clamp_leg_diff_gt_1e5_ticks", 0)),
        "clamp_teacher_valid_ticks": int(f.attrs.get("clamp_teacher_valid_ticks", 0)),
    }


def save_and_validate_r6e_episode(
    path: Path | str,
    arrays: dict[str, Any],
    depth: dict[str, Any],
    metadata: dict[str, Any],
) -> dict[str, Any]:
    outcome = str(metadata.get("episode_outcome", "full_pass"))
    assert outcome in ("full_pass", "failed_local_recovery"), f"Bad episode_outcome: {outcome}"
    if "success" in metadata:
        meta_ok = bool(metadata["success"])
        assert meta_ok == (outcome == "full_pass"), (
            f"Metadata mismatch: success={meta_ok} vs episode_outcome={outcome}"
        )
    rec = save_and_validate_r6d_episode(path, arrays, depth, metadata)
    with h5py.File(path, "r") as f:
        rec.update(_check_r6e_extras(f, path))
    return rec


def validate_r6e_episode(path: Path | str) -> dict[str, Any]:
    rec = validate_r6d_episode(path)
    with h5py.File(path, "r") as f:
        rec.update(_check_r6e_extras(f, path))
    return rec
