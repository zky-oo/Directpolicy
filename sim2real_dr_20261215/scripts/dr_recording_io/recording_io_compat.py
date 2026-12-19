"""Compatible v2 / v2_1 HDF5 validation supporting 4 and 10 substeps with atomic validate-before-publish."""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Callable, Dict, Optional

import h5py
import numpy as np

from dr_keyframe_utils import KEYFRAME_MAX_AGE_S

SUPPORTED_SUBSTEPS = (4, 10)
LEGACY_SCHEMA_VERSION = "rpl_teacher_recording_v2"
SCHEMA_VERSION_V2_1 = "rpl_teacher_recording_v2_1"

_PHYSICS_TIMELINE_KEYS = (
    "physics_tau_applied",
    "physics_q_pre",
    "physics_dq_pre",
    "physics_q_target_applied",
    "physics_tau_saturated",
)


def _attr_array(f: h5py.File, key: str) -> Optional[np.ndarray]:
    if key not in f.attrs:
        return None
    raw = f.attrs[key]
    if isinstance(raw, bytes):
        raw = raw.decode("utf-8", errors="replace")
    if isinstance(raw, str):
        raw = json.loads(raw)
    return np.asarray(raw, dtype=np.float64)


def reconstruct_fifo_applied_target(
    desired_action: np.ndarray,
    substeps: int,
    delay_substeps: int,
) -> np.ndarray:
    """Reconstruct exact substep FIFO delayed PD target timeline (prefilled with first recorded desired action)."""
    desired = np.asarray(desired_action, dtype=np.float64)
    T, D = desired.shape
    S = int(substeps)
    k = int(delay_substeps)
    if k < 0:
        raise ValueError(f"Negative delay_substeps: {k}")
    flat = np.repeat(desired, S, axis=0)
    if k == 0:
        return flat.reshape(T, S, D)
    pad = np.repeat(desired[0:1], k, axis=0)
    return np.concatenate([pad, flat], axis=0)[: T * S].reshape(T, S, D)


def _resolve_pd_params(f: h5py.File, is_v2_1: bool):
    limits = _attr_array(f, "effort_limits_Nm")
    kp_eff = _attr_array(f, "pd_kp_effective")
    kd_eff = _attr_array(f, "pd_kd_effective")
    if kp_eff is not None and kd_eff is not None and limits is not None:
        return kp_eff, kd_eff, limits

    if is_v2_1:
        missing = [k for k in ("pd_kp_effective", "pd_kd_effective", "effort_limits_Nm") if k not in f.attrs]
        raise AssertionError(f"v2_1 schema missing PD/effort attributes for torque recomputation: {missing}")

    kp = _attr_array(f, "pd_kp")
    kd = _attr_array(f, "pd_kd")
    if kp is None or kd is None or limits is None:
        return None, None, None
    kp_scale = _attr_array(f, "kp_scale")
    kd_scale = _attr_array(f, "kd_scale")
    if kp_scale is not None and kd_scale is not None:
        return kp * kp_scale, kd * kd_scale, limits
    kp_range = _attr_array(f, "kp_range")
    kd_range = _attr_array(f, "kd_range")
    # Legacy v2 files randomized kp/kd per joint without storing full 29-element scales.
    if kp_range is not None and abs(float(kp_range[1]) - float(kp_range[0])) > 1e-6:
        return None, None, None
    if kd_range is not None and abs(float(kd_range[1]) - float(kd_range[0])) > 1e-6:
        return None, None, None
    return kp, kd, limits


def validate_episode_compat(path: Path | str, *, dagger: Optional[bool] = None) -> Dict[str, Any]:
    """Validate 4-substep (200 Hz) or 10-substep (500 Hz) teacher/DAgger HDF5 episode."""
    path = Path(path)
    with h5py.File(path, "r") as f:
        schema = str(f.attrs.get("schema_version", ""))
        assert schema.startswith(LEGACY_SCHEMA_VERSION), f"Unsupported schema_version: {schema!r}"
        is_v2_1 = schema == SCHEMA_VERSION_V2_1

        if dagger is None:
            is_dagger = bool(f.attrs.get("dagger_recovery", False)) or ("student_executed" in f)
        else:
            is_dagger = bool(dagger)

        T = int(f.attrs["length"])
        assert T > 0, f"Invalid episode length: {T}"
        Td = len(f["depth"])

        required_shapes = [
            ("state", (T, 114)),
            ("command", (T, 5)),
            ("action", (T, 29)),
            ("body_pos", (T, 30, 3)),
            ("body_rot", (T, 30, 4)),
            ("foot_contact", (T, 4)),
            ("foot_sole_pos", (T, 2, 3)),
            ("foot_sole_rot", (T, 2, 6)),
            ("depth", (Td, 54, 96)),
            ("depth_valid", (Td, 54, 96)),
        ]
        if is_dagger:
            required_shapes.extend([("executed_action", (T, 29)), ("student_executed", (T,))])

        for key, shape in required_shapes:
            assert key in f, f"Missing dataset {key}"
            assert f[key].shape == shape, (key, f[key].shape, shape)

        assert f["depth"].dtype == np.uint16
        depth_arr = f["depth"][:]
        depth_valid_arr = f["depth_valid"][:]
        assert len(depth_valid_arr) == Td and np.all(depth_arr > 0)
        if is_dagger or is_v2_1:
            assert np.all(depth_arr[depth_valid_arr == 0] == 2000), "Invalid depth pixels not filled with 2000mm"

        t_arr = f["time"][:]
        d_time = f["depth_time"][:]
        d_avail = f["depth_available_time"][:]
        assert len(t_arr) == T
        assert np.all(np.diff(t_arr) > 0), "Non-monotonic control time"
        if Td > 1:
            assert np.all(np.diff(d_time) > 0), "Non-monotonic depth_time"
        assert len(d_avail) == Td

        idx = f["depth_selected_indices"][:]
        assert idx.shape == (T, 4), idx.shape
        for j in range(4):
            valid = idx[:, j] >= 0
            assert np.all(idx[valid, j] < Td), f"depth_selected_indices out of bounds in col {j}"
            assert np.all(d_avail[idx[valid, j]] <= t_arr[valid] + 1e-6), f"Non-causal depth_selected_indices col {j}"

        assert np.allclose(f["action"][:], f["q_target"][:])
        assert np.array_equal(f["foot_contact"][:], (f["foot_contact_force4"][:] > 10).astype(np.uint8))
        if is_dagger:
            assert np.array_equal(f["state"][:, 67:96][1:], f["executed_action"][:-1])
        else:
            assert np.array_equal(f["state"][:, 67:96][1:], f["action"][:-1])

        assert "physics_tau_applied" in f, "Missing physics_tau_applied"
        tau_shape = f["physics_tau_applied"].shape
        assert len(tau_shape) == 3 and tau_shape[0] == T and tau_shape[2] == 29, tau_shape
        substeps = int(tau_shape[1])
        assert substeps in SUPPORTED_SUBSTEPS, f"Unsupported substep count {substeps}; expected {SUPPORTED_SUBSTEPS}"

        control_dt = float(f.attrs["control_dt"]) if "control_dt" in f.attrs else None
        physics_dt = float(f.attrs["physics_dt"]) if "physics_dt" in f.attrs else None
        if is_v2_1:
            assert control_dt is not None and physics_dt is not None, "v2_1 requires control_dt and physics_dt"
            assert "physics_substeps_per_control_step" in f.attrs, "v2_1 requires physics_substeps_per_control_step"
            assert int(f.attrs["physics_substeps_per_control_step"]) == substeps
            for req_delay in ("delay_substeps", "action_delay_ms", "action_delay_s"):
                assert req_delay in f.attrs, f"v2_1 missing required delay attribute: {req_delay}"
        if control_dt is not None and physics_dt is not None:
            assert control_dt > 0.0 and physics_dt > 0.0
            ratio = control_dt / physics_dt
            assert abs(ratio - substeps) < 1e-4, f"control_dt/physics_dt={ratio} != substeps={substeps}"
            if "delay_substeps" in f.attrs and "action_delay_ms" in f.attrs:
                delay_k = int(f.attrs["delay_substeps"])
                delay_ms = float(f.attrs["action_delay_ms"])
                assert delay_k >= 0, f"Invalid delay_substeps={delay_k}"
                expected_ms = delay_k * physics_dt * 1000.0
                assert abs(delay_ms - expected_ms) <= 1e-3, (
                    f"Delay metadata mismatch: delay_substeps={delay_k} * physics_dt={physics_dt}s != {delay_ms} ms"
                )
                if "action_delay_s" in f.attrs:
                    delay_s = float(f.attrs["action_delay_s"])
                    assert abs(delay_s - delay_k * physics_dt) <= 1e-6, (
                        f"Delay metadata mismatch: delay_substeps={delay_k} * physics_dt={physics_dt}s != {delay_s} s"
                    )

        for pkey in _PHYSICS_TIMELINE_KEYS:
            if pkey not in f:
                if is_v2_1:
                    raise AssertionError(f"v2_1 missing required physics timeline dataset: {pkey}")
                continue
            arr = f[pkey][:]
            assert arr.shape == (T, substeps, 29), (pkey, arr.shape, (T, substeps, 29))
            if np.issubdtype(arr.dtype, np.floating):
                assert np.isfinite(arr).all(), f"Nonfinite values in {pkey}"

        kp_eff, kd_eff, effort_limits = _resolve_pd_params(f, is_v2_1=is_v2_1)
        if kp_eff is not None and kd_eff is not None and effort_limits is not None:
            if all(k in f for k in ("physics_q_pre", "physics_dq_pre", "physics_q_target_applied")):
                q_pre = f["physics_q_pre"][:].astype(np.float64)
                dq_pre = f["physics_dq_pre"][:].astype(np.float64)
                q_tgt = f["physics_q_target_applied"][:].astype(np.float64)
                tau_applied = f["physics_tau_applied"][:].astype(np.float64)
                if is_v2_1:
                    desired_seq = f["executed_action"][:] if is_dagger else f["action"][:]
                    expected_q_tgt = reconstruct_fifo_applied_target(desired_seq, substeps, int(f.attrs["delay_substeps"]))
                    assert np.allclose(expected_q_tgt, q_tgt, atol=5e-4), (
                        f"FIFO applied target mismatch max_diff={np.max(np.abs(expected_q_tgt - q_tgt)):.6f}"
                    )
                unclipped = kp_eff[None, None, :] * (q_tgt - q_pre) - kd_eff[None, None, :] * dq_pre
                expected_tau = np.clip(unclipped, -effort_limits[None, None, :], effort_limits[None, None, :])
                assert np.allclose(expected_tau, tau_applied, atol=5e-4), (
                    f"Torque recomputation mismatch max_diff={np.max(np.abs(expected_tau - tau_applied)):.6f}"
                )
                if is_v2_1:
                    sat = f["physics_tau_saturated"][:].astype(np.uint8)
                    expected_sat = (np.abs(unclipped) > effort_limits[None, None, :]).astype(np.uint8)
                    near_boundary = np.abs(np.abs(unclipped) - effort_limits[None, None, :]) <= 1e-4
                    assert np.all((sat == expected_sat) | near_boundary), "Torque saturation bitmap mismatch"
                    sat_frac_attr = float(f.attrs["actual_torque_saturation_fraction"])
                    assert abs(sat_frac_attr - float(sat.mean())) <= 1e-6, (
                        f"actual_torque_saturation_fraction mismatch: {sat_frac_attr} vs {float(sat.mean())}"
                    )

        if "sparse_keyframe_indices" in f:
            s_idx = f["sparse_keyframe_indices"][:]
            assert s_idx.shape == (T, 4), s_idx.shape
            for j in range(4):
                valid_s = s_idx[:, j] >= 0
                assert np.all(s_idx[valid_s, j] < Td)
                assert np.all(d_avail[s_idx[valid_s, j]] <= t_arr[valid_s] + 1e-6)
        if "sparse_capture_span_s" in f:
            span = f["sparse_capture_span_s"][:]
            assert span.shape == (T, 4), span.shape
            max_age_attr = _attr_array(f, "keyframe_max_age_s")
            max_arr = max_age_attr if max_age_attr is not None else np.asarray(KEYFRAME_MAX_AGE_S, dtype=np.float64)
            valid_sp = (span >= 0.0).all(axis=1)
            if np.any(valid_sp):
                assert np.all(span[valid_sp] <= max_arr[None, :] + 1e-5), "Capture span exceeds keyframe_max_age_s"
        if "sparse_consumption_age_s" in f:
            cage = f["sparse_consumption_age_s"][:]
            assert cage.shape == (T, 4), cage.shape
        if "sparse_latest_transport_latency_s" in f:
            tlat = f["sparse_latest_transport_latency_s"][:]
            assert tlat.shape == (T,), tlat.shape

        assert np.allclose(f["depth_reason_fraction"][:].sum(1), 1, atol=1e-6)
        assert np.allclose(f["depth_reason_fraction"][:, -1], depth_valid_arr.mean((1, 2)), atol=1e-6)

        limits = np.asarray(json.loads(f.attrs["hard_joint_limits"]))
        target = f["action"][:]
        target_excess = np.maximum(limits[:, 0] - target, target - limits[:, 1]).clip(0)

        tw = np.flatnonzero(f["train_window_valid"][:])
        if is_dagger:
            se = f["student_executed"][:]
            assert len(tw) > 0, "Empty train_window_valid in DAgger episode"
            for t in tw:
                assert t + 20 <= T and se[t : t + 20].max() == 0, f"Non-teacher tick in window {t}"

        pos_contact = float(f["foot_contact"][:].mean())
        assert pos_contact > 0, "No measured foot contact labels"

        result: Dict[str, Any] = dict(
            path=str(path),
            schema_version=schema,
            physics_substeps=substeps,
            control_dt=control_dt,
            physics_dt=physics_dt,
            frames=T,
            depth_frames=Td,
            success=bool(f.attrs["success"]),
            terrain_level=int(f.attrs["terrain_level"]),
            distance_m=float(f.attrs["distance_m"]),
            joint_limit_excess_deg=float(np.rad2deg(f.attrs["joint_limit_excess_rad"])),
            train_windows=int(len(tw)),
            bytes=path.stat().st_size,
            estimated_velocity_valid_fraction=float(f["base_lin_vel_valid"][:].mean()),
            depth_valid_fraction=float(depth_valid_arr.mean()),
            positive_contact_fraction=pos_contact,
            split=str(f.attrs["split"]),
            terrain_seed=int(f.attrs["terrain_seed"]),
            terrain_geometry_sha256=str(f.attrs["terrain_geometry_sha256"]),
            route_goal_reached=bool(f.attrs["route_goal_reached"]),
            actual_torque_saturation_fraction=float(f.attrs["actual_torque_saturation_fraction"]),
            pd_target_max_excess_deg=float(np.rad2deg(target_excess.max())),
            depth_reason_fraction=f["depth_reason_fraction"][:].mean(0).tolist(),
        )
        if "delay_substeps" in f.attrs:
            result["delay_substeps"] = int(f.attrs["delay_substeps"])
        if "action_delay_ms" in f.attrs:
            result["action_delay_ms"] = float(f.attrs["action_delay_ms"])
        if is_dagger:
            result["student_executed_fraction"] = float(f["student_executed"][:].mean())
        elif "push_events" in f.attrs:
            result["push_count"] = sum(bool(e["applied"]) for e in json.loads(f.attrs["push_events"]))
        return result


def save_episode_compat(
    path: Path | str,
    arrays: Dict[str, Any],
    depth: Dict[str, Any],
    metadata: Dict[str, Any],
    *,
    dagger: Optional[bool] = None,
    extra_validator: Optional[Callable[[Path], None]] = None,
) -> Dict[str, Any]:
    """Write episode atomically to .h5.partial, validate BEFORE publishing, then replace target path."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    partial = path.with_suffix(".h5.partial")
    if path.exists() or partial.exists():
        raise FileExistsError(str(path))

    try:
        with h5py.File(partial, "w") as f:
            for key, value in metadata.items():
                f.attrs[key] = (
                    value
                    if isinstance(value, (str, int, float, bool, np.generic))
                    else json.dumps(value, ensure_ascii=False)
                )
            for key, value in arrays.items():
                a = np.asarray(value)
                if a.dtype == np.float64:
                    a = a.astype(np.float32)
                if np.issubdtype(a.dtype, np.floating) and not np.isfinite(a).all():
                    raise ValueError(f"nonfinite {key}")
                if key in ["action_mean", "q_target"] and "action" in f and np.array_equal(a, np.asarray(arrays["action"])):
                    f[key] = f["action"]
                    continue
                f.create_dataset(key, data=a, compression="gzip", compression_opts=2, shuffle=True)
            for key, values in depth.items():
                if key == "ratio":
                    continue
                a = np.asarray(values)
                if a.dtype == np.float64 and key not in ("depth_time", "depth_available_time"):
                    a = a.astype(np.float32)
                f.create_dataset(key, data=a, compression="gzip", compression_opts=2, shuffle=True)
            f.flush()

        rec = validate_episode_compat(partial, dagger=dagger)
        if extra_validator is not None:
            extra_validator(partial)
        partial.replace(path)
        rec["path"] = str(path)
        rec["bytes"] = path.stat().st_size
        return rec
    except Exception:
        if partial.exists():
            try:
                partial.unlink()
            except OSError:
                pass
        raise
