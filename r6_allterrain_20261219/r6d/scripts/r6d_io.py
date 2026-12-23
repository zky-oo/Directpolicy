"""Transactional HDF5 writer and 10-substep onboard-aligned validator for r6d."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import h5py
import numpy as np


def _project_pd_target_np(
    rate: np.ndarray,
    q: np.ndarray,
    dq: np.ndarray,
    kp: np.ndarray,
    kd: np.ndarray,
    effort: np.ndarray,
    lower: np.ndarray,
    upper: np.ndarray,
) -> np.ndarray:
    center = q + kd * dq / kp
    margin = effort / kp
    return np.clip(np.clip(rate, center - margin, center + margin), lower, upper)


def save_and_validate_r6d_episode(
    path: Path | str,
    arrays: dict[str, Any],
    depth: dict[str, Any],
    metadata: dict[str, Any],
) -> dict[str, Any]:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    partial = path.with_suffix(".h5.partial")
    if path.exists() or partial.exists():
        raise FileExistsError(f"Refusing to overwrite existing file: {path}")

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
                raise ValueError(f"Non-finite values in dataset {key}")
            if key in ("action_mean", "q_target") and "action" in f and np.array_equal(a, np.asarray(arrays["action"])):
                f[key] = f["action"]  # hard link, no duplicate storage
                continue
            f.create_dataset(key, data=a, compression="gzip", compression_opts=2, shuffle=True)
        for key, values in depth.items():
            if key == "ratio":
                continue
            a = np.asarray(values)
            if a.dtype == np.float64:
                a = a.astype(np.float32)
            if np.issubdtype(a.dtype, np.floating) and not np.isfinite(a).all():
                raise ValueError(f"Non-finite values in depth dataset {key}")
            f.create_dataset(key, data=a, compression="gzip", compression_opts=2, shuffle=True)
        f.flush()
    partial.replace(path)
    return validate_r6d_episode(path)


def validate_r6d_episode(path: Path | str) -> dict[str, Any]:
    path = Path(path)
    with h5py.File(path, "r") as f:
        T = int(f.attrs["length"])
        Td = len(f["depth"])
        required_shapes = [
            ("state", (T, 114)),
            ("command", (T, 5)),
            ("action", (T, 29)),
            ("q_target", (T, 29)),
            ("executed_action", (T, 29)),
            ("student_executed", (T,)),
            ("body_pos", (T, 30, 3)),
            ("body_rot", (T, 30, 4)),
            ("foot_contact", (T, 4)),
            ("foot_contact_force4", (T, 4)),
            ("foot_sole_pos", (T, 2, 3)),
            ("foot_sole_rot", (T, 2, 6)),
            ("depth", (Td, 54, 96)),
            ("depth_valid", (Td, 54, 96)),
            ("substep_delayed_clamped", (T, 10, 29)),
            ("substep_rate_target", (T, 10, 29)),
            ("substep_sent_target", (T, 10, 29)),
            ("physics_q_pre", (T, 10, 29)),
            ("physics_dq_pre", (T, 10, 29)),
            ("physics_tau_applied", (T, 10, 29)),
            ("train_window_valid", (T,)),
        ]
        for key, shape in required_shapes:
            assert key in f, f"Missing dataset {key} in {path}"
            assert f[key].shape == shape, (key, f[key].shape, shape)

        # Depth invariants
        depth_arr = f["depth"][:]
        depth_valid = f["depth_valid"][:]
        assert depth_arr.dtype == np.uint16
        assert np.all(depth_arr > 0)
        assert np.all(depth_arr[depth_valid == 0] == 2000)
        assert np.all(np.diff(f["time"][:]) > 0)
        assert np.all(np.diff(f["depth_time"][:]) > 0)
        idx = f["depth_selected_indices"][:]
        t_arr = f["time"][:]
        avail = f["depth_available_time"][:]
        for j in range(4):
            valid = idx[:, j] >= 0
            assert np.all(avail[idx[valid, j]] <= t_arr[valid] + 1e-6)
        assert np.allclose(f["depth_reason_fraction"][:].sum(1), 1.0, atol=1e-6)
        assert np.allclose(f["depth_reason_fraction"][:, -1], depth_valid.mean((1, 2)), atol=1e-6)

        # Core action / contact / history invariants
        assert np.allclose(f["action"][:], f["q_target"][:])
        assert np.array_equal(f["foot_contact"][:], (f["foot_contact_force4"][:] > 10.0).astype(np.uint8))

        state = f["state"][:]
        exec_act = f["executed_action"][:]
        hist_err = float(np.max(np.abs(state[1:, 67:96] - exec_act[:-1]))) if T > 1 else 0.0
        assert hist_err < 1e-6, f"state[1:,67:96] != executed_action[:-1], max_err={hist_err}"

        # Per-joint audit metadata checks
        required_attrs = (
            "kp_eff",
            "kd_eff",
            "effort_limits",
            "hard_joint_limits",
            "harness_lower",
            "harness_upper",
            "pd_proj_lower",
            "pd_proj_upper",
            "slew_limit_2ms",
            "delay_ticks",
            "init_sent",
            "sim_dt",
            "control_dt",
            "foot_friction_left",
            "foot_friction_right",
            "foot_friction_precreate_left",
            "foot_friction_precreate_right",
            "ground_static_friction",
            "ground_dynamic_friction",
            "friction_injection_mode",
            "non_foot_max_diff",
        )
        for attr in required_attrs:
            assert attr in f.attrs, f"Missing attr {attr} in {path}"

        kp_eff = np.asarray(json.loads(f.attrs["kp_eff"]), dtype=np.float64)
        kd_eff = np.asarray(json.loads(f.attrs["kd_eff"]), dtype=np.float64)
        effort = np.asarray(json.loads(f.attrs["effort_limits"]), dtype=np.float64)
        limits = np.asarray(json.loads(f.attrs["hard_joint_limits"]), dtype=np.float64)
        h_lower = np.asarray(json.loads(f.attrs["harness_lower"]), dtype=np.float64)
        h_upper = np.asarray(json.loads(f.attrs["harness_upper"]), dtype=np.float64)
        p_lower = np.asarray(json.loads(f.attrs["pd_proj_lower"]), dtype=np.float64)
        p_upper = np.asarray(json.loads(f.attrs["pd_proj_upper"]), dtype=np.float64)
        slew = np.asarray(json.loads(f.attrs["slew_limit_2ms"]), dtype=np.float64)
        init_sent = np.asarray(json.loads(f.attrs["init_sent"]), dtype=np.float64)
        for arr_name, arr in (
            ("kp_eff", kp_eff),
            ("kd_eff", kd_eff),
            ("effort_limits", effort),
            ("h_lower", h_lower),
            ("h_upper", h_upper),
            ("p_lower", p_lower),
            ("p_upper", p_upper),
            ("slew", slew),
            ("init_sent", init_sent),
        ):
            assert arr.shape == (29,) and np.all(np.isfinite(arr)), f"Bad attr {arr_name}"
        assert limits.shape == (29, 2) and np.all(np.isfinite(limits))
        assert abs(float(f.attrs["sim_dt"]) - 0.002) < 1e-6
        assert abs(float(f.attrs["control_dt"]) - 0.020) < 1e-6
        assert str(f.attrs["friction_injection_mode"]) == "precreate_asset_rigid_shape_properties"

        # Friction finiteness, ordering, and precreate==postreset check
        fl = float(f.attrs["foot_friction_left"])
        fr = float(f.attrs["foot_friction_right"])
        pfl = float(f.attrs["foot_friction_precreate_left"])
        pfr = float(f.attrs["foot_friction_precreate_right"])
        gs = float(f.attrs["ground_static_friction"])
        gd = float(f.attrs["ground_dynamic_friction"])
        nf_diff = float(f.attrs["non_foot_max_diff"])
        assert all(np.isfinite(x) and x > 0.0 for x in (fl, fr, pfl, pfr, gs, gd))
        assert gs + 1e-9 >= gd
        assert abs(fl - pfl) < 1e-6 and abs(fr - pfr) < 1e-6
        assert nf_diff == 0.0, f"non_foot_max_diff={nf_diff}"

        # executed_action inside [harness_lower, harness_upper]
        exec_lo_viol = float(np.max(np.maximum(h_lower[None, :] - exec_act, 0.0)))
        exec_hi_viol = float(np.max(np.maximum(exec_act - h_upper[None, :], 0.0)))
        exec_bound_err = max(exec_lo_viol, exec_hi_viol)
        assert exec_bound_err < 1e-6, f"executed_action outside harness bounds: {exec_bound_err}"

        # Full 10-substep PD torque and 2 ms slew + project_pd_target recomputation
        delayed_sub = f["substep_delayed_clamped"][:].astype(np.float64)
        rate_sub = f["substep_rate_target"][:].astype(np.float64)
        sent_sub = f["substep_sent_target"][:].astype(np.float64)
        q_pre = f["physics_q_pre"][:].astype(np.float64)
        dq_pre = f["physics_dq_pre"][:].astype(np.float64)
        tau_sub = f["physics_tau_applied"][:].astype(np.float64)

        # Delayed clamped must respect harness bounds
        del_bound_err = float(
            max(
                np.max(np.maximum(h_lower[None, None, :] - delayed_sub, 0.0)),
                np.max(np.maximum(delayed_sub - h_upper[None, None, :], 0.0)),
            )
        )
        assert del_bound_err < 1e-5, f"substep_delayed_clamped outside harness bounds: {del_bound_err}"

        # PD torque recomputation
        unclipped = kp_eff[None, None, :] * (sent_sub - q_pre) - kd_eff[None, None, :] * dq_pre
        tau_recomp = np.clip(unclipped, -effort[None, None, :], effort[None, None, :])
        pd_err = float(np.max(np.abs(tau_recomp - tau_sub)))
        assert pd_err < 5e-4, f"PD torque recomputation max err={pd_err}"

        # Slew + project_pd_target recomputation across continuous 10*T physics steps
        delayed_flat = delayed_sub.reshape(T * 10, 29)
        rate_flat = rate_sub.reshape(T * 10, 29)
        sent_flat = sent_sub.reshape(T * 10, 29)
        q_flat = q_pre.reshape(T * 10, 29)
        dq_flat = dq_pre.reshape(T * 10, 29)

        prev_sent = np.empty_like(sent_flat)
        prev_sent[0] = init_sent
        if len(sent_flat) > 1:
            prev_sent[1:] = sent_flat[:-1]

        rate_recomp = prev_sent + np.clip(delayed_flat - prev_sent, -slew[None, :], slew[None, :])
        sent_recomp = _project_pd_target_np(
            rate_recomp, q_flat, dq_flat, kp_eff[None, :], kd_eff[None, :], effort[None, :], p_lower[None, :], p_upper[None, :]
        )
        rate_err = float(np.max(np.abs(rate_recomp - rate_flat)))
        slew_proj_err = float(np.max(np.abs(sent_recomp - sent_flat)))
        assert rate_err < 1e-4, f"2ms slew rate target recomputation max err={rate_err}"
        assert slew_proj_err < 1e-4, f"2ms slew + project_pd_target recomputation max err={slew_proj_err}"

        # Teacher window purity & student history counts
        tw_mask = f["train_window_valid"][:].astype(bool)
        tw = np.flatnonzero(tw_mask)
        se = f["student_executed"][:].astype(bool)
        assert len(tw) > 0, f"Empty train_window_valid in {path}"
        for t in tw:
            assert t + 20 <= T and not se[t : t + 20].any(), f"Non-teacher tick in window {t}"

        full4_anchors = 0
        any4_anchors = 0
        for t in tw:
            if t >= 4:
                seg = se[t - 4 : t]
                if seg.all():
                    full4_anchors += 1
                if seg.any():
                    any4_anchors += 1

        # Stand flag convention check if present in attrs
        stand_bad = int(f.attrs.get("stand_bad", 0))
        assert stand_bad == 0, f"stand_bad={stand_bad}"

        pos_contact = float(f["foot_contact"][:].mean())
        assert pos_contact > 0.0, "No measured foot contact labels"
        target = f["action"][:]
        target_excess = np.maximum(limits[:, 0] - target, target - limits[:, 1]).clip(0)
        return dict(
            path=str(path),
            frames=T,
            depth_frames=Td,
            success=bool(f.attrs["success"]),
            terrain_type=str(f.attrs["terrain_type"]),
            terrain_level=int(f.attrs["terrain_level"]),
            terrain_seed=int(f.attrs["terrain_seed"]),
            split=str(f.attrs["split"]),
            distance_m=float(f.attrs["distance_m"]),
            joint_limit_excess_deg=float(np.rad2deg(f.attrs["joint_limit_excess_rad"])),
            pd_target_max_excess_deg=float(np.rad2deg(target_excess.max())),
            train_windows=int(len(tw)),
            full4_student_anchors=int(full4_anchors),
            any4_student_anchors=int(any4_anchors),
            student_executed_fraction=float(se.mean()),
            bytes=path.stat().st_size,
            estimated_velocity_valid_fraction=float(f["base_lin_vel_valid"][:].mean()),
            depth_valid_fraction=float(depth_valid.mean()),
            positive_contact_fraction=pos_contact,
            route_goal_reached=bool(f.attrs["route_goal_reached"]),
            actual_torque_saturation_fraction=float(np.mean(np.abs(unclipped) > effort[None, None, :])),
            hist_err=hist_err,
            exec_bound_err=exec_bound_err,
            pd_err=pd_err,
            rate_err=rate_err,
            slew_proj_err=slew_proj_err,
            delay_ticks=int(f.attrs["delay_ticks"]),
            foot_friction_left=fl,
            foot_friction_right=fr,
            ground_static_friction=gs,
            ground_dynamic_friction=gd,
            is_nominal=bool(f.attrs.get("is_nominal", False)),
            stand_bad=stand_bad,
            depth_reason_fraction=f["depth_reason_fraction"][:].mean(0).tolist(),
        )
