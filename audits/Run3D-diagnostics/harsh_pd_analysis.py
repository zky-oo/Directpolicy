"""Analyze realized downstairs PD tracking and the measured first-edge mesh."""
from __future__ import annotations

import json
from pathlib import Path
import sys

import numpy as np
from scipy.spatial.transform import Rotation

from case_fk_reconstruction import FootFK


APPROX_X = {5: 116.95, 6: 132.95}
HEIGHTS = {5: (2.180, 2.390), 6: (2.445, 2.675)}


def runs(mask):
    split = np.flatnonzero(np.diff(np.r_[0, mask.astype(np.int8), 0]))
    return split.reshape(-1, 2)


def nearest_edge(triangles, eid):
    xspan = np.ptp(triangles[..., 0], axis=1)
    zmin, zmax = triangles[..., 2].min(1), triangles[..., 2].max(1)
    x = triangles[..., 0].mean(1)
    low, high = HEIGHTS[eid]
    matches = ((xspan < 1e-5) & (abs(x - APPROX_X[eid]) < .11)
               & (abs(zmin-low) < .01) & (abs(zmax-high) < .01))
    chosen = triangles[matches]
    assert chosen.size
    exact = float(np.median(chosen[..., 0]))
    assert abs(exact - APPROX_X[eid]) < .01
    return exact, dict(
        x_m=exact, x_range_m=[float(chosen[..., 0].min()), float(chosen[..., 0].max())],
        z_range_m=[float(chosen[..., 2].min()), float(chosen[..., 2].max())],
        y_coverage_in_saved_crop_m=[float(chosen[..., 1].min()), float(chosen[..., 1].max())],
        vertical_triangles=int(len(chosen)),
    )


def none_when_empty(series):
    return [float(x) for x in np.quantile(series, (.05,.5,.95))] if series.size else None


def segment_metrics(tick_mask, toe, target, delayed, fz, track):
    active = np.column_stack((tick_mask, tick_mask)) & (fz < 20.0)
    wants = tick_mask[:, None] & (delayed >= 0.0)
    bursts = [a for foot in range(2) for a in runs((wants & active)[:, foot])]
    return {
        "selected_physics_steps": int(tick_mask.sum()),
        "actual_toe_crosses_edge_ticks_either_side": int(np.any(toe[tick_mask] >= 0, axis=1).sum()),
        "instantaneous_joint_target_toe_crosses_ticks_either_side": int(np.any(target[tick_mask] >= 0, axis=1).sum()),
        "delayed_joint_target_toe_crosses_ticks_either_side": int(np.any(delayed[tick_mask] >= 0, axis=1).sum()),
        "delayed_target_crosses_on_unloaded_foot_samples": int((active & wants).sum()),
        "longest_delayed_target_crossing_while_unloaded_s": max(
            (int(stop - start)*.002 for start, stop in bursts), default=0.0
        ),
        "toe_realized_minus_edge_m_p05_p50_p95": none_when_empty(toe[tick_mask].max(axis=1)),
        "toe_target_minus_actual_when_delayed_target_crosses_m_p05_p50_p95": none_when_empty((delayed-toe)[wants]),
        "toe_kinematic_tracking_abs_gap_m_p05_p50_p95": none_when_empty(np.abs(track[tick_mask]).ravel()),
    }


def inferred_pelvis(fk, q_before, foot_after, native_root, valid):
    # The native root tensor need not update each physics tick. Invert the
    # previous refreshed foot transforms using current pre-PD joint angles.
    identity = np.zeros_like(native_root)
    identity[..., 6] = 1
    local_p, local_r = fk.pose(identity, q_before)
    previous_feet = foot_after[:, :-1]
    previous_rotation = Rotation.from_quat(previous_feet[..., 3:7].reshape(-1, 4)).as_matrix()
    previous_rotation = previous_rotation.reshape(*previous_feet.shape[:-1], 3, 3)
    r = previous_rotation @ np.swapaxes(local_r[:, 1:], -1, -2)
    p = previous_feet[..., :3] - np.einsum("...fij,...fj->...fi", r, local_p[:, 1:])
    compare = np.repeat(valid, 10, axis=1)[:, 1:] & np.repeat(valid, 10, axis=1)[:, :-1]
    both_feet = np.linalg.norm(p[..., 0, :] - p[..., 1, :], axis=-1)
    relative = r[..., 0, :, :] @ np.swapaxes(r[..., 1, :, :], -1, -2)
    angular = Rotation.from_matrix(relative.reshape(-1, 3, 3)).magnitude().reshape(relative.shape[:-2])
    compare_control = compare & ((np.arange(compare.shape[-1]) + 1) % 10 == 0)
    root_disagreement = np.linalg.norm(p.mean(axis=-2) - native_root[:, 1:, :3], axis=-1)
    estimate = native_root.copy()
    estimate[:, 1:, :3] = p.mean(axis=-2)
    estimate[:, 1:, 3:7] = Rotation.from_matrix(r[..., 0, :, :].reshape(-1, 3, 3)).as_quat().reshape(*p.shape[:2], 4)
    assert np.quantile(both_feet[compare], .999) < .002
    assert np.quantile(angular[compare], .999) < .003
    assert np.quantile(root_disagreement[compare_control], .99) < .002
    return estimate, {
        "inverse_root_two_feet_position_disagreement_m_p05_p50_p95": none_when_empty(both_feet[compare]),
        "inverse_root_two_feet_orientation_disagreement_rad_p05_p50_p95": none_when_empty(angular[compare]),
        "inferred_vs_native_root_at_control_boundaries_m_p05_p50_p95": none_when_empty(root_disagreement[compare_control]),
    }


def stage_comparison(live, measured, delayed, fz, q, tau, limits, joint_names, first, stalled):
    # Analyze the last short approach in a successful trajectory and the
    # stalled window for the candidate. Filter into the same foot/phase and
    # realized gap band. This is a descriptive, non-randomized comparison.
    n = np.arange(len(live))
    time_window = (n >= 2000) & (n < 5000) if stalled or first is None else (n >= first - 750) & (n < first)
    report = {}
    for i, side in enumerate(("left", "right")):
        distance = (measured[:, i] >= -.09) & (measured[:, i] <= -.015)
        by_phase = {
            "unloaded": (fz[:, i] < 20) & (fz[:, 1-i] > 100),
            "loaded": (fz[:, i] > 100) & (fz[:, 1-i] < 20),
        }
        for name, phase in by_phase.items():
            selected = time_window & live & distance & phase
            knee_indices = [j for j, name in enumerate(joint_names)
                            if name.startswith(side) and any(t in name for t in ("hip_pitch", "knee", "ankle_pitch"))]
            want = delayed[:, i] >= 0
            report[side+"_"+name] = {
                "steps": int(selected.sum()),
                "positive_target_crossing_steps": int((selected & want).sum()),
                "error_and_torque": {
                    joint_names[j]: {
                        "joint_target_minus_actual_rad_p05_p50_p95": none_when_empty(q[selected, j]),
                        "near_limit_95": int((np.abs(tau[selected, j]) >= .95*limits[j]).sum()),
                        "hard_limit_99p9": int((np.abs(tau[selected, j]) >= .999*limits[j]).sum()),
                    } for j in knee_indices
                },
            }
    return report


def group(prefix):
    meta = json.loads(prefix.with_suffix(".json").read_text())
    ctrl = meta["controller"]
    part = ctrl["lower_dof_sim_indices"]
    names = ctrl["sim_dof_names"]
    zeros = np.asarray(ctrl["default_dof_pos_rad"], dtype=np.float32)[0]
    scales = np.asarray(ctrl["action_scale_rad"], dtype=np.float32)[part]
    fields = ctrl["fields"]
    fk = FootFK(meta["urdf_path"], names, meta["feet"])
    with np.load(prefix.with_suffix(".npz")) as data:
        dynamic = data["pd_samples"]
        native_root = data["root_pose_before_substep"]
        foot_pose = data["foot_rigid_state"].reshape(2, 10000, 2, 13)
        centers = data["sphere_centers_link_m"]
        radii = data["sphere_radii_m"]
        actual_xyz = data["sphere_candidate_world_xyz"].reshape(2, 10000, 2, 4, 3)
        fz_after = data["foot_fz_N"]
        fz = np.concatenate((np.zeros_like(fz_after[:,:1]),fz_after[:,:-1]),axis=1) # force already measured at pre-PD time
        cases = {}
        # Lower-body indices include every joint along both pelvis-to-foot chains.
        def full(lower):
            angles = np.repeat(zeros[None, None, :], lower.shape[0], axis=0)
            angles = np.repeat(angles, lower.shape[1], axis=1)
            angles[..., part] = lower
            return angles

        q = dynamic[..., fields.index("q_before_rad")]
        target = dynamic[..., fields.index("actor_clipped")] * scales + zeros[part]
        delayed = dynamic[..., fields.index("target_rad")]
        root, validation = inferred_pelvis(fk, full(q), foot_pose, native_root, data["valid_control"])
        reconstructed_toes = [fk.toes(root, full(values), centers, radii) for values in (q, target, delayed)]
        submitted = data["submitted_nm"]
        limits = data["torque_limits_nm"]
        for j, eid in enumerate(ctrl["env_indices"]):
            edge, triangles = nearest_edge(data[f"local_solver_mesh_triangles_env{eid}"], eid)
            measured = actual_xyz[j,...,0].max(axis=-1) - edge
            measured_at_pd = np.concatenate((measured[:1], measured[:-1]))
            q_model, tgt, dly = [x[j]-edge for x in reconstructed_toes]
            live = np.repeat(data["valid_control"][j], 10)
            n = np.arange(len(live))
            focus = live & (n >= 4*500) & (n < 10*500)
            crossing = np.flatnonzero((measured >= 0).any(axis=1) & live)
            first = int(crossing[0]) if crossing.size else None
            focus_edge = live & ((measured.max(axis=1) >= -.12) & (measured.max(axis=1) <= .12))
            cases[str(eid)] = {
                "actual_first_forward_toe_cross_s": float((first+1)*.002) if first is not None else None,
                "triangles": triangles,
                "recorded_4_to_10_s": segment_metrics(focus, measured_at_pd, tgt, dly, fz[j], dly-q_model),
                "recorded_near_edge": segment_metrics(focus_edge, measured_at_pd, tgt, dly, fz[j], dly-q_model),
                "distance_and_phase_selected_approach": stage_comparison(
                    live, measured_at_pd, dly, fz[j], delayed[j]-q[j], submitted[j], limits,
                    ctrl["lower_dof_names"], first, prefix.name.endswith("r3c_ee_on_100"),
                ),
                "live_joint_error_median_rad_4_to_10_s": float(np.median(np.abs(delayed[j,focus] - q[j,focus]))),
            }
    return {"actual_delays_500hz_ticks": ctrl["delay_500hz_ticks"][5:7],
            "formal_comparison": meta["formal_comparison"], "inverse_root_validation": validation, "cases": cases}


def main():
    root = Path(sys.argv[1])
    report = {label: group(root / f"stairs_down_{label}") for label in ("baseline","r3c_ee_on_100")}
    print(json.dumps(report, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
