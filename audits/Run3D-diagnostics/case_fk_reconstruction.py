"""Reconstruct Run3C case targets and validate URDF FK against frozen observed poses."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import sys
import xml.etree.ElementTree as ET

import numpy as np
from scipy.spatial.transform import Rotation


class FootFK:
    def __init__(self, path, dof_names, feet):
        model = ET.parse(path).getroot()
        children = {joint.find("child").attrib["link"]: joint for joint in model.findall("joint")}
        self.paths = []
        for foot in feet:
            chain, body = [], foot
            while body in children:
                joint = children[body]
                origin = joint.find("origin")
                xyz = self.xyz(origin, "xyz", "0 0 0")
                rpy = self.xyz(origin, "rpy", "0 0 0")
                kind = joint.attrib["type"]
                if kind == "fixed":
                    axis, idx = None, None
                elif kind in ("revolute", "continuous"):
                    axis = self.xyz(joint.find("axis"), "xyz", "1 0 0")
                    axis /= np.linalg.norm(axis)
                    idx = dof_names.index(joint.attrib["name"])
                else:
                    raise ValueError(f"unsupported joint kind: {kind}")
                chain.append((xyz, Rotation.from_euler("xyz", rpy).as_matrix(), axis, idx))
                body = joint.find("parent").attrib["link"]
            assert body == "pelvis", body
            self.paths.append(list(reversed(chain)))

    @staticmethod
    def xyz(element, field, default):
        return np.fromstring(element.get(field, default) if element is not None else default, sep=" ")

    def pose(self, root, q):
        shape = q.shape[:-1]
        root_R = Rotation.from_quat(root[..., 3:7].reshape(-1, 4)).as_matrix().reshape(*shape, 3, 3)
        positions, rotations = [], []
        for chain in self.paths:
            pos, rot = root[..., :3].copy(), root_R.copy()
            for shift, orientation, axis, idx in chain:
                pos += np.einsum("...ij,j->...i", rot, shift)
                rot = rot @ orientation
                if idx is not None:
                    angle_axis = q[..., idx, None] * axis
                    motion = Rotation.from_rotvec(angle_axis.reshape(-1, 3)).as_matrix().reshape(*shape, 3, 3)
                    rot = rot @ motion
            positions.append(pos)
            rotations.append(rot)
        return np.stack(positions, axis=-2), np.stack(rotations, axis=-3)

    def toes(self, root, q, centers, radii):
        p, R = self.pose(root, q)
        points = p[..., None, :] + np.einsum("...fij,fkj->...fki", R, centers)
        points[..., 2] -= radii
        return points[..., 0].max(axis=-1)


def controller_from_checkpoint(root):
    sys.path.insert(0, str(root / "scripts"))
    import eval_teacher_dr_stress as gate

    model = root / "teachers/sim2real_dr_20261215/20261217_054440-joint_stairs_dr_run3c_ee_on-locomotion/model_75296.pt"
    ckpt, digest, _ = gate.validate_checkpoint_cpu(model)
    schedule = gate.build_regime_schedule("harsh", 24, 20.0, 20261215)
    cfg = gate.configure_experiment(ckpt, terrain="stairs_down", schedule=schedule, seconds=20.0, seed=20261215)
    names = list(cfg.robot.dof_names)
    control = cfg.robot.control
    assert control.control_type == "P"
    assert cfg.randomization.setup_terms["setup_action_delay_buffers"].params["enabled"] is False
    default = np.asarray([cfg.robot.init_state.default_joint_angles[n] for n in names], dtype=np.float32)
    p = np.array([next(v for k, v in reversed(list(control.stiffness.items())) if k in name) for name in names], dtype=np.float32)
    scales = np.full(len(names), control.action_scale, dtype=np.float32)
    if control.action_scales_by_effort_limit_over_p_gain:
        # Native assignment computes scalar numerator in Python, then divides in fp32.
        numerator = np.asarray([control.action_scale * v for v in cfg.robot.dof_effort_limit_list], dtype=np.float32)
        np.divide(numerator, p, out=scales, where=p != 0)
        scales[p == 0] = 0
    delay = [int(round(schedule["delay_substeps"][e] * 5 / 2)) for e in (5, 6)]
    return digest, names, scales, default, control, delay


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("root", type=Path)
    ap.add_argument("--live-pd", action="store_true")
    args = ap.parse_args()
    orig = args.root / "evals/diag_run3c_followup_20261217/lateral_push/orig"
    meta = json.loads(orig.with_suffix(".json").read_text())
    ckpt_hash, names, scale, default, control, delay = controller_from_checkpoint(args.root)
    assert ckpt_hash == meta["ckpt_sha256"]
    urdf = Path(meta["foot_geometry"]["urdf_path"])
    assert hashlib.sha256(urdf.read_bytes()).hexdigest() == meta["foot_geometry"]["urdf_sha256"]
    fk = FootFK(urdf, names, meta["foot_geometry"]["foot_names"])

    with np.load(orig.with_suffix(".npz")) as old:
        indices = old["target_envs"]
        assert indices.tolist() == [5, 6]
        root, q, raw = [old[k][indices] for k in ("pre_root_states", "pre_dof_pos", "actions_seq")]
        foot = old["foot_state"]
        centers = old["collision_sphere_centers_link_m"]
        radii = old["collision_sphere_radii_m"]
        fz = old["foot_xyz"][indices, ..., 2].reshape(2, -1, 2)

    action = np.clip(raw, -control.action_clip_value, control.action_clip_value) if control.clip_actions else raw
    expanded = np.repeat(action, 10, axis=1)
    sequential = np.zeros_like(expanded)
    for j, d in enumerate(delay):
        sequential[j, d:] = expanded[j, :expanded.shape[1] - d]
    direct_target = action * scale + default
    delayed_500hz = sequential * scale + default
    delayed_target = delayed_500hz[:, ::10]
    solved_pos, _ = fk.pose(root[:, 1:], q[:, 1:])
    observed_pos = foot[:, :-1, -1, :, :3]
    error = np.linalg.norm(solved_pos - observed_pos, axis=-1)

    toes_actual = fk.toes(root, q, centers, radii)
    toes_direct = fk.toes(root, direct_target, centers, radii)
    toes_delayed = fk.toes(root, delayed_target, centers, radii)
    report = {
        "checkpoint_sha256": ckpt_hash, "asset": str(urdf), "asset_sha256": meta["foot_geometry"]["urdf_sha256"],
        "model_action_order": names, "action_scale_rad": scale.tolist(), "default_dof_pos_rad": default.tolist(),
        "delay_ticks": delay, "action_clip_limit": float(control.action_clip_value) if control.clip_actions else None,
        "coordinates": "current observed floating pelvis pose held fixed while replacing leg joint angles",
        "caveat": "target toe X from joint kinematics is not a commanded landing point",
        "focus": {},
    }
    for j, e in enumerate(indices):
        sample = slice(200, 500)
        edge = {5: 116.95, 6: 132.95}[int(e)]
        samples = {}
        for label, toe in (("actual", toes_actual), ("raw_policy_target", toes_direct), ("delayed_target", toes_delayed)):
            nearest = toe[j, sample].max(axis=-1) - edge
            samples[label] = {
                "closest_forward_toe_minus_edge_m_p05_p50_p95": np.quantile(nearest, [.05, .5, .95]).tolist(),
                "any_toe_forward_of_edge_ticks": int(np.sum(nearest >= 0.0)),
            }
        foot_loaded = fz[j, 4*500:10*500] > 100
        report["focus"][str(int(e))] = {
            "fk_actual_vs_recorded_position_error_m_p50_p95_max": [
                *np.quantile(error[j], [.5, .95]).tolist(), float(error[j].max())
            ],
            "counts_foot_loaded": foot_loaded.sum(axis=0).tolist(),
            "solver_edge_x_m_to_validate_with_local_triangles": edge,
            "focus_4_10_s": samples,
            "joint_tracking_4_10_abs_error_median_rad": float(np.median(np.abs(delayed_target[j,sample,:12] - q[j,sample,:12]))),
        }
    if args.live_pd:
        result_root = args.root / "evals/diag_run3d_20261217/harsh_cases_pd"
        prefix = result_root / "stairs_down_r3c_ee_on_100"
        saved = json.loads(prefix.with_suffix(".json").read_text())
        info = saved["controller"]
        assert info["delay_500hz_ticks"][5:7] == delay
        report["live_recorder_action_scale_and_default_exact"] = bool(
            np.array_equal(np.asarray(info["action_scale_rad"], dtype=np.float32), scale)
            and np.array_equal(np.asarray(info["default_dof_pos_rad"], dtype=np.float32)[0], default)
        )
        assert report["live_recorder_action_scale_and_default_exact"]
        with np.load(prefix.with_suffix(".npz")) as record:
            fields = info["fields"]
            joint = info["lower_dof_sim_indices"]
            live = record["pd_samples"]
            live_actions = live[:, ::10, :, fields.index("actor_raw")]
            live_target = live[..., fields.index("target_rad")]
            report["candidate_live_target_diff_if_same_actor_stream_rad"] = {}
            for j, e in enumerate(indices):
                same = (raw[j][:, joint] == live_actions[j]).all(axis=1)
                end = int(np.flatnonzero(~same)[0]) if (~same).any() else 1000
                report["candidate_live_target_diff_if_same_actor_stream_rad"][str(int(e))] = {
                    "consecutive_actor_ticks_match": end,
                    "max_target_abs_diff_matched_prefix": float(np.max(np.abs(
                        delayed_500hz[j,:10*end][:,joint] - live_target[j,:10*end]
                    ))) if end else None,
                }
    print(json.dumps(report, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
