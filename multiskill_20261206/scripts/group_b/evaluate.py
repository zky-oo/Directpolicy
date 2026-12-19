"""Run the original DirectPolicy evaluation worker with a Group B controller."""
from __future__ import annotations

import argparse
from dataclasses import replace
import hashlib
import json
from pathlib import Path
from types import MethodType
from unittest.mock import patch

from runtime import require_runtime

require_runtime()

import eval_multiskill_dp as dp
import numpy as np
import torch

from foothold_prior import FootTargetCorrection
from holosoma.agents.modules.module_utils import setup_ppo_actor_module
from holosoma.config_types.experiment import ExperimentConfig
from holosoma.utils import sim_utils
from holosoma.utils.rotations import quat_apply, quat_mul
from motion_library import PROJECT, indexed_episodes
from recording_math import URDFFK
from recording_sensors import Contacts
from tracker import (
    InferenceTracker, LOOKAHEAD, features, inverse_quat, local_reference_targets, pitch_feedback, yaw_quat,
)

EVAL_ROOT = PROJECT / "evals/group_b"
MODEL_ROOT = PROJECT / "baselines/group_b"
BASELINE_SHA = "9223e6df262fb95d495f7e548aad20c48ada86c4d706a671836a66b306c26463"
TERRAIN_GROUPS = (
    ("stairs_up", "stairs_down", "slopes"),
    ("stepping_stones_columns", "gap", "flat"),
    ("low_platforms_single", "low_platforms"),
)
TRACK_DIAGNOSTICS = {"stairs_up", "stairs_up_r36", "stepping_stones_columns"}
N_ENVS = 16
SEED = 20261206


def file_sha(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as file:
        for block in iter(lambda: file.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def json_write(path, data):
    temporary = path.with_suffix(".partial")
    temporary.write_text(json.dumps(data, indent=2, allow_nan=False) + "\n")
    temporary.replace(path)


def npz_write(path, **arrays):
    temporary = path.with_suffix(".partial")
    with temporary.open("wb") as file:
        np.savez_compressed(file, **arrays)
    temporary.replace(path)


def eval_case(terrain, delay, batch=None):
    if batch is None:
        slot = next(group.index(terrain) for group in TERRAIN_GROUPS if terrain in group)
        return f"{terrain}_d{delay}", dict(
            terrain=terrain, delay_substeps=delay, num_envs=N_ENVS,
            seed=SEED + 100 * slot, vx=0.45 if terrain == "stepping_stones_columns" else 0.50,
            levels="", seconds=None, goal_distance=None,
        )
    if terrain != "stairs_up_r36" or delay not in (4, 6) or not 0 <= batch <= 11:
        raise ValueError("Invalid Suite R-36 case")
    levels = "4,5,6" if batch % 2 == 0 else "5,6,7"
    seed = 501 + batch
    return f"suite_r36_b{batch:02d}_s{seed}_d{delay}", dict(
        terrain=terrain, delay_substeps=delay, num_envs=3, seed=seed,
        vx=0.45 if batch < 6 else 0.50, levels=levels, seconds=14.0, goal_distance=2.5,
    )


def teacher_checkpoint(terrain):
    key = "stairs_up" if terrain in {"flat", "stairs_up_r36"} else terrain
    if terrain.startswith("low_platforms"):
        key = "low_platforms"
    return dp.TEACHER_REF.parent / f"{key}.pt"


def schedule_for(args, dt):
    flat = args.terrain == "flat"
    duration = args.seconds or (10.5 if flat else (15.0 if
        args.terrain.startswith("low_platforms") or args.terrain == "stepping_stones_columns" else 14.0))
    steps = round(duration / dt)
    n = args.num_envs
    if flat:
        return dp.build_flat_schedule(n, steps, dt, args.seed)
    if args.terrain == "stairs_up_r36":
        commands = np.zeros((steps, n, 5), dtype=np.float32)
        commands[:20, :, 3] = 1.0
        commands[20:, :, 0] = args.vx
        return commands
    return dp.build_obstacle_schedule(n, steps, dt, [args.vx], args.seed, stand_lead_s=0.6)


class NoPointMap:
    def __init__(self, *args, **kwargs):
        pass

    def record_pose(self, *args):
        pass

    def update(self, *args):
        pass


class Recorder:
    def __init__(self, env, n, save_contact):
        self.sim = env.simulator
        self.steps = []
        self.touchdown_data = []
        self.live = np.ones(n, dtype=bool)
        self.n = n
        self.previous_contact = None
        self.foot_indices = [self.sim.body_names.index(side + "_ankle_roll_link") for side in ("left", "right")]
        fk = URDFFK(dp.URDF_PATH, self.sim.dof_names)
        self.offsets = np.stack([fk.sole_offsets[s] for s in ("left", "right")])
        self.contacts = Contacts(self.sim, fk) if save_contact else None

    def kinematics(self):
        sim = self.sim
        root = dp.npcopy(sim.robot_root_states)[:, :7]
        quat = dp.npcopy(sim._rigid_body_rot[:, self.foot_indices])
        feet = dp.npcopy(sim._rigid_body_pos[:, self.foot_indices])
        soles = feet + dp.rotate(dp.quaternion_matrix(quat), self.offsets[None])
        return root, dp.npcopy(sim.dof_pos), dp.npcopy(sim.dof_vel), soles

    def contact_frame(self, frame, soles=None, target=None, reference_valid=None, alive=None):
        force4, _, _ = self.contacts.read()
        force = force4.reshape(self.n, 2, 2).sum(axis=-1)
        if self.previous_contact is None:
            self.previous_contact = force > 10.0
            return
        active = force > np.where(self.previous_contact, 6.0, 10.0)
        valid = alive[:, None] & reference_valid[:, None]
        touchdown = active & ~self.previous_contact & valid
        self.previous_contact = active
        err = 100.0 * np.linalg.norm(soles[..., :2] - target[..., :2], axis=-1)
        self.touchdown_data.append(
            (frame, np.where(touchdown, err, np.nan), active, touchdown, valid[:, 0].copy(),
             force, soles, target),
        )

    def finish_contact(self, out):
        fields = dict(zip(("frame", "foot_err_xy_cm", "contact", "touchdown", "valid",
                           "contact_force_n", "foot_actual_world_m", "foot_ref_world_m"),
                          (np.asarray(v) for v in zip(*self.touchdown_data))))
        npz_write(out / "foot_touchdown.npz", **fields)
        frame, lane, foot = np.nonzero(fields["touchdown"])
        flat = fields["foot_err_xy_cm"][frame, lane, foot]
        if not np.isfinite(flat).all():
            raise FloatingPointError("Nonfinite touchdown error")
        json_write(out / "foot_touchdown.json", {
            "dt_s": 0.02, "contact_on_threshold_n": 10.0, "contact_off_threshold_n": 6.0,
            "coordinate_convention": "world XY, oracle trajectory aligned by the native evaluation reset",
            "event_count": len(flat),
            "events": [
                dict(frame=int(fields["frame"][f]), episode=int(e), foot=("left", "right")[j],
                     foot_err_xy_cm=float(x))
                for f, e, j, x in zip(frame, lane, foot, flat)
            ],
        })


class Controller:
    def __init__(self, args):
        self.args = args
        self.mode = args.mode
        self.tick = 0
        self.ready = True
        self.raw_controls = []
        self.control_states = []

    def bind(self, env, config):
        self.env = env
        self.sim = env.simulator
        n = self.args.num_envs
        self.recorder = Recorder(env, n, self.mode == "b0" and self.args.terrain in TRACK_DIAGNOSTICS)
        self.q_error = np.zeros(n, dtype=np.float64)
        self.q_frames = np.zeros(n, dtype=np.int64)
        self.config = config
        if self.args.diagnostic_foot_correction:
            self.foot_correction = FootTargetCorrection(URDFFK(dp.URDF_PATH, self.sim.dof_names), "cuda:0")
        if self.mode == "oracle":
            self.schedule = schedule_for(self.args, env.dt)
            if self.args.oracle_flat_source:
                import h5py

                lane, episode_id = self.args.oracle_flat_source
                ep = indexed_episodes()[episode_id]
                with h5py.File(ep["h5_path"], "r") as handle:
                    if ep["terrain"] != "flat" or not handle.attrs.get("success") or (
                            "student_executed" in handle and handle["student_executed"][:].any()):
                        raise ValueError("Use a successful full flat expert motion")
                    observed = handle["command"][:]
                    if observed.shape != self.schedule[:, int(lane)].shape:
                        raise ValueError("Motion must span the fixed evaluation horizon")
                    self.schedule[:, int(lane)] = observed
        else:
            if self.mode == "replay_control":
                with np.load(self.args.oracle / "control_trace.npz", allow_pickle=False) as file:
                    self.replay = torch.from_numpy(file["raw_controller_action"])
            source = self.args.oracle / "reference.npz"
            with np.load(source, allow_pickle=False) as file:
                self.ref_np = {key: file[key] for key in file.files}
            self.ref_q = torch.as_tensor(self.ref_np["joint_pos"], device="cuda:0")
            self.ref_dq = torch.as_tensor(self.ref_np["joint_vel"], device="cuda:0")
            self.ref_feet = torch.as_tensor(self.ref_np["foot_sole_local"], device="cuda:0")
            self.ref_root = torch.as_tensor(self.ref_np["root_pose"], device="cuda:0")
            self.ref_end = torch.as_tensor(self.ref_np["alive"].sum(axis=0) - 1, device="cuda:0")
            self.lanes = torch.arange(n, device="cuda:0")[:, None]
            self.lookahead = torch.as_tensor(LOOKAHEAD, device="cuda:0")[None]

        original = env._compute_reward

        def compute_reward(this):
            original()
            if self.tick > 0:
                self.after_step()

        env._compute_reward = MethodType(compute_reward, env)

    def install_teacher(self, config):
        ckpt = torch.load(self.args.expert_checkpoint, map_location="cpu", weights_only=True)
        actor_cfg = ExperimentConfig(**ckpt["experiment_config"]).algo.config.module_dict
        dims = self.env.observation_manager.get_obs_dims()
        histories = {k: group.history_length for k, group in config.observation.groups.items()}
        self.teacher_parts = []
        for part, dofs in (("lower_body", 15), ("upper_body", 14)):
            module = getattr(actor_cfg, "actor_" + part)
            actor = setup_ppo_actor_module(dims, module, dofs, 0.8 if dofs == 15 else 0.6, "cpu", histories)
            actor.load_state_dict(ckpt["actor_model_state_dict"][part], strict=True)
            self.teacher_parts.append((actor.eval(), module.input_dim))
        self.upper = torch.as_tensor(json.loads(dp.REF_POSE_JSON.read_text())["pose_rad"], dtype=torch.float32)
        orig = self.env._compute_observations

        def compute(this):
            if hasattr(this, "ref_upper_dof_pos"):
                this.ref_upper_dof_pos.copy_(self.upper)
            cmds = torch.as_tensor(self.schedule[min(self.tick, len(self.schedule) - 1)])
            native = this.command_manager.commands
            native.zero_()
            native[:, :3] = cmds[:, :3]
            native[:, 1] *= self.args.oracle_lateral_gain
            native[:, 4] = 1.0 - cmds[:, 3]
            return orig()

        self.env._compute_observations = MethodType(compute, self.env)
        if self.args.diagnostic_oracle_symmetry:
            from holosoma.agents.modules.augmentation_utils import SymmetryUtils

            self.teacher_symmetry = SymmetryUtils(self.env)

    def teacher_action(self):
        obs = self.env.obs_buf_dict
        symmetry = self.args.diagnostic_oracle_symmetry
        actions = []
        for actor, keys in self.teacher_parts:
            source = torch.cat([obs[key] for key in keys], dim=1)
            if symmetry:
                source = self.teacher_symmetry.mirror_xz_plane(source, self.env, keys)
            actions.append(actor.act_inference({"actor_obs": source}))
        action = torch.cat(actions, dim=1)
        if symmetry:
            action = self.teacher_symmetry.mirror_action_xz_plane(action)
        return action

    def step(self, state, done, bank, when, defaults, scales, command, upper_reference):
        if self.tick == 0:
            initial, q, dq, soles = self.recorder.kinematics()
            # FK in the evaluator is already valid from the manually set initial pose.
            if self.mode == "oracle":
                feet_local = state[:, 96:102].reshape(-1, 2, 3)
                initial_soles = initial[:, None, :3] + dp.rotate(
                    dp.quaternion_matrix(initial[:, 3:7])[:, None], feet_local)
                self.recorder.steps.append((initial, q, dq, initial_soles, self.recorder.live.copy()))
                with torch.random.fork_rng(devices=[]):
                    self.install_teacher(self.config)
                self.env._pre_compute_observations_callback()
                self.env._compute_observations()
            else:
                if not (np.allclose(initial, self.ref_np["root_pose"][0], atol=1e-5) and
                        np.allclose(q, self.ref_np["joint_pos"][0], atol=1e-6)):
                    max_root_delta = float(np.abs(initial - self.ref_np["root_pose"][0]).max())
                    max_joint_delta = float(np.abs(q - self.ref_np["joint_pos"][0]).max())
                    raise RuntimeError(f"Oracle and tracker resets differ: root {max_root_delta}, q {max_joint_delta}")
                if self.mode == "b0":
                    with torch.random.fork_rng(devices=[0]):
                        self.tracker = InferenceTracker(self.args.tracker, "cuda:0")
                if self.recorder.contacts is not None:
                    self.recorder.contact_frame(0)

        if self.mode == "oracle":
            action = self.teacher_action()
        elif self.mode == "replay_control":
            action = self.replay[min(self.tick, len(self.replay) - 1)].clone()
        else:
            view = torch.as_tensor(state[:, :96], device="cuda:0")
            requested = self.tick + self.lookahead
            idx = torch.minimum(requested, self.ref_end[:, None])
            q_ref = self.ref_q[idx, self.lanes]
            dq_ref = self.ref_dq[idx, self.lanes].masked_fill((requested > self.ref_end[:, None])[..., None], 0.0)
            feet_ref = self.ref_feet[idx, self.lanes]
            future_root = self.ref_root[idx, self.lanes]
            now = torch.as_tensor(dp.npcopy(self.sim.robot_root_states)[:, :7], device="cuda:0")
            if self.tracker.reference_frame == "current_pelvis":
                feet_ref, rot = local_reference_targets(now, future_root, feet_ref)
            else:
                orientation = future_root[..., 3:7]
                heading_inv = inverse_quat(yaw_quat(now[:, 3:7]))[:, None].expand_as(orientation)
                rot = quat_mul(heading_inv, orientation, w_last=True)
            obs = features(view[:, :29], view[:, 29:58], view[:, 58:61], view[:, 64:67],
                           view[:, 67:96], q_ref, dq_ref, feet_ref, rot)
            target = self.tracker(obs, q_ref, dq_ref)
            if self.args.diagnostic_pitch_feedback is not None:
                target += pitch_feedback(view[:, 64:67], rot, *self.args.diagnostic_pitch_feedback)
            if self.args.diagnostic_foot_correction:
                if self.tracker.reference_frame != "current_pelvis":
                    raise ValueError("Foot correction requires current-pelvis targets")
                target += self.foot_correction(q_ref[:, 0], feet_ref[:, 0], rot[:, 0], self.args.diagnostic_foot_correction)
            action = torch.from_numpy(np.asarray((target.cpu().numpy() - defaults) / scales, dtype=np.float32))
        if self.args.trace_pd:
            self.raw_controls.append(dp.npcopy(action))
        self.tick += 1
        return action

    def after_step(self):
        root, q, dq, soles = self.recorder.kinematics()
        alive_before = self.recorder.live.copy()
        self.recorder.live &= ~dp.npcopy(self.env.reset_buf).astype(bool)
        if self.args.trace_pd:
            term, = self.env.action_manager._term_instances.values()
            self.control_states.append((root, q, dq, dp.npcopy(term.paper_desired),
                                        dp.npcopy(term._paper_harness["sent"]), self.recorder.live.copy()))
        if self.mode == "oracle":
            self.recorder.steps.append((root, q, dq, soles, self.recorder.live.copy()))
            return
        ix = min(self.tick, len(self.ref_np["joint_pos"]) - 1)
        valid = self.ref_np["alive"][ix] & (self.tick == ix)
        keep = alive_before & valid
        self.q_error[keep] += np.abs(q[keep] - self.ref_np["joint_pos"][ix, keep]).mean(axis=-1)
        self.q_frames[keep] += 1
        if self.recorder.contacts is not None:
            self.recorder.contact_frame(self.tick, soles, self.ref_np["foot_sole_world"][ix], valid, alive_before)

    def finish(self, out):
        if self.args.trace_pd:
            names = ("root_pose", "joint_pos", "joint_vel", "issued_target", "applied_target", "alive")
            states = {k: np.asarray(v) for k, v in zip(names, zip(*self.control_states))}
            npz_write(out / "control_trace.npz", raw_controller_action=np.asarray(self.raw_controls), **states)
        if self.mode == "oracle":
            root, q, dq, sole, alive = (np.asarray(v) for v in zip(*self.recorder.steps))
            matrix = dp.quaternion_matrix(root[..., 3:7])
            feet_local = dp.rotate(matrix[..., None, :, :].swapaxes(-1, -2), sole - root[..., None, :3])
            npz_write(out / "reference.npz", root_pose=root.astype(np.float32),
                      joint_pos=q.astype(np.float32), joint_vel=dq.astype(np.float32),
                      foot_sole_local=feet_local.astype(np.float32), foot_sole_world=sole.astype(np.float32),
                      alive=alive)
            return {}
        if self.recorder.contacts is not None:
            self.recorder.finish_contact(out)
        return dict(
            joint_mae_rad=float(self.q_error.sum() / self.q_frames.sum()) if self.q_frames.sum() else None,
            joint_mae_valid_frames=int(self.q_frames.sum()),
            joint_mae_by_episode_rad=[float(x / n) if n else None for x, n in zip(self.q_error, self.q_frames)],
        )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mode", required=True, choices=("oracle", "b0", "replay_control"))
    parser.add_argument("--terrain", choices=tuple(t for group in TERRAIN_GROUPS for t in group) + ("stairs_up_r36",), required=True)
    parser.add_argument("--delay", type=int, choices=(4, 6, 8), required=True)
    parser.add_argument("--batch", type=int)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--tracker", type=Path)
    parser.add_argument("--oracle", type=Path)
    parser.add_argument("--trace-pd", action="store_true")
    parser.add_argument("--oracle-lateral-gain", type=float, default=1.0)
    parser.add_argument("--oracle-flat-source", nargs=2, metavar=("LANE", "H5_EPISODE_ID"))
    parser.add_argument("--diagnostic-foot-correction", type=float, default=0.0)
    parser.add_argument("--diagnostic-oracle-symmetry", action="store_true")
    parser.add_argument("--oracle-expert", choices=(
        "stairs_up", "stairs_down", "slopes", "stepping_stones_columns", "gap", "low_platforms", "low_platforms_v3",
    ))
    parser.add_argument("--diagnostic-pitch-feedback", type=float, nargs=2, metavar=("KP", "KD"))
    args = parser.parse_args()
    out = args.output.resolve()
    if EVAL_ROOT not in out.parents:
        parser.error("--output must be inside evals/group_b")
    if args.mode != "oracle" and not args.oracle:
        parser.error("Use --oracle for the matched reference run")
    if args.mode == "b0" and not args.tracker:
        parser.error("B0 requires a tracker checkpoint")
    if (args.diagnostic_pitch_feedback or args.diagnostic_foot_correction) and args.mode != "b0":
        parser.error("Controller diagnostics require a B0 tracker")
    if args.diagnostic_foot_correction < 0:
        parser.error("Invalid foot-correction gain")
    if (args.oracle_expert or args.oracle_lateral_gain != 1.0) and args.mode != "oracle":
        parser.error("An expert override applies only to reference generation")
    if args.oracle_lateral_gain <= 0 or (args.oracle_lateral_gain != 1.0 and args.terrain != "flat"):
        parser.error("Lateral gain calibration applies to the flat expert")
    if args.oracle_flat_source and (args.mode != "oracle" or args.terrain != "flat"
                                    or not 0 <= int(args.oracle_flat_source[0]) < N_ENVS):
        parser.error("A source command requires a valid lane of a flat oracle run")
    if args.diagnostic_oracle_symmetry and (args.mode != "oracle" or args.terrain != "flat"):
        parser.error("Oracle symmetry is available only for a flat reference diagnostic")
    if args.mode == "oracle":
        args.expert_checkpoint = (dp.TEACHER_REF.parent / f"{args.oracle_expert}.pt"
                                  if args.oracle_expert else teacher_checkpoint(args.terrain))
    if (args.terrain == "stairs_up_r36") != (args.batch is not None):
        parser.error("Suite R-36 needs a batch ID")
    actual_hash = file_sha(dp.__file__)
    if actual_hash != BASELINE_SHA:
        raise RuntimeError(f"Evaluator revision has changed: {actual_hash}")
    if args.tracker and MODEL_ROOT not in args.tracker.resolve().parents:
        parser.error("Use a Group B tracker checkpoint")
    if args.oracle and EVAL_ROOT not in args.oracle.resolve().parents:
        parser.error("Use a Group B oracle evaluation path")
    tag, protocol = eval_case(args.terrain, args.delay, args.batch)
    out.mkdir(parents=True, exist_ok=True)
    ns = argparse.Namespace(
        **protocol, output=out, static=1.2, dynamic=1.0, cfg_mode="off",
        cfg_scale=1.0, no_fuse=False, noisy_depth=False, legacy_sent_last_target=False, checkpoint=None,
    )
    vars(args).update(protocol)
    if args.mode != "oracle":
        source = json.loads((args.oracle / "protocol.json").read_text())
        if source["mode"] != "oracle" or source["protocol"] != protocol or source["evaluator_sha256"] != actual_hash or source.get("controller_initialization") != "after_native_reset":
            raise ValueError("Oracle reference does not match the evaluation case")
    ctrl = Controller(args)
    original_setup = sim_utils.setup_simulation_environment

    def setup(config, device):
        config = replace(config, logger=replace(config.logger, base_dir=str(out)))
        env, device, sim_app = original_setup(config, device)
        ctrl.bind(env, config)
        return env, device, sim_app

    with patch.object(sim_utils, "setup_simulation_environment", setup), patch.object(dp, "PointMapStudentAdapter", return_value=ctrl), patch.object(dp, "OnlineSparsePointMaps", NoPointMap):
        result = dp.eval_worker(ns)
    result.update(ctrl.finish(out))
    json_write(out / "result.json", result)
    provenance = dict(case=tag, mode=args.mode, protocol=protocol, evaluator_sha256=actual_hash,
                      last_target="controller target before the transport delay",
                      controller_initialization="after_native_reset")
    if args.diagnostic_pitch_feedback is not None:
        provenance["diagnostic_pitch_feedback"] = args.diagnostic_pitch_feedback
    if args.diagnostic_foot_correction:
        provenance["diagnostic_foot_correction"] = args.diagnostic_foot_correction
    if args.mode == "oracle":
        provenance["oracle_lateral_gain"] = args.oracle_lateral_gain
        if args.diagnostic_oracle_symmetry:
            provenance["diagnostic_oracle_symmetry"] = "sagittal reflection of native expert inputs and outputs"
        if args.oracle_flat_source:
            provenance["oracle_flat_source_command"] = args.oracle_flat_source
        provenance["teacher_checkpoint_sha256"] = file_sha(args.expert_checkpoint)
        provenance["teacher_checkpoint"] = str(args.expert_checkpoint)
    else:
        if args.tracker:
            provenance["tracker_checkpoint_sha256"] = file_sha(args.tracker)
        provenance["oracle_pass_rate"] = json.loads((args.oracle / "result.json").read_text())["pass_rate"]
        provenance["oracle_reference_sha256"] = file_sha(args.oracle / "reference.npz")
        provenance["oracle_lateral_gain"] = source.get("oracle_lateral_gain", 1.0)
        if "diagnostic_oracle_symmetry" in source:
            provenance["diagnostic_oracle_symmetry"] = source["diagnostic_oracle_symmetry"]
    json_write(out / "protocol.json", provenance)
    print(json.dumps({k: v for k, v in result.items() if k != "rows"}), flush=True)


if __name__ == "__main__":
    main()
