"""Fit the blind whole-body tracker using IsaacGym/Holosoma PPO."""
from __future__ import annotations

import argparse
import json
import os
from dataclasses import replace
from pathlib import Path

from runtime import require_runtime

require_runtime()

from eval_multiskill_dp import (
    ARM_CLAMP_RAD, RATE_LIMIT_RAD, REF_POSE_JSON, REPO, STAND_JSON, TEACHER_REF, URDF_PATH, core,
)
import numpy as np
import torch

from holosoma.agents.ppo.ppo import PPO, EmpiricalNormalization
from holosoma.config_values.algo import ppo
from holosoma.config_types.command import CommandManagerCfg
from holosoma.config_types.observation import ObservationManagerCfg, ObsGroupCfg, ObsTermCfg
from holosoma.config_types.randomization import RandomizationManagerCfg
from holosoma.config_types.reward import RewardManagerCfg, RewardTermCfg
from holosoma.config_types.termination import TerminationManagerCfg, TerminationTermCfg
from holosoma.config_types.terrain import MeshType
from holosoma.envs.locomotion.locomotion_manager import LeggedRobotLocomotionManager
from holosoma.utils.rotations import quat_apply, quat_mul
from holosoma.utils.sim_utils import setup_simulation_environment, setup_simulator_imports
from recording_math import URDFFK
from rpl_training.config_values.randomization import g1_29dof_falcon_hm_randomization

from motion_library import DQ, MAX_LOOK, MIN_WINDOW, PROJECT, Q, SOLE, MotionLibrary, TERRAINS
from terrain_replay import TerrainReplay
from tracker import (
    DOF, LOOKAHEAD, OBS_DIM, RESIDUAL_RAD, desired_target, features, inverse_quat,
    local_reference_targets, proprioception, tracker_ppo_config, yaw_quat,
)


class TrackerEnv(LeggedRobotLocomotionManager):
    def _spawn_grid(self, ids):
        width = int(np.ceil(np.sqrt(self.num_envs)))
        xy = torch.stack((-16.0 * (ids % width), 16.0 * (ids // width)), dim=1)
        return torch.cat((xy, torch.zeros_like(xy[:, :1])), dim=1)

    def _get_env_origins(self):
        # Place the robot actors on separate squares before IsaacGym cooks
        # the broadphase. The one-tile metadata terrain would overlap all actors.
        ids = torch.arange(self.num_envs, device=self.device)
        return self._spawn_grid(ids) + torch.tensor([-40.0, -40.0, 0.0], device=self.device)

    def attach_library(self, library, terrain, settings):
        self.library = library
        self.max_tracking_steps = settings.tracking_steps
        self.reference_frame = settings.reference_frame
        self.cold_start_fraction = settings.cold_start_fraction
        self.expert_anchor_weight = settings.expert_anchor_weight
        self.stance_reward = settings.stance_reward
        self.stair_start_fraction = settings.stair_start_fraction
        self.residual_limit_rad = settings.residual_limit_rad
        if tuple(self.simulator.dof_names) != library.dof_names:
            raise ValueError("Simulation DOF order differs from H5")
        self.rows = torch.arange(self.num_envs, device=self.device)
        self.lookahead = torch.as_tensor(LOOKAHEAD, device=self.device)
        self.offsets = torch.as_tensor(terrain.offset, device=self.device)
        self.is_flat = torch.as_tensor([ep["terrain"] == "flat" for ep in library.episodes], device=self.device)
        self.world_offset = torch.zeros((self.num_envs, 3), device=self.device)
        matched = np.isin(library.windows[:, 2], terrain.active_eps)
        windows = library.windows[matched]
        self.windows = torch.as_tensor(windows, device=self.device)
        self.stair_starts = None
        if self.stair_start_fraction:
            selected = library.staircase_frames[matched[library.staircase_frames[:, 1]]].copy()
            if not selected.size:
                raise ValueError("Stair-focused resets require valid ascent frames on replayed collision patches")
            selected[:, 1] = np.cumsum(matched)[selected[:, 1]] - 1
            self.stair_starts = torch.as_tensor(selected, device=self.device)
            levels = np.asarray([library.episodes[ep]["level"] for ep in windows[selected[:, 1], 2]], dtype=int)
            level_count = np.bincount(levels)
            level_mass = np.where(np.arange(len(level_count)) >= 7, settings.hard_stair_weight, 1.0)
            self.stair_weights = torch.as_tensor((level_mass / np.maximum(level_count, 1))[levels],
                                                 dtype=torch.float32, device=self.device)
            print(f"Stair approach RSI candidates by level: {level_count.tolist()}", flush=True)
        per_window = np.asarray([TERRAINS.index(library.episodes[j]["terrain"]) for j in windows[:, 2]])
        counts = np.bincount(per_window, minlength=len(TERRAINS))
        if (counts == 0).any():
            raise ValueError(f"Missing tracking windows by terrain: {dict(zip(TERRAINS, counts))}")
        mass = np.array([0.24, 0.24, 0.10, 0.08, 0.14, 0.06, 0.06, 0.08])
        if self.stair_start_fraction:
            mass = np.array([0.24, 0.38, 0.08, 0.06, 0.10, 0.04, 0.04, 0.06])
        window_mass = (mass / counts)[per_window]
        self.weight = torch.as_tensor(window_mass, dtype=torch.float32, device=self.device)
        self.frame = torch.zeros_like(self.rows)
        self.end = torch.ones_like(self.rows) * MAX_LOOK
        self.cold = torch.zeros_like(self.rows, dtype=torch.bool)
        self.cold_weight = None
        if self.cold_start_fraction > 0.0:
            onset = np.asarray([
                library.episodes[ep]["source"] == "phase2_raw" and low == library.episodes[ep]["first_frame"]
                for low, _, ep in windows
            ])
            if not onset.any():
                raise ValueError("No full expert clips available for cold-start training")
            self.cold_weight = self.weight * torch.as_tensor(onset, device=self.device)
            if settings.hard_stair_weight != 2.0:
                hard = np.asarray([
                    library.episodes[ep]["terrain"] == "stairs_up" and library.episodes[ep]["level"] >= 7
                    for _, _, ep in windows
                ])
                stairs = per_window == TERRAINS.index("stairs_up")
                level_weights = np.where(hard, settings.hard_stair_weight, 1.0)
                stair_onset = onset & stairs
                old_mass = window_mass[stair_onset].sum()
                new_mass = (window_mass[stair_onset] * level_weights[stair_onset]).sum()
                if new_mass:
                    level_weights[stairs] *= old_mass / new_mass
                self.cold_weight *= torch.as_tensor(level_weights, dtype=torch.float32, device=self.device)
        self.delay_ticks = torch.full_like(self.rows, 10)
        self.delays = torch.as_tensor([10, 13, 15], device=self.device)
        self.line = torch.zeros((16, self.num_envs, DOF), device=self.device)
        self.ring_index = 0
        self.delay_history_age = torch.arange(1, len(self.line) + 1, device=self.device)
        self.sent = torch.zeros((self.num_envs, DOF), device=self.device)
        self.target = self.sent.clone()
        self.last_target = self.sent.clone()

        term, = self.action_manager._term_instances.values()
        self.position_term = term
        assert self.dof_names[4] == "left_ankle_pitch_joint" and self.dof_names[10] == "right_ankle_pitch_joint"
        term.p_gains[[4, 10]] = 45.0
        self.lower = self.simulator.hard_dof_pos_limits[:, 0].clone() + 0.025
        self.upper = self.simulator.hard_dof_pos_limits[:, 1].clone() - 0.025
        arm = torch.as_tensor(json.loads(REF_POSE_JSON.read_text())["pose_rad"], device=self.device)
        self.lower[15:] = torch.maximum(self.lower[15:], arm - ARM_CLAMP_RAD)
        self.upper[15:] = torch.minimum(self.upper[15:], arm + ARM_CLAMP_RAD)
        self.stand = torch.as_tensor(json.loads(STAND_JSON.read_text())["stand_q"], device=self.device)
        self.stand[15:] = arm
        self.foot_indices = [self.simulator.body_names.index(side + "_ankle_roll_link") for side in ("left", "right")]
        fk = URDFFK(URDF_PATH, self.dof_names)
        self.sole_offsets = torch.as_tensor(np.stack([fk.sole_offsets[s] for s in ("left", "right")]),
                                            device=self.device, dtype=torch.float32)
        self.track_metrics = {}
        print("RSI valid windows by terrain:", dict(zip(TERRAINS, counts.tolist())), flush=True)

    def _pre_compute_observations_callback(self, env_ids=None):
        # No terrain or depth inputs. Read the refreshed simulator tensors directly.
        return

    def _reset_robot_states_callback(self, env_ids, target_states=None):
        if not len(env_ids):
            return
        chosen = torch.multinomial(self.weight, len(env_ids), replacement=True)
        cold = torch.rand(len(env_ids), device=self.device) < self.cold_start_fraction
        if self.cold_weight is not None:
            cold_window = torch.multinomial(self.cold_weight, len(env_ids), replacement=True)
            chosen = torch.where(cold, cold_window, chosen)
        self.cold[env_ids] = cold
        if self.stair_starts is not None:
            sample = torch.multinomial(self.stair_weights, len(env_ids), replacement=True)
            stairs_frame, stairs_window = self.stair_starts[sample].unbind(1)
            use_ascent = ~cold & (torch.rand(len(env_ids), device=self.device) < self.stair_start_fraction)
            chosen = torch.where(use_ascent, stairs_window, chosen)
        low, high, ep = self.windows[chosen].unbind(1)
        position = low + (torch.rand(len(env_ids), device=self.device) * (high - low - MIN_WINDOW - MAX_LOOK + 1)).long()
        # Keep randomized reference initialization alongside native-style cold starts.
        use_first = cold | (torch.rand(len(env_ids), device=self.device) < 0.20)
        starts = torch.where(use_first, low, position)
        if self.stair_starts is not None:
            starts = torch.where(use_ascent, stairs_frame, starts)
        self.frame[env_ids] = starts
        self.end[env_ids] = torch.minimum(high - 1, starts + self.max_tracking_steps + MAX_LOOK)
        root = self.library.root[starts]
        offset = self.offsets[ep] + self._spawn_grid(env_ids) * self.is_flat[ep, None]
        self.world_offset[env_ids] = offset
        root[:, :3] += offset
        kin = self.library.kin[starts].float()
        q = kin[:, Q].clamp(self.lower, self.upper)
        dq = kin[:, DQ]
        if self.cold_weight is not None:
            root[cold, 3:7] = root.new_tensor([0.0, 0.0, 0.0, 1.0])
            root[cold, 7:13] = 0.0
            q[cold] = self.stand
            dq[cold] = 0.0
        self.simulator.robot_root_states[env_ids] = root
        self.simulator.dof_pos[env_ids] = q
        self.simulator.dof_vel[env_ids] = dq
        delay = self.delays[torch.randint(3, (len(env_ids),), device=self.device)]
        self.delay_ticks[env_ids] = delay
        if self.expert_anchor_weight > 0.0:
            index = torch.maximum(starts[None] - (self.delay_history_age[:, None] - 1) // 10, low[None])
            history = self.library.teacher_targets[index, DOF:].float().clamp(self.lower, self.upper)
            history = torch.where(cold[None, :, None], q[None], history)
            rows = (self.ring_index - self.delay_history_age) % len(self.line)
            self.line[rows[:, None], env_ids[None]] = history
            issued = history[0]
            applied = history[delay - 1, torch.arange(len(env_ids), device=self.device)]
        else:
            self.line[:, env_ids] = q
            issued = applied = q
        self.sent[env_ids] = applied
        self.target[env_ids] = issued
        self.last_target[env_ids] = issued

    def ref_future(self):
        idx = torch.minimum(self.frame[:, None] + self.lookahead, self.end[:, None])
        return self.library.kin[idx].float(), self.library.root[idx, :7]

    def _pre_physics_step(self, actions):
        goal, _ = self.ref_future()
        absolute = desired_target(goal[:, 0, Q], goal[:, 0, DQ], actions, self.residual_limit_rad)
        if self.cold_weight is not None:
            alpha = (self.episode_length_buf.float() * (self.dt / 0.4)).clamp(0.0, 1.0)
            alpha = torch.where(self.cold, alpha, 1.0)
            absolute = self.stand + alpha[:, None] * (absolute - self.stand)
        self.last_target.copy_(self.target)
        self.target.copy_(absolute.clamp(self.lower, self.upper))
        term = self.position_term
        self.action_manager.process_actions((self.target - self.default_dof_pos) / term.action_scales)

    def _apply_force_in_physics_step(self):
        self.line[self.ring_index].copy_(self.target)
        delayed = self.line[(self.ring_index - self.delay_ticks) % len(self.line), self.rows]
        self.sent.add_((delayed - self.sent).clamp(-RATE_LIMIT_RAD, RATE_LIMIT_RAD))
        self.ring_index = (self.ring_index + 1) % len(self.line)
        self.position_term._actions_after_delay.copy_((self.sent - self.default_dof_pos) / self.position_term.action_scales)
        super()._apply_force_in_physics_step()

    def _update_counters_each_step(self):
        super()._update_counters_each_step()
        self.frame.add_(1)

    def _update_log_dict(self):
        if self.common_step_counter % 24 == 0 and self.track_metrics:
            self.log_dict.update({k: v.detach().cpu() for k, v in self.track_metrics.items()})


def actor_observation(env):
    sim = env.simulator
    root = sim.robot_root_states
    if not hasattr(env, "library"):
        return torch.zeros((env.num_envs, OBS_DIM), device=env.device)
    goal, future = env.ref_future()
    sole = goal[..., SOLE].reshape(env.num_envs, 2, 2, 3)
    if env.reference_frame == "current_pelvis":
        future[..., :3] += env.world_offset[:, None]
        sole, orientation = local_reference_targets(root, future, sole)
    else:
        rot_world = future[..., 3:7]
        heading_inv = inverse_quat(yaw_quat(root[:, 3:7]))[:, None].expand_as(rot_world)
        orientation = quat_mul(heading_inv, rot_world, w_last=True)
    gravity, omega = proprioception(root)
    return features(sim.dof_pos, sim.dof_vel, gravity, omega, env.target,
                    goal[..., Q], goal[..., DQ], sole, orientation)


def critic_observation(env):
    actor = actor_observation(env)
    if not hasattr(env, "library"):
        return torch.cat((actor, torch.zeros((env.num_envs, 7), device=env.device)), dim=1)
    root = env.simulator.robot_root_states
    error = env.library.root[env.frame, :3] + env.world_offset - root[:, :3]
    return torch.cat((actor, error, root[:, 7:10], (env.delay_ticks[:, None] - 10.0) / 5.0), dim=1)


def fallen(env):
    actual = env.simulator.robot_root_states[:, :7]
    desired = env.library.root[env.frame, :7]
    position_error = actual[:, :3] - desired[:, :3] - env.world_offset
    gravity, _ = proprioception(env.simulator.robot_root_states)
    return ((position_error[:, 2] < -0.27) | (position_error[:, :2].norm(dim=1) > 0.85)
            | (gravity[:, 2] > -0.52) | ~torch.isfinite(actual).all(dim=1))


def reference_end(env):
    return env.frame >= env.end - MAX_LOOK


def tracking_reward(env):
    sim = env.simulator
    kin = env.library.kin[env.frame].float()
    root = sim.robot_root_states
    ref_root = env.library.root[env.frame]
    offsets = env.world_offset
    desired_q = kin[:, Q]
    q_error = sim.dof_pos - desired_q
    dq_error = sim.dof_vel - kin[:, DQ]
    foot_quat = sim._rigid_body_rot[:, env.foot_indices]
    foot = sim._rigid_body_pos[:, env.foot_indices] + quat_apply(
        foot_quat, env.sole_offsets[None].expand(env.num_envs, -1, -1), w_last=True)
    ref_pos = ref_root[:, :3] + offsets
    ref_sole = quat_apply(ref_root[:, None, 3:7].expand(-1, 2, -1),
                          kin[:, SOLE].reshape(env.num_envs, 2, 3), w_last=True)
    e_foot = foot - ref_pos[:, None] - ref_sole
    e_local = (foot - root[:, None, :3]) - ref_sole
    e_pos = root[:, :3] - ref_pos
    dot = (root[:, 3:7] * ref_root[:, 3:7]).sum(dim=1).abs().clamp(0, 1)
    axis = (2.0 * dot.acos()).square()
    torque = env.position_term.torques / env.torque_limits.clamp_min(1)
    soft_min = sim.hard_dof_pos_limits[:, 0] + 0.06
    soft_max = sim.hard_dof_pos_limits[:, 1] - 0.06
    excess = (soft_min - sim.dof_pos).relu() + (sim.dof_pos - soft_max).relu()
    failure = (env.reset_buf.bool() & ~env.time_out_buf).float()
    env.track_metrics = {"q_mae_rad": q_error.abs().mean(), "foot_world_rmse_m": e_foot.square().sum(-1).mean().sqrt(),
                         "done_fraction": env.reset_buf.float().mean()}
    reward = (
        1.5 * torch.exp(-q_error.square().mean(1) / 0.010)
        + 0.45 * torch.exp(-dq_error.square().mean(1) / 4.0)
        + 0.85 * torch.exp(-e_foot.square().sum(-1).mean(1) / 0.0324)
        + 0.55 * torch.exp(-e_local.square().sum(-1).mean(1) / 0.0100)
        + 0.75 * torch.exp(-axis / 0.12)
        + 0.60 * torch.exp(-e_pos[:, 2].square() / 0.0256)
        + 0.40 * torch.exp(-e_pos[:, :2].square().sum(1) / 0.09)
        - 0.12 * ((env.target - env.last_target) / 0.15).square().mean(1)
        - 0.10 * torque.square().mean(1)
        - 1.0 * excess.square().sum(1)
        - 3.0 * failure
    )
    if env.cold_weight is not None:
        linear_error = (root[:, 7:10] - ref_root[:, 7:10]).square().sum(1)
        angular_error = (root[:, 10:13] - ref_root[:, 10:13]).square().sum(1)
        reward = (reward + 0.9 * torch.exp(-linear_error / 0.16)
                  + 0.8 * torch.exp(-angular_error / 1.5)
                  + 0.65 * torch.exp(-axis / 0.06) - 9.0 * failure)
    if env.expert_anchor_weight > 0.0:
        root_xy = e_pos[:, :2].square().sum(1)
        sole_xy = e_foot[..., :2].square().sum(-1).mean(1)
        reward = (reward + 1.2 * torch.exp(-root_xy / 0.04)
                  + 1.2 * torch.exp(-sole_xy / 0.0225)
                  - 0.9 * (root_xy + 0.001).sqrt().clamp_max(1.0)
                  - 0.6 * (sole_xy + 0.001).sqrt().clamp_max(1.0)
                  + 1.0 * torch.exp(-linear_error / 0.16)
                  + 0.6 * torch.exp(-axis / 0.04))
    if env.stance_reward:
        labels = env.library.contacts
        contact = labels[env.frame]
        prior = labels[env.frame - 1]
        following = labels[env.frame + 1]
        # Leave a one-frame band around recorded transitions and isolate each foot.
        stance = contact & prior & following
        swing = ~contact & ~prior & ~following
        support = sim.contact_forces[:, env.foot_indices, 2] > 10.0
        fixed_foot = torch.exp(-e_foot.square().sum(-1) / 0.0064)
        early_contact = (swing & support).float()
        missing_contact = (stance & ~support).float()
        below_ref = (-e_foot[..., 2] - 0.015).relu().clamp_max(0.20)
        reward += env.stance_reward * (
            (fixed_foot * stance).sum(1) + 0.30 * (fixed_foot * swing).sum(1)
            - 0.45 * early_contact.sum(1) - 0.45 * missing_contact.sum(1)
            - 3.0 * (swing * below_ref).sum(1)
        )
    return reward


class TrackerNormalization(EmpiricalNormalization):
    def update(self, x):
        super().update(x)
        # The distributed moment calculation can round a constant input's
        # variance below zero. Clamp before these statistics reach the actor.
        self._var.clamp_min_(0.0)
        self._std.copy_(self._var.sqrt())


class TrackerPPO(PPO):
    def _setup_models_and_optimizer(self):
        super()._setup_models_and_optimizer()
        self.actor_obs_normalizer = TrackerNormalization(OBS_DIM, self.device)
        self.critic_obs_normalizer = TrackerNormalization(OBS_DIM + 7, self.device)

    def learn(self):
        self.log_start = self.current_learning_iteration
        if self.env.expert_anchor_weight > 0.0:
            self.anchor = ExpertActions(self.env)
        return super().learn()

    def _post_epoch_logging(self, it, loss_dict):
        super()._post_epoch_logging(it - self.log_start, loss_dict)

    def _compute_ppo_loss(self, minibatch):
        loss = super()._compute_ppo_loss(minibatch)
        if self.env.expert_anchor_weight > 0.0:
            anchor = self.anchor.loss(self, 512, update_normalizer=False)
            loss["actor_loss"] = loss["actor_loss"] + self.env.expert_anchor_weight * anchor
            loss["expert_anchor_mae"] = self.anchor.last_mae
        return loss

    def save(self, path, infos=None):
        out = Path(self.log_dir) / "tracker_latest.pt"
        temporary = out.with_suffix(".partial")
        super().save(str(temporary), infos={
            "group_b_tracker_observation_dim": OBS_DIM,
            "reference_frame": self.env.reference_frame,
            "residual_limit_rad": self.env.residual_limit_rad,
        })
        temporary.replace(out)

    def export(self, onnx_file_path):
        # The evaluator uses the native actor and normalizer in the .pt checkpoint.
        return


def config(args):
    ckpt = torch.load(TEACHER_REF, map_location="cpu", weights_only=True)
    cfg = core.configure(ckpt, argparse.Namespace(
        repo=REPO, terrain="stairs_up", num_envs=args.num_envs, seed=args.seed,
        seconds=16.0, vx=0.5, friction_static=1.2, friction_dynamic=1.0,
    ))
    engine = replace(
        cfg.simulator.config.sim, fps=500, control_decimation=10,
        physx=replace(cfg.simulator.config.sim.physx, default_buffer_size_multiplier=2),
    )
    setup = g1_29dof_falcon_hm_randomization.setup_terms
    setup_names = ("setup_action_delay_buffers", "actuator_randomizer_state", "mass_randomizer",
                   "randomize_friction_startup", "randomize_base_com_startup", "setup_torque_rfi", "setup_dof_pos_bias")
    dr = {name: setup[name] for name in setup_names}

    def params(name, **kw):
        dr[name] = replace(dr[name], params={**dr[name].params, **kw})

    params("setup_action_delay_buffers", enabled=False, ctrl_delay_step_range=[0, 0])
    params("mass_randomizer", link_mass_range=[0.94, 1.06], added_mass_range=[-0.6, 1.0])
    params("randomize_friction_startup", friction_range=[0.85, 1.30])
    params("randomize_base_com_startup", enabled=True,
           base_com_range={"x": [-0.015, 0.015], "y": [-0.015, 0.015], "z": [-0.015, 0.015]})
    params("actuator_randomizer_state", kp_range=[0.92, 1.08], kd_range=[0.9, 1.1], enable_pd_gain=True)

    ppo_settings = tracker_ppo_config(args.iterations, args.save_interval)
    if args.bc_steps or args.cold_start_fraction:
        ppo_settings = replace(ppo_settings, init_noise_std=0.12,
                               actor_learning_rate=1.0e-4, max_actor_learning_rate=2.5e-4)
    return replace(
        cfg, env_class="train_tracker.TrackerEnv",
        training=replace(cfg.training, project="group_b", name="motion_tracker"),
        algo=replace(ppo, config=ppo_settings),
        robot=replace(cfg.robot, contact_pairs_multiplier=4),
        simulator=replace(cfg.simulator, config=replace(cfg.simulator.config, sim=engine)),
        terrain=replace(cfg.terrain, terrain_term=replace(
            cfg.terrain.terrain_term, mesh_type=MeshType.PLANE, num_rows=1, num_cols=1,
            terrain_config={}, curriculum=False, enable_height_scan=False, max_init_terrain_level=0,
        )),
        observation=ObservationManagerCfg(groups={
            "actor_obs": ObsGroupCfg(terms={"tracking": ObsTermCfg(func="train_tracker:actor_observation")}),
            "critic_obs": ObsGroupCfg(terms={"tracking": ObsTermCfg(func="train_tracker:critic_observation")}),
        }),
        reward=RewardManagerCfg(terms={"tracking": RewardTermCfg(func="train_tracker:tracking_reward", weight=10.0)}),
        termination=TerminationManagerCfg(terms={
            "fallen": TerminationTermCfg(func="train_tracker:fallen"),
            "reference_end": TerminationTermCfg(func="train_tracker:reference_end", is_timeout=True),
        }),
        randomization=RandomizationManagerCfg(
            setup_terms=dr,
            reset_terms={name: g1_29dof_falcon_hm_randomization.reset_terms[name]
                         for name in ("actuator_randomizer_state", "configure_torque_rfi")},
        ),
        command=CommandManagerCfg(),
        logger=replace(cfg.logger, base_dir=str(args.output)),
    )


class ExpertActions:
    def __init__(self, env):
        self.env = env
        library = env.library
        windows = library.windows
        self.windows = torch.as_tensor(windows, device=env.device)
        skill = np.asarray([TERRAINS.index(library.episodes[i]["terrain"]) for i in windows[:, 2]])
        n_frames = windows[:, 1] - windows[:, 0] - MAX_LOOK
        by_skill = np.bincount(skill, weights=n_frames, minlength=len(TERRAINS))
        mass = np.array([0.22, 0.22, 0.10, 0.08, 0.14, 0.06, 0.08, 0.10])
        self.weight = torch.as_tensor(n_frames * (mass / np.maximum(by_skill, 1.0))[skill],
                                      dtype=torch.float32, device=env.device)
        self.joint_weight = torch.ones(DOF, device=env.device)
        self.joint_weight[15:] = 0.45

    def loss(self, algorithm, batch_size, update_normalizer):
        env = self.env
        library = env.library
        with torch.no_grad():
            selection = torch.multinomial(self.weight, batch_size, replacement=True)
            low, high, _ = self.windows[selection].unbind(1)
            available = high - low - MAX_LOOK
            offset = (torch.rand(batch_size, device=env.device) * available).long()
            at_start = torch.rand(batch_size, device=env.device) < 0.15
            frame = low + torch.where(at_start, offset.clamp_max(19), offset)
            future_ids = frame[:, None] + env.lookahead
            current, future = library.kin[frame].float(), library.kin[future_ids].float()
            root, future_root = library.root[frame], library.root[future_ids, :7]
            labels = library.teacher_targets[frame].float()
            sole, rotation = local_reference_targets(root, future_root, future[..., SOLE].reshape(batch_size, 2, 2, 3))
            gravity, omega = proprioception(root)
            obs = features(current[:, Q], current[:, DQ], gravity, omega, labels[:, DOF:],
                           future[..., Q], future[..., DQ], sole, rotation)
            target = labels[:, :DOF].clamp(env.lower, env.upper)
            normalized = algorithm._normalize_actor_obs(obs, update=update_normalizer)
        action = algorithm.actor.act_inference({"actor_obs": normalized})
        pred = desired_target(future[:, 0, Q], future[:, 0, DQ], action, env.residual_limit_rad)
        self.last_mae = (pred.detach().clamp(env.lower, env.upper) - target).abs().mean()
        return (self.joint_weight * torch.nn.functional.smooth_l1_loss(
            pred, target, reduction="none", beta=0.08)).mean()


def initialize_from_expert(algorithm, env, steps, resume):
    """Calibrate the PPO residual with successful expert-controlled H5 windows."""
    anchor = ExpertActions(env)
    lr = 1.0e-4 if resume else 4.0e-4
    optimizer = torch.optim.AdamW(algorithm.actor.parameters(), lr=lr, weight_decay=1.0e-4)
    for iteration in range(steps):
        loss = anchor.loss(algorithm, 1024, update_normalizer=not resume)
        report = iteration == 0 or (iteration + 1) % 200 == 0 or iteration + 1 == steps
        if report and not torch.isfinite(loss).item():
            raise FloatingPointError(f"Nonfinite expert-init loss at step {iteration + 1}")
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        if algorithm.is_multi_gpu:
            algorithm._reduce_parameters()
        torch.nn.utils.clip_grad_norm_(algorithm.actor.parameters(), 1.0)
        optimizer.step()
        if algorithm.is_main_process and report:
            print(f"Expert initialization {iteration + 1}/{steps}, PD target MAE {anchor.last_mae.item():.5f} rad", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--num-envs", type=int, default=4096)
    parser.add_argument("--iterations", type=int, default=1000)
    parser.add_argument("--save-interval", type=int, default=100)
    parser.add_argument("--groups-per-skill", type=int, default=2)
    parser.add_argument("--geometry-shard", type=int, default=0)
    parser.add_argument("--tracking-steps", type=int, default=180)
    parser.add_argument("--seed", type=int, default=20261210)
    parser.add_argument("--resume", type=Path)
    parser.add_argument("--reference-frame", choices=("future_pelvis", "current_pelvis"), default="current_pelvis")
    parser.add_argument("--bc-steps", type=int, default=0)
    parser.add_argument("--cold-start-fraction", type=float, default=0.0)
    parser.add_argument("--expert-anchor-weight", type=float, default=0.0)
    parser.add_argument("--stance-reward", type=float, default=0.0)
    parser.add_argument("--stair-start-fraction", type=float, default=0.0)
    parser.add_argument("--hard-stair-weight", type=float, default=2.0,
                        help="Relative sampling weight for recorded stair levels 7 and above")
    parser.add_argument("--residual-limit-rad", type=float, default=RESIDUAL_RAD,
                        help="Maximum learned PD residual about the velocity-led reference")
    parser.add_argument("--smoke-episodes-per-skill", type=int)
    args = parser.parse_args()
    if not 0.0 <= args.cold_start_fraction < 1.0:
        parser.error("Cold-start fraction must leave room for random reference initialization")
    if args.expert_anchor_weight < 0.0 or (args.expert_anchor_weight and
            (not args.cold_start_fraction or args.reference_frame != "current_pelvis")):
        parser.error("Expert anchoring requires the cold-start curriculum and current-pelvis frame")
    if args.stance_reward < 0.0 or not 0.0 <= args.stair_start_fraction < 1.0:
        parser.error("Invalid stance reward or stair-start fraction")
    if not np.isfinite(args.hard_stair_weight) or args.hard_stair_weight < 1.0:
        parser.error("The hard staircase sampling weight must be finite and at least one")
    if not np.isfinite(args.residual_limit_rad) or args.residual_limit_rad <= 0.0:
        parser.error("The residual limit must be finite and positive")
    if args.bc_steps < 0 or (args.bc_steps and args.reference_frame != "current_pelvis"):
        parser.error("Expert calibration requires a current-pelvis tracker")
    args.output = args.output.resolve()
    if PROJECT / "baselines/group_b" not in args.output.parents:
        parser.error("--output must be inside baselines/group_b")
    args.output.mkdir(parents=True, exist_ok=True)
    from holosoma.train_agent import configure_multi_gpu

    world_size = int(os.environ.get("WORLD_SIZE", "1"))
    if world_size > 1 and (world_size != 2 or os.environ.get("GROUP_B_GPU_MODE") != "01"):
        parser.error("Two ranks require physical GPUs 0 and 1 through run.sh 01")
    if args.num_envs % world_size != 0:
        parser.error("--num-envs must divide evenly across workers")
    distributed = configure_multi_gpu()
    rank = 0 if distributed is None else distributed["global_rank"]
    device = "cuda:0" if distributed is None else f'cuda:{distributed["local_rank"]}'
    total_envs = args.num_envs
    args.num_envs //= world_size
    args.seed += rank
    args.geometry_shard = args.geometry_shard * world_size + rank
    print(f"Rank {rank}/{world_size} uses {args.num_envs} of {total_envs} environments on {device}", flush=True)
    cfg = config(args)
    setup_simulator_imports(cfg)
    library = MotionLibrary(
        device, args.smoke_episodes_per_skill,
        load_teacher_targets=bool(args.bc_steps or args.expert_anchor_weight),
        load_contacts=bool(args.stance_reward), stair_curriculum=bool(args.stair_start_fraction),
    )
    terrain = TerrainReplay(library, args.groups_per_skill, args.geometry_shard, args.num_envs)

    from holosoma.simulator.isaacgym.isaacgym import IsaacGym
    previous_setup = IsaacGym.setup_terrain
    IsaacGym.setup_terrain = lambda sim: terrain.add_meshes(sim)
    try:
        env, device, _ = setup_simulation_environment(cfg, device)
    finally:
        IsaacGym.setup_terrain = previous_setup
    if not (abs(float(env.dt) - 0.02) < 1e-7 and abs(float(env.sim_dt) - 0.002) < 1e-7):
        raise ValueError("Tracker requires the 50 Hz/500 Hz evaluator clock")
    env.attach_library(library, terrain, args)
    manifest = vars(args).copy()
    manifest.update(total_envs=total_envs, world_size=world_size, rank=rank,
                    loaded_episodes=len(library.episodes), physics_matched_episodes=len(terrain.active_eps),
                    geometry_groups=[str(g) for g, _ in terrain.chosen],
                    delay_ticks=[10, 13, 15], dt=0.02, physics_dt=0.002,
                    contact_pairs_multiplier=cfg.robot.contact_pairs_multiplier,
                    physx_buffer_multiplier=cfg.simulator.config.sim.physx.default_buffer_size_multiplier)
    manifest_name = "training_config.json" if rank == 0 else f"training_config_rank{rank}.json"
    (args.output / manifest_name).write_text(json.dumps(manifest, indent=2, default=str) + "\n")

    algorithm = TrackerPPO(env, cfg.algo.config, str(args.output), device, multi_gpu_cfg=distributed)
    algorithm.setup()
    algorithm.attach_checkpoint_metadata(cfg, None)
    if args.resume:
        restored = algorithm.load(str(args.resume))
        if restored.get("reference_frame", "future_pelvis") != args.reference_frame:
            raise ValueError("Cannot resume on a different tracking reference frame")
        algorithm.current_learning_iteration += 1
        if args.cold_start_fraction:
            algorithm.actor_learning_rate = cfg.algo.config.actor_learning_rate
            algorithm.critic_learning_rate = cfg.algo.config.critic_learning_rate
            for pg in algorithm.actor_optimizer.param_groups:
                pg["lr"] = algorithm.actor_learning_rate
            for pg in algorithm.critic_optimizer.param_groups:
                pg["lr"] = algorithm.critic_learning_rate
    try:
        if args.bc_steps:
            initialize_from_expert(algorithm, env, args.bc_steps, resume=bool(args.resume))
            if not args.expert_anchor_weight:
                library.teacher_targets = None
        algorithm.learn()
    finally:
        env.simulator.gym.destroy_sim(env.simulator.sim)
        if distributed is not None:
            torch.distributed.destroy_process_group()


if __name__ == "__main__":
    import sys

    sys.modules.setdefault("train_tracker", sys.modules[__name__])
    main()
