"""Shared tracking inputs and action conversion for PPO and the 50 Hz evaluator."""
from __future__ import annotations

from dataclasses import replace

import torch

from holosoma.utils.rotations import quat_apply, quat_mul, quat_rotate_inverse

DOF = 29
LOOKAHEAD = (1, 5)
OBS_DIM = 3 * DOF + 6 + len(LOOKAHEAD) * (2 * DOF + 6 + 6)
RESIDUAL_RAD = 0.40
REF_VELOCITY_LEAD_S = 0.020


def yaw_quat(quat):
    x, y, z, w = quat.unbind(-1)
    half_yaw = 0.5 * torch.atan2(2 * (w * z + x * y), 1 - 2 * (y.square() + z.square()))
    zeros = torch.zeros_like(half_yaw)
    return torch.stack((zeros, zeros, half_yaw.sin(), half_yaw.cos()), dim=-1)


def inverse_quat(quat):
    return torch.cat((-quat[..., :3], quat[..., 3:]), dim=-1)


def rotation_6d(quat):
    ex = torch.zeros_like(quat[..., :3])
    ey = torch.zeros_like(ex)
    ex[..., 0] = 1
    ey[..., 1] = 1
    return torch.cat((quat_apply(quat, ex, w_last=True), quat_apply(quat, ey, w_last=True)), dim=-1)


def local_reference_targets(current_root, future_root, future_soles):
    """Express future world foot goals and orientation relative to the pelvis at the observation time."""
    current_inverse = inverse_quat(current_root[:, 3:7])
    invert = current_inverse[:, None].expand_as(future_root[..., 3:7])
    orientation = quat_mul(invert, future_root[..., 3:7], w_last=True)
    future_origin = quat_apply(
        invert, future_root[..., :3] - current_root[:, None, :3], w_last=True)
    sole_rotation = orientation[:, :, None].expand(-1, -1, 2, -1)
    soles = future_origin[:, :, None] + quat_apply(sole_rotation, future_soles, w_last=True)
    return soles, orientation


def features(q, dq, gravity, omega, last_target, q_ref, dq_ref, sole_ref, orientation_ref):
    # Sample goals at +1 and +5 control frames, with the left foot first.
    goals = torch.cat((q_ref - q[:, None], 0.10 * dq_ref,
                       sole_ref.flatten(-2), rotation_6d(orientation_ref)), dim=-1)
    return torch.cat((q, 0.10 * dq, gravity, 0.25 * omega, last_target, goals.flatten(1)), dim=-1)


def proprioception(root):
    quat = root[:, 3:7]
    gravity = torch.zeros_like(root[:, :3])
    gravity[:, 2] = -1
    return quat_rotate_inverse(quat, gravity, w_last=True), quat_rotate_inverse(
        quat, root[:, 10:13], w_last=True)


def desired_target(q_ref, dq_ref, policy_action, residual_limit_rad=RESIDUAL_RAD):
    feed_forward = q_ref + (REF_VELOCITY_LEAD_S * dq_ref).clamp(-0.14, 0.14)
    residual = residual_limit_rad * (policy_action * (RESIDUAL_RAD / residual_limit_rad)).tanh()
    return feed_forward + residual


def pitch_feedback(omega, orientation_ref, kp, kd):
    """Convert pitch and pitch-rate tracking error to a bounded leg correction."""
    near, far = orientation_ref.unbind(1)
    delta = quat_mul(far, inverse_quat(near), w_last=True)
    near_pitch = 2.0 * torch.atan2(near[:, 1] * near[:, 3].sign(), near[:, 3].abs())
    ref_rate = 2.0 * torch.atan2(delta[:, 1] * delta[:, 3].sign(), delta[:, 3].abs()) / 0.08
    feedback = (-kp * near_pitch + kd * (omega[:, 1] - ref_rate)).clamp(-0.28, 0.28)
    offsets = torch.zeros(len(omega), DOF, device=omega.device, dtype=omega.dtype)
    offsets[:, [4, 10]] = feedback[:, None]
    offsets[:, [0, 6]] = 0.20 * feedback[:, None]
    return offsets


def tracker_ppo_config(iterations, save_interval):
    from holosoma.config_values.algo import ppo

    # Separate whole-body actor and critic. The actor sees only the tracking contract.
    return replace(
        ppo.config, num_learning_iterations=iterations, save_interval=save_interval,
        num_learning_epochs=4, num_mini_batches=8, num_steps_per_env=24,
        empirical_normalization=True, init_noise_std=0.22, use_symmetry=False,
        init_at_random_ep_len=False, entropy_coef=0.002,
        actor_learning_rate=3e-4, critic_learning_rate=3e-4,
        max_actor_learning_rate=8e-4, max_critic_learning_rate=8e-4,
        desired_kl=0.012,
    )


class InferenceTracker:
    def __init__(self, path, device):
        from holosoma.agents.modules.module_utils import setup_ppo_actor_module
        from holosoma.agents.ppo.ppo import EmpiricalNormalization

        checkpoint = torch.load(path, map_location=device, weights_only=True)
        self.reference_frame = checkpoint["infos"].get("reference_frame", "future_pelvis")
        self.residual_limit_rad = checkpoint["infos"].get("residual_limit_rad", RESIDUAL_RAD)
        if self.reference_frame not in {"future_pelvis", "current_pelvis"}:
            raise ValueError("Unknown tracker reference frame")
        if checkpoint["infos"]["group_b_tracker_observation_dim"] != OBS_DIM:
            raise ValueError("Tracker observation contract mismatch")
        config = tracker_ppo_config(1, 1)
        self.actor = setup_ppo_actor_module(
            {"actor_obs": OBS_DIM}, config.module_dict.actor, DOF,
            config.init_noise_std, device, {"actor_obs": 1},
        ).eval()
        self.actor.load_state_dict(checkpoint["actor_model_state_dict"], strict=True)
        self.normalizer = EmpiricalNormalization(shape=OBS_DIM, device=device).eval()
        self.normalizer.load_state_dict(checkpoint["actor_obs_normalizer_state_dict"], strict=True)
        self.device = device

    def __call__(self, obs, q_ref, dq_ref):
        action = self.actor.act_inference({"actor_obs": self.normalizer(obs, update=False)})
        return desired_target(q_ref[:, 0], dq_ref[:, 0], action, self.residual_limit_rad)
