"""Velocity-command conditioning for the temporal G1 denoiser."""
import math

import torch
from torch import nn
from torch.nn import functional as F

from checkpoint_io import file_sha256
from policy import DIFFUSION_SCHEDULE, HORIZON, POLICY_FORMAT, TEMPORAL_ATTENTION, Diffusion, JointDenoiser


class CommandCFGDenoiser(JointDenoiser):
    def __init__(self, *, command_cfg=True, **config):
        super().__init__(**config)
        if command_cfg is not True or self.attention != TEMPORAL_ATTENTION:
            raise ValueError('Command CFG requires temporal attention and command_cfg=True')
        first = self.proprio[0]
        self.proprio[0] = nn.Linear(first.in_features + 1, first.out_features)
        self.proprio[0].weight.data[:, -1].zero_()
        self.null_command_embed = nn.Parameter(torch.zeros(first.out_features))
        self.model_config['command_cfg'] = True

    @classmethod
    def from_v6(cls, base):
        model = cls(**base.model_config).to(base.position.device)
        weights = base.state_dict()
        weights['proprio.0.weight'] = F.pad(weights['proprio.0.weight'], (0, 1))
        weights['null_command_embed'] = torch.zeros_like(model.null_command_embed)
        model.load_state_dict(weights, strict=True)
        return model

    def encode_history(self, obs):
        state = obs['state']
        valid = obs.get('command_valid')
        if valid is None:
            valid = torch.ones_like(state[..., :1], dtype=torch.bool)
        else:
            valid = valid.unsqueeze(-1).bool()
        command = torch.where(valid, obs['command'], torch.zeros_like(obs['command']))
        inputs = torch.cat((state, obs['base_velocity_valid'].to(state.dtype).unsqueeze(-1),
                            command, valid.to(state.dtype)), dim=-1)
        history = self.proprio(inputs)
        history = history + (~valid).to(history.dtype) * self.null_command_embed.to(history.dtype)
        if self.upper_reference is not None:
            history = history + self.upper_reference(obs['upper_reference'])
        return history

    def forward(self, obs, noisy_action, noisy_state, action_t, state_t, depth_condition=None):
        depth = self.encode_depth(obs) if depth_condition is None else depth_condition
        action = self.action_in(noisy_action) + self.time_mlp(self.time_table[action_t])
        state = self.state_in(noisy_state) + self.time_mlp(self.time_table[state_t])
        tokens = torch.stack((state, action), dim=2).flatten(1, 2)
        visual = depth + self.depth_age(obs['depth_age'].unsqueeze(-1))
        memory = torch.cat((self.encode_history(obs), visual), dim=1) + self.observation_position
        tokens = self.transformer(tokens + self.position, memory, tgt_mask=self.joint_attention_mask)
        tokens = self.output_norm(tokens).reshape(noisy_action.shape[0], HORIZON, 2, -1)
        return self.action_out(tokens[:, :, 1]), self.state_out(tokens[:, :, 0]), self.contact_out(tokens[:, :, 0])


def with_command_valid(obs, valid):
    """Attach an explicit per-timestep flag to a normalized observation."""
    return dict(obs, command_valid=torch.full_like(obs['base_velocity_valid'], valid, dtype=torch.bool))


def load_cmdcfg_policy(checkpoint_path, normalizer_path, device='cpu', manifest_path=None):
    checkpoint = torch.load(checkpoint_path, map_location='cpu', weights_only=True)
    if checkpoint.get('format') != POLICY_FORMAT or checkpoint.get('model_config', {}).get('command_cfg') is not True:
        raise ValueError('Expected a temporal command-CFG policy checkpoint')
    if checkpoint.get('normalizer_sha256') != file_sha256(normalizer_path):
        raise ValueError('Checkpoint normalizer hash mismatch')
    if manifest_path is not None and checkpoint.get('manifest_sha256') != file_sha256(manifest_path):
        raise ValueError('Checkpoint manifest hash mismatch')
    schedule = {'schedule': DIFFUSION_SCHEDULE, 'num_steps': 100}
    if checkpoint.get('diffusion') != schedule:
        raise ValueError('Unexpected command-CFG diffusion schedule')
    weights = checkpoint.get('ema')
    if not weights or not all(torch.isfinite(value).all().item() for value in weights.values()):
        raise ValueError('Missing or nonfinite EMA weights')
    model = CommandCFGDenoiser(**checkpoint['model_config'])
    model.load_state_dict(weights, strict=True)
    model.to(device).eval().requires_grad_(False)
    info = {key: checkpoint[key] for key in ('format', 'step', 'seed', 'diffusion', 'manifest_sha256',
                                              'normalizer_sha256')}
    info.update(checkpoint_sha256=file_sha256(checkpoint_path), command_cfg=True)
    return model, Diffusion(torch.device(device), **schedule), info


class TwoPassCmdCFG(nn.Module):
    """DDIM t=99 -> t=49. Forward uses the fixed v6 export interface."""
    def __init__(self, model, diffusion, mode='off', scale=1.0):
        super().__init__()
        if mode not in ('off', 'cfg_step1', 'cfg_both') or not math.isfinite(scale) or scale < 0:
            raise ValueError('Invalid command CFG mode or scale')
        if diffusion.num_steps != 100 or diffusion.alpha_bar[99].item() != 0.:
            raise ValueError('Command CFG requires the 100-step zero-SNR schedule')
        self.model, self.mode, self.scale = model, mode, float(scale)
        self.register_buffer('high', torch.full((1, HORIZON), 99, dtype=torch.long))
        self.register_buffer('middle', torch.full((1, HORIZON), 49, dtype=torch.long))
        alpha = diffusion.alpha_bar[49].item()
        self.clean_scale = alpha ** .5
        self.noise_scale = (1 - alpha) ** .5

    def _guided(self, obs, features, action, state, t):
        a, s, _ = self.model(obs, torch.cat((action, action)), torch.cat((state, state)),
                             t, t, depth_condition=features)
        ac, au = a.chunk(2)
        sc, su = s.chunk(2)
        return au + self.scale * (ac - au), su + self.scale * (sc - su)

    def denoise(self, obs, noise_action, noise_state):
        features = self.model.encode_depth(obs)
        high = self.high.expand_as(noise_action[..., 0])
        middle = self.middle.expand_as(high)
        if self.mode == 'off':
            a, s, _ = self.model(obs, noise_action, noise_state, high, high, depth_condition=features)
        else:
            paired = {key: torch.cat((obs[key], obs[key])) for key in (
                'state', 'base_velocity_valid', 'command', 'upper_reference', 'depth_age')}
            paired['command_valid'] = torch.cat((torch.ones_like(obs['base_velocity_valid'], dtype=torch.bool),
                                                  torch.zeros_like(obs['base_velocity_valid'], dtype=torch.bool)))
            pair_features = torch.cat((features, features))
            a, s = self._guided(paired, pair_features, noise_action, noise_state, torch.cat((high, high)))
        action = a * self.clean_scale + noise_action * self.noise_scale
        state = s * self.clean_scale + noise_state * self.noise_scale
        if self.mode == 'cfg_both':
            return self._guided(paired, pair_features, action, state, torch.cat((middle, middle)))
        a, s, _ = self.model(obs, action, state, middle, middle, depth_condition=features)
        return a, s

    def forward(self, state, velocity_valid, command, reference, depth, mask, age, noise_action, noise_state):
        obs = dict(state=state, base_velocity_valid=velocity_valid, command=command, upper_reference=reference,
                   depth=torch.where(mask > 0.5, depth, 1.0), depth_valid=mask, depth_age=age)
        return self.denoise(obs, noise_action, noise_state)[0][:, :4]
