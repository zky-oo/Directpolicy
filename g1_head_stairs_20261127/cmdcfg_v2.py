"""Two-pass command CFG for the 50 Hz G1 student."""
import math

import torch
from torch import nn

from cmdcfg_policy import CommandCFGDenoiser, load_cmdcfg_policy, with_command_valid
from policy import HORIZON

__all__ = ['CommandCFGDenoiser', 'load_cmdcfg_policy', 'with_command_valid', 'TwoPassCmdCFGv2']


class TwoPassCmdCFGv2(nn.Module):
    """Fixed t=99 -> 49 -> 0 DDIM with optional guidance at either pass."""

    def __init__(self, model, diffusion, mode='off', scale=1.0):
        super().__init__()
        if mode not in ('off', 'cfg_step1', 'cfg_step2', 'cfg_both') or not math.isfinite(scale) or scale < 0:
            raise ValueError(f'Invalid command CFG mode or scale: {mode}, {scale}')
        if diffusion.num_steps != 100 or diffusion.alpha_bar[99].item() != 0.:
            raise ValueError('Command CFG requires the 100-step zero-SNR schedule')
        self.model = model
        self.mode = mode
        self.scale = float(scale)
        self.guide_first = mode in ('cfg_step1', 'cfg_both')
        self.guide_second = mode in ('cfg_step2', 'cfg_both')
        self.register_buffer('high', torch.full((1, HORIZON), 99, dtype=torch.long))
        self.register_buffer('middle', torch.full((1, HORIZON), 49, dtype=torch.long))
        alpha = diffusion.alpha_bar[49].item()
        self.clean_scale = alpha ** .5
        self.noise_scale = (1 - alpha) ** .5

    def _guided(self, obs, features, action, state, t):
        times = torch.cat((t, t))
        a, s, _ = self.model(obs, torch.cat((action, action)), torch.cat((state, state)),
                             times, times, depth_condition=features)
        ac, au = a.chunk(2)
        sc, su = s.chunk(2)
        return au + self.scale * (ac - au), su + self.scale * (sc - su)

    def denoise(self, obs, noise_action, noise_state):
        obs = dict(obs, depth=torch.where(obs['depth_valid'] > .5, obs['depth'], 1.))
        features = self.model.encode_depth(obs)
        high = self.high.expand_as(noise_action[..., 0])
        middle = self.middle.expand_as(high)
        if self.guide_first or self.guide_second:
            cond = torch.ones_like(obs['base_velocity_valid'], dtype=torch.bool)
            obs = dict(obs, command_valid=cond)
            paired = {key: torch.cat((obs[key], obs[key])) for key in (
                'state', 'base_velocity_valid', 'command', 'upper_reference', 'depth_age')}
            paired['command_valid'] = torch.cat((cond, torch.zeros_like(cond)))
            # The branches and both passes share one visual encoding.
            pair_features = torch.cat((features, features))
        if self.guide_first:
            a, s = self._guided(paired, pair_features, noise_action, noise_state, high)
        else:
            a, s, _ = self.model(obs, noise_action, noise_state, high, high, depth_condition=features)

        action = a * self.clean_scale + noise_action * self.noise_scale
        state = s * self.clean_scale + noise_state * self.noise_scale
        if self.guide_second:
            return self._guided(paired, pair_features, action, state, middle)
        a, s, _ = self.model(obs, action, state, middle, middle, depth_condition=features)
        return a, s

    def forward(self, state, velocity_valid, command, reference, depth, mask, age, noise_action, noise_state):
        obs = dict(state=state, base_velocity_valid=velocity_valid, command=command,
                   upper_reference=reference, depth=depth, depth_valid=mask, depth_age=age)
        return self.denoise(obs, noise_action, noise_state)[0][:, :4]
