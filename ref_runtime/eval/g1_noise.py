"""G1 per-position training noise and the two-pass rolling DDIM schedule."""

from typing import NamedTuple

import torch

from policy import CONTINUOUS_DIM


TRAINING_NOISE_RECIPE = 'per_position_rolling_ddim_v1'


class RollingNoiseLevels(NamedTuple):
    start: torch.Tensor
    intermediate: torch.Tensor
    fresh: torch.Tensor
    bootstrap_second: torch.Tensor


def rolling_noise_levels(num_steps, horizon, device):
    last = num_steps - 1
    head = last - num_steps // 2
    if horizon < 2 or last < horizon or head < 1:
        raise ValueError('Too few diffusion levels for the rolling horizon')
    start = torch.linspace(head, last, horizon, device=device).round().long()
    # After moving the buffer one step forward, slot j+1 must be at start[j].
    intermediate = torch.cat((start[:1] - 1, start[:-1]))
    return RollingNoiseLevels(start, intermediate, torch.full_like(start, last),
                              torch.full_like(start, head))


def training_noise(batch, diffusion):
    action = batch['action']
    count, horizon = action.shape[:2]
    device = action.device
    levels = rolling_noise_levels(diffusion.num_steps, horizon, device)
    start, middle, fresh, bootstrap = levels
    # Half of the windows have independent levels for every position and stream.
    # Each remaining profile has probability 10% and matches an actual model call.
    # Profiles: normal passes 1/2, bootstrap passes 1/2, state-only reseed pass 1.
    action_profiles = torch.stack((start, middle, fresh, bootstrap, start))
    state_profiles = torch.stack((start, middle, fresh, bootstrap, fresh))
    profile_count = len(action_profiles)
    regime = torch.randint(2 * profile_count, (count,), device=device)
    random_levels = regime >= profile_count
    profile = regime.clamp_max(profile_count - 1)
    action_random = torch.randint(diffusion.num_steps, (count, horizon), device=device)
    state_random = torch.randint(diffusion.num_steps, (count, horizon), device=device)
    action_t = torch.where(random_levels[:, None], action_random, action_profiles[profile])
    state_t = torch.where(random_levels[:, None], state_random, state_profiles[profile])
    action_noise = torch.randn_like(action)
    state_noise = torch.randn((count, horizon, CONTINUOUS_DIM), device=device, dtype=action.dtype)
    return action_t, state_t, action_noise, state_noise
