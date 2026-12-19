"""Diagnostic fresh DDIM-2 using both endpoints of the noise schedule."""

import torch

from policy import ACTION_DIM, CONTINUOUS_DIM, HORIZON


@torch.no_grad()
def sample_endpoints(model, diffusion, obs, generator):
    batch = obs['state'].shape[0]
    device = obs['state'].device
    action = torch.randn((batch, HORIZON, ACTION_DIM), device=device, generator=generator)
    state = torch.randn((batch, HORIZON, CONTINUOUS_DIM), device=device, generator=generator)
    high = torch.full((batch, HORIZON), diffusion.num_steps - 1, device=device, dtype=torch.long)
    low = torch.zeros_like(high)
    action_x0, state_x0, _ = model(obs, action, state, high, high)
    action = diffusion.ddim_step(action, action_x0.float(), high, low)
    state = diffusion.ddim_step(state, state_x0.float(), high, low)
    action_x0, _, _ = model(obs, action, state, low, low)
    if not torch.isfinite(action_x0).all():
        raise RuntimeError('Non-finite fresh DDIM-2 action')
    return action_x0.float()
