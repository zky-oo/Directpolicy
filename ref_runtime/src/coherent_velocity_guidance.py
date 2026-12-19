"""Diagnostic guidance variant: one bounded rigid-motion correction to predicted state.

All changes use the model's predicted future and a physical runtime command. No
teacher, observation alteration, learned parameters, or direct command condition.
This is an experimental preconditioner, not an accepted replacement for core v2.
"""
import torch
from policy import continuous_state, full_state, sample_actions, velocity_cost


def rigid_twist(physical, delta, dt=0.02):
    """Apply p'=R(w*t)p+dv*t and its exact derivative to the redundant state fields."""
    b, h, d = physical.shape
    assert d == 204 and delta.shape == (b, 3)
    times = torch.arange(1, h+1, device=physical.device, dtype=physical.dtype) * dt
    angle = delta[:, 2:3] * times[None]
    c, s = angle.cos()[..., None], angle.sin()[..., None]

    def rotate(vectors):
        return torch.stack((c*vectors[..., 0]-s*vectors[..., 1],
                            s*vectors[..., 0]+c*vectors[..., 1], vectors[..., 2]), dim=-1)

    translation_velocity = torch.cat((delta[:, :2], torch.zeros_like(delta[:, :1])), dim=-1)
    translation = times[None, :, None] * translation_velocity[:, None]
    positions = rotate(physical[..., :90].reshape(b, h, 30, 3))
    velocity = rotate(physical[..., 90:180].reshape(b, h, 30, 3))
    cross = torch.stack((-positions[..., 1], positions[..., 0], torch.zeros_like(positions[..., 0])), dim=-1)
    velocity = velocity + delta[:, None, None, 2:3]*cross + translation_velocity[:, None, None]
    root = rotate(physical[..., 180:183].reshape(b, h, 1, 3)).reshape(b, h, 3) + translation
    root_rotation = rotate(physical[..., 183:189].reshape(b, h, 2, 3)).reshape(b, h, 6)
    omega = rotate(physical[..., 189:192].reshape(b, h, 1, 3)).reshape(b, h, 3)
    yaw_omega = torch.cat((torch.zeros_like(delta[:, :2]), delta[:, 2:3]), dim=-1)
    omega = omega + yaw_omega[:, None]
    feet = rotate(physical[..., 192:204].reshape(b, h, 4, 3)).reshape(b, h, 12)
    return torch.cat(((positions+translation[:, :, None]).reshape(b, h, 90),
                      velocity.reshape(b, h, 90), root, root_rotation, omega, feet), dim=-1)


def coherent_update(state, normalizer, command, scale):
    with torch.inference_mode(False), torch.enable_grad():
        state = state.detach().clone().float()
        command = command.detach().clone().float()
        mean = torch.tensor(normalizer['mean'], device=state.device)
        std = torch.tensor(normalizer['std'], device=state.device)
        cm, cs = continuous_state(mean), continuous_state(std)
        physical = state*cs+cm
        delta = torch.zeros(state.shape[0], 3, device=state.device, requires_grad=True)
        dummy = torch.zeros(*state.shape[:-1], 4, device=state.device)

        def transformed(change):
            return (rigid_twist(physical, change)-cm)/cs

        def cost(change):
            return velocity_cost(full_state(transformed(change), dummy), command, mean, std)

        before = cost(delta)
        gradient, = torch.autograd.grad(before, delta)
        assert torch.isfinite(gradient).all()
        index = torch.arange(state.shape[1], device=state.device, dtype=torch.float32)
        weight = (0.95**index * ((index+1)/4).clamp(max=1.)).sum()
        curvature = torch.stack((2*weight, 2*weight, .5*weight))
        proposal = -float(scale)*gradient*state.shape[0]/curvature
        bounds = state.new_tensor([0.20, 0.12, 0.30])
        proposal = proposal.clamp(-bounds, bounds).detach()
        with torch.no_grad():
            after = cost(proposal)
            backtracks = 0
            while float(after) > float(before) + 1e-7 and backtracks < 8:
                proposal *= .5
                after = cost(proposal)
                backtracks += 1
            if float(after) > float(before) + 1e-7:
                proposal.zero_()
                after = cost(proposal)
            result = transformed(proposal)
        assert torch.isfinite(result).all()
        return result, dict(cost_before=float(before), cost_after=float(after),
                            rigid_delta=proposal.tolist(), backtracks=backtracks)


def sample_coherent_actions(model, diffusion, obs, normalizer, command=None, guidance_scale=1.,
                            buffer=None, anchor_delta=None, ddim_steps=2, diagnostics=None, generator=None):
    if buffer is not None or ddim_steps != 2 or command is None:
        raise ValueError('This bounded diagnostic supports fresh DDIM-2 with a physical command')
    assert guidance_scale >= 0
    updates = []

    class Guided(torch.nn.Module):
        calls = 0

        def forward(self, *args):
            action, state, contacts = model(*args)
            if self.calls == 0 and guidance_scale:
                state, info = coherent_update(state, normalizer, command, guidance_scale)
                updates.append(info)
            self.calls += 1
            return action, state, contacts

    result = sample_actions(Guided(), diffusion, obs, normalizer, command=command,
                            guidance_scale=0., ddim_steps=ddim_steps, diagnostics=diagnostics,
                            generator=generator)
    if diagnostics is not None:
        diagnostics.update(experimental_guidance='coherent_rigid_twist_NOT_core_v2', coherent_updates=updates)
    return result


def self_check():
    torch.set_num_threads(2)
    state = torch.zeros(1, 20, 204)
    state[..., 0] = 1.
    state[..., 180] = 1.
    state[..., 183] = 1.
    state[..., 187] = 1.
    assert torch.equal(rigid_twist(state, torch.zeros(1, 3)), state)
    moved = rigid_twist(state, torch.tensor([[.1, 0., .5]]))
    t = torch.arange(1, 21)*.02
    assert torch.allclose(moved[0, :, 0], (.5*t).cos()+.1*t)
    assert torch.allclose(moved[0, :, 1], (.5*t).sin())
    assert torch.equal(moved[..., :3], moved[..., 180:183])
    assert torch.allclose(moved[0, :, 90], -.5*(.5*t).sin()+.1)
    assert torch.allclose(moved[0, :, 91], .5*(.5*t).cos())
    assert torch.allclose(moved[..., 191], torch.full((1, 20), .5))
    fields = {'mean': [0.]*208, 'std': [1.]*208}
    updated, diag = coherent_update(state, fields, torch.tensor([[.2, 0., .3]]), .5)
    assert diag['cost_after'] < diag['cost_before']
    print({'event': 'coherent_guidance_self_check', 'passed': True, 'update': diag}, flush=True)


if __name__ == '__main__':
    self_check()
