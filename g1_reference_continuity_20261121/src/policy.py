"""Joint state/action diffusion policy for the frozen teacher dataset."""

import math

import torch
from torch import nn
from torch.nn import functional as F


HORIZON = 20
STATE_DIM = 208
CONTINUOUS_DIM = 204
ACTION_DIM = 29
CONTACT_SLICE = slice(192, 196)
POLICY_FORMAT = "zkydp_joint_v2_cmd"
SMOKE_FORMAT = "overfit_smoke_v2"
DIFFUSION_SCHEDULE = "cosine_zero_snr_v2"
HISTORY = 10
COMMAND_DIM = 3
DEPTH_HISTORY = 4
PROPRIO_DIM = 114
LEGACY_ATTENTION = "legacy"
TEMPORAL_ATTENTION = "causal_cross_v1"
UPPER_REFERENCE_DIM = 14


def continuous_state(state):
    return torch.cat((state[..., :192], state[..., 196:]), dim=-1)


def full_state(state, contact):
    return torch.cat((state[..., :192], contact, state[..., 192:]), dim=-1)


def time_embedding(num_steps, width):
    times = torch.arange(num_steps, dtype=torch.float32).unsqueeze(1)
    frequencies = torch.exp(
        torch.arange(0, width, 2, dtype=torch.float32) * (-math.log(10000.0) / width)
    )
    result = torch.zeros(num_steps, width)
    result[:, 0::2] = torch.sin(times * frequencies)
    result[:, 1::2] = torch.cos(times * frequencies)
    return result


class JointDenoiser(nn.Module):
    def __init__(self, width=512, layers=6, heads=8, num_steps=100, attention=LEGACY_ATTENTION,
                 upper_reference=False):
        super().__init__()
        if attention not in (LEGACY_ATTENTION, TEMPORAL_ATTENTION):
            raise ValueError(f"Unknown joint attention architecture: {attention!r}")
        self.attention = attention
        self.model_config = dict(width=width, layers=layers, heads=heads, num_steps=num_steps,
                                 attention=attention)
        temporal = attention == TEMPORAL_ATTENTION
        if upper_reference:
            if not temporal:
                raise ValueError("Upper-body reference requires temporal observation tokens")
            self.model_config['upper_reference'] = True
            self.upper_reference = nn.Linear(UPPER_REFERENCE_DIM + 1, width, bias=False)
            nn.init.zeros_(self.upper_reference.weight)
        else:
            self.upper_reference = None
        channels = (2 if temporal else 2 * DEPTH_HISTORY, 32, 64, 128, 256)
        blocks = []
        for index in range(4):
            blocks.extend(
                [
                    nn.Conv2d(channels[index], channels[index + 1], 3, stride=2, padding=1),
                    nn.GroupNorm(8, channels[index + 1]),
                    nn.SiLU(),
                ]
            )
        self.depth = nn.Sequential(
            *blocks,
            nn.AdaptiveAvgPool2d((3, 6)),
            nn.Flatten(),
            nn.Linear(256 * 3 * 6, width),
            nn.SiLU(),
        )
        if temporal:
            self.proprio = nn.Sequential(
                nn.Linear(PROPRIO_DIM + 1 + COMMAND_DIM, width),
                nn.SiLU(),
                nn.Linear(width, width),
            )
            self.depth_age = nn.Linear(1, width)
            self.observation_position = nn.Parameter(
                torch.randn(1, HISTORY + DEPTH_HISTORY, width) * 0.02
            )
        else:
            self.proprio = nn.Sequential(
                nn.Linear(HISTORY * (PROPRIO_DIM + 1) + DEPTH_HISTORY, width),
                nn.SiLU(),
                nn.Linear(width, width),
            )
            self.command = nn.Sequential(
                nn.Linear(HISTORY * COMMAND_DIM, width),
                nn.SiLU(),
                nn.Linear(width, width),
            )
        self.action_in = nn.Linear(ACTION_DIM, width)
        self.state_in = nn.Linear(CONTINUOUS_DIM, width)
        self.position = nn.Parameter(torch.randn(1, HORIZON * 2, width) * 0.02)
        self.register_buffer("time_table", time_embedding(num_steps, width), persistent=True)
        self.time_mlp = nn.Sequential(nn.Linear(width, width), nn.SiLU(), nn.Linear(width, width))
        transformer_config = dict(
            d_model=width,
            nhead=heads,
            dim_feedforward=width * 4,
            dropout=0.0,
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )
        if temporal:
            layer = nn.TransformerDecoderLayer(**transformer_config)
            self.transformer = nn.TransformerDecoder(layer, num_layers=layers)
            token = torch.arange(2 * HORIZON)
            position = token // 2
            is_state = token % 2 == 0
            # Boolean masks use True for disallowed pairs. Keeping action
            # tokens out of state queries also blocks indirect future-action
            # leakage through the state stream across decoder layers.
            mask = torch.where(is_state[:, None], ~is_state[None, :],
                               position[None, :] > position[:, None])
            self.register_buffer("joint_attention_mask", mask, persistent=False)
        else:
            layer = nn.TransformerEncoderLayer(**transformer_config)
            self.transformer = nn.TransformerEncoder(layer, num_layers=layers, enable_nested_tensor=False)
        self.output_norm = nn.LayerNorm(width)
        self.action_out = nn.Linear(width, ACTION_DIM)
        self.state_out = nn.Linear(width, CONTINUOUS_DIM)
        self.contact_out = nn.Linear(width, 4)

    def encode_depth(self, obs):
        if self.attention == TEMPORAL_ATTENTION:
            frames = torch.cat((obs["depth"], obs["depth_valid"]), dim=2)
            features = self.depth(frames.flatten(0, 1))
            return features.reshape(frames.shape[0], DEPTH_HISTORY, -1)
        depth = torch.cat((obs["depth"].squeeze(2), obs["depth_valid"].squeeze(2)), dim=1)
        return self.depth(depth)

    def forward(self, obs, noisy_action, noisy_state, action_t, state_t, depth_condition=None):
        batch = noisy_action.shape[0]
        proprio = torch.cat(
            (obs["state"], obs["base_velocity_valid"].to(obs["state"].dtype).unsqueeze(-1)),
            dim=-1,
        )
        encoded_depth = self.encode_depth(obs) if depth_condition is None else depth_condition
        action_tokens = self.action_in(noisy_action) + self.time_mlp(self.time_table[action_t])
        state_tokens = self.state_in(noisy_state) + self.time_mlp(self.time_table[state_t])
        tokens = torch.stack((state_tokens, action_tokens), dim=2).flatten(1, 2)
        if self.attention == TEMPORAL_ATTENTION:
            history = self.proprio(torch.cat((proprio, obs["command"]), dim=-1))
            if self.upper_reference is not None:
                history = history + self.upper_reference(obs["upper_reference"])
            visual = encoded_depth + self.depth_age(obs["depth_age"].unsqueeze(-1))
            memory = torch.cat((history, visual), dim=1) + self.observation_position
            tokens = self.transformer(tokens + self.position, memory, tgt_mask=self.joint_attention_mask)
        else:
            proprio = torch.cat((proprio.reshape(batch, -1), obs["depth_age"]), dim=-1)
            condition = encoded_depth + self.proprio(proprio)
            condition = condition + self.command(obs["command"].reshape(batch, -1))
            tokens = self.transformer(tokens + self.position + condition.unsqueeze(1))
        tokens = self.output_norm(tokens).reshape(batch, HORIZON, 2, -1)
        return self.action_out(tokens[:, :, 1]), self.state_out(tokens[:, :, 0]), self.contact_out(tokens[:, :, 0])


class Diffusion:
    def __init__(self, device, num_steps=100, schedule=DIFFUSION_SCHEDULE):
        if num_steps < 2:
            raise ValueError("Diffusion requires at least two noise levels")
        self.schedule = schedule
        if schedule == DIFFUSION_SCHEDULE:
            times = torch.arange(1, num_steps + 1, device=device, dtype=torch.float64) / num_steps
            alpha = torch.cos((times + 0.008) / 1.008 * math.pi / 2).square()
            alpha /= math.cos(0.008 / 1.008 * math.pi / 2) ** 2
            self.alpha_bar = alpha.float()
            # x0 prediction and our DDIM update remain finite at exactly zero SNR.
            self.alpha_bar[-1] = 0.0
        elif schedule == "linear_100_v1" and num_steps == 100:
            betas = torch.linspace(0.0001, 0.02, num_steps, device=device)
            self.alpha_bar = torch.cumprod(1.0 - betas, dim=0)
        else:
            raise ValueError("Unknown or incompatible diffusion schedule")
        self.num_steps = num_steps

    def config(self):
        return {"schedule": self.schedule, "num_steps": self.num_steps}

    def q_sample(self, clean, t, noise):
        alpha = self.alpha_bar[t].unsqueeze(-1)
        return alpha.sqrt() * clean + (1.0 - alpha).sqrt() * noise

    def ddim_step(self, noisy, predicted_x0, current, following):
        alpha = self.alpha_bar[current].unsqueeze(-1)
        next_alpha = self.alpha_bar[following.clamp(min=0)].unsqueeze(-1)
        next_alpha = torch.where(following.unsqueeze(-1) < 0, torch.ones_like(next_alpha), next_alpha)
        epsilon = (noisy - alpha.sqrt() * predicted_x0) / (1.0 - alpha).sqrt()
        return next_alpha.sqrt() * predicted_x0 + (1.0 - next_alpha).sqrt() * epsilon


def losses(model, diffusion, batch, fixed_noise=None):
    action = batch["action"]
    future = batch["future_state"]
    state = continuous_state(future)
    shape = action.shape[:2]
    if fixed_noise is None:
        action_t = torch.randint(diffusion.num_steps, shape, device=action.device)
        state_t = torch.randint(diffusion.num_steps, shape, device=action.device)
        action_noise = torch.randn_like(action)
        state_noise = torch.randn_like(state)
    else:
        action_t, state_t, action_noise, state_noise = fixed_noise
    noisy_action = diffusion.q_sample(action, action_t, action_noise)
    noisy_state = diffusion.q_sample(state, state_t, state_noise)
    predicted_action, predicted_state, contact_logits = model(
        batch["obs"], noisy_action, noisy_state, action_t, state_t
    )
    action_loss = F.smooth_l1_loss(predicted_action.float(), action.float())
    delta_loss = F.smooth_l1_loss(
        (predicted_action[:, 1:] - predicted_action[:, :-1]).float(),
        (action[:, 1:] - action[:, :-1]).float(),
    )
    state_loss = F.mse_loss(predicted_state.float(), state.float())
    contact_loss = F.binary_cross_entropy_with_logits(
        contact_logits.float(), future[..., CONTACT_SLICE].float()
    )
    total = action_loss + 0.02 * delta_loss + 0.1 * state_loss + 0.1 * contact_loss
    return total, {
        "action": action_loss.detach(),
        "action_delta": delta_loss.detach(),
        "state": state_loss.detach(),
        "contact": contact_loss.detach(),
    }


def velocity_cost(state_normalized, command, mean, std):
    state = state_normalized * std + mean
    velocity = state[..., 90:92]
    first_column = state[..., 183:186]
    valid = first_column[..., :2].square().sum(dim=-1) > 1e-8
    x = torch.where(valid, first_column[..., 0], torch.ones_like(first_column[..., 0]))
    y = torch.where(valid, first_column[..., 1], torch.zeros_like(first_column[..., 1]))
    angle = torch.atan2(y, x)
    cos_yaw, sin_yaw = angle.cos(), angle.sin()
    vx = cos_yaw * velocity[..., 0] + sin_yaw * velocity[..., 1]
    vy = -sin_yaw * velocity[..., 0] + cos_yaw * velocity[..., 1]
    error = (vx - command[:, None, 0]).square() + (vy - command[:, None, 1]).square()
    error = error + 0.25 * (state[..., 191] - command[:, None, 2]).square()
    index = torch.arange(HORIZON, device=state.device, dtype=state.dtype)
    weights = 0.95 ** index * ((index + 1.0) / 4.0).clamp(max=1.0)
    return (error * weights).sum(dim=1).mean()


def rebase_clean_state(state, normalizer, translation_old, yaw_delta):
    """Re-express clean targets in the new anchor; delta position is in old heading.

    No rigid transform is applied to standardized noisy samples. We decode clean
    predictions, change frame in physical units, then normalize and re-noise.
    """
    batch = state.shape[0]
    translation_old = torch.as_tensor(translation_old, device=state.device, dtype=torch.float32)
    yaw_delta = torch.as_tensor(yaw_delta, device=state.device, dtype=torch.float32)
    if translation_old.shape != (batch, 3) or yaw_delta.shape != (batch,):
        raise ValueError("Anchor delta must have shapes [B,3] and [B]")
    if not torch.isfinite(translation_old).all() or not torch.isfinite(yaw_delta).all():
        raise ValueError("Anchor delta must be finite")
    mean = torch.as_tensor(normalizer["mean"], device=state.device, dtype=torch.float32)
    std = torch.as_tensor(normalizer["std"], device=state.device, dtype=torch.float32)
    mean, std = continuous_state(mean), continuous_state(std)
    physical = state.float() * std + mean
    c, s = yaw_delta.cos(), yaw_delta.sin()
    rotation = torch.zeros(batch, 3, 3, device=state.device)
    rotation[:, 0, 0] = c
    rotation[:, 0, 1] = -s
    rotation[:, 1, 0] = s
    rotation[:, 1, 1] = c
    rotation[:, 2, 2] = 1
    out = physical.clone()
    for start, stop in ((0, 90), (180, 183)):
        vectors = physical[..., start:stop].reshape(batch, -1, 3)
        out[..., start:stop] = ((vectors - translation_old[:, None]) @ rotation).reshape_as(out[..., start:stop])
    # 192:204 are the two feet's rotation columns after removing contact slots.
    for start, stop in ((90, 180), (183, 189), (189, 192), (192, 204)):
        vectors = physical[..., start:stop].reshape(batch, -1, 3)
        out[..., start:stop] = (vectors @ rotation).reshape_as(out[..., start:stop])
    return (out - mean) / std


@torch.no_grad()
def sample_actions(model, diffusion, obs, normalizer, command=None, guidance_scale=0.0,
                   buffer=None, anchor_delta=None, ddim_steps=2, diagnostics=None, generator=None):
    """Sample in the current anchor, optionally warming from rebased clean targets.

    Each effective state guidance update is followed by a joint model call. The
    final call is deliberately unmodified, so returned state predictions and
    actions come from the same denoiser. The next buffer stores clean predictions
    and is re-noised at its declared levels after rebasing, never relabelled.
    """
    if not 1 <= ddim_steps <= diffusion.num_steps:
        raise ValueError("Invalid DDIM call count")
    if guidance_scale < 0 or not math.isfinite(guidance_scale):
        raise ValueError("Guidance scale must be finite and nonnegative")
    if guidance_scale and (command is None or ddim_steps < 2):
        raise ValueError("Guidance requires a physical command and a subsequent joint call")
    batch = obs["state"].shape[0]
    device = obs["state"].device
    horizon = HORIZON
    def gaussian(shape):
        return torch.randn(shape, device=device, dtype=torch.float32, generator=generator)
    levels = diffusion.num_steps - 1 - torch.div(torch.arange(ddim_steps, device=device)*diffusion.num_steps,
                                                ddim_steps, rounding_mode='floor')
    schedule = levels[:, None, None].expand(-1, batch, horizon).clone()
    if buffer is None:
        action = gaussian((batch, horizon, ACTION_DIM))
        state = gaussian((batch, horizon, CONTINUOUS_DIM))
    else:
        if buffer.get("format") != "clean_anchor_buffer_v2":
            raise ValueError("Refusing an old noisy rolling buffer")
        if anchor_delta is None or ddim_steps < 2:
            raise ValueError("Clean rolling reuse requires a measured anchor delta and >=2 calls")
        if buffer["action"].shape != (batch, horizon - 4, ACTION_DIM):
            raise ValueError("Rolling action buffer shape differs from current batch")
        if buffer["state"].shape != (batch, horizon - 4, CONTINUOUS_DIM):
            raise ValueError("Rolling state buffer shape differs from current batch")
        schedule[:, :, :16] = torch.cat((levels[1:], levels.new_zeros(1)))[:, None, None]
        clean_state = rebase_clean_state(buffer["state"], normalizer,
                                        anchor_delta["translation_old"], anchor_delta["yaw_delta"])
        prefix_t = schedule[0, :, :16]
        action = torch.cat((diffusion.q_sample(buffer["action"], prefix_t, gaussian(buffer['action'].shape)),
                            gaussian((batch, 4, ACTION_DIM))), dim=1)
        state = torch.cat((diffusion.q_sample(clean_state, prefix_t, gaussian(clean_state.shape)),
                           gaussian((batch, 4, CONTINUOUS_DIM))), dim=1)
    mean = torch.as_tensor(normalizer["mean"], dtype=torch.float32, device=device)
    std = torch.as_tensor(normalizer["std"], dtype=torch.float32, device=device)
    if command is not None and (command.shape != (batch, 3) or not torch.isfinite(command).all()):
        raise ValueError("Physical command must be finite [B,3]")
    if diagnostics is not None:
        diagnostics.update(ddim_calls=ddim_steps, effective_guidance_updates=0,
                           raw_prediction_costs=[], buffer_mode="rebased_clean" if buffer is not None else "fresh")
    condition = {}
    if getattr(model, "attention", None) == TEMPORAL_ATTENTION:
        condition["depth_condition"] = model.encode_depth(obs)
    for index in range(ddim_steps):
        current = schedule[index]
        following = schedule[index + 1] if index + 1 < ddim_steps else torch.full_like(current, -1)
        action_x0, state_x0, contact_logits = model(obs, action, state, current, current, **condition)
        if diagnostics is not None and command is not None:
            raw_cost = velocity_cost(full_state(state_x0.float(), torch.zeros(*state_x0.shape[:-1], 4, device=device)),
                                     command, mean, std)
            diagnostics["raw_prediction_costs"].append(float(raw_cost))
        if guidance_scale and index + 1 < ddim_steps:
            # Native recorders may wrap the callback in inference_mode().
            with torch.inference_mode(False), torch.enable_grad():
                state_leaf = state_x0.detach().clone().float().requires_grad_(True)
                dummy_contacts = torch.zeros(*state_leaf.shape[:-1], 4, device=device)
                cost = velocity_cost(full_state(state_leaf, dummy_contacts), command.detach().clone().float(),
                                     mean.clone(), std.clone())
                gradient, = torch.autograd.grad(cost, state_leaf)
                if not torch.isfinite(gradient).all():
                    raise RuntimeError("Non-finite guidance gradient")
                state_x0 = state_leaf - guidance_scale * gradient
            if diagnostics is not None:
                diagnostics["effective_guidance_updates"] += 1
        action = diffusion.ddim_step(action.float(), action_x0.float(), current, following)
        state = diffusion.ddim_step(state.float(), state_x0.float(), current, following)
    if not torch.isfinite(action).all() or not torch.isfinite(state).all() or not torch.isfinite(contact_logits).all():
        raise RuntimeError("Non-finite sampled trajectory")
    predicted = full_state(state, torch.sigmoid(contact_logits.float()))
    return action, predicted, {"format": "clean_anchor_buffer_v2", "action": action[:, 4:].detach(),
                              "state": state[:, 4:].detach()}


def sample_two_steps(model, diffusion, obs, normalizer, command=None, guidance_scale=0.0,
                     buffer=None, anchor_delta=None, diagnostics=None):
    return sample_actions(model, diffusion, obs, normalizer, command, guidance_scale,
                          buffer, anchor_delta, ddim_steps=2, diagnostics=diagnostics)
