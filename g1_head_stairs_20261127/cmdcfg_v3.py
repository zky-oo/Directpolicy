"""Command CFG with a separate command-free history encoder."""
import torch
from torch import nn

from checkpoint_io import file_sha256
from cmdcfg_v2 import TwoPassCmdCFGv2
from policy import DIFFUSION_SCHEDULE, HORIZON, POLICY_FORMAT, TEMPORAL_ATTENTION, Diffusion, JointDenoiser

ARCH = 'disentangled_proprio_null_v1'


class CommandCFGDenoiserV2(JointDenoiser):
    def __init__(self, *, command_cfg=True, command_cfg_arch=ARCH, **config):
        super().__init__(**config)
        if command_cfg is not True or command_cfg_arch != ARCH or self.attention != TEMPORAL_ATTENTION:
            raise ValueError('Expected temporal attention and the disentangled command CFG architecture')
        first = self.proprio[0]
        self.proprio_null = nn.Sequential(
            nn.Linear(first.in_features - 3, first.out_features),
            nn.SiLU(),
            nn.Linear(first.out_features, self.proprio[2].out_features),
        )
        # The fixed 54x96 frame gives a 4x6 feature map at this layer.
        # This reproduces the adaptive 3x6 pool with deterministic CUDA backward.
        self.depth[12] = nn.AvgPool2d((2, 1), stride=1)
        self.model_config.update(command_cfg=True, command_cfg_arch=ARCH)

    @classmethod
    def from_v6(cls, base):
        model = cls(**base.model_config).to(device=base.position.device, dtype=base.position.dtype)
        weights = base.state_dict()
        weights['proprio_null.0.weight'] = weights['proprio.0.weight'][:, :-3].clone()
        weights['proprio_null.0.bias'] = weights['proprio.0.bias'].clone()
        for name, value in base.proprio[2].state_dict().items():
            weights[f'proprio_null.2.{name}'] = value.clone()
        model.load_state_dict(weights, strict=True)
        return model

    def encode_history(self, obs):
        state = obs['state']
        state_only = torch.cat((state, obs['base_velocity_valid'].to(state.dtype).unsqueeze(-1)), dim=-1)
        valid = obs.get('command_valid')
        h_cond = self.proprio(torch.cat((state_only, obs['command']), dim=-1))
        history = h_cond if valid is None else torch.where(
            valid.unsqueeze(-1).bool(), h_cond, self.proprio_null(state_only),
        )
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


def load_cmdcfg_v3_policy(checkpoint_path, normalizer_path, device='cpu', manifest_path=None):
    checkpoint = torch.load(checkpoint_path, map_location='cpu', weights_only=True)
    config = checkpoint.get('model_config', {})
    if (checkpoint.get('format') != POLICY_FORMAT or config.get('command_cfg') is not True
            or config.get('command_cfg_arch') != ARCH):
        raise ValueError(f'Expected a command CFG checkpoint with architecture {ARCH}')
    if checkpoint.get('normalizer_sha256') != file_sha256(normalizer_path):
        raise ValueError('Checkpoint normalizer hash mismatch')
    if manifest_path is not None and checkpoint.get('manifest_sha256') != file_sha256(manifest_path):
        raise ValueError('Checkpoint manifest hash mismatch')
    schedule = {'schedule': DIFFUSION_SCHEDULE, 'num_steps': 100}
    if checkpoint.get('diffusion') != schedule:
        raise ValueError('Unexpected command CFG diffusion schedule')
    weights = checkpoint.get('ema')
    if not weights or not all(torch.isfinite(value).all().item() for value in weights.values()):
        raise ValueError('Missing or nonfinite EMA weights')
    model = CommandCFGDenoiserV2(**config)
    model.load_state_dict(weights, strict=True)
    model.to(device).eval().requires_grad_(False)
    info = {key: checkpoint[key] for key in (
        'format', 'step', 'seed', 'diffusion', 'manifest_sha256', 'normalizer_sha256',
    )}
    info.update(checkpoint_sha256=file_sha256(checkpoint_path), command_cfg=True, command_cfg_arch=ARCH)
    return model, Diffusion(torch.device(device), **schedule), info


class TwoPassCmdCFGv3(TwoPassCmdCFGv2):
    """Use command validity flags only on the paired passes used for guidance."""

    def denoise(self, obs, noise_action, noise_state):
        obs = dict(obs, depth=torch.where(obs['depth_valid'] > .5, obs['depth'], 1.))
        obs.pop('command_valid', None)
        features = self.model.encode_depth(obs)
        high = self.high.expand_as(noise_action[..., 0])
        middle = self.middle.expand_as(high)
        if self.guide_first or self.guide_second:
            valid = torch.ones_like(obs['base_velocity_valid'], dtype=torch.bool)
            paired = {key: torch.cat((obs[key], obs[key])) for key in (
                'state', 'base_velocity_valid', 'command', 'upper_reference', 'depth_age',
            )}
            paired['command_valid'] = torch.cat((valid, torch.zeros_like(valid)))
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
