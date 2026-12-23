"""Waist-D455 controlled baselines and their closed-loop sampler adapter."""
from pathlib import Path

import torch
from torch import nn

from checkpoint_io import file_sha256
from cmdcfg_v3 import CommandCFGDenoiserV2, TwoPassCmdCFGv3
from policy import ACTION_DIM, COMMAND_DIM, CONTINUOUS_DIM, DIFFUSION_SCHEDULE, HORIZON, Diffusion

FORMAT = 'rss2027_waist_wave2'
TAGS = ('waist_std_zero', 'waist_sep_nowarm', 'waist_shared_null_token', 'waist_det_reg')


class SharedProprioDenoiser(CommandCFGDenoiserV2):
    def __init__(self, *, learned_null, **config):
        super().__init__(**config)
        del self.proprio_null
        self.model_config['experiment_model'] = (
            'waist_shared_null_token' if learned_null else 'waist_std_zero'
        )
        if learned_null:
            self.null_cmd = nn.Parameter(torch.zeros(COMMAND_DIM))
        else:
            self.register_buffer('null_cmd', torch.zeros(COMMAND_DIM), persistent=False)

    def encode_history(self, obs):
        state = obs['state']
        command = obs['command']
        valid = obs.get('command_valid')
        if valid is not None:
            command = torch.where(valid.unsqueeze(-1).bool(), command, self.null_cmd.to(command.dtype))
        data = torch.cat((state, obs['base_velocity_valid'].to(state.dtype).unsqueeze(-1), command), dim=-1)
        history = self.proprio(data)
        if self.upper_reference is not None:
            history = history + self.upper_reference(obs['upper_reference'])
        return history


class DeterministicRegressor(CommandCFGDenoiserV2):
    """Direct observation-to-action mapping with the native temporal decoder."""

    def __init__(self, **config):
        super().__init__(**config)
        width = self.position.shape[-1]
        self.query_type = nn.Parameter(torch.empty(2, width))
        nn.init.normal_(self.query_type, std=.02)
        self.regress_action = nn.Linear(width, ACTION_DIM)
        del self.action_in, self.state_in, self.time_mlp, self.time_table
        del self.action_out, self.state_out, self.contact_out
        self.model_config['experiment_model'] = 'waist_det_reg'

    def forward(self, obs):
        depth = self.encode_depth(obs)
        visual = depth + self.depth_age(obs['depth_age'].unsqueeze(-1))
        memory = torch.cat((self.encode_history(obs), visual), dim=1) + self.observation_position
        queries = self.position + self.query_type.repeat(HORIZON, 1).unsqueeze(0)
        tokens = self.transformer(queries.expand(memory.shape[0], -1, -1), memory,
                                  tgt_mask=self.joint_attention_mask)
        return self.regress_action(self.output_norm(tokens[:, 1::2]))


class RegressionSampler(nn.Module):
    def __init__(self, model):
        super().__init__()
        self.model = model

    def denoise(self, obs, noise_action=None, noise_state=None):
        obs = dict(obs, depth=torch.where(obs['depth_valid'] > .5, obs['depth'], 1.))
        obs.pop('command_valid', None)
        action = self.model(obs)
        return action, action.new_zeros((*action.shape[:2], CONTINUOUS_DIM))


def sampler_for(model, diffusion, variant='off', scale=1.):
    if isinstance(model, DeterministicRegressor):
        if variant != 'off' or scale != 1.:
            raise ValueError('Deterministic regression has one conditional pass')
        return RegressionSampler(model)
    return TwoPassCmdCFGv3(model, diffusion, variant, scale)


def make_model(tag, config):
    config = dict(config)
    saved_tag = config.pop('experiment_model', tag)
    if tag not in TAGS or tag != saved_tag:
        raise ValueError(f'Unknown or inconsistent baseline {tag}')
    if tag == 'waist_det_reg':
        return DeterministicRegressor(**config)
    if tag == 'waist_sep_nowarm':
        return CommandCFGDenoiserV2(**config)
    return SharedProprioDenoiser(learned_null=tag == 'waist_shared_null_token', **config)


@torch.no_grad()
def initialize_from_v1(model, v1):
    source = v1.state_dict()
    target = model.state_dict()
    common = target.keys() & source.keys()
    model.load_state_dict({key: source[key] for key in sorted(common)}, strict=False)
    if isinstance(model, DeterministicRegressor):
        # Native query at t=49 with zero noisy inputs is bias + time embedding.
        time = v1.time_mlp(v1.time_table[49])
        model.query_type.copy_(torch.stack((v1.state_in.bias + time, v1.action_in.bias + time)))
    return sorted(target.keys() - source.keys()), sorted(source.keys() - target.keys())


def load_baseline(checkpoint_path, normalizer_path, device='cpu', manifest_path=None):
    checkpoint_path = Path(checkpoint_path)
    checkpoint = torch.load(checkpoint_path, map_location='cpu', weights_only=True)
    if checkpoint.get('format') != FORMAT:
        raise ValueError('Unexpected Wave 2 baseline checkpoint format')
    if checkpoint['normalizer_sha256'] != file_sha256(normalizer_path):
        raise ValueError('Wave 2 checkpoint normalizer hash mismatch')
    if manifest_path is None:
        manifest_path = checkpoint_path.parent / 'training_manifest.json'
    if checkpoint['manifest_sha256'] != file_sha256(manifest_path):
        raise ValueError('Wave 2 checkpoint manifest hash mismatch')
    tag = checkpoint['experiment_model']
    schedule = {'schedule': DIFFUSION_SCHEDULE, 'num_steps': 100}
    expected = None if tag == 'waist_det_reg' else schedule
    if checkpoint['diffusion'] != expected:
        raise ValueError('Unexpected Wave 2 baseline noise schedule')
    weights = checkpoint.get('ema')
    if not weights or not all(torch.isfinite(value).all().item() for value in weights.values()):
        raise ValueError('Missing or nonfinite Wave 2 EMA weights')
    model = make_model(tag, checkpoint['model_config'])
    model.load_state_dict(weights, strict=True)
    model.to(device).eval().requires_grad_(False)
    info = {key: checkpoint[key] for key in (
        'format', 'step', 'seed', 'diffusion', 'manifest_sha256', 'normalizer_sha256', 'experiment_model',
    )}
    info.update(checkpoint_sha256=file_sha256(checkpoint_path))
    diffusion = Diffusion(torch.device(device), **schedule)
    return model, diffusion, info
