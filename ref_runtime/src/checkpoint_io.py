"""Versioned checkpoint loading; legacy models retain their training schedule."""
import hashlib
from pathlib import Path

import torch

from policy import DIFFUSION_SCHEDULE, POLICY_FORMAT, SMOKE_FORMAT, Diffusion, JointDenoiser


def file_sha256(path):
    digest = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b''):
            digest.update(block)
    return digest.hexdigest()


def load_policy(checkpoint_path, normalizer_path, device='cpu', manifest_path=None,
                allow_legacy=False, allow_smoke=False):
    checkpoint = torch.load(checkpoint_path, map_location=device, weights_only=False)
    kind = checkpoint.get('format')
    legacy = kind in ('zkydp_joint_v1', 'overfit_smoke_only')
    smoke = kind in (SMOKE_FORMAT, 'overfit_smoke_only')
    if kind not in (POLICY_FORMAT, SMOKE_FORMAT, 'zkydp_joint_v1', 'overfit_smoke_only'):
        raise ValueError('Unknown or unsupported checkpoint format')
    if legacy and not allow_legacy:
        raise ValueError('Legacy checkpoint requires explicit allow_legacy; do not change its noise schedule')
    if smoke and not allow_smoke:
        raise ValueError('A single-batch smoke model is not a trained policy')
    if checkpoint.get('normalizer_sha256') != file_sha256(normalizer_path):
        raise ValueError('Checkpoint normalizer hash mismatch')
    if manifest_path is not None and checkpoint.get('manifest_sha256') != file_sha256(manifest_path):
        raise ValueError('Checkpoint manifest hash mismatch')
    config = checkpoint.get('diffusion')
    if legacy:
        if config not in (None, {'schedule': 'linear_100_v1', 'num_steps': 100}):
            raise ValueError('Legacy checkpoint has contradictory diffusion metadata')
        config = {'schedule': 'linear_100_v1', 'num_steps': 100}
    elif config != {'schedule': DIFFUSION_SCHEDULE, 'num_steps': 100}:
        raise ValueError('v2 checkpoint must declare its zero-SNR training schedule')
    model = JointDenoiser(**checkpoint.get('model_config', {})).to(device).eval()
    weights = checkpoint.get('model') if smoke else checkpoint.get('ema')
    if not weights or not all(torch.isfinite(value).all().item() for value in weights.values()):
        raise ValueError('Missing or non-finite EMA/model weights')
    model.load_state_dict(weights, strict=True)
    model.requires_grad_(False)
    diffusion = Diffusion(torch.device(device), **config)
    info = {'format': kind, 'legacy_diagnostic': legacy, 'smoke_only': smoke,
            'step': checkpoint.get('step'), 'seed': checkpoint.get('seed'),
            'best_val_action': checkpoint.get('best_val_action'),
            'diffusion': config, 'checkpoint_sha256': file_sha256(checkpoint_path),
            'manifest_sha256': checkpoint.get('manifest_sha256'),
            'normalizer_sha256': checkpoint.get('normalizer_sha256')}
    return model, diffusion, info
