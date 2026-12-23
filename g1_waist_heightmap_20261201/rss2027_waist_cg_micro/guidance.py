"""Coherent PredActor guidance with the native waist_v2 conditioning path."""
import inspect
from pathlib import Path

import torch

from cmdcfg_v3 import TwoPassCmdCFGv3
import coherent_velocity_guidance as reference


def observed_update(observer):
    # Observe the exact reference autograd result during the smoke batch only.
    source = inspect.getsource(reference.coherent_update)
    anchor = '        assert torch.isfinite(gradient).all()'
    assert source.count(anchor) == 1
    source = source.replace(anchor, anchor + '\n        observe_gradient(gradient)')
    scope = dict(vars(reference), observe_gradient=observer)
    exec(compile(source, str(Path(reference.__file__)), 'exec'), scope)
    return scope['coherent_update']


class GuidedCmdCFG(TwoPassCmdCFGv3):
    guidance_mode = 'coherent'

    def classifier_guided(self, diffusion, obs, action, state, command, normalizer,
                          guidance_scale, update=reference.coherent_update):
        assert self.mode == 'off' and self.scale == 1.
        assert guidance_scale in (.5, 1.)
        obs = dict(obs, depth=torch.where(obs['depth_valid'] > .5, obs['depth'], 1.))
        obs.pop('command_valid', None)
        features = self.model.encode_depth(obs)
        high = self.high.expand_as(action[..., 0])
        middle = self.middle.expand_as(high)
        a0, s0, _ = self.model(obs, action, state, high, high, depth_condition=features)
        # Only the local rigid motion derivative uses autograd. Keep its arithmetic FP32.
        with torch.autocast(device_type='cuda', enabled=False):
            s0, _ = update(s0, normalizer, command, guidance_scale)
        action = diffusion.ddim_step(action, a0, high, middle)
        state = diffusion.ddim_step(state, s0, high, middle)
        a0, s0, _ = self.model(obs, action, state, middle, middle, depth_condition=features)
        return a0, s0

