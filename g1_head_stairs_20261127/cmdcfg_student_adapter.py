"""Offline/simulation adapter for the shared 50 Hz StudentAdapter."""
import torch

from policy import ACTION_DIM, CONTINUOUS_DIM, HORIZON
from reference_control import ReferenceControl
from student_adapter import StudentAdapter
from cmdcfg_policy import TwoPassCmdCFG, load_cmdcfg_policy


class _CommandCFGPlanning(StudentAdapter):
    def __init__(self, normalizer, checkpoint, manifest, *, device='cpu', cfg_mode='off', cfg_scale=1.0, **kwargs):
        bundle = load_cmdcfg_policy(checkpoint, normalizer, device, manifest)
        super().__init__(normalizer, checkpoint, manifest, device=device, policy_bundle=bundle, **kwargs)
        self.sampler = TwoPassCmdCFG(self.model, self.diffusion, cfg_mode, cfg_scale).to(self.device).eval()
        self.info.update(command_cfg_mode=cfg_mode, command_cfg_scale=cfg_scale)

    @torch.no_grad()
    def plan(self, obs, command, anchor_delta, diagnostic):
        obs = dict(obs, depth=torch.where(obs['depth_valid'] > 0.5, obs['depth'], 1.0))
        za = torch.randn((self.count, HORIZON, ACTION_DIM), device=self.device, generator=self.generator)
        zs = torch.randn((self.count, HORIZON, CONTINUOUS_DIM), device=self.device, generator=self.generator)
        action, state = self.sampler.denoise(obs, za, zs)
        if not torch.isfinite(action).all() or not torch.isfinite(state).all():
            raise RuntimeError('Nonfinite command-CFG trajectory')
        diagnostic['raw_prediction_costs'] = []
        return action, None


class CommandCFGStudent(ReferenceControl, _CommandCFGPlanning):
    """Fresh command-CFG plans with the shared adjacent-plan fusion."""
