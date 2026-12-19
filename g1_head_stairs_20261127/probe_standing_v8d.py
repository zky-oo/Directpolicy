"""Matched four-seed first-action probe for the v6 and v8d EMA policies."""
import numpy as np
import torch

from cmdcfg_policy import TwoPassCmdCFG, with_command_valid
from cmdcfg_v3 import TwoPassCmdCFGv3
from eval_stairs_v8c_cmdcfg import standing_observation
from fit_head_stairs_v8_cmdcfg import noise

SEEDS = (1000, 1001, 1002, 1003)
SPEEDS = (0., .35, .50)


def standing_fixture(norm):
    obs, source = standing_observation(norm)
    if source['tick'] != 49:
        raise ValueError(f"Expected standing tick 49, got {source['tick']}")
    device = obs['state'].device
    arguments = [noise(1, device, torch.Generator(device=device).manual_seed(seed)) for seed in SEEDS]
    return obs, source, arguments


@torch.inference_mode()
def standing_actions(model, diffusion, fixture, stats, include_null=False):
    obs, _, arguments = fixture
    device = obs['state'].device
    off = TwoPassCmdCFGv3(model, diffusion).to(device).eval()
    # The legacy off sampler forwards explicit flags, so both passes use the null branch.
    null = TwoPassCmdCFG(model, diffusion).to(device).eval() if include_null else None
    cmd_mean, cmd_std = (np.asarray(stats['command'][key][:3], np.float32) for key in ('mean', 'std'))
    act_mean, act_std = (np.asarray(stats['action'][key], np.float32) for key in ('mean', 'std'))
    result = {'off': {}}
    if include_null:
        result['null'] = {}
    for speed in SPEEDS:
        raw_cmd = np.array([speed, 0., 0.], dtype=np.float32)
        command = torch.from_numpy((raw_cmd - cmd_mean) / cmd_std).to(device)
        case = dict(obs, command=command.expand_as(obs['command']).contiguous())
        predictions = [off.denoise(case, *draw)[0][0, 0].cpu().numpy() for draw in arguments]
        result['off'][speed] = (np.asarray(predictions) * act_std + act_mean)[:, :12]
        if null is not None and speed == .35:
            case = with_command_valid(case, False)
            predictions = [null.denoise(case, *draw)[0][0, 0].cpu().numpy() for draw in arguments]
            result['null'][speed] = (np.asarray(predictions) * act_std + act_mean)[:, :12]
    return result


def breakaway_vectors(actions):
    means = {speed: array.mean(axis=0) for speed, array in actions['off'].items()}
    return {speed: means[speed] - means[0.] for speed in SPEEDS[1:]}


def breakaway_norms(actions):
    return {str(speed): float(np.linalg.norm(delta)) for speed, delta in breakaway_vectors(actions).items()}
