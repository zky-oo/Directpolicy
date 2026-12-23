"""Matched held-out, open-loop two-pass comparison for Step 4B-v3."""
import isaacgym  # before torch
import json

import numpy as np
import torch
from torch.utils.data import DataLoader

from fit_waist_hm_v3 import BASE, CACHE, HERE, NORM, OUTPUT, HeightmapDataset, move, save_json
from heightmap_cmdcfg import TwoPassHeightmapCmdCFG, load_heightmap_cmdcfg_policy
from local_heightmap import DX
from step4_support import space

SEED = 20261208
MAX_WINDOWS_PER_EPISODE = 16


def fixtures(dataset):
    groups = dict(far_onset=[], step1=[], climb=[])
    start = 0
    with np.load(CACHE / 'dx_to_riser.npz', allow_pickle=False) as distances:
        for row, anchors, end in zip(dataset.episodes, dataset.dataset.anchors, dataset.ends):
            if row['source_group'] in ('far_stairs', 'hm_dagger_far'):
                dx = distances[row['episode_id']][anchors]
                masks = dict(far_onset=dataset.is_far_onset[start:end],
                             step1=(dx >= -.10) & (dx < .65), climb=dx < -.10)
                for tag, mask in masks.items():
                    indices = np.flatnonzero(mask)
                    count = min(len(indices), MAX_WINDOWS_PER_EPISODE)
                    if count:
                        chosen = np.linspace(0, len(indices) - 1, count, dtype=int)
                        groups[tag].extend((row['episode_id'], int(start + i)) for i in indices[chosen])
            start = end
    assert all(groups.values())
    return groups


def shift_forward(hm):
    assert np.isclose(DX, .05)
    # Move all four channels one forward cell and mark the exposed row unknown.
    shifted = torch.zeros_like(hm)
    shifted[:, :, 1:] = hm[:, :, :-1]
    return shifted


@torch.inference_mode()
def evaluate(checkpoint, norm, dataset, groups):
    model, diffusion, info = load_heightmap_cmdcfg_policy(
        checkpoint, NORM, 'cuda', checkpoint.parent / 'training_manifest.json')
    policy = TwoPassHeightmapCmdCFG(model, diffusion, 'off', 1.).cuda().eval()
    action_std = torch.tensor(norm['fields']['action']['std'], device='cuda')
    results = {}
    for tag, rows in groups.items():
        rng = torch.Generator(device='cuda').manual_seed(SEED)
        errors = []
        normalized_deltas = []
        loader = DataLoader(dataset, batch_sampler=[
            [index for _, index in rows[i:i + 16]] for i in range(0, len(rows), 16)])
        for raw in loader:
            batch = move(raw)
            obs, target = batch['obs'], batch['action']
            a = torch.randn(target.shape, generator=rng, device='cuda')
            s = torch.randn((*target.shape[:2], model.state_in.in_features),
                            generator=rng, device='cuda')
            clean = policy.denoise(obs, a, s)[0][:, 0]
            if tag == 'far_onset':
                errors.append(((clean - target[:, 0]) * action_std)[:, [3, 9]].square())
            else:
                shifted = dict(obs, heightmap=shift_forward(obs['heightmap']))
                delta = policy.denoise(shifted, a, s)[0][:, 0, :12] - clean[:, :12]
                errors.append((delta * action_std[:12]).norm(dim=-1))
                normalized_deltas.append(delta.norm(dim=-1))
        metrics = dict(windows=len(rows), episodes=len({episode for episode, _ in rows}))
        values = torch.cat(errors)
        if tag == 'far_onset':
            metrics['k_rmse_rad'] = values.mean().sqrt().item()
        else:
            metrics['hm_shift_5cm_leg_l2_rad'] = values.mean().item()
            metrics['hm_shift_5cm_leg_l2_normalized'] = torch.cat(normalized_deltas).mean().item()
        results[tag] = metrics
    return dict(checkpoint_sha256=info['checkpoint_sha256'], groups=results)


def main():
    space()
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    norm = json.loads(NORM.read_text())
    dataset = HeightmapDataset('val', norm)
    groups = fixtures(dataset)
    report = dict(mode='off', seed=SEED, prediction_horizon_tick=1,
                  max_windows_per_episode=MAX_WINDOWS_PER_EPISODE, forward_shift_m=.05,
                  frames={tag: [index for _, index in rows] for tag, rows in groups.items()},
                  v1b=evaluate(BASE, norm, dataset, groups),
                  v3=evaluate(OUTPUT / 'student_final.pt', norm, dataset, groups))
    save_json(HERE / 'waist_hm_v3_open_loop_probe.json', report)
    print(json.dumps({key: report[key] for key in ('v1b', 'v3')}, allow_nan=False), flush=True)
    space()


if __name__ == '__main__':
    main()
