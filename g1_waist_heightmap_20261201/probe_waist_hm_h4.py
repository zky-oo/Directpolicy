"""Matched held-out, open-loop two-pass comparison of the v1b and H=4 EMA checkpoints."""
import isaacgym  # before torch
import json
from functools import partial

import numpy as np
import torch
from torch.utils.data import DataLoader

from fit_waist_hm_h4 import BASE, CACHE, HERE, NORM, OUTPUT, HeightmapDataset, move, save_json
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
            if row['source_group'] == 'far_stairs':
                dx = distances[row['episode_id']][anchors]
                masks = dict(far_onset=(anchors >= 15) & (anchors <= 75),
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


def record_attention(layer, history_window, samples, attention, inputs):
    query, key, value = inputs[:3]
    assert key.shape[1] == history_window + 60
    _, weights = attention.forward(query, key, value, need_weights=True, average_attn_weights=False)
    mass = weights[..., history_window:].sum(dim=-1)
    samples[layer].append(mass.mean(dim=(1, 2)).cpu())


@torch.inference_mode()
def evaluate(checkpoint, norm, dataset, groups):
    model, diffusion, info = load_heightmap_cmdcfg_policy(
        checkpoint, NORM, 'cuda', checkpoint.parent / 'training_manifest.json')
    policy = TwoPassHeightmapCmdCFG(model, diffusion, 'off', 1.).cuda().eval()
    action_std = torch.tensor(norm['fields']['action']['std'], device='cuda')
    assert len(model.transformer.layers) == 6
    results = {}
    attention_by_group = {}
    for tag, rows in groups.items():
        rng = torch.Generator(device='cuda').manual_seed(SEED)
        errors = []
        samples = [[] for _ in model.transformer.layers]
        normalized_deltas = []
        loader = DataLoader(dataset, batch_sampler=[
            [index for _, index in rows[i:i + 16]] for i in range(0, len(rows), 16)])
        for raw in loader:
            batch = move(raw)
            obs, target = batch['obs'], batch['action']
            a = torch.randn(target.shape, generator=rng, device='cuda')
            s = torch.randn((*target.shape[:2], model.state_in.in_features),
                            generator=rng, device='cuda')
            hooks = [layer.multihead_attn.register_forward_pre_hook(
                partial(record_attention, index, model.history_window, samples))
                for index, layer in enumerate(model.transformer.layers)]
            try:
                clean = policy.denoise(obs, a, s)[0][:, 0]
            finally:
                for hook in hooks:
                    hook.remove()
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
        assert all(sum(item.numel() for item in layer) == 2 * len(rows) for layer in samples)
        attention_by_group[tag] = samples
        metrics['hm_attn_mass'] = [torch.cat(layer).mean().item() for layer in samples]
        results[tag] = metrics
    overall = [torch.cat([item for samples in attention_by_group.values()
                          for item in samples[layer]]).mean().item()
               for layer in range(len(model.transformer.layers))]
    return dict(checkpoint_sha256=info['checkpoint_sha256'], history_window=model.history_window,
                groups=results, hm_attn_mass=overall)


def main():
    space()
    torch.backends.mha.set_fastpath_enabled(False)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    norm = json.loads(NORM.read_text())
    dataset = HeightmapDataset('val', norm)
    groups = fixtures(dataset)
    report = dict(mode='off', seed=SEED, prediction_horizon_tick=1,
                  max_windows_per_episode=MAX_WINDOWS_PER_EPISODE, forward_shift_m=.05,
                  attention_reduction='Mean unshifted heightmap mass over both denoising passes, all heads and queries, and sampled windows, layers 0–5.',
                  knee_action_indices=[3, 9],
                  frames={tag: [index for _, index in rows] for tag, rows in groups.items()},
                  v1b=evaluate(BASE, norm, dataset, groups),
                  h4=evaluate(OUTPUT / 'student_final.pt', norm, dataset, groups))
    save_json(HERE / 'waist_hm_h4_open_loop_probe.json', report)
    print(json.dumps({key: report[key] for key in ('v1b', 'h4')}, allow_nan=False), flush=True)
    space()


if __name__ == '__main__':
    main()
