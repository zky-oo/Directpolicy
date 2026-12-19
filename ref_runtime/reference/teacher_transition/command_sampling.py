"""Balance numeric velocity commands without adding labels to observations."""
from collections import defaultdict

import h5py
import numpy as np
import torch
from torch.utils.data import DataLoader, WeightedRandomSampler


def velocity_segments(commands):
    changes = np.flatnonzero(np.any(commands[1:, :3] != commands[:-1, :3], axis=1)) + 1
    boundaries = [0, *changes.tolist(), len(commands)]
    for start, end in zip(boundaries[:-1], boundaries[1:]):
        yield start, end, tuple(float(value) for value in commands[start, :3])


def command_weights(dataset, balanced_fraction=.8, transition_fraction=.25):
    if dataset.split != 'train':
        raise ValueError('Command weighting is for training only')
    if not (0 <= balanced_fraction <= 1 and 0 <= transition_fraction < 1):
        raise ValueError('Invalid command/transition sampling fraction')
    groups = defaultdict(lambda: defaultdict(list))
    entries = defaultdict(lambda: defaultdict(list))
    offset = 0
    for episode, anchors in zip(dataset.episodes, dataset.anchors):
        with h5py.File(episode['path'], 'r') as f:
            command = f['command'][:, :3]
        friction = (round(episode['friction_static'], 6), round(episode['friction_dynamic'], 6))
        entry_step = episode.get('transition_entry_step')
        for start, end, target in velocity_segments(command):
            lo, hi = np.searchsorted(anchors, [start, end])
            if lo == hi:
                continue
            if anchors[hi-1] + 20 > end:
                raise ValueError(f'Action horizon sees a later command in {episode["episode_id"]}')
            groups[target][friction].append(slice(offset+lo, offset+hi))
            if entry_step is not None:
                left = max(lo, int(np.searchsorted(anchors, entry_step-100)))
                right = min(hi, int(np.searchsorted(anchors, entry_step+50)))
                if right > left:
                    entries[target][friction].append(slice(offset+left, offset+right))
        offset += len(anchors)
    if not groups or offset != len(dataset):
        raise ValueError('No complete command groups')

    weights = np.full(len(dataset), (1.-balanced_fraction)/len(dataset), dtype=np.float64)
    for target, materials in groups.items():
        for friction, segments in materials.items():
            mass = balanced_fraction / (len(groups)*len(materials))
            transition = entries[target][friction]
            reserve = transition_fraction if transition else 0.
            for selected in segments:
                weights[selected] += mass*(1.-reserve) / (len(segments)*(selected.stop-selected.start))
            for selected in transition:
                weights[selected] += mass*reserve / (len(transition)*(selected.stop-selected.start))
    if not np.isclose(weights.sum(), 1.) or not (weights > 0).all():
        raise ValueError('Command weights do not cover the dataset')
    return weights, groups, entries


def build_mixed_loader(dataset, batch_size=8, num_workers=2, seed=52017,
                       balanced_fraction=.8, transition_fraction=.25):
    """Use command weights on train and sequential batches on val/test."""
    if dataset.split != 'train':
        return DataLoader(dataset, batch_size=batch_size, num_workers=num_workers, shuffle=False)
    weights, _, _ = command_weights(dataset, balanced_fraction, transition_fraction)
    generator = torch.Generator().manual_seed(seed)
    sampler = WeightedRandomSampler(torch.from_numpy(weights), num_samples=len(dataset),
                                    replacement=True, generator=generator)
    return DataLoader(dataset, batch_size=batch_size, num_workers=num_workers, sampler=sampler)


def load_mixed_profile(profile, split='train'):
    """Open the mixed capture profile from the RPL project root."""
    from pathlib import Path
    import yaml
    from teacher_recording_v2.teacher_dataset import TeacherDataset

    config = yaml.safe_load(Path(profile).read_text())
    dataset = TeacherDataset(split=split, **config['dataset'])
    return build_mixed_loader(dataset, **config['loader'])
