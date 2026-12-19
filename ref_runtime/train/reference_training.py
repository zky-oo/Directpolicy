"""Teacher references and deployment-matched, adjacent-window supervision."""

from bisect import bisect_right
from collections import Counter

import h5py
import numpy as np
import torch
from torch.nn import functional as F
from torch.utils.data import Dataset, default_collate

from policy import CONTINUOUS_DIM, HISTORY, UPPER_REFERENCE_DIM
from reference_control import OVERLAP_STEPS, fuse_actions
from restore_upper_reference import FIELD


class ReferenceWindows(Dataset):
    def __init__(self, dataset, sidecar):
        self.dataset = dataset
        self.sidecar = sidecar
        self.direct = []
        self.keys = []
        self.coverage = Counter()
        with h5py.File(sidecar, 'r') as references:
            for row in dataset.episodes:
                digest = row.get('source_sha256', '')
                with h5py.File(row['path'], 'r') as episode:
                    direct = FIELD in episode
                    reference = episode[FIELD] if direct else references.get(digest)
                    if reference is not None and reference.shape != (len(episode['state']), UPPER_REFERENCE_DIM):
                        raise ValueError(f"Reference and state lengths differ in {row['episode_id']}")
                self.direct.append(direct)
                self.keys.append(digest if not direct and reference is not None else None)
                terrain = 'flat' if row['terrain_level'] == 0 else row['terrain']
                self.coverage[(terrain, reference is not None)] += 1
        missing_flat = self.coverage.get(('flat', False), 0)
        if missing_flat:
            raise ValueError(f'Missing reference for {missing_flat} flat episodes')
        self.episodes = dataset.episodes
        self.counts = dataset.counts
        self.ends = np.cumsum(dataset.counts).tolist()

    def __len__(self):
        return len(self.dataset)

    def decode_action(self, action):
        return self.dataset.decode_action(action)

    def flat_transition_indices(self):
        indices = []
        for episode, row in enumerate(self.episodes):
            if row['terrain_level'] != 0:
                continue
            start = self.ends[episode-1] if episode else 0
            anchors = self.dataset.anchors[episode]
            with h5py.File(row['path'], 'r') as f:
                command = f['command'][:, :3]
            changes = np.flatnonzero(np.any(command[1:] != command[:-1], axis=1))+1
            for edge in np.r_[0, changes]:
                for tick in (edge, edge+5, edge+25, edge+110):
                    pos = np.searchsorted(anchors, tick)
                    if pos < len(anchors) and anchors[pos] == tick:
                        indices.append(start + int(pos))
        return indices

    def __getitem__(self, item):
        index, pair = item if isinstance(item, tuple) else (item, False)
        episode = bisect_right(self.ends, index)
        offset = index - (self.ends[episode-1] if episode else 0)
        anchor = int(self.dataset.anchors[episode][offset])
        next_exists = (pair and offset+1 < self.counts[episode]
                       and self.dataset.anchors[episode][offset+1] == anchor+1)
        batch = self.dataset[index]
        end = anchor + 1 + int(next_exists)
        reference = np.zeros((end-anchor+HISTORY-1, UPPER_REFERENCE_DIM+1), dtype=np.float32)
        history = slice(anchor-HISTORY+1, end)
        if self.direct[episode]:
            with h5py.File(self.episodes[episode]['path'], 'r') as f:
                reference[:, :-1] = f[FIELD][history]
            reference[:, -1] = 1
        elif self.keys[episode] is not None:
            with h5py.File(self.sidecar, 'r') as f:
                reference[:, :-1] = f[self.keys[episode]][history]
            reference[:, -1] = 1
        if not np.isfinite(reference).all():
            raise ValueError('Invalid reference history')
        batch['obs']['upper_reference'] = torch.from_numpy(reference[:HISTORY].copy())
        following = None
        if next_exists:
            following = self.dataset[index+1]
            if torch.equal(batch['obs']['command'][-1], following['obs']['command'][-1]):
                following['obs']['upper_reference'] = torch.from_numpy(reference[1:].copy())
            else:
                following = None
        return (batch, following) if isinstance(item, tuple) else batch


def collate_pairs(items):
    current = default_collate([sample for sample, _ in items])
    selected = [(i, following) for i, (_, following) in enumerate(items) if following is not None]
    if not selected:
        return current, None, None
    indices, following = zip(*selected)
    return current, torch.tensor(indices), default_collate(following)


def move_reference_batch(raw, device, move_batch):
    batch = move_batch(raw, device)
    batch['obs']['upper_reference'] = raw['obs']['upper_reference'].to(device, non_blocking=True)
    return batch


def two_pass_predictions(model, diffusion, obs, shape):
    device = obs['state'].device
    high = torch.full(shape, diffusion.num_steps-1, dtype=torch.long, device=device)
    mid = high - diffusion.num_steps//2
    action = torch.randn((*shape, 29), device=device)
    state = torch.randn((*shape, CONTINUOUS_DIM), device=device)
    depth = model.encode_depth(obs)
    with torch.no_grad():
        a0, s0, _ = model(obs, action, state, high, high, depth_condition=depth.detach())
        action = diffusion.ddim_step(action, a0.float(), high, mid)
        state = diffusion.ddim_step(state, s0.float(), high, mid)
    return model(obs, action, state, mid, mid, depth_condition=depth)[0].float()


def adjacent_loss(model, diffusion, current, indices, following):
    obs = {k: torch.cat((value[indices], following['obs'][k])) for k, value in current['obs'].items()}
    target = torch.cat((current['action'][indices], following['action']))
    predictions = two_pass_predictions(model, diffusion, obs, target.shape[:2])
    prev, next_plan = predictions.chunk(2)
    earlier = prev[:, 1:OVERLAP_STEPS+1]
    later = next_plan[:, :OVERLAP_STEPS]
    # Both predictions use labels at exactly the same real control ticks.
    target_now = following['action'][:, :OVERLAP_STEPS].float()
    prediction = predictions[:, :OVERLAP_STEPS+1]
    reconstruction = F.mse_loss(prediction, target[:, :OVERLAP_STEPS+1].float())
    consistency = F.mse_loss(earlier, later)
    executed = F.mse_loss(fuse_actions(earlier, later), target_now)
    return reconstruction + consistency + executed, consistency.detach()
