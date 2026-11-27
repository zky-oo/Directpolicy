"""HDF5 -> causal supervised samples, with episode/terrain-seed isolation.

Both recording v1 and v2 are supported. Files are opened inside __getitem__,
so DataLoader workers never inherit live HDF5 handles.
"""
from __future__ import annotations

import argparse
from collections import defaultdict
import hashlib
import json
from pathlib import Path

import h5py
import numpy as np
import torch
from torch.utils.data import Dataset

if __package__:
    from .recording_math import quaternion_matrix, rotation_6d
else:
    from recording_math import quaternion_matrix, rotation_6d


def json_attr(attrs, key):
    value = attrs[key]
    return json.loads(value) if isinstance(value, str) else value


def usable_anchors(f, policy='recorded'):
    key = 'valid' if policy == 'route_v2_from_legacy' else 'train_window_valid'
    anchors = np.flatnonzero(f[key][:])
    inside = (anchors >= 9) & (anchors+20 < len(f['state']))
    if policy == 'recorded' and not inside.all():
        raise ValueError('Recorded training window violates history/future boundaries')
    return anchors[inside]


def build_manifest(root, destination, require_crossed=True, rescore_legacy=False):
    root = Path(root).resolve()
    episodes = []
    ids = set()
    split_seeds = defaultdict(set)
    geometry = defaultdict(set)
    material_sets = defaultdict(set)
    for path in sorted(root.rglob('episode_*.h5')):
        with h5py.File(path, 'r') as f:
            attrs = f.attrs
            if bool(attrs.get('smoke', False)):
                continue
            schema = str(attrs['schema_version'])
            if schema not in ['rpl_teacher_recording_v1', 'rpl_teacher_recording_v2']:
                raise ValueError('Unsupported schema '+schema)
            episode_id = str(attrs['episode_id'])
            if episode_id in ids:
                raise ValueError('Duplicate episode_id '+episode_id)
            ids.add(episode_id)
            split = str(attrs['split'])
            seed = int(attrs['terrain_seed'])
            split_seeds[split].add(seed)
            terrain = str(attrs['terrain_type'])
            static = float(attrs['friction_static'])
            dynamic = float(attrs['friction_dynamic'])
            key = (terrain, seed)
            material_sets[key].add((round(static, 6), round(dynamic, 6)))
            geometry_hash = str(attrs.get('terrain_geometry_sha256',''))
            if 'terrain_geometry_sha256' in attrs:
                geometry[key].add(geometry_hash)
            source_qualified = bool(attrs['success'])
            qualified = source_qualified
            label_policy = 'recorded'
            if schema.endswith('_v1') and rescore_legacy:
                positions = f['root_pos'][:]
                crossed = (positions[:,0]-positions[0,0] >= 6.) & (np.abs(positions[:,1]-positions[0,1]) <= 3.5)
                final_crossed = float(attrs['distance_m']) >= 6. and abs(float(positions[-1,1]-positions[0,1])) <= 3.5
                qualified = bool((crossed.any() or final_crossed) and len(positions)==1000
                                 and str(attrs['termination_reason'])=='recording_horizon'
                                 and float(attrs['joint_limit_excess_rad']) <= np.deg2rad(10))
                label_policy = 'route_v2_from_legacy'
            anchors = usable_anchors(f, label_policy) if qualified else np.array([],dtype=int)
            episodes.append(dict(path=str(path), episode_id=episode_id, schema=schema,
                                 split=split, terrain_seed=seed, terrain=terrain,
                                 terrain_level=int(attrs['terrain_level']),
                                 terrain_geometry_sha256=geometry_hash,
                                 friction_static=static, friction_dynamic=dynamic,
                                 qualified=qualified, source_qualified=source_qualified,
                                 label_policy=label_policy, frames=int(attrs['length']),
                                 train_windows=len(anchors),
                                 sha256=hashlib.sha256(path.read_bytes()).hexdigest()))
    if not episodes:
        raise ValueError('No completed episodes')
    for left, right in [('train', 'val'), ('train', 'test'), ('val', 'test')]:
        if split_seeds[left] & split_seeds[right]:
            raise ValueError('Terrain-seed leakage between '+left+' and '+right)
    if require_crossed:
        if set(split_seeds) != {'train', 'val', 'test'} or any(not values for values in split_seeds.values()):
            raise ValueError('Crossed dataset needs train/val/test')
        for key, materials in material_sets.items():
            if len(materials) != 5 or len(geometry[key]) != 1:
                raise ValueError('Incomplete or unmatched seed x friction block '+str(key))
        all_seeds = set().union(*split_seeds.values())
        for seed in all_seeds:
            for terrain in ['stairs_up','stairs_down','slopes','stepping_stones_columns']:
                if (terrain, seed) not in material_sets:
                    raise ValueError('Missing terrain/seed block')
        ranges = {'train': (0,999), 'val': (1000,1099), 'test': (1100,1199)}
        for split, seeds in split_seeds.items():
            lo, hi = ranges[split]
            if any(not lo <= seed <= hi for seed in seeds):
                raise ValueError('Seed outside declared split range')
        for terrain in ['stairs_up','stairs_down','slopes','stepping_stones_columns']:
            split_hashes = {split: {r['terrain_geometry_sha256'] for r in episodes
                                   if r['split']==split and r['terrain']==terrain}
                            for split in ['train','val','test']}
            for left, right in [('train','val'),('train','test'),('val','test')]:
                if split_hashes[left] & split_hashes[right]:
                    raise ValueError('Identical terrain geometry crosses split boundary')
    result = dict(schema='teacher_dataset_manifest_v2', episodes=episodes,
                  future_offset_steps=1, history=10, horizon=20,
                  target_frame='current-root heading frame, current root origin',
                  split_seeds={key: sorted(values) for key, values in split_seeds.items()},
                  crossed_geometry_verified=require_crossed,
                  rescore_legacy=rescore_legacy,
                  heldout_scene_ids=[r['episode_id'] for r in episodes if r['split'] in ['val','test']])
    Path(destination).write_text(json.dumps(result, indent=2))
    return result


def future_target(f, anchor, horizon=20):
    """Post-action states s[t+1:t+H+1], in the heading frame at s[t]."""
    start, stop = anchor+1, anchor+horizon+1
    origin = f['root_pos'][anchor].astype(np.float64)
    rotation = quaternion_matrix(f['root_rot'][anchor])
    yaw = np.arctan2(rotation[1, 0], rotation[0, 0])
    c, s = np.cos(yaw), np.sin(yaw)
    heading = np.array([[c, -s, 0], [s, c, 0], [0, 0, 1.]])
    inverse = heading.T
    body_pos = (f['body_pos'][start:stop]-origin) @ heading
    body_vel = f['body_lin_vel'][start:stop] @ heading
    root_pos = (f['root_pos'][start:stop]-origin) @ heading
    root_rot = inverse @ quaternion_matrix(f['root_rot'][start:stop])
    root_omega = f['root_ang_vel'][start:stop] @ heading
    foot6d = f['foot_sole_rot'][start:stop]
    col1, col2 = foot6d[..., :3], foot6d[..., 3:]
    col1 = col1/np.linalg.norm(col1, axis=-1, keepdims=True)
    col2 = col2-col1*np.sum(col1*col2, axis=-1, keepdims=True)
    col2 = col2/np.linalg.norm(col2, axis=-1, keepdims=True)
    foot_rotation = np.stack([col1, col2, np.cross(col1, col2)], axis=-1)
    foot_local = inverse @ foot_rotation
    target = np.concatenate([
        body_pos.reshape(horizon, 90), body_vel.reshape(horizon, 90), root_pos,
        rotation_6d(root_rot), root_omega, f['foot_contact'][start:stop],
        rotation_6d(foot_local).reshape(horizon, 12),
    ], axis=1).astype(np.float32)
    if target.shape != (horizon, 208) or not np.isfinite(target).all():
        raise ValueError('Invalid future target')
    return target


class TeacherDataset(Dataset):
    def __init__(self, manifest, split='train', normalizer=None, velocity_dropout=.2,
                 velocity_commands_only=False):
        self.manifest = json.loads(Path(manifest).read_text()) if isinstance(manifest, (str, Path)) else manifest
        if self.manifest.get('future_offset_steps') != 1:
            raise ValueError('This dataset requires post-action future offset1')
        self.split = split
        self.velocity_commands_only = velocity_commands_only
        self.velocity_dropout = float(velocity_dropout) if split == 'train' else 0.
        if not 0 <= self.velocity_dropout <= 1:
            raise ValueError('Invalid velocity dropout probability')
        self.normalizer = json.loads(Path(normalizer).read_text()) if isinstance(normalizer, (str, Path)) else normalizer
        if self.normalizer is not None:
            if self.normalizer['fit_split'] != 'train':
                raise ValueError('Normalizer was not fitted on train')
            if self.normalizer.get('future_offset_steps') != 1:
                raise ValueError('Normalizer future timing differs from dataset')
            if set(self.normalizer['fit_seeds']) != set(self.manifest['split_seeds']['train']):
                raise ValueError('Normalizer train seeds differ from manifest')
            expected_ids = {r['episode_id'] for r in self.manifest['episodes'] if r['split']=='train' and r['qualified'] and r['train_windows']>0}
            if set(self.normalizer['fit_episode_ids']) != expected_ids:
                raise ValueError('Normalizer episodes differ from qualified training episodes')
        self.episodes = []
        self.anchors = []
        self.counts = []
        self.joint_names = None
        self.body_names = None
        self.default_joint_pos = None
        self.action_scales = None
        for episode in self.manifest['episodes']:
            if episode['split'] != split or not episode['qualified']:
                continue
            with h5py.File(episode['path'], 'r') as f:
                if bool(f.attrs['success']) != bool(episode.get('source_qualified',episode['qualified'])):
                    raise ValueError('Manifest qualification differs from HDF5')
                if self.velocity_commands_only:
                    command = f['command'][:]
                    zero_velocity = (command[:, :3] == 0.).all(axis=1)
                    if not np.array_equal(command[:, 3], zero_velocity) or np.any(command[:, 4] != 0.):
                        raise ValueError('Three-dimensional commands require zero-derived stance and zero height delta')
                joint_names = json_attr(f.attrs, 'joint_names')
                body_names = json_attr(f.attrs, 'body_names')
                if self.joint_names is None:
                    self.joint_names, self.body_names = joint_names, body_names
                    self.default_joint_pos = np.asarray(json_attr(f.attrs,'default_joint_pos'),np.float32)
                    self.action_scales = np.asarray(json_attr(f.attrs,'action_scales'),np.float32)
                    if np.any(self.action_scales <= 0):
                        raise ValueError('This position-action adapter requires positive scales')
                if self.joint_names != joint_names or self.body_names != body_names:
                    raise ValueError('Inconsistent joint/body order')
                if not np.array_equal(self.default_joint_pos,np.asarray(json_attr(f.attrs,'default_joint_pos'),np.float32)) or not np.array_equal(self.action_scales,np.asarray(json_attr(f.attrs,'action_scales'),np.float32)):
                    raise ValueError('Different action controller profiles require separate datasets')
                anchors = usable_anchors(f, episode.get('label_policy','recorded'))
                indices = f['depth_selected_indices'][:][anchors]
                if np.any(indices < 0) or np.any(indices >= len(f['depth'])):
                    raise ValueError('Invalid depth index in a training window')
                if np.any(anchors < 9) or np.any(anchors+20 >= len(f['state'])):
                    raise ValueError('History/future boundary violation')
                if len(anchors):
                    self.episodes.append(episode)
                    self.anchors.append(anchors)
                    self.counts.append(len(anchors))
        self.cumulative = np.cumsum(self.counts)
        if not len(self.cumulative):
            raise ValueError('No qualified windows for split '+split)

    def __len__(self):
        return int(self.cumulative[-1])

    def _normalize(self, name, values):
        if self.normalizer is None:
            return values
        stats = self.normalizer['fields'][name]
        return ((values-np.asarray(stats['mean'], np.float32))/np.asarray(stats['std'], np.float32)).astype(np.float32)

    def decode_action(self, values):
        """Recover absolute PD targets from the model's normalized output."""
        if self.normalizer is None:
            return values
        stats = self.normalizer['fields']['action']
        mean = torch.as_tensor(stats['mean'],device=values.device,dtype=values.dtype)
        std = torch.as_tensor(stats['std'],device=values.device,dtype=values.dtype)
        return values*std+mean

    def to_native_actions(self, absolute_targets):
        """Adapt absolute targets to the original RPL normalized-delta API."""
        defaults = torch.as_tensor(self.default_joint_pos,device=absolute_targets.device,dtype=absolute_targets.dtype)
        scales = torch.as_tensor(self.action_scales,device=absolute_targets.device,dtype=absolute_targets.dtype)
        return ((absolute_targets-defaults)/scales).clamp(-100,100)

    def __getitem__(self, index):
        if index < 0 or index >= len(self):
            raise IndexError(index)
        episode_index = int(np.searchsorted(self.cumulative, index, side='right'))
        offset = 0 if episode_index == 0 else int(self.cumulative[episode_index-1])
        anchor = int(self.anchors[episode_index][index-offset])
        episode = self.episodes[episode_index]
        with h5py.File(episode['path'], 'r') as f:
            indices = f['depth_selected_indices'][anchor]
            if np.any(indices < 0) or np.any(indices >= len(f['depth'])):
                raise ValueError('Depth indices must be checked before HDF5 indexing')
            if np.any(np.diff(indices) <= 0):
                raise ValueError('Selected depth frames must be unique and chronological')
            now = float(f['time'][anchor])
            captured = f['depth_time'][:][indices]
            available = f['depth_available_time'][:][indices]
            ages = f['depth_selected_age'][anchor].astype(np.float32)
            if np.any(available > now+1e-6) or not np.allclose(ages, now-captured, atol=3e-6, rtol=0):
                raise ValueError('Noncausal or inconsistent depth ages')
            state = f['state'][anchor-9:anchor+1].copy()
            velocity_valid = f['base_lin_vel_valid'][anchor-9:anchor+1].astype(bool)
            measured_input = f['base_lin_vel'][anchor-9:anchor+1]
            if not np.array_equal(state[:, 61:64], measured_input):
                raise ValueError('Wrong base velocity mapping')
            state[~velocity_valid, 61:64] = 0
            dropped = bool(self.velocity_dropout and torch.rand(()).item() < self.velocity_dropout)
            if dropped:
                state[:, 61:64] = 0
                velocity_valid[:] = False
            command = f['command'][anchor-9:anchor+1].astype(np.float32)
            action = f['action'][anchor:anchor+20].astype(np.float32)
            raw = f['action_raw'][anchor:anchor+20]
            defaults = np.asarray(json_attr(f.attrs, 'default_joint_pos'))
            scales = np.asarray(json_attr(f.attrs, 'action_scales'))
            clip = float(f.attrs.get('raw_action_clip_value', 100.))
            expected = defaults+scales*np.clip(raw, -clip, clip)
            if not np.allclose(action, expected, atol=1e-5, rtol=0):
                raise ValueError('Action target formula differs from recording contract')
            depth = f['depth'][indices].astype(np.float32)/1000
            mask = f['depth_valid'][indices].astype(np.float32)
            target = future_target(f, anchor)
        command = self._normalize('command', command)
        if self.velocity_commands_only:
            command = command[:, :3]
        obs = dict(state=self._normalize('state', state), command=command,
                   depth=((depth-1.05)/.95)[:, None], depth_valid=mask[:, None], depth_age=ages,
                   base_velocity_valid=velocity_valid)
        obs = {key: torch.from_numpy(np.ascontiguousarray(value)) for key, value in obs.items()}
        return dict(obs=obs, action=torch.from_numpy(self._normalize('action', action)),
                    future_state=torch.from_numpy(self._normalize('future_state', target)),
                    quality=torch.tensor(mask.mean(axis=(1,2)), dtype=torch.float32),
                    velocity_dropped=torch.tensor(dropped), anchor=torch.tensor(anchor),
                    episode_id=episode['episode_id'], terrain_seed=episode['terrain_seed'])


def fit_normalizer(manifest, output, stride=20):
    dataset = TeacherDataset(manifest, split='train', velocity_dropout=0.)
    totals = {}
    squares = {}
    counts = {}
    for episode, anchors in zip(dataset.episodes, dataset.anchors):
        with h5py.File(episode['path'], 'r') as f:
            batches = {'state': f['state'][:], 'command': f['command'][:], 'action': f['action'][:]}
            future = [future_target(f, int(t)) for t in anchors[::stride]]
            batches['future_state'] = np.concatenate(future, axis=0)
            for key, values in batches.items():
                values = values.astype(np.float64)
                totals[key] = totals.get(key, 0)+values.sum(axis=0)
                squares[key] = squares.get(key, 0)+(values*values).sum(axis=0)
                counts[key] = counts.get(key, 0)+len(values)
    fields = {}
    for key in totals:
        mean = totals[key]/counts[key]
        variance = np.maximum(squares[key]/counts[key]-mean*mean, 0)
        std = np.sqrt(variance)
        std[std < 1e-5] = 1.
        if key == 'future_state':
            mean[192:196] = 0
            std[192:196] = 1
        fields[key] = dict(mean=mean.tolist(), std=std.tolist(), count=counts[key])
    result = dict(fit_split='train', fit_seeds=dataset.manifest['split_seeds']['train'],
                  future_offset_steps=1, fields=fields,
                  fit_episode_ids=[episode['episode_id'] for episode in dataset.episodes])
    Path(output).write_text(json.dumps(result, indent=2))
    return result


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--root', type=Path, required=True)
    parser.add_argument('--manifest', type=Path, required=True)
    parser.add_argument('--normalizer', type=Path, required=True)
    parser.add_argument('--legacy', action='store_true')
    args = parser.parse_args()
    build_manifest(args.root, args.manifest, require_crossed=not args.legacy, rescore_legacy=args.legacy)
    fit_normalizer(args.manifest, args.normalizer)
    print('DATASET_READY', args.manifest, flush=True)
