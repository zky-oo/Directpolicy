"""Verified waist-D455 episodes, stratified batches and light depth augmentation."""
from collections import Counter, defaultdict
import json
from pathlib import Path

from waist_camera import CAMERA_POSE_SHA, D455_FOV_54x96

import h5py
import numpy as np
import torch

from checkpoint_io import file_sha256
from fit_head_stairs_v7 import stair_phases, windows
from fit_head_stairs_v8c_cmdcfg import flat_profile_phases, training_windows
from fit_head_stairs_v8_cmdcfg import hole_blobs

HERE = Path(__file__).resolve().parent
FOV_PIXELS = int(D455_FOV_54x96.sum())
P_HOLE = .15


def collect_waist_episodes(deploy_ref, include_dagger=False):
    groups = ['flat_turn_dly', 'flat_clean', 'stairs_dly']
    if include_dagger:
        groups.append('waist_dagger')
    rows, excluded = [], Counter()
    for group in groups:
        folders = sorted(path for path in HERE.glob(group + '_8*') if path.is_dir())
        if not folders and group != 'waist_dagger':
            raise ValueError(f'Missing collection group {group}')
        for folder in folders:
            receipts = {Path(row['path']).name: row for row in
                        json.loads((folder / 'recording_summary.json').read_text())['files']}
            paths = sorted(folder.glob('episode_*.h5'))
            if {path.name for path in paths} != receipts.keys():
                raise ValueError(f'Recording summary and files differ in {folder}')
            for path in paths:
                receipt = receipts[path.name]
                with h5py.File(path, 'r') as f:
                    a = f.attrs
                    if a.get('camera_pose_sha256') != CAMERA_POSE_SHA or a.get('d455_fov_mask') != True:
                        raise ValueError(f'Waist D455 provenance mismatch: {path}')
                    split = str(a['split'])
                    seed = int(a['terrain_seed'])
                    command = f['command'][:, :3]
                    count = int(f['train_window_valid'][:].sum())
                    ref = f['ref_upper_dof'][:]
                    if (split not in ('train', 'val') or split != receipt['split']
                            or seed != int(folder.name.rsplit('_', 1)[1])
                            or bool(a['success']) != receipt['success'] or count != receipt['train_windows']
                            or not bool(a.get('ref_locked'))
                            or not np.array_equal(ref, np.broadcast_to(deploy_ref, ref.shape))
                            or not np.isfinite(command).all() or command[:, 0].min() < 0
                            or not np.isclose(a['control_dt'], .02)
                            or not np.isclose(a['physics_dt'], .005)):
                        raise ValueError(f'Invalid waist collection episode: {path}')
                    terrain = str(a['terrain_type'])
                    if terrain not in ('flat', 'stairs_up'):
                        raise ValueError(f'Unexpected terrain: {path}')
                    if not a['success'] or not count:
                        excluded[group] += 1
                        continue
                    rows.append(dict(path=str(path), episode_id=str(a['episode_id']), split=split,
                                     terrain_seed=seed, terrain_level=int(a['terrain_level']), terrain=terrain,
                                     source_group=group, geometry_sha256=str(a['terrain_geometry_sha256']),
                                     action_delay_ms=int(a.get('action_delay_ms', 0)),
                                     train_windows=count, qualified=True, source_qualified=True,
                                     sha256=file_sha256(path)))
    for key in ('episode_id', 'sha256'):
        if len({row[key] for row in rows}) != len(rows):
            raise ValueError(f'Duplicate {key}')
    for key in ('terrain_seed', 'geometry_sha256'):
        splits = [{r[key] for r in rows if r['split'] == split
                   and (key == 'terrain_seed' or r['terrain'] == 'stairs_up')}
                  for split in ('train', 'val')]
        if splits[0] & splits[1]:
            raise ValueError(f'Train/validation overlap on {key}')
    return rows, excluded


def enforce_d455(obs, fov=None):
    if fov is None:
        fov = torch.as_tensor(D455_FOV_54x96, device=obs['depth'].device)
    valid = (obs['depth_valid'] > .5) & fov
    obs['depth_valid'] = valid.to(obs['depth_valid'].dtype)
    obs['depth'] = obs['depth'].masked_fill(~valid, 1.)


class D455CleanAugmentation:
    def __init__(self, seed):
        self.rng = np.random.default_rng(seed)
        self.counts = Counter()

    @torch.no_grad()
    def __call__(self, current, following, indices, p_uncond):
        batch = len(current['obs']['depth'])
        geom = self.rng.random(batch) < .40
        dy = self.rng.integers(-1, 2, batch)
        scales = self.rng.uniform(.98, 1.02, batch)
        biases = self.rng.uniform(-.01, .01, batch)
        keep = self.rng.random(batch) >= p_uncond
        holes = np.zeros((batch, 54, 96), dtype=bool)
        for i in np.flatnonzero(self.rng.random(batch) < P_HOLE):
            count = int(self.rng.integers(1, 3))
            area = int(self.rng.integers(int(np.ceil(.02 * FOV_PIXELS)), int(.06 * FOV_PIXELS) + 1))
            yy, xx = np.nonzero(D455_FOV_54x96)
            remaining = area
            for blob in range(count):
                pixels = remaining // (count - blob)
                center = int(self.rng.integers(len(yy)))
                distance = (yy - yy[center]) ** 2 + (xx - xx[center]) ** 2
                distance = np.where(holes[i, yy, xx], np.inf, distance)
                selected = np.argsort(distance, kind='stable')[:pixels]
                holes[i, yy[selected], xx[selected]] = True
                remaining -= pixels
            self.counts.update(hole_samples=1, hole_fov_pixels=area)
        self.counts.update(samples=batch, geometry=int(geom.sum()), null_command_samples=int((~keep).sum()))
        device = current['obs']['depth'].device
        fov = torch.as_tensor(D455_FOV_54x96, device=device)
        for obs, selected in ((current['obs'], np.arange(batch)), (following['obs'], indices.cpu().numpy())):
            depth = obs['depth']
            valid = obs['depth_valid'] > .5
            for i, source in enumerate(selected):
                if geom[source]:
                    shift = int(dy[source])
                    shifted = torch.roll(depth[i], shift, dims=-2)
                    support = torch.roll(valid[i], shift, dims=-2)
                    if shift == 1:
                        support[..., 0, :] = False
                    elif shift == -1:
                        support[..., -1, :] = False
                    metres = (shifted * .95 + 1.05) * scales[source] + biases[source]
                    metres = metres + torch.randn_like(metres) * (.005 * metres.abs())
                    valid[i] = support & (metres > .1) & (metres < 2.) & (torch.rand_like(metres) >= .01)
                    depth[i] = (metres.clamp(.1, 2.) - 1.05) / .95
            valid &= ~torch.as_tensor(holes[selected], device=device)[:, None, None]
            obs['depth_valid'] = valid.to(obs['depth_valid'].dtype)
            enforce_d455(obs, fov)
            obs['command_valid'] = torch.as_tensor(keep[selected], device=device)[:, None].expand_as(
                obs['base_velocity_valid'])


def build_sampling_pools(train):
    pools = defaultdict(list)
    can_pair = np.zeros(len(train), dtype=bool)
    begin = 0
    for row, anchors, end in zip(train.episodes, train.dataset.anchors, train.ends):
        with h5py.File(row['path'], 'r') as episode:
            command = episode['command'][:, :3]
            can_pair[begin:end - 1] = ((np.diff(anchors) == 1)
                                       & np.all(command[anchors[:-1]] == command[anchors[1:]], axis=1))
            if row['terrain'] == 'stairs_up':
                for i, phase in enumerate(stair_phases(episode, anchors), begin):
                    if phase in ('step1_approach', 'climbing'):
                        pools['stairs', str(row['terrain_level']), phase].append(i)
            else:
                for i, (profile, phase) in enumerate(flat_profile_phases(command, anchors), begin):
                    if phase is not None:
                        pools[profile, phase].append(i)
        begin = end
    return {tag: np.asarray(pool) for tag, pool in pools.items()}, can_pair


def balanced_batches(pools, can_pair, slots, seed, draws):
    rng = np.random.default_rng(seed)
    pairable = {tag: pool[can_pair[pool]] for tag, pool in pools.items()}
    schedule = []
    for slot in range(30):
        phases = ('onset', 'start', 'walk', 'stop', 'settled')
        tags = [('stairs', str(level), phase) for level in range(4, 8)
                for phase in ('step1_approach', 'climbing')]
        tags += [('forward', phase) for phase in phases[:3]]
        tags += [('forward', phases[3 + slot % 2])]
        tags += [(f'{profile}_{side}', phases[(slot + offset) % len(phases)])
                 for profile, offset in (('inplace', 0), ('walk_turn', 2))
                 for side in ('left', 'right')]
        if any(tag not in pools for tag in tags):
            raise ValueError(f'Missing strata: {set(tags) - pools.keys()}')
        if sum(bool(len(pairable[tag])) for tag in tags) < 8:
            raise ValueError(f'Insufficient pairable strata: {tags}')
        schedule.append(tags)
    for slot in range(slots):
        tags = schedule[slot % len(schedule)]
        order = rng.permutation(16)
        eligible = [i for i in order if len(pairable[tags[i]])]
        paired = set(eligible[:8])
        draws.update(tags)
        yield [(int(rng.choice(pairable[tags[i]] if i in paired else pools[tags[i]])), i in paired)
               for i in order]

