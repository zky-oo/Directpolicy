"""Versioned B4 cohorts, event sampling, and deployment-matched validation."""
from collections import Counter, defaultdict
import hashlib
import json
from pathlib import Path

import h5py
import numpy as np
import torch
from torch.utils.data import DataLoader, Subset, WeightedRandomSampler

from b4_contract import DEVELOPMENT_SEEDS, DDIM_STEPS, GOAL_DISTANCE, GUIDANCE_SCALE, HORIZON_SECONDS, MATERIALS, PREFIX
from checkpoint_io import file_sha256
from coherent_velocity_guidance import sample_coherent_actions
from teacher_recording_v2.teacher_dataset import TeacherDataset, usable_anchors
from teacher_transition.command_sampling import build_mixed_loader

def material(static, dynamic):
    return round(float(static), 4), round(float(dynamic), 4)


def target(row):
    return (row['terrain'], row['terrain_level']) == ('stairs_down', 6)


def cohort(dataset, indexes=None):
    rows = [(row['episode_id'], row['sha256'], hashlib.sha256(np.asarray(anchors, dtype='<i8').tobytes()).hexdigest())
            for row, anchors in zip(dataset.episodes, dataset.anchors)]
    payload = [rows, None if indexes is None else list(indexes)]
    return {'sha256': hashlib.sha256(json.dumps(payload).encode()).hexdigest(),
            'episodes': len(rows), 'windows': len(dataset), 'seeds': sorted({row['terrain_seed'] for row in dataset.episodes}),
            'terrain_geometry': sorted({row['terrain_geometry_sha256'] for row in dataset.episodes
                                        if row.get('terrain_geometry_sha256')})}


def optional_dataset(directory, base, frozen, split):
    if directory is None:
        return None
    rows, identities = [], set()
    known = {row['episode_id'] for row in frozen['episodes']}
    if split == 'val':
        excluded = frozen['episodes']
    else:
        excluded = [row for row in frozen['episodes'] if row['split'] != 'train']
    excluded_seeds = {int(row['terrain_seed']) for row in excluded} | set(DEVELOPMENT_SEEDS)
    excluded_geometry = {row.get('terrain_geometry_sha256') for row in excluded}
    for path in sorted(Path(directory).resolve().rglob('episode_*.h5')):
        with h5py.File(path, 'r') as recording:
            attrs = recording.attrs
            if not bool(attrs['success']):
                continue
            if (attrs['split'], attrs['terrain_type'], int(attrs['terrain_level'])) != (split, 'stairs_down', 6):
                raise ValueError(f'Unexpected scene in {split} B4 dataset: {path}')
            if attrs.get('smoke', False) or int(attrs['future_state_offset_steps']) != 1:
                raise ValueError(f'Wrong recording contract: {path}')
            if (float(attrs['goal_distance_m']) != GOAL_DISTANCE or
                    abs(len(recording['state']) * float(attrs['control_dt']) - HORIZON_SECONDS) > 1e-4 or
                    attrs['termination_reason'] != 'recording_horizon'):
                raise ValueError(f'Expected qualified 6 m / 20 s recording: {path}')
            identity = str(attrs['episode_id'])
            seed, geometry = int(attrs['terrain_seed']), str(attrs['terrain_geometry_sha256'])
            if identity in known or identity in identities or seed in excluded_seeds or geometry in excluded_geometry:
                raise ValueError(f'Duplicate episode or split overlap: {path}')
            if len(geometry) != 64 or any(character not in '0123456789abcdef' for character in geometry):
                raise ValueError(f'Missing valid terrain geometry hash: {path}')
            policy = 'recorded'
            if split == 'train':
                if attrs.get('controller_handoff') != 'student_prefix_then_teacher' or not attrs.get('student_checkpoint_sha256'):
                    raise ValueError(f'Missing provenance for student-to-teacher recovery: {path}')
                policy = 'teacher_takeover'
                ages = anchor_ticks(recording, usable_anchors(recording, policy)) - int(attrs['takeover_step'])
                if len(ages) == 0 or ages.min() < 0:
                    raise ValueError(f'Training action label precedes teacher takeover: {path}')
            anchors = usable_anchors(recording, policy)
            if not len(anchors):
                raise ValueError(f'No causal target windows: {path}')
            identities.add(identity)
            row = dict(episode_id=identity, path=str(path), split=split, terrain='stairs_down', terrain_level=6,
                       terrain_seed=seed, terrain_geometry_sha256=geometry, qualified=True, source_qualified=True,
                       friction_static=float(attrs['friction_static']), friction_dynamic=float(attrs['friction_dynamic']),
                       label_policy=policy, train_windows=len(anchors), sha256=file_sha256(path))
            if split == 'train':
                row['v4_original_path'] = str(path)
            rows.append(row)
    if not rows:
        raise ValueError(f'No qualified recordings in {directory}')
    dataset = TeacherDataset({**frozen, 'episodes': rows}, split=split, velocity_commands_only=True,
                             velocity_dropout=base.velocity_dropout)
    for name in ('joint_names', 'body_names', 'default_joint_pos', 'action_scales'):
        if not np.array_equal(getattr(base, name), getattr(dataset, name)):
            raise ValueError(f'{split} B4 {name} differs from the warm-start controller')
    dataset.normalizer = base.normalizer
    return dataset


def add_training_data(loader, extra, seed):
    if extra is None:
        return loader
    dataset = loader.dataset
    for field in ('episodes', 'anchors', 'counts'):
        getattr(dataset, field).extend(getattr(extra, field))
    dataset.cumulative = np.cumsum(dataset.counts)
    return build_mixed_loader(dataset, batch_size=loader.batch_size, num_workers=loader.num_workers,
                              seed=seed, balanced_fraction=.8, transition_fraction=.25)


def anchor_ticks(recording, anchors):
    return np.rint(recording['time'][:][anchors] / float(recording.attrs['control_dt'])).astype(np.int64)


def training_events(dataset):
    by_window = {}
    detail = []
    offset = 0
    for row, anchors in zip(dataset.episodes, dataset.anchors):
        if target(row):
            events = defaultdict(list)
            with h5py.File(row['path'], 'r') as recording:
                attrs = recording.attrs
                ticks = anchor_ticks(recording, anchors)
                dt = float(attrs['control_dt'])
                takeover = int(attrs.get('takeover_step', -1))
                progress = recording['route_progress'][:]
                if takeover >= 0:
                    if ticks.min() < takeover:
                        raise ValueError(f'Non-teacher action included in {row["episode_id"]}')
                    events['takeover'] = np.flatnonzero(ticks < takeover + round(.4 / dt)).tolist()
                support = recording['foot_contact_force4'][:].reshape(-1, 2, 2).sum(axis=2) > 20
                for foot in range(2):
                    onset = np.flatnonzero(~support[:-1, foot] & support[1:, foot]) + 1
                    for frame in onset:
                        if (frame < 3 or frame + 3 > len(support) or support[frame-3:frame, foot].any()
                                or not support[frame:frame+3, foot].all()):
                            continue
                        windows = np.flatnonzero((anchors < frame) & (anchors + PREFIX >= frame))
                        if len(windows):
                            events[f'contact:{foot}:{frame}'] = windows.tolist()
                for event, windows in events.items():
                    for local in windows:
                        by_window.setdefault(offset + local, []).append((row['episode_id'], event))
                contact_events = [key for key in events if key.startswith('contact:')]
                detail.append(dict(episode_id=row['episode_id'], geometry=row['terrain_geometry_sha256'],
                                   seed=row['terrain_seed'], material=material(row['friction_static'], row['friction_dynamic']),
                                   windows=len(anchors), teacher_takeovers=int(bool(events.get('takeover'))),
                                   support_onsets=len(contact_events),
                                   support_onsets_past_3m=sum(bool(progress[int(key.rsplit(':', 1)[1])] >= 3.)
                                                             for key in contact_events),
                                   takeover_progress_m=float(progress[anchors[events['takeover'][0]]])
                                   if events.get('takeover') else None,
                                   duration_s=round(len(support)*dt, 3), goal_m=float(attrs['goal_distance_m']),
                                   route_distance_m=float(attrs['distance_m'])))
        offset += len(anchors)
    return by_window, detail


def configure_sampling(loader, events, mixture, flat_slots, seed):
    dataset = loader.dataset
    weights = loader.sampler.weights.detach().clone().double()
    weights /= weights.sum()
    offset = 0
    groups = defaultdict(list)
    phase = defaultdict(list)
    for row, count in zip(dataset.episodes, dataset.counts):
        group = f'{row["terrain"]}/L{row["terrain_level"]}'
        groups[group].extend(range(offset, offset + count))
        if target(row):
            family = ('v4_original_path' in row, row['terrain_geometry_sha256'],
                      material(row['friction_static'], row['friction_dynamic']))
            for index in range(offset, offset + count):
                for event in events.get(index, ()):
                    phase[family].append((index, event))
        offset += count
    if mixture:
        if not phase:
            raise ValueError('No down-L6 events with valid teacher-action prefixes')
        offset = 0
        strata = defaultdict(list)
        for row, count in zip(dataset.episodes, dataset.counts):
            if target(row):
                family = ('v4_original_path' in row, row['terrain_geometry_sha256'],
                          material(row['friction_static'], row['friction_dynamic']))
                strata[family].extend(range(offset, offset+count))
            offset += count
        for family, entries in phase.items():
            indexes = strata[family]
            group_mass = weights[indexes].sum()
            event_counts = Counter(event for _, event in entries)
            weights[indexes] *= 1.0 - mixture
            for index, event in entries:
                weights[index] += group_mass * mixture / (len(event_counts) * event_counts[event])
    if not torch.isclose(weights.sum(), weights.new_tensor(1.), atol=1e-10, rtol=0):
        raise ValueError('Sampling mass changed during event reassignment')
    sampler = WeightedRandomSampler(weights, num_samples=len(dataset), replacement=True,
                                    generator=torch.Generator().manual_seed(seed))
    adjusted = DataLoader(dataset, batch_size=loader.batch_size, sampler=sampler, drop_last=True,
                          num_workers=loader.num_workers, generator=torch.Generator().manual_seed(seed+1))
    retained = 1.0 - flat_slots / loader.batch_size
    probabilities = {group: retained * float(weights[indexes].sum()) for group, indexes in groups.items()}
    probabilities['flat/L0'] = probabilities.get('flat/L0', 0.) + 1.0 - retained
    return adjusted, dict(effective_window_mass=probabilities, event_mixture=mixture,
                          expected_l6_event_mass=retained * float(weights[list(events)].sum()),
                          flat_recovery_slots=flat_slots)


class Exposure:
    def __init__(self, dataset, events):
        self.windows = Counter()
        self.event_counts = Counter()
        self.indexes = {}
        offset = 0
        for row, anchors in zip(dataset.episodes, dataset.anchors):
            if target(row):
                self.indexes[row['episode_id']] = {int(anchor): events.get(offset + local, ())
                                                    for local, anchor in enumerate(anchors)}
            offset += len(anchors)

    def update(self, batch):
        for identity, anchor in zip(batch['episode_id'], batch['anchor'].tolist()):
            if identity in self.indexes:
                self.windows['l6'] += 1
                events = self.indexes[identity][anchor]
                if events:
                    self.windows['l6_event'] += 1
                    self.event_counts.update(events)
        self.windows['total'] += len(batch['episode_id'])

    def summary(self):
        return {**self.windows, 'unique_events_seen': len(self.event_counts)}


def development_loader(dataset, frozen, batch_size, workers, windows, seed):
    by_material = defaultdict(set)
    groups = defaultdict(lambda: defaultdict(list))
    offset = 0
    for row, count in zip(dataset.episodes, dataset.counts):
        friction = material(row['friction_static'], row['friction_dynamic'])
        geometry = row['terrain_geometry_sha256']
        by_material[friction].add(geometry)
        groups[friction, geometry][row['episode_id']].extend(range(offset, offset + count))
        offset += count
    missing = [pair for pair in MATERIALS if len(by_material[pair]) < 3]
    if missing:
        raise ValueError(f'Development set needs three independent L6 geometries per material: {missing}')
    geometry_by_seed = defaultdict(set)
    seeds_by_geometry = defaultdict(set)
    for row in dataset.episodes:
        geometry_by_seed[row['terrain_seed']].add(row['terrain_geometry_sha256'])
        seeds_by_geometry[row['terrain_geometry_sha256']].add(row['terrain_seed'])
    if any(len(items) != 1 for items in (*geometry_by_seed.values(), *seeds_by_geometry.values())):
        raise ValueError('Development seed and geometry must map one to one')
    if set(geometry_by_seed) & {row['terrain_seed'] for row in frozen['episodes']}:
        raise ValueError('Development map overlaps the frozen manifest')
    rng = np.random.default_rng(seed)
    indexes = []
    per_group = windows // len(groups)
    if not per_group:
        raise ValueError('Validation window budget is smaller than the number of development groups')
    for episodes in groups.values():
        sources = list(episodes.values())
        if per_group < len(sources):
            raise ValueError('Validation window budget cannot include every episode in a geometry group')
        for number in range(min(per_group, sum(map(len, sources)))):
            available = [source for source in sources if source]
            source = available[number % len(available)]
            indexes.append(source.pop(int(rng.integers(len(source)))))
    loader = DataLoader(Subset(dataset, indexes), batch_size=batch_size, num_workers=workers, shuffle=False)
    return loader, cohort(dataset, indexes)


@torch.no_grad()
def deployment_prefix(core, model, diffusion, loader, device, seed):
    dataset = loader.dataset.dataset
    metadata = {row['episode_id']: row for row in dataset.episodes}
    stats = dataset.normalizer['fields']
    mean = torch.as_tensor(stats['command']['mean'][:3], device=device)
    std = torch.as_tensor(stats['command']['std'][:3], device=device)
    generator = torch.Generator(device=device).manual_seed(seed)
    errors = defaultdict(list)
    training = model.training
    model.eval()
    try:
        for raw in loader:
            batch = core.move_batch(raw, device)
            physical_command = batch['obs']['command'][:, -1] * std + mean
            action, _, _ = sample_coherent_actions(
                model, diffusion, batch['obs'], stats['future_state'], physical_command,
                guidance_scale=GUIDANCE_SCALE, ddim_steps=DDIM_STEPS, generator=generator)
            prefix = action[:, :PREFIX].float()
            action_mean = torch.as_tensor(stats['action']['mean'], device=device)
            action_std = torch.as_tensor(stats['action']['std'], device=device)
            default = torch.as_tensor(dataset.default_joint_pos, device=device)
            scale = torch.as_tensor(dataset.action_scales, device=device)
            sent = (((prefix * action_std + action_mean - default) / scale).clamp(-100, 100)
                    * scale + default - action_mean) / action_std
            per_window = torch.nn.functional.smooth_l1_loss(
                sent, batch['action'][:, :PREFIX].float(), reduction='none').mean((1, 2))
            for identity, error in zip(raw['episode_id'], per_window.tolist()):
                errors[identity].append(error)
    finally:
        model.train(training)
    groups = defaultdict(list)
    for identity, values in errors.items():
        row = metadata[identity]
        groups[material(row['friction_static'], row['friction_dynamic']), row['terrain_geometry_sha256']].append(np.mean(values))
    materials = defaultdict(list)
    for (friction, _), values in groups.items():
        materials[friction].append(np.mean(values))
    by_material = {str(key): float(np.mean(values)) for key, values in materials.items()}
    return dict(development_prefix_huber=float(np.mean(list(by_material.values()))), by_material=by_material)
