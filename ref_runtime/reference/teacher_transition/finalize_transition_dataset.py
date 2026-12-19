"""Publish a verified mixed manifest and demonstrate the weighted data path."""
import argparse
from collections import Counter
import json
from pathlib import Path
import sys
import tempfile

import numpy as np
import torch
from torch.utils.data import DataLoader, SequentialSampler, Subset, WeightedRandomSampler
import yaml

from audit_commands import audit as audit_commands
from command_sampling import build_mixed_loader, command_weights

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent/'teacher_recording_v2'))
sys.path.insert(0, str(HERE.parent/'teacher_recording_flat'))
from build_mixed_dataset import OBS_KEYS, verify_split
from teacher_dataset import TeacherDataset, build_manifest, fit_normalizer


def write(path, value):
    path.write_text(json.dumps(value, indent=2, allow_nan=False)+'\n')


def merge(base, raw, measurements):
    if len(base['episodes']) != 500 or len(raw['episodes']) != 50:
        raise ValueError('Expected all base and supplemental recordings')
    by_id = {row['episode_id']: row for row in measurements}
    if len(by_id) != len(measurements) or set(by_id) != {row['episode_id'] for row in raw['episodes']}:
        raise ValueError('Transition audit and recording IDs differ')
    added = []
    for row in raw['episodes']:
        info = by_id[row['episode_id']]
        assert row['source_qualified'] == info['source_success']
        assert row['split'] == info['split'] and row['terrain'] == info['terrain']
        qualified = info['qualified']
        added.append(dict(row, collection='transition', qualified=qualified,
                          train_windows=row['train_windows'] if qualified else 0,
                          transition_entry_step=info['entry_step'] if qualified else None))
    episodes = base['episodes'] + added
    if len({row['episode_id'] for row in episodes}) != len(episodes):
        raise ValueError('Duplicate episode IDs')
    split_seeds = {split: sorted(set(seeds) | set(raw['split_seeds'][split]))
                   for split, seeds in base['split_seeds'].items()}
    if len(set().union(*map(set, split_seeds.values()))) != sum(map(len, split_seeds.values())):
        raise ValueError('Seed leakage in mixed data')
    for row in added:
        if any(other['terrain']==row['terrain'] and other['split']!=row['split']
               and other['terrain_geometry_sha256']==row['terrain_geometry_sha256'] for other in episodes):
            raise ValueError('Approach geometry crosses a split boundary')
    return dict(base, episodes=episodes, split_seeds=split_seeds, transition_supplement=True,
                heldout_scene_ids=[row['episode_id'] for row in episodes if row['split'] in ('val','test')])


def sample_entry_windows(dataset):
    indices = {}
    offset = 0
    for episode, anchors in zip(dataset.episodes, dataset.anchors):
        step = episode.get('transition_entry_step')
        terrain = episode['terrain']
        if step is not None and terrain not in indices:
            selected = np.flatnonzero((anchors >= step-60) & (anchors < step))
            assert len(selected)
            indices[terrain] = offset + int(selected[0])
        offset += len(anchors)
    assert set(indices) == {'stairs_up','stairs_down','stepping_stones_columns'}
    batch = next(iter(DataLoader(Subset(dataset, list(indices.values())), batch_size=len(indices))))
    assert set(batch['obs']) == OBS_KEYS and batch['obs']['command'].shape == (3,10,3)
    return {terrain: {'episode_id': batch['episode_id'][i], 'anchor': int(batch['anchor'][i])}
            for i, terrain in enumerate(indices)}


def verify_sampler(manifest, normalizer, config):
    params = {key: value for key, value in config['dataset'].items() if key not in ('manifest','normalizer')}
    dataset = TeacherDataset(manifest, split='train', normalizer=normalizer, **params)
    opts = config['loader']
    loader = build_mixed_loader(dataset, **opts)
    assert isinstance(loader.sampler, WeightedRandomSampler)
    weights, groups, entries = command_weights(dataset, opts['balanced_fraction'], opts['transition_fraction'])
    assert np.allclose(loader.sampler.weights.numpy(), weights)
    batch = next(iter(loader))
    n = opts['batch_size']
    assert set(batch['obs']) == OBS_KEYS and batch['obs']['command'].shape == (n,10,3)
    assert batch['obs']['depth'].shape == (n,4,1,54,96) and batch['action'].shape == (n,20,29)
    assert batch['future_state'].shape == (n,20,208)
    targets = sorted(groups)
    membership = np.empty(len(dataset), dtype=int)
    focus = np.zeros(len(dataset), dtype=bool)
    new_data = np.zeros(len(dataset), dtype=bool)
    offset = 0
    for episode, anchors in zip(dataset.episodes, dataset.anchors):
        if episode.get('collection') == 'transition':
            new_data[offset:offset+len(anchors)] = True
        offset += len(anchors)
    for i, target in enumerate(targets):
        for slices in groups[target].values():
            for selected in slices:
                membership[selected] = i
        for slices in entries[target].values():
            for selected in slices:
                focus[selected] = True
    draws = torch.multinomial(loader.sampler.weights, 30000, replacement=True,
                              generator=torch.Generator().manual_seed(opts['seed']+1)).numpy()
    frequencies = np.bincount(membership[draws], minlength=len(targets))/len(draws)
    rows = []
    for i, target in enumerate(targets):
        mask = membership == i
        weighted = float(weights[mask].sum())
        assert abs(weighted-frequencies[i]) < .01
        rows.append(dict(command=list(target), uniform=float(mask.mean()), weighted=weighted,
                         drawn=float(frequencies[i])))
    straight = [row for row in rows if row['command'][0] > 0 and row['command'][1:] == [0.,0.]]
    assert sum(row['weighted'] for row in straight) < .5
    for split in ('val','test'):
        heldout = TeacherDataset(manifest, split=split, normalizer=normalizer, **params)
        assert isinstance(build_mixed_loader(heldout, **opts).sampler, SequentialSampler)
    return dict(train_windows=len(dataset), command_probabilities=rows, draws=len(draws),
                straight_forward_uniform=sum(row['uniform'] for row in straight),
                straight_forward_weighted=sum(row['weighted'] for row in straight),
                transition_uniform=float(new_data.mean()), transition_weighted=float(weights[new_data].sum()),
                entry_windows=int(focus.sum()), entry_uniform=float(focus.mean()),
                entry_weighted=float(weights[focus].sum()), entry_drawn=float(focus[draws].mean()),
                entry_examples=sample_entry_windows(dataset))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--base', type=Path, required=True)
    parser.add_argument('--data', type=Path, required=True)
    parser.add_argument('--audit', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    config = yaml.safe_load((HERE/'mixed_transition_profile.yaml').read_text())
    with tempfile.TemporaryDirectory(dir=args.output) as temporary:
        stage = Path(temporary)
        raw = build_manifest(args.data, stage/'raw.json', require_crossed=False)
        manifest = merge(json.loads(args.base.read_text()), raw, json.loads(args.audit.read_text()))
        write(stage/'dataset_manifest.json', manifest)
        commands = audit_commands(stage/'dataset_manifest.json')
        assert all(row['stand_zero_mismatches']==row['nonzero_height_frames']==0
                   for row in commands['by_source'].values())
        commands['manifest'] = str((args.output/'dataset_manifest.json').resolve())
        normalizer = fit_normalizer(manifest, stage/'normalizer.json')
        validation = {split: verify_split(manifest, normalizer, split) for split in ('train','val','test')}
        sampler = verify_sampler(manifest, normalizer, config)
        write(stage/'mixed_validation.json', validation)
        write(stage/'command_audit.json', commands)
        write(stage/'sampling_receipt.json', sampler)
        for name in ('normalizer.json','mixed_validation.json','command_audit.json','sampling_receipt.json','dataset_manifest.json'):
            (stage/name).replace(args.output/name)
    counts = Counter((row['split'],row['qualified']) for row in manifest['episodes'])
    print(json.dumps({'episodes':len(manifest['episodes']), 'heldout_scenes':len(manifest['heldout_scene_ids']),
                      'qualified_by_split':{split:counts[split,True] for split in ('train','val','test')},
                      'straight_forward_weighted':sampler['straight_forward_weighted'],
                      'entry_weighted':sampler['entry_weighted']}), flush=True)


if __name__ == '__main__':
    main()
