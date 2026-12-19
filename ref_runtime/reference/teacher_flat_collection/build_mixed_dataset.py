"""Join v2 obstacle and flat recordings, then verify velocity-only batches."""
import argparse
from collections import Counter
import json
from pathlib import Path
import sys
import tempfile

import h5py
import numpy as np
import torch
from torch.utils.data import DataLoader, Subset

from flat_protocol import PHASE_STEPS, SPLITS


V2 = Path(__file__).resolve().parent.parent / 'teacher_recording_v2'
sys.path.insert(0, str(V2))
from teacher_dataset import TeacherDataset, build_manifest, fit_normalizer


TERRAINS = {'flat', 'stairs_up', 'stairs_down', 'slopes', 'stepping_stones_columns'}
OBS_KEYS = {'state', 'command', 'depth', 'depth_valid', 'depth_age', 'base_velocity_valid'}


def write(path, value):
    path.write_text(json.dumps(value, indent=2, allow_nan=False)+'\n')


def merge(obstacle, flat):
    if len(obstacle['episodes']) != 400 or not obstacle['crossed_geometry_verified'] or obstacle['rescore_legacy']:
        raise ValueError('Expected the original 400-recording obstacle v2 manifest')
    if len(flat['episodes']) != 100 or flat['split_seeds'] != SPLITS:
        raise ValueError('Expected all 100 crossed flat recordings with the planned reset seeds')
    episodes = obstacle['episodes'] + flat['episodes']
    if len({row['episode_id'] for row in episodes}) != len(episodes):
        raise ValueError('Duplicate episode IDs in the mixed dataset')
    split_seeds = {
        split: sorted(set(obstacle['split_seeds'][split]) | set(flat['split_seeds'][split]))
        for split in SPLITS
    }
    if sum(map(len, split_seeds.values())) != len(set().union(*map(set, split_seeds.values()))):
        raise ValueError('Shared seeds between splits')
    counts = Counter((row['split'], row['terrain']) for row in episodes)
    for split, count in [('train', 60), ('val', 20), ('test', 20)]:
        if {terrain: counts[split, terrain] for terrain in TERRAINS} != dict.fromkeys(TERRAINS, count):
            raise ValueError('Unbalanced planned scenes by terrain and split')
    return dict(obstacle, episodes=episodes, split_seeds=split_seeds,
                crossed_geometry_verified=False, obstacle_v2_crossed_geometry_verified=True,
                flat_plane_shared_geometry=True, flat_reset_seed_splits=SPLITS,
                observation_command_dims=3,
                heldout_scene_ids=[row['episode_id'] for row in episodes if row['split'] in ('val','test')])


def verify_split(manifest, normalizer, split):
    data = TeacherDataset(manifest, split=split, normalizer=normalizer, velocity_dropout=0,
                          velocity_commands_only=True)
    first_by_terrain = {}
    for episode_index, row in enumerate(data.episodes):
        first_by_terrain.setdefault(row['terrain'], episode_index)
    assert set(first_by_terrain) == TERRAINS
    samples = []
    for terrain, i in sorted(first_by_terrain.items()):
        start = int(data.cumulative[i-1]) if i else 0
        offset = 0
        if terrain == 'flat':
            indices = np.flatnonzero(np.isin(data.anchors[i], [PHASE_STEPS*k for k in range(1, 5)]))
            assert len(indices)
            offset = int(indices[0])
        samples.append((terrain, data.episodes[i], start+offset, int(data.anchors[i][offset])))
    batch = next(iter(DataLoader(Subset(data, [row[2] for row in samples]),
                                 batch_size=len(samples), num_workers=2)))
    n = len(samples)
    assert set(batch['obs']) == OBS_KEYS
    assert batch['obs']['state'].shape == (n, 10, 114)
    assert batch['obs']['command'].shape == (n, 10, 3)
    assert batch['obs']['depth'].shape == batch['obs']['depth_valid'].shape == (n, 4, 1, 54, 96)
    assert batch['action'].shape == (n, 20, 29)
    assert batch['future_state'].shape == (n, 20, 208)
    decoded = data.decode_action(batch['action']).numpy()
    command_stats = normalizer['fields']['command']
    mean = np.asarray(command_stats['mean'], dtype=np.float32)[:3]
    std = np.asarray(command_stats['std'], dtype=np.float32)[:3]
    checks = []
    for j, (terrain, row, _, anchor) in enumerate(samples):
        assert batch['episode_id'][j] == row['episode_id'] and int(batch['anchor'][j]) == anchor
        with h5py.File(row['path'], 'r') as f:
            raw = f['command'][anchor-9:anchor+1, :3]
            assert np.allclose(batch['obs']['command'][j].numpy(), (raw-mean)/std, atol=1e-6)
            assert np.allclose(decoded[j], f['action'][anchor:anchor+20], atol=1e-6)
            if terrain == 'flat':
                assert not np.array_equal(raw[-2], raw[-1])
                future_command = f['command'][anchor:anchor+20, :3]
                assert (future_command == raw[-1]).all()
            checks.append(dict(terrain=terrain, episode_id=row['episode_id'], anchor=anchor,
                               command=raw[-1].tolist()))
    counts = Counter(row['terrain'] for row in data.episodes)
    windows = Counter()
    for row, count in zip(data.episodes, data.counts):
        windows[row['terrain']] += count
    return {
        'qualified_episodes': len(data.episodes), 'windows': len(data),
        'qualified_by_terrain': dict(counts), 'windows_by_terrain': dict(windows), 'samples': checks,
        'recorded_scenes': sum(row['split'] == split for row in manifest['episodes']),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--flat-data', type=Path, required=True)
    parser.add_argument('--obstacle-manifest', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=args.output) as temporary:
        flat = build_manifest(args.flat_data, Path(temporary)/'flat.json', require_crossed=False)
    manifest = merge(json.loads(args.obstacle_manifest.read_text()), flat)
    normalizer = fit_normalizer(manifest, args.output/'normalizer.json')
    checks = {split: verify_split(manifest, normalizer, split) for split in SPLITS}
    write(args.output/'dataset_manifest.json', manifest)
    write(args.output/'mixed_validation.json', checks)
    print(json.dumps({split: {k:v for k,v in stats.items() if k != 'samples'}
                      for split, stats in checks.items()}), flush=True)


if __name__ == '__main__':
    main()
