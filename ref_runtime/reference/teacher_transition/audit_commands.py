"""Count contiguous velocity segments and check the omitted command dimensions."""
import argparse
from collections import Counter
import json
from pathlib import Path

import h5py
import numpy as np

from command_sampling import velocity_segments


def audit(manifest_path, archive=False):
    manifest = json.loads(Path(manifest_path).read_text())
    by_source = {}
    counts = {}
    for row in manifest['episodes']:
        if archive:
            source = 'v1_archive'
        elif 'transition_entry_step' in row or row.get('collection') == 'transition':
            source = 'transition'
        else:
            source = 'flat' if row['terrain'] == 'flat' else 'obstacles_v2'
        if source not in by_source:
            by_source[source] = dict(episodes=0, frames=0, stand_frames=0, zero_velocity_frames=0,
                                     stand_zero_mismatches=0, nonzero_height_frames=0, height_deltas=set())
        result = by_source[source]
        with h5py.File(row['path'], 'r') as f:
            cmd = f['command'][:]
            assert cmd.ndim == 2 and cmd.shape[1] == 5 and np.isfinite(cmd).all()
            stand = cmd[:, 3] == 1.
            assert np.isin(cmd[:, 3], [0., 1.]).all()
            zero = (cmd[:, :3] == 0.).all(axis=1)
            result['episodes'] += 1
            result['frames'] += len(cmd)
            result['stand_frames'] += int(stand.sum())
            result['zero_velocity_frames'] += int(zero.sum())
            result['stand_zero_mismatches'] += int((zero != stand).sum())
            result['nonzero_height_frames'] += int(np.count_nonzero(cmd[:, 4]))
            result['height_deltas'].update(map(float, np.unique(cmd[:, 4])))
            if archive:
                continue
            valid = f['train_window_valid'][:].astype(bool) if row['qualified'] else np.zeros(len(cmd), bool)
            assert valid.sum() == row['train_windows']
            for start, end, target in velocity_segments(cmd):
                key = (source, target, round(row['friction_static'], 6), round(row['friction_dynamic'], 6), row['split'])
                count = counts.setdefault(key, Counter(recorded=0, eligible=0, windows=0))
                windows = int(valid[start:end].sum())
                count['recorded'] += 1
                count['eligible'] += int(windows > 0)
                count['windows'] += windows
    for row in by_source.values():
        row['height_deltas'] = sorted(row['height_deltas'])
    return {
        'manifest': str(manifest_path),
        'command_order': ['vx', 'vy', 'yaw_rate', 'stand', 'base_height_delta'],
        'by_source': by_source,
        'segment_cells': [
            dict(source=source, command=list(target), friction=[static, dynamic], split=split, **count)
            for (source, target, static, dynamic, split), count in sorted(counts.items())
        ],
    }


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('manifest', type=Path)
    parser.add_argument('--archive', action='store_true')
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    result = audit(args.manifest, args.archive)
    args.output.write_text(json.dumps(result, indent=2, allow_nan=False)+'\n')
    print(json.dumps(result['by_source']), flush=True)
