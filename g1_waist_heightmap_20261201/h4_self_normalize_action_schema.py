"""Align native action_raw with the applied absolute action in early receipts."""
import json
from pathlib import Path

import h5py
import numpy as np

HERE = Path(__file__).resolve().parent


def main():
    summary = json.loads((HERE / 'h4_self_dagger_collection_summary.json').read_text())
    for row in summary['episodes']:
        if not row['kept']:
            continue
        folder = HERE / '{}_{}'.format(row['source_group'], row['terrain_seed'])
        path = Path(row['h5_path']).resolve()
        assert path.parent == folder and path.name.startswith('episode_')
        with h5py.File(path, 'r') as episode:
            assert episode.attrs['source_group'] in ('self_far', 'self_std')
            if 'commanded_action_raw' in episode:
                continue
        with h5py.File(path, 'r+') as episode:
            episode.copy('action_raw', 'commanded_action_raw')
            defaults = np.asarray(json.loads(episode.attrs['default_joint_pos']), dtype=np.float32)
            scales = np.asarray(json.loads(episode.attrs['action_scales']), dtype=np.float32)
            desired = defaults + scales * episode['commanded_action_raw'][:]
            episode.create_dataset('commanded_action', data=desired, compression='gzip', compression_opts=2)
            applied = episode['action'][:]
            native = (applied - defaults) / scales
            np.testing.assert_allclose(defaults + scales * native, applied, atol=1e-6, rtol=0)
            episode['action_raw'][:] = native


if __name__ == '__main__':
    main()

