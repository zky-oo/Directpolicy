"""Verify every recorded DAgger episode and enforce the round-1 gates."""
import json
from pathlib import Path

from waist_camera import CAMERA_POSE_SHA
import h5py
import numpy as np


def main():
    rows = []
    for seed in range(85001, 85009):
        folder = Path(f'waist_dagger_{seed}')
        receipt = json.loads((folder / 'recording_summary.json').read_text())
        files = sorted(folder.glob('episode_*.h5'))
        assert len(files) == len(receipt['files']) == 4, folder
        reported = {Path(row['path']).name: row for row in receipt['files']}
        for path in files:
            with h5py.File(path, 'r') as f:
                attrs = f.attrs
                assert attrs['camera_pose_sha256'] == CAMERA_POSE_SHA
                assert attrs['d455_fov_mask'] and attrs['ref_locked']
                baseline = float(attrs['stereo_baseline_m'])
                assert .085 <= baseline <= .110
                delay = int(attrs['delay_substeps'])
                mode = str(attrs['dagger_cfg_mode'])
                assert delay == (4, 4, 5, 5)[(seed - 85001) % 4]
                assert mode == ('off' if seed % 2 else 'cfg_step2')
                assert float(attrs['dagger_cfg_scale']) == 1.2
                windows, handoff = (f[key][:].astype(bool) for key in
                                    ('train_window_valid', 'dagger_handoff_valid'))
                assert np.all(~handoff | windows)
                invalid = f['depth_valid'][:] == 0
                bad = int(np.count_nonzero(f['depth'][:][invalid] != 2000))
                row = dict(seed=seed, path=str(path.resolve()), level=int(attrs['terrain_level']),
                           delay_ms=delay * 5, mode=mode, baseline_m=baseline,
                           speed=float(f['command'][0, 0]), qualified=bool(attrs['success']),
                           train_window_valid=int(windows.sum()), dagger_handoff_valid=int(handoff.sum()),
                           invalid_depth_pixels=int(invalid.sum()), invalid_depth_not_2000_mm=bad)
                expected = reported[path.name]
                assert (row['qualified'], row['train_window_valid'], row['dagger_handoff_valid']) == (
                    expected['success'], expected['train_windows'], expected['handoff_windows'])
                rows.append(row)
        assert sorted(row['level'] for row in rows[-4:]) == [4, 5, 6, 7]
    total = dict(episodes=len(rows), qualified=sum(r['qualified'] for r in rows))
    for key in ('train_window_valid', 'dagger_handoff_valid',
                'invalid_depth_pixels', 'invalid_depth_not_2000_mm'):
        total[key] = sum(row[key] for row in rows)
    total['qualification_rate'] = total['qualified'] / total['episodes']
    total['invalid_depth_fill_rate'] = 1 - total['invalid_depth_not_2000_mm'] / total['invalid_depth_pixels']
    total['passed'] = (total['qualification_rate'] >= .85 and total['dagger_handoff_valid'] >= 1000
                       and total['invalid_depth_fill_rate'] == 1.)
    pending = Path('waist_dagger_collection_summary.pending')
    pending.write_text(json.dumps(dict(total, files=rows), indent=2) + '\n')
    pending.replace('waist_dagger_collection_summary.json')
    print(json.dumps(total), flush=True)
    if not total['passed']:
        raise SystemExit('Round-1 DAgger qualification gates failed')


if __name__ == '__main__':
    main()
