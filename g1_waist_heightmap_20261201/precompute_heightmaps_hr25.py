"""Precompute isolated 2.5 cm HR heightmap cache (float16) for 226 clean episodes."""
import json
from collections import Counter
from pathlib import Path
import shutil
import sys

import h5py
import numpy as np

from local_heightmap_hr import LocalHeightmapTrackerHR, NX, NY

HERE = Path(__file__).resolve().parent
BASE_INDEX = HERE / 'hm_cache/index.json'
CACHE = HERE / 'hm_cache_hr25'
SUMMARY = HERE / 'hm_cache_hr25_summary.json'
RESERVE_BYTES = int(6.5 * 2**30)


def check_free():
    free = shutil.disk_usage('/var/tmp').free
    if free < RESERVE_BYTES:
        raise RuntimeError('Disk reserve breached: {:.3f} GiB free'.format(free / 2**30))
    return free


def build_manifest():
    base = json.loads(BASE_INDEX.read_text())
    manifest = {}
    for eid, row in sorted(base.items()):
        if row['source_group'].startswith('hm_dagger_'):
            continue
        item = dict(row)
        item['npy_path'] = str(CACHE / (eid + '.npy'))
        manifest[eid] = item
    assert len(manifest) == 202, 'Expected 202 clean base episodes, got {}'.format(len(manifest))

    hr_files = sorted(HERE.glob('teacher_hr27_*/episode_*.h5'))
    assert len(hr_files) == 24, 'Expected 24 teacher_hr27 episodes, got {}'.format(len(hr_files))
    for path in hr_files:
        with h5py.File(path, 'r') as h5:
            eid = str(h5.attrs['episode_id'])
            assert eid not in manifest, 'Duplicate episode id: ' + eid
            assert str(h5.attrs['split']) == 'train'
            assert bool(h5.attrs['success'])
            assert np.isfinite(float(h5.attrs.get('x_first_riser_m', np.nan)))
            manifest[eid] = dict(
                h5_path=str(path),
                npy_path=str(CACHE / (eid + '.npy')),
                frames=len(h5['state']),
                dx_to_riser_source='exact_hdf5_x_first_riser_m',
                terrain='stairs_up',
                split='train',
                source_group='teacher_hr27',
                terrain_level=int(h5.attrs['terrain_level']),
                terrain_seed=int(h5.attrs['terrain_seed']),
                action_delay_ms=int(h5.attrs['action_delay_ms']),
            )
    train_seeds = {r['terrain_seed'] for r in manifest.values() if r['split'] == 'train'}
    val_seeds = {r['terrain_seed'] for r in manifest.values() if r['split'] == 'val'}
    assert not (train_seeds & val_seeds)
    assert len(manifest) == 226
    return manifest


def replay_episode(row):
    with h5py.File(row['h5_path'], 'r') as h5:
        state = h5['state'][:]
        quats = h5['root_rot'][:]
        joints = h5['joint_pos'][:]
        depth = h5['depth'][:].astype(np.float32) * 0.001
        valid = h5['depth_valid'][:]
        intrinsics = h5['depth_intrinsics'][:]
        indices = h5['depth_selected_indices'][:, -1]
        if row['dx_to_riser_source'] == 'exact_hdf5_x_first_riser_m':
            dx = (float(h5.attrs['x_first_riser_m']) - h5['root_pos'][:, 0]).astype(np.float32)
            assert np.isfinite(dx).all()
        else:
            dx = np.full(len(state), np.nan, dtype=np.float32)

    tracker = LocalHeightmapTrackerHR(dt=0.02)
    frames = len(state)
    out = np.empty((frames, 4, NX, NY), dtype=np.float16)
    last_depth = -1
    for t in range(frames):
        idx = int(indices[t])
        kw = {}
        if idx > last_depth:
            kw = dict(depth_m=depth[idx], valid=valid[idx], K=intrinsics[idx],
                      depth_is_new=True, depth_stamp=idx)
            last_depth = idx
        hm = tracker.update(
            state[t, 96:102].reshape(2, 3),
            state[t, 102:108].reshape(2, 3),
            quats[t],
            joints[t],
            **kw,
        )
        assert hm.shape == (4, NX, NY) and np.isfinite(hm).all()
        out[t] = hm.astype(np.float16)

    npy_path = Path(row['npy_path'])
    tmp_path = npy_path.with_suffix('.npy.partial')
    with tmp_path.open('wb') as f:
        np.save(f, out)
    tmp_path.replace(npy_path)
    return dx


def main():
    manifest = build_manifest()
    free_before = check_free()
    CACHE.mkdir(exist_ok=True)
    dx_map = {}
    counts = Counter()
    min_free = free_before
    for i, (eid, row) in enumerate(manifest.items(), 1):
        free_now = check_free()
        min_free = min(min_free, free_now)
        dx_map[eid] = replay_episode(row)
        counts[row['source_group']] += 1
        if i % 25 == 0 or i == len(manifest):
            print('Cached {}/{}; {:.3f} GiB free'.format(i, len(manifest), free_now / 2**30), flush=True)

    npz_tmp = CACHE / 'dx_to_riser.npz.partial'
    with npz_tmp.open('wb') as f:
        np.savez(f, **dx_map)
    npz_tmp.replace(CACHE / 'dx_to_riser.npz')

    idx_tmp = CACHE / 'index.json.partial'
    idx_tmp.write_text(json.dumps(manifest, indent=2) + '\n')
    idx_tmp.replace(CACHE / 'index.json')

    free_after = check_free()
    min_free = min(min_free, free_after)
    cache_bytes = sum(p.stat().st_size for p in CACHE.iterdir())
    report = dict(
        status='complete',
        passed=True,
        episodes=len(manifest),
        by_group=dict(counts),
        by_split=dict(Counter(r['split'] for r in manifest.values())),
        shape=[4, NX, NY],
        dtype='float16',
        cache_mib=cache_bytes / 2**20,
        free_before_gib=free_before / 2**30,
        free_after_gib=free_after / 2**30,
        min_free_gib=min_free / 2**30,
    )
    SUMMARY.write_text(json.dumps(report, indent=2) + '\n')
    print(json.dumps(report, indent=2), flush=True)


if __name__ == '__main__':
    main()
