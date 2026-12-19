"""Audit all Phase 2 HDF5 episodes and compile dataset_index.json."""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
from pathlib import Path
import sys

for _p in (
    '/data/g1_stairs_work/multiskill_20261206/scripts',
    '/data/g1_stairs_work/g1_waist_d455_20261201',
    '/data/g1_stairs_work/ref_runtime/reference/teacher_recording_v2',
):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import h5py
import numpy as np
import recording_io
from dagger_io import validate_dagger_episode
from waist_camera import CAMERA_POSE_SHA


def file_sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open('rb') as f:
        while True:
            b = f.read(1 << 20)
            if not b:
                break
            h.update(b)
    return h.hexdigest()


def audit_one(h5_path: Path) -> dict:
    with h5py.File(h5_path, 'r') as f:
        is_dagger = bool(f.attrs.get('dagger_recovery', False))
    rec = validate_dagger_episode(h5_path) if is_dagger else recording_io.validate_episode(h5_path)
    with h5py.File(h5_path, 'r') as f:
        attrs = f.attrs
        assert attrs.get('camera_pose_sha256') == CAMERA_POSE_SHA, f'CAMERA_POSE_SHA mismatch: {h5_path}'
        assert bool(attrs.get('d455_fov_mask')), f'Missing d455_fov_mask: {h5_path}'
        assert bool(attrs.get('ref_locked', True)), f'Missing ref_locked: {h5_path}'
        delay = int(attrs['delay_substeps'])
        assert delay in (3, 4, 5, 6), f'Invalid delay_substeps={delay}: {h5_path}'
        assert np.isclose(float(attrs['action_delay_s']), delay * 0.005), f'action_delay_s mismatch: {h5_path}'
        inv = f['depth_valid'][:] == 0
        assert np.all(f['depth'][:][inv] == 2000), f'Stateless 2.0m fill violation: {h5_path}'
        assert bool(attrs['success']) and rec['train_windows'] > 0, f'Unqualified or 0 windows: {h5_path}'
        terrain = str(attrs['terrain_type'])
        split = str(attrs['split'])
        assert split in ('train', 'val'), f'Invalid split={split}: {h5_path}'
        seed = int(attrs['terrain_seed'])
        level = int(attrs['terrain_level'])
        eid = str(attrs['episode_id'])
        geom = str(attrs['terrain_geometry_sha256'])
    return dict(
        h5_path=str(h5_path),
        episode_id=eid,
        terrain=terrain,
        split=split,
        source_group=h5_path.parent.name,
        terrain_seed=seed,
        terrain_level=level,
        action_delay_ms=5 * delay,
        delay_substeps=delay,
        terrain_geometry_sha256=geom,
        train_windows=int(rec['train_windows']),
        frames=int(rec['frames']),
        depth_valid_fraction=float(rec['depth_valid_fraction']),
        bytes=int(rec['bytes']),
        source=('dagger' if is_dagger else ('flat_step_onset' if (h5_path.parent.name.startswith('flat_step_onset') or h5_path.parent.name.startswith('flat_lateral_turn')) else 'phase2')),
        sha256=file_sha256(h5_path),
    )


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--dataset-dir', type=Path, required=True)
    ap.add_argument('--workers', type=int, default=8)
    args = ap.parse_args()

    h5_files = sorted(args.dataset_dir.rglob('episode_*.h5'))
    if not h5_files:
        raise RuntimeError(f'No HDF5 files found under {args.dataset_dir}')

    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        rows = list(pool.map(audit_one, h5_files))

    assert len({r['episode_id'] for r in rows}) == len(rows), 'Duplicate episode_id!'
    assert len({r['sha256'] for r in rows}) == len(rows), 'Duplicate HDF5 sha256!'

    train_seeds = {r['terrain_seed'] for r in rows if r['split'] == 'train'}
    val_seeds = {r['terrain_seed'] for r in rows if r['split'] == 'val'}
    assert not (train_seeds & val_seeds), f'Seed leakage train&val: {train_seeds & val_seeds}'

    trimesh_train_geom = {r['terrain_geometry_sha256'] for r in rows if r['split'] == 'train' and r['terrain'] != 'flat'}
    trimesh_val_geom = {r['terrain_geometry_sha256'] for r in rows if r['split'] == 'val' and r['terrain'] != 'flat'}
    assert not (trimesh_train_geom & trimesh_val_geom), 'Geometry hash leakage train&val!'

    index = {r['episode_id']: r for r in rows}
    (args.dataset_dir / 'dataset_index.json').write_text(json.dumps(index, indent=2) + '\n')

    by_ts = defaultdict(lambda: dict(episodes=0, train_windows=0, frames=0, delays=Counter(), levels=Counter()))
    for r in rows:
        bucket = by_ts[(r['terrain'], r['split'])]
        bucket['episodes'] += 1
        bucket['train_windows'] += r['train_windows']
        bucket['frames'] += r['frames']
        bucket['delays'][str(r['delay_substeps'])] += 1
        bucket['levels'][str(r['terrain_level'])] += 1

    summary = {
        'total_episodes': len(rows),
        'total_train_windows': sum(r['train_windows'] for r in rows),
        'total_frames': sum(r['frames'] for r in rows),
        'total_gib': round(sum(r['bytes'] for r in rows) / (1024 ** 3), 3),
        'camera_pose_sha256': CAMERA_POSE_SHA,
        'fill_2000_all_ok': True,
        'disjoint_train_val_seeds': True,
        'disjoint_trimesh_geometry_hashes': True,
        'breakdown': {
            f'{t}/{s}': {
                'episodes': v['episodes'],
                'train_windows': v['train_windows'],
                'frames': v['frames'],
                'delays': dict(v['delays']),
                'levels': dict(sorted(v['levels'].items(), key=lambda x: int(x[0]))),
            }
            for (t, s), v in sorted(by_ts.items())
        },
    }
    (args.dataset_dir / 'audit_summary.json').write_text(json.dumps(summary, indent=2) + '\n')
    print(json.dumps(summary, indent=2))


if __name__ == '__main__':
    main()
