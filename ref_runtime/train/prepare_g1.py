"""Audit the complete train cohort and fit the normalization used by the trainer."""
import argparse
from collections import Counter
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path

import h5py
import numpy as np

from pack_g1 import cache_paths
from teacher_recording_v2.teacher_dataset import TeacherDataset, future_target, json_attr
from policy import CONTACT_SLICE

TARGET = {'flat': 750, 'stairs_up': 1000, 'stairs_down': 1000, 'slopes': 1000,
          'stepping_stones_columns': 1250}
FUTURE_KEYS = ('root_pos', 'root_rot', 'body_pos', 'body_lin_vel', 'root_ang_vel',
               'foot_sole_rot', 'foot_contact')


def terrain(row):
    return 'flat' if row['terrain_level'] == 0 else row['terrain']


def write_json(path, value):
    pending = path.with_suffix('.partial')
    pending.write_text(json.dumps(value, allow_nan=False, ensure_ascii=False, indent=2)+'\n')
    pending.replace(path)


def make_train_rows(index, historical):
    frozen = {r['path']: r for r in historical['episodes'] if r['split'] == 'train'}
    rows = []
    if index['accepted'] != 5000 or len(index['episodes']) != 5000:
        raise ValueError('Expected the complete 5000-episode index')
    for field in ('episode_id', 'state_action_sha256', 'sha256'):
        if len({row[field] for row in index['episodes']}) != len(index['episodes']):
            raise ValueError(f'Duplicate {field}')
    for source in index['episodes']:
        if source['split'] != 'train' or source['windows'] <= 0:
            raise ValueError(f'Unqualified TRAIN source {source["episode_id"]}')
        digest = source['sha256']
        packed = source['storage']['store'] != 'training_host'
        options = cache_paths(digest) if packed else [Path(source['path'])]
        available = [path for path in options if path.is_file()]
        if len(available) != 1:
            raise ValueError(f'Expected exactly one available H5 for {source["episode_id"]}')
        path = available[0]
        if not packed:
            if path.stat().st_size != source['bytes']:
                raise ValueError(f'Original H5 size changed at {path}')
            with path.open('rb') as stream:
                if hashlib.file_digest(stream, 'sha256').hexdigest() != digest:
                    raise ValueError(f'Original H5 digest changed at {path}')
        old = frozen.get(source['path'], {})
        row = dict(old, path=str(path), split='train', qualified=True,
                   episode_id=source['episode_id'], terrain=source['terrain'],
                   terrain_level=source['level'], terrain_seed=source['seed'],
                   terrain_geometry_sha256=source['geometry'],
                   friction_static=source['material'][0], friction_dynamic=source['material'][1],
                   train_windows=source['windows'], label_policy=old.get('label_policy','recorded'),
                   source_path=source['path'], source_sha256=digest,
                   state_action_sha256=source['state_action_sha256'])
        with h5py.File(path, 'r') as h:
            if packed and h.attrs['training_source_sha256'] != digest:
                raise ValueError(f'Cache provenance mismatch at {path}')
            if str(h.attrs['split']) != 'train':
                raise ValueError(f'Non-train H5 at {path}')
            row.update(schema=str(h.attrs['schema_version']), frames=len(h['state']),
                       source_qualified=bool(h.attrs['success']))
        rows.append(row)
    if Counter(map(terrain, rows)) != TARGET:
        raise ValueError('Training terrain quota differs from audited index')
    return rows


def development_rows(frozen, directory):
    directory = directory.resolve()
    rows = [r for r in frozen['episodes'] if r['split']=='val' and r['qualified']
            and Path(r['path']).is_file()]
    for summary in sorted(directory.glob('*/recording_summary.json')):
        for member in json.loads(summary.read_text())['files']:
            if not member['success']:
                continue
            path = Path(member['path'])
            if path.parent != summary.parent:
                raise ValueError(f'Unexpected dev path: {path}')
            with h5py.File(path, 'r') as h:
                a = h.attrs
                if str(a['split']) != 'val' or not a['success'] or not a['route_goal_reached']:
                    raise ValueError(f'Dev route data failed at {path}')
                rows.append(dict(path=str(path), episode_id=str(a['episode_id']), split='val',
                                 qualified=True, source_qualified=True, label_policy='recorded',
                                 terrain=str(a['terrain_type']), terrain_level=int(a['terrain_level']),
                                 terrain_seed=int(a['terrain_seed']),
                                 terrain_geometry_sha256=str(a['terrain_geometry_sha256']),
                                 friction_static=float(a['friction_static']),
                                 friction_dynamic=float(a['friction_dynamic']),
                                 train_windows=member['train_windows'], schema=str(a['schema_version']),
                                 frames=len(h['state'])))
    coverage = Counter(map(terrain, rows))
    if set(coverage) != set(TARGET) or min(coverage.values()) < 4:
        raise ValueError(f'Development episodes insufficient: {coverage}')
    return rows


def check_partitions(train, dev, test, historical):
    parts = {'train': train, 'val': dev, 'test': test}
    seen_ids, seen_seeds, seen_geometry = set(), set(), set()
    for split, rows in parts.items():
        ids = {r['episode_id'] for r in rows}
        seeds = {(terrain(r),r['terrain_seed']) for r in rows}
        geometry = {(terrain(r),r['terrain_geometry_sha256']) for r in rows if terrain(r) != 'flat'}
        if len(ids) != len(rows) or ids & seen_ids or seeds & seen_seeds or geometry & seen_geometry:
            raise ValueError(f'Train/development/test leakage at {split}')
        seen_ids |= ids
        seen_seeds |= seeds
        seen_geometry |= geometry
    held = [r for r in historical['episodes'] if r['split'] in ('val','test') and terrain(r) != 'flat']
    if {(terrain(r),r['terrain_seed']) for r in held} & {(terrain(r),r['terrain_seed']) for r in train}:
        raise ValueError('Train overlaps a frozen held-out seed')
    if {(terrain(r),r['terrain_geometry_sha256']) for r in held} & {
            (terrain(r),r['terrain_geometry_sha256']) for r in train}:
        raise ValueError('Train overlaps a frozen held-out geometry')


def strict_dataset(manifest, split, normalizer=None):
    dataset = TeacherDataset(manifest, split=split, normalizer=normalizer,
                             velocity_dropout=.2 if normalizer is not None else 0.,
                             velocity_commands_only=True)
    eligible = [r for r in manifest['episodes'] if r['split']==split and r['qualified']]
    if len(dataset.episodes) != len(eligible) or dataset.skipped_missing:
        raise ValueError(f'Missing or unusable {split} recordings')
    for row, anchors in zip(dataset.episodes, dataset.anchors):
        if len(anchors) != row['train_windows']:
            raise ValueError(f'Window count differs for {row["episode_id"]}')
    return dataset


def fit_train(dataset):
    totals, squares, counts = {}, {}, Counter()
    for number, (row, anchors) in enumerate(zip(dataset.episodes, dataset.anchors), 1):
        with h5py.File(row['path'], 'r') as h:
            history = np.unique(anchors[:,None] + np.arange(-9,1)[None])
            execution = np.unique(anchors[:,None] + np.arange(20)[None])
            state = h['state'][:][history]
            if not np.array_equal(state[:,61:64],h['base_lin_vel'][:][history]):
                raise ValueError(f'Base velocity mapping differs in {row["episode_id"]}')
            state[~h['base_lin_vel_valid'][:][history].astype(bool),61:64] = 0
            chosen = h['depth_selected_indices'][:][anchors]
            now = h['time'][:][anchors,None]
            if (np.any(np.diff(chosen,axis=1) <= 0)
                    or np.any(h['depth_available_time'][:][chosen] > now+1e-6)
                    or not np.allclose(h['depth_selected_age'][:][anchors],
                                       now-h['depth_time'][:][chosen], atol=3e-6,rtol=0)):
                raise ValueError(f'Depth timing differs in {row["episode_id"]}')
            action = h['action'][:][execution]
            raw = h['action_raw'][:][execution]
            clip = float(h.attrs.get('raw_action_clip_value',100.))
            defaults = np.asarray(json_attr(h.attrs,'default_joint_pos'))
            scales = np.asarray(json_attr(h.attrs,'action_scales'))
            if not np.allclose(action,defaults+scales*np.clip(raw,-clip,clip),atol=1e-5,rtol=0):
                raise ValueError(f'Action target formula differs in {row["episode_id"]}')
            cmd = h['command'][:]
            # Short or command-changing demonstrations must not plan into a subsequent command.
            next_change = np.empty(len(cmd), np.int32)
            first = 0
            for end in np.r_[np.flatnonzero(np.any(cmd[1:,:3] != cmd[:-1,:3],axis=1))+1,len(cmd)]:
                next_change[first:end] = end
                first = end
            if np.any(anchors+20 > next_change[anchors]):
                raise ValueError(f'Action horizon crosses a command change in {row["episode_id"]}')
            values = {key:h[key][:] for key in FUTURE_KEYS}
            # Sample across every episode, with fixed anchors for repeatable normalization.
            subset = anchors[::48]
            batches = dict(state=state, command=cmd[history], action=action,
                           future_state=np.concatenate([future_target(values,int(a)) for a in subset]))
            for key, data in batches.items():
                f64 = data.astype(np.float64)
                if not np.isfinite(f64).all():
                    raise ValueError(f'Nonfinite {key} statistics in {row["episode_id"]}')
                totals[key] = totals.get(key, 0) + f64.sum(axis=0)
                squares[key] = squares.get(key, 0) + np.square(f64).sum(axis=0)
                counts[key] += len(f64)
        if number % 500 == 0:
            print(json.dumps({'event':'normalization','episodes':number}), flush=True)
    fields = {}
    for key, total in totals.items():
        mean = total/counts[key]
        std = np.sqrt(np.maximum(0., squares[key]/counts[key]-np.square(mean)))
        std[std<1e-5] = 1.
        if key == 'future_state':
            mean[CONTACT_SLICE], std[CONTACT_SLICE] = 0., 1.
        fields[key] = dict(mean=mean.tolist(), std=std.tolist(), count=counts[key])
    return dict(fit_split='train', fit_seeds=dataset.manifest['split_seeds']['train'],
                fit_episode_ids=[r['episode_id'] for r in dataset.episodes],
                future_offset_steps=1, fields=fields)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--index', type=Path, required=True)
    parser.add_argument('--frozen', type=Path, required=True)
    parser.add_argument('--dev', type=Path, required=True)
    parser.add_argument('--out', type=Path, required=True)
    args = parser.parse_args()
    frozen = json.loads(args.frozen.read_text())
    train = make_train_rows(json.loads(args.index.read_text()), frozen)
    dev = development_rows(frozen, args.dev)
    test = [row for row in frozen['episodes'] if row['split']=='test']
    check_partitions(train, dev, test, frozen)
    splits = dict(train=train, val=dev, test=test)
    manifest = dict(schema='teacher_dataset_manifest_v2', episodes=train+dev+test,
                    history=10, horizon=20, future_offset_steps=1, target_frame=frozen['target_frame'],
                    split_seeds={key:sorted({r['terrain_seed'] for r in rows}) for key,rows in splits.items()},
                    observation_command_dims=3, heldout_scene_ids=frozen['heldout_scene_ids'],
                    expected_episodes={key:len(splits[key]) for key in ('train','val')},
                    expected_windows={key:sum(r['train_windows'] for r in splits[key]) for key in ('train','val')})
    train_dataset = strict_dataset(manifest, 'train')
    dev_dataset = strict_dataset(manifest, 'val')
    args.out.mkdir(parents=True, exist_ok=True)
    normalization = fit_train(train_dataset)
    write_json(args.out/'manifest.json', manifest)
    write_json(args.out/'normalizer.json', normalization)
    write_json(args.out/'preflight.json', dict(time=datetime.now(timezone.utc).isoformat(),
                train=dict(Counter(map(terrain,train))), dev=dict(Counter(map(terrain,dev))),
                windows={'train':len(train_dataset),'val':len(dev_dataset)}))
    print('G1_DATA_READY', args.out, flush=True)


if __name__ == '__main__':
    main()
