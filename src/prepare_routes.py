"""Prepare joint-training data for stairs and slopes from verified manifests."""
import argparse
from collections import Counter
import json
from pathlib import Path

from prepare_g1 import check_partitions, fit_train, strict_dataset, terrain, write_json
from stop_replay import StopReplay
from train import sha256
from train_g1 import STAIR_SLOPE, STAIR_SOURCES


def load(path):
    return json.loads(path.read_text())


def scene(row):
    return tuple(row[k] for k in ('terrain', 'terrain_seed', 'terrain_geometry_sha256',
                                  'friction_static', 'friction_dynamic'))


def prepare(base_path, replay_path, pose_path, out):
    base, replay = load(base_path), load(replay_path)
    base_sha, replay_sha = sha256(base_path), sha256(replay_path)
    if replay['base_manifest_sha256'] != base_sha or replay['upper_reference_sha256'] != sha256(pose_path):
        raise ValueError('Stair replay provenance differs from the base manifest or reference pose')
    splits = {
        split: [row for row in base['episodes'] if row['split'] == split
                and terrain(row) in STAIR_SLOPE and (split == 'test' or row['qualified'])]
        for split in ('train', 'val', 'test')
    }
    if Counter(map(terrain, splits['train'])) != {kind: 1000 for kind in STAIR_SLOPE}:
        raise ValueError('Expected 1,000 original demonstrations in each terrain')
    expected = {(kind, source): 125 for kind in STAIR_SLOPE[:2] for source in STAIR_SOURCES}
    corrections = replay['episodes']
    if Counter((row['terrain'], row['source']) for row in corrections) != expected:
        raise ValueError('Expected 125 episodes per stair direction and replay source')
    original_scenes = {scene(row) for row in splits['train']}
    for row in corrections:
        if (row['split'] != 'train' or not row['qualified'] or not row['native_success']
                or scene(row) not in original_scenes):
            raise ValueError(f"Invalid stair replay: {row['episode_id']}")
        StopReplay.verify_episode(row, replay, False)
    splits['train'].extend(dict(row, stair_replay_source=row['source']) for row in corrections)
    check_partitions(splits['train'], splits['val'], splits['test'], base)

    fields = ('schema', 'history', 'horizon', 'future_offset_steps', 'target_frame', 'observation_command_dims')
    manifest = {key: base[key] for key in fields}
    manifest.update(
        terrain_scope=dict(allowed_terrains=list(STAIR_SLOPE), original_demonstration_sha256=base_sha,
                           retained_base_train_episodes=3000, stair_replay_sha256=replay_sha,
                           stair_replay_episodes=500),
        episodes=[row for rows in splits.values() for row in rows],
        split_seeds={split: sorted({row['terrain_seed'] for row in rows}) for split, rows in splits.items()},
        expected_episodes={split: len(splits[split]) for split in ('train', 'val')},
        expected_windows={split: sum(row['train_windows'] for row in splits[split]) for split in ('train', 'val')},
    )
    train, val = [strict_dataset(manifest, split) for split in ('train', 'val')]
    if set(map(terrain, val.episodes)) != set(STAIR_SLOPE):
        raise ValueError('Validation coverage must include stairs up, stairs down and slopes')
    out.mkdir(parents=True, exist_ok=True)
    norm = fit_train(train)
    write_json(out/'manifest.json', manifest)
    write_json(out/'normalizer.json', norm)
    write_json(out/'preflight.json', dict(
        train=Counter(map(terrain, train.episodes)), val=Counter(map(terrain, val.episodes)),
        train_total_windows=len(train), split_counts={key: len(rows) for key, rows in splits.items()},
        manifest_sha256=sha256(out/'manifest.json'), normalizer_sha256=sha256(out/'normalizer.json'),
    ))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    for option in ('base-manifest', 'stair-replay', 'reference-pose', 'out'):
        parser.add_argument('--'+option, type=Path, required=True)
    args = parser.parse_args()
    prepare(args.base_manifest, args.stair_replay, args.reference_pose, args.out)
