"""Choose an observed steady flat reference that covers both stand and walk."""

import argparse
import hashlib
import json
from pathlib import Path

import h5py
import numpy as np

from restore_upper_reference import FIELD


def fit(manifest_path, sidecar):
    rows = json.loads(manifest_path.read_text())['episodes']
    examples = []
    source = []
    with h5py.File(sidecar, 'r') as references:
        for row in rows:
            if not (row['split'] == 'train' and row['qualified'] and row['terrain_level'] == 0):
                continue
            with h5py.File(row['path'], 'r') as f:
                ref = f[FIELD][:] if FIELD in f else references[row['source_sha256']][:]
                command = f['command'][:, :3]
            # Sample one-second intervals after the command has been active for a full second.
            for tick in range(50, len(ref)-50, 25):
                if not np.all(command[tick-50:tick+50] == command[tick]):
                    continue
                window = ref[tick:tick+50]
                if np.abs(window-ref[tick]).mean(axis=1).max() > .035:
                    continue
                stand = bool(not command[tick].any())
                examples.append(ref[tick])
                source.append((stand, row['episode_id'], tick))
    x = np.stack(examples)
    is_stand = np.asarray([row[0] for row in source])
    walk, stand = x[~is_stand], x[is_stand]
    center = .5*(np.median(walk, axis=0) + np.median(stand, axis=0))
    best = int(np.abs(stand-center).mean(axis=1).argmin())
    pose = stand[best]
    _, episode, tick = source[np.flatnonzero(is_stand)[best]]
    return dict(pose_rad=pose.tolist(), source_episode=episode, source_tick=int(tick),
                walk_windows=len(walk), stand_windows=len(stand),
                walk_median_distance_rad=float(np.median(np.abs(walk-pose).mean(1))),
                stand_median_distance_rad=float(np.median(np.abs(stand-pose).mean(1))),
                train_manifest_sha256=hashlib.sha256(manifest_path.read_bytes()).hexdigest())


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('manifest', type=Path)
    parser.add_argument('sidecar', type=Path)
    parser.add_argument('output', type=Path)
    args = parser.parse_args()
    record = fit(args.manifest, args.sidecar)
    pending = args.output.with_suffix('.partial')
    pending.write_text(json.dumps(record, indent=2, allow_nan=False)+'\n')
    pending.replace(args.output)
