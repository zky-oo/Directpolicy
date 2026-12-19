"""Compare one genuine offline loader sample against the simulator adapter."""
from collections import deque
import argparse
import json
from pathlib import Path

import h5py
import numpy as np
import torch

from sim_adapter import StudentSmokeAdapter
from teacher_recording_v2.teacher_dataset import TeacherDataset


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--manifest', required=True)
    p.add_argument('--normalizer', required=True)
    args = p.parse_args()
    dataset = TeacherDataset(args.manifest, split='train', normalizer=args.normalizer,
                             velocity_dropout=0, velocity_commands_only=True)
    expected = dataset[0]['obs']
    episode = dataset.episodes[0]
    anchor = int(dataset.anchors[0][0])
    adapter = StudentSmokeAdapter.__new__(StudentSmokeAdapter)
    adapter.stats = json.loads(Path(args.normalizer).read_text())['fields']
    adapter.count, adapter.device = 1, torch.device('cpu')
    with h5py.File(episode['path'], 'r') as f:
        adapter.state_history = deque(f['state'][anchor-9:anchor+1][:, None, :], maxlen=10)
        adapter.velocity_history = deque(f['base_lin_vel_valid'][anchor-9:anchor+1][:, None].astype(bool), maxlen=10)
        adapter.command_history = deque(f['command'][anchor-9:anchor+1][:, None, :3].astype(np.float32), maxlen=10)
        indexes = f['depth_selected_indices'][anchor]
        ages = f['depth_selected_age'][anchor]
        class Bank:
            data = [{'depth': f['depth'][:], 'depth_valid': f['depth_valid'][:]}]
            def select(self, eid, now):
                return indexes, ages, 0
        actual = adapter.observation(Bank(), float(f['time'][anchor]))
    result = {}
    for key in ('state', 'depth', 'depth_valid', 'depth_age', 'base_velocity_valid', 'command'):
        left, right = expected[key], actual[key][0]
        if left.dtype == torch.bool:
            difference = 0.0 if torch.equal(left, right) else 1.0
        else:
            difference = float((left - right).abs().max())
        result[key] = difference
        if difference > 1e-6:
            raise RuntimeError('Offline and simulator observation differ: ' + key)
    print(json.dumps({'episode_id': episode['episode_id'], 'anchor': anchor,
                      'maximum_absolute_difference': result}), flush=True)


if __name__ == '__main__':
    main()
