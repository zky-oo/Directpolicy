"""Audit the effective and independently computed actions in a prefix replay."""
import argparse
import json
from pathlib import Path

import numpy as np

from inspect_traces import validate_pair


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('directory', type=Path)
    parser.add_argument('--reference', type=Path, required=True)
    args = parser.parse_args()

    path = args.directory / 'trace.npz'
    ref_path = args.reference / 'trace.npz'
    result = json.loads((args.directory / 'result.json').read_text())
    replay = dict(np.load(path))
    ref = dict(np.load(ref_path))
    records = validate_pair(ref_path, path, result)

    mask = replay['replay_applies']
    switches = replay['start_switch']
    ticks = replay['step'][:, None]
    expected_mask = (ticks <= int(replay['replay_last_switch'])) & (ticks < switches)
    if not np.array_equal(mask, expected_mask) or np.any(mask & replay['teacher_use']):
        raise RuntimeError('Teacher and replay masks are inconsistent')
    for key in ('student_raw', 'student_target', 'raw_exec', 'enqueued'):
        if not np.array_equal(replay[key][mask], ref[key][:len(mask)][mask]):
            raise RuntimeError(f'Replayed {key} violates the original trace')
    for episode in records:
        eid = episode['env']
        s = episode['switch']
        for key in ('student_raw', 'student_target'):
            diff = np.abs(replay['online_' + key][:s, eid] - ref[key][:s, eid])
            changed = np.flatnonzero(np.any(diff != 0, axis=-1))
            episode['online_' + key] = dict(first_difference_tick=int(changed[0]) if len(changed) else None,
                                           changed_ticks=len(changed), max_abs_delta=float(diff.max(initial=0.0)))
        episode['all_reference_controls_before_switch_replayed'] = bool(mask[:s, eid].all())
    print(json.dumps(dict(result={k: v for k, v in result.items() if k != 'rows'}, pair=records), indent=2))


if __name__ == '__main__':
    main()
