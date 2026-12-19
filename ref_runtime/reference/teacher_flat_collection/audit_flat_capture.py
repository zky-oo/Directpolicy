"""Check every flat recording against its planned commands, sensors, and outcome."""
import argparse
from collections import Counter, defaultdict
import hashlib
import json
import math
from pathlib import Path
import shutil

import h5py
import numpy as np

from flat_protocol import ENVIRONMENTS, causal_command_windows, command_schedule, score_tracking


def audit(root, expected_cases):
    plan = json.loads((root / 'collection_plan.json').read_text())
    planned = {row['case']: row for row in plan['cases']}
    summaries = sorted(root.glob('*/recording_summary.json'))
    assert len(summaries) == expected_cases
    rows = []
    for summary_path in summaries:
        case = planned[summary_path.parent.name]
        summary = json.loads(summary_path.read_text())
        files = sorted(summary_path.parent.glob('episode_*.h5'))
        assert len(files) == summary['episodes'] == ENVIRONMENTS
        schedule = command_schedule(case['seed'])
        for env_index, path in enumerate(files):
            with h5py.File(path, 'r') as f:
                attrs = f.attrs
                command = f['command'][:]
                length = len(command)
                expected = schedule[:, env_index]
                assert np.array_equal(command, expected[:length])
                assert attrs['flat_schedule_sha256'] == hashlib.sha256(expected[:, :3].tobytes()).hexdigest()
                assert attrs['terrain_type'] == 'flat' and attrs['split'] == case['split']
                assert attrs['terrain_seed'] == case['seed']
                assert attrs['friction_static'] == case['friction_static']
                assert attrs['friction_dynamic'] == case['friction_dynamic']
                assert not attrs['route_goal_applicable'] and not f['push_flag'][:].any()
                assert not any(key in f for key in ('action_class', 'motion_class', 'terrain_id'))
                assert json.loads(attrs['recorder_source_sha256']) == plan['source_sha256']
                assert min(json.loads(attrs['teacher_command_observation_checks']).values()) >= length
                dt = float(attrs['control_dt'])
                segments, rmse = score_tracking(command, f['root_pos'][:], f['root_rot'][:],
                                                f['post_root_pos'][:], f['post_root_rot'][:], dt)
                assert [segment['tracked'] for segment in segments] == [
                    segment['tracked'] for segment in json.loads(attrs['flat_command_tracking'])]
                assert math.isclose(rmse, attrs['vx_rmse'], abs_tol=1e-6)
                max_excess = float(f['joint_limit_excess_physics'][:].max())
                assert math.isclose(max_excess, float(attrs['joint_limit_excess_rad']), abs_tol=1e-6)
                terminated = bool(f['native_termination'][:].any())
                tracked = len(segments) == 5 and all(segment['tracked'] for segment in segments)
                qualified = length == len(schedule) and not terminated and tracked and max_excess <= math.radians(10)
                assert qualified == bool(attrs['success'])

                raw_depth = f['depth_valid']
                assert raw_depth.shape[1:] == (54, 96) and len(raw_depth) <= 600
                assert length < len(schedule) or len(raw_depth) == 600
                frame_valid = f['valid'][:].astype(bool)
                expected_windows = frame_valid & causal_command_windows(command)
                expected_windows[:9] = False
                expected_windows[max(0, length-20):] = False
                if not qualified:
                    expected_windows[:] = False
                actual_windows = f['train_window_valid'][:].astype(bool)
                assert np.array_equal(expected_windows, actual_windows)
                t = np.flatnonzero(actual_windows)
                indices = f['depth_selected_indices'][:][t]
                assert (indices >= 0).all() and (np.diff(indices, axis=1) > 0).all()
                assert (f['depth_available_time'][:][indices] <= f['time'][:][t, None]+1e-6).all()
                rows.append(dict(episode_id=str(attrs['episode_id']), path=str(path), case=case['case'],
                                 split=case['split'], seed=case['seed'], material=case['material'],
                                 env_index=env_index, bytes=path.stat().st_size, frames=length,
                                 depth_frames=len(raw_depth), depth_valid_fraction=float(raw_depth[:].mean()),
                                 geometry=str(attrs['terrain_geometry_sha256']),
                                 success=qualified, native_termination=terminated,
                                 all_segments_tracked=tracked, joint_excess_deg=math.degrees(max_excess),
                                 vx_rmse=rmse, windows=len(t), segments=segments))
    assert len({row['episode_id'] for row in rows}) == len(rows)
    assert len({row['geometry'] for row in rows}) == 1
    split_stats = defaultdict(Counter)
    for row in rows:
        count = split_stats[row['split']]
        count['recorded'] += 1
        count['qualified'] += int(row['success'])
        count['windows'] += row['windows']
    return {
        'cases': len(summaries), 'recorded': len(rows), 'qualified': sum(row['success'] for row in rows),
        'by_split': {split: dict(count) for split, count in split_stats.items()},
        'depth_valid_fraction_mean': float(np.mean([row['depth_valid_fraction'] for row in rows])),
        'below_depth_80pct': sum(row['depth_valid_fraction'] < .8 for row in rows),
        'actual_joint_excess_max_deg': max(row['joint_excess_deg'] for row in rows),
        'hdf_bytes': sum(row['bytes'] for row in rows), 'free_bytes': shutil.disk_usage(root).free,
        'episodes': rows,
    }


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('data', type=Path)
    parser.add_argument('--cases', type=int, required=True)
    parser.add_argument('--minimum-qualified', type=int, default=0)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    result = audit(args.data, args.cases)
    args.output.write_text(json.dumps(result, indent=2, allow_nan=False)+'\n')
    print(json.dumps({key: value for key, value in result.items() if key != 'episodes'}))
    if result['qualified'] < args.minimum_qualified:
        raise SystemExit('Too few qualified pilot episodes to expand the collection')
