"""Read every Stage 1 receipt and HDF5 episode and print the verification report."""
from collections import Counter, defaultdict
import csv
import hashlib
import json
import math
from pathlib import Path
import statistics
import subprocess

import h5py
import numpy as np
import yaml


WORK = Path('/var/tmp/g1_head_stairs_20261127')
REF = Path('/var/tmp/g1_reference_continuity_20261121')
LOGS = WORK / 'stage1_logs'
RUNS = [
    ('flat_turn_dly', 'train', range(71001, 71009)),
    ('flat_turn_dly', 'val', range(71101, 71103)),
    ('stairs_dly25', 'train', range(72001, 72007)),
    ('stairs_dly25', 'val', range(72101, 72103)),
]
PROFILES = ('fwd', 'inplace_left', 'inplace_right', 'walk_turn_left', 'walk_turn_right', 'stairs_dly25')


def read_json(path):
    return json.loads(path.read_text())


def heading(q):
    x, y, z, w = q.T.astype(np.float64)
    return np.arctan2(2 * (w * z + x * y), 1 - 2 * (y * y + z * z))


def verify_flat(h, command, metrics, stand):
    np.testing.assert_array_equal(h['joint_pos'][0], stand)
    vx, vy, yaw_rate, is_stand, height = command.T
    active = (vx > 0) | (yaw_rate != 0)
    np.testing.assert_array_equal(is_stand, ~active)
    assert not vy.any() and not height.any()
    indices = np.flatnonzero(active)
    assert indices[0] == 70 and np.all(np.diff(indices) == 1) and indices[-1] <= 386
    fwd_peak = float(vx.max())
    yaw_peak = float(yaw_rate[np.argmax(np.abs(yaw_rate))])
    profile = 'fwd' if not yaw_peak else 'walk_turn' if fwd_peak else 'inplace'
    if yaw_peak:
        profile += '_left' if yaw_peak > 0 else '_right'
    assert profile == metrics['profile']
    prior_yaw = heading(h['root_rot'][:])
    dyaw = (heading(h['post_root_rot'][:]) - prior_yaw + np.pi) % (2 * np.pi) - np.pi
    yaw_mid = prior_yaw + 0.5 * dyaw
    dx, dy = (h['post_root_pos'][:, :2] - h['root_pos'][:, :2]).T
    dt = float(h.attrs['control_dt'])
    for name, measured, requested in (
        ('vx_ratio', np.cos(yaw_mid) * dx + np.sin(yaw_mid) * dy, vx),
        ('yaw_ratio', dyaw, yaw_rate),
    ):
        window = requested != 0
        if window.any():
            ratio = measured[window].sum() / (requested[window].sum(dtype=np.float64) * dt)
            np.testing.assert_allclose(ratio, metrics[name], rtol=0, atol=2e-5)
        else:
            assert metrics[name] is None
    vx_ratio, yaw_ratio = metrics['vx_ratio'], metrics['yaw_ratio']
    stop_speed = float(np.hypot(dx[-50:], dy[-50:]).mean() / dt)
    stop_yaw = float(np.abs(dyaw[-50:]).mean() / dt)
    np.testing.assert_allclose([stop_speed, stop_yaw],
                               [metrics['stop_speed_m_s'], metrics['stop_abs_yaw_rad_s']], rtol=0, atol=2e-5)
    checks = {
        'survival': len(command) == 500 and not h['native_termination'][:].any(),
        'forward tracking': vx_ratio is None or 0.60 <= vx_ratio <= 1.40,
        'yaw tracking': yaw_ratio is None or yaw_ratio >= 0.70,
        'stop': len(command) >= 50 and not active[-50:].any() and stop_speed <= 0.12 and stop_yaw <= 0.20,
    }
    return profile, fwd_peak, yaw_peak, checks


def verify_episode(row, split, seed, flat, cfg, stand, reference, camera_hash):
    path = Path(row['path'])
    with h5py.File(path, 'r') as h:
        attrs = h.attrs
        cmd = h['command'][:]
        assert attrs['split'] == split and attrs['terrain_seed'] == seed
        assert attrs['terrain_type'] == ('flat' if flat else 'stairs_up') and bool(attrs['d435_fov_mask'])
        assert bool(attrs['ref_locked']) and attrs['camera_pose_sha256'] == camera_hash
        assert np.isclose(attrs['control_dt'], 0.02) and np.isclose(attrs['physics_dt'], 0.005)
        assert (cmd[:, 0] >= 0).all()
        delay = int(attrs['delay_substeps'])
        assert delay in ((3, 4, 5) if flat else (4, 5)) and np.isclose(attrs['action_delay_s'], delay * .005)
        assert len(cmd) == row['frames'] == attrs['length']
        np.testing.assert_array_equal(h['ref_upper_dof'][:], np.broadcast_to(reference, (len(cmd), 14)))
        holes = h['depth_valid'][:] == 0
        assert holes.any() and (h['depth'][:][holes] == 2000).all()
        default = np.asarray(json.loads(attrs['default_joint_pos']), dtype=np.float32)
        targets = np.repeat(h['action'][:], 4, axis=0)
        expected = np.concatenate((np.tile(default, (delay, 1)), targets[:-delay]), axis=0)
        np.testing.assert_array_equal(h['physics_q_target_applied'][:].reshape(-1, 29), expected)
        kp = np.asarray(json.loads(attrs['pd_kp']), dtype=np.float32)
        kd = np.asarray(json.loads(attrs['pd_kd']), dtype=np.float32)
        torque_limit = np.asarray(json.loads(attrs['effort_limits_Nm']), dtype=np.float32)
        target = expected.reshape(-1, 4, 29)
        unclipped = kp * (target - h['physics_q_pre'][:]) - kd * h['physics_dq_pre'][:]
        np.testing.assert_allclose(h['physics_tau_applied'][:], np.clip(unclipped, -torque_limit, torque_limit), atol=5e-4)
        np.testing.assert_array_equal(h['physics_tau_saturated'][:], np.abs(unclipped) > torque_limit)
        for key in ('static', 'dynamic'):
            value = cfg['terrain']['terrain_term'][key + '_friction']
            assert attrs['friction_' + key] == value
            np.testing.assert_allclose(h['friction_' + key][:], value)
        if flat:
            metrics, = row['flat_command_tracking']
            assert json.loads(attrs['flat_command_tracking']) == [metrics]
            profile, vx, yaw, checks = verify_flat(h, cmd, metrics, stand)
        else:
            metrics = {}
            profile, vx, yaw = 'stairs_dly25', float(cmd[0, 0]), 0.0
            assert np.all(cmd[:, 0] == cmd[0, 0]) and not cmd[:, 1:3].any()
            assert attrs['goal_distance_m'] == 2.5
            checks = {
                'survival': len(cmd) == 650 and not h['native_termination'][:].any(),
                'route goal': bool(h['route_goal_reached'][-1]),
            }
        actual_limit_excess = math.degrees(float(h['joint_limit_excess_physics'][:].max()))
        np.testing.assert_allclose(actual_limit_excess, row['joint_limit_excess_deg'], rtol=0, atol=1e-5)
        checks['joint limits'] = actual_limit_excess <= 10
        assert bool(attrs['success']) == row['success'] == all(checks.values())
        failures = [check for check, passed in checks.items() if not passed]
        return dict(row, profile=profile, vx=vx, yaw=yaw, metrics=metrics, failures=failures,
                    delay=delay, invalid_pixels=int(holes.sum()), checkpoint=attrs['teacher_ckpt'],
                    checkpoint_hash=attrs['checkpoint_sha256'])


def ratio(count, total):
    return f'{count}/{total} ({count / total:.2%})'


def main():
    stand = np.asarray(read_json(WORK / 'forward_stand_command.json')['stand_q'], dtype=np.float32)
    ref = np.asarray(read_json(REF / 'reference_pose.json')['pose_rad'], dtype=np.float32)
    camera = WORK / 'camera.json'
    camera_hash = hashlib.sha256(camera.read_bytes()).hexdigest()
    camera_pose = read_json(camera)
    assert camera_pose['rpy_deg'] == [0.0, 47.6, 0.0]
    expected_runs = [f'{prefix}_{seed}' for prefix, _, seeds in RUNS for seed in seeds]
    discovered = sorted(p.name for pattern in ('flat_turn_dly_71*', 'stairs_dly25_72*') for p in WORK.glob(pattern) if p.is_dir())
    assert sorted(expected_runs) == discovered, (expected_runs, discovered)

    runs = []
    episodes = []
    for prefix, split, seeds in RUNS:
        for seed in seeds:
            root = WORK / f'{prefix}_{seed}'
            summary = root / 'recording_summary.json'
            config = root / 'resolved_config.yaml'
            rec = read_json(summary)
            cfg = yaml.safe_load(config.read_text())
            assert cfg['training']['num_envs'] == rec['episodes'] == len(rec['files']) == 4
            params = cfg['camera']['terms']['warp_depth']['params']
            front_depth = params['poses']['front_depth']
            assert (front_depth['camera_body_link'], front_depth['camera_offset'], front_depth['camera_rotation']) == (
                camera_pose['body_link'], camera_pose['xyz_m'], camera_pose['rpy_deg'])
            assert params['fov_randomization']['enable'] is False
            assert sorted(Path(row['path']) for row in rec['files']) == sorted(root.glob('episode_*.h5'))
            flat = prefix == 'flat_turn_dly'
            rows = [verify_episode(row, split, seed, flat, cfg, stand, ref, camera_hash) for row in rec['files']]
            assert rec['qualified'] == sum(row['success'] for row in rows)
            assert rec['bytes'] == sum(Path(row['path']).stat().st_size for row in rows)
            delay, = set(row['delay'] for row in rows)
            if flat:
                assert [row['profile'] for row in rows] in ([PROFILES[0], which, *PROFILES[3:5]] for which in PROFILES[1:3])
            else:
                assert [row['terrain_level'] for row in rows] == [4, 5, 6, 7]
            terrain = cfg['terrain']['terrain_term']
            gpu_csv = LOGS / f'{root.name}.gpu.csv'
            with gpu_csv.open() as stream:
                gpu = list(csv.DictReader(stream, skipinitialspace=True))
            runs.append(dict(summary=summary, config=config, progress=root / 'progress.json', split=split, delay=delay,
                             rec=rec, kind='flat' if flat else 'stairs', pushes=sum(row['push_count'] for row in rows),
                             static=terrain['static_friction'], dynamic=terrain['dynamic_friction'],
                             gpu_csv=gpu_csv, gpu_peak=max(int(s['used_mib']) for s in gpu),
                             gpu_min_free=min(int(s['free_mib']) for s in gpu)))
            episodes.extend(rows)

    checkpoint, = set(row['checkpoint'] for row in episodes)
    checkpoint_hash, = set(row['checkpoint_hash'] for row in episodes)
    assert hashlib.sha256(Path(checkpoint).read_bytes()).hexdigest() == checkpoint_hash
    print('# G1 Stage 1 collection verification\n')
    print(f'Host `training-host`\n\nWorkdir `{WORK}`\n')
    print(f'Frozen Teacher `{checkpoint}`\n\nSHA-256 `{checkpoint_hash}`\n')
    print(f'Collection driver `{WORK / "run_stage1_collection.sh"}` ran the batches sequentially, '
          'with four environments per batch. The training-server commands, stdout and stderr are in the log bundle.\n')
    print(f'Overall qualification **{ratio(sum(row["success"] for row in episodes), len(episodes))}**. Target is 85%.\n')
    for group, members in (
        ('Train', [row for row in episodes if row['split'] == 'train']),
        ('Validation', [row for row in episodes if row['split'] == 'val']),
        ('Flat', [row for row in episodes if row['profile'] != 'stairs_dly25']),
        ('Stairs', [row for row in episodes if row['profile'] == 'stairs_dly25']),
    ):
        print(f'- {group} {ratio(sum(row["success"] for row in members), len(members))}')
    print('\n## Successful episode counts\n')
    print('| Profile | Train | Val | Total |\n|---|---:|---:|---:|')
    passed = Counter((row['profile'], row['split']) for row in episodes if row['success'])
    planned = Counter((row['profile'], row['split']) for row in episodes)
    for profile in PROFILES:
        tr, va = ((profile, split) for split in ('train', 'val'))
        print(f'| {profile} | {passed[tr]}/{planned[tr]} | {passed[va]}/{planned[va]} | '
              f'{passed[tr] + passed[va]}/{planned[tr] + planned[va]} |')

    print('\n## Teacher walk-and-turn yaw tracking\n')
    print('Ratios use signed measured heading change divided by integrated commanded yaw over the active window, including ramps. Aggregates include all recorded train and validation episodes.\n')
    print('Flat qualification requires a forward body-frame displacement ratio of 0.60–1.40 where commanded, '
          'a yaw ratio of at least 0.70 where commanded, and a settled final second with mean planar speed '
          'at most 0.12 m/s and mean absolute yaw rate at most 0.20 rad/s. '
          'The episode must survive 10.0 s with actual joint limit excess at most 10°.\n')
    print('| Delay substeps | Delay ms | Profile | n | Mean | Min | Max |\n|---:|---:|---|---:|---:|---:|---:|')
    yaw_groups = defaultdict(list)
    for row in episodes:
        if row['profile'] in PROFILES[3:5]:
            yaw_groups[row['delay'], row['profile']].append(row['metrics']['yaw_ratio'])
    for (delay, profile), values in sorted(yaw_groups.items()):
        print(f'| {delay} | {delay * 5} | {profile} | {len(values)} | {statistics.mean(values):.9f} | {min(values):.9f} | {max(values):.9f} |')

    print('\n## Threshold misses\n')
    for run in runs:
        rec = run['rec']
        if rec['qualified'] / rec['episodes'] < .70:
            print(f'- Run below 70% `{run["summary"]}` {ratio(rec["qualified"], rec["episodes"])}')
    if all(run['rec']['qualified'] / run['rec']['episodes'] >= .70 for run in runs):
        print('- Runs below 70%: 0')
    low_yaw = [row for row in episodes if row['delay'] == 5 and row['metrics'].get('yaw_ratio') is not None
               and row['metrics']['yaw_ratio'] < .70]
    print(f'- 25 ms episodes below 0.70 yaw ratio: {len(low_yaw)}')
    for row in low_yaw:
        print(f'  - `{row["path"]}` {row["profile"]} {row["metrics"]["yaw_ratio"]!r}')
    for row in episodes:
        if row['failures']:
            print(f'- Failed `{row["path"]}` {row["profile"]}, {", ".join(row["failures"])}, {row["frames"]} frames, '
                  f'{row["distance_m"]!r} m, joint limit excess {row["joint_limit_excess_deg"]!r}°')

    print('\n## Per-run receipts\n')
    print('| Exact summary path | Split | Delay substeps | Static / dynamic | Applied pushes | Passed | Peak GPU used / min free MiB |')
    print('|---|---|---:|---:|---:|---:|---:|')
    for run in runs:
        rec = run['rec']
        print(f'| `{run["summary"]}` | {run["split"]} | {run["delay"]} | {run["static"]:.2f} / {run["dynamic"]:.2f} | '
              f'{run["pushes"]} | {ratio(rec["qualified"], rec["episodes"])} | {run["gpu_peak"]} / {run["gpu_min_free"]} |')

    print('\n## Episode files\n')
    print('| Exact HDF5 path | Profile | Lvl | Command vx / yaw | Frames | Passed | vx ratio | yaw ratio |')
    print('|---|---|---:|---:|---:|---|---:|---:|')
    for row in episodes:
        metrics = row['metrics']
        def show(value):
            return '—' if value is None else repr(value)
        print(f'| `{row["path"]}` | {row["profile"]} | {row["terrain_level"]} | {row["vx"]:.2f} / {row["yaw"]:+.2f} | '
              f'{row["frames"]} | {row["success"]} | {show(metrics.get("vx_ratio"))} | {show(metrics.get("yaw_ratio"))} |')

    print('\n## Audit files\n')
    print(f'- Collection log `{LOGS / "collection.log"}`')
    for run in runs:
        print(f'- `{run["config"]}` · `{run["progress"]}` · `{run["gpu_csv"].with_name(run["gpu_csv"].name.replace(".gpu.csv", ".log"))}` · `{run["gpu_csv"]}`')
    for name in ('collect_head_flat_turn_delayed.py', 'collect_head_flat_clean.py', 'collect_head_flat_delayed.py',
                 'collect_head_stairs_delayed.py', 'collect_head_stairs_ref_v2.py', 'substep_delay.py',
                 'run_stage1_collection.sh', 'verify_stage1_collection.py', 'camera.json', 'forward_stand_command.json'):
        print(f'- `{WORK / name}`')
    print(f'- `{REF / "reference_pose.json"}`')
    print(f'- `{REF / "reference/teacher_flat_collection/record_flat_episodes.py"}`')
    print(f'- `{REF / "reference/teacher_recording_v2/record_episodes.py"}`')
    print(f'- `{REF / "eval/student_adapter.py"}`')
    print(f'\nVerified {sum(row["invalid_pixels"] for row in episodes):,} invalid depth pixels at exactly 2,000 mm. '
          f'Applied target delays and reference poses matched exactly in all {len(episodes)} episodes. '
          f'HDF5 total {sum(row["bytes"] for row in episodes):,} bytes.\n')
    df = subprocess.check_output(['df', '-h', '/var/tmp'], text=True)
    df_bytes = subprocess.check_output(['df', '-B1', '--output=avail', '/var/tmp'], text=True)
    assert int(df_bytes.splitlines()[-1]) >= 8 * 1024**3
    print(f'```text\n$ df -h /var/tmp\n{df}$ df -B1 --output=avail /var/tmp\n{df_bytes}```')


if __name__ == '__main__':
    main()
