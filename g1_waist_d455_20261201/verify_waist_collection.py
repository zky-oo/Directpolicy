"""Verify each waist D455 receipt, HDF5 file, and collection threshold."""
import isaacgym  # before importing the collector modules
from collections import Counter
import hashlib
import json
import math
from pathlib import Path
import re
import subprocess

import h5py
import numpy as np
import yaml

from waist_camera import CAMERA, CAMERA_POSE_SHA
from collect_waist_flat_clean import command_schedule as clean_schedule, qualification as clean_qualification
from collect_waist_flat_turn_delayed import command_schedule as turn_schedule

WORK = Path(__file__).resolve().parent
REF = Path('/var/tmp/g1_reference_continuity_20261121')
CHECKPOINT = REF / 'rpl_training/data/models/stairs_up/20261016_222329/model_74998.pt'
TEACHER_SHA = 'e89febf95b6e35e7de1ee5cf82531b068db3a7d5603d0d8fb3eddb538cb1c7a5'
LOGS = WORK / 'stage1_logs'
RECIPES = {
    'flat_turn_dly': 'waist_d455_clean_flat_turn_delayed',
    'flat_clean': 'waist_d455_clean_flat',
    'stairs_dly': 'waist_d455_clean_stairs',
}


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


def verify_episode(row, split, seed, kind, cfg, stand, reference, spec):
    flat = kind != 'stairs_dly'
    path = Path(row['path'])
    with h5py.File(path, 'r') as h:
        attrs = h.attrs
        cmd = h['command'][:]
        assert attrs['split'] == split and attrs['terrain_seed'] == seed
        assert attrs['terrain_type'] == ('flat' if flat else 'stairs_up') and attrs['d455_fov_mask'] == True
        assert attrs['ref_locked'] == True and attrs['camera_pose_sha256'] == CAMERA_POSE_SHA
        assert np.isclose(attrs['control_dt'], 0.02) and np.isclose(attrs['physics_dt'], 0.005)
        assert (cmd[:, 0] >= 0).all()
        delay = int(attrs['delay_substeps'])
        assert delay == spec['delay'] and np.isclose(attrs['action_delay_s'], delay * .005)
        assert attrs['action_delay_ms'] == delay * 5
        assert attrs['schema_version'] == 'rpl_teacher_recording_v2'
        assert attrs['capture_recipe'] == RECIPES[kind]
        eid = int(path.stem.split('_')[-1])
        baseline = np.random.default_rng(seed + 455).uniform(.085, .110, size=4)[eid]
        assert .085 <= attrs['stereo_baseline_m'] <= .110
        assert attrs['stereo_baseline_m'] == baseline
        assert attrs['teacher_ckpt'] == str(CHECKPOINT) and attrs['checkpoint_sha256'] == TEACHER_SHA
        assert h['state'].shape == (len(cmd), 114) and h['action'].shape == (len(cmd), 29)
        assert h['physics_q_target_applied'].shape == (len(cmd), 4, 29)
        assert h['depth'].shape == h['depth_valid'].shape == (row['depth_frames'], 54, 96)
        assert h['depth'].dtype == np.uint16 and h['depth_valid'].dtype == np.uint8
        assert np.isin(h['depth_valid'][:], [0, 1]).all()
        assert len(cmd) == row['frames'] == attrs['length']
        np.testing.assert_array_equal(h['ref_upper_dof'][:], np.broadcast_to(reference, (len(cmd), 14)))
        holes = h['depth_valid'][:] == 0
        assert holes.any() and (h['depth'][:][holes] == 2000).all()
        default = np.asarray(json.loads(attrs['default_joint_pos']), dtype=np.float32)
        targets = np.repeat(h['action'][:], 4, axis=0)
        expected = np.concatenate((np.tile(default, (delay, 1)), targets[:-delay]), axis=0)
        np.testing.assert_array_equal(h['physics_q_target_applied'][:].reshape(-1, 29), expected)
        kp = np.asarray(json.loads(attrs['pd_kp']), dtype=np.float32)
        np.testing.assert_array_equal(kp[[4, 10]], [45., 45.])
        kd = np.asarray(json.loads(attrs['pd_kd']), dtype=np.float32)
        torque_limit = np.asarray(json.loads(attrs['effort_limits_Nm']), dtype=np.float32)
        target = expected.reshape(-1, 4, 29)
        unclipped = kp * (target - h['physics_q_pre'][:]) - kd * h['physics_dq_pre'][:]
        np.testing.assert_allclose(h['physics_tau_applied'][:], np.clip(unclipped, -torque_limit, torque_limit), atol=5e-4)
        np.testing.assert_array_equal(h['physics_tau_saturated'][:], np.abs(unclipped) > torque_limit)
        for key in ('static', 'dynamic'):
            value = cfg['terrain']['terrain_term'][key + '_friction']
            assert value == spec[key] == attrs['friction_' + key]
            np.testing.assert_allclose(h['friction_' + key][:], value)
        if kind == 'flat_turn_dly':
            metrics, = row['flat_command_tracking']
            assert json.loads(attrs['flat_command_tracking']) == [metrics]
            profile, vx, yaw, checks = verify_flat(h, cmd, metrics, stand)
            fwd, inplace, left_vx, left_yaw, right_vx, right_yaw = spec['commands']
            scheduled = ((fwd, 0., 0.), (0., 0., inplace), (left_vx, 0., left_yaw), (right_vx, 0., right_yaw))
            expected_command = turn_schedule(seed, profiles=scheduled)[:, eid]
            np.testing.assert_array_equal(cmd, expected_command[:len(cmd)])
        elif flat:
            np.testing.assert_array_equal(h['joint_pos'][0], stand)
            np.testing.assert_array_equal(cmd, clean_schedule(seed)[:len(cmd), eid])
            data = {key: h[key][:] for key in ('command','root_pos','root_rot','post_root_pos','post_root_rot')}
            profile, vx, yaw = 'flat_clean', float(cmd[:, 0].max()), float(cmd[np.abs(cmd[:, 2]).argmax(), 2])
            metrics = {}
            checks = {
                'survival': len(cmd) == 500 and not h['native_termination'][:].any(),
                'two active segments and settle': clean_qualification(data, float(attrs['control_dt'])),
            }
        else:
            metrics = {}
            profile, vx, yaw = 'stairs_dly', float(cmd[0, 0]), 0.0
            assert np.all(cmd[:, 0] == cmd[0, 0]) and not cmd[:, 1:3].any()
            np.testing.assert_allclose(vx, spec['vx'], rtol=0, atol=1e-7)
            assert attrs['goal_distance_m'] == 2.5 and row['terrain_level'] == 4 + eid
            events = json.loads(attrs['push_events'])
            assert not events or spec['push']
            assert sum(e['applied'] for e in events) == row['push_count'] == int(np.count_nonzero(h['push_flag'][:]))
            checks = {
                'survival': len(cmd) == 650 and not h['native_termination'][:].any(),
                'route goal': bool(h['route_goal_reached'][-1]),
            }
        actual_limit_excess = math.degrees(float(h['joint_limit_excess_physics'][:].max()))
        np.testing.assert_allclose(actual_limit_excess, row['joint_limit_excess_deg'], rtol=0, atol=1e-5)
        checks['joint limits'] = actual_limit_excess <= 10
        assert bool(attrs['success']) == row['success'] == all(checks.values())
        if not row['success']:
            assert not h['train_window_valid'][:].any()
        failures = [check for check, passed in checks.items() if not passed]
        return dict(row, profile=profile, vx=vx, yaw=yaw, metrics=metrics, failures=failures,
                    delay=delay, delay_ms=delay * 5, baseline_m=baseline, invalid_pixels=int(holes.sum()), checkpoint=attrs['teacher_ckpt'],
                    checkpoint_hash=attrs['checkpoint_sha256'])


def planned_runs():
    source = (WORK / 'run_waist_stage1_collection.sh').read_text()
    kinds = {'FLAT': 'flat_turn_dly', 'CLEAN': 'flat_clean', 'STAIRS': 'stairs_dly'}
    expected = {
        'FLAT': (list(range(81001, 81009)) + [81101, 81102], [3, 4, 5, 3, 4, 5, 3, 5, 4, 5], 8),
        'CLEAN': (list(range(81201, 81205)) + [81301], [3, 4, 3, 4, 4], 4),
        'STAIRS': (list(range(82001, 82013)) + list(range(82101, 82105)),
                   [3, 4, 5] * 4 + [4, 4, 5, 5], 12),
    }
    for label, kind in kinds.items():
        block, = re.findall(r"<<'" + label + r"'\n(.*?)\n" + label + r"\n", source, re.S)
        rows = [line.split() for line in block.splitlines()]
        seeds, delays, train_count = expected[label]
        assert [int(row[0]) for row in rows] == seeds
        assert [int(row[2]) for row in rows] == delays
        assert [row[1] for row in rows] == ['train'] * train_count + ['val'] * (len(rows) - train_count)
        if label == 'STAIRS':
            assert sum(row[6] == 'yes' for row in rows[:train_count]) == 5
            assert all(row[6] == 'no' for row in rows[train_count:])
            assert set(float(row[5]) for row in rows[:train_count]) == {.30, .35, .38, .45, .50}
            assert [float(row[5]) for row in rows[train_count:]] == [.35, .45, .38, .45]
        for seed, split, delay, static, dynamic, *rest in rows:
            spec = dict(kind=kind, seed=int(seed), split=split, delay=int(delay), static=float(static),
                        dynamic=float(dynamic), name=f'{kind}_{seed}')
            if label == 'FLAT':
                spec['commands'] = list(map(float, rest))
            elif label == 'STAIRS':
                spec.update(vx=float(rest[0]), push=rest[1] == 'yes')
            yield spec


def audit_run(spec, stand, ref):
    root = WORK / spec['name']
    receipt = read_json(root / 'recording_summary.json')
    config = yaml.safe_load((root / 'resolved_config.yaml').read_text())
    assert config['training']['num_envs'] == receipt['episodes'] == len(receipt['files']) == 4
    assert sorted(Path(row['path']) for row in receipt['files']) == sorted(root.glob('episode_*.h5'))
    params = config['camera']['terms']['warp_depth']['params']
    pose = params['poses']['front_depth']
    assert (pose['camera_body_link'], pose['camera_offset'], pose['camera_rotation']) == (
        CAMERA['body_link'], CAMERA['xyz_m'], CAMERA['rpy_deg'])
    assert params['fov_randomization']['enable'] is False
    assert params['pose_randomization'] == dict(enable=True, translation_min=[-.010] * 3,
                                                translation_max=[.010] * 3,
                                                rotation_min_deg=[-1.5] * 3, rotation_max_deg=[1.5] * 3)
    rows = [verify_episode(row, spec['split'], spec['seed'], spec['kind'], config, stand, ref, spec)
            for row in receipt['files']]
    assert receipt['qualified'] == sum(row['success'] for row in rows)
    assert receipt['bytes'] == sum(Path(row['path']).stat().st_size for row in rows)
    assert receipt['bytes'] == sum(row['bytes'] for row in rows)
    pushes = sum(row['push_count'] for row in rows)
    assert pushes > 0 if spec.get('push') else pushes == 0
    return dict(spec, qualified=receipt['qualified'], episodes=4, hdf5_bytes=receipt['bytes'],
                applied_pushes=pushes, episode_audits=rows)


def main():
    assert hashlib.sha256(CHECKPOINT.read_bytes()).hexdigest() == TEACHER_SHA
    stand = np.asarray(read_json(WORK / 'forward_stand_command.json')['stand_q'], dtype=np.float32)
    ref = np.asarray(read_json(REF / 'reference_pose.json')['pose_rad'], dtype=np.float32)
    specs = list(planned_runs())
    expected = sorted(spec['name'] for spec in specs)
    found = sorted(path.name for path in WORK.iterdir()
                   if path.is_dir() and path.name.startswith(tuple(f'{kind}_' for kind in RECIPES)))
    assert found == expected, (found, expected)
    log = (LOGS / 'collection.log').read_text()
    assert log.rstrip().endswith('COLLECTION_EXIT status=0')
    assert re.findall(r'^EXIT \S+ (\S+) status=0 ', log, re.M) == [spec['name'] for spec in specs]
    runs = []
    for spec in specs:
        try:
            runs.append(audit_run(spec, stand, ref))
        except Exception as exc:
            raise RuntimeError(f'Audit failed for {spec["name"]}') from exc
    episodes = [row for run in runs for row in run['episode_audits']]
    assert len(runs) == 31 and len(episodes) == 124
    qualification = {}
    for name, selected, threshold in (
        ('overall', runs, .85),
        ('flat', [r for r in runs if r['kind'] != 'stairs_dly'], .95),
        ('stairs', [r for r in runs if r['kind'] == 'stairs_dly'], .85),
        ('flat_turn_dly', [r for r in runs if r['kind'] == 'flat_turn_dly'], None),
        ('flat_clean', [r for r in runs if r['kind'] == 'flat_clean'], None),
        ('train', [r for r in runs if r['split'] == 'train'], None),
        ('val', [r for r in runs if r['split'] == 'val'], None),
    ):
        qualified = sum(run['qualified'] for run in selected)
        total = sum(run['episodes'] for run in selected)
        rate = qualified / total
        qualification[name] = dict(qualified=qualified, episodes=total, rate=rate, threshold=threshold,
                                   passes=None if threshold is None else rate >= threshold)
        print(f'{name}: {qualified}/{total} ({rate:.2%})')
    df = subprocess.check_output(['df', '-h', '/var/tmp'], text=True)
    available = int(subprocess.check_output(['df', '-B1', '--output=avail', '/var/tmp'], text=True).splitlines()[-1])
    disk_samples = [int(line.split()[1]) for line in (LOGS / 'disk_available_bytes.tsv').read_text().splitlines()]
    minimum = min(disk_samples)
    disk_passes = min(available, minimum) >= 6 * 2**30
    passes = disk_passes and all(v['passes'] for v in qualification.values() if v['threshold'] is not None)
    report = dict(
        passes=passes, collection_exit_status=0, batches=len(runs), episodes=len(episodes),
        camera_pose_sha256=CAMERA_POSE_SHA, camera_pose=CAMERA, teacher_ckpt=str(CHECKPOINT),
        teacher_sha256=TEACHER_SHA, qualification=qualification, batch_audits=runs,
        audits=dict(camera_pose_sha256=124, d455_fov_mask=124, ref_locked=124, action_delay_ms=124,
                    exact_physics_target=124, recomputed_clipped_torque=124, exact_torque_saturation=124,
                    invalid_depth_pixels_2000_mm=sum(row['invalid_pixels'] for row in episodes)),
        delay_batches=Counter(run['delay'] * 5 for run in runs),
        delay_episodes=Counter(row['delay_ms'] for row in episodes),
        hdf5_bytes=sum(run['hdf5_bytes'] for run in runs),
        disk=dict(available_bytes=available, available_gib=available / 2**30,
                  minimum_sampled_bytes=minimum, minimum_sampled_gib=minimum / 2**30,
                  samples=len(disk_samples), passes=disk_passes, df_h=df),
    )
    temporary = WORK / 'waist_stage1_audit.json.tmp'
    temporary.write_text(json.dumps(report, indent=2, allow_nan=False) + '\n')
    temporary.replace(WORK / 'waist_stage1_audit.json')
    print(f'AUDIT_EXIT status={int(not passes)}')
    return int(not passes)


if __name__ == '__main__':
    raise SystemExit(main())
