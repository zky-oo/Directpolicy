"""Audit every planned far-approach recording and enforce the collection gate."""
from collections import Counter
import json
from pathlib import Path
import sys

import h5py
import numpy as np

from waist_camera import CAMERA_POSE_SHA

HERE = Path(__file__).resolve().parent
TRAIN = tuple(range(83001, 83011))
VAL = (83101, 83102)
DELAYS_MS = (25, 20, 15, 25, 20, 15, 25, 20, 15, 20)


def audit_episode(path, seed, level, split, delay):
    result = dict(h5_path=str(path), terrain_seed=seed, terrain_level=level, split=split,
                  action_delay_ms=delay, qualified=False, far_approach_ticks=0, false_lift_ticks=0)
    with h5py.File(path, 'r') as h5:
        attrs = h5.attrs
        root = h5['root_pos'][:]
        dz = float(h5['post_root_pos'][-1, 2] - root[0, 2])
        peak_dz = float(np.max(h5['post_root_pos'][:, 2]) - root[0, 2])
        lead = float(attrs['lead_in_m'])
        riser = float(attrs['x_first_riser_m'])
        distance = riser - root[:, 0]
        far = (distance >= .65) & (distance <= 2.)
        knee = np.rad2deg(h5['joint_pos'][:, [3, 9]].max(axis=1))
        far_ticks = int(far.sum())
        false_lifts = int((far & (knee >= 70.)).sum())
        below = far_ticks - false_lifts
        window = h5['train_window_valid'][:]
        expected_window = h5['valid'][:].astype(bool)
        expected_window[:9] = False
        expected_window[-20:] = False
        nonfinite = {}

        def scan(name, dataset):
            if isinstance(dataset, h5py.Dataset) and dataset.dtype.kind in 'fc':
                count = int((~np.isfinite(dataset[()])).sum())
                if count:
                    nonfinite[name] = count

        h5.visititems(scan)
        provenance = (
            attrs.get('schema_version') == 'rpl_teacher_recording_v2'
            and attrs.get('camera_pose_sha256') == CAMERA_POSE_SHA
            and attrs.get('capture_recipe') == 'waist_d455_far_approach_stairs'
            and bool(attrs.get('ref_locked')) and bool(attrs.get('d455_fov_mask'))
            and attrs.get('terrain_type') == 'stairs_up'
            and attrs.get('split') == split and attrs.get('terrain_seed') == seed
            and attrs.get('terrain_level') == level and attrs.get('action_delay_ms') == delay
            and .085 <= attrs.get('stereo_baseline_m', -1) <= .110
            and np.isclose(attrs.get('control_dt', -1), .02)
            and np.isclose(attrs.get('physics_dt', -1), .005))
        checks = dict(
            source_success=bool(attrs['success']),
            provenance=bool(provenance),
            survival=bool(len(root) == len(h5['state']) == attrs.get('length') == 700
                          and not h5['native_termination'][:].any()),
            clearance=bool(dz >= .80),
            lead_in=bool(1.70 <= lead <= 2.70 and abs(float(distance[0]) - lead) < .005),
            knee_ticks=below >= 75,
            false_lift_rate=bool(far_ticks and false_lifts / far_ticks < .05),
            train_window=bool(window.any() and np.array_equal(window, expected_window)),
            joint_limits=bool(np.rad2deg(attrs['joint_limit_excess_rad']) <= 10
                              and np.rad2deg(h5['joint_limit_excess_physics'][:].max()) <= 10),
            finite=not nonfinite,
        )
        result.update(episode_id=str(attrs['episode_id']), frames=len(root),
                      terrain_geometry_sha256=str(attrs['terrain_geometry_sha256']),
                      lead_in_m=lead, x_first_riser_m=riser, climb_dz_m=dz, peak_climb_dz_m=peak_dz,
                      far_approach_train_windows=int((far & window.astype(bool)).sum()),
                      camera_pose_sha256=str(attrs['camera_pose_sha256']), train_windows=int(window.sum()),
                      far_approach_ticks=far_ticks, knee_below_70_ticks=below, false_lift_ticks=false_lifts,
                      max_far_approach_knee_deg=float(knee[far].max()) if far_ticks and not nonfinite else None,
                      false_lift_rate=false_lifts / far_ticks if far_ticks else None,
                      qualified=all(checks.values()), checks=checks, nonfinite=nonfinite)
    return result


def main():
    rows = []
    extras = []
    for seed in TRAIN + VAL:
        split = 'train' if seed in TRAIN else 'val'
        delay = DELAYS_MS[TRAIN.index(seed)] if seed in TRAIN else 20
        folder = HERE / ('far_stairs_%d' % seed)
        paths = [folder / ('episode_%03d.h5' % i) for i in range(4)]
        extras.extend(str(path) for path in sorted(set(folder.glob('*.h5')) - set(paths)))
        for level, path in enumerate(paths, 4):
            try:
                rows.append(audit_episode(path, seed, level, split, delay))
            except (OSError, ValueError, KeyError, IndexError, TypeError) as error:
                rows.append(dict(h5_path=str(path), terrain_seed=seed, terrain_level=level, split=split,
                                 qualified=False, far_approach_ticks=0, false_lift_ticks=0, error=str(error)))
    qualified = [row for row in rows if row['qualified']]
    far_ticks = sum(row['far_approach_ticks'] for row in rows)
    false_lifts = sum(row['false_lift_ticks'] for row in rows)
    rate = false_lifts / far_ticks if far_ticks else None
    leads = [row['lead_in_m'] for row in qualified]
    audited = sum('error' not in row for row in rows)
    report = dict(
        expected_episodes=48, audited_episodes=audited, qualified_episodes=len(qualified),
        qualified_by_split=dict(Counter(row['split'] for row in qualified)),
        qualified_lead_in_range_m=[min(leads), max(leads)] if leads else None,
        far_approach_window_episodes=sum(row['far_approach_ticks'] > 0 for row in rows),
        far_approach_ticks=far_ticks, qualified_far_approach_ticks=sum(row['far_approach_ticks'] for row in qualified),
        qualified_far_approach_train_windows=sum(row.get('far_approach_train_windows', 0) for row in qualified),
        false_lift_ticks=false_lifts, teacher_false_lift_rate=rate, camera_pose_sha256=CAMERA_POSE_SHA,
        unexpected_hdf5=extras,
        passed=audited == 48 and not extras and len(qualified) >= 44 and rate is not None and rate < .05,
        episodes=rows)
    (HERE / 'far_approach_audit.json').write_text(json.dumps(report, indent=2, allow_nan=False) + '\n')
    print(json.dumps({key: value for key, value in report.items() if key != 'episodes'}), flush=True)
    return 0 if report['passed'] else 1


if __name__ == '__main__':
    sys.exit(main())
