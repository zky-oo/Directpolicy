"""Audit H=4 teacher execution and cache qualified episodes in isolation."""
import isaacgym  # before any torch dependency
import argparse
import json
import shutil
from pathlib import Path

import h5py
import numpy as np

from precompute_heightmaps import HERE, FRAME_BYTES, replay, write_json
from step4_support import space

CACHE = HERE / 'hm_cache_h4_dagger'
COHORTS = {'far': range(87001, 87004), 'std': range(87101, 87104)}
SUMMARY = HERE / 'h4_dagger_collection_summary.json'


def audit(path, receipt, cohort, seed):
    with h5py.File(path, 'r') as h5:
        attrs = h5.attrs
        group = 'h4_dagger_' + cohort
        assert attrs['source_group'] == group and attrs['split'] == 'train'
        assert attrs['terrain_seed'] == seed
        assert attrs['ref_locked'] and attrs['d455_fov_mask']
        assert attrs['height_zero'] == 'lower_heading_frame_sole'
        assert attrs['dagger_cfg_mode'] == 'cfg_step2' and attrs['dagger_cfg_scale'] == 1.3
        expected_delay = ((20, 25, 20) if cohort == 'far' else (20, 25, 15))[(seed % 100) - 1]
        assert attrs['action_delay_ms'] == expected_delay
        assert attrs['dagger_student_checkpoint_sha256'] == (
            'e821ebfadc19dba3272c8bf5b4ad1d2481bc10bc8d39e698985b682e64de6a64')
        refs = h5['ref_upper_dof'][:]
        expected_ref = np.asarray(json.loads((HERE.parent / 'g1_reference_continuity_20261121'
                                               / 'reference_pose.json').read_text())['pose_rad'])
        np.testing.assert_allclose(refs, np.broadcast_to(expected_ref, refs.shape), atol=1e-6)
        assert np.isfinite(h5['height_scan'][:]).all()
        student = h5['student_executed'][:].astype(bool)
        assert len(student) <= {'far': 700, 'std': 650}[cohort]
        valid = h5['train_window_valid'][:].astype(bool)
        handoff = h5['dagger_handoff_valid'][:].astype(bool)
        for tick in np.flatnonzero(valid):
            assert tick >= 9 and tick + 20 < len(student)
            assert not student[tick:tick + 20].any()
            assert h5['valid'][tick:tick + 21].all()
            assert handoff[tick] == student[max(0, tick - 15):tick].any()
        assert not np.any(handoff & ~valid)
        qualified = bool(attrs['success'])
        assert qualified == (valid.sum() >= 60 and handoff.sum() >= 15)
        cache_row = dict(h5_path=str(path), frames=len(student), split='train', terrain_seed=seed,
                         terrain=str(attrs['terrain_type']), terrain_level=int(attrs['terrain_level']),
                         action_delay_ms=int(attrs['action_delay_ms']), source_group=group,
                         dx_to_riser_source='exact_hdf5_x_first_riser_m' if cohort == 'far'
                         else 'unavailable_no_verified_riser', height_zero='lower_heading_frame_sole')
        result = dict(receipt, qualified=qualified, takeover_starts=(np.flatnonzero(student[:-1] & ~student[1:]) + 1).tolist(),
            teacher_ticks=int((~student).sum()), student_ticks=int(student.sum()),
            stagger_takeover_tick=int(attrs['stagger_takeover_tick']))
        assert result['stagger_takeover_tick'] == -1
        handbacks = np.flatnonzero(~student[:-1] & student[1:]) + 1
        result['teacher_takeover_lengths'] = []
        for start in result['takeover_starts']:
            later = handbacks[handbacks > start]
            length = (int(later[0]) if len(later) else len(student)) - start
            assert length == 75 if len(later) else 1 <= length <= 75
            result['teacher_takeover_lengths'].append(length)
        assert receipt['train_windows'] == int(valid.sum())
        assert receipt['handoff_windows'] == int(handoff.sum())
        assert attrs['terrain_type'] == 'stairs_up' and attrs['terrain_level'] in (4, 5, 6, 7)
        if cohort == 'far':
            result.update(x_first_riser_m=float(attrs['x_first_riser_m']),
                          lead_in_m=float(attrs['lead_in_m']))
            assert abs(result['lead_in_m'] - (1.90, 2.20, 2.40)[(seed % 100) - 1]) < .001
        eid = str(attrs['episode_id'])
        assert Path(eid).name == eid and eid.startswith(path.parent.name + '_')
        cache_row['npy_path'] = str(CACHE / (eid + '.npy'))
    return eid, cache_row, result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--interrupted', action='store_true')
    args = parser.parse_args()
    report = dict(passed=False, expected=24, qualified=0, cohorts={}, episodes={})
    index_path = CACHE / 'index.json'
    distance_path = CACHE / 'dx_to_riser.npz'
    base = json.loads((HERE / 'hm_cache/index.json').read_text())
    prior_seeds = {row['terrain_seed'] for row in base.values()}
    new = {}
    try:
        report['free_bytes_before_audit'] = shutil.disk_usage('/var/tmp').free
        for cohort, seeds in COHORTS.items():
            count = dict(expected=len(seeds) * 4, recorded=0,
                         qualified=0, train_windows=0, handoff_windows=0, takeover_windows=0)
            report['cohorts'][cohort] = count
            for seed in seeds:
                batch = HERE / ('h4_dagger_{}_{}'.format(cohort, seed))
                marker = batch / 'recording_summary.json'
                if not marker.exists():
                    continue
                batch_report = json.loads(marker.read_text())
                assert batch_report['terrain'] == 'stairs_up'
                receipts = batch_report['files']
                assert seed not in prior_seeds
                assert len(receipts) == 4 and {row['terrain_level'] for row in receipts} == {4, 5, 6, 7}
                for receipt in receipts:
                    path = Path(receipt['path'])
                    assert path.parent == batch
                    # Early Step 2B collectors inherited a flat-only label override.
                    # Their recorder's independent receipt verifies the terrain argument.
                    with h5py.File(path, 'r') as h5:
                        fix_label = h5.attrs['terrain_type'] == 'flat'
                        assert h5.attrs['capture_recipe'] == 'waist_h4_stairs_dagger'
                        assert h5.attrs['terrain_geometry_sha256'] == receipt['terrain_geometry_sha256']
                        if fix_label:
                            assert h5.attrs['terrain_level'] in (4, 5, 6, 7)
                    if fix_label:
                        space(2**20, report=False)
                        with h5py.File(path, 'r+') as h5:
                            h5.attrs['terrain_type'] = 'stairs_up'
                    eid, row, result = audit(path, receipt, cohort, seed)
                    result['terrain_label_corrected'] = fix_label
                    assert eid not in base and eid not in report['episodes']
                    report['episodes'][eid] = result
                    count['recorded'] += 1
                    count['qualified'] += result['qualified']
                    count['train_windows'] += result['train_windows']
                    count['handoff_windows'] += result['handoff_windows']
                    count['takeover_windows'] += len(result['takeover_starts'])
                    if result['qualified']:
                        new[eid] = row
        report['qualified'] = len(new)
        report['recorded'] = sum(c['recorded'] for c in report['cohorts'].values())
        report['qualification_fraction'] = len(new) / 24
        space()
        if args.interrupted or report['recorded'] != 24 or len(new) < 20 or any(
                counts['qualified'] < 10 for counts in report['cohorts'].values()):
            report['status'] = 'interrupted' if args.interrupted else 'qualification_floor_failed'
            return 1
        gate0 = json.loads((HERE / 'gate0_heightmap_verify.json').read_text())
        assert gate0['gate0_pass']
        assert len([row for row in base.values() if not row['source_group'].startswith('hm_dagger_')]) == 202
        space(sum(r['frames'] * FRAME_BYTES + 4096 for r in new.values()) + 8 * 2**20)
        CACHE.mkdir()
        dx = {}
        for eid, row in new.items():
            space(row['frames'] * FRAME_BYTES, report=False)
            dx[eid], rounding = replay(row, False)
            report['episodes'][eid]['heightmap_max_rounding_m'] = rounding
        staged = distance_path.with_suffix('.npz.step4')
        with staged.open('xb') as stream:
            np.savez(stream, **dx)
        with np.load(staged, allow_pickle=False) as archive:
            assert set(archive.files) == set(new)
            for eid in new:
                np.testing.assert_array_equal(archive[eid], dx[eid])
                assert dx[eid].shape == (new[eid]['frames'],)
        staged.replace(distance_path)
        write_json(index_path, new)
        assert len(list(CACHE.glob('*.npy'))) == len(new)
        report.update(passed=True, status='qualified_and_cached', cache_episodes=len(new),
                      cache_bytes=sum(p.stat().st_size for p in CACHE.iterdir()),
                      height_zero='lower_heading_frame_sole', train_val_seed_overlap=[])
        return 0
    except Exception as exc:
        report.update(status='audit_error', error='{}: {}'.format(type(exc).__name__, exc))
        raise
    finally:
        try:
            report['free_bytes_after_audit'] = space()
        finally:
            write_json(SUMMARY, report)


if __name__ == '__main__':
    raise SystemExit(main())
