"""Audit Step 4A teacher execution and append qualified episodes to the heightmap cache."""
import argparse
import json
import shutil
from pathlib import Path

import h5py
import numpy as np

from precompute_heightmaps import CACHE, HERE, FRAME_BYTES, replay, write_json
from step4_support import space

COHORTS = {'far': range(86001, 86005), 'std': range(86101, 86105),
           'flat': range(86201, 86203)}
VALIDATION_SEEDS = {501, 502, 503, 601, 602, 603, 81301, 82101, 82102, 82103, 82104, 83101, 83102}
SUMMARY = HERE / 'hm_dagger_collection_summary.json'


def audit(path, receipt, cohort, seed):
    with h5py.File(path, 'r') as h5:
        attrs = h5.attrs
        group = 'hm_dagger_' + cohort
        assert attrs['source_group'] == group and attrs['split'] == 'train'
        assert attrs['terrain_seed'] == seed and seed not in VALIDATION_SEEDS
        assert attrs['ref_locked'] and attrs['d455_fov_mask']
        assert attrs['height_zero'] == 'lower_heading_frame_sole'
        assert attrs['dagger_cfg_mode'] == 'cfg_step2' and attrs['dagger_cfg_scale'] == 1.2
        expected_delay = 20 if cohort == 'flat' else (20, 25, 15, 20)[(seed % 100) - 1]
        assert attrs['action_delay_ms'] == expected_delay
        assert attrs['dagger_student_checkpoint_sha256'] == (
            '156eb50b1cd9521b37671bc4c639cebb38184af364bff7fff30fc963ef404671')
        refs = h5['ref_upper_dof'][:]
        expected_ref = np.asarray(json.loads((HERE.parent / 'g1_reference_continuity_20261121'
                                               / 'reference_pose.json').read_text())['pose_rad'])
        np.testing.assert_allclose(refs, np.broadcast_to(expected_ref, refs.shape), atol=1e-6)
        assert np.isfinite(h5['height_scan'][:]).all()
        student = h5['student_executed'][:].astype(bool)
        assert len(student) <= {'far': 700, 'std': 650, 'flat': 500}[cohort]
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
                         else 'not_applicable_flat' if cohort == 'flat' else 'unavailable_no_verified_riser')
        result = dict(receipt, qualified=qualified, takeover_starts=(np.flatnonzero(student[:-1] & ~student[1:]) + 1).tolist(),
            teacher_ticks=int((~student).sum()), student_ticks=int(student.sum()),
            stagger_takeover_tick=int(attrs['stagger_takeover_tick']))
        if result['stagger_takeover_tick'] >= 0:
            assert 40 <= result['stagger_takeover_tick'] <= 55
            result['stagger_executed_on_target'] = (
                result['stagger_takeover_tick'] in result['takeover_starts'])
        if cohort == 'far':
            result.update(x_first_riser_m=float(attrs['x_first_riser_m']),
                          lead_in_m=float(attrs['lead_in_m']))
            assert 1.799 <= result['lead_in_m'] <= 2.501
        if cohort == 'flat':
            result['profile'] = cache_row['profile'] = str(attrs['profile'])
        eid = str(attrs['episode_id'])
        assert Path(eid).name == eid and eid.startswith(path.parent.name + '_')
        cache_row['npy_path'] = str(CACHE / (eid + '.npy'))
    return eid, cache_row, result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--interrupted', action='store_true')
    args = parser.parse_args()
    report = dict(passed=False, expected=38, qualified=0, cohorts={}, episodes={})
    index_path = CACHE / 'index.json'
    distance_path = CACHE / 'dx_to_riser.npz'
    base = json.loads(index_path.read_text())
    new = {}
    try:
        report['free_bytes_before_audit'] = shutil.disk_usage('/var/tmp').free
        for cohort, seeds in COHORTS.items():
            count = dict(expected=len(seeds) * (3 if cohort == 'flat' else 4), recorded=0,
                         qualified=0, train_windows=0, handoff_windows=0, takeover_windows=0)
            report['cohorts'][cohort] = count
            for seed in seeds:
                batch = HERE / ('hm_dagger_{}_{}'.format(cohort, seed))
                marker = batch / 'recording_summary.json'
                if not marker.exists():
                    continue
                receipts = json.loads(marker.read_text())['files']
                assert len(receipts) == (3 if cohort == 'flat' else 4)
                for receipt in receipts:
                    path = Path(receipt['path'])
                    assert path.parent == batch
                    eid, row, result = audit(path, receipt, cohort, seed)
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
        report['qualification_fraction'] = len(new) / 38
        staggered = [row for row in report['episodes'].values() if row['stagger_takeover_tick'] >= 0]
        report['stagger_planned_episodes'] = len(staggered)
        report['stagger_on_target_episodes'] = sum(row['stagger_executed_on_target'] for row in staggered)
        space()
        minimum = dict(far=13, std=13, flat=6)
        if args.interrupted or report['recorded'] != 38 or len(new) < 33 or any(
                report['cohorts'][cohort]['qualified'] < n for cohort, n in minimum.items()):
            report['status'] = 'interrupted' if args.interrupted else 'qualification_floor_failed'
            return 1

        gate0 = json.loads((HERE / 'gate0_heightmap_verify.json').read_text())
        assert gate0['gate0_pass'] and len(base) == 202
        merged = dict(base, **new)
        seeds = [{r['terrain_seed'] for r in merged.values() if r['split'] == split}
                 for split in ('train', 'val')]
        assert not seeds[0] & seeds[1]
        with np.load(distance_path, allow_pickle=False) as archive:
            assert set(archive.files) == set(base)
            dx = {eid: archive[eid] for eid in base}
        space(sum(r['frames'] * FRAME_BYTES + 4096 for r in new.values()) + 8 * 2**20)
        for eid, row in new.items():
            space(row['frames'] * FRAME_BYTES, report=False)
            dx[eid], rounding = replay(row, False)
            report['episodes'][eid]['heightmap_max_rounding_m'] = rounding
        staged = distance_path.with_suffix('.npz.step4')
        with staged.open('xb') as stream:
            np.savez(stream, **dx)
        with np.load(staged, allow_pickle=False) as archive:
            assert set(archive.files) == set(merged)
            for eid in merged:
                np.testing.assert_array_equal(archive[eid], dx[eid])
                assert dx[eid].shape == (merged[eid]['frames'],)
        staged.replace(distance_path)
        write_json(index_path, merged)
        assert len(list(CACHE.glob('*.npy'))) == len(merged)
        report.update(passed=True, status='qualified_and_cached', cache_episodes=len(merged),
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
