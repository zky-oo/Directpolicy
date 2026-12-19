"""Independently verify the compact holdout diagnostic and any saved collection windows."""
from __future__ import annotations

import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path

import numpy as np

from collect_il2_windows import (
    BASELINE_SHA256, JOINT_VELOCITY, NORMALIZER_SHA256, OBSERVATION_SPEC, STUDENT_PREVIOUS_TARGET,
    digest_observations,
)
from train_il2 import NORMALIZER, load_archive


def json_file(path: Path) -> dict:
    return json.loads(path.read_text())


def verify_archive(path: Path, audit: dict) -> dict:
    fields = json_file(NORMALIZER)['fields']['state']
    mean, std = (np.asarray(fields[key], dtype=np.float32) for key in ('mean', 'std'))
    with np.load(path, allow_pickle=False) as payload:
        metadata = json.loads(str(payload['metadata']))
        assert metadata['sample_category'] == audit['sample_category']
        assert metadata['schema'] == 'il2_online_recovery_v3'
        assert metadata['observation_source'] == 'student_sampler_at_first_teacher_tick'
        assert metadata['baseline_sha256'] == BASELINE_SHA256 and metadata['normalizer_sha256'] == NORMALIZER_SHA256
        assert metadata['split'] == 'validation' and metadata['seed'] == 61215031
        assert metadata['terrain'] == 'stairs_down' and metadata['onboard'] and metadata['delay_physics_ticks'] == 20
        assert metadata['branch_prefix_sha256'] == metadata['diagnostic_prefix_sha256']
        assert metadata['terminal_row']['passed'] and metadata['terminal_row']['survived']
        assert metadata['terminal_row']['final_progress_from_origin_m'] >= 4.0
        assert metadata['terminal_row']['max_lateral_from_initial_m'] <= 3.5
        assert not metadata['reset_ticks']
        obs = {name: payload[name] for name in OBSERVATION_SPEC}
        assert digest_observations(obs) == metadata['observation_sha256']
        assert all(array.shape[0] == 1 for array in obs.values())
        assert len(payload['observation_tick']) == 1 and payload['teacher_tick'][0] == payload['observation_tick'][0]
        assert np.array_equal(payload['teacher_tick'], payload['teacher_tick'][0] + np.arange(20))
        low, high = payload['position_lower_rad'], payload['position_upper_rad']
        previous_target = (obs['state'][0, :, STUDENT_PREVIOUS_TARGET] * std[STUDENT_PREVIOUS_TARGET]
                           + mean[STUDENT_PREVIOUS_TARGET])
        np.testing.assert_allclose(previous_target, payload['student_previous_target_history_rad'], atol=2e-6, rtol=0.0)
        assert (previous_target >= low - 2e-6).all() and (previous_target <= high + 2e-6).all()
        raw_native = payload['teacher_raw_action']
        raw_rad = payload['action_default_rad'] + np.clip(raw_native, -100, 100) * payload['action_scale']
        np.testing.assert_allclose(payload['teacher_raw_target_rad'], raw_rad, rtol=0.0, atol=2e-6)
        np.testing.assert_allclose(payload['teacher_queue_target_rad'], raw_rad, rtol=0.0, atol=2e-6)
        labels = payload['teacher_pre_slew_label_rad']
        np.testing.assert_array_equal(np.clip(raw_rad, low, high), labels)
        applied = payload['teacher_actual_delayed_clamped_rad']
        assert labels.shape == (20, 29) and applied.shape == (20, 10, 29)
        np.testing.assert_allclose(applied, np.repeat(labels[:, None], 10, axis=1), rtol=0.0, atol=2e-6)
        expected = (payload['teacher_tick'][:, None] * 10 + np.arange(10) - 20) // 10
        np.testing.assert_array_equal(payload['applied_source_tick'], expected)
        effort = payload['signed_effort_ratio'].reshape(-1, 6)[:220]
        assert len(effort) == 220
        assert not np.lib.stride_tricks.sliding_window_view(np.abs(effort) >= 0.95, 10, axis=0).all(axis=-1).any()
        dq = payload['student_observed_dq_history_rad_s']
        assert dq.shape == (20, 10, 29) and np.abs(dq).max() <= 18.0
        observed_dq = obs['state'][0, :, JOINT_VELOCITY] * std[JOINT_VELOCITY] + mean[JOINT_VELOCITY]
        np.testing.assert_allclose(dq[0], observed_dq, atol=1e-5, rtol=0.0)
        row = dict(env=metadata['env'], file=path.name, step=int(payload['observation_tick'][0]),
                   sample_category=metadata['sample_category'], max_abs_observed_dq_rad_s=float(np.abs(dq).max()),
                   teacher_clipping=metadata['window_audit']['teacher_clipping'],
                   sha256=hashlib.sha256(path.read_bytes()).hexdigest())
    if row['sample_category'] == 'failure_recovery':
        assert load_archive(path, mean, std).target.shape == (1, 20, 29)
    else:
        try:
            load_archive(path, mean, std)
        except ValueError as error:
            assert 'Maintenance cases cannot enter' in str(error), error
        else:
            raise AssertionError('The recovery loader allowed a maintenance case')
    return row


def verify(root: Path) -> dict:
    case = root / 'validation/stairs_down_s61215031_d8'
    diagnosis = json_file(case / 'diagnose/il2_manifest.json')
    official = json_file(case / 'diagnose/result.json')
    assert diagnosis['result'] == official
    proposals = {}
    for eid, proposal in diagnosis['candidates'].items():
        lead15 = proposal['risk_tick'] - 15
        if str(lead15) in proposal['switches']:
            proposals[eid] = lead15
    summary = dict(baseline=dict(passed=official['passed'], survived=official['survived'], episodes=official['episodes']),
                   diagnostic_cases=diagnosis['diagnoses'], lead15_proposals=proposals)
    branch = case / 'lead15'
    if not proposals:
        assert not branch.exists()
        return dict(summary, branch='skipped_no_eligible_lead15', archived_windows=[])
    assert json_file(branch / 'switches.json') == proposals
    report = json_file(branch / 'il2_manifest.json')
    outcome = json_file(branch / 'result.json')
    assert report['result'] == outcome and report['metadata'] == diagnosis['metadata']
    assert set(report['windows']) == set(proposals)
    saved = []
    for eid, audit in report['windows'].items():
        if audit.get('accepted'):
            saved.append(verify_archive(Path(audit['path']), audit))
        else:
            assert 'rejection' in audit
    assert len(list(branch.glob('*.npz'))) == len(saved)
    groups = Counter(f"{audit['sample_category']}/{audit.get('rejection', 'accepted')}" for audit in report['windows'].values())
    return dict(summary, branch=dict(passed=outcome['passed'], survived=outcome['survived'], episodes=outcome['episodes'],
                                      outcome_counts=dict(groups), windows=report['windows']), archived_windows=saved)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('root', type=Path)
    args = parser.parse_args()
    print(json.dumps(verify(args.root), indent=2))


if __name__ == '__main__':
    main()
