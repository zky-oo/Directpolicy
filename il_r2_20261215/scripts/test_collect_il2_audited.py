"""CPU unit tests + offline diag/*.npz extraction tests for collect_il2_audited.py."""
from __future__ import annotations

import json
from pathlib import Path
import sys
import tempfile
import types
import numpy as np

SCRIPTS_DIR = Path('/data/g1_stairs_work/il_r2_20261215/scripts')
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))

import collect_il2_audited
from audit_il2_substeps import LOAD_JOINTS, audit_effective_substep_window
from collect_il2_audited import build_audited_branch_report, extract_trajectory_envelope
from test_audit_il2_substeps import build_synthetic_trace


def _attach_trajectory_fields(tr: dict, T: int = 30, N: int = 2) -> None:
    origins = np.zeros((N, 3), dtype=np.float32)
    initial = np.zeros((N, 13), dtype=np.float32)
    origins[1, 0] = 1.0
    initial[1, 1] = -0.25
    post_root = np.zeros((T, N, 13), dtype=np.float32)
    post_root[:, 0, 0] = 4.2
    post_root[:, 0, 1] = 0.08
    post_root[:, 1, 0] = 6.5
    post_root[:, 1, 1] = -0.10
    post_root[12, 1, 1] = -0.55  # max lateral from -0.25 = 0.30
    tr['origins'] = origins
    tr['initial'] = initial
    tr['post_root'] = post_root
    tr['seed'] = np.int64(61215011)
    tr['terrain'] = 'stairs_down'
    tr['source_sha256'] = 'deadbeef' * 8


def test_branch_report_accepted_and_rejected() -> None:
    tr = build_synthetic_trace(T=30, N=2)
    _attach_trajectory_fields(tr, T=30, N=2)
    manifest = {
        'metadata': {
            'seed': 61215011,
            'split': 'train',
            'terrain': 'stairs_down',
            'delay_physics_ticks': 20,
            'harness_source_sha256': 'harness_sha_test',
            'collection_hook_sha256': 'hook_sha_test',
        },
        'windows': {
            '0': {'accepted': True, 'sample_category': 'maintenance'},
            '1': {'accepted': False, 'rejection': 'sustained_500hz_effort_saturation', 'sample_category': 'maintenance'},
        },
    }
    branches = {
        0: {'start_tick': 5, 'kind': 'maintenance'},
        1: {'start_tick': 5, 'kind': 'maintenance'},
    }
    rep = build_audited_branch_report(tr, branches=branches, manifest=manifest, compact_hook=True)
    assert rep['compact_hook'] is True
    assert rep['summary']['total_branches'] == 2
    assert rep['summary']['accepted_branch_count'] == 1
    assert rep['summary']['rejected_branch_count'] == 1
    assert rep['summary']['substep_audit_passed_count'] == 2
    assert rep['summary']['substep_audit_failed_count'] == 0
    assert rep['summary']['audit_complete_branch_count'] == 2
    assert rep['audit_complete'] is True
    # Diagnostic hook never grants training qualification directly; always pending_review
    assert rep['qualified_for_training'] is False
    assert rep['qualification_status'] == 'pending_review'
    assert 'pending_review' in rep['non_qualification_reasons']

    b0 = rep['branches']['0']
    assert b0['manifest_accepted'] is True
    assert b0['substep_audit_ok'] is True
    assert b0['audit_complete'] is True
    assert abs(b0['final_progress_from_origin_m'] - 4.2) < 1e-5
    assert abs(b0['max_lateral_from_initial_m'] - 0.08) < 1e-5
    assert b0['qualified_for_training'] is False
    assert b0['qualification_status'] == 'pending_review'
    assert b0['non_qualification_reasons'] == ['pending_review']
    assert b0['missing_audit_items'] == []

    # Rejected branch MUST preserve both 500 Hz substep metrics and terminal trajectory metrics!
    b1 = rep['branches']['1']
    assert b1['manifest_accepted'] is False
    assert b1['manifest_rejection'] == 'sustained_500hz_effort_saturation'
    assert b1['substep_audit_ok'] is True
    assert b1['audit_complete'] is True
    assert abs(b1['substep_audit']['overall']['max_abs_sent_minus_rate_rad'] - 0.70) < 1e-4
    assert abs(b1['final_progress_from_origin_m'] - 5.5) < 1e-5
    assert abs(b1['max_lateral_from_initial_m'] - 0.30) < 1e-5
    assert b1['qualified_for_training'] is False
    assert b1['qualification_status'] == 'pending_review'
    assert 'pending_review' in b1['non_qualification_reasons']
    assert 'manifest_rejected:sustained_500hz_effort_saturation' in b1['non_qualification_reasons']
    assert rep['code_hashes']['collect_il2_audited_sha256']
    assert rep['code_hashes']['collect_il2_online_sha256']
    assert rep['code_hashes']['audit_il2_substeps_sha256']


def test_post_root_truncated_on_first_termination() -> None:
    tr = build_synthetic_trace(T=30, N=2)
    _attach_trajectory_fields(tr, T=30, N=2)
    # Env 0 terminates at tick 18; ticks 18..29 contain post-reset garbage that must be ignored.
    tr['live'][18:, 0] = False
    tr['post_root'][:18, 0, 0] = 3.25
    tr['post_root'][:18, 0, 1] = 0.14
    tr['post_root'][18:, 0, 0] = 99.0
    tr['post_root'][18:, 0, 1] = -88.0

    env_m = extract_trajectory_envelope(tr, 0)
    assert env_m['live_tick_count'] == 18
    assert abs(env_m['final_progress_from_origin_m'] - 3.25) < 1e-5
    assert abs(env_m['max_lateral_from_initial_m'] - 0.14) < 1e-5


def test_mocked_online_collector_finish_writes_audit_json() -> None:
    tr = build_synthetic_trace(T=30, N=2, as_rows=True, mixed_branch_layout=True)
    tr.meta['origins'] = np.zeros((2, 3), dtype=np.float32)
    tr.meta['initial'] = np.zeros((2, 13), dtype=np.float32)
    tr.rows['post_root'] = [np.zeros((2, 13), dtype=np.float32) for _ in range(30)]
    for t in range(30):
        tr.rows['post_root'][t][1, 0] = 5.0

    with tempfile.TemporaryDirectory() as tmpdir:
        out_dir = Path(tmpdir)
        manifest_payload = {
            'metadata': {
                'seed': 61215011,
                'split': 'train',
                'terrain': 'stairs_down',
                'delay_physics_ticks': 20,
            },
            'windows': {
                '1': {'accepted': True, 'sample_category': 'maintenance'},
            },
        }

        class DummyOnlineCollector:
            # Intentionally NO self.out AND NO self.planned attribute
            def __init__(self, args, student, online, trace):
                self.args = args
                self.student = student
                self.online = online
                self.trace = trace
                self.mode = 'branch'
                win = types.SimpleNamespace(start_tick=5, kind='maintenance')
                self.windows = {1: win}

            def finish(self, rows, result):
                Path(self.args.output).joinpath('il2_manifest.json').write_text(json.dumps(manifest_payload))

        dummy_mod = types.ModuleType('collect_il2_online')
        dummy_mod.OnlineCollector = DummyOnlineCollector
        prev_mod = sys.modules.get('collect_il2_online')
        sys.modules['collect_il2_online'] = dummy_mod
        try:
            args = types.SimpleNamespace(output=out_dir, r2_compact_hook=True)
            hook = collect_il2_audited.make_hook(args, None, None, tr)
            assert not hasattr(hook, 'out')
            assert not hasattr(hook, 'planned')
            hook.finish([], {'episodes': 2})
        finally:
            if prev_mod is not None:
                sys.modules['collect_il2_online'] = prev_mod
            else:
                sys.modules.pop('collect_il2_online', None)

        audit_file = out_dir / 'il2_substep_audit.json'
        assert audit_file.is_file()
        data = json.loads(audit_file.read_text())
        assert data['compact_hook'] is True
        assert data['audit_complete'] is True
        assert data['qualified_for_training'] is False
        assert data['qualification_status'] == 'pending_review'
        assert data['summary']['audit_complete_branch_count'] == 1
        assert data['branches']['1']['qualified_for_training'] is False
        assert data['branches']['1']['audit_complete'] is True


def test_real_trace_29_29_6_29_hook_finish_parity() -> None:
    src = Path('/data/g1_stairs_work/il_r2_20261215/diag/r5_down_onboard_lead15/trace.npz')
    expected_3 = audit_effective_substep_window(src, eid=3, start_tick=323, horizon=20)
    expected_6 = audit_effective_substep_window(src, eid=6, start_tick=358, horizon=20)

    with np.load(src, allow_pickle=False) as z:
        T, N, S, _ = z['rate_target'].shape
        rate29 = np.full((T, N, S, 29), 3.21, dtype=np.float32)
        sent29 = np.full((T, N, S, 29), -2.34, dtype=np.float32)
        rate29[..., list(LOAD_JOINTS)] = z['rate_target']
        sent29[..., list(LOAD_JOINTS)] = z['sent_target']
        tr = types.SimpleNamespace(
            rows={
                'step': [int(x) for x in z['step']],
                'rate_target': list(rate29),
                'sent_target': list(sent29),
                'dq_substep': list(z['dq_substep']),
                'tau': list(z['tau']),
                'live': list(z['live']),
                'reset': list(z['reset']),
                'post_root': list(z['post_root']),
            },
            meta={
                'dt': z['dt'],
                'sim_dt': z['sim_dt'],
                'delay_ticks': z['delay_ticks'],
                'torque_limits': z['torque_limits'],
                'diagnostic_joints': z['diagnostic_joints'],
                'joint_names': z['joint_names'],
                'origins': z['origins'],
                'initial': z['initial'],
                'seed': z['seed'],
                'terrain': z['terrain'],
                'source_sha256': z['source_sha256'],
            },
        )

    with tempfile.TemporaryDirectory() as tmpdir:
        out_dir = Path(tmpdir)
        manifest_payload = {
            'metadata': {'seed': 61215031, 'split': 'validation', 'terrain': 'stairs_down', 'delay_physics_ticks': 20},
            'windows': {
                '3': {'accepted': True, 'sample_category': 'maintenance'},
                '6': {'accepted': False, 'rejection': 'sustained_500hz_effort_saturation', 'sample_category': 'maintenance'},
            },
        }

        class DummyBranchNoPlanned:
            def __init__(self, args, student, online, trace):
                self.args = args
                self.trace = trace
                self.mode = 'branch'
                self.windows = {
                    3: types.SimpleNamespace(start_tick=323, kind='maintenance'),
                    6: types.SimpleNamespace(start_tick=358, kind='maintenance'),
                }

            def finish(self, rows, result):
                Path(self.args.output).joinpath('il2_manifest.json').write_text(json.dumps(manifest_payload))

        dummy_mod = types.ModuleType('collect_il2_online')
        dummy_mod.OnlineCollector = DummyBranchNoPlanned
        prev_mod = sys.modules.get('collect_il2_online')
        sys.modules['collect_il2_online'] = dummy_mod
        try:
            args = types.SimpleNamespace(output=out_dir, r2_compact_hook=True)
            hook = collect_il2_audited.make_hook(args, None, None, tr)
            hook.finish([], {'episodes': 16})
        finally:
            if prev_mod is not None:
                sys.modules['collect_il2_online'] = prev_mod
            else:
                sys.modules.pop('collect_il2_online', None)

        rep = json.loads((out_dir / 'il2_substep_audit.json').read_text())
        assert rep['audit_complete'] is True
        assert rep['qualified_for_training'] is False
        assert rep['branches']['3']['substep_audit'] == expected_3
        assert rep['branches']['6']['substep_audit'] == expected_6
        assert rep['branches']['6']['manifest_rejection'] == 'sustained_500hz_effort_saturation'


def test_missing_audit_fields_marked_unqualified() -> None:
    tr = build_synthetic_trace(T=26, N=2)  # truncated for start_tick=5, delay=20 (needs >= 270 substeps)
    # Intentionally omit post_root/origins/initial to test missing trajectory envelope marking
    manifest = {
        'metadata': {'seed': 61215011, 'split': 'train', 'terrain': 'stairs_down', 'delay_physics_ticks': 20},
        'windows': {'1': {'accepted': True, 'sample_category': 'maintenance'}},
    }
    rep = build_audited_branch_report(tr, branches={1: {'start_tick': 5, 'kind': 'maintenance'}}, manifest=manifest, compact_hook=True)
    assert rep['audit_complete'] is False
    assert rep['qualified_for_training'] is False
    b1 = rep['branches']['1']
    assert b1['substep_audit_ok'] is False
    assert b1['audit_complete'] is False
    assert 'substep_audit' in b1['missing_audit_items']
    assert 'final_progress_from_origin_m' in b1['missing_audit_items']
    assert 'max_lateral_from_initial_m' in b1['missing_audit_items']
    assert b1['qualified_for_training'] is False
    assert b1['qualification_status'] == 'pending_review'
    assert any(r.startswith('substep_audit_failed:') for r in b1['non_qualification_reasons'])
    assert any(r.startswith('trajectory_envelope_failed:') for r in b1['non_qualification_reasons'])


def test_offline_real_diag_traces() -> None:
    for diag_dir, expected_envs in (
        (Path('/data/g1_stairs_work/il_r2_20261215/diag/r5_down_onboard_lead15'), [3, 6]),
        (Path('/data/g1_stairs_work/il_r2_20261215/diag/il1_down_onboard_lead15_replay'), [6, 8]),
    ):
        trace_path = diag_dir / 'trace.npz'
        rep = build_audited_branch_report(trace_path, compact_hook=None, mode='offline_diag')
        assert rep['audit_complete'] is True
        assert rep['qualified_for_training'] is False
        assert rep['qualification_status'] == 'pending_review'
        assert 'no_il2_manifest' in rep['non_qualification_reasons']
        assert sorted(int(k) for k in rep['branches']) == expected_envs
        for eid in expected_envs:
            b = rep['branches'][str(eid)]
            assert b['substep_audit_ok'] is True, f'{diag_dir} env {eid} failed: {b["substep_audit_error"]}'
            assert b['audit_complete'] is True
            assert b['final_progress_from_origin_m'] is not None
            assert b['max_lateral_from_initial_m'] is not None
            assert b['qualified_for_training'] is False
            assert b['qualification_status'] == 'pending_review'
            assert 'no_il2_manifest' in b['non_qualification_reasons']


def main() -> None:
    test_branch_report_accepted_and_rejected()
    test_post_root_truncated_on_first_termination()
    test_mocked_online_collector_finish_writes_audit_json()
    test_real_trace_29_29_6_29_hook_finish_parity()
    test_missing_audit_fields_marked_unqualified()
    test_offline_real_diag_traces()
    print('TEST_COLLECT_IL2_AUDITED_ALL_PASS')


if __name__ == '__main__':
    main()
