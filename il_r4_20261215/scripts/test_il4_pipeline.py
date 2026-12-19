"""CPU unit tests for R4 mixed teacher->student handback queue, history, and 500 Hz transition audit."""
from __future__ import annotations

import json
from pathlib import Path
import sys
import types
import numpy as np

R4_SCRIPTS = Path(__file__).resolve().parent
R3_SCRIPTS = Path('/data/g1_stairs_work/il_r3_20261215/scripts')
R2_SCRIPTS = Path('/data/g1_stairs_work/il_r2_20261215/scripts')
for _p in (R2_SCRIPTS, R3_SCRIPTS, R4_SCRIPTS):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

from audit_il2_substeps import LOAD_JOINTS, LOAD_JOINT_NAMES
from collect_il2_windows import CONTROL_DT, HORIZON, PHYSICS_DT, RecoveryWindow, SUBSTEPS, teacher_label
from collect_il4_hook import _safe_span_bounds, audit_branch_queue_29d_r4, verify_mixed_history_at_tick
from compare_il4_handback import _compute_diag_prefix_from_artifacts, _summarize_comparisons, _verify_substep_span


def test_handback_return_after_20_audit_and_rejection_guard() -> None:
    T, N = 100, 1
    start = 45
    delay = 20
    return_after = 20
    defaults = np.zeros((N, 29), dtype=np.float32)
    scales = np.ones((29,), dtype=np.float32)
    h_lower = np.full((29,), -1.0, dtype=np.float32)
    h_upper = np.full((29,), 1.0, dtype=np.float32)
    stand = np.zeros((29,), dtype=np.float32)
    limits = np.full((29,), 139.0, dtype=np.float32)
    for i in (4, 5, 10, 11):
        limits[i] = 35.0

    # Student targets vary smoothly across time; teacher targets during [start, start+20) differ clearly!
    student_target = np.zeros((T, N, 29), dtype=np.float32)
    raw_teacher = np.zeros((T, N, 29), dtype=np.float32)
    for t in range(T):
        student_target[t, 0, :] = np.float32(0.005 * t)
        raw_teacher[t, 0, :] = np.float32(0.02 * t)
    # Force clipping on arm joint 15 during teacher window to test clip vs unclipped FIFO
    raw_teacher[start : start + return_after, 0, 15] = 1.5

    teacher_raw_targets, _ = teacher_label(raw_teacher[:, 0], defaults[0], scales, h_lower, h_upper)
    teacher_use = np.zeros((T, N), dtype=bool)
    teacher_use[start : start + return_after, 0] = True

    target = np.where(teacher_use[:, :, None], teacher_raw_targets[:, None, :], student_target)
    enqueued = target[:, 0, :].copy()
    raw_exec = np.where(
        teacher_use[:, :, None],
        raw_teacher,
        np.clip((student_target - defaults[None, :, :]) / scales[None, :], -100.0, 100.0),
    ).astype(np.float32)

    last_target = np.zeros((T, N, 29), dtype=np.float32)
    for t in range(1, T):
        last_target[t] = target[t - 1]

    delayed_clamped = np.zeros((T, N, SUBSTEPS, 29), dtype=np.float32)
    queue_before = np.zeros((T, delay, N, 6), dtype=np.float32)
    sent_target = np.zeros((T, N, SUBSTEPS, 29), dtype=np.float32)
    rate_target = np.zeros((T, N, SUBSTEPS, 29), dtype=np.float32)
    dq_sub = np.zeros((T, N, SUBSTEPS, 6), dtype=np.float32)
    for t in range(T):
        abs_sub = t * SUBSTEPS
        before_ids = (np.arange(abs_sub - delay, abs_sub) // SUBSTEPS).astype(np.int32)
        qb = enqueued[np.maximum(before_ids, 0)][:, list(LOAD_JOINTS)].copy()
        qb[before_ids < 0] = stand[list(LOAD_JOINTS)]
        queue_before[t, :, 0] = qb
        src_ids = (np.arange(abs_sub - delay, abs_sub - delay + SUBSTEPS) // SUBSTEPS).astype(np.int32)
        sel = enqueued[np.maximum(src_ids, 0)].copy()
        sel[src_ids < 0] = stand
        cl = np.clip(sel, h_lower, h_upper)
        delayed_clamped[t, 0] = cl
        sent_target[t, 0] = cl
        rate_target[t, 0] = cl

    # Inject a distinct post-handback jump at effective tick s+22 (substep (45+22)*10 = 670)
    sent_target[start + 22, 0, 0, list(LOAD_JOINTS)] += 0.08

    jnames = [f'j{i}' for i in range(29)]
    for ji, jn in zip(LOAD_JOINTS, LOAD_JOINT_NAMES):
        jnames[ji] = jn

    tr = types.SimpleNamespace(
        meta={
            'dt': CONTROL_DT,
            'sim_dt': PHYSICS_DT,
            'delay_ticks': delay,
            'diagnostic_joints': list(LOAD_JOINTS),
            'torque_limits': limits,
            'default_q': defaults,
            'action_scales': scales,
            'harness_lower': h_lower,
            'harness_upper': h_upper,
            'standing_target': stand,
            'joint_names': jnames,
        },
        rows={
            'step': list(range(T)),
            'live': list(np.ones((T, N), dtype=bool)),
            'reset': list(np.zeros((T, N), dtype=bool)),
            'tau': list(np.zeros((T, N, SUBSTEPS, 29), dtype=np.float32)),
            'dq': list(np.zeros((T, N, 29), dtype=np.float32)),
            'dq_substep': list(dq_sub),
            'rate_target': list(rate_target),
            'sent_target': list(sent_target),
            'target': list(target),
            'student_target': list(student_target),
            'last_target': list(last_target),
            'enqueued': list(enqueued[:, None, :]),
            'delayed_clamped': list(delayed_clamped),
            'teacher_raw': list(raw_teacher),
            'raw_exec': list(raw_exec),
            'teacher_use': list(teacher_use),
            'queue_before': list(queue_before),
        },
    )

    win = RecoveryWindow(start, delay)
    win.observations[0] = {'state': np.zeros((10, 114), dtype=np.float32)}
    for off in range(20):
        win.observation_dq_histories[off] = np.zeros((10, 29), dtype=np.float32)

    # Extra sampler mixed previous_target histories at handback s+20 and mixed s+22, s+25
    extra_prev = {
        start + 20: target[start + 10 : start + 20, 0, :].copy(),
        start + 22: target[start + 12 : start + 22, 0, :].copy(),
        start + 25: target[start + 15 : start + 25, 0, :].copy(),
    }
    res = audit_branch_queue_29d_r4(tr, eid=0, start=start, window=win, return_after=return_after, extra_obs_prev_targets=extra_prev)
    assert res['queue_audit_ok'] is True, res['queue_errors']
    assert res['teacher_ticks_observed'] == 20
    assert res['student_post_ticks_observed'] == T - (start + 20)
    hb = res['handback_audit']
    assert hb['s_plus_20_student_target_ok'] is True
    assert hb['s_plus_22_student_effective_ok'] is True
    assert hb['s_plus_22_max_abs_diff_rad'] == 0.0
    assert all(v['ok'] for v in hb['mixed_history_checks'].values())

    # Verify post-handback span sees the injected 0.08 rad jump at s+22!
    post_hb = _safe_span_bounds(tr, 0, start, (start + 22) * SUBSTEPS, (start + 32) * SUBSTEPS, 'post_hb')
    assert post_hb['ok'] is True
    assert abs(post_hb['overall']['max_abs_sent_minus_rate_rad'] - 0.08) < 1e-5

    # Verify corrupting mixed history at s+20 is caught!
    bad_extra = {**extra_prev, start + 20: student_target[start + 10 : start + 20, 0, :].copy()}
    win2 = RecoveryWindow(start, delay)
    win2.observations[0] = {'state': np.zeros((10, 114), dtype=np.float32)}
    for off in range(20):
        win2.observation_dq_histories[off] = np.zeros((10, 29), dtype=np.float32)
    res_bad = audit_branch_queue_29d_r4(tr, eid=0, start=start, window=win2, return_after=return_after, extra_obs_prev_targets=bad_extra)
    assert res_bad['queue_audit_ok'] is False
    assert 'mixed_history_at_handback_mismatch' in res_bad['queue_errors']


    # Missing required s+25 observation while env is live MUST also be rejected!
    incomplete_extra = {start + 20: extra_prev[start + 20], start + 22: extra_prev[start + 22]}
    win3 = RecoveryWindow(start, delay)
    win3.observations[0] = {'state': np.zeros((10, 114), dtype=np.float32)}
    for off in range(20):
        win3.observation_dq_histories[off] = np.zeros((10, 29), dtype=np.float32)
    res_inc = audit_branch_queue_29d_r4(tr, eid=0, start=start, window=win3, return_after=return_after, extra_obs_prev_targets=incomplete_extra)
    assert res_inc['queue_audit_ok'] is False
    assert (start + 25) in res_inc['handback_audit']['missing_mixed_ticks']
    assert 'mixed_history_at_handback_mismatch' in res_inc['queue_errors']


def test_compute_diag_prefix_regression_102_12() -> None:
    diag_dir = Path('/data/g1_stairs_work/il_r3_20261215/dev/stairs_down_s61215102_d8/diagnose')
    plan = json.loads((diag_dir / 'r3_paired_plan.json').read_text())
    expected = plan['all_envs']['12']['prefixes']['239']
    got = _compute_diag_prefix_from_artifacts(diag_dir, eid=12, tick=239)
    assert got == expected, f'{got} != {expected}'


def test_summarize_comparisons_excludes_dead_before_switch() -> None:
    def _mk_arm(rescued: bool = False, degraded: bool = False, ok: bool = True, accepted: bool = True, survived: bool = True) -> dict[str, object]:
        return {
            'survived': survived,
            'rescued_raw_vs_baseline': rescued,
            'degraded_vs_baseline': degraded,
            'endpoint_and_envelope_ok': ok,
            'diagnostic_accepted': accepted,
        }

    def _mk_pre(ok: bool = True) -> dict[str, object]:
        return {
            'diag_vs_early_pre_switch': {'exact_match': ok},
            'diag_vs_ret20_pre_switch': {'exact_match': ok},
            'early_vs_ret20_to_handback': {'exact_match': ok},
            'takeover_20_teacher_exact': {'exact_match': ok},
            's20_input_fingerprint_match': ok,
            's20_prefix_sha256_match': ok,
        }

    rows = [
        # Env 4 died before switch (`survived_to_switch=False`): excluded from causal denominator
        {
            'env': 4,
            'sample_category': 'failure_recovery',
            'spatial_regime': 'post_exit_instability',
            'survived_to_switch': False,
            'actual_baseline': {'endpoint_and_envelope_ok': False},
            'common_prehistory': _mk_pre(False),
            'early_continuous': _mk_arm(rescued=False, ok=False, accepted=False, survived=False),
            'early_ret20': _mk_arm(rescued=False, ok=False, accepted=False, survived=False),
        },
        # Env 9 survived to switch, but has prehistory mismatch: ALSO isolated from causal denominator
        {
            'env': 9,
            'sample_category': 'failure_recovery',
            'spatial_regime': 'in_tile_instability',
            'survived_to_switch': True,
            'actual_baseline': {'endpoint_and_envelope_ok': False},
            'common_prehistory': _mk_pre(False),
            'early_continuous': _mk_arm(rescued=True, ok=True, accepted=True),
            'early_ret20': _mk_arm(rescued=True, ok=True, accepted=True),
        },
        # Env 14: R4 baseline failed, ret20 rescued & accepted
        {
            'env': 14,
            'sample_category': 'failure_recovery',
            'spatial_regime': 'post_exit_instability',
            'survived_to_switch': True,
            'actual_baseline': {'endpoint_and_envelope_ok': False},
            'common_prehistory': _mk_pre(True),
            'early_continuous': _mk_arm(rescued=True, ok=True, accepted=True),
            'early_ret20': _mk_arm(rescued=True, ok=True, accepted=True),
        },
        # Env 6: R4 baseline passed, maintenance
        {
            'env': 6,
            'sample_category': 'maintenance',
            'spatial_regime': 'maintenance',
            'survived_to_switch': True,
            'actual_baseline': {'endpoint_and_envelope_ok': True},
            'common_prehistory': _mk_pre(True),
            'early_continuous': _mk_arm(ok=True, accepted=True),
            'early_ret20': _mk_arm(degraded=True, ok=False, accepted=False, survived=False),
        },
    ]
    s = _summarize_comparisons(rows, 'early_continuous', 'early_ret20')
    assert s['paired_total'] == 4
    assert s['prehistory_comparable_envs'] == [14, 6]
    assert [x['env'] for x in s['non_comparable_prehistory_envs']] == [4, 9]
    assert s['valid_handback_envs'] == [14, 6]
    assert s['excluded_not_live_at_switch_envs'] == [4]
    assert s['pre_switch_all_valid_exact'] is True
    assert s['common_to_handback_all_valid_exact'] is True
    assert s['s20_fingerprint_all_valid_match'] is True
    assert s['early_ret20']['valid_total'] == 2
    assert s['early_ret20']['valid_all_survived'] == 1
    assert s['early_ret20']['valid_all_endpoint_ok'] == 1
    assert s['early_ret20']['valid_all_audited_accepted'] == 1
    assert s['early_ret20']['actual_baseline_failed_total'] == 1
    assert s['early_ret20']['actual_baseline_failed_raw_rescued'] == 1
    assert s['early_ret20']['actual_baseline_passed_degraded'] == 1


def test_verify_substep_span_guards() -> None:
    good = {'ok': True, 'range': [3100, 3300], 'overall': {'max_abs_dq_substep_rad_s': 35.0}}
    out = _verify_substep_span(good, good, 3100, 3300, live_ticks=700, start=308, check_match_collector=True)
    assert out['overall']['max_abs_dq_substep_rad_s'] == 35.0

    # Hiding TypeError/None when live data exists MUST raise
    try:
        _verify_substep_span({'ok': False, 'error': 'TypeError: bad', 'overall': None}, good, 3100, 3300, live_ticks=700, start=308, check_match_collector=True)
        raise AssertionError('Expected RuntimeError on hidden error')
    except RuntimeError:
        pass

    # Only Insufficient live substeps when env died before s (e.g. 102#4 legacy live=368 < s=447) may be empty
    empty_dead = {'ok': False, 'error': 'ValueError: Insufficient live substeps for x', 'overall': None}
    out2 = _verify_substep_span(empty_dead, empty_dead, 4490, 4690, live_ticks=368, start=447, check_match_collector=False)
    assert out2['overall'] is None


def main() -> None:
    test_handback_return_after_20_audit_and_rejection_guard()
    test_compute_diag_prefix_regression_102_12()
    test_summarize_comparisons_excludes_dead_before_switch()
    test_verify_substep_span_guards()
    print('TEST_IL4_PIPELINE_ALL_PASS')


if __name__ == '__main__':
    main()
