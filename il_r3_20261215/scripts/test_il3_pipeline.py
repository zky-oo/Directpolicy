"""CPU unit tests for R3 timing, collector hook (diagnose + branch w/ mismatch), and paired comparison."""
from __future__ import annotations

import json
import os
from pathlib import Path
import sys
import tempfile
import types
import numpy as np

R3_SCRIPTS = Path(__file__).resolve().parent
R2_SCRIPTS = Path('/data/g1_stairs_work/il_r2_20261215/scripts')
for _p in (R2_SCRIPTS, R3_SCRIPTS):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

from audit_il2_substeps import LOAD_JOINTS
from collect_il2_windows import CONTROL_DT, PHYSICS_DT, RecoveryWindow, SUBSTEPS, teacher_label
from collect_il3_hook import audit_branch_queue_29d, verify_pre_handover_history_r3
from compare_il3_paired import _safe_span, _extract_case_slice
from r3_timing import audit_effective_substep_span, compute_support_states, select_paired_switches
from test_audit_il2_substeps import build_synthetic_trace


def _make_base_trace(T: int = 160, N: int = 5):
    tr = build_synthetic_trace(T=T, N=N, S=10, delay_ticks=20, as_rows=True, mixed_branch_layout=True)
    # Fix all-live baseline trajectory with realistic alpha/cmd starting at tick 29 / 33
    alpha = np.ones((T,), dtype=np.float64)
    alpha[:29] = 0.5
    cmd = np.zeros((T, N, 3), dtype=np.float32)
    cmd[33:, :, 0] = 0.5
    gravity = np.zeros((T, N, 3), dtype=np.float64)
    gravity[:, :, 2] = -1.0
    root = np.zeros((T, N, 13), dtype=np.float32)
    base_h = np.full((T, N), 0.72, dtype=np.float32)
    target = np.zeros((T, N, 29), dtype=np.float32)
    foot_force4 = np.zeros((T, N, 4), dtype=np.float32)
    foot_cc = np.zeros((T, N, 2), dtype=np.int32)
    # Default continuous right stance
    foot_force4[:, :, 2] = 200.0
    foot_cc[:, :, 1] = 4

    # Env 0: failure_recovery WITH explicit anchor at risk=120, left-foot touchdown at t_td=76 => s=72 (W=[65,80])
    root[120:, 0, 9] = -1.2
    foot_force4[:, 0, :2] = 0.0
    foot_force4[76:, 0, 0] = 180.0  # t_td=76 -> t-2=74(F), t-1=75(F), t=76(T), t+1=77(T) => s=t_td-4=72!
    # Also inject chatter on foot_contact_count at 74-75 with 0 N force to verify force>10N ignores contact chatter!
    foot_cc[74:, 0, 0] = 4

    # Env 1: failure_recovery WITHOUT diagnostic anchor (reasons == ['last_live_tick_without_diagnostic_event']) -> MUST exclude!
    # Env 2: maintenance with risk=80 (< 83) -> MUST exclude!
    base_h[80, 2] = 0.45

    # Env 3: maintenance with risk=110 (W=[55, 70]), NO touchdown in [55..70], support change at t=66 => s=62!
    base_h[110, 3] = 0.50
    foot_force4[66:, 3, 2] = 0.0  # right foot lifts at t=66 -> boolean support vector changes at t=66 => s=62!

    # Env 4: maintenance with risk=125 (W=[70, 85]), NO touchdown or support change in [70..85] -> fallback_minus_48 => s=77!
    base_h[125, 4] = 0.50

    tr.rows.update({
        'student_alpha': list(alpha),
        'student_command': list(cmd),
        'gravity': list(gravity),
        'root': list(root),
        'post_root': list(root),
        'base_h': list(base_h),
        'target': list(target),
        'foot_force4': list(foot_force4),
        'foot_contact_count': list(foot_cc),
    })
    tr.meta['origins'] = np.zeros((N, 3), dtype=np.float32)
    tr.meta['initial'] = np.zeros((N, 13), dtype=np.float32)
    return tr


def test_r3_timing_selection_and_force_touchdown() -> None:
    tr = _make_base_trace()
    online_ticks = set(range(29, 160))
    rows = [
        {'env': 0, 'passed': False, 'survived': False},
        {'env': 1, 'passed': False, 'survived': False},
        {'env': 2, 'passed': True, 'survived': True},
        {'env': 3, 'passed': True, 'survived': True},
        {'env': 4, 'passed': True, 'survived': True},
    ]
    plan = select_paired_switches(tr.rows, tr.meta, rows, online_ticks)
    assert plan['paired_envs'] == [0, 3, 4], f"Unexpected paired_envs: {plan['paired_envs']}"
    assert plan['all_envs']['1']['exclusion_reason'] == 'failure_without_diagnostic_anchor'
    assert plan['all_envs']['2']['exclusion_reason'] == 'risk_lt_83'

    # Env 0: touchdown at t_td=76 => s=72 despite contact_count chatter at 74
    e0 = plan['all_envs']['0']
    assert e0['start_lead15'] == 105
    assert e0['start_early'] == 72
    assert e0['early_selection']['rule'] == 'touchdown_pre_4'
    assert e0['early_selection']['event_tick_t'] == 76
    assert e0['early_selection']['touchdown_feet'] == ['left']

    # Env 3: support change at t=66 => s=62
    e3 = plan['all_envs']['3']
    assert e3['start_lead15'] == 95
    assert e3['start_early'] == 62
    assert e3['early_selection']['rule'] == 'support_change_pre_4'
    assert e3['early_selection']['event_tick_t'] == 66

    # Env 4: fallback risk - 48 = 77
    e4 = plan['all_envs']['4']
    assert e4['start_lead15'] == 110
    assert e4['start_early'] == 77
    assert e4['early_selection']['rule'] == 'fallback_minus_48'


def test_substep_span_does_not_overshoot_delay() -> None:
    tr = _make_base_trace()
    # Physical end = 100 -> eff_end MUST be 100 * 10 = 1000 (NOT 1020!)
    span = audit_effective_substep_span(tr, eid=1, sw_tick=50, physical_end_tick_exclusive=100, horizon_label='exact_end')
    assert span['effective_substep_range'] == [520, 1000], span['effective_substep_range']
    assert span['effective_substep_count'] == 480

    # If live ends at tick 90, caps cleanly at 90 * 10 = 900
    for t in range(90, 120):
        tr.rows['live'][t][1] = False
    span_cap = audit_effective_substep_span(tr, eid=1, sw_tick=50, physical_end_tick_exclusive=100, horizon_label='capped_end')
    assert span_cap['effective_substep_range'] == [520, 900], span_cap['effective_substep_range']
    assert span_cap['truncated_before_requested_end'] is True


def test_real_diag_trace_slice_and_span() -> None:
    p = Path('/data/g1_stairs_work/il_r2_20261215/diag/r5_down_onboard_lead15/trace.npz')
    sp = _safe_span(p, eid=6, start_tick=320, physical_end=358 + 22, label='early_to_risk_plus_22')
    assert sp['ok'] is True
    assert sp['range'] == [3220, 3800]
    sl = _extract_case_slice(p, eid=6, start_tick=320, risk_tick=358)
    assert sl['start_tick'] == 320
    assert sl['end_tick_exclusive'] == 380
    assert len(sl['rate6']) == 60
    assert len(sl['target_29']) == 60


def test_queue_29d_clipped_and_tail_rejection() -> None:
    T, N = 80, 1
    start = 50
    delay = 20
    defaults = np.zeros((N, 29), dtype=np.float32)
    scales = np.ones((29,), dtype=np.float32)
    h_lower = np.full((29,), -1.0, dtype=np.float32)
    h_upper = np.full((29,), 1.0, dtype=np.float32)
    stand = np.zeros((29,), dtype=np.float32)
    limits = np.full((29,), 139.0, dtype=np.float32)
    for i in (4, 5, 10, 11):
        limits[i] = 35.0

    # Set raw_teacher exceeding h_upper (1.4 > 1.0) on joint 15 (arm) and leg joint 4 -> clipped in delayed_clamped!
    raw_teacher = np.zeros((T, N, 29), dtype=np.float32)
    raw_teacher[start : start + 22, 0, 15] = 1.4
    raw_targets, _ = teacher_label(raw_teacher[:, 0], defaults[0], scales, h_lower, h_upper)
    enqueued = raw_targets.copy()
    delayed_clamped = np.zeros((T, N, SUBSTEPS, 29), dtype=np.float32)
    queue_before = np.zeros((T, delay, N, 6), dtype=np.float32)
    for t in range(T):
        abs_sub = t * SUBSTEPS
        before_ids = (np.arange(abs_sub - delay, abs_sub) // SUBSTEPS).astype(np.int32)
        qb = enqueued[np.maximum(before_ids, 0)][:, list(LOAD_JOINTS)].copy()
        qb[before_ids < 0] = stand[list(LOAD_JOINTS)]
        queue_before[t, :, 0] = qb
        src_ids = (np.arange(abs_sub - delay, abs_sub - delay + SUBSTEPS) // SUBSTEPS).astype(np.int32)
        sel = enqueued[np.maximum(src_ids, 0)].copy()
        sel[src_ids < 0] = stand
        delayed_clamped[t, 0] = np.clip(sel, h_lower, h_upper)

    live = np.ones((T, N), dtype=bool)
    reset = np.zeros((T, N), dtype=bool)
    tr = types.SimpleNamespace(
        meta={
            'delay_ticks': delay,
            'diagnostic_joints': list(LOAD_JOINTS),
            'torque_limits': limits,
            'default_q': defaults,
            'action_scales': scales,
            'harness_lower': h_lower,
            'harness_upper': h_upper,
            'standing_target': stand,
        },
        rows={
            'step': list(range(T)),
            'live': list(live),
            'reset': list(reset),
            'tau': list(np.zeros((T, N, SUBSTEPS, 29), dtype=np.float32)),
            'target': list(raw_targets[:, None, :]),
            'enqueued': list(enqueued[:, None, :]),
            'delayed_clamped': list(delayed_clamped),
            'teacher_raw': list(raw_teacher),
            'raw_exec': list(raw_teacher),
            'teacher_use': list(np.ones((T, N), dtype=bool)),
            'queue_before': list(queue_before),
        },
    )
    win = RecoveryWindow(start, delay)
    win.observations[0] = {'state': np.zeros((10, 114), dtype=np.float32)}
    for off in range(20):
        win.observation_dq_histories[off] = np.zeros((10, 29), dtype=np.float32)
    res_ok = audit_branch_queue_29d(tr, eid=0, start=start, window=win)
    assert res_ok['queue_audit_ok'] is True, res_ok['queue_errors']
    assert res_ok['window_rejection'] is None
    assert res_ok['max_clipped_enqueue_vs_delayed_29d_rad'] == 0.0

    # Now truncate live at start + 21 (21 ticks = 210 substeps < 220 = 20*10 + 20 tail) -> must reject!
    for t in range(start + 21, T):
        tr.rows['live'][t][0] = False
    win_short = RecoveryWindow(start, delay)
    win_short.observations[0] = {'state': np.zeros((10, 114), dtype=np.float32)}
    for off in range(20):
        win_short.observation_dq_histories[off] = np.zeros((10, 29), dtype=np.float32)
    res_short = audit_branch_queue_29d(tr, eid=0, start=start, window=win_short)
    assert res_short['queue_audit_ok'] is False
    assert res_short['window_rejection'] == 'incomplete_delay_tail_substeps'


def test_pre_handover_history_distinct_ticks() -> None:
    T, N = 60, 1
    start = 50
    target = np.zeros((T, N, 29), dtype=np.float32)
    last_target = np.zeros((T, N, 29), dtype=np.float32)
    # Give every tick a distinct joint value: at tick t, last_target[t] == target[t - 1]
    for t in range(T):
        target[t, 0, :] = np.float32(0.01 * (t + 1) + 0.001 * np.arange(29, dtype=np.float32))
        if t > 0:
            last_target[t, 0, :] = target[t - 1, 0, :]
    tr = types.SimpleNamespace(
        rows={
            'target': list(target),
            'last_target': list(last_target),
            'teacher_use': list(np.zeros((T, N), dtype=bool)),
        }
    )
    # Sampler history at `start` holds target[start - 10 : start] == last_target[start - 9 : start + 1]
    sampler_ok = target[start - 10 : start, 0, :].copy()
    res_ok = verify_pre_handover_history_r3(tr, eid=0, start=start, sampler_history=sampler_ok)
    assert res_ok['ok'] is True and res_ok['last_vs_target_equal'] is True and res_ok['max_abs_diff_rad'] == 0.0, res_ok

    # Off-by-one shifted history (last_target[start - 10 : start]) MUST be rejected!
    shifted = last_target[start - 10 : start, 0, :].copy()
    res_bad = verify_pre_handover_history_r3(tr, eid=0, start=start, sampler_history=shifted)
    assert res_bad['ok'] is False and res_bad['max_abs_diff_rad'] > 0.005, res_bad


def main() -> None:
    test_r3_timing_selection_and_force_touchdown()
    test_substep_span_does_not_overshoot_delay()
    test_real_diag_trace_slice_and_span()
    test_queue_29d_clipped_and_tail_rejection()
    test_pre_handover_history_distinct_ticks()
    print('TEST_IL3_PIPELINE_ALL_PASS')


if __name__ == '__main__':
    main()
