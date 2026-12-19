"""CPU unit tests for R5 schedule, causal handback selector, 4-layer delay-tail audit (including R4 102#14), & heading risk."""
from __future__ import annotations

from pathlib import Path
import sys
import types
import numpy as np

R5_SCRIPTS = Path(__file__).resolve().parent
R4_SCRIPTS = Path('/data/g1_stairs_work/il_r4_20261215/scripts')
R3_SCRIPTS = Path('/data/g1_stairs_work/il_r3_20261215/scripts')
R2_SCRIPTS = Path('/data/g1_stairs_work/il_r2_20261215/scripts')
for _p in (R2_SCRIPTS, R3_SCRIPTS, R4_SCRIPTS, R5_SCRIPTS):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

from audit_il2_substeps import LOAD_JOINTS, LOAD_JOINT_NAMES
from collect_il2_windows import CONTROL_DT, SUBSTEPS, teacher_label
from collect_il5_hook import audit_branch_queue_29d_r5
from r5_core import (
    audit_handback_full_r5,
    build_r5_schedule,
    detect_lateral_risk_diag,
    select_causal_handback_r5,
    verify_schedule_alignment,
)


def test_r5_schedule_and_startup_zeroing() -> None:
    s_straight, m_st = build_r5_schedule('straight_vx055_yaw0', n=2, steps=700, dt=0.02)
    s_turn, m_tn = build_r5_schedule('turn_vx055_yaw030', n=2, steps=700, dt=0.02)
    # Startup stand + vx ramp bit-identical up to 3.60s (tick 180)
    assert np.array_equal(s_straight[:180], s_turn[:180])
    assert np.allclose(s_turn[:30, :, 3], 1.0)
    assert np.allclose(s_turn[40:, :, 0], 0.55)
    assert abs(m_tn['turn_vyaw_peak'] - 0.30) < 1e-6
    assert 2.1 <= m_tn['yaw_gt_0p25_duration_s'] <= 2.4
    assert 0.65 <= m_tn['yaw_integral_rad'] <= 0.75

    # Mock student_command zeroed through alpha < 1.0 (ticks 0..29) + steady after
    alpha = np.minimum(1.0, np.maximum(0.0, (np.arange(700) - 9) * 0.02 / 0.4))
    scmd = s_turn[:, :, :3].copy()
    scmd[alpha < 1.0 - 1e-6] = 0.0
    scmd[29] = 0.0
    fake = {'command': s_turn, 'student_command': scmd, 'live': np.ones((700, 2), dtype=bool), 'student_alpha': alpha}
    chk = verify_schedule_alignment(fake, s_turn)
    assert chk['ok'] is True, chk


def _mk_synthetic_trace(T: int = 150) -> dict[str, np.ndarray]:
    limits = np.full((29,), 139.0, dtype=np.float32)
    root = np.zeros((T, 1, 13), dtype=np.float32)
    root[:, 0, 6] = 1.0  # quat w=1 -> yaw=0
    root[:, 0, 7] = 0.50  # v_fwd=0.50, v_lat=0.0
    grav = np.zeros((T, 1, 3), dtype=np.float64)
    grav[:, 0, 2] = -1.0  # upright 0 deg
    ff4 = np.zeros((T, 1, 4), dtype=np.float32)
    ff4[:, 0, 0] = 300.0  # left foot loaded
    dq = np.zeros((T, 1, 29), dtype=np.float32)
    tau = np.zeros((T, 1, SUBSTEPS, 29), dtype=np.float32)
    return {
        'live': np.ones((T, 1), dtype=bool),
        'reset': np.zeros((T, 1), dtype=bool),
        'foot_force4': ff4,
        'gravity': grav,
        'root': root,
        'dq': dq,
        'torque_limits': limits,
        'tau': tau,
    }


def test_causal_handback_strict_causality_and_5tick_window() -> None:
    src = _mk_synthetic_trace(160)
    s = 30
    # Inject a brief tilt spike at t=47 (so t=50 has tilt_max5 > 15 -> blocked until t=52 where [48..52] is clean)
    src['gravity'][47, 0, 2] = -0.90  # ~25.8 deg
    # Also inject reset[52]=True and tau[52]=100% AND dq[53]=30 -> MUST NOT block selection of t=52!
    src['reset'][52, 0] = True
    src['tau'][52, 0, :, list(LOAD_JOINTS)] = 139.0
    src['dq'][53, 0, 3] = 30.0
    res = select_causal_handback_r5(src, eid=0, start_tick=s, h_min=20, h_max=100)
    assert res['handback_timed_out'] is False
    assert res['selected_t_hb'] == 52, res
    assert res['H'] == 22

    # Inject sustained 20ms torque saturation in prior ticks [49..51] -> pushes t_hb forward!
    src2 = _mk_synthetic_trace(160)
    src2['tau'][49:51, 0, :10, 3] = 139.0  # 20 substeps >= 10 -> blocks t=50..53
    res2 = select_causal_handback_r5(src2, eid=0, start_tick=s, h_min=20, h_max=100)
    assert res2['selected_t_hb'] == 54, res2

    # Timeout case when continuous lateral velocity > 0.30
    src3 = _mk_synthetic_trace(160)
    src3['root'][:, 0, 8] = 0.40
    res3 = select_causal_handback_r5(src3, eid=0, start_tick=s, h_min=20, h_max=100)
    assert res3['handback_timed_out'] is True and res3['H'] is None


def test_heading_lateral_risk_ignores_pure_turn() -> None:
    T = 120
    src = _mk_synthetic_trace(T)
    # Robot turns cleanly at 0.30 rad/s while maintaining v_lat=0 in heading frame (`v_world = 0.55 * (cos psi, sin psi)`)
    psi = np.linspace(0.0, 0.70, T)
    src['root'][:, 0, 5] = np.sin(0.5 * psi)
    src['root'][:, 0, 6] = np.cos(0.5 * psi)
    src['root'][:, 0, 7] = 0.55 * np.cos(psi)
    src['root'][:, 0, 8] = 0.55 * np.sin(psi)
    src['root'][:, 0, 1] = np.cumsum(src['root'][:, 0, 8] * CONTROL_DT)  # > 1.0 m world Y drift!
    d_turn = detect_lateral_risk_diag(src, eid=0, risk_tick=None, threshold_m_s=0.50, window=10)
    assert d_turn['triggered'] is False, d_turn

    # Now add genuine heading-frame lateral slip > 0.50 m/s
    src['root'][40:, 0, 7] += -0.60 * np.sin(psi[40:])
    src['root'][40:, 0, 8] += 0.60 * np.cos(psi[40:])
    d_slip = detect_lateral_risk_diag(src, eid=0, risk_tick=60, threshold_m_s=0.50, window=10)
    assert d_slip['triggered'] is True and d_slip['first_flag_tick'] == 48, d_slip


def test_r4_102_14_delay_tail_rejected_and_variable_h_queue() -> None:
    # 1. Verify R4 102#14 natural_ret20 is deterministically rejected by new R5 full delay-tail audit!
    p_102_14 = Path('/data/g1_stairs_work/il_r4_20261215/dev/stairs_down_s61215102_d8/natural_ret20/trace.npz')
    with np.load(p_102_14, allow_pickle=False) as z:
        aud14 = audit_handback_full_r5(z, eid=14, start_tick=230, return_after=20)
    assert aud14['full_window_gate_ok'] is False, aud14
    assert 'delay_tail_50hz_dq_gt_18' in aud14['full_window_gate_rejections']
    assert aud14['delay_tail_only_500hz']['max_abs_dq_substep_rad_s'] > 46.0
    assert any(x['tick'] == 251 and abs(x['dq_rad_s'] - 26.3143) < 0.01 for x in aud14['obs_50hz_gt_18']['delay_tail'])

    # 2. Synthetic variable H=45 queue audit check
    T, N, s, H, delay = 120, 1, 20, 45, 20
    defaults = np.zeros((N, 29), dtype=np.float32)
    scales = np.ones((29,), dtype=np.float32)
    h_lower = np.full((29,), -1.0, dtype=np.float32)
    h_upper = np.full((29,), 1.0, dtype=np.float32)
    stand = np.zeros((29,), dtype=np.float32)
    student_target = np.zeros((T, N, 29), dtype=np.float32)
    raw_teacher = np.zeros((T, N, 29), dtype=np.float32)
    for t in range(T):
        student_target[t, 0, :] = np.float32(0.004 * t)
        raw_teacher[t, 0, :] = np.float32(0.01 * t)
    teacher_raw_targets, _ = teacher_label(raw_teacher[:, 0], defaults[0], scales, h_lower, h_upper)
    teacher_use = np.zeros((T, N), dtype=bool)
    teacher_use[s : s + H, 0] = True
    target = np.where(teacher_use[:, :, None], teacher_raw_targets[:, None, :], student_target)
    enqueued = target[:, 0, :].copy()
    raw_exec = np.where(teacher_use[:, :, None], raw_teacher, np.clip((student_target - defaults) / scales, -100.0, 100.0)).astype(np.float32)

    delayed_clamped = np.zeros((T, N, SUBSTEPS, 29), dtype=np.float32)
    queue_before = np.zeros((T, delay, N, 6), dtype=np.float32)
    for t in range(T):
        abs_sub = t * SUBSTEPS
        b_ids = (np.arange(abs_sub - delay, abs_sub) // SUBSTEPS).astype(np.int32)
        qb = enqueued[np.maximum(b_ids, 0)][:, list(LOAD_JOINTS)].copy()
        qb[b_ids < 0] = stand[list(LOAD_JOINTS)]
        queue_before[t, :, 0] = qb
        s_ids = (np.arange(abs_sub - delay, abs_sub - delay + SUBSTEPS) // SUBSTEPS).astype(np.int32)
        sel = enqueued[np.maximum(s_ids, 0)].copy()
        sel[s_ids < 0] = stand
        delayed_clamped[t, 0] = np.clip(sel, h_lower, h_upper)

    jnames = [f'j{i}' for i in range(29)]
    for ji, jn in zip(LOAD_JOINTS, LOAD_JOINT_NAMES):
        jnames[ji] = jn
    tr = types.SimpleNamespace(
        meta={
            'delay_ticks': delay, 'diagnostic_joints': list(LOAD_JOINTS),
            'default_q': defaults, 'action_scales': scales, 'standing_target': stand,
            'harness_lower': h_lower, 'harness_upper': h_upper,
        },
        rows={
            'live': list(np.ones((T, N), dtype=bool)), 'reset': list(np.zeros((T, N), dtype=bool)),
            'target': list(target), 'student_target': list(student_target),
            'last_target': list(np.concatenate([np.zeros((1, N, 29), dtype=np.float32), target[:-1]], axis=0)),
            'enqueued': list(enqueued[:, None, :]), 'delayed_clamped': list(delayed_clamped),
            'teacher_raw': list(raw_teacher), 'raw_exec': list(raw_exec),
            'teacher_use': list(teacher_use), 'queue_before': list(queue_before),
        },
    )
    hb = s + H
    extra_prev = {k: target[k - 10 : k, 0, :].copy() for k in (hb, hb + 2, hb + 5)}
    q_res = audit_branch_queue_29d_r5(tr, eid=0, start=s, return_after=H, extra_obs_prev_targets=extra_prev)
    assert q_res['queue_audit_ok'] is True, q_res['queue_errors']
    assert q_res['teacher_ticks_observed'] == H
    assert q_res['handback_audit']['hb_eff_student_effective_ok'] is True


def test_build_r5_source_anchors() -> None:
    import collect_il5_hook  # noqa: F401
    import compare_il5_handback  # noqa: F401
    from run_eval_r5 import build_r5_source

    ns, src, src_path = build_r5_source()
    assert 'Trace' in ns and 'Teacher' in ns
    assert '--r5-return-after-map' in src
    assert '--r5-cmd-schedule-mode' in src
    assert 'build_r5_schedule' in src
    compile(src, src_path, 'exec')


def test_comparator_post20_and_rel_dx_guards() -> None:
    from compare_il5_handback import _eval_post20_extension, _min_rel_dx

    assert _min_rel_dx('stairs_down') == 3.0
    assert _min_rel_dx('stairs_up') == 2.5

    # Case 1: env dies at g+10 (< g+20) -> post20 MUST reject (`died_before_g_plus_20`)
    T = 100
    target = np.zeros((T, 1, 29), dtype=np.float32)
    full_aud = {
        'effective_handback_tick': 50,
        'live_ticks': 60,
        'sub_live_ticks': 60,
        'obs_50hz_gt_18': {'post_handback_20ticks': []},
        'post_handback_20ticks_500hz': {'max_sat95_run_substeps': 0},
    }
    p20_short = _eval_post20_extension({'target': target}, full_aud, eid=0, s=28, ra_e=20)
    assert p20_short['post20_ok'] is False
    assert any('died_before_g_plus_20' in r for r in p20_short['reasons'])

    # Case 2: cross-boundary 4-tick knee extension across g=50 (target[48]=1.3, target[52]=0.0 -> ext=1.3 >= 1.2)
    target2 = np.zeros((T, 1, 29), dtype=np.float32)
    target2[48, 0, 3] = 1.3
    full_aud2 = {
        'effective_handback_tick': 50,
        'live_ticks': 90,
        'sub_live_ticks': 90,
        'obs_50hz_gt_18': {'post_handback_20ticks': []},
        'post_handback_20ticks_500hz': {'max_sat95_run_substeps': 0},
    }
    p20_knee = _eval_post20_extension({'target': target2}, full_aud2, eid=0, s=28, ra_e=20)
    assert p20_knee['post20_ok'] is False
    assert 'post20_cross_boundary_knee_extension_spike' in p20_knee['reasons']


def test_queue_before_4d_env_slicing() -> None:
    import tempfile
    from compare_il4_handback import COMMON_FIELDS
    from compare_il5_handback import _compare_trace_slice

    T, Q, N = 15, 20, 16
    with tempfile.TemporaryDirectory() as td:
        p1, p2 = Path(td) / 'a.npz', Path(td) / 'b.npz'
        base = {'root': np.zeros((T, N, 13), dtype=np.float32), 'queue_before': np.zeros((T, Q, N, 6), dtype=np.float32)}
        for k in COMMON_FIELDS:
            if k not in base:
                base[k] = np.zeros((T, N, 1), dtype=np.float32)
        mod = {k: v.copy() for k, v in base.items()}
        # Modify ONLY env 4 (`mod['queue_before'][:, :, 4]`) -> must fail for eid=4 and pass for eid=7!
        mod['queue_before'][5, 12, 4, 0] = 0.25
        np.savez(p1, **base)
        np.savez(p2, **mod)
        r4 = _compare_trace_slice(p1, p2, eid=4, upto=T, label='test_eid4', extra_fields=('queue_before',))
        r7 = _compare_trace_slice(p1, p2, eid=7, upto=T, label='test_eid7', extra_fields=('queue_before',))
        assert r4['exact_match'] is False and r4['first_diff']['field'] == 'queue_before', r4
        assert r7['exact_match'] is True, r7


def main() -> None:
    test_r5_schedule_and_startup_zeroing()
    test_causal_handback_strict_causality_and_5tick_window()
    test_heading_lateral_risk_ignores_pure_turn()
    test_r4_102_14_delay_tail_rejected_and_variable_h_queue()
    test_build_r5_source_anchors()
    test_comparator_post20_and_rel_dx_guards()
    test_queue_before_4d_env_slicing()
    print('TEST_IL5_PIPELINE_ALL_PASS')


if __name__ == '__main__':
    main()
