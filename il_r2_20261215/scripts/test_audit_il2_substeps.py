"""CPU synthetic unit tests + real offline audit on r5_down_onboard_lead15 envs 3 & 6."""
from __future__ import annotations

from pathlib import Path
import sys
import numpy as np

SCRIPTS_DIR = Path('/data/g1_stairs_work/il_r2_20261215/scripts')
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))

from audit_il2_substeps import LOAD_JOINTS, LOAD_JOINT_NAMES, audit_effective_substep_window
from collect_il2_windows import CONTROL_DT, PHYSICS_DT, SUBSTEPS


def build_synthetic_trace(T: int = 30, N: int = 2, S: int = 10, delay_ticks: int = 20, as_rows: bool = False,
                          full29: bool = False, mixed_branch_layout: bool = False):
    rs_cols = 29 if (full29 or mixed_branch_layout) else 6
    dq_cols = 29 if full29 else 6
    rate = np.zeros((T, N, S, rs_cols), dtype=np.float32)
    sent = np.zeros((T, N, S, rs_cols), dtype=np.float32)
    dq = np.zeros((T, N, S, dq_cols), dtype=np.float32)
    tau = np.zeros((T, N, S, 29), dtype=np.float32)
    live = np.ones((T, N), dtype=bool)
    reset = np.zeros((T, N), dtype=bool)
    limits = np.full((29,), 139.0, dtype=np.float32)
    for idx in (4, 5, 10, 11):
        limits[idx] = 35.0

    # Inject controlled events inside env=1 effective window for start_tick=5, delay=20 => eff=[70, 270)
    # 1) Before effective window at k=60 (tick 6, s=0): decoy spike that MUST NOT be counted!
    ap_rs = 4 if rs_cols == 29 else 1  # left_ankle_pitch_joint
    kn_rs = 3 if rs_cols == 29 else 0  # left_knee_joint
    ap_dq = 4 if dq_cols == 29 else 1
    rate[60 // S, 1, 60 % S, ap_rs] = 5.0
    dq[60 // S, 1, 60 % S, ap_dq] = 99.0

    # 2) Inside effective window at k=105 (tick 10, s=5; dt_sw=275ms, dt_eff=70ms):
    #    left_ankle_pitch: rate=-0.50, sent=+0.20 (|s-r|=0.70), prev sent=0.05 -> |ds|=0.15; tau=-34.0 -> +34.5 on k=106 (flip!)
    sent[104 // S, 1, 104 % S, ap_rs] = 0.05
    rate[105 // S, 1, 105 % S, ap_rs] = -0.50
    sent[105 // S, 1, 105 % S, ap_rs] = 0.20
    dq[105 // S, 1, 105 % S, ap_dq] = -24.5
    tau[105 // S, 1, 105 % S, 4] = -34.0  # -34/35 = -0.971 >= 0.95
    tau[106 // S, 1, 106 % S, 4] = 34.5   # +34.5/35 = +0.986 >= 0.95 -> 1 adjacent flip!

    # 3) Edge test right at eff_start-1 -> eff_start (k=69 -> k=70) on left_knee (hold 0.22 after k=70):
    sent[69 // S, 1, 69 % S, kn_rs] = 0.10
    for kk in range(70, min(270, T * S)):
        sent[kk // S, 1, kk % S, kn_rs] = 0.22  # delta=0.12 right at first effective substep!

    # Put distinct sentinel values in non-load joints when rs_cols == 29 to ensure they are ignored
    if rs_cols == 29:
        non_load = [i for i in range(29) if i not in LOAD_JOINTS]
        rate[..., non_load] = 7.77
        sent[..., non_load] = -3.33

    # 4) Non-95% flip decoy at k=150..151 (30.0 -> -30.0 on 35 Nm limit => 0.857 < 0.95, must NOT count!)
    tau[150 // S, 1, 150 % S, 5] = 30.0
    tau[151 // S, 1, 151 % S, 5] = -30.0

    meta = dict(
        dt=CONTROL_DT,
        sim_dt=PHYSICS_DT,
        delay_ticks=delay_ticks,
        torque_limits=limits,
        diagnostic_joints=list(LOAD_JOINTS),
    )
    if as_rows:
        rows = {
            'step': [t for t in range(T)],
            'rate_target': [rate[t] for t in range(T)],
            'sent_target': [sent[t] for t in range(T)],
            'dq_substep': [dq[t] for t in range(T)],
            'tau': [tau[t] for t in range(T)],
            'live': [live[t] for t in range(T)],
            'reset': [reset[t] for t in range(T)],
        }
        class TraceLike:
            pass
        tr = TraceLike()
        tr.rows = rows
        tr.meta = meta
        return tr
    return dict(meta, rate_target=rate, sent_target=sent, dq_substep=dq, tau=tau, live=live, reset=reset,
                step=np.arange(T))


def expect_value_error(fn, label: str) -> None:
    try:
        fn()
    except ValueError:
        return
    raise AssertionError(f'Expected ValueError for: {label}')


def test_layouts_and_metrics() -> None:
    npz_6 = build_synthetic_trace(as_rows=False, full29=False)
    rows_6 = build_synthetic_trace(as_rows=True, full29=False)
    rows_29 = build_synthetic_trace(as_rows=True, full29=True)
    # Real collect_il2_online branch layout: rate_target(29), sent_target(29), dq_substep(6), tau(29)
    rows_branch_mixed = build_synthetic_trace(as_rows=True, mixed_branch_layout=True)

    r_npz = audit_effective_substep_window(npz_6, eid=1, start_tick=5, horizon=20)
    r_rows6 = audit_effective_substep_window(rows_6, eid=1, start_tick=5, horizon=20)
    r_rows29 = audit_effective_substep_window(rows_29, eid=1, start_tick=5, horizon=20)
    r_branch_mixed = audit_effective_substep_window(rows_branch_mixed, eid=1, start_tick=5, horizon=20)

    assert r_npz == r_rows6 == r_rows29 == r_branch_mixed, 'Layout parity failed (including 29/29/6/29)!'
    assert r_npz['effective_substep_range'] == [70, 270]
    assert r_npz['effective_substep_count'] == 200

    ap = r_npz['per_joint']['left_ankle_pitch_joint']
    assert abs(ap['max_abs_sent_minus_rate']['value_rad'] - 0.70) < 1e-5
    assert ap['max_abs_sent_minus_rate']['substep_idx'] == 105
    assert abs(ap['max_abs_sent_minus_rate']['rate_rad'] - (-0.50)) < 1e-5
    assert abs(ap['max_abs_sent_minus_rate']['sent_rad'] - 0.20) < 1e-5
    assert abs(ap['max_abs_delta_sent']['value_rad'] - 0.20) < 1e-5  # sent[106]=0.0 - sent[105]=0.20 -> 0.20
    assert abs(ap['max_abs_dq_substep']['value_rad_s'] - 24.5) < 1e-4
    assert ap['sat95_adjacent_sign_flips']['count'] == 1
    assert ap['sat95_adjacent_sign_flips']['events'][0]['substep_idx'] == 105

    kn = r_npz['per_joint']['left_knee_joint']
    assert abs(kn['max_abs_delta_sent']['value_rad'] - 0.12) < 1e-5
    assert kn['max_abs_delta_sent']['substep_idx'] == 70

    ar = r_npz['per_joint']['left_ankle_roll_joint']
    assert ar['sat95_adjacent_sign_flips']['count'] == 0


def test_rejection_cases() -> None:
    # 1. Truncated length (T=26 -> 260 substeps < eff_end=270)
    short = build_synthetic_trace(T=26)
    expect_value_error(lambda: audit_effective_substep_window(short, 1, start_tick=5, horizon=20), 'truncated duration')

    # 2. Robot died inside effective window (tick 25 dead while eff_end=270 touches tick 26)
    dead = build_synthetic_trace(T=30)
    dead['live'][25, 1] = False
    expect_value_error(lambda: audit_effective_substep_window(dead, 1, start_tick=5, horizon=20), 'dead in effective window')

    # 3. Reset during window
    rst = build_synthetic_trace(T=30)
    rst['reset'][10, 1] = True
    expect_value_error(lambda: audit_effective_substep_window(rst, 1, start_tick=5, horizon=20), 'reset in window')

    # 4. NaN inside effective window
    nan_t = build_synthetic_trace(T=30)
    nan_t['sent_target'][10, 1, 2, 1] = np.nan
    expect_value_error(lambda: audit_effective_substep_window(nan_t, 1, start_tick=5, horizon=20), 'NaN sent_target')

    # 5. Missing required field
    miss = build_synthetic_trace(T=30)
    del miss['dq_substep']
    expect_value_error(lambda: audit_effective_substep_window(miss, 1, start_tick=5, horizon=20), 'missing dq_substep')

    # 6. Missing dt / sim_dt / reset (must NOT silently default)
    for k in ('dt', 'sim_dt', 'reset'):
        m = build_synthetic_trace(T=30)
        del m[k]
        expect_value_error(lambda m=m: audit_effective_substep_window(m, 1, start_tick=5, horizon=20), f'missing {k}')

    # 7. Non-integer delay_ticks in meta or argument
    for bad_delay in (20.5, 20.0, True, '20'):
        d_meta = build_synthetic_trace(T=30)
        d_meta['delay_ticks'] = bad_delay
        expect_value_error(
            lambda d_meta=d_meta: audit_effective_substep_window(d_meta, 1, start_tick=5, horizon=20),
            f'non-integer meta delay_ticks={bad_delay!r}',
        )
        d_arg = build_synthetic_trace(T=30)
        expect_value_error(
            lambda d_arg=d_arg, bd=bad_delay: audit_effective_substep_window(d_arg, 1, start_tick=5, horizon=20, delay_ticks=bd),  # type: ignore[arg-type]
            f'non-integer arg delay_ticks={bad_delay!r}',
        )

    # 8. Invalid tau dimensions (3D or wrong joint count such as 6 or 28)
    for bad_tau in (
        np.zeros((30, 2, 29), dtype=np.float32),
        np.zeros((30, 2, 10, 6), dtype=np.float32),
        np.zeros((30, 2, 10, 28), dtype=np.float32),
    ):
        bt = build_synthetic_trace(T=30)
        bt['tau'] = bad_tau
        expect_value_error(
            lambda bt=bt: audit_effective_substep_window(bt, 1, start_tick=5, horizon=20),
            f'invalid tau shape {bad_tau.shape}',
        )

    # 9. Missing step, non-integer step, or gap/non-monotonic tick in step
    ms = build_synthetic_trace(T=30)
    del ms['step']
    expect_value_error(lambda: audit_effective_substep_window(ms, 1, start_tick=5, horizon=20), 'missing step')

    fs = build_synthetic_trace(T=30)
    fs['step'] = np.arange(30, dtype=np.float32)
    expect_value_error(lambda: audit_effective_substep_window(fs, 1, start_tick=5, horizon=20), 'float step')

    gs = build_synthetic_trace(T=30)
    step_gap = np.arange(30, dtype=np.int64)
    step_gap[12:] += 1
    gs['step'] = step_gap
    expect_value_error(lambda: audit_effective_substep_window(gs, 1, start_tick=5, horizon=20), 'step tick gap')

    ns = build_synthetic_trace(T=30)
    step_swap = np.arange(30, dtype=np.int64)
    step_swap[10], step_swap[11] = step_swap[11], step_swap[10]
    ns['step'] = step_swap
    expect_value_error(lambda: audit_effective_substep_window(ns, 1, start_tick=5, horizon=20), 'non-monotonic step')

    # 10. Illegal column widths on rate_target, sent_target, dq_substep, and leading shape mismatch
    for field in ('rate_target', 'sent_target', 'dq_substep'):
        for bad_k in (5, 7, 28, 30):
            bw = build_synthetic_trace(T=30, mixed_branch_layout=True)
            bw[field] = np.zeros((30, 2, 10, bad_k), dtype=np.float32)
            expect_value_error(
                lambda bw=bw: audit_effective_substep_window(bw, 1, start_tick=5, horizon=20),
                f'invalid width {field}[..., {bad_k}]',
            )

    lm = build_synthetic_trace(T=30, mixed_branch_layout=True)
    lm['dq_substep'] = np.zeros((29, 2, 10, 6), dtype=np.float32)
    expect_value_error(lambda: audit_effective_substep_window(lm, 1, start_tick=5, horizon=20), 'dq_substep leading T mismatch')

    bad_diag_j = build_synthetic_trace(T=30, mixed_branch_layout=True)
    bad_diag_j['diagnostic_joints'] = [0, 1, 2, 3, 4, 5]
    expect_value_error(
        lambda: audit_effective_substep_window(bad_diag_j, 1, start_tick=5, horizon=20),
        'unexpected diagnostic_joints order with 29/29/6/29 layout',
    )


def test_real_r5_down_onboard_lead15() -> None:
    p = Path('/data/g1_stairs_work/il_r2_20261215/diag/r5_down_onboard_lead15/trace.npz')
    res3 = audit_effective_substep_window(p, eid=3, start_tick=323, horizon=20)
    res6 = audit_effective_substep_window(p, eid=6, start_tick=358, horizon=20)
    ap6 = res6['per_joint']['left_ankle_pitch_joint']
    assert ap6['max_abs_sent_minus_rate']['substep_idx'] == 3775
    assert abs(ap6['max_abs_sent_minus_rate']['rate_rad'] - (-0.62939)) < 1e-4
    assert abs(ap6['max_abs_sent_minus_rate']['sent_rad'] - 0.28720) < 1e-4
    assert ap6['sat95_adjacent_sign_flips']['count'] == 1
    assert res3['overall']['max_sat95_run_substeps'] < 10
    assert res6['overall']['max_sat95_run_substeps'] < 10

    # Real-trace 6/6/6/29 -> 29/29/6/29 remapping parity check
    with np.load(p, allow_pickle=False) as z:
        remapped = {k: z[k] for k in z.files}
    T, N, S, _ = remapped['rate_target'].shape
    rate29 = np.full((T, N, S, 29), 1.234, dtype=np.float32)
    sent29 = np.full((T, N, S, 29), -1.234, dtype=np.float32)
    rate29[..., list(LOAD_JOINTS)] = remapped['rate_target']
    sent29[..., list(LOAD_JOINTS)] = remapped['sent_target']
    remapped['rate_target'] = rate29
    remapped['sent_target'] = sent29
    assert remapped['rate_target'].shape[-1] == 29
    assert remapped['sent_target'].shape[-1] == 29
    assert remapped['dq_substep'].shape[-1] == 6
    assert remapped['tau'].shape[-1] == 29
    assert audit_effective_substep_window(remapped, eid=3, start_tick=323, horizon=20) == res3
    assert audit_effective_substep_window(remapped, eid=6, start_tick=358, horizon=20) == res6


def main() -> None:
    test_layouts_and_metrics()
    test_rejection_cases()
    test_real_r5_down_onboard_lead15()
    print('TEST_AUDIT_IL2_SUBSTEPS_ALL_PASS')


if __name__ == '__main__':
    main()
