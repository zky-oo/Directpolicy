"""Pure-function 500 Hz substep execution & effort-flip audit for eval_r2 trace.rows and diag npz."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import numpy as np

from collect_il2_windows import CONTROL_DT, HORIZON, LOAD_JOINTS, PHYSICS_DT, SUBSTEPS, longest_run

LOAD_JOINT_NAMES = (
    'left_knee_joint',
    'left_ankle_pitch_joint',
    'left_ankle_roll_joint',
    'right_knee_joint',
    'right_ankle_pitch_joint',
    'right_ankle_roll_joint',
)


def _scalar_int(val: Any, name: str) -> int:
    if isinstance(val, (bool, np.bool_)):
        raise ValueError(f'Expected integer {name}, got bool: {val!r}')
    if isinstance(val, (float, np.floating, str, bytes)):
        raise ValueError(f'Expected integer {name}, got {type(val).__name__}: {val!r}')
    arr = np.asarray(val)
    if arr.size != 1:
        raise ValueError(f'Expected scalar {name}, got shape {arr.shape}')
    if not np.issubdtype(arr.dtype, np.integer):
        raise ValueError(f'Expected integer dtype for {name}, got {arr.dtype}')
    return int(arr.reshape(()).item())


def _scalar_float(val: Any, name: str) -> float:
    arr = np.asarray(val)
    if arr.size != 1:
        raise ValueError(f'Expected scalar {name}, got shape {arr.shape}')
    out = float(arr.reshape(()).item())
    if not np.isfinite(out):
        raise ValueError(f'Nonfinite {name}: {out}')
    return out


def _as_source_mapping(source: Any) -> tuple[dict[str, Any], dict[str, Any]]:
    """Normalize either eval_r2 Trace (trace.rows + trace.meta) or diag npz dict/NpzFile/Path."""
    if isinstance(source, (str, Path)):
        with np.load(source, allow_pickle=False) as z:
            data = {k: z[k] for k in z.files}
        return data, data
    if hasattr(source, 'rows') and hasattr(source, 'meta'):
        return source.rows, source.meta
    if hasattr(source, 'files') and hasattr(source, '__getitem__'):
        data = {k: source[k] for k in source.files}
        return data, data
    if isinstance(source, dict):
        if 'rows' in source and 'meta' in source:
            return source['rows'], source['meta']
        return source, source
    raise TypeError(f'Unsupported trace source type: {type(source).__name__}')


def _stack_field(rows: dict[str, Any], key: str) -> np.ndarray:
    if key not in rows:
        raise ValueError(f'Missing required trace field: {key}')
    val = rows[key]
    arr = np.stack(val) if isinstance(val, (list, tuple)) else np.asarray(val)
    if arr.size == 0:
        raise ValueError(f'Empty required trace field: {key}')
    return arr


def _extract_load6_indices(meta: dict[str, Any], n_cols: int) -> list[int]:
    if n_cols == len(LOAD_JOINTS):
        diag_j = meta.get('diagnostic_joints')
        if diag_j is not None and tuple(int(x) for x in np.asarray(diag_j).tolist()) != LOAD_JOINTS:
            raise ValueError(f'Unexpected diagnostic_joints order: {np.asarray(diag_j).tolist()}')
        return list(range(len(LOAD_JOINTS)))
    if n_cols == 29:
        return list(LOAD_JOINTS)
    raise ValueError(f'Expected 6 load joints or 29 full joints in substep array, got {n_cols}')


def extract_substep_arrays(source: Any, eid: int) -> dict[str, Any]:
    """Extract per-env 500 Hz substep arrays from either trace.rows+meta or diag trace.npz."""
    rows, meta = _as_source_mapping(source)
    if eid < 0:
        raise ValueError(f'Negative eid: {eid}')

    rate_all = _stack_field(rows, 'rate_target')
    sent_all = _stack_field(rows, 'sent_target')
    dq_all = _stack_field(rows, 'dq_substep')
    tau_all = _stack_field(rows, 'tau')
    live_all = _stack_field(rows, 'live')

    if rate_all.ndim != 4 or sent_all.ndim != 4 or dq_all.ndim != 4:
        raise ValueError(
            f'Expected 4D substep arrays, got rate={rate_all.shape}, sent={sent_all.shape}, dq={dq_all.shape}'
        )
    if rate_all.shape[:3] != sent_all.shape[:3] or dq_all.shape[:3] != rate_all.shape[:3]:
        raise ValueError(
            f'Mismatched substep leading shapes: rate={rate_all.shape}, sent={sent_all.shape}, dq={dq_all.shape}'
        )
    T, N, S = rate_all.shape[:3]
    if eid >= N:
        raise ValueError(f'Env id {eid} out of range for N={N}')
    if S != SUBSTEPS:
        raise ValueError(f'Expected {SUBSTEPS} substeps per control tick, got {S}')
    if tau_all.ndim != 4 or tau_all.shape != (T, N, S, 29):
        raise ValueError(f'Invalid tau shape {tau_all.shape}, expected {(T, N, S, 29)}')
    if live_all.shape != (T, N):
        raise ValueError(f'Invalid live shape {live_all.shape}, expected {(T, N)}')

    step_all = _stack_field(rows, 'step')
    if np.issubdtype(step_all.dtype, np.bool_) or not np.issubdtype(step_all.dtype, np.integer):
        raise ValueError(f'Expected integer step ticks, got dtype {step_all.dtype}')
    if step_all.shape != (T,):
        raise ValueError(f'Invalid step shape {step_all.shape}, expected {(T,)}')
    expected_steps = np.arange(T, dtype=step_all.dtype)
    if not np.array_equal(step_all, expected_steps):
        mismatch = np.flatnonzero(step_all != expected_steps)
        idx = int(mismatch[0])
        raise ValueError(
            f'Non-contiguous or non-monotonic step sequence at index {idx}: '
            f'got {int(step_all[idx])}, expected {idx}'
        )

    reset_all = _stack_field(rows, 'reset')
    if reset_all.shape != (T, N):
        raise ValueError(f'Invalid reset shape {reset_all.shape}, expected {(T, N)}')

    if 'torque_limits' not in meta:
        raise ValueError('Missing torque_limits metadata')
    limits_full = np.asarray(meta['torque_limits'], dtype=np.float64).squeeze()
    if limits_full.shape == (29,):
        limits_6 = limits_full[list(LOAD_JOINTS)]
    elif limits_full.shape == (len(LOAD_JOINTS),):
        limits_6 = limits_full
    else:
        raise ValueError(f'Invalid torque_limits shape: {limits_full.shape}')
    if not np.isfinite(limits_6).all() or np.any(limits_6 <= 0.0):
        raise ValueError(f'Non-positive or nonfinite torque_limits: {limits_6}')

    if 'joint_names' in meta:
        jnames_all = [str(x) for x in np.asarray(meta['joint_names']).tolist()]
        if len(jnames_all) == 29:
            actual_names = tuple(jnames_all[i] for i in LOAD_JOINTS)
            if actual_names != LOAD_JOINT_NAMES:
                raise ValueError(f'Unexpected joint_names ordering at LOAD_JOINTS: {actual_names}')

    rate_col_idx = _extract_load6_indices(meta, rate_all.shape[3])
    sent_col_idx = _extract_load6_indices(meta, sent_all.shape[3])
    dq_col_idx = _extract_load6_indices(meta, dq_all.shape[3])
    tau_col_idx = list(LOAD_JOINTS)

    if 'dt' not in meta or 'sim_dt' not in meta:
        missing = [k for k in ('dt', 'sim_dt') if k not in meta]
        raise ValueError(f'Missing required clock metadata: {missing}')
    delay_ticks = _scalar_int(meta['delay_ticks'], 'delay_ticks') if 'delay_ticks' in meta else None
    sim_dt = _scalar_float(meta['sim_dt'], 'sim_dt')
    dt = _scalar_float(meta['dt'], 'dt')
    if abs(sim_dt - PHYSICS_DT) > 1e-6 or abs(dt - CONTROL_DT) > 1e-6:
        raise ValueError(f'Expected 50 Hz / 500 Hz clocks (dt={CONTROL_DT}, sim_dt={PHYSICS_DT}), got dt={dt}, sim_dt={sim_dt}')

    return dict(
        T=T,
        substeps=S,
        delay_ticks=delay_ticks,
        sim_dt=sim_dt,
        dt=dt,
        rate=np.asarray(rate_all[:, eid][:, :, rate_col_idx], dtype=np.float64).reshape(T * S, 6),
        sent=np.asarray(sent_all[:, eid][:, :, sent_col_idx], dtype=np.float64).reshape(T * S, 6),
        dq=np.asarray(dq_all[:, eid][:, :, dq_col_idx], dtype=np.float64).reshape(T * S, 6),
        tau=np.asarray(tau_all[:, eid][:, :, tau_col_idx], dtype=np.float64).reshape(T * S, 6),
        live=np.asarray(live_all[:, eid], dtype=bool),
        reset=np.asarray(reset_all[:, eid], dtype=bool),
        torque_limits_6=limits_6,
        joint_names_6=LOAD_JOINT_NAMES,
    )


def audit_effective_substep_window(
    source: Any,
    eid: int,
    start_tick: int,
    horizon: int = HORIZON,
    delay_ticks: int | None = None,
) -> dict[str, Any]:
    """Audit the queue-delayed 20-tick (200 x 2 ms substeps) 6-joint execution metrics.

    Pure reporting function for direct reuse by offline diagnostics or the next collector.
    Raises ValueError if required fields are missing, nonfinite, truncated, dead, or reset.
    """
    arrs = extract_substep_arrays(source, eid)
    if delay_ticks is None:
        eff_delay = arrs['delay_ticks']
    else:
        eff_delay = _scalar_int(delay_ticks, 'delay_ticks')
    start_tick = _scalar_int(start_tick, 'start_tick')
    horizon = _scalar_int(horizon, 'horizon')
    if eff_delay is None or eff_delay < 0:
        raise ValueError(f'Valid non-negative delay_ticks required, got {eff_delay}')
    if start_tick < 0 or horizon < 1:
        raise ValueError(f'Invalid start_tick={start_tick} or horizon={horizon}')

    substeps = arrs['substeps']
    sim_dt = arrs['sim_dt']
    eff_start = int(start_tick) * substeps + eff_delay
    eff_end = eff_start + int(horizon) * substeps
    total_substeps = arrs['rate'].shape[0]
    if eff_end > total_substeps:
        raise ValueError(
            f'Incomplete delayed recovery window: need substeps [{eff_start}, {eff_end}), total={total_substeps}'
        )

    tick_lo = eff_start // substeps
    tick_hi = (eff_end - 1) // substeps
    if not arrs['live'][start_tick : tick_hi + 1].all():
        dead = np.flatnonzero(~arrs['live'][start_tick : tick_hi + 1]) + start_tick
        raise ValueError(f'Environment {eid} not live through effective delayed window (dead ticks: {dead.tolist()[:5]})')
    if arrs['reset'][start_tick : tick_hi + 1].any():
        rst = np.flatnonzero(arrs['reset'][start_tick : tick_hi + 1]) + start_tick
        raise ValueError(f'Environment {eid} reset during effective delayed window (reset ticks: {rst.tolist()[:5]})')

    rate_w = arrs['rate'][eff_start:eff_end]
    sent_w = arrs['sent'][eff_start:eff_end]
    dq_w = arrs['dq'][eff_start:eff_end]
    tau_w = arrs['tau'][eff_start:eff_end]
    prev_sent_needed = arrs['sent'][eff_start - 1 : eff_end] if eff_start > 0 else arrs['sent'][eff_start:eff_end]

    for name, block in (('rate_target', rate_w), ('sent_target', sent_w), ('dq_substep', dq_w), ('tau', tau_w), ('prev_sent', prev_sent_needed)):
        if not np.isfinite(block).all():
            raise ValueError(f'Nonfinite values in {name} within effective window [{eff_start}, {eff_end})')

    limits = arrs['torque_limits_6']
    tau_ratio = tau_w / limits[None, :]
    sw_substep = int(start_tick) * substeps

    def _time_info(k_abs: int) -> dict[str, Any]:
        return dict(
            substep_idx=int(k_abs),
            tick=int(k_abs // substeps),
            substep_in_tick=int(k_abs % substeps),
            time_s=round(float(k_abs * sim_dt), 4),
            time_since_switch_s=round(float((k_abs - sw_substep) * sim_dt), 4),
            time_since_effective_s=round(float((k_abs - eff_start) * sim_dt), 4),
        )

    per_joint: dict[str, Any] = {}
    for ji, jname in enumerate(arrs['joint_names_6']):
        sr_abs = np.abs(sent_w[:, ji] - rate_w[:, ji])
        sr_loc = int(np.argmax(sr_abs))
        k_sr = eff_start + sr_loc

        if eff_start > 0:
            ds_raw = np.diff(prev_sent_needed[:, ji])
            ds_abs = np.abs(ds_raw)
            ds_loc = int(np.argmax(ds_abs))
            k_ds = eff_start + ds_loc
            prev_s = float(prev_sent_needed[ds_loc, ji])
            curr_s = float(prev_sent_needed[ds_loc + 1, ji])
        else:
            ds_raw = np.diff(sent_w[:, ji])
            ds_abs = np.abs(ds_raw)
            ds_loc = int(np.argmax(ds_abs))
            k_ds = eff_start + ds_loc + 1
            prev_s = float(sent_w[ds_loc, ji])
            curr_s = float(sent_w[ds_loc + 1, ji])

        dq_abs = np.abs(dq_w[:, ji])
        dq_loc = int(np.argmax(dq_abs))
        k_dq = eff_start + dq_loc

        tr_j = tau_ratio[:, ji]
        sat95_mask = np.abs(tr_j) >= 0.95
        flip_idx = np.flatnonzero(sat95_mask[:-1] & sat95_mask[1:] & (tr_j[:-1] * tr_j[1:] < 0.0))
        max_abs_run = int(longest_run(sat95_mask[:, None])[0])

        tau_loc = int(np.argmax(np.abs(tr_j)))
        k_tau = eff_start + tau_loc

        flip_events = []
        for fi in flip_idx.tolist():
            k_f = eff_start + fi
            ev = _time_info(k_f)
            ev.update(
                next_substep_idx=int(k_f + 1),
                tau_nm_pair=[round(float(tau_w[fi, ji]), 4), round(float(tau_w[fi + 1, ji]), 4)],
                tau_ratio_pair=[round(float(tr_j[fi]), 5), round(float(tr_j[fi + 1]), 5)],
                rate_rad_pair=[round(float(rate_w[fi, ji]), 5), round(float(rate_w[fi + 1, ji]), 5)],
                sent_rad_pair=[round(float(sent_w[fi, ji]), 5), round(float(sent_w[fi + 1, ji]), 5)],
                dq_rad_s_pair=[round(float(dq_w[fi, ji]), 5), round(float(dq_w[fi + 1, ji]), 5)],
            )
            flip_events.append(ev)

        per_joint[jname] = {
            'torque_limit_nm': float(limits[ji]),
            'max_abs_sent_minus_rate': {
                'value_rad': round(float(sr_abs[sr_loc]), 5),
                **_time_info(k_sr),
                'rate_rad': round(float(rate_w[sr_loc, ji]), 5),
                'sent_rad': round(float(sent_w[sr_loc, ji]), 5),
            },
            'max_abs_delta_sent': {
                'value_rad': round(float(ds_abs[ds_loc]), 5),
                **_time_info(k_ds),
                'prev_sent_rad': round(prev_s, 5),
                'curr_sent_rad': round(curr_s, 5),
            },
            'max_abs_dq_substep': {
                'value_rad_s': round(float(dq_abs[dq_loc]), 5),
                **_time_info(k_dq),
                'dq_rad_s': round(float(dq_w[dq_loc, ji]), 5),
            },
            'max_abs_tau_ratio': {
                'value': round(float(np.abs(tr_j[tau_loc])), 5),
                **_time_info(k_tau),
                'tau_nm': round(float(tau_w[tau_loc, ji]), 4),
            },
            'sat95_max_run_substeps': max_abs_run,
            'sat95_adjacent_sign_flips': {
                'count': len(flip_events),
                'events': flip_events,
            },
        }

    overall = {
        'max_abs_sent_minus_rate_rad': max(v['max_abs_sent_minus_rate']['value_rad'] for v in per_joint.values()),
        'max_abs_delta_sent_rad': max(v['max_abs_delta_sent']['value_rad'] for v in per_joint.values()),
        'max_abs_dq_substep_rad_s': max(v['max_abs_dq_substep']['value_rad_s'] for v in per_joint.values()),
        'total_sat95_adjacent_sign_flips': sum(v['sat95_adjacent_sign_flips']['count'] for v in per_joint.values()),
        'max_sat95_run_substeps': max(v['sat95_max_run_substeps'] for v in per_joint.values()),
    }

    return {
        'env': int(eid),
        'start_tick': int(start_tick),
        'horizon_ticks': int(horizon),
        'delay_ticks': int(eff_delay),
        'effective_substep_range': [int(eff_start), int(eff_end)],
        'effective_substep_count': int(eff_end - eff_start),
        'per_joint': per_joint,
        'overall': overall,
    }


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--npz', type=Path, required=True)
    ap.add_argument('--envs', type=int, nargs='*')
    ap.add_argument('--horizon', type=int, default=HORIZON)
    args = ap.parse_args()

    with np.load(args.npz, allow_pickle=False) as z:
        data = {k: z[k] for k in z.files}
    sw = np.asarray(data['start_switch'], dtype=int)
    T = int(len(data['step']))
    eids = args.envs if args.envs else [int(i) for i in range(len(sw)) if 0 <= sw[i] < T]
    out = {
        'npz': str(args.npz),
        'delay_ticks': _scalar_int(data['delay_ticks'], 'delay_ticks'),
        'envs': {str(eid): audit_effective_substep_window(data, eid, int(sw[eid]), horizon=args.horizon) for eid in eids},
    }
    print(json.dumps(out, indent=2))


if __name__ == '__main__':
    main()
