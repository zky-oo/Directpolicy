"""Deterministic pre-frozen selection and pre-touchdown switch timing rules for R3 dev paired experiments."""
from __future__ import annotations

from pathlib import Path
import sys
from typing import Any

import numpy as np

R2_SCRIPTS = Path('/data/g1_stairs_work/il_r2_20261215/scripts')
if str(R2_SCRIPTS) not in sys.path:
    sys.path.insert(0, str(R2_SCRIPTS))

from audit_il2_substeps import (
    _as_source_mapping,
    _extract_load6_indices,
    _scalar_float,
    _scalar_int,
    _stack_field,
    audit_effective_substep_window,
)
from collect_il2_windows import CONTROL_DT, HORIZON, LOAD_JOINTS, PHYSICS_DT, SUBSTEPS, longest_run

DEV_SEED_TERRAIN = {
    61215101: 'stairs_down',
    61215102: 'stairs_down',
    61215103: 'stairs_up',
}

MIN_RISK_TICK = 83
MIN_VALID_SWITCH_TICK = 43
PREHISTORY_TICKS = 10
TOUCHDOWN_DELAY_TICKS = 4  # 4 control ticks (~80ms total -> 40ms FIFO + margin so action arrives t_td-2..t_td)
EARLY_MIN_LEAD = 40
EARLY_MAX_LEAD = 55
FALLBACK_LEAD = 48
LEAD_COMPARE = 15
RISK_TAIL_TICKS = 22
FORCE_SUPPORT_THRESHOLD_N = 10.0


def compute_support_states(foot_force4: np.ndarray, foot_contact_count: np.ndarray | None = None) -> tuple[np.ndarray, np.ndarray | None]:
    """Compute per-foot boolean support state via `foot_force4.reshape(..., 2, 2).max(-1) > 10N` plus optional contact_count > 0 comparison."""
    ff = np.asarray(foot_force4, dtype=np.float32)
    if ff.ndim < 2 or ff.shape[-1] != 4:
        raise ValueError(f'Expected foot_force4 shape (..., 4), got {ff.shape}')
    force_sup = ff.reshape(*ff.shape[:-1], 2, 2).max(axis=-1) > FORCE_SUPPORT_THRESHOLD_N
    contact_sup = None
    if foot_contact_count is not None:
        cc = np.asarray(foot_contact_count, dtype=np.int32)
        if cc.shape != force_sup.shape:
            raise ValueError(f'foot_contact_count shape {cc.shape} != expected {force_sup.shape}')
        contact_sup = cc > 0
    return force_sup, contact_sup


def is_valid_switch_tick(
    s: int,
    live_e: np.ndarray,
    alpha: np.ndarray,
    vx_e: np.ndarray,
    online_ticks: set[int],
) -> tuple[bool, str | None]:
    """Verify candidate switch `s` and its preceding 10 ticks all satisfy live, alpha>=1, vx>=0.20, and online execution."""
    T = len(live_e)
    if s < PREHISTORY_TICKS or s >= T:
        return False, f'tick_out_of_range({s})'
    for t in range(s - PREHISTORY_TICKS, s + 1):
        if not bool(live_e[t]):
            return False, f'not_live_at({t})'
        if float(alpha[t]) < 1.0:
            return False, f'alpha_lt_1_at({t}:{float(alpha[t]):.3f})'
        if float(vx_e[t]) < 0.20:
            return False, f'vx_lt_0.2_at({t}:{float(vx_e[t]):.3f})'
        if int(t) not in online_ticks:
            return False, f'offline_at({t})'
    return True, None


def select_early_tick_in_window(
    risk: int,
    live_length: int,
    force_support_e: np.ndarray,
    contact_support_e: np.ndarray | None,
    valid_fn: Any,
) -> tuple[int | None, dict[str, Any]]:
    """Pre-frozen backward scan in W=[max(43, risk-55), risk-40] using t=s+4 foot force touchdown/change then -48 fallback."""
    if risk < MIN_RISK_TICK:
        return None, {'excluded_reason': f'risk_lt_{MIN_RISK_TICK}', 'risk_tick': int(risk)}

    w_lo = max(MIN_VALID_SWITCH_TICK, int(risk) - EARLY_MAX_LEAD)
    w_hi = int(risk) - EARLY_MIN_LEAD
    if w_hi < w_lo:
        return None, {'excluded_reason': f'empty_window[{w_lo},{w_hi}]', 'risk_tick': int(risk)}

    valid_ticks = [s for s in range(w_lo, w_hi + 1) if valid_fn(s)[0]]
    if not valid_ticks:
        first_fail = valid_fn(w_hi)[1]
        return None, {
            'excluded_reason': 'no_valid_early_tick_in_W',
            'window': [w_lo, w_hi],
            'sample_invalid_reason': first_fail,
        }

    # Priority 1: backward scan s in [w_lo, w_hi] for t = s + 4 touchdown:
    # same foot has support[t-2]==False, support[t-1]==False, support[t]==True, support[t+1]==True
    for s in range(w_hi, w_lo - 1, -1):
        if not valid_fn(s)[0]:
            continue
        t = s + TOUCHDOWN_DELAY_TICKS
        if t - 2 < 0 or t + 1 >= live_length:
            continue
        td_feet = []
        for f in (0, 1):
            if (
                (not bool(force_support_e[t - 2, f]))
                and (not bool(force_support_e[t - 1, f]))
                and bool(force_support_e[t, f])
                and bool(force_support_e[t + 1, f])
            ):
                td_feet.append('left' if f == 0 else 'right')
        if td_feet:
            return int(s), {
                'rule': 'touchdown_pre_4',
                'window': [w_lo, w_hi],
                'event_tick_t': int(t),
                'touchdown_feet': td_feet,
                'force_support_t_minus2_to_plus1': force_support_e[t - 2 : t + 2].tolist(),
                'contact_support_t_minus2_to_plus1': (
                    contact_support_e[t - 2 : t + 2].tolist() if contact_support_e is not None else None
                ),
            }

    # Priority 2: backward scan s in [w_lo, w_hi] for last t = s + 4 support boolean vector change
    for s in range(w_hi, w_lo - 1, -1):
        if not valid_fn(s)[0]:
            continue
        t = s + TOUCHDOWN_DELAY_TICKS
        if t - 1 < 0 or t >= live_length:
            continue
        if not np.array_equal(force_support_e[t], force_support_e[t - 1]):
            return int(s), {
                'rule': 'support_change_pre_4',
                'window': [w_lo, w_hi],
                'event_tick_t': int(t),
                'force_support_t_minus1_to_t': force_support_e[t - 1 : t + 1].tolist(),
                'contact_support_t_minus1_to_t': (
                    contact_support_e[t - 1 : t + 1].tolist() if contact_support_e is not None else None
                ),
            }

    # Priority 3: deterministic fallback to risk - 48 clamped in W (nearest valid, tie toward later tick)
    target_fb = min(max(int(risk) - FALLBACK_LEAD, w_lo), w_hi)
    s_fb = min(valid_ticks, key=lambda x: (abs(x - target_fb), -x))
    t_fb = s_fb + TOUCHDOWN_DELAY_TICKS
    return int(s_fb), {
        'rule': 'fallback_minus_48',
        'window': [w_lo, w_hi],
        'target_fallback': int(target_fb),
        'selected_tick': int(s_fb),
        'force_support_t': force_support_e[t_fb].tolist() if 0 <= t_fb < live_length else None,
        'contact_support_t': (
            contact_support_e[t_fb].tolist() if (contact_support_e is not None and 0 <= t_fb < live_length) else None
        ),
    }


def diagnostic_failure_anchor_r3(gravity: np.ndarray, root_vz: np.ndarray, knee: np.ndarray) -> tuple[int, list[str]]:
    """Same anchor logic as collect_il2_online.diagnostic_failure_anchor (explicitly flags no-anchor fallback)."""
    if len(gravity) == 0:
        raise ValueError('Episode has no live control ticks')
    roll = np.degrees(np.arctan2(-gravity[:, 1], -gravity[:, 2]))
    tilt = np.degrees(np.arccos(np.clip(-gravity[:, 2], -1.0, 1.0)))
    extension = np.zeros(len(knee), dtype=bool)
    extension[4:] = (knee[:-4] - knee[4:] >= 1.20).any(axis=1)
    begin = max(30, len(gravity) - 60)
    hits = {}
    for name, mask, minimum in (
        ('roll', np.abs(roll) >= 15.0, 3),
        ('tilt', tilt >= 22.0, 3),
        ('fall', root_vz <= -0.90, 2),
        ('extend', extension, 1),
    ):
        if len(mask) - begin < minimum:
            continue
        windows = np.lib.stride_tricks.sliding_window_view(mask[begin:], minimum)
        locations = np.flatnonzero(windows.all(axis=1))
        if not len(locations):
            continue
        tick = int(locations[0] + begin)
        while tick > 0 and mask[tick - 1]:
            tick -= 1
        hits[name] = tick
    if not hits:
        return len(gravity) - 1, ['last_live_tick_without_diagnostic_event']
    anchor = min(hits.values())
    return anchor, [name for name, tick in hits.items() if tick == anchor]


def compute_risk_tick_r3(trace_rows: dict[str, Any], delay_ticks: int, eid: int, row: dict[str, Any]) -> tuple[int | None, list[str], str, int]:
    """Identify risk anchor and live episode length on baseline rollout."""
    live = np.stack(trace_rows['live'])[:, eid].astype(bool)
    length = int(live.sum())
    if length <= 0 or not live[:length].all() or live[length:].any():
        raise ValueError(f'Non-contiguous baseline episode: eid={eid}, length={length}')
    gravity = np.stack(trace_rows['gravity'])[:, eid]
    root_vz = np.stack(trace_rows['root'])[:, eid, 9]
    knee = np.stack(trace_rows['target'])[:, eid, [3, 9]]
    if not (row['passed'] and row['survived']):
        tick, reasons = diagnostic_failure_anchor_r3(gravity[:length], root_vz[:length], knee[:length])
        return int(tick), reasons, 'failure_recovery', length

    ready = np.asarray(trace_rows['student_alpha'], dtype=np.float64) >= 1.0
    command = np.stack(trace_rows['student_command'])[:, eid, 0]
    height = np.stack(trace_rows['base_h'])[:, eid]
    extension = np.zeros_like(ready)
    extension[4:] = (knee[:-4] - knee[4:] >= 1.20).any(axis=1)
    risks = dict(
        drop=root_vz <= -0.90,
        low_base=height < 0.54,
        tilt=-gravity[:, 2] < np.cos(np.radians(18.0)),
        four_tick_knee_extension=extension,
    )
    eligible = ready & (command >= 0.20) & live
    ticks = np.arange(len(live))
    tail_ticks = (int(delay_ticks) + SUBSTEPS - 1) // SUBSTEPS
    # Keep consistent with baseline risk_tick (>=55 and room for lead15/lead5 tail)
    eligible &= (ticks >= 55) & (ticks - 5 + HORIZON + tail_ticks <= len(live))
    candidates = np.flatnonzero(eligible & np.logical_or.reduce(list(risks.values())))
    if not len(candidates):
        return None, [], 'maintenance', length
    tick = int(candidates[0])
    return tick, [name for name, flagged in risks.items() if flagged[tick]], 'maintenance', length


def select_paired_switches(
    trace_rows: dict[str, Any],
    trace_meta: dict[str, Any],
    result_rows: list[dict[str, Any]],
    online_ticks: set[int],
    prefix_fn: Any | None = None,
) -> dict[str, Any]:
    """Run the pre-frozen R3 env & timing selection across all envs, returning paired lead15/early switch maps."""
    delay_ticks = _scalar_int(trace_meta['delay_ticks'], 'delay_ticks')
    alpha = np.asarray(trace_rows['student_alpha'], dtype=np.float64)
    live_all = np.stack(trace_rows['live']).astype(bool)
    cmd_all = np.stack(trace_rows['student_command'])
    ff_all = np.stack(trace_rows['foot_force4'])
    cc_all = np.stack(trace_rows['foot_contact_count']) if 'foot_contact_count' in trace_rows else None

    all_envs: dict[str, Any] = {}
    paired_envs: list[int] = []
    switches_lead15: dict[str, int] = {}
    switches_early: dict[str, int] = {}

    for row in sorted(result_rows, key=lambda r: int(r['env'])):
        eid = int(row['env'])
        risk, reasons, category, live_len = compute_risk_tick_r3(trace_rows, delay_ticks, eid, row)
        live_e = live_all[:, eid]
        vx_e = cmd_all[:, eid, 0]
        force_sup, contact_sup = compute_support_states(
            ff_all[:live_len, eid],
            cc_all[:live_len, eid] if cc_all is not None else None,
        )

        entry: dict[str, Any] = {
            'env': eid,
            'baseline_row': dict(row),
            'live_ticks': live_len,
            'sample_category': category,
            'risk_tick': risk,
            'reasons': reasons,
            'included': False,
            'exclusion_reason': None,
            'start_lead15': None,
            'start_early': None,
            'early_selection': None,
            'prefixes': {},
        }

        if risk is None:
            entry['exclusion_reason'] = 'no_risk_event'
            all_envs[str(eid)] = entry
            continue
        if category == 'failure_recovery' and 'last_live_tick_without_diagnostic_event' in reasons:
            entry['exclusion_reason'] = 'failure_without_diagnostic_anchor'
            all_envs[str(eid)] = entry
            continue
        if risk < MIN_RISK_TICK:
            entry['exclusion_reason'] = f'risk_lt_{MIN_RISK_TICK}'
            all_envs[str(eid)] = entry
            continue

        def _valid(s: int) -> tuple[bool, str | None]:
            return is_valid_switch_tick(s, live_e, alpha, vx_e, online_ticks)

        s15 = int(risk) - LEAD_COMPARE
        ok15, reason15 = _valid(s15)
        if not ok15:
            entry['exclusion_reason'] = f'lead15_invalid:{reason15}'
            entry['start_lead15'] = s15
            all_envs[str(eid)] = entry
            continue

        s_early, early_info = select_early_tick_in_window(risk, live_len, force_sup, contact_sup, _valid)
        if s_early is None:
            entry['exclusion_reason'] = f"early_invalid:{early_info.get('excluded_reason')}"
            entry['start_lead15'] = s15
            entry['early_selection'] = early_info
            all_envs[str(eid)] = entry
            continue

        entry['included'] = True
        entry['start_lead15'] = int(s15)
        entry['start_early'] = int(s_early)
        entry['early_selection'] = early_info
        if prefix_fn is not None:
            entry['prefixes'] = {
                str(s15): prefix_fn(eid, s15),
                str(s_early): prefix_fn(eid, s_early),
            }
        all_envs[str(eid)] = entry
        paired_envs.append(eid)
        switches_lead15[str(eid)] = int(s15)
        switches_early[str(eid)] = int(s_early)

    return {
        'rule_constants': {
            'min_risk_tick': MIN_RISK_TICK,
            'min_valid_switch_tick': MIN_VALID_SWITCH_TICK,
            'prehistory_ticks': PREHISTORY_TICKS,
            'touchdown_delay_ticks': TOUCHDOWN_DELAY_TICKS,
            'early_lead_window': [EARLY_MIN_LEAD, EARLY_MAX_LEAD],
            'fallback_lead': FALLBACK_LEAD,
            'lead_compare': LEAD_COMPARE,
            'risk_tail_ticks': RISK_TAIL_TICKS,
            'force_support_threshold_n': FORCE_SUPPORT_THRESHOLD_N,
        },
        'paired_envs': paired_envs,
        'switches_lead15': switches_lead15,
        'switches_early': switches_early,
        'all_envs': all_envs,
    }


def audit_effective_substep_span(
    source: Any,
    eid: int,
    sw_tick: int,
    physical_end_tick_exclusive: int,
    horizon_label: str = 'span',
) -> dict[str, Any]:
    """Audit 500 Hz substep metrics over `[sw_tick*10 + delay, min(live_end, physical_end_tick_exclusive*10))`.

    `physical_end_tick_exclusive` is the target physical timeline end (e.g., `risk_tick + 22`),
    so `horizon` accounts for `delay_ticks` once without overshooting by `+delay`.
    """
    rows, meta = _as_source_mapping(source)
    delay_ticks = _scalar_int(meta['delay_ticks'], 'delay_ticks')
    live_all = _stack_field(rows, 'live')
    live_e = np.asarray(live_all[:, eid], dtype=bool)
    live_len = int(np.flatnonzero(~live_e)[0]) if (~live_e).any() else int(len(live_e))
    reset_e = np.asarray(_stack_field(rows, 'reset')[:, eid], dtype=bool)
    if reset_e[:live_len].any():
        first_rst = int(np.flatnonzero(reset_e[:live_len])[0])
        live_len = min(live_len, first_rst)

    sw_tick = int(sw_tick)
    eff_start = sw_tick * SUBSTEPS + delay_ticks
    target_physical_substep = int(physical_end_tick_exclusive) * SUBSTEPS
    capped_end_substep = min(live_len * SUBSTEPS, target_physical_substep)
    eff_horizon = (capped_end_substep - eff_start) // SUBSTEPS
    req_horizon = (target_physical_substep - eff_start) // SUBSTEPS
    if eff_horizon < 1:
        raise ValueError(
            f'Insufficient live duration for {horizon_label}: sw_tick={sw_tick}, '
            f'physical_end={physical_end_tick_exclusive}, live_len={live_len}, delay={delay_ticks}'
        )
    out = audit_effective_substep_window(source, eid=eid, start_tick=sw_tick, horizon=eff_horizon, delay_ticks=delay_ticks)
    out['span_label'] = horizon_label
    out['requested_physical_end_tick_exclusive'] = int(physical_end_tick_exclusive)
    out['actual_live_ticks'] = int(live_len)
    out['truncated_before_requested_end'] = bool(eff_horizon < req_horizon)
    return out
