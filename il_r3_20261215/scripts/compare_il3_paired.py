"""Offline R3 paired comparison & on-demand micro-slice extractor reading trace.npz + il3 audits."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys
from typing import Any

import numpy as np

R3_SCRIPTS = Path(__file__).resolve().parent
R2_SCRIPTS = Path('/data/g1_stairs_work/il_r2_20261215/scripts')
for _p in (R2_SCRIPTS, R3_SCRIPTS):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

from audit_il2_substeps import audit_effective_substep_window
from collect_il2_audited import extract_trajectory_envelope
from collect_il2_windows import HORIZON, LOAD_JOINTS
from r3_timing import DEV_SEED_TERRAIN, RISK_TAIL_TICKS, audit_effective_substep_span


def _extract_case_slice(trace_path: Path, eid: int, start_tick: int, risk_tick: int) -> dict[str, Any]:
    with np.load(trace_path, allow_pickle=False) as z:
        live = z['live'][:, eid].astype(bool)
        live_len = int(np.flatnonzero(~live)[0]) if (~live).any() else int(len(live))
        end_tick = min(live_len, int(risk_tick) + RISK_TAIL_TICKS)
        if end_tick <= start_tick:
            return {'env': eid, 'start_tick': start_tick, 'end_tick_exclusive': end_tick, 'empty': True}
        sl = slice(start_tick, end_tick)
        rate = z['rate_target'][sl, eid]
        sent = z['sent_target'][sl, eid]
        dq_sub = z['dq_substep'][sl, eid]
        tau_sub = z['tau'][sl, eid]
        # Project to 6 load joints cleanly regardless of 6 vs 29 storage
        rate6 = rate[..., list(LOAD_JOINTS)] if rate.shape[-1] == 29 else rate
        sent6 = sent[..., list(LOAD_JOINTS)] if sent.shape[-1] == 29 else sent
        tau6 = tau_sub[..., list(LOAD_JOINTS)]
        return {
            'env': int(eid),
            'start_tick': int(start_tick),
            'end_tick_exclusive': int(end_tick),
            'live_ticks_total': int(live_len),
            'step': z['step'][sl].tolist(),
            'live': z['live'][sl, eid].astype(bool).tolist(),
            'reset': z['reset'][sl, eid].astype(bool).tolist(),
            'root': np.asarray(z['root'][sl, eid], dtype=np.float32).tolist(),
            'post_root': np.asarray(z['post_root'][sl, eid], dtype=np.float32).tolist(),
            'foot_force4': np.asarray(z['foot_force4'][sl, eid], dtype=np.float32).tolist(),
            'foot_contact_count': np.asarray(z['foot_contact_count'][sl, eid], dtype=np.int32).tolist(),
            'target_29': np.asarray(z['target'][sl, eid], dtype=np.float32).tolist(),
            'enqueued_29': np.asarray(z['enqueued'][sl, eid], dtype=np.float32).tolist(),
            'delayed_clamped_29': np.asarray(z['delayed_clamped'][sl, eid], dtype=np.float32).tolist(),
            'rate6': np.asarray(rate6, dtype=np.float32).tolist(),
            'sent6': np.asarray(sent6, dtype=np.float32).tolist(),
            'dq6': np.asarray(dq_sub, dtype=np.float32).tolist(),
            'tau6': np.asarray(tau6, dtype=np.float32).tolist(),
        }


def _safe_span(trace_path: Path, eid: int, start_tick: int, physical_end: int, label: str) -> dict[str, Any]:
    try:
        res = audit_effective_substep_span(
            trace_path,
            eid=eid,
            sw_tick=start_tick,
            physical_end_tick_exclusive=physical_end,
            horizon_label=label,
        )
        return {'ok': True, 'error': None, 'overall': res['overall'], 'range': res['effective_substep_range'], 'truncated': res['truncated_before_requested_end']}
    except Exception as exc:
        return {'ok': False, 'error': f'{type(exc).__name__}: {exc}', 'overall': None}


def _safe_w20(trace_path: Path, eid: int, start_tick: int) -> dict[str, Any]:
    try:
        res = audit_effective_substep_window(trace_path, eid=eid, start_tick=start_tick, horizon=HORIZON)
        return {'ok': True, 'error': None, 'overall': res['overall'], 'range': res['effective_substep_range']}
    except Exception as exc:
        return {'ok': False, 'error': f'{type(exc).__name__}: {exc}', 'overall': None}


def summarize_seed_pair(seed_dir: Path) -> dict[str, Any]:
    diag_dir = seed_dir / 'diagnose'
    diag = json.loads((diag_dir / 'il3_diagnose.json').read_text())
    plan = json.loads((diag_dir / 'r3_paired_plan.json').read_text())
    diag_trace = diag_dir / 'trace.npz'

    paired_envs = [int(e) for e in plan['paired_envs']]
    lead_dir = seed_dir / 'lead15'
    early_dir = seed_dir / 'early'

    lead_audit = json.loads((lead_dir / 'il3_branch_audit.json').read_text()) if (lead_dir / 'il3_branch_audit.json').is_file() else None
    early_audit = json.loads((early_dir / 'il3_branch_audit.json').read_text()) if (early_dir / 'il3_branch_audit.json').is_file() else None
    lead_trace = lead_dir / 'trace.npz'
    early_trace = early_dir / 'trace.npz'

    # Check shared env set consistency
    if lead_audit is not None and early_audit is not None:
        lead_keys = sorted(int(k) for k in lead_audit['branches'])
        early_keys = sorted(int(k) for k in early_audit['branches'])
        if lead_keys != paired_envs or early_keys != paired_envs:
            raise AssertionError(f'Mismatched paired envs across arms: plan={paired_envs}, lead15={lead_keys}, early={early_keys}')

    env_comparisons: list[dict[str, Any]] = []
    counts = {
        'paired_total': len(paired_envs),
        'failure_baseline_count': 0,
        'maintenance_baseline_count': 0,
        'lead15_rescued_raw': 0,
        'early_rescued_raw': 0,
        'lead15_rescued_prefix_matched': 0,
        'early_rescued_prefix_matched': 0,
        'lead15_degraded_raw': 0,
        'early_degraded_raw': 0,
        'lead15_degraded_prefix_matched': 0,
        'early_degraded_prefix_matched': 0,
        'lead15_prefix_matched': 0,
        'early_prefix_matched': 0,
        'both_arms_prefix_matched': 0,
        'lead15_prehistory_ok': 0,
        'early_prehistory_ok': 0,
        'lead15_diagnostic_accepted': 0,
        'early_diagnostic_accepted': 0,
        'both_arms_diagnostic_accepted': 0,
        'lead15_queue_29d_ok': 0,
        'early_queue_29d_ok': 0,
    }

    with np.load(diag_trace, allow_pickle=False) as dz:
        diag_root = dz['root']
        diag_post_root = dz['post_root']
        diag_origins = dz['origins']
        diag_live = dz['live'].astype(bool)

    for eid in paired_envs:
        pinfo = plan['all_envs'][str(eid)]
        brow = pinfo['baseline_row']
        cat = pinfo['sample_category']
        risk = int(pinfo['risk_tick'])
        s15 = int(pinfo['start_lead15'])
        s_early = int(pinfo['start_early'])
        base_ok = bool(brow['passed'] and brow['survived'])
        base_env = extract_trajectory_envelope(diag_trace, eid)
        live_len_base = int(base_env['live_tick_count'])
        prog_series = (diag_post_root[:live_len_base, eid, 0] - diag_origins[eid, 0]).astype(np.float64)
        exit_hits = np.flatnonzero(prog_series >= 4.0)
        first_exit_4m = int(exit_hits[0]) if len(exit_hits) > 0 else None
        prog_at_risk = round(float(diag_root[risk, eid, 0] - diag_origins[eid, 0]), 4)
        prog_at_s15 = round(float(diag_root[s15, eid, 0] - diag_origins[eid, 0]), 4)
        prog_at_early = round(float(diag_root[s_early, eid, 0] - diag_origins[eid, 0]), 4)
        spatial_regime = (
            'post_exit_instability'
            if (first_exit_4m is not None and risk > first_exit_4m)
            else 'in_tile_instability'
        )

        if cat == 'failure_recovery':
            counts['failure_baseline_count'] += 1
        else:
            counts['maintenance_baseline_count'] += 1

        def _arm_summary(arm_audit: dict[str, Any] | None, arm_trace: Path, sw: int) -> dict[str, Any] | None:
            if arm_audit is None:
                return None
            b = arm_audit['branches'][str(eid)]
            arow = b['branch_row']
            arm_ok = bool(arow['passed'] and arow['survived'])
            pfx_ok = bool(b['prefix_matched'])
            pre_ok = bool(b['prehistory_check'].get('ok', False))
            q_ok = bool(b['queue_29d_audit']['queue_audit_ok'])
            rescued_raw = (not base_ok) and arm_ok
            degraded_raw = base_ok and (not arm_ok)
            return {
                'start_tick': sw,
                'passed': bool(arow['passed']),
                'survived': bool(arow['survived']),
                'dx_m': arow['dx_m'],
                'min_h': arow['min_h'],
                'excess_deg': arow['excess_deg'],
                'knee_max_dq': arow['knee_max_dq'],
                'live_tick_count': b['live_tick_count'],
                'final_progress_from_origin_m': b['final_progress_from_origin_m'],
                'max_lateral_from_initial_m': b['max_lateral_from_initial_m'],
                'prefix_matched': pfx_ok,
                'prehistory_ok': pre_ok,
                'prehistory_max_diff_rad': b['prehistory_check'].get('max_abs_diff_rad'),
                'queue_29d_ok': q_ok,
                'queue_errors': b['queue_29d_audit']['queue_errors'],
                'diagnostic_accepted': bool(b['diagnostic_accepted']),
                'rejection_reasons': b['rejection_reasons'],
                'substep_window20': _safe_w20(arm_trace, eid, sw) if arm_trace.is_file() else None,
                'substep_to_risk_plus_22': _safe_span(arm_trace, eid, sw, risk + RISK_TAIL_TICKS, 'start_to_risk_plus_22') if arm_trace.is_file() else None,
                'baseline_same_window20': _safe_w20(diag_trace, eid, sw),
                'baseline_same_to_risk_plus_22': _safe_span(diag_trace, eid, sw, risk + RISK_TAIL_TICKS, 'baseline_to_risk_plus_22'),
                'rescued_raw': rescued_raw,
                'rescued_prefix_matched': rescued_raw and pfx_ok and pre_ok,
                'degraded_raw': degraded_raw,
                'degraded_prefix_matched': degraded_raw and pfx_ok and pre_ok,
            }

        l15 = _arm_summary(lead_audit, lead_trace, s15)
        ear = _arm_summary(early_audit, early_trace, s_early)

        if l15 is not None:
            counts['lead15_rescued_raw'] += int(l15['rescued_raw'])
            counts['lead15_rescued_prefix_matched'] += int(l15['rescued_prefix_matched'])
            counts['lead15_degraded_raw'] += int(l15['degraded_raw'])
            counts['lead15_degraded_prefix_matched'] += int(l15['degraded_prefix_matched'])
            counts['lead15_prefix_matched'] += int(l15['prefix_matched'])
            counts['lead15_prehistory_ok'] += int(l15['prehistory_ok'])
            counts['lead15_diagnostic_accepted'] += int(l15['diagnostic_accepted'])
            counts['lead15_queue_29d_ok'] += int(l15['queue_29d_ok'])
        if ear is not None:
            counts['early_rescued_raw'] += int(ear['rescued_raw'])
            counts['early_rescued_prefix_matched'] += int(ear['rescued_prefix_matched'])
            counts['early_degraded_raw'] += int(ear['degraded_raw'])
            counts['early_degraded_prefix_matched'] += int(ear['degraded_prefix_matched'])
            counts['early_prefix_matched'] += int(ear['prefix_matched'])
            counts['early_prehistory_ok'] += int(ear['prehistory_ok'])
            counts['early_diagnostic_accepted'] += int(ear['diagnostic_accepted'])
            counts['early_queue_29d_ok'] += int(ear['queue_29d_ok'])
        if l15 is not None and ear is not None:
            counts['both_arms_prefix_matched'] += int(l15['prefix_matched'] and ear['prefix_matched'] and l15['prehistory_ok'] and ear['prehistory_ok'])
            counts['both_arms_diagnostic_accepted'] += int(l15['diagnostic_accepted'] and ear['diagnostic_accepted'])

        env_comparisons.append({
            'env': eid,
            'sample_category': cat,
            'spatial_regime': spatial_regime,
            'first_exit_4m_tick': first_exit_4m,
            'progress_at_early_m': prog_at_early,
            'progress_at_lead15_m': prog_at_s15,
            'progress_at_risk_m': prog_at_risk,
            'risk_tick': risk,
            'reasons': pinfo['reasons'],
            'early_selection': pinfo['early_selection'],
            'both_arms_prefix_matched': bool(l15 and ear and l15['prefix_matched'] and ear['prefix_matched'] and l15['prehistory_ok'] and ear['prehistory_ok']),
            'both_arms_diagnostic_accepted': bool(l15 and ear and l15['diagnostic_accepted'] and ear['diagnostic_accepted']),
            'baseline': {
                **brow,
                'live_tick_count': base_env['live_tick_count'],
                'final_progress_from_origin_m': base_env['final_progress_from_origin_m'],
                'max_lateral_from_initial_m': base_env['max_lateral_from_initial_m'],
            },
            'lead15': l15,
            'early': ear,
        })

    excluded = {
        k: {
            'env': v['env'],
            'sample_category': v['sample_category'],
            'risk_tick': v['risk_tick'],
            'reasons': v['reasons'],
            'exclusion_reason': v['exclusion_reason'],
            'baseline_row': v['baseline_row'],
        }
        for k, v in plan['all_envs'].items()
        if not v['included']
    }

    return {
        'seed': int(diag['metadata']['seed']),
        'terrain': diag['metadata']['terrain'],
        'baseline_summary': {
            'episodes': diag['result']['episodes'],
            'passed': diag['result']['passed'],
            'survived': diag['result']['survived'],
            'pass_rate': diag['result']['pass_rate'],
        },
        'counts': counts,
        'paired_envs': paired_envs,
        'excluded_envs': excluded,
        'comparisons': env_comparisons,
    }


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--root', type=Path, default=Path('/data/g1_stairs_work/il_r3_20261215/dev'))
    ap.add_argument('--out-json', type=Path, default=None)
    ap.add_argument('--extract-slice', action='store_true')
    ap.add_argument('--seed', type=int)
    ap.add_argument('--eid', type=int)
    args = ap.parse_args()

    if args.extract_slice:
        if args.seed is None or args.eid is None:
            ap.error('--extract-slice requires --seed and --eid')
        terrain = DEV_SEED_TERRAIN[args.seed]
        sdir = args.root / f'{terrain}_s{args.seed}_d8'
        plan = json.loads((sdir / 'diagnose/r3_paired_plan.json').read_text())
        pinfo = plan['all_envs'][str(args.eid)]
        risk = int(pinfo['risk_tick'])
        s15 = int(pinfo['start_lead15'])
        s_early = int(pinfo['start_early'])
        out = {
            'seed': args.seed,
            'terrain': terrain,
            'env': args.eid,
            'risk_tick': risk,
            'lead15_branch': _extract_case_slice(sdir / 'lead15/trace.npz', args.eid, s15, risk),
            'lead15_baseline_ctrl': _extract_case_slice(sdir / 'diagnose/trace.npz', args.eid, s15, risk),
            'early_branch': _extract_case_slice(sdir / 'early/trace.npz', args.eid, s_early, risk),
            'early_baseline_ctrl': _extract_case_slice(sdir / 'diagnose/trace.npz', args.eid, s_early, risk),
        }
        print(json.dumps(out))
        return

    per_seed = {}
    for seed, terrain in sorted(DEV_SEED_TERRAIN.items()):
        sdir = args.root / f'{terrain}_s{seed}_d8'
        if (sdir / 'diagnose/il3_diagnose.json').is_file():
            per_seed[str(seed)] = summarize_seed_pair(sdir)

    summary = {'root': str(args.root), 'seeds': per_seed}
    rendered = json.dumps(summary, indent=2, sort_keys=True)
    if args.out_json is not None:
        args.out_json.write_text(rendered + '\n')
    print(rendered)


if __name__ == '__main__':
    main()
