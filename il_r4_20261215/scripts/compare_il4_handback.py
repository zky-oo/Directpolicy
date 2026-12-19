"""Offline R4 common-prehistory verifier & 3-arm comparison (R5 baseline vs early continuous vs early return_after=20)."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys
import types
from typing import Any

import numpy as np

R4_SCRIPTS = Path(__file__).resolve().parent
R3_SCRIPTS = Path('/data/g1_stairs_work/il_r3_20261215/scripts')
R2_SCRIPTS = Path('/data/g1_stairs_work/il_r2_20261215/scripts')
for _p in (R2_SCRIPTS, R3_SCRIPTS, R4_SCRIPTS):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

from audit_il2_substeps import LOAD_JOINTS
from collect_il2_audited import extract_trajectory_envelope
from collect_il2_windows import HORIZON, MAX_OBS_ABS_DQ_RAD_S, SUBSTEPS
from collect_il4_hook import PREFIX_FIELDS, _safe_span_bounds, prefix_sha256_r4
from r3_timing import DEV_SEED_TERRAIN, RISK_TAIL_TICKS

COMMON_FIELDS = (
    'root', 'q', 'dq', 'gravity', 'command', 'student_command', 'student_ready',
    'student_alpha', 'student_raw', 'student_target', 'last_target', 'target',
    'raw_exec', 'enqueued', 'teacher_use', 'live', 'foot_force4', 'post_root',
)
TEACHER_TAKEOVER_FIELDS = ('teacher_raw', 'target', 'enqueued', 'raw_exec')


def verify_takeover_20_exact(
    ref_trace: Path,
    cmp_trace: Path,
    eid: int,
    start_tick: int,
    horizon: int = HORIZON,
    survived_to_switch: bool = True,
) -> dict[str, Any]:
    """Verify exact equality of `[start_tick, start_tick + horizon)` teacher actions between early and early_ret20."""
    if not survived_to_switch:
        return {'exact_match': True, 'max_abs_diff': 0.0, 'skipped_not_live_at_switch': True}
    with np.load(ref_trace, allow_pickle=False) as rz, np.load(cmp_trace, allow_pickle=False) as cz:
        end_tick = min(start_tick + horizon, len(rz['target']), len(cz['target']))
        if end_tick <= start_tick:
            return {'exact_match': True, 'max_abs_diff': 0.0, 'skipped_not_live_at_switch': True}
        sl = slice(start_tick, end_tick)
        max_diff = 0.0
        for k in TEACHER_TAKEOVER_FIELDS:
            ra = rz[k][sl, eid].astype(np.float64)
            ca = cz[k][sl, eid].astype(np.float64)
            diff = float(np.abs(ra - ca).max()) if ra.size else 0.0
            max_diff = max(max_diff, diff)
        return {'exact_match': max_diff == 0.0, 'max_abs_diff': max_diff, 'skipped_not_live_at_switch': False}


def verify_common_prehistory(
    ref_trace: Path,
    cmp_trace: Path,
    eid: int,
    upto_tick_exclusive: int,
    label: str,
) -> dict[str, Any]:
    """Check zero divergence between `ref_trace` and `cmp_trace` over `[0, upto_tick_exclusive)` for env `eid`."""
    with np.load(ref_trace, allow_pickle=False) as rz, np.load(cmp_trace, allow_pickle=False) as cz:
        upto = min(int(upto_tick_exclusive), len(rz['root']), len(cz['root']))
        max_diff = 0.0
        first_diff: dict[str, Any] | None = None
        for k in COMMON_FIELDS:
            ra = rz[k][:upto]
            ca = cz[k][:upto]
            if ra.ndim >= 2 and ra.shape[1] > eid:
                ra = ra[:, eid]
                ca = ca[:, eid]
            diff = np.abs(ra.astype(np.float64) - ca.astype(np.float64))
            cur_max = float(diff.max()) if diff.size else 0.0
            if cur_max > max_diff:
                max_diff = cur_max
            if cur_max > 0.0:
                nz = np.flatnonzero(diff.reshape(upto, -1).max(axis=1) > 0.0)
                t0 = int(nz[0])
                if first_diff is None or t0 < first_diff['tick']:
                    first_diff = {'field': k, 'tick': t0, 'max_abs_diff': cur_max}
        return {
            'label': label,
            'env': int(eid),
            'upto_tick_exclusive': int(upto),
            'exact_match': max_diff == 0.0,
            'max_abs_diff': max_diff,
            'first_diff': first_diff,
        }


def resolve_seed_dirs(r4_dev_dir: Path, r3_dev_dir: Path, seed: int, terrain: str, arm_set: str = 'legacy') -> dict[str, Any]:
    case_name = f'{terrain}_s{seed}_d8'
    r4_case = r4_dev_dir / case_name
    r3_case = r3_dev_dir / case_name

    diag_dir = (r4_case / 'diagnose') if (r4_case / 'diagnose/trace.npz').is_file() else (r3_case / 'diagnose')
    if arm_set == 'natural':
        return {
            'seed': seed,
            'terrain': terrain,
            'arm_set': 'natural',
            'diag_dir': diag_dir,
            'diag_source': 'r4' if diag_dir.parent == r4_case else 'r3_reused',
            'early_dir': r4_case / 'natural_early',
            'early_source': 'r4',
            'ret20_dir': r4_case / 'natural_ret20',
            'plan_path': r4_case / 'diagnose/r4_paired_plan.json',
        }

    early_dir = (r4_case / 'early') if (r4_case / 'early/trace.npz').is_file() else (r3_case / 'early')
    ret20_dir = r4_case / 'early_ret20'
    return {
        'seed': seed,
        'terrain': terrain,
        'arm_set': 'legacy',
        'diag_dir': diag_dir,
        'diag_source': 'r4' if diag_dir.parent == r4_case else 'r3_reused',
        'early_dir': early_dir,
        'early_source': 'r4' if early_dir.parent == r4_case else 'r3_reused',
        'ret20_dir': ret20_dir,
        'r3_plan_path': r3_case / 'diagnose/r3_paired_plan.json',
    }


def _verify_substep_span(
    w: dict[str, Any],
    b_span: dict[str, Any] | None,
    eff_start: int,
    eff_end_req: int,
    live_ticks: int,
    start: int,
    check_match_collector: bool,
) -> dict[str, Any]:
    live_sub = live_ticks * SUBSTEPS
    should_have_data = (live_ticks > start) and (live_sub >= eff_start + SUBSTEPS) and (eff_end_req >= eff_start + SUBSTEPS)
    if should_have_data:
        if not w.get('ok') or w.get('overall') is None:
            raise RuntimeError(
                f"Expected non-empty substep span {w.get('label')} for live_ticks={live_ticks}, start={start}, "
                f"eff=[{eff_start},{eff_end_req}), got {w}"
            )
        exp_end = eff_start + ((min(live_sub, eff_end_req) - eff_start) // SUBSTEPS) * SUBSTEPS
        if list(w.get('range', [])) != [eff_start, exp_end]:
            raise RuntimeError(f"Unexpected range {w.get('range')} != {[eff_start, exp_end]} for {w.get('label')}")
        if check_match_collector and b_span is not None:
            if not b_span.get('ok') or b_span.get('overall') != w.get('overall') or b_span.get('range') != w.get('range'):
                raise RuntimeError(f"Substep mismatch vs collector for {w.get('label')}: npz={w} collector={b_span}")
    else:
        err = str(w.get('error') or '')
        if w.get('ok') or 'Insufficient live substeps' not in err:
            raise RuntimeError(f"Unexpected non-insufficiency error for empty span {w.get('label')}: {w}")
    return w


def _arm_trace_metrics(
    trace_path: Path,
    audit_path: Path | None,
    eid: int,
    start: int,
    risk: int,
    base_ok: bool,
    return_after: int | None,
    arm_name: str,
) -> dict[str, Any]:
    if audit_path is None or not audit_path.is_file():
        raise FileNotFoundError(f'Missing audit file: {audit_path}')
    audit_obj = json.loads(audit_path.read_text())
    b = audit_obj['branches'][str(eid)]

    env_m = extract_trajectory_envelope(trace_path, eid)
    live_ticks = int(env_m['live_tick_count'])
    final_prog = float(env_m['final_progress_from_origin_m'])
    max_lat = float(env_m['max_lateral_from_initial_m'])

    with np.load(trace_path, allow_pickle=False) as z:
        delay_t = int(z['delay_ticks'])
        reset_arr = z['reset'][:live_ticks, eid].astype(bool)
        sub_live_ticks = int(np.flatnonzero(reset_arr)[0]) if reset_arr.any() else live_ticks
        dq_50 = z['dq'][:live_ticks, eid]
        jnames = [str(x) for x in z['joint_names']]
        sent_all = z['sent_target'][:live_ticks, eid]
        rate_all = z['rate_target'][:live_ticks, eid]
        sent_6 = (sent_all[..., list(LOAD_JOINTS)] if sent_all.shape[-1] == 29 else sent_all).reshape(-1, 6)
        rate_6 = (rate_all[..., list(LOAD_JOINTS)] if rate_all.shape[-1] == 29 else rate_all).reshape(-1, 6)

        eff_s2 = start * SUBSTEPS + delay_t
        eff_s22 = (start + HORIZON) * SUBSTEPS + delay_t
        eff_risk_end = (risk + RISK_TAIL_TICKS) * SUBSTEPS
        eff_hb10_end = eff_s22 + 10 * SUBSTEPS
        eff_post_end = sub_live_ticks * SUBSTEPS

        w_takeover = _verify_substep_span(
            _safe_span_bounds(z, eid, start, eff_s2, eff_s22, 'takeover_s2_to_s22'),
            b.get('substep_takeover_s2_to_s22'), eff_s2, eff_s22, sub_live_ticks, start, True,
        )
        w_risk = _verify_substep_span(
            _safe_span_bounds(z, eid, start, eff_s2, eff_risk_end, 's2_to_risk_plus_22'),
            b.get('substep_to_risk_plus_22'), eff_s2, eff_risk_end, sub_live_ticks, start, bool(b.get('risk_tick') == risk),
        )
        w_hb10 = _verify_substep_span(
            _safe_span_bounds(z, eid, start, eff_s22, eff_hb10_end, 'post_handback_10ticks'),
            b.get('substep_post_handback_10ticks'), eff_s22, eff_hb10_end, sub_live_ticks, start, True,
        )
        w_post = _verify_substep_span(
            _safe_span_bounds(z, eid, start, eff_s22, eff_post_end, 'post_handback_to_end'),
            b.get('substep_post_handback_full'), eff_s22, eff_post_end, sub_live_ticks, start, True,
        )

    s22_jump = None
    if eff_s22 > 0 and eff_s22 < len(sent_6):
        s22_jump = {
            'substep_idx': int(eff_s22),
            'max_abs_delta_sent_rad': round(float(np.abs(sent_6[eff_s22] - sent_6[eff_s22 - 1]).max()), 6),
            'max_abs_sent_minus_rate_rad': round(float(np.abs(sent_6[eff_s22] - rate_6[eff_s22]).max()), 6),
        }

    # Separate 50 Hz dq > 18 split (`pre_switch` vs `post_switch`)
    hi_pre, hi_post = [], []
    for t_dq in range(max(0, start - 9), min(live_ticks, start + HORIZON)):
        row_dq = np.abs(dq_50[t_dq])
        if np.any(row_dq > MAX_OBS_ABS_DQ_RAD_S):
            for ji in np.flatnonzero(row_dq > MAX_OBS_ABS_DQ_RAD_S).tolist():
                item = {'tick': int(t_dq), 'joint': jnames[ji], 'dq_rad_s': round(float(dq_50[t_dq, ji]), 4)}
                (hi_pre if t_dq < start else hi_post).append(item)

    row = b['branch_row']
    passed = bool(row['passed'])
    survived = bool(row['survived'])
    dx_m = row['dx_m']
    prefix_matched = bool(b['prefix_matched'])
    pre_ok = bool(b['prehistory_check'].get('ok', False))
    q29_aud = b['queue_29d_audit']
    q29_ok = bool(q29_aud['queue_audit_ok'])
    handback = q29_aud.get('handback_audit')
    sat_primary = q29_aud.get('saturation_primary_tail')
    sat_eff = q29_aud.get('saturation_teacher_effective_s2_to_s22')
    fp_s20 = b.get('input_fingerprint_at_s20')
    pfx_s20 = b.get('prefix_sha256_at_s20')
    diag_acc = bool(b['diagnostic_accepted'])
    rej = list(b['rejection_reasons'])
    det_torch = bool(audit_obj.get('deterministic_torch_enabled', False))

    arm_ok = bool(passed and survived and final_prog >= 4.0 and max_lat <= 3.5)
    return {
        'arm': arm_name,
        'return_after': return_after,
        'deterministic_torch_enabled': det_torch,
        'start_tick': start,
        'passed': passed,
        'survived': survived,
        'dx_m': dx_m,
        'live_tick_count': live_ticks,
        'final_progress_from_origin_m': final_prog,
        'max_lateral_from_initial_m': max_lat,
        'endpoint_and_envelope_ok': arm_ok,
        'degraded_vs_baseline': bool(base_ok and not arm_ok),
        'rescued_raw_vs_baseline': bool((not base_ok) and arm_ok),
        'prefix_matched': prefix_matched,
        'prehistory_ok': pre_ok,
        'queue_29d_ok': q29_ok,
        'input_fingerprint_at_s20': fp_s20,
        'prefix_sha256_at_s20': pfx_s20,
        'saturation_primary_tail': sat_primary,
        'saturation_teacher_effective_s2_to_s22': sat_eff,
        'handback_audit': handback,
        'diagnostic_accepted': diag_acc,
        'rejection_reasons': rej,
        'dq_50hz_gt_18': {'pre_switch': hi_pre, 'post_switch': hi_post},
        'substep_takeover_s2_to_s22': w_takeover.get('overall'),
        'substep_to_risk_plus_22': w_risk.get('overall'),
        'substep_post_handback_10ticks': w_hb10.get('overall'),
        'substep_post_handback_full': w_post.get('overall'),
        's22_boundary_jump': s22_jump,
    }


_PREFIX_META_KEYS = ('levels', 'columns', 'origins', 'initial')
_PREFIX_ROW_KEYS = PREFIX_FIELDS + ('queue_before',)


def _compute_diag_prefix_from_artifacts(diag_dir: Path, eid: int, tick: int) -> str | None:
    fp_path = diag_dir / 'online_input_fingerprints.json'
    tr_path = diag_dir / 'trace.npz'
    if not fp_path.is_file() or not tr_path.is_file():
        return None
    fps = json.loads(fp_path.read_text())
    fp_tick = fps.get(str(tick), {}).get(str(eid))
    if not fp_tick:
        return None
    with np.load(tr_path, allow_pickle=False) as z:
        if int(tick) >= len(z['root']):
            return None
        rows_d = {k: z[k] for k in _PREFIX_ROW_KEYS}
        meta_d = {k: z[k] for k in _PREFIX_META_KEYS}
    tr_obj = types.SimpleNamespace(rows=rows_d, meta=meta_d)
    return prefix_sha256_r4(tr_obj, eid, int(tick), str(fp_tick))


def build_compat_plan_from_diagnose(diag_dir: Path, r3_plan_path: Path, out_path: Path | None = None) -> dict[str, Any]:
    """Build an R4-compatible plan anchored on frozen R3 (eid, start_early, risk_tick) while using actual baseline rows/risks/hashes."""
    r3_plan = json.loads(r3_plan_path.read_text())
    diag_file = diag_dir / ('il4_diagnose.json' if (diag_dir / 'il4_diagnose.json').is_file() else 'il3_diagnose.json')
    diag_json = json.loads(diag_file.read_text())
    r4_plan_file = diag_dir / 'r4_paired_plan.json'
    r4_plan = json.loads(r4_plan_file.read_text()) if r4_plan_file.is_file() else r3_plan

    compat_envs: dict[str, Any] = {}
    for eid in r3_plan['paired_envs']:
        ek = str(eid)
        r3_e = r3_plan['all_envs'][ek]
        r4_e = r4_plan['all_envs'][ek]
        sw = int(r3_e['start_early'])
        actual_brow = next(r for r in diag_json['result']['rows'] if int(r['env']) == int(eid))
        actual_risk = r4_e.get('risk_tick')
        actual_reasons = r4_e.get('reasons', [])
        pfx = r4_e.get('prefixes', {}).get(str(sw)) or _compute_diag_prefix_from_artifacts(diag_dir, int(eid), sw)
        compat_envs[ek] = {
            'env': int(eid),
            'sample_category': r3_e['sample_category'],
            'r3_ref_risk_tick': int(r3_e['risk_tick']),
            'r3_ref_reasons': r3_e['reasons'],
            'risk_tick': int(actual_risk) if actual_risk is not None else int(r3_e['risk_tick']),
            'actual_natural_risk_tick': actual_risk,
            'actual_natural_reasons': actual_reasons,
            'risk_changed_vs_r3': actual_risk != r3_e['risk_tick'],
            'start_early': sw,
            'baseline_row': actual_brow,
            'r3_baseline_row': r3_e['baseline_row'],
            'prefixes': {str(sw): pfx} if pfx else {},
        }
    compat = {
        'source_diagnose_dir': str(diag_dir),
        'r3_reference_plan': str(r3_plan_path),
        'paired_envs': [int(e) for e in r3_plan['paired_envs']],
        'all_envs': compat_envs,
    }
    if out_path is not None:
        out_path.write_text(json.dumps(compat, indent=2, sort_keys=True) + '\n')
    return compat


def _is_prehistory_comparable(c: dict[str, Any]) -> bool:
    if not c.get('survived_to_switch', False):
        return False
    cp = c['common_prehistory']
    return bool(
        cp['diag_vs_early_pre_switch']['exact_match']
        and cp['diag_vs_ret20_pre_switch']['exact_match']
        and cp['early_vs_ret20_to_handback']['exact_match']
        and cp['takeover_20_teacher_exact']['exact_match']
        and cp['s20_input_fingerprint_match'] is True
        and cp['s20_prefix_sha256_match'] is True
    )


def _summarize_comparisons(comparisons: list[dict[str, Any]], arm_early_key: str, arm_ret20_key: str) -> dict[str, Any]:
    valid = [c for c in comparisons if _is_prehistory_comparable(c)]
    excluded = [c['env'] for c in comparisons if not c['survived_to_switch']]
    non_comparable = []
    for c in comparisons:
        if not _is_prehistory_comparable(c):
            cp = c['common_prehistory']
            reasons = []
            if not c.get('survived_to_switch', False):
                reasons.append('not_live_at_switch')
            if not cp['diag_vs_early_pre_switch']['exact_match'] or not cp['diag_vs_ret20_pre_switch']['exact_match']:
                reasons.append('pre_switch_mismatch')
            if not cp['early_vs_ret20_to_handback']['exact_match'] or not cp['takeover_20_teacher_exact']['exact_match']:
                reasons.append('to_handback_or_teacher_mismatch')
            if cp['s20_input_fingerprint_match'] is not True or cp['s20_prefix_sha256_match'] is not True:
                reasons.append('s20_fingerprint_or_prefix_mismatch')
            non_comparable.append({'env': c['env'], 'reasons': reasons})

    def _arm_counts(arm_k: str) -> dict[str, Any]:
        fail_valid = [c for c in valid if c['sample_category'] != 'maintenance']
        maint_valid = [c for c in valid if c['sample_category'] == 'maintenance']
        intile_fail = [c for c in fail_valid if c['spatial_regime'] == 'in_tile_instability']
        act_fail = [c for c in valid if not c['actual_baseline']['endpoint_and_envelope_ok']]
        act_pass = [c for c in valid if c['actual_baseline']['endpoint_and_envelope_ok']]
        return {
            'valid_total': len(valid),
            'valid_all_survived': sum(1 for c in valid if c[arm_k]['survived']),
            'valid_all_endpoint_ok': sum(1 for c in valid if c[arm_k]['endpoint_and_envelope_ok']),
            'valid_all_audited_accepted': sum(1 for c in valid if c[arm_k]['diagnostic_accepted']),
            'valid_failure_total': len(fail_valid),
            'valid_failure_survived': sum(1 for c in fail_valid if c[arm_k]['survived']),
            'valid_failure_raw_rescued': sum(1 for c in fail_valid if c[arm_k]['rescued_raw_vs_baseline']),
            'valid_failure_audited_accepted': sum(1 for c in fail_valid if c[arm_k]['rescued_raw_vs_baseline'] and c[arm_k]['diagnostic_accepted']),
            'valid_intile_failure_total': len(intile_fail),
            'valid_intile_failure_survived': sum(1 for c in intile_fail if c[arm_k]['survived']),
            'valid_intile_failure_raw_rescued': sum(1 for c in intile_fail if c[arm_k]['rescued_raw_vs_baseline']),
            'valid_intile_failure_audited_accepted': sum(1 for c in intile_fail if c[arm_k]['rescued_raw_vs_baseline'] and c[arm_k]['diagnostic_accepted']),
            'valid_maintenance_total': len(maint_valid),
            'valid_maintenance_survived': sum(1 for c in maint_valid if c[arm_k]['survived']),
            'valid_maintenance_ok': sum(1 for c in maint_valid if c[arm_k]['endpoint_and_envelope_ok']),
            'valid_maintenance_degraded': sum(1 for c in maint_valid if c[arm_k]['degraded_vs_baseline']),
            'valid_maintenance_audited_ok': sum(1 for c in maint_valid if c[arm_k]['endpoint_and_envelope_ok'] and c[arm_k]['diagnostic_accepted']),
            'actual_baseline_failed_total': len(act_fail),
            'actual_baseline_failed_survived': sum(1 for c in act_fail if c[arm_k]['survived']),
            'actual_baseline_failed_raw_rescued': sum(1 for c in act_fail if c[arm_k]['rescued_raw_vs_baseline']),
            'actual_baseline_failed_audited_accepted': sum(1 for c in act_fail if c[arm_k]['rescued_raw_vs_baseline'] and c[arm_k]['diagnostic_accepted']),
            'actual_baseline_passed_total': len(act_pass),
            'actual_baseline_passed_survived': sum(1 for c in act_pass if c[arm_k]['survived']),
            'actual_baseline_passed_ok': sum(1 for c in act_pass if c[arm_k]['endpoint_and_envelope_ok']),
            'actual_baseline_passed_degraded': sum(1 for c in act_pass if c[arm_k]['degraded_vs_baseline']),
            'actual_baseline_passed_audited_ok': sum(1 for c in act_pass if c[arm_k]['endpoint_and_envelope_ok'] and c[arm_k]['diagnostic_accepted']),
        }

    return {
        'paired_total': len(comparisons),
        'prehistory_comparable_envs': [c['env'] for c in valid],
        'non_comparable_prehistory_envs': non_comparable,
        'valid_handback_envs': [c['env'] for c in valid],
        'excluded_not_live_at_switch_envs': excluded,
        'pre_switch_all_valid_exact': all(
            c['common_prehistory']['diag_vs_early_pre_switch']['exact_match']
            and c['common_prehistory']['diag_vs_ret20_pre_switch']['exact_match']
            for c in valid
        ),
        'common_to_handback_all_valid_exact': all(
            c['common_prehistory']['early_vs_ret20_to_handback']['exact_match']
            and c['common_prehistory']['takeover_20_teacher_exact']['exact_match']
            for c in valid
        ),
        's20_fingerprint_all_valid_match': all(
            c['common_prehistory']['s20_input_fingerprint_match'] is True
            and c['common_prehistory']['s20_prefix_sha256_match'] is True
            for c in valid
        ),
        arm_early_key: _arm_counts(arm_early_key),
        arm_ret20_key: _arm_counts(arm_ret20_key),
    }


def _compare_paired_set(
    dirs: dict[str, Any],
    compat: dict[str, Any],
    arm_early_key: str,
    arm_ret20_key: str,
) -> dict[str, Any]:
    diag_trace = dirs['diag_dir'] / 'trace.npz'
    early_trace = dirs['early_dir'] / 'trace.npz'
    ret20_trace = dirs['ret20_dir'] / 'trace.npz'

    early_audit = dirs['early_dir'] / ('il4_branch_audit.json' if (dirs['early_dir'] / 'il4_branch_audit.json').is_file() else 'il3_branch_audit.json')
    ret20_audit = dirs['ret20_dir'] / 'il4_branch_audit.json'

    with np.load(diag_trace, allow_pickle=False) as dz:
        diag_post_root = dz['post_root']
        diag_origins = dz['origins']
        diag_root = dz['root']

    paired_envs = [int(e) for e in compat['paired_envs']]
    comparisons = []
    for eid in paired_envs:
        cinfo = compat['all_envs'][str(eid)]
        brow = cinfo['baseline_row']
        ref_risk = int(cinfo['r3_ref_risk_tick']) if 'r3_ref_risk_tick' in cinfo else int(cinfo['risk_tick'])
        actual_risk = cinfo['actual_natural_risk_tick'] if 'actual_natural_risk_tick' in cinfo else cinfo.get('risk_tick')
        span_risk = int(actual_risk) if actual_risk is not None else ref_risk
        sw = int(cinfo['start_early'])
        cat = cinfo['sample_category']
        base_env = extract_trajectory_envelope(diag_trace, eid)
        n_base = int(base_env['live_tick_count'])
        base_ok = bool(brow['passed'] and brow['survived'] and base_env['final_progress_from_origin_m'] >= 4.0 and base_env['max_lateral_from_initial_m'] <= 3.5)
        survived_to_switch = bool(n_base > sw)

        exit_hits = np.flatnonzero((diag_post_root[:n_base, eid, 0] - diag_origins[eid, 0]) >= 4.0)
        first_exit4 = int(exit_hits[0]) if len(exit_hits) > 0 else None
        if cat == 'maintenance':
            spatial_regime = 'maintenance'
        elif first_exit4 is not None and span_risk > first_exit4:
            spatial_regime = 'post_exit_instability'
        else:
            spatial_regime = 'in_tile_instability'

        cmp_pre = min(sw, n_base)
        common_diag_ret20 = verify_common_prehistory(diag_trace, ret20_trace, eid, cmp_pre, 'diag_vs_ret20_pre_switch')
        common_diag_early = verify_common_prehistory(diag_trace, early_trace, eid, cmp_pre, 'diag_vs_early_pre_switch')
        common_early_ret20_hb = verify_common_prehistory(early_trace, ret20_trace, eid, (sw + HORIZON) if survived_to_switch else cmp_pre, 'early_vs_ret20_to_handback')
        takeover_20_exact = verify_takeover_20_exact(early_trace, ret20_trace, eid, sw, HORIZON, survived_to_switch=survived_to_switch)

        arm_early = _arm_trace_metrics(early_trace, early_audit, eid, sw, span_risk, base_ok, None, arm_early_key)
        arm_ret20 = _arm_trace_metrics(ret20_trace, ret20_audit, eid, sw, span_risk, base_ok, 20, arm_ret20_key)

        true_diag_pfx = cinfo['prefixes'].get(str(sw))
        if true_diag_pfx is not None:
            for arm_d, a_path in ((arm_early, early_audit), (arm_ret20, ret20_audit)):
                aud_b = json.loads(a_path.read_text())['branches'][str(eid)]
                arm_d['prefix_matched_vs_actual_diag'] = bool(aud_b.get('branch_prefix_sha256') == true_diag_pfx)
        else:
            arm_early['prefix_matched_vs_actual_diag'] = None
            arm_ret20['prefix_matched_vs_actual_diag'] = None

        fp_e = arm_early.get('input_fingerprint_at_s20')
        fp_r = arm_ret20.get('input_fingerprint_at_s20')
        pfx_e = arm_early.get('prefix_sha256_at_s20')
        pfx_r = arm_ret20.get('prefix_sha256_at_s20')
        s20_fp_match = (fp_e == fp_r) if (fp_e is not None and fp_r is not None) else None
        s20_pfx_match = (pfx_e == pfx_r) if (pfx_e is not None and pfx_r is not None) else None

        common_pre_d = {
            'diag_vs_early_pre_switch': common_diag_early,
            'diag_vs_ret20_pre_switch': common_diag_ret20,
            'early_vs_ret20_to_handback': common_early_ret20_hb,
            'takeover_20_teacher_exact': takeover_20_exact,
            's20_input_fingerprint_match': s20_fp_match,
            's20_prefix_sha256_match': s20_pfx_match,
        }
        prehistory_comparable = bool(
            survived_to_switch
            and common_diag_early['exact_match']
            and common_diag_ret20['exact_match']
            and common_early_ret20_hb['exact_match']
            and takeover_20_exact['exact_match']
            and s20_fp_match is True
            and s20_pfx_match is True
        )

        comparisons.append({
            'env': eid,
            'sample_category': cat,
            'spatial_regime': spatial_regime,
            'survived_to_switch': survived_to_switch,
            'prehistory_comparable': prehistory_comparable,
            'excluded_from_valid_handback_denominator': not prehistory_comparable,
            'first_exit_4m_tick': first_exit4,
            'r3_ref_risk_tick': ref_risk if 'r3_ref_risk_tick' in cinfo else None,
            'actual_natural_risk_tick': actual_risk,
            'actual_natural_reasons': cinfo.get('actual_natural_reasons', cinfo.get('reasons', [])),
            'risk_changed_vs_r3': cinfo.get('risk_changed_vs_r3'),
            'start_early': sw,
            'r3_ref_reasons': cinfo.get('r3_ref_reasons'),
            'actual_baseline': {
                **brow,
                'live_tick_count': n_base,
                'final_progress_from_origin_m': base_env['final_progress_from_origin_m'],
                'max_lateral_from_initial_m': base_env['max_lateral_from_initial_m'],
                'endpoint_and_envelope_ok': base_ok,
                'progress_at_switch_m': round(float(diag_root[min(sw, n_base - 1), eid, 0] - diag_origins[eid, 0]), 4),
                'progress_at_span_risk_m': round(float(diag_root[min(span_risk, n_base - 1), eid, 0] - diag_origins[eid, 0]), 4),
            },
            'r3_ref_baseline': cinfo.get('r3_baseline_row'),
            'common_prehistory': common_pre_d,
            arm_early_key: arm_early,
            arm_ret20_key: arm_ret20,
        })

    return {
        'seed': dirs['seed'],
        'terrain': dirs['terrain'],
        'arm_set': dirs['arm_set'],
        'sources': {
            'diagnose': dirs['diag_source'],
            arm_early_key: dirs['early_source'],
            arm_ret20_key: 'r4',
        },
        'paired_envs': paired_envs,
        'summary': _summarize_comparisons(comparisons, arm_early_key, arm_ret20_key),
        'comparisons': comparisons,
    }


def compare_seed_r4(r4_dev_dir: Path, r3_dev_dir: Path, seed: int, terrain: str) -> dict[str, Any]:
    dirs = resolve_seed_dirs(r4_dev_dir, r3_dev_dir, seed, terrain, arm_set='legacy')
    compat = build_compat_plan_from_diagnose(dirs['diag_dir'], dirs['r3_plan_path'])
    return _compare_paired_set(dirs, compat, 'early_continuous', 'early_ret20')


def compare_seed_natural_r4(r4_dev_dir: Path, r3_dev_dir: Path, seed: int, terrain: str) -> dict[str, Any]:
    dirs = resolve_seed_dirs(r4_dev_dir, r3_dev_dir, seed, terrain, arm_set='natural')
    plan = json.loads(dirs['plan_path'].read_text())
    return _compare_paired_set(dirs, plan, 'natural_early', 'natural_ret20')


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--r4-dev', type=Path, default=Path('/data/g1_stairs_work/il_r4_20261215/dev'))
    ap.add_argument('--r3-dev', type=Path, default=Path('/data/g1_stairs_work/il_r3_20261215/dev'))
    ap.add_argument('--seeds', type=int, nargs='*', default=[61215102, 61215103, 61215101])
    ap.add_argument('--mode', choices=('both', 'legacy', 'natural'), default='both')
    ap.add_argument('--check-reuse-seed', type=int, default=None, help='Check if R3 diag+early match R4 early_ret20 common prehistory.')
    ap.add_argument('--out-json', type=Path, default=None)
    args = ap.parse_args()

    if args.check_reuse_seed is not None:
        seed = args.check_reuse_seed
        terrain = DEV_SEED_TERRAIN[seed]
        dirs = resolve_seed_dirs(args.r4_dev, args.r3_dev, seed, terrain, arm_set='legacy')
        plan = json.loads(dirs['r3_plan_path'].read_text())
        r3_diag = args.r3_dev / f'{terrain}_s{seed}_d8/diagnose/trace.npz'
        r3_early = args.r3_dev / f'{terrain}_s{seed}_d8/early/trace.npz'
        ret20 = dirs['ret20_dir'] / 'trace.npz'
        mismatches = []
        for eid in plan['paired_envs']:
            sw = int(plan['all_envs'][str(eid)]['start_early'])
            c1 = verify_common_prehistory(r3_diag, ret20, eid, sw, 'r3_diag_vs_r4_ret20')
            c2 = verify_common_prehistory(r3_early, ret20, eid, sw + HORIZON, 'r3_early_vs_r4_ret20')
            c3 = verify_takeover_20_exact(r3_early, ret20, eid, sw, HORIZON)
            if not c1['exact_match'] or not c2['exact_match'] or not c3['exact_match']:
                mismatches.append({'env': eid, 'c1': c1, 'c2': c2, 'c3': c3})
        out = {'seed': seed, 'terrain': terrain, 'reusable': len(mismatches) == 0, 'mismatches': mismatches}
        print(json.dumps(out, indent=2))
        sys.exit(0 if out['reusable'] else 2)

    legacy_results = {}
    natural_results = {}
    for seed in args.seeds:
        terrain = DEV_SEED_TERRAIN[seed]
        case_dir = args.r4_dev / f'{terrain}_s{seed}_d8'
        if args.mode in ('both', 'legacy'):
            if (case_dir / 'early/il4_branch_audit.json').is_file() and (case_dir / 'early_ret20/il4_branch_audit.json').is_file():
                legacy_results[str(seed)] = compare_seed_r4(args.r4_dev, args.r3_dev, seed, terrain)
        if args.mode in ('both', 'natural'):
            if (case_dir / 'natural_early/il4_branch_audit.json').is_file() and (case_dir / 'natural_ret20/il4_branch_audit.json').is_file():
                natural_results[str(seed)] = compare_seed_natural_r4(args.r4_dev, args.r3_dev, seed, terrain)

    payload: dict[str, Any] = {'seeds_legacy_r3_mapping': legacy_results, 'seeds_natural_r4': natural_results}
    rendered = json.dumps(payload, indent=2, sort_keys=True)
    if args.out_json is not None:
        args.out_json.write_text(rendered + '\n')
    print(rendered)


if __name__ == '__main__':
    main()
