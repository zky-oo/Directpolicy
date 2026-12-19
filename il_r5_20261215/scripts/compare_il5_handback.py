"""Offline R5 comparator: 4-tier delay-tail & post-20 audit, causal vs fixed handback, and turning isolation."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys
from typing import Any

import numpy as np

R5_SCRIPTS = Path(__file__).resolve().parent
R4_SCRIPTS = Path('/data/g1_stairs_work/il_r4_20261215/scripts')
R3_SCRIPTS = Path('/data/g1_stairs_work/il_r3_20261215/scripts')
R2_SCRIPTS = Path('/data/g1_stairs_work/il_r2_20261215/scripts')
for _p in (R2_SCRIPTS, R3_SCRIPTS, R4_SCRIPTS, R5_SCRIPTS):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

from audit_il2_substeps import LOAD_JOINTS
from collect_il2_audited import extract_trajectory_envelope
from collect_il2_windows import FOUR_TICK_KNEE_EXTENSION_RAD, MAX_OBS_ABS_DQ_RAD_S, SATURATION_SUBSTEPS, SUBSTEPS
from collect_il4_hook import prefix_sha256_r4
from compare_il4_handback import COMMON_FIELDS, TEACHER_TAKEOVER_FIELDS, _compute_diag_prefix_from_artifacts
from r3_timing import DEV_SEED_TERRAIN
from r5_core import (
    audit_handback_full_r5,
    compute_heading_tracking,
    detect_lateral_risk_diag,
    select_causal_handback_r5,
)


def _min_rel_dx(terrain: str) -> float:
    return 2.5 if 'up' in terrain else 3.0


def _compare_trace_slice(ref_path: Path, cmp_path: Path, eid: int, upto: int, label: str, extra_fields: tuple[str, ...] = ()) -> dict[str, Any]:
    with np.load(ref_path, allow_pickle=False) as rz, np.load(cmp_path, allow_pickle=False) as cz:
        n_lim = min(int(upto), len(rz['root']), len(cz['root']))
        max_diff = 0.0
        first_diff: dict[str, Any] | None = None
        for k in COMMON_FIELDS + extra_fields:
            if k not in rz.files or k not in cz.files:
                continue
            ra = rz[k][:n_lim]
            ca = cz[k][:n_lim]
            if k == 'queue_before':
                ra = ra[:, :, eid]
                ca = ca[:, :, eid]
            elif ra.ndim >= 2 and ra.shape[1] > eid:
                ra = ra[:, eid]
                ca = ca[:, eid]
            diff = np.abs(ra.astype(np.float64) - ca.astype(np.float64))
            cur_max = float(diff.max()) if diff.size else 0.0
            max_diff = max(max_diff, cur_max)
            if cur_max > 0.0:
                nz = np.flatnonzero(diff.reshape(n_lim, -1).max(axis=1) > 0.0)
                t0 = int(nz[0])
                if first_diff is None or t0 < first_diff['tick']:
                    first_diff = {'field': k, 'tick': t0, 'max_abs_diff': cur_max}
        return {
            'label': label,
            'env': int(eid),
            'upto_tick_exclusive': int(n_lim),
            'exact_match': max_diff == 0.0,
            'max_abs_diff': max_diff,
            'first_diff': first_diff,
        }


def _verify_takeover_span(ref_path: Path, cmp_path: Path, eid: int, start: int, end: int) -> dict[str, Any]:
    with np.load(ref_path, allow_pickle=False) as rz, np.load(cmp_path, allow_pickle=False) as cz:
        n_end = min(int(end), len(rz['target']), len(cz['target']))
        if n_end <= start:
            return {'exact_match': True, 'max_abs_diff': 0.0, 'ticks_checked': 0}
        sl = slice(start, n_end)
        max_diff = 0.0
        for k in TEACHER_TAKEOVER_FIELDS + ('queue_before',):
            ra = rz[k][sl]
            ca = cz[k][sl]
            if ra.ndim >= 3 and k == 'queue_before':
                ra = ra[:, :, eid]
                ca = ca[:, :, eid]
            else:
                ra = ra[:, eid]
                ca = ca[:, eid]
            diff = float(np.abs(ra.astype(np.float64) - ca.astype(np.float64)).max()) if ra.size else 0.0
            max_diff = max(max_diff, diff)
        return {'exact_match': max_diff == 0.0, 'max_abs_diff': max_diff, 'ticks_checked': int(n_end - start)}


def _eval_post20_extension(z: Any, full_aud: dict[str, Any], eid: int, s: int, ra_e: int | None) -> dict[str, Any]:
    """Check extra gate beyond full handover: alive through g+20, cross-boundary 4-tick knee ext, & >=20ms sat in [g, g+20)."""
    if ra_e is None:
        return {
            'post20_evaluated': False,
            'post20_ok': False,
            'reasons': ['causal_handback_timeout_not_recovered'],
        }
    g = int(full_aud['effective_handback_tick'])  # s + H + d50
    need_end = g + 20
    n_live = int(full_aud['live_ticks'])
    sub_live = int(full_aud['sub_live_ticks'])
    reasons: list[str] = []
    if n_live < need_end or sub_live < need_end:
        reasons.append(f'died_before_g_plus_20(live={n_live},sub_live={sub_live},need={need_end})')
    if full_aud['obs_50hz_gt_18']['post_handback_20ticks']:
        reasons.append('post20_50hz_dq_gt_18')

    p20_500 = full_aud.get('post_handback_20ticks_500hz')
    if p20_500 is not None and p20_500['max_sat95_run_substeps'] >= SATURATION_SUBSTEPS:
        reasons.append('post20_sustained_sat95_ge_20ms')

    # Cross-boundary 4-tick knee extension across `[max(0, g-4), min(n_live, g+20))`
    tgt_knee = np.asarray(z['target'][:n_live, eid][:, [3, 9]], dtype=np.float32)
    seg = tgt_knee[max(0, g - 4) : min(n_live, need_end)]
    cross_knee = (
        np.maximum(0.0, (seg[:-4] - seg[4:]).max(axis=0, initial=0.0))
        if len(seg) > 4
        else np.zeros((2,), dtype=np.float32)
    )
    if float(np.max(cross_knee)) >= FOUR_TICK_KNEE_EXTENSION_RAD:
        reasons.append('post20_cross_boundary_knee_extension_spike')

    return {
        'post20_evaluated': True,
        'g_tick': g,
        'need_end_tick': need_end,
        'cross_boundary_four_tick_knee_extension_rad': [round(float(x), 6) for x in cross_knee.tolist()],
        'post20_ok': len(reasons) == 0,
        'reasons': reasons,
    }


def _evaluate_arm_on_disk(
    arm_key: str,
    arm_dir: Path,
    diag_trace: Path,
    cont_trace: Path,
    eid: int,
    s: int,
    terrain: str,
    base_ok: bool,
    ra_expected: int | None,
    diag_cand_pfx_file: Path | None = None,
) -> dict[str, Any]:
    trace_path = arm_dir / 'trace.npz'
    il5_aud_path = arm_dir / 'il5_branch_audit.json'
    il4_aud_path = arm_dir / 'il4_branch_audit.json'
    aud_path = il5_aud_path if il5_aud_path.is_file() else il4_aud_path
    aud_obj = json.loads(aud_path.read_text())
    b = aud_obj['branches'][str(eid)]
    row = b['branch_row']

    with np.load(trace_path, allow_pickle=False) as z:
        env_m = extract_trajectory_envelope(z, eid)
        n_live = int(env_m['live_tick_count'])
        final_prog = float(env_m['final_progress_from_origin_m'])
        max_lat = float(env_m['max_lateral_from_initial_m'])
        rel_dx = float(z['post_root'][n_live - 1, eid, 0] - z['initial'][eid, 0])
        full_aud = audit_handback_full_r5(z, eid, s, ra_expected)
        post20_ext = _eval_post20_extension(z, full_aud, eid, s, ra_expected)
        head_tr = compute_heading_tracking(z, eid)

    min_rdx = _min_rel_dx(terrain)
    survived = bool(row['survived'])
    orig_passed = bool(row['passed'])
    endpoint_ok = bool(orig_passed and survived and final_prog >= 4.0 and max_lat <= 3.5 and rel_dx >= min_rdx)

    # Prehistory & handback hash verification
    pre_s = _compare_trace_slice(diag_trace, trace_path, eid, s, f'{arm_key}_vs_diag_pre_s', extra_fields=('queue_before',))
    shadow_pre_s_diff = None
    if arm_key == 'natural_early':
        pre_hb = {'label': f'{arm_key}_self', 'exact_match': True, 'max_abs_diff': 0.0, 'upto_tick_exclusive': n_live}
        to_exact = {'exact_match': True, 'max_abs_diff': 0.0, 'ticks_checked': max(0, n_live - s)}
    else:
        hb_chk = (s + int(ra_expected)) if ra_expected is not None else min(n_live, int(full_aud['live_ticks']))
        pre_hb = _compare_trace_slice(cont_trace, trace_path, eid, hb_chk, f'{arm_key}_vs_cont_to_hb', extra_fields=('queue_before',))
        to_exact = _verify_takeover_span(cont_trace, trace_path, eid, s, hb_chk)
        with np.load(cont_trace, allow_pickle=False) as cz1, np.load(trace_path, allow_pickle=False) as cz2:
            s_chk = min(int(s), len(cz1['teacher_raw']), len(cz2['teacher_raw']))
            if s_chk > 0:
                shadow_pre_s_diff = float(np.abs(cz1['teacher_raw'][:s_chk, eid].astype(np.float64) - cz2['teacher_raw'][:s_chk, eid].astype(np.float64)).max())

    # Existing fingerprint/prefix verification without forging missing R4 arbitrary-H hashes
    prefix_s_ok = bool(b.get('prefix_matched', False))
    s20_hash_match: bool | None = None
    hb_hash_status = 'not_applicable'
    hb_hash_match: bool | None = None
    if ra_expected is not None and arm_key != 'natural_early':
        hb_t = s + int(ra_expected)
        if il5_aud_path.is_file():
            br_pfx_hb = b.get('prefix_sha256_at_hb')
        else:
            br_pfx_hb = b.get('prefix_sha256_at_s20') if int(ra_expected) == 20 else None
        if diag_cand_pfx_file is not None and diag_cand_pfx_file.is_file():
            cands = json.loads(diag_cand_pfx_file.read_text()).get(str(eid), {})
            ref_hb = cands.get(str(hb_t))
            if ref_hb is not None and br_pfx_hb is not None:
                hb_hash_match = bool(ref_hb == br_pfx_hb)
                hb_hash_status = 'verified_against_continuous_teacher_hash' if hb_hash_match else 'mismatch_against_continuous_teacher_hash'
            else:
                hb_hash_status = 'missing_branch_or_cand_hash'
        else:
            # Verify s+20 prefix (first 20 takeover ticks) against R4 natural_early `prefix_sha256_at_s20`!
            r4_cont_aud = cont_trace.parent / 'il4_branch_audit.json'
            if r4_cont_aud.is_file():
                ref_s20 = json.loads(r4_cont_aud.read_text())['branches'][str(eid)].get('prefix_sha256_at_s20')
                cur_s20 = br_pfx_hb if int(ra_expected) == 20 else _compute_diag_prefix_from_artifacts(arm_dir, eid, s + 20)
                if ref_s20 is not None and cur_s20 is not None:
                    s20_hash_match = bool(ref_s20 == cur_s20)
            if int(ra_expected) == 20:
                hb_hash_match = s20_hash_match
                hb_hash_status = 'verified_against_r4_s20_hash' if hb_hash_match else 'mismatch_against_r4_s20_hash'
            else:
                hb_hash_match = None
                hb_hash_status = (
                    f's20_hash_match={s20_hash_match}; missing_r4_online_fingerprint_at_H={ra_expected}_verified_via_raw_arrays'
                )

    prehistory_comparable = bool(
        prefix_s_ok
        and pre_s['exact_match']
        and pre_hb['exact_match']
        and to_exact['exact_match']
        and (s20_hash_match is not False)
        and (hb_hash_match is not False)
    )

    q29 = b['queue_29d_audit']
    q_ok = bool(q29.get('queue_audit_ok', False))
    timed_out = bool((arm_key == 'ret_causal' and ra_expected is None) or b.get('timed_out', False))

    full_rej: list[str] = []
    if not prehistory_comparable:
        full_rej.append('prehistory_or_hash_mismatch')
    if timed_out:
        full_rej.append('causal_handback_timeout_not_recovered')
    if not endpoint_ok or q29.get('reset_ticks'):
        full_rej.append('failed_endpoint_or_reset_or_envelope')
    if not q_ok:
        full_rej.append('queue_29d_audit_failed')
    for gr in full_aud['full_window_gate_rejections']:
        if gr not in full_rej:
            full_rej.append(gr)

    full_window_accepted = bool(len(full_rej) == 0)
    full_plus_post20_rej = list(full_rej)
    if post20_ext['post20_evaluated'] and not post20_ext['post20_ok']:
        for r in post20_ext['reasons']:
            if r not in full_plus_post20_rej:
                full_plus_post20_rej.append(r)
    elif not post20_ext['post20_evaluated'] and arm_key != 'natural_early':
        pass  # Already timed out in full_rej
    full_plus_post20_accepted = bool(
        full_window_accepted
        and (True if arm_key == 'natural_early' else (post20_ext['post20_evaluated'] and post20_ext['post20_ok']))
    )

    # For recovery count: timeout MUST NEVER count as recovery!
    raw_rescued_endpoint = bool((not base_ok) and endpoint_ok and (not timed_out))
    maint_degraded_endpoint = bool(base_ok and (not endpoint_ok))

    return {
        'arm': arm_key,
        'return_after': ra_expected,
        'timed_out': timed_out,
        'deterministic_torch_enabled': bool(aud_obj.get('deterministic_torch_enabled', False)),
        'original_passed': orig_passed,
        'survived': survived,
        'dx_m': row['dx_m'],
        'final_progress_from_origin_m': round(final_prog, 4),
        'final_rel_dx_from_initial_m': round(rel_dx, 4),
        'max_lateral_from_initial_m': round(max_lat, 4),
        'live_tick_count': n_live,
        'endpoint_ok': endpoint_ok,
        'raw_rescued_endpoint': raw_rescued_endpoint,
        'maint_degraded_endpoint': maint_degraded_endpoint,
        'prehistory_comparable': prehistory_comparable,
        'pre_s_check': pre_s,
        'pre_hb_check': pre_hb,
        'shadow_teacher_raw_pre_s_max_diff': shadow_pre_s_diff,
        's20_hash_match': s20_hash_match,
        'takeover_exact_check': to_exact,
        'hb_hash_status': hb_hash_status,
        'hb_hash_match': hb_hash_match,
        'queue_29d_ok': q_ok,
        'handback_audit': q29.get('handback_audit'),
        'hb_boundary_jump': b.get('hb_boundary_jump', b.get('s22_boundary_jump')),
        'full_delay_tail_audit': full_aud,
        'post20_extension_audit': post20_ext,
        'full_window_accepted': full_window_accepted,
        'full_window_rejections': full_rej,
        'full_plus_post20_accepted': full_plus_post20_accepted,
        'full_plus_post20_rejections': full_plus_post20_rej,
        'heading_tracking': head_tr,
    }


def _summarize_condition_arms(rows: list[dict[str, Any]], arm_keys: list[str]) -> dict[str, Any]:
    out: dict[str, Any] = {
        'candidate_total': len(rows),
        'by_arm': {},
    }
    for ak in arm_keys:
        present = [r for r in rows if ak in r['arms']]
        comp = [r for r in present if r['arms'][ak]['prehistory_comparable']]
        non_comp = [{'seed': r['seed'], 'env': r['env'], 'status': r['arms'][ak]['hb_hash_status']} for r in present if not r['arms'][ak]['prehistory_comparable']]

        def _counts(subset: list[dict[str, Any]]) -> dict[str, Any]:
            bfail = [r for r in subset if not r['baseline_endpoint_ok']]
            bpass = [r for r in subset if r['baseline_endpoint_ok']]
            return {
                'total': len(subset),
                'survived': sum(1 for r in subset if r['arms'][ak]['survived']),
                'original_passed': sum(1 for r in subset if r['arms'][ak]['original_passed']),
                'endpoint_ok': sum(1 for r in subset if r['arms'][ak]['endpoint_ok']),
                'timed_out': sum(1 for r in subset if r['arms'][ak]['timed_out']),
                'full_window_accepted': sum(1 for r in subset if r['arms'][ak]['full_window_accepted']),
                'full_plus_post20_accepted': sum(1 for r in subset if r['arms'][ak]['full_plus_post20_accepted']),
                'baseline_failed_total': len(bfail),
                'baseline_failed_survived': sum(1 for r in bfail if r['arms'][ak]['survived']),
                'baseline_failed_raw_rescued': sum(1 for r in bfail if r['arms'][ak]['raw_rescued_endpoint']),
                'baseline_failed_full_accepted': sum(1 for r in bfail if (not r['arms'][ak]['timed_out']) and r['arms'][ak]['full_window_accepted']),
                'baseline_failed_post20_accepted': sum(1 for r in bfail if (not r['arms'][ak]['timed_out']) and r['arms'][ak]['full_plus_post20_accepted']),
                'baseline_passed_total': len(bpass),
                'baseline_passed_survived': sum(1 for r in bpass if r['arms'][ak]['survived']),
                'baseline_passed_endpoint_ok': sum(1 for r in bpass if r['arms'][ak]['endpoint_ok']),
                'baseline_passed_degraded': sum(1 for r in bpass if r['arms'][ak]['maint_degraded_endpoint']),
                'baseline_passed_full_accepted': sum(1 for r in bpass if r['arms'][ak]['full_window_accepted']),
                'baseline_passed_post20_accepted': sum(1 for r in bpass if r['arms'][ak]['full_plus_post20_accepted']),
            }

        out['by_arm'][ak] = {
            'comparable_total': len(comp),
            'non_comparable_envs': non_comp,
            'over_comparable': _counts(comp),
            'over_all_candidates': _counts(present),
        }
    return out


def compare_all_r5(r4_dev: Path, r5_root: Path) -> dict[str, Any]:
    straight_rows: list[dict[str, Any]] = []
    # 1. Straight vx050 (reusing R4 diagnose, natural_early, natural_ret20 + R5 ret60, ret_causal)
    for seed, terrain in [(61215101, 'stairs_down'), (61215102, 'stairs_down'), (61215103, 'stairs_up')]:
        cname = f'{terrain}_s{seed}_d8'
        r4_case = r4_dev / cname
        r5_case = r5_root / 'straight_vx050/dev' / cname
        if not (r5_case / 'ret_causal/il5_branch_audit.json').is_file():
            continue
        plan = json.loads((r4_case / 'diagnose/r4_paired_plan.json').read_text())
        causal_dec = json.loads((r5_case / 'causal_handback_decisions.json').read_text())
        diag_trace = r4_case / 'diagnose/trace.npz'
        cont_trace = r4_case / 'natural_early/trace.npz'
        with np.load(diag_trace, allow_pickle=False) as dz:
            d_env_cache = {int(e): extract_trajectory_envelope(dz, int(e)) for e in plan['paired_envs']}
            lat_diag_map = {int(e): detect_lateral_risk_diag(dz, int(e), plan['all_envs'][str(e)].get('risk_tick')) for e in plan['paired_envs']}
            d_post = dz['post_root']
            d_org = dz['origins']
            d_init = dz['initial']

        for eid in plan['paired_envs']:
            info = plan['all_envs'][str(eid)]
            brow = info['baseline_row']
            s = int(info['start_early'])
            risk = int(info['risk_tick'])
            dm = d_env_cache[eid]
            n_b = int(dm['live_tick_count'])
            b_rdx = float(d_post[n_b - 1, eid, 0] - d_init[eid, 0])
            base_ok = bool(brow['passed'] and brow['survived'] and dm['final_progress_from_origin_m'] >= 4.0 and dm['max_lateral_from_initial_m'] <= 3.5 and b_rdx >= _min_rel_dx(terrain))
            exit_hits = np.flatnonzero((d_post[:n_b, eid, 0] - d_org[eid, 0]) >= 4.0)
            exit4 = int(exit_hits[0]) if len(exit_hits) > 0 else None
            regime = 'maintenance' if info['sample_category'] == 'maintenance' else ('post_exit_instability' if (exit4 is not None and risk > exit4) else 'in_tile_instability')

            ra_c = causal_dec[str(eid)]['H']
            arms = {}
            for ak, adir, ra in (
                ('natural_early', r4_case / 'natural_early', None),
                ('ret20', r4_case / 'natural_ret20', 20),
                ('ret60', r5_case / 'ret60', 60),
                ('ret_causal', r5_case / 'ret_causal', ra_c),
            ):
                if (adir / 'trace.npz').is_file():
                    arms[ak] = _evaluate_arm_on_disk(ak, adir, diag_trace, cont_trace, eid, s, terrain, base_ok, ra)
            straight_rows.append({
                'condition': 'straight_vx050',
                'seed': seed,
                'terrain': terrain,
                'env': int(eid),
                'sample_category': info['sample_category'],
                'spatial_regime': regime,
                'start_early': s,
                'risk_tick': risk,
                'baseline_endpoint_ok': base_ok,
                'baseline_row': brow,
                'causal_decision': causal_dec[str(eid)],
                'lateral_risk_diag': lat_diag_map[eid],
                'arms': arms,
            })

    # 2. Turn vx=0.55 yaw=+0.30 + isolated vx=0.55 yaw=0 baselines
    turn_cases: dict[str, Any] = {}
    turn_rows: list[dict[str, Any]] = []
    for seed, terrain in [(61215102, 'stairs_down'), (61215103, 'stairs_up')]:
        cname = f'{terrain}_s{seed}_d8'
        t_case = r5_root / 'turn_vx055_yaw030/dev' / cname
        s055_case = r5_root / 'straight_vx055_yaw0/dev' / cname
        if not (t_case / 'diagnose/il5_diagnose.json').is_file():
            continue
        t_diag = json.loads((t_case / 'diagnose/il5_diagnose.json').read_text())
        s055_diag = json.loads((s055_case / 'diagnose/il5_diagnose.json').read_text()) if (s055_case / 'diagnose/il5_diagnose.json').is_file() else None
        # Compute false positives on baseline-passed envs for lateral risk diag
        lat_all = t_diag['lateral_risk_diag']
        bpass_envs = [r['env'] for r in t_diag['result']['rows'] if r['passed'] and r['survived']]
        bfail_envs = [r['env'] for r in t_diag['result']['rows'] if not (r['passed'] and r['survived'])]
        fp_envs = [e for e in bpass_envs if lat_all[str(e)]['triggered']]
        tp_envs = [e for e in bfail_envs if lat_all[str(e)]['triggered']]

        pre_turn_match = None
        if s055_diag is not None:
            pre_diffs = []
            with np.load(t_case / 'diagnose/trace.npz', allow_pickle=False) as tz, np.load(s055_case / 'diagnose/trace.npz', allow_pickle=False) as sz:
                for eid in range(16):
                    pre_diffs.append(float(np.abs(tz['post_root'][:180, eid].astype(np.float64) - sz['post_root'][:180, eid].astype(np.float64)).max()))
            pre_turn_match = {'upto_tick_180_max_diff': max(pre_diffs), 'all_exact_match': max(pre_diffs) == 0.0}

        plan = json.loads((t_case / 'diagnose/r5_paired_plan.json').read_text())
        turn_cases[str(seed)] = {
            'terrain': terrain,
            'turn_summary': {k: v for k, v in t_diag['result'].items() if k != 'rows'},
            'straight_055_summary': {k: v for k, v in s055_diag['result'].items() if k != 'rows'} if s055_diag else None,
            'pre_turn_0_to_180_exact': pre_turn_match,
            'paired_envs': plan['paired_envs'],
            'turn_schedule_alignment': t_diag.get('schedule_alignment'),
            'lateral_risk_false_positives_on_pass': fp_envs,
            'lateral_risk_true_positives_on_fail': tp_envs,
            'turn_heading_tracking': t_diag.get('heading_tracking'),
        }

        if not plan['paired_envs']:
            continue
        causal_dec = json.loads((t_case / 'causal_handback_decisions.json').read_text())
        diag_trace = t_case / 'diagnose/trace.npz'
        cont_trace = t_case / 'natural_early/trace.npz'
        cand_pfx = t_case / 'natural_early/candidate_handback_prefixes.json'
        with np.load(diag_trace, allow_pickle=False) as dz:
            d_env_cache = {int(e): extract_trajectory_envelope(dz, int(e)) for e in plan['paired_envs']}
            d_post = dz['post_root']
            d_org = dz['origins']
            d_init = dz['initial']
        for eid in plan['paired_envs']:
            info = plan['all_envs'][str(eid)]
            brow = info['baseline_row']
            s = int(info['start_early'])
            risk = int(info['risk_tick'])
            dm = d_env_cache[eid]
            n_b = int(dm['live_tick_count'])
            b_rdx = float(d_post[n_b - 1, eid, 0] - d_init[eid, 0])
            base_ok = bool(brow['passed'] and brow['survived'] and dm['final_progress_from_origin_m'] >= 4.0 and dm['max_lateral_from_initial_m'] <= 3.5 and b_rdx >= _min_rel_dx(terrain))
            exit_hits = np.flatnonzero((d_post[:n_b, eid, 0] - d_org[eid, 0]) >= 4.0)
            exit4 = int(exit_hits[0]) if len(exit_hits) > 0 else None
            regime = 'maintenance' if info['sample_category'] == 'maintenance' else ('post_exit_instability' if (exit4 is not None and risk > exit4) else 'in_tile_instability')
            ra_c = causal_dec[str(eid)]['H']
            arms = {}
            for ak, adir, ra in (
                ('natural_early', t_case / 'natural_early', None),
                ('ret60', t_case / 'ret60', 60),
                ('ret_causal', t_case / 'ret_causal', ra_c),
            ):
                if (adir / 'trace.npz').is_file():
                    arms[ak] = _evaluate_arm_on_disk(ak, adir, diag_trace, cont_trace, eid, s, terrain, base_ok, ra, diag_cand_pfx_file=cand_pfx)
            turn_rows.append({
                'condition': 'turn_vx055_yaw030',
                'seed': seed,
                'terrain': terrain,
                'env': int(eid),
                'sample_category': info['sample_category'],
                'spatial_regime': regime,
                'start_early': s,
                'risk_tick': risk,
                'baseline_endpoint_ok': base_ok,
                'baseline_row': brow,
                'causal_decision': causal_dec[str(eid)],
                'lateral_risk_diag': t_diag['lateral_risk_diag'][str(eid)],
                'arms': arms,
            })

    return {
        'straight_vx050': {
            'summary': _summarize_condition_arms(straight_rows, ['natural_early', 'ret20', 'ret60', 'ret_causal']),
            'rows': straight_rows,
        },
        'turn_vx055_yaw030': {
            'cases': turn_cases,
            'summary': _summarize_condition_arms(turn_rows, ['natural_early', 'ret60', 'ret_causal']),
            'rows': turn_rows,
        },
    }


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--r4-dev', type=Path, default=Path('/data/g1_stairs_work/il_r4_20261215/dev'))
    ap.add_argument('--r5-root', type=Path, default=Path('/data/g1_stairs_work/il_r5_20261215'))
    ap.add_argument('--out-json', type=Path, default=Path('/data/g1_stairs_work/il_r5_20261215/r5_handback_summary.json'))
    args = ap.parse_args()

    payload = compare_all_r5(args.r4_dev, args.r5_root)
    rendered = json.dumps(payload, indent=2, sort_keys=True) + '\n'
    args.out_json.write_text(rendered)
    print(f'WROTE {args.out_json}')


if __name__ == '__main__':
    main()
