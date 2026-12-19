"""Isolated R4 hook for eval_r2.py (`--r2-hook collect_il4_hook`): supports continuous takeover & `--r2-return-after 20` handback to R5."""
from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
import re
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

from audit_il2_substeps import audit_effective_substep_window
from collect_il2_audited import build_audited_branch_report, extract_trajectory_envelope
from collect_il2_windows import (
    ACTION_ATOL_RAD,
    BASELINE_SHA256,
    CONTROL_DT,
    HORIZON,
    JOINT_VELOCITY,
    LOAD_JOINTS,
    MAX_OBS_ABS_DQ_RAD_S,
    NORMALIZER_SHA256,
    OBSERVATION_SPEC,
    PHYSICS_DT,
    RecoveryWindow,
    SATURATION_SUBSTEPS,
    STUDENT_PREVIOUS_TARGET,
    SUBSTEPS,
    TEACHER_SHA256,
    clipping_summary,
    longest_run,
    sha256_file,
    teacher_label,
)
from r3_timing import (
    DEV_SEED_TERRAIN,
    PREHISTORY_TICKS,
    RISK_TAIL_TICKS,
    audit_effective_substep_span,
    select_paired_switches,
)

R5_DIR = Path('/data/g1_stairs_work/multiskill_20261206')
NORMALIZER = R5_DIR.parent / 'g1_hardware_dp_20261123/normalizer.json'
PREFIX_FIELDS = (
    'root', 'q', 'dq', 'command', 'student_command', 'student_raw', 'last_target', 'target',
    'raw_exec', 'enqueued', 'teacher_use', 'live', 'live_next', 'foot_force4', 'post_root',
)


def _enable_torch_determinism_if_loaded() -> bool:
    torch = sys.modules.get('torch')
    if torch is None:
        return False
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    torch.use_deterministic_algorithms(True, warn_only=True)
    return True


def _load_spec() -> dict[str, Any] | None:
    spec_env = os.environ.get('IL4_SPEC') or os.environ.get('IL3_SPEC')
    if not spec_env:
        return None
    return json.loads(Path(spec_env).read_text())


SPEC = _load_spec()
SHADOW_TEACHER = (SPEC['mode'] != 'anchor') if SPEC is not None else True


def r4_signature(meta: dict[str, Any], spec: dict[str, Any]) -> dict[str, Any]:
    return dict(
        baseline_sha256=BASELINE_SHA256,
        normalizer_sha256=NORMALIZER_SHA256,
        teacher_sha256=TEACHER_SHA256 if SHADOW_TEACHER else None,
        terrain=spec['terrain'],
        seed=spec['seed'],
        split=spec['split'],
        delay_physics_ticks=int(meta['delay_ticks']),
        onboard=bool(meta['onboard']),
        return_after=spec['params'].get('return_after'),
        harness_source_sha256=str(meta['source_sha256']),
        hook_evaluator_sha256=sha256_file(R2_SCRIPTS / 'eval_r2.py'),
        collection_hook_sha256=sha256_file(Path(__file__)),
        r3_timing_sha256=sha256_file(R3_SCRIPTS / 'r3_timing.py'),
        run_parameters=spec['params'],
    )


def prefix_sha256_r4(trace: Any, eid: int, start: int, online_sha256: str) -> str:
    """Hash applied prehistory and state/queue at the start of tick `start`."""
    digest = hashlib.sha256()
    digest.update(online_sha256.encode())
    for key in ('levels', 'columns', 'origins', 'initial'):
        digest.update(np.ascontiguousarray(trace.meta[key][eid]).tobytes())
    for key in PREFIX_FIELDS:
        digest.update(np.ascontiguousarray(np.stack([row[eid] for row in trace.rows[key][:start]])).tobytes())
    for key in ('root', 'q', 'dq', 'last_target', 'student_command', 'student_raw', 'foot_force4'):
        digest.update(np.ascontiguousarray(trace.rows[key][start][eid]).tobytes())
    digest.update(np.ascontiguousarray(trace.rows['queue_before'][start][:, eid]).tobytes())
    return digest.hexdigest()


def verify_student_target_limits_r4(trace: Any) -> dict[str, Any]:
    live = np.stack(trace.rows['live']).astype(bool)
    sources = np.stack(trace.rows['teacher_use']).astype(bool)
    student = np.stack(trace.rows['student_target'])
    student_enqueued = live & ~sources
    lower = np.asarray(trace.meta['harness_lower'], dtype=np.float32)
    upper = np.asarray(trace.meta['harness_upper'], dtype=np.float32)
    out_of_bounds = bool(
        np.any(student[live] < lower - ACTION_ATOL_RAD)
        or np.any(student[live] > upper + ACTION_ATOL_RAD)
        or not np.allclose(np.stack(trace.rows['enqueued'])[student_enqueued], student[student_enqueued], atol=ACTION_ATOL_RAD, rtol=0.0)
    )
    return dict(
        student_live_action_frames=int(student_enqueued.sum()),
        within_harness_limits_and_queue_parity=(not out_of_bounds),
        verified_bounds_count=int(live.sum()),
    )


def verify_mixed_history_at_tick(trace: Any, eid: int, tick: int, sampler_history: np.ndarray) -> dict[str, Any]:
    """Verify at `tick` that `last_target[tick-9:tick+1] == target[tick-10:tick] == sampler_history` (even across teacher->R5 handback)."""
    if tick < PREHISTORY_TICKS:
        return {'ok': False, 'error': f'tick_lt_{PREHISTORY_TICKS}'}
    recorded_history = np.stack([row[eid] for row in trace.rows['last_target'][tick - 9 : tick + 1]])
    previous_targets = np.stack([row[eid] for row in trace.rows['target'][tick - 10 : tick]])
    if recorded_history.shape != (PREHISTORY_TICKS, 29) or previous_targets.shape != (PREHISTORY_TICKS, 29):
        return {'ok': False, 'error': f'unexpected_shape({recorded_history.shape})'}
    last_vs_target_ok = bool(np.array_equal(recorded_history, previous_targets))
    diff = float(np.max(np.abs(sampler_history - recorded_history)))
    sampler_ok = bool(np.allclose(sampler_history, recorded_history, atol=ACTION_ATOL_RAD, rtol=0.0))
    return {
        'tick': int(tick),
        'ok': bool(last_vs_target_ok and sampler_ok),
        'last_vs_target_equal': last_vs_target_ok,
        'max_abs_diff_rad': round(diff, 6),
    }


def _safe_span_bounds(source: Any, eid: int, sw_tick: int, eff_start: int, eff_end_req: int, label: str) -> dict[str, Any]:
    """Audit 500 Hz metrics over explicit `[eff_start, min(live_end, eff_end_req))` substeps using audit_effective_substep_window."""
    try:
        delay_ticks = int(source.meta['delay_ticks']) if hasattr(source, 'meta') else int(source['delay_ticks'])
        live_arr = np.stack(source.rows['live'])[:, eid].astype(bool) if hasattr(source, 'rows') else np.asarray(source['live'][:, eid], dtype=bool)
        reset_arr = np.stack(source.rows['reset'])[:, eid].astype(bool) if hasattr(source, 'rows') else np.asarray(source['reset'][:, eid], dtype=bool)
        live_len = int(np.flatnonzero(~live_arr)[0]) if (~live_arr).any() else int(len(live_arr))
        if reset_arr[:live_len].any():
            live_len = min(live_len, int(np.flatnonzero(reset_arr[:live_len])[0]))

        capped_end = min(live_len * SUBSTEPS, int(eff_end_req))
        eff_horizon = (capped_end - eff_start) // SUBSTEPS
        req_horizon = (int(eff_end_req) - eff_start) // SUBSTEPS
        # Note: audit_effective_substep_window expects `start_tick` such that start_tick*10 + delay == eff_start
        if eff_start < delay_ticks or (eff_start - delay_ticks) % SUBSTEPS != 0:
            raise ValueError(f'Unaligned eff_start={eff_start} for delay={delay_ticks}')
        anchor_tick = (eff_start - delay_ticks) // SUBSTEPS
        if eff_horizon < 1 or not live_arr[anchor_tick]:
            raise ValueError(f'Insufficient live substeps for {label}: eff=[{eff_start}, {capped_end})')
        res = audit_effective_substep_window(source, eid=eid, start_tick=anchor_tick, horizon=eff_horizon, delay_ticks=delay_ticks)
        return {
            'ok': True,
            'error': None,
            'label': label,
            'range': res['effective_substep_range'],
            'truncated': bool(eff_horizon < req_horizon),
            'overall': res['overall'],
            'per_joint': res['per_joint'],
        }
    except Exception as exc:
        return {'ok': False, 'error': f'{type(exc).__name__}: {exc}', 'label': label, 'overall': None}


def audit_branch_queue_29d_r4(
    trace: Any,
    eid: int,
    start: int,
    window: RecoveryWindow,
    return_after: int | None,
    extra_obs_prev_targets: dict[int, np.ndarray],
) -> dict[str, Any]:
    """Mixed teacher->student 29D queue, FIFO delay, history, and handback milestone audit (never fakes teacher_use)."""
    delay_ticks = int(trace.meta['delay_ticks'])
    indices = list(trace.meta['diagnostic_joints'])
    limits = np.asarray(trace.meta['torque_limits'], dtype=np.float32).squeeze()
    tau_all = np.stack([v[eid][:, LOAD_JOINTS] for v in trace.rows['tau']]) / limits[list(LOAD_JOINTS)]
    targets = np.stack([v[eid] for v in trace.rows['target']])
    student_targets = np.stack([v[eid] for v in trace.rows['student_target']])
    enqueued = np.stack([v[eid] for v in trace.rows['enqueued']])
    actual_delayed = np.stack([v[eid] for v in trace.rows['delayed_clamped']])
    raw_teacher = np.stack([v[eid] for v in trace.rows['teacher_raw']])
    raw_exec = np.stack([v[eid] for v in trace.rows['raw_exec']])
    defaults = np.asarray(trace.meta['default_q'][eid], dtype=np.float32)
    scales = np.asarray(trace.meta['action_scales'], dtype=np.float32)
    stand = np.asarray(trace.meta['standing_target'], dtype=np.float32)
    if stand.ndim == 2:
        stand = stand[eid]
    lower = np.asarray(trace.meta['harness_lower'], dtype=np.float32)
    upper = np.asarray(trace.meta['harness_upper'], dtype=np.float32)

    raw_targets, clipped_targets = teacher_label(raw_teacher, defaults, scales, lower, upper)
    live_seq = np.stack(trace.rows['live'])[:, eid].astype(bool)
    live_len = int(np.flatnonzero(~live_seq)[0]) if (~live_seq).any() else int(len(live_seq))

    max_teacher_target_diff = 0.0
    max_student_target_diff = 0.0
    max_target_enqueue_diff = 0.0
    max_clipped_enqueue_vs_delayed_diff = 0.0
    raw_exec_mismatches = 0
    teacher_use_mismatches = 0
    queue_before_mismatches = 0
    delayed_29d_mismatches = 0
    teacher_ticks_observed = 0
    student_post_ticks_observed = 0
    errors: list[str] = []

    for tick in range(start, live_len):
        using_teacher = bool(trace.rows['teacher_use'][tick][eid])
        expected_using = True if (return_after is None or (tick - start) < int(return_after)) else False
        if using_teacher != expected_using:
            teacher_use_mismatches += 1

        max_target_enqueue_diff = max(max_target_enqueue_diff, float(np.max(np.abs(targets[tick] - enqueued[tick]))))
        if using_teacher:
            teacher_ticks_observed += 1
            max_teacher_target_diff = max(max_teacher_target_diff, float(np.max(np.abs(raw_targets[tick] - targets[tick]))))
            if not np.array_equal(raw_teacher[tick], raw_exec[tick]):
                raw_exec_mismatches += 1
        else:
            student_post_ticks_observed += 1
            max_student_target_diff = max(max_student_target_diff, float(np.max(np.abs(student_targets[tick] - targets[tick]))))
            expected_student_raw_exec = np.clip((student_targets[tick] - defaults) / scales, -100.0, 100.0).astype(np.float32)
            if not np.allclose(expected_student_raw_exec, raw_exec[tick], atol=ACTION_ATOL_RAD, rtol=0.0):
                raw_exec_mismatches += 1

        abs_sub = tick * SUBSTEPS
        before_ids = (np.arange(abs_sub - delay_ticks, abs_sub) // SUBSTEPS).astype(np.int32)
        expected_before = enqueued[np.maximum(before_ids, 0)][:, indices].copy()
        expected_before[before_ids < 0] = stand[indices]
        actual_before = np.asarray(trace.rows['queue_before'][tick][:, eid], dtype=np.float32)
        if not np.array_equal(expected_before, actual_before):
            queue_before_mismatches += 1

        source_ids = (np.arange(abs_sub - delay_ticks, abs_sub - delay_ticks + SUBSTEPS) // SUBSTEPS).astype(np.int32)
        selected = enqueued[np.maximum(source_ids, 0)].copy()
        selected[source_ids < 0] = stand
        clipped_29 = np.clip(selected, lower, upper)
        max_clipped_enqueue_vs_delayed_diff = max(
            max_clipped_enqueue_vs_delayed_diff,
            float(np.max(np.abs(clipped_29 - actual_delayed[tick]))),
        )
        if not np.array_equal(clipped_29, actual_delayed[tick]):
            delayed_29d_mismatches += 1

        # Only feed RecoveryWindow during `[start, start + HORIZON)` teacher window so `capture_step`
        # cleanly records the 20-tick takeover window without falsifying `teacher_use` afterwards!
        if (tick - start) < HORIZON and using_teacher:
            try:
                window.capture_step(
                    tick,
                    True,
                    raw_teacher[tick],
                    raw_targets[tick],
                    enqueued[tick],
                    clipped_targets[tick],
                    source_ids,
                    tau_all[tick],
                    bool(trace.rows['reset'][tick][eid]),
                )
            except Exception as exc:
                errors.append(f'capture_step({tick}): {type(exc).__name__}: {exc}')
        elif bool(trace.rows['reset'][tick][eid]):
            window.reset_ticks.append(tick)

    # Check `[s, s+20)` teacher enqueue & `[s+2, s+22)` teacher effective delay tail
    primary_tail = HORIZON * SUBSTEPS + delay_ticks
    max_pre_slew_delayed_diff = None
    if len(window.desired_targets) != HORIZON:
        errors.append(f'incomplete_teacher_horizon(have={len(window.desired_targets)}, need={HORIZON})')
    else:
        applied_start = start * SUBSTEPS + delay_ticks
        applied_end = applied_start + HORIZON * SUBSTEPS
        if applied_end > live_len * SUBSTEPS:
            errors.append(f'incomplete_queue_tail(need={applied_end}, have={live_len * SUBSTEPS})')
        else:
            actual = actual_delayed.reshape(-1, 29)[applied_start:applied_end].reshape(HORIZON, SUBSTEPS, 29)
            labels = np.stack(window.desired_targets)
            max_pre_slew_delayed_diff = round(float(np.max(np.abs(labels[:, None, :] - actual))), 6)
            if not np.allclose(labels[:, None, :], actual, atol=ACTION_ATOL_RAD, rtol=0.0):
                errors.append(f'delayed_pre_slew_mismatch(max={max_pre_slew_delayed_diff})')

    if len(window.tau_ratios) * SUBSTEPS < HORIZON * SUBSTEPS:
        errors.append(f'incomplete_takeover_tau_ticks(have={len(window.tau_ratios)}, need={HORIZON})')

    # Handback milestones for return_after (e.g. s+20 R5 target, s+22 R5 effective)
    handback_audit: dict[str, Any] | None = None
    if return_after is not None:
        hb_tick = start + int(return_after)
        eff_hb_tick = hb_tick + (delay_ticks // SUBSTEPS)
        s20_ok = bool(
            hb_tick < live_len
            and (not bool(trace.rows['teacher_use'][hb_tick][eid]))
            and np.allclose(targets[hb_tick], student_targets[hb_tick], atol=ACTION_ATOL_RAD, rtol=0.0)
            and np.allclose(enqueued[hb_tick], student_targets[hb_tick], atol=ACTION_ATOL_RAD, rtol=0.0)
        )
        mixed_hist_checks = {}
        required_mixed_ticks = [t for t in (hb_tick, hb_tick + 2, hb_tick + 5) if t < live_len]
        missing_mixed_ticks = []
        for chk_t in required_mixed_ticks:
            if chk_t in extra_obs_prev_targets:
                mixed_hist_checks[str(chk_t)] = verify_mixed_history_at_tick(trace, eid, chk_t, extra_obs_prev_targets[chk_t])
            else:
                missing_mixed_ticks.append(chk_t)
                mixed_hist_checks[str(chk_t)] = {'tick': int(chk_t), 'ok': False, 'error': 'missing_sampler_observation'}

        s22_diff = None
        s22_ok = False
        if eff_hb_tick < live_len and hb_tick < live_len:
            exp_s22 = np.clip(student_targets[hb_tick], lower, upper)
            s22_diff = round(float(np.max(np.abs(actual_delayed[eff_hb_tick] - exp_s22[None, :]))), 6)
            s22_ok = bool(np.allclose(actual_delayed[eff_hb_tick], exp_s22[None, :], atol=ACTION_ATOL_RAD, rtol=0.0))
        all_live_mixed_ok = bool(len(missing_mixed_ticks) == 0 and all(v.get('ok', False) for v in mixed_hist_checks.values()))
        handback_audit = {
            'handback_tick': hb_tick,
            'effective_handback_tick': eff_hb_tick,
            'teacher_ticks_in_window': int(sum(bool(trace.rows['teacher_use'][t][eid]) for t in range(start, min(live_len, hb_tick)))),
            'required_mixed_ticks': required_mixed_ticks,
            'missing_mixed_ticks': missing_mixed_ticks,
            's_plus_20_student_target_ok': s20_ok,
            's_plus_22_student_effective_ok': s22_ok,
            's_plus_22_max_abs_diff_rad': s22_diff,
            'mixed_history_checks': mixed_hist_checks,
            'all_live_mixed_history_ok': all_live_mixed_ok,
            'post_handback_live_ticks': max(0, live_len - hb_tick),
        }
        if hb_tick < live_len and not s20_ok:
            errors.append('s_plus_20_handback_routing_failed')
        if eff_hb_tick < live_len and not s22_ok:
            errors.append(f's_plus_22_effective_mismatch({s22_diff})')
        if not all_live_mixed_ok:
            errors.append('mixed_history_at_handback_mismatch')

    if teacher_use_mismatches > 0:
        errors.append(f'teacher_use_mismatches={teacher_use_mismatches}')
    if max_teacher_target_diff > ACTION_ATOL_RAD:
        errors.append(f'teacher_target_diff={max_teacher_target_diff:.6f}')
    if max_student_target_diff > ACTION_ATOL_RAD:
        errors.append(f'student_target_diff={max_student_target_diff:.6f}')
    if max_target_enqueue_diff > ACTION_ATOL_RAD:
        errors.append(f'target_enqueue_diff={max_target_enqueue_diff:.6f}')
    if raw_exec_mismatches > 0:
        errors.append(f'raw_exec_mismatches={raw_exec_mismatches}')
    if queue_before_mismatches > 0:
        errors.append(f'queue_before_mismatches={queue_before_mismatches}')
    if delayed_29d_mismatches > 0:
        errors.append(f'delayed_29d_mismatches={delayed_29d_mismatches}')

    # Sustained 500 Hz effort saturation matching R2/R3 `[s, s+22)` (`start*10` .. `start*10 + 220`),
    # PLUS separately report pure teacher-effective `[s+2, s+22)` (`[start*10+delay, (start+20)*10+delay)`).
    tau_start_sub = start * SUBSTEPS
    tau_end_sub = min(live_len * SUBSTEPS, tau_start_sub + primary_tail)
    tau_eff_start_sub = start * SUBSTEPS + delay_ticks
    tau_eff_end_sub = min(live_len * SUBSTEPS, (start + HORIZON) * SUBSTEPS + delay_ticks)
    limits_6 = np.asarray(trace.meta['torque_limits'], dtype=np.float32).squeeze()[list(LOAD_JOINTS)]
    tau_full_6 = (np.stack([v[eid][:, LOAD_JOINTS] for v in trace.rows['tau'][:live_len]]) / limits_6).reshape(-1, 6)
    tau_primary = tau_full_6[tau_start_sub:tau_end_sub]
    tau_teacher_eff = tau_full_6[tau_eff_start_sub:tau_eff_end_sub]

    def _summarize_sat(force: np.ndarray) -> dict[str, Any]:
        if len(force) == 0:
            return {'abs_run': [0] * 6, 'same_sign_run': [0] * 6}
        return dict(
            abs_run=longest_run(np.abs(force) >= 0.95).tolist(),
            same_sign_run=np.maximum(longest_run(force >= 0.95), longest_run(force <= -0.95)).tolist(),
        )

    sat_primary = _summarize_sat(tau_primary)
    sat_teacher_eff = _summarize_sat(tau_teacher_eff)
    knee = targets[:, [3, 9]]
    stop = start + (primary_tail + SUBSTEPS - 1) // SUBSTEPS
    rec_knee = knee[max(0, start - 4) : min(live_len, stop)]
    ext = np.maximum(0.0, (rec_knee[:-4] - rec_knee[4:]).max(axis=0, initial=0.0)) if len(rec_knee) > 4 else np.zeros((2,), dtype=np.float32)

    req_dq = [window.observation_dq_histories[i] for i in range(HORIZON) if i in window.observation_dq_histories]
    dq_hist = np.asarray(req_dq, dtype=np.float32).reshape(-1, 10, 29) if req_dq else np.zeros((0, 10, 29), dtype=np.float32)
    high_dq = np.abs(dq_hist) > MAX_OBS_ABS_DQ_RAD_S

    # Also split 50 Hz |dq| > 18 in [start-9, min(live_len, start+20)) cleanly into pre-switch vs post-switch
    dq_50hz = np.stack([v[eid] for v in trace.rows['dq'][:live_len]])
    jnames = [str(x) for x in trace.meta['joint_names']]
    hi_50hz_pre, hi_50hz_post = [], []
    for t_dq in range(max(0, start - 9), min(live_len, start + HORIZON)):
        row_dq = np.abs(dq_50hz[t_dq])
        if np.any(row_dq > MAX_OBS_ABS_DQ_RAD_S):
            for ji in np.flatnonzero(row_dq > MAX_OBS_ABS_DQ_RAD_S).tolist():
                item = {'tick': int(t_dq), 'joint': jnames[ji], 'dq_rad_s': round(float(dq_50hz[t_dq, ji]), 4)}
                (hi_50hz_pre if t_dq < start else hi_50hz_post).append(item)

    window_rejections: list[str] = []
    if 0 not in window.observations or len(window.teacher_targets) != HORIZON:
        window_rejections.append('incomplete_online_input_or_teacher_action_window')
    if len(tau_primary) < primary_tail:
        window_rejections.append('incomplete_delay_tail_substeps')
    if len(dq_hist) != HORIZON or high_dq.any():
        window_rejections.append('implausible_joint_velocity_history')
    if max(sat_primary['abs_run']) >= SATURATION_SUBSTEPS:
        window_rejections.append('sustained_500hz_effort_saturation')
    if float(np.max(ext)) >= 1.2:
        window_rejections.append('unphysical_knee_extension_spike')

    return {
        'queue_audit_ok': len(errors) == 0,
        'queue_errors': errors,
        'teacher_ticks_observed': int(teacher_ticks_observed),
        'student_post_ticks_observed': int(student_post_ticks_observed),
        'max_teacher_target_diff_rad': round(max_teacher_target_diff, 6),
        'max_student_target_diff_rad': round(max_student_target_diff, 6),
        'max_target_enqueue_diff_rad': round(max_target_enqueue_diff, 6),
        'max_clipped_enqueue_vs_delayed_29d_rad': round(max_clipped_enqueue_vs_delayed_diff, 6),
        'max_pre_slew_vs_delayed_rad': max_pre_slew_delayed_diff,
        'raw_exec_mismatches': int(raw_exec_mismatches),
        'teacher_use_mismatches': int(teacher_use_mismatches),
        'queue_before_mismatches': int(queue_before_mismatches),
        'delayed_29d_mismatches': int(delayed_29d_mismatches),
        'reset_ticks': [int(x) for x in window.reset_ticks],
        'saturation_primary_tail': sat_primary,
        'saturation_teacher_effective_s2_to_s22': sat_teacher_eff,
        'max_four_tick_knee_extension_rad': [round(float(x), 6) for x in ext.tolist()],
        'dq_50hz_gt_18_split': {'pre_switch': hi_50hz_pre, 'post_switch': hi_50hz_post},
        'window_rejection': window_rejections[0] if window_rejections else None,
        'all_window_rejections': window_rejections,
        'handback_audit': handback_audit,
        'teacher_clipping': (
            clipping_summary(
                np.asarray(window.teacher_targets[:HORIZON]).reshape(-1, 29),
                np.asarray(window.desired_targets[:HORIZON]).reshape(-1, 29),
            )
            if len(window.teacher_targets) == HORIZON and len(window.desired_targets) == HORIZON
            else None
        ),
    }


class R4Collector:
    def __init__(self, args: Any, student: Any, online: Any, trace: Any) -> None:
        if SPEC is None:
            raise RuntimeError('IL4_SPEC must point to spec.json during live R4 run')
        self.det_enabled = _enable_torch_determinism_if_loaded()
        self.args = args
        self.student = student
        self.online = online
        self.trace = trace
        self.mode = SPEC['mode']
        self.spec = SPEC
        self.return_after = args.r2_return_after

        if SPEC.get('split') != 'dev':
            raise ValueError(f"collect_il4_hook requires split='dev', got {SPEC.get('split')!r}")
        if args.seed not in DEV_SEED_TERRAIN or DEV_SEED_TERRAIN[args.seed] != args.terrain:
            raise ValueError(f'Seed {args.seed} / terrain {args.terrain} not in dev whitelist {DEV_SEED_TERRAIN}')
        if args.seed != SPEC['seed'] or args.terrain != SPEC['terrain']:
            raise ValueError('IL4 spec differs from evaluator seed/terrain')
        for k, v in SPEC['params'].items():
            if getattr(args, k if k != 'return_after' else 'r2_return_after') != v:
                raise ValueError(f'IL4 spec param mismatch for {k}: {getattr(args, k if k != "return_after" else "r2_return_after")} != {v}')
        if args.cfg_mode != 'off' or args.no_fuse or not args.noisy_depth or not args.r2_onboard:
            raise ValueError('R4 requires deterministic CFG off, depth fusion on, noisy depth on, onboard=True')
        if int(args.delay_substeps) != 8:
            raise ValueError(f'R4 requires delay_substeps=8 (40ms), got {args.delay_substeps}')
        if self.return_after not in (None, 20):
            raise ValueError(f'R4 allows return_after in (None, 20), got {self.return_after}')
        if sha256_file(args.checkpoint) != BASELINE_SHA256:
            raise ValueError('R4 requires frozen R5 checkpoint')
        if sha256_file(NORMALIZER) != NORMALIZER_SHA256:
            raise ValueError('R4 requires frozen R5 normalizer')
        if SHADOW_TEACHER and sha256_file(R5_DIR / 'teachers/accepted' / (args.terrain + '.pt')) != TEACHER_SHA256:
            raise ValueError('R4 requires accepted staircase teacher')

        norm_fields = json.loads(NORMALIZER.read_text())['fields']['state']
        self.dq_mean, self.dq_std = (np.asarray(norm_fields[k], dtype=np.float32)[JOINT_VELOCITY] for k in ('mean', 'std'))
        self.prev_target_mean, self.prev_target_std = (
            np.asarray(norm_fields[k], dtype=np.float32)[STUDENT_PREVIOUS_TARGET] for k in ('mean', 'std')
        )

        self.extra_obs_prev_targets: dict[int, dict[int, np.ndarray]] = {}
        if self.mode == 'branch':
            if args.r2_mode != 'takeover':
                raise ValueError('R4 branch collection requires --r2-mode takeover')
            self.diagnosis = json.loads(Path(SPEC['diagnosis']).read_text())
            self.paired_plan = json.loads(Path(SPEC['paired_plan']).read_text())
            self.planned = {int(k): int(v) for k, v in json.loads(args.r2_switch.read_text()).items()}
            self.windows = {
                eid: RecoveryWindow(tick, (5 * args.delay_substeps + 1) // 2)
                for eid, tick in self.planned.items()
            }
            trace.joints = list(range(29))
            trace.substep = np.full((*trace.substep.shape[:-1], len(trace.joints)), np.nan, dtype=np.float32)
        elif self.mode == 'diagnose':
            if args.r2_mode != 'student' or self.return_after is not None:
                raise ValueError('R4 diagnose must run pure student mode with return_after=None')
            self.windows = {}
        else:
            raise ValueError(f'Unsupported R4 mode: {self.mode!r}')

        self.online_ticks: set[int] = set()
        fp_eids = range(args.num_envs) if self.mode == 'diagnose' else self.windows
        self.input_digest = {int(eid): hashlib.sha256() for eid in fp_eids}
        self.input_fingerprints: dict[int, dict[int, str]] = {}
        self.base_denoise = student.sampler.denoise
        student.sampler.denoise = self._wrap_denoise(student)

    def _wrap_denoise(self, student: Any) -> Any:
        def denoise(obs: dict[str, Any], za: Any, zs: Any) -> Any:
            tick = round(student.now / CONTROL_DT)
            if abs(student.now - tick * CONTROL_DT) > 1e-6:
                raise ValueError('Student callback time is not on the control clock')
            self.online_ticks.add(int(tick))
            self._fingerprint_inputs(int(tick), obs)
            for eid, window in self.windows.items():
                window.capture_observation(int(tick), obs, eid)
                # Also record shadow student's previous_target history at handback ticks (s+20, s+22, s+25)
                off = int(tick) - window.start_tick
                if off in (20, 22, 25):
                    st_np = obs['state'][eid, :, STUDENT_PREVIOUS_TARGET].detach().cpu().numpy()
                    prev_rad = st_np * self.prev_target_std + self.prev_target_mean
                    self.extra_obs_prev_targets.setdefault(eid, {})[int(tick)] = prev_rad
            return self.base_denoise(obs, za, zs)

        return denoise

    def _fingerprint_inputs(self, tick: int, obs: dict[str, Any]) -> None:
        small = {k: obs[k].detach().cpu().numpy() for k in OBSERVATION_SPEC if k not in ('pointmap', 'depth_age')}
        fps: dict[int, str] = {}
        for eid, digest in self.input_digest.items():
            digest.update(tick.to_bytes(4, 'little'))
            for value in small.values():
                digest.update(np.ascontiguousarray(value[eid]).tobytes())
            pointmap = self.online.maps[eid]
            ages = self.online.ages[eid]
            digest.update(memoryview(np.ascontiguousarray(pointmap)))
            digest.update(memoryview(np.ascontiguousarray(ages)))
            fps[eid] = digest.hexdigest()
            if eid in self.windows:
                recovery = self.windows[eid]
                recovery.capture_dq_history(tick, small['state'][eid], self.dq_mean, self.dq_std)
                if tick == recovery.start_tick:
                    np.testing.assert_array_equal(pointmap, obs['pointmap'][eid].detach().cpu().numpy())
                    np.testing.assert_array_equal(ages, obs['depth_age'][eid].detach().cpu().numpy())
        self.input_fingerprints[tick] = fps

    def step(self, step: int, state114: np.ndarray, was_live: np.ndarray, **kwargs: Any) -> None:
        for eid, window in self.windows.items():
            offset = step - window.start_tick
            if not was_live[eid] or not 0 <= offset < window.target_horizon:
                continue
            observed = window.observation_dq_histories.get(offset)
            if observed is not None:
                np.testing.assert_allclose(observed[-1], state114[eid, JOINT_VELOCITY], rtol=0.0, atol=1.0e-5)

    def finish(self, rows: Any, result: dict[str, Any]) -> None:
        trace = self.trace
        if not np.isclose(trace.meta['dt'], CONTROL_DT) or not np.isclose(trace.meta['sim_dt'], PHYSICS_DT):
            raise ValueError('Wrong physics or control period')
        if tuple(trace.meta['diagnostic_joints']) != LOAD_JOINTS:
            raise ValueError('Wrong knee/ankle telemetry order')

        meta = r4_signature(trace.meta, self.spec)
        student_limits = verify_student_target_limits_r4(trace)
        out_dir = Path(self.args.output)

        if self.mode == 'diagnose':
            def _pfx(eid: int, tick: int) -> str:
                return prefix_sha256_r4(trace, eid, tick, self.input_fingerprints[tick][eid])

            plan = select_paired_switches(trace.rows, trace.meta, rows, self.online_ticks, prefix_fn=_pfx)
            diag_payload = {
                'metadata': meta,
                'deterministic_torch_enabled': self.det_enabled,
                'result': result,
                'student_target_limit_audit': student_limits,
                'paired_plan_summary': {
                    'paired_envs': plan['paired_envs'],
                    'switches_lead15': plan['switches_lead15'],
                    'switches_early': plan['switches_early'],
                },
                'all_envs': plan['all_envs'],
            }
            (out_dir / 'il4_diagnose.json').write_text(json.dumps(diag_payload, indent=2, sort_keys=True) + '\n')
            (out_dir / 'r4_paired_plan.json').write_text(json.dumps(plan, indent=2, sort_keys=True) + '\n')
            (out_dir / 'online_input_fingerprints.json').write_text(
                json.dumps({str(t): {str(e): h for e, h in d.items()} for t, d in sorted(self.input_fingerprints.items())})
            )
            (out_dir / 'switches_early.json').write_text(json.dumps(plan['switches_early'], indent=2, sort_keys=True) + '\n')
            return

        # Branch mode: check shared physics/seed/model metadata (allowing `return_after` / `arm` to vary cleanly!)
        dmeta = dict(self.diagnosis['metadata'])
        shared_keys = ('baseline_sha256', 'normalizer_sha256', 'teacher_sha256', 'terrain', 'seed', 'split', 'delay_physics_ticks', 'onboard', 'harness_source_sha256')
        for k in shared_keys:
            if dmeta.get(k) != meta.get(k):
                raise ValueError(f'Diagnosis vs branch mismatch on {k}: {dmeta.get(k)} != {meta.get(k)}')

        r3_ref_plan_path = Path('/data/g1_stairs_work/il_r3_20261215/dev') / f'{self.spec["terrain"]}_s{self.spec["seed"]}_d8/diagnose/r3_paired_plan.json'
        r3_ref_plan = json.loads(r3_ref_plan_path.read_text()) if r3_ref_plan_path.is_file() else None
        diag_dir = Path(SPEC['diagnosis']).parent
        diag_fps_path = diag_dir / 'online_input_fingerprints.json'
        diag_trace_path = diag_dir / 'trace.npz'
        diag_fps = None

        manifest_windows: dict[str, Any] = {}
        branch_reports: dict[str, Any] = {}
        branches_arg: dict[int, dict[str, Any]] = {}

        for eid, window in sorted(self.windows.items()):
            start = int(window.start_tick)
            if start != int(trace.meta['start_switch'][eid]):
                raise ValueError(f'Switched at {trace.meta["start_switch"][eid]} != planned {start} for env {eid}')

            plan_entry = self.paired_plan['all_envs'][str(eid)]
            r3_entry = (r3_ref_plan['all_envs'].get(str(eid)) if r3_ref_plan else None) or {}
            raw_risk = plan_entry.get('risk_tick')
            risk = int(raw_risk) if raw_risk is not None else int(r3_entry['risk_tick'])
            expected_prefix = (plan_entry.get('prefixes') or {}).get(str(start))
            if expected_prefix is None and diag_fps_path.is_file() and diag_trace_path.is_file():
                if diag_fps is None:
                    diag_fps = json.loads(diag_fps_path.read_text())
                fp_s = diag_fps.get(str(start), {}).get(str(eid))
                if fp_s:
                    with np.load(diag_trace_path, allow_pickle=False) as dz:
                        rows_d = {k: dz[k] for k in PREFIX_FIELDS + ('queue_before',)}
                        meta_d = {k: dz[k] for k in ('levels', 'columns', 'origins', 'initial')}
                    expected_prefix = prefix_sha256_r4(types.SimpleNamespace(rows=rows_d, meta=meta_d), eid, start, str(fp_s))
            row = dict(next(r for r in rows if int(r['env']) == eid))

            if start in self.input_fingerprints and eid in self.input_fingerprints[start]:
                branch_prefix = prefix_sha256_r4(trace, eid, start, self.input_fingerprints[start][eid])
            else:
                branch_prefix = None
            input_fp_at_s20 = self.input_fingerprints.get(start + HORIZON, {}).get(eid)
            prefix_s20 = (
                prefix_sha256_r4(trace, eid, start + HORIZON, input_fp_at_s20)
                if (input_fp_at_s20 is not None and start + HORIZON < len(trace.rows['step']))
                else None
            )
            prefix_matched = bool(
                branch_prefix is not None
                and isinstance(expected_prefix, str)
                and re.fullmatch('[a-f0-9]{64}', branch_prefix)
                and branch_prefix == expected_prefix
            )

            try:
                env_m = extract_trajectory_envelope(trace, eid)
                live_ticks = int(env_m['live_tick_count'])
                final_prog = float(env_m['final_progress_from_origin_m'])
                max_lat = float(env_m['max_lateral_from_initial_m'])
                env_err = None
            except Exception as exc:
                live_ticks = 0
                final_prog = None
                max_lat = None
                env_err = f'{type(exc).__name__}: {exc}'

            if 0 in window.observations:
                sh = window.observations[0]['state'][:, STUDENT_PREVIOUS_TARGET]
                sh = sh * self.prev_target_std + self.prev_target_mean
                prehist_check = verify_mixed_history_at_tick(trace, eid, start, sh)
            else:
                prehist_check = {'tick': start, 'ok': False, 'error': 'missing_window_observation_0'}

            queue_audit = audit_branch_queue_29d_r4(
                trace,
                eid,
                start,
                window,
                self.return_after,
                self.extra_obs_prev_targets.get(eid, {}),
            )

            rejection_reasons: list[str] = []
            if not prefix_matched:
                rejection_reasons.append('student_prefix_unmatched')
            if not row['passed'] or not row['survived'] or queue_audit['reset_ticks']:
                rejection_reasons.append('failed_or_reset_before_terminal')
            if final_prog is None or max_lat is None or final_prog < 4.0 or max_lat > 3.5:
                rejection_reasons.append('failed_final_tile_exit_or_lateral_envelope')
            for wr in queue_audit['all_window_rejections']:
                if wr not in rejection_reasons:
                    rejection_reasons.append(wr)
            if not queue_audit['queue_audit_ok']:
                rejection_reasons.append('queue_29d_audit_failed')
            if not prehist_check.get('ok', False):
                rejection_reasons.append('pre_handover_history_mismatch')

            accepted_diag = len(rejection_reasons) == 0
            manifest_windows[str(eid)] = {
                'accepted': accepted_diag,
                'rejection': None if accepted_diag else rejection_reasons[0],
                'all_rejection_reasons': rejection_reasons,
                'sample_category': plan_entry['sample_category'],
                'start_tick': start,
                'risk_tick': risk,
            }
            branches_arg[eid] = {'start_tick': start, 'kind': plan_entry['sample_category']}

            # Multi-span 500 Hz audits:
            # 1) [s+2, s+22) (takeover effective 200 substeps)
            delay_t = int(trace.meta['delay_ticks'])
            eff_s2 = start * SUBSTEPS + delay_t
            eff_s22 = (start + HORIZON) * SUBSTEPS + delay_t
            substep_w20 = _safe_span_bounds(trace, eid, start, eff_s2, eff_s22, 'takeover_s2_to_s22')
            substep_risk = _safe_span_bounds(trace, eid, start, eff_s2, (risk + RISK_TAIL_TICKS) * SUBSTEPS, 's2_to_risk_plus_22')
            # 2) Post-handback boundary & 10 ticks: `[ (s+22)*10 - 10, (s+32)*10 )` + boundary jump at `eff_s22 - 1 -> eff_s22`
            substep_handback_10 = _safe_span_bounds(trace, eid, start, eff_s22, eff_s22 + 10 * SUBSTEPS, 'post_handback_10ticks')
            substep_post_full = _safe_span_bounds(trace, eid, start, eff_s22, live_ticks * SUBSTEPS, 'post_handback_to_end')

            # Exact s+22 boundary jump check across 6 load joints (`eff_s22 - 1 -> eff_s22`)
            hb_boundary = None
            if eff_s22 > 0 and eff_s22 < live_ticks * SUBSTEPS:
                sent_6 = np.stack([v[eid][:, LOAD_JOINTS] for v in trace.rows['sent_target'][:live_ticks]]).reshape(-1, 6)
                rate_6 = np.stack([v[eid][:, LOAD_JOINTS] for v in trace.rows['rate_target'][:live_ticks]]).reshape(-1, 6)
                hb_delta = np.abs(sent_6[eff_s22] - sent_6[eff_s22 - 1])
                hb_proj = np.abs(sent_6[eff_s22] - rate_6[eff_s22])
                hb_boundary = {
                    'substep_idx': int(eff_s22),
                    'tick': int(eff_s22 // SUBSTEPS),
                    'max_abs_delta_sent_at_s22_rad': round(float(hb_delta.max()), 6),
                    'max_abs_sent_minus_rate_at_s22_rad': round(float(hb_proj.max()), 6),
                }

            branch_reports[str(eid)] = {
                'env': eid,
                'sample_category': plan_entry['sample_category'],
                'risk_tick': risk,
                'start_tick': start,
                'return_after': self.return_after,
                'arm': self.spec.get('arm'),
                'baseline_row': plan_entry['baseline_row'],
                'branch_row': row,
                'live_tick_count': live_ticks,
                'final_progress_from_origin_m': final_prog,
                'max_lateral_from_initial_m': max_lat,
                'envelope_error': env_err,
                'prefix_matched': prefix_matched,
                'diagnostic_prefix_sha256': expected_prefix,
                'branch_prefix_sha256': branch_prefix,
                'input_fingerprint_at_s20': input_fp_at_s20,
                'prefix_sha256_at_s20': prefix_s20,
                'prehistory_check': prehist_check,
                'queue_29d_audit': queue_audit,
                'diagnostic_accepted': accepted_diag,
                'rejection_reasons': rejection_reasons,
                'substep_takeover_s2_to_s22': substep_w20,
                'substep_to_risk_plus_22': substep_risk,
                'substep_post_handback_10ticks': substep_handback_10,
                'substep_post_handback_full': substep_post_full,
                's22_boundary_jump': hb_boundary,
                'qualified_for_training': False,
                'qualification_status': 'pending_review',
            }

        il4_audit_payload = {
            'schema_version': 'il4_branch_audit.v1',
            'arm': self.spec.get('arm'),
            'return_after': self.return_after,
            'deterministic_torch_enabled': self.det_enabled,
            'metadata': meta,
            'result': result,
            'student_target_limit_audit': student_limits,
            'qualified_for_training': False,
            'qualification_status': 'pending_review',
            'branches': branch_reports,
        }
        (out_dir / 'il4_branch_audit.json').write_text(json.dumps(il4_audit_payload, indent=2, sort_keys=True) + '\n')

        manifest_compat = {'metadata': meta, 'windows': manifest_windows, 'result': result}
        (out_dir / 'il4_manifest.json').write_text(json.dumps(manifest_compat, indent=2, sort_keys=True) + '\n')

        substep_report = build_audited_branch_report(
            trace,
            branches=branches_arg,
            manifest=manifest_compat,
            compact_hook=bool(getattr(self.args, 'r2_compact_hook', False)),
            horizon=HORIZON,
            mode='branch',
        )
        (out_dir / 'il2_substep_audit.json').write_text(json.dumps(substep_report, indent=2) + '\n')


def make_hook(args: Any, student: Any, online: Any, trace: Any) -> R4Collector:
    return R4Collector(args, student, online, trace)
