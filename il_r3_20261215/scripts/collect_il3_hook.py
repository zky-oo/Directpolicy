"""Isolated R3 hook for eval_r2.py (`--r2-hook collect_il3_hook`) — leaves R2 original scripts untouched."""
from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
import re
import sys
from typing import Any

import numpy as np

R3_SCRIPTS = Path(__file__).resolve().parent
R2_SCRIPTS = Path('/data/g1_stairs_work/il_r2_20261215/scripts')
for _p in (R2_SCRIPTS, R3_SCRIPTS):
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


def _load_spec() -> dict[str, Any] | None:
    spec_env = os.environ.get('IL3_SPEC') or os.environ.get('IL2_SPEC')
    if not spec_env:
        return None
    return json.loads(Path(spec_env).read_text())


SPEC = _load_spec()
SHADOW_TEACHER = (SPEC['mode'] != 'anchor') if SPEC is not None else True


def r3_signature(meta: dict[str, Any], spec: dict[str, Any]) -> dict[str, Any]:
    return dict(
        baseline_sha256=BASELINE_SHA256,
        normalizer_sha256=NORMALIZER_SHA256,
        teacher_sha256=TEACHER_SHA256 if SHADOW_TEACHER else None,
        terrain=spec['terrain'],
        seed=spec['seed'],
        split=spec['split'],
        delay_physics_ticks=int(meta['delay_ticks']),
        onboard=bool(meta['onboard']),
        harness_source_sha256=str(meta['source_sha256']),
        hook_evaluator_sha256=sha256_file(R2_SCRIPTS / 'eval_r2.py'),
        collection_hook_sha256=sha256_file(Path(__file__)),
        r3_timing_sha256=sha256_file(R3_SCRIPTS / 'r3_timing.py'),
        run_parameters=spec['params'],
    )


def prefix_sha256_r3(trace: Any, eid: int, start: int, online_sha256: str) -> str:
    """Hash applied prehistory and the state/queue at the start of the handover tick."""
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


def verify_student_target_limits_r3(trace: Any) -> dict[str, Any]:
    """Read-only check mirroring collect_il2_online.verify_student_target_limits."""
    live = np.stack(trace.rows['live'])
    sources = np.stack(trace.rows['teacher_use'])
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


def verify_pre_handover_history_r3(trace: Any, eid: int, start: int, sampler_history: np.ndarray) -> dict[str, Any]:
    if start < PREHISTORY_TICKS or any(bool(trace.rows['teacher_use'][t][eid]) for t in range(start)):
        return {'ok': False, 'error': 'incomplete_student_only_prefix'}
    recorded_history = np.stack([row[eid] for row in trace.rows['last_target'][start - 9 : start + 1]])
    previous_student_targets = np.stack([row[eid] for row in trace.rows['target'][start - 10 : start]])
    if recorded_history.shape != (PREHISTORY_TICKS, 29) or previous_student_targets.shape != (PREHISTORY_TICKS, 29):
        return {'ok': False, 'error': f'unexpected_shape({recorded_history.shape})'}
    last_vs_target_ok = bool(np.array_equal(recorded_history, previous_student_targets))
    diff = float(np.max(np.abs(sampler_history - recorded_history)))
    sampler_ok = bool(np.allclose(sampler_history, recorded_history, atol=ACTION_ATOL_RAD, rtol=0.0))
    return {
        'ok': bool(last_vs_target_ok and sampler_ok),
        'last_vs_target_equal': last_vs_target_ok,
        'max_abs_diff_rad': round(diff, 6),
    }


def audit_branch_queue_29d(trace: Any, eid: int, start: int, window: RecoveryWindow) -> dict[str, Any]:
    """Audit 29-DoF teacher/physical queue & delay execution WITHOUT aborting the batch on mismatch."""
    delay_ticks = int(trace.meta['delay_ticks'])
    indices = list(trace.meta['diagnostic_joints'])
    limits = np.asarray(trace.meta['torque_limits'], dtype=np.float32).squeeze()
    tau_all = np.stack([v[eid][:, LOAD_JOINTS] for v in trace.rows['tau']]) / limits[list(LOAD_JOINTS)]
    targets = np.stack([v[eid] for v in trace.rows['target']])
    enqueued = np.stack([v[eid] for v in trace.rows['enqueued']])
    actual_delayed = np.stack([v[eid] for v in trace.rows['delayed_clamped']])
    raw_teacher = np.stack([v[eid] for v in trace.rows['teacher_raw']])
    raw_exec = np.stack([v[eid] for v in trace.rows['raw_exec']])
    label_inputs = dict(
        action_default_rad=trace.meta['default_q'][eid],
        action_scale=trace.meta['action_scales'],
        position_lower_rad=trace.meta['harness_lower'],
        position_upper_rad=trace.meta['harness_upper'],
    )
    raw_targets, clipped_targets = teacher_label(raw_teacher, *label_inputs.values())

    live_len = len(trace.rows['step'])
    stand = np.asarray(trace.meta['standing_target'], dtype=np.float32)
    if stand.ndim == 2:
        stand = stand[eid]
    lower = np.asarray(trace.meta['harness_lower'], dtype=np.float32)
    upper = np.asarray(trace.meta['harness_upper'], dtype=np.float32)

    max_raw_target_diff = 0.0
    max_target_enqueue_diff = 0.0
    max_clipped_enqueue_vs_delayed_diff = 0.0
    raw_exec_exact = True
    queue_before_mismatches = 0
    delayed_29d_mismatches = 0
    errors: list[str] = []

    for tick in range(start, live_len):
        if not trace.rows['live'][tick][eid]:
            break
        max_raw_target_diff = max(max_raw_target_diff, float(np.max(np.abs(raw_targets[tick] - targets[tick]))))
        max_target_enqueue_diff = max(max_target_enqueue_diff, float(np.max(np.abs(raw_targets[tick] - enqueued[tick]))))
        if not np.array_equal(raw_teacher[tick], raw_exec[tick]):
            raw_exec_exact = False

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
        diff_29 = float(np.max(np.abs(clipped_29 - actual_delayed[tick])))
        max_clipped_enqueue_vs_delayed_diff = max(max_clipped_enqueue_vs_delayed_diff, diff_29)
        if not np.array_equal(clipped_29, actual_delayed[tick]):
            delayed_29d_mismatches += 1

        try:
            window.capture_step(
                tick,
                bool(trace.rows['teacher_use'][tick][eid]),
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
            break

    max_pre_slew_delayed_diff = None
    primary_tail = HORIZON * SUBSTEPS + delay_ticks
    if len(window.desired_targets) != HORIZON:
        errors.append(f'incomplete_teacher_horizon(have={len(window.desired_targets)}, need={HORIZON})')
    else:
        applied_start = start * SUBSTEPS + delay_ticks
        applied_end = applied_start + HORIZON * SUBSTEPS
        if applied_end > actual_delayed.shape[0] * SUBSTEPS:
            errors.append(f'incomplete_queue_tail(need={applied_end}, have={actual_delayed.shape[0] * SUBSTEPS})')
        else:
            actual = actual_delayed.reshape(-1, 29)[applied_start:applied_end].reshape(HORIZON, SUBSTEPS, 29)
            labels = np.stack(window.desired_targets)
            max_pre_slew_delayed_diff = round(float(np.max(np.abs(labels[:, None, :] - actual))), 6)
            if not np.allclose(labels[:, None, :], actual, atol=ACTION_ATOL_RAD, rtol=0.0):
                errors.append(f'delayed_pre_slew_mismatch(max={max_pre_slew_delayed_diff})')

    if len(window.tau_ratios) * SUBSTEPS < primary_tail:
        errors.append(f'incomplete_delay_tail_substeps(have={len(window.tau_ratios) * SUBSTEPS}, need={primary_tail})')
    if max_raw_target_diff > ACTION_ATOL_RAD:
        errors.append(f'raw_target_diff={max_raw_target_diff:.6f}')
    if max_target_enqueue_diff > ACTION_ATOL_RAD:
        errors.append(f'target_enqueue_diff={max_target_enqueue_diff:.6f}')
    if not raw_exec_exact:
        errors.append('teacher_raw_vs_raw_exec_mismatch')
    if queue_before_mismatches > 0:
        errors.append(f'queue_before_mismatches={queue_before_mismatches}')
    if delayed_29d_mismatches > 0:
        errors.append(f'delayed_29d_mismatches={delayed_29d_mismatches}')

    # Compute standard RecoveryWindow saturation / dq / clipping checks without writing a second .npz
    tau_arr = np.asarray(window.tau_ratios, dtype=np.float32).reshape(-1, SUBSTEPS, len(LOAD_JOINTS)) if window.tau_ratios else np.zeros((0, SUBSTEPS, 6), dtype=np.float32)
    tau_flat = tau_arr.reshape(-1, len(LOAD_JOINTS))
    primary_tail = HORIZON * SUBSTEPS + delay_ticks
    knee = targets[:, [3, 9]]
    stop = start + (primary_tail + SUBSTEPS - 1) // SUBSTEPS
    rec_knee = knee[max(0, start - 4) : min(len(knee), stop)]
    ext = np.maximum(0.0, (rec_knee[:-4] - rec_knee[4:]).max(axis=0, initial=0.0)) if len(rec_knee) > 4 else np.zeros((2,), dtype=np.float32)

    req_dq = [window.observation_dq_histories[i] for i in range(HORIZON) if i in window.observation_dq_histories]
    dq = np.asarray(req_dq, dtype=np.float32).reshape(-1, 10, 29) if req_dq else np.zeros((0, 10, 29), dtype=np.float32)
    high_dq = np.abs(dq) > MAX_OBS_ABS_DQ_RAD_S

    def _summarize_sat(force: np.ndarray) -> dict[str, Any]:
        if len(force) == 0:
            return {'abs_run': [0] * 6, 'same_sign_run': [0] * 6}
        return dict(
            abs_run=longest_run(np.abs(force) >= 0.95).tolist(),
            same_sign_run=np.maximum(longest_run(force >= 0.95), longest_run(force <= -0.95)).tolist(),
        )

    sat_primary = _summarize_sat(tau_flat[:primary_tail])
    window_rejection = None
    if 0 not in window.observations or len(window.teacher_targets) != HORIZON:
        window_rejection = 'incomplete_online_input_or_teacher_action_window'
    elif len(dq) != HORIZON or high_dq.any():
        window_rejection = 'implausible_joint_velocity_history'
    elif len(tau_flat) < primary_tail:
        window_rejection = 'incomplete_delay_tail_substeps'
    elif max(sat_primary['abs_run']) >= SATURATION_SUBSTEPS:
        window_rejection = 'sustained_500hz_effort_saturation'
    elif float(np.max(ext)) >= 1.2:
        window_rejection = 'unphysical_knee_extension_spike'

    clip_info = None
    if len(window.teacher_targets) == HORIZON and len(window.desired_targets) == HORIZON:
        clip_info = clipping_summary(
            np.asarray(window.teacher_targets[:HORIZON]).reshape(-1, 29),
            np.asarray(window.desired_targets[:HORIZON]).reshape(-1, 29),
        )

    return {
        'queue_audit_ok': len(errors) == 0,
        'queue_errors': errors,
        'max_raw_target_diff_rad': round(max_raw_target_diff, 6),
        'max_target_enqueue_diff_rad': round(max_target_enqueue_diff, 6),
        'max_clipped_enqueue_vs_delayed_29d_rad': round(max_clipped_enqueue_vs_delayed_diff, 6),
        'max_pre_slew_vs_delayed_rad': max_pre_slew_delayed_diff,
        'raw_exec_exact': raw_exec_exact,
        'queue_before_mismatches': int(queue_before_mismatches),
        'delayed_29d_mismatches': int(delayed_29d_mismatches),
        'teacher_episode_ticks': int(len(tau_arr)),
        'reset_ticks': [int(x) for x in window.reset_ticks],
        'saturation_primary_tail': sat_primary,
        'max_four_tick_knee_extension_rad': [round(float(x), 6) for x in ext.tolist()],
        'window_rejection': window_rejection,
        'teacher_clipping': clip_info,
    }


class R3Collector:
    def __init__(self, args: Any, student: Any, online: Any, trace: Any) -> None:
        if SPEC is None:
            raise RuntimeError('IL3_SPEC / IL2_SPEC must point to spec.json during live run')
        self.args = args
        self.student = student
        self.online = online
        self.trace = trace
        self.mode = SPEC['mode']
        self.spec = SPEC

        if SPEC.get('split') != 'dev':
            raise ValueError(f"collect_il3_hook requires split='dev', got {SPEC.get('split')!r}")
        if args.seed not in DEV_SEED_TERRAIN or DEV_SEED_TERRAIN[args.seed] != args.terrain:
            raise ValueError(f'Seed {args.seed} / terrain {args.terrain} not in dev whitelist {DEV_SEED_TERRAIN}')
        if args.seed != SPEC['seed'] or args.terrain != SPEC['terrain']:
            raise ValueError('IL3 spec differs from evaluator seed/terrain')
        for k, v in SPEC['params'].items():
            if getattr(args, k) != v:
                raise ValueError(f'IL3 spec param mismatch for {k}: {getattr(args, k)} != {v}')
        if args.cfg_mode != 'off' or args.no_fuse or not args.noisy_depth or not args.r2_onboard or args.r2_return_after is not None:
            raise ValueError('R3 requires deterministic CFG off, depth fusion on, noisy depth on, onboard delay=8, no return_after')
        if int(args.delay_substeps) != 8:
            raise ValueError(f'R3 requires delay_substeps=8 (40ms), got {args.delay_substeps}')
        if sha256_file(args.checkpoint) != BASELINE_SHA256:
            raise ValueError('R3 requires frozen R5 checkpoint')
        if sha256_file(NORMALIZER) != NORMALIZER_SHA256:
            raise ValueError('R3 requires frozen R5 normalizer')
        if SHADOW_TEACHER and sha256_file(R5_DIR / 'teachers/accepted' / (args.terrain + '.pt')) != TEACHER_SHA256:
            raise ValueError('R3 requires accepted staircase teacher')

        norm_fields = json.loads(NORMALIZER.read_text())['fields']['state']
        self.dq_mean, self.dq_std = (np.asarray(norm_fields[k], dtype=np.float32)[JOINT_VELOCITY] for k in ('mean', 'std'))
        self.prev_target_mean, self.prev_target_std = (
            np.asarray(norm_fields[k], dtype=np.float32)[STUDENT_PREVIOUS_TARGET] for k in ('mean', 'std')
        )

        if self.mode == 'branch':
            if args.r2_mode != 'takeover':
                raise ValueError('R3 branch collection requires --r2-mode takeover')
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
            if args.r2_mode != 'student':
                raise ValueError('R3 diagnose must run pure student mode')
            self.windows = {}
        else:
            raise ValueError(f'Unsupported R3 mode: {self.mode!r}')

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

        meta = r3_signature(trace.meta, self.spec)
        student_limits = verify_student_target_limits_r3(trace)
        out_dir = Path(self.args.output)

        if self.mode == 'diagnose':
            def _pfx(eid: int, tick: int) -> str:
                return prefix_sha256_r3(trace, eid, tick, self.input_fingerprints[tick][eid])

            plan = select_paired_switches(trace.rows, trace.meta, rows, self.online_ticks, prefix_fn=_pfx)
            diag_payload = {
                'metadata': meta,
                'result': result,
                'student_target_limit_audit': student_limits,
                'paired_plan_summary': {
                    'paired_envs': plan['paired_envs'],
                    'switches_lead15': plan['switches_lead15'],
                    'switches_early': plan['switches_early'],
                },
                'all_envs': plan['all_envs'],
            }
            (out_dir / 'il3_diagnose.json').write_text(json.dumps(diag_payload, indent=2, sort_keys=True) + '\n')
            (out_dir / 'r3_paired_plan.json').write_text(json.dumps(plan, indent=2, sort_keys=True) + '\n')
            (out_dir / 'online_input_fingerprints.json').write_text(
                json.dumps({str(t): {str(e): h for e, h in d.items()} for t, d in sorted(self.input_fingerprints.items())})
            )
            (out_dir / 'switches_lead15.json').write_text(json.dumps(plan['switches_lead15'], indent=2, sort_keys=True) + '\n')
            (out_dir / 'switches_early.json').write_text(json.dumps(plan['switches_early'], indent=2, sort_keys=True) + '\n')
            return

        # Branch mode: retain ALL outcomes including prefix mismatch, failure, saturation, or missing data
        if self.diagnosis['metadata'] != meta:
            raise ValueError('Diagnosis and branch parameters or interpreter sources differ')

        manifest_windows: dict[str, Any] = {}
        branch_reports: dict[str, Any] = {}
        branches_arg: dict[int, dict[str, Any]] = {}

        for eid, window in sorted(self.windows.items()):
            start = int(window.start_tick)
            if start != int(trace.meta['start_switch'][eid]):
                raise ValueError(f'Switched at {trace.meta["start_switch"][eid]} != planned {start} for env {eid}')

            plan_entry = self.paired_plan['all_envs'][str(eid)]
            risk = int(plan_entry['risk_tick'])
            expected_prefix = plan_entry['prefixes'].get(str(start))
            row = dict(next(r for r in rows if int(r['env']) == eid))

            # Prefix check (NEVER abort batch if mismatch or missing)
            if start in self.input_fingerprints and eid in self.input_fingerprints[start]:
                branch_prefix = prefix_sha256_r3(trace, eid, start, self.input_fingerprints[start][eid])
            else:
                branch_prefix = None
            prefix_matched = bool(
                branch_prefix is not None
                and isinstance(expected_prefix, str)
                and re.fullmatch('[a-f0-9]{64}', branch_prefix)
                and branch_prefix == expected_prefix
            )

            # Truncated live post_root trajectory envelope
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

            # Pre-handover 10-tick history check
            if 0 in window.observations:
                sh = window.observations[0]['state'][:, STUDENT_PREVIOUS_TARGET]
                sh = sh * self.prev_target_std + self.prev_target_mean
                prehist_check = verify_pre_handover_history_r3(trace, eid, start, sh)
            else:
                prehist_check = {'ok': False, 'error': 'missing_window_observation_0'}

            # 29D queue + recovery checks
            queue_audit = audit_branch_queue_29d(trace, eid, start, window)

            # Determine rejection / diagnostic acceptance (diagnostic only!)
            rejection_reasons: list[str] = []
            if not prefix_matched:
                rejection_reasons.append('student_prefix_unmatched')
            if not row['passed'] or not row['survived'] or queue_audit['reset_ticks']:
                rejection_reasons.append('failed_or_reset_before_terminal')
            if final_prog is None or max_lat is None or final_prog < 4.0 or max_lat > 3.5:
                rejection_reasons.append('failed_final_tile_exit_or_lateral_envelope')
            if queue_audit['window_rejection'] is not None:
                rejection_reasons.append(str(queue_audit['window_rejection']))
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

            # Window 1: supervision window [start, start + 20)
            try:
                substep_w20 = audit_effective_substep_window(trace, eid, start_tick=start, horizon=HORIZON)
                w20_err = None
            except Exception as exc:
                substep_w20 = None
                w20_err = f'{type(exc).__name__}: {exc}'

            # Window 2: full risk-coverage window [start, min(live_ticks, risk + 22))
            try:
                substep_risk = audit_effective_substep_span(
                    trace,
                    eid,
                    sw_tick=start,
                    physical_end_tick_exclusive=risk + RISK_TAIL_TICKS,
                    horizon_label='start_to_risk_plus_22',
                )
                wrisk_err = None
            except Exception as exc:
                substep_risk = None
                wrisk_err = f'{type(exc).__name__}: {exc}'

            branch_reports[str(eid)] = {
                'env': eid,
                'sample_category': plan_entry['sample_category'],
                'risk_tick': risk,
                'start_tick': start,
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
                'prehistory_check': prehist_check,
                'queue_29d_audit': queue_audit,
                'diagnostic_accepted': accepted_diag,
                'rejection_reasons': rejection_reasons,
                'substep_window20': substep_w20,
                'substep_window20_error': w20_err,
                'substep_risk_span': substep_risk,
                'substep_risk_span_error': wrisk_err,
                'qualified_for_training': False,
                'qualification_status': 'pending_review',
            }

        il3_audit_payload = {
            'schema_version': 'il3_branch_audit.v1',
            'arm': self.spec.get('arm'),
            'metadata': meta,
            'result': result,
            'student_target_limit_audit': student_limits,
            'qualified_for_training': False,
            'qualification_status': 'pending_review',
            'branches': branch_reports,
        }
        (out_dir / 'il3_branch_audit.json').write_text(json.dumps(il3_audit_payload, indent=2, sort_keys=True) + '\n')

        manifest_compat = {'metadata': meta, 'windows': manifest_windows, 'result': result}
        (out_dir / 'il3_manifest.json').write_text(json.dumps(manifest_compat, indent=2, sort_keys=True) + '\n')

        substep_report = build_audited_branch_report(
            trace,
            branches=branches_arg,
            manifest=manifest_compat,
            compact_hook=bool(getattr(self.args, 'r2_compact_hook', False)),
            horizon=HORIZON,
            mode='branch',
        )
        (out_dir / 'il2_substep_audit.json').write_text(json.dumps(substep_report, indent=2) + '\n')


def make_hook(args: Any, student: Any, online: Any, trace: Any) -> R3Collector:
    return R3Collector(args, student, online, trace)
