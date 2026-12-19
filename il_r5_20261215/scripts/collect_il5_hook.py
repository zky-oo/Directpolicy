"""Isolated R5 hook (`collect_il5_hook`): supports diagnose (with lateral diagnostics), continuous teacher (all-tick fps), and variable-H / timeout handback."""
from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
import sys
import types
from typing import Any

import numpy as np

R5_SCRIPTS = Path(__file__).resolve().parent
R4_SCRIPTS = Path('/data/g1_stairs_work/il_r4_20261215/scripts')
R3_SCRIPTS = Path('/data/g1_stairs_work/il_r3_20261215/scripts')
R2_SCRIPTS = Path('/data/g1_stairs_work/il_r2_20261215/scripts')
for _p in (R2_SCRIPTS, R3_SCRIPTS, R4_SCRIPTS, R5_SCRIPTS):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

from collect_il2_audited import extract_trajectory_envelope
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
    STUDENT_PREVIOUS_TARGET,
    SUBSTEPS,
    TEACHER_SHA256,
    sha256_file,
    teacher_label,
)
from collect_il4_hook import PREFIX_FIELDS, prefix_sha256_r4, verify_mixed_history_at_tick, verify_student_target_limits_r4
from r3_timing import DEV_SEED_TERRAIN, PREHISTORY_TICKS, select_paired_switches
from r5_core import (
    audit_handback_full_r5,
    build_r5_schedule,
    compute_heading_tracking,
    detect_lateral_risk_diag,
    verify_schedule_alignment,
)

R5_REF_DIR = Path('/data/g1_stairs_work/multiskill_20261206')
NORMALIZER = R5_REF_DIR.parent / 'g1_hardware_dp_20261123/normalizer.json'


def _load_spec() -> dict[str, Any] | None:
    spec_env = os.environ.get('IL5_SPEC')
    if not spec_env:
        return None
    return json.loads(Path(spec_env).read_text())


SPEC = _load_spec()
SHADOW_TEACHER = (SPEC['mode'] != 'anchor') if SPEC is not None else True


def _enable_torch_determinism_if_loaded() -> bool:
    torch = sys.modules.get('torch')
    if torch is None:
        return False
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    torch.use_deterministic_algorithms(True, warn_only=True)
    return True


def r5_signature(meta: dict[str, Any], spec: dict[str, Any]) -> dict[str, Any]:
    return dict(
        baseline_sha256=BASELINE_SHA256,
        normalizer_sha256=NORMALIZER_SHA256,
        teacher_sha256=TEACHER_SHA256 if SHADOW_TEACHER else None,
        terrain=spec['terrain'],
        seed=spec['seed'],
        split=spec['split'],
        condition=spec.get('condition'),
        arm=spec.get('arm'),
        delay_physics_ticks=int(meta['delay_ticks']),
        onboard=bool(meta['onboard']),
        cmd_schedule_mode=meta.get('cmd_schedule_mode', 'default'),
        return_after_map=spec.get('return_after_map'),
        harness_source_sha256=str(meta['source_sha256']),
        eval_r2_sha256=sha256_file(R2_SCRIPTS / 'eval_r2.py'),
        run_eval_r5_sha256=sha256_file(R5_SCRIPTS / 'run_eval_r5.py'),
        collection_hook_sha256=sha256_file(Path(__file__)),
        r5_core_sha256=sha256_file(R5_SCRIPTS / 'r5_core.py'),
        run_parameters=spec['params'],
    )


def _trace_as_npz_dict(trace: Any) -> dict[str, Any]:
    d = {k: np.stack(v) for k, v in trace.rows.items()}
    for mk, mv in trace.meta.items():
        d[mk] = mv
    return d


def audit_branch_queue_29d_r5(
    trace: Any,
    eid: int,
    start: int,
    return_after: int | None,
    extra_obs_prev_targets: dict[int, np.ndarray],
) -> dict[str, Any]:
    """Verify full variable-H `[s, s+H)` teacher queue/delayed parity, timeout teacher retention, and `[hb, hb+2, hb+5]` mixed history."""
    delay_ticks = int(trace.meta['delay_ticks'])
    d50 = (delay_ticks + SUBSTEPS - 1) // SUBSTEPS
    indices = list(trace.meta['diagnostic_joints'])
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
    reset_ticks = [t for t in range(start, live_len) if bool(trace.rows['reset'][t][eid])]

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
            exp_raw_exec = np.clip((student_targets[tick] - defaults) / scales, -100.0, 100.0).astype(np.float32)
            if not np.allclose(exp_raw_exec, raw_exec[tick], atol=ACTION_ATOL_RAD, rtol=0.0):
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

    # Verify full teacher effective delay parity across ALL teacher ticks `[s, min(live_len, hb_or_live))`
    if return_after is not None:
        exp_teacher_end = start + int(return_after)
        teacher_window_len = max(0, min(live_len, exp_teacher_end) - start)
        applied_start = start * SUBSTEPS + delay_ticks
        applied_end = applied_start + teacher_window_len * SUBSTEPS
        max_teacher_delayed_diff = None
        if live_len < start + int(return_after):
            errors.append(f'incomplete_teacher_horizon(live={live_len}, need={start + int(return_after)})')
        elif applied_end > live_len * SUBSTEPS:
            errors.append(f'incomplete_teacher_delay_tail(need={applied_end}, have={live_len * SUBSTEPS})')
        else:
            actual = actual_delayed.reshape(-1, 29)[applied_start:applied_end].reshape(teacher_window_len, SUBSTEPS, 29)
            expected_t = clipped_targets[start : start + teacher_window_len]
            max_teacher_delayed_diff = round(float(np.max(np.abs(expected_t[:, None, :] - actual))), 6)
            if not np.allclose(expected_t[:, None, :], actual, atol=ACTION_ATOL_RAD, rtol=0.0):
                errors.append(f'teacher_full_horizon_delayed_mismatch(max={max_teacher_delayed_diff})')
    else:
        teacher_window_len = max(0, live_len - start)
        max_teacher_delayed_diff = None
        if teacher_window_len > d50:
            applied_start = start * SUBSTEPS + delay_ticks
            applied_end = live_len * SUBSTEPS
            n_cmp = (applied_end - applied_start) // SUBSTEPS
            actual = actual_delayed.reshape(-1, 29)[applied_start : applied_start + n_cmp * SUBSTEPS].reshape(n_cmp, SUBSTEPS, 29)
            expected_t = clipped_targets[start : start + n_cmp]
            max_teacher_delayed_diff = round(float(np.max(np.abs(expected_t[:, None, :] - actual))), 6)
            if not np.allclose(expected_t[:, None, :], actual, atol=ACTION_ATOL_RAD, rtol=0.0):
                errors.append(f'teacher_continuous_delayed_mismatch(max={max_teacher_delayed_diff})')

    handback_audit: dict[str, Any] | None = None
    if return_after is not None:
        hb_tick = start + int(return_after)
        eff_hb_tick = hb_tick + d50
        s_hb_ok = bool(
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

        s_eff_diff = None
        s_eff_ok = False
        if eff_hb_tick < live_len and hb_tick < live_len:
            exp_eff = np.clip(student_targets[hb_tick], lower, upper)
            s_eff_diff = round(float(np.max(np.abs(actual_delayed[eff_hb_tick] - exp_eff[None, :]))), 6)
            s_eff_ok = bool(np.allclose(actual_delayed[eff_hb_tick], exp_eff[None, :], atol=ACTION_ATOL_RAD, rtol=0.0))
        all_live_mixed_ok = bool(len(missing_mixed_ticks) == 0 and all(v.get('ok', False) for v in mixed_hist_checks.values()))
        handback_audit = {
            'handback_tick': hb_tick,
            'effective_handback_tick': eff_hb_tick,
            'teacher_ticks_in_window': int(sum(bool(trace.rows['teacher_use'][t][eid]) for t in range(start, min(live_len, hb_tick)))),
            'required_mixed_ticks': required_mixed_ticks,
            'missing_mixed_ticks': missing_mixed_ticks,
            'hb_student_target_ok': s_hb_ok,
            'hb_eff_student_effective_ok': s_eff_ok,
            'hb_eff_max_abs_diff_rad': s_eff_diff,
            'mixed_history_checks': mixed_hist_checks,
            'all_live_mixed_history_ok': all_live_mixed_ok,
            'post_handback_live_ticks': max(0, live_len - hb_tick),
        }
        if hb_tick < live_len and not s_hb_ok:
            errors.append('hb_handback_routing_failed')
        if eff_hb_tick < live_len and not s_eff_ok:
            errors.append(f'hb_eff_mismatch({s_eff_diff})')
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

    return {
        'queue_audit_ok': len(errors) == 0,
        'queue_errors': errors,
        'teacher_ticks_observed': int(teacher_ticks_observed),
        'student_post_ticks_observed': int(student_post_ticks_observed),
        'max_teacher_target_diff_rad': round(max_teacher_target_diff, 6),
        'max_student_target_diff_rad': round(max_student_target_diff, 6),
        'max_target_enqueue_diff_rad': round(max_target_enqueue_diff, 6),
        'max_clipped_enqueue_vs_delayed_29d_rad': round(max_clipped_enqueue_vs_delayed_diff, 6),
        'max_teacher_full_horizon_delayed_diff_rad': max_teacher_delayed_diff,
        'raw_exec_mismatches': int(raw_exec_mismatches),
        'teacher_use_mismatches': int(teacher_use_mismatches),
        'queue_before_mismatches': int(queue_before_mismatches),
        'delayed_29d_mismatches': int(delayed_29d_mismatches),
        'reset_ticks': [int(x) for x in reset_ticks],
        'handback_audit': handback_audit,
    }


class R5Collector:
    def __init__(self, args: Any, student: Any, online: Any, trace: Any) -> None:
        if SPEC is None:
            raise RuntimeError('IL5_SPEC must point to spec.json during live R5 run')
        self.det_enabled = _enable_torch_determinism_if_loaded()
        self.args = args
        self.student = student
        self.online = online
        self.trace = trace
        self.spec = SPEC
        self.mode = SPEC['mode']

        if SPEC.get('split') != 'dev':
            raise ValueError(f"collect_il5_hook requires split='dev', got {SPEC.get('split')!r}")
        if args.seed not in DEV_SEED_TERRAIN or DEV_SEED_TERRAIN[args.seed] != args.terrain:
            raise ValueError(f'Seed {args.seed} / terrain {args.terrain} not in dev whitelist')
        if args.cfg_mode != 'off' or args.no_fuse or not args.noisy_depth or not args.r2_onboard:
            raise ValueError('R5 requires deterministic CFG off, fusion on, noisy depth on, onboard=True')
        if int(args.delay_substeps) != 8:
            raise ValueError(f'R5 requires delay_substeps=8 (40ms), got {args.delay_substeps}')
        if sha256_file(args.checkpoint) != BASELINE_SHA256:
            raise ValueError('R5 requires frozen R5 checkpoint')
        if sha256_file(NORMALIZER) != NORMALIZER_SHA256:
            raise ValueError('R5 requires frozen R5 normalizer')
        if SHADOW_TEACHER and sha256_file(R5_REF_DIR / 'teachers/accepted' / (args.terrain + '.pt')) != TEACHER_SHA256:
            raise ValueError('R5 requires accepted staircase teacher')

        norm_fields = json.loads(NORMALIZER.read_text())['fields']['state']
        self.dq_mean, self.dq_std = (np.asarray(norm_fields[k], dtype=np.float32)[JOINT_VELOCITY] for k in ('mean', 'std'))
        self.prev_target_mean, self.prev_target_std = (
            np.asarray(norm_fields[k], dtype=np.float32)[STUDENT_PREVIOUS_TARGET] for k in ('mean', 'std')
        )

        self.return_after_map: dict[int, int | None] = {}
        raw_ra_map = SPEC.get('return_after_map')
        if raw_ra_map is not None:
            self.return_after_map = {int(k): (None if v is None else int(v)) for k, v in raw_ra_map.items()}
        elif getattr(args, 'r5_return_after_map', None) is not None:
            raw_ra = json.loads(args.r5_return_after_map.read_text())
            self.return_after_map = {int(k): (None if v is None else int(v)) for k, v in raw_ra.items()}
        elif args.r2_return_after is not None:
            self.return_after_map = {e: int(args.r2_return_after) for e in range(args.num_envs)}

        self.extra_obs_prev_targets: dict[int, dict[int, np.ndarray]] = {}
        if self.mode == 'branch':
            if args.r2_mode != 'takeover':
                raise ValueError('R5 branch collection requires --r2-mode takeover')
            self.diagnosis = json.loads(Path(SPEC['diagnosis']).read_text())
            self.paired_plan = json.loads(Path(SPEC['paired_plan']).read_text())
            self.planned = {int(k): int(v) for k, v in json.loads(args.r2_switch.read_text()).items()}
            self.windows = {eid: RecoveryWindow(tick, (5 * args.delay_substeps + 1) // 2) for eid, tick in self.planned.items()}
            trace.joints = list(range(29))
            trace.substep = np.full((*trace.substep.shape[:-1], len(trace.joints)), np.nan, dtype=np.float32)
        elif self.mode == 'diagnose':
            if args.r2_mode != 'student':
                raise ValueError('R5 diagnose must run pure student mode')
            self.windows = {}
        else:
            raise ValueError(f'Unsupported R5 mode: {self.mode!r}')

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
                ra_e = self.return_after_map.get(eid)
                if ra_e is not None:
                    off = int(tick) - window.start_tick
                    if off in (int(ra_e), int(ra_e) + 2, int(ra_e) + 5):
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
        self.input_fingerprints[tick] = fps

    def step(self, step: int, state114: np.ndarray, was_live: np.ndarray, **kwargs: Any) -> None:
        pass

    def finish(self, rows: Any, result: dict[str, Any]) -> None:
        trace = self.trace
        if not np.isclose(trace.meta['dt'], CONTROL_DT) or not np.isclose(trace.meta['sim_dt'], PHYSICS_DT):
            raise ValueError('Wrong physics or control period')
        if tuple(trace.meta['diagnostic_joints']) != LOAD_JOINTS:
            raise ValueError('Wrong knee/ankle telemetry order')

        meta = r5_signature(trace.meta, self.spec)
        student_limits = verify_student_target_limits_r4(trace)
        out_dir = Path(self.args.output)
        npz_like = _trace_as_npz_dict(trace)
        sched_mode = str(trace.meta.get('cmd_schedule_mode', 'default'))
        schedule_alignment: dict[str, Any] | None = None
        if sched_mode != 'default':
            exp_sched, sched_meta = build_r5_schedule(sched_mode, self.args.num_envs, len(npz_like['live']), float(trace.meta['dt']))
            schedule_alignment = {**verify_schedule_alignment(npz_like, exp_sched), **sched_meta}

        if self.mode == 'diagnose':
            def _pfx(eid: int, tick: int) -> str:
                return prefix_sha256_r4(trace, eid, tick, self.input_fingerprints[tick][eid])

            plan = select_paired_switches(trace.rows, trace.meta, rows, self.online_ticks, prefix_fn=_pfx)
            lat_diag = {}
            head_diag = {}
            for r in result['rows']:
                eid = int(r['env'])
                einfo = plan['all_envs'].get(str(eid), {})
                lat_diag[str(eid)] = detect_lateral_risk_diag(npz_like, eid, einfo.get('risk_tick'), threshold_m_s=0.50, window=10)
                head_diag[str(eid)] = compute_heading_tracking(npz_like, eid)

            diag_payload = {
                'metadata': meta,
                'deterministic_torch_enabled': self.det_enabled,
                'result': result,
                'schedule_alignment': schedule_alignment,
                'student_target_limit_audit': student_limits,
                'paired_plan_summary': {
                    'paired_envs': plan['paired_envs'],
                    'switches_lead15': plan['switches_lead15'],
                    'switches_early': plan['switches_early'],
                },
                'lateral_risk_diag': lat_diag,
                'heading_tracking': head_diag,
                'all_envs': plan['all_envs'],
            }
            (out_dir / 'il5_diagnose.json').write_text(json.dumps(diag_payload, indent=2, sort_keys=True) + '\n')
            (out_dir / 'r5_paired_plan.json').write_text(
                json.dumps(
                    {
                        'paired_envs': plan['paired_envs'],
                        'switches_lead15': plan['switches_lead15'],
                        'switches_early': plan['switches_early'],
                        'all_envs': plan['all_envs'],
                    },
                    indent=2,
                    sort_keys=True,
                )
                + '\n'
            )
            (out_dir / 'switches_early.json').write_text(json.dumps(plan['switches_early'], indent=2, sort_keys=True) + '\n')
            (out_dir / 'online_input_fingerprints.json').write_text(
                json.dumps({str(t): {str(e): h for e, h in m.items()} for t, m in self.input_fingerprints.items()}, indent=2, sort_keys=True) + '\n'
            )
            return

        # Branch mode: save complete input fingerprints (essential on new continuous teacher runs so every candidate t_hb is covered!)
        (out_dir / 'online_input_fingerprints.json').write_text(
            json.dumps({str(t): {str(e): h for e, h in m.items()} for t, m in self.input_fingerprints.items()}, indent=2, sort_keys=True) + '\n'
        )
        # Also save per-candidate prefix_sha256 for `[s+20..s+100]` when continuous teacher (`arm == 'natural_early'`)
        cand_pfx_map: dict[str, dict[str, str]] = {}
        rows_by_env = {int(r['env']): r for r in result['rows']}
        branch_reports: dict[str, Any] = {}
        manifest_windows: dict[str, Any] = {}

        for eid, start in self.planned.items():
            row = rows_by_env[eid]
            plan_entry = self.paired_plan['all_envs'][str(eid)]
            expected_prefix = plan_entry['prefixes'][str(start)]
            fp_at_s = self.input_fingerprints.get(start, {}).get(eid)
            branch_prefix = prefix_sha256_r4(trace, eid, start, fp_at_s) if fp_at_s else None
            prefix_matched = bool(branch_prefix == expected_prefix)

            ra_e = self.return_after_map.get(eid)
            hb_tick = (start + int(ra_e)) if ra_e is not None else None
            live_ticks = int(extract_trajectory_envelope_safe(npz_like, eid)['live_tick_count'])
            env_m = extract_trajectory_envelope(npz_like, eid)
            final_prog = float(env_m['final_progress_from_origin_m'])
            max_lat = float(env_m['max_lateral_from_initial_m'])

            fp_at_hb = self.input_fingerprints.get(hb_tick, {}).get(eid) if hb_tick is not None else None
            prefix_hb = prefix_sha256_r4(trace, eid, hb_tick, fp_at_hb) if (hb_tick is not None and fp_at_hb and hb_tick < live_ticks) else None

            if self.spec.get('arm') == 'natural_early':
                env_cands: dict[str, str] = {}
                for cand_t in range(start + 20, min(live_ticks, start + 101)):
                    cfp = self.input_fingerprints.get(cand_t, {}).get(eid)
                    if cfp:
                        env_cands[str(cand_t)] = prefix_sha256_r4(trace, eid, cand_t, cfp)
                cand_pfx_map[str(eid)] = env_cands

            queue_audit = audit_branch_queue_29d_r5(trace, eid, start, ra_e, self.extra_obs_prev_targets.get(eid, {}))
            full_audit = audit_handback_full_r5(npz_like, eid, start, ra_e)
            head_tr = compute_heading_tracking(npz_like, eid)

            # Delayed s+H+d50 boundary jump
            delay_t = int(trace.meta['delay_ticks'])
            d50 = (delay_t + SUBSTEPS - 1) // SUBSTEPS
            hb_boundary = None
            if hb_tick is not None:
                eff_hb_sub = (hb_tick + d50) * SUBSTEPS
                if 0 < eff_hb_sub < full_audit['sub_live_ticks'] * SUBSTEPS:
                    sent_6 = np.stack([v[eid][:, LOAD_JOINTS] for v in trace.rows['sent_target'][: full_audit['sub_live_ticks']]]).reshape(-1, 6)
                    rate_6 = np.stack([v[eid][:, LOAD_JOINTS] for v in trace.rows['rate_target'][: full_audit['sub_live_ticks']]]).reshape(-1, 6)
                    hb_boundary = {
                        'substep_idx': int(eff_hb_sub),
                        'tick': int(hb_tick + d50),
                        'max_abs_delta_sent_rad': round(float(np.abs(sent_6[eff_hb_sub] - sent_6[eff_hb_sub - 1]).max()), 6),
                        'max_abs_sent_minus_rate_rad': round(float(np.abs(sent_6[eff_hb_sub] - rate_6[eff_hb_sub]).max()), 6),
                    }

            endpoint_ok = bool(row['passed'] and row['survived'] and final_prog >= 4.0 and max_lat <= 3.5)
            rej: list[str] = []
            if not prefix_matched:
                rej.append('student_prefix_unmatched')
            if not endpoint_ok or queue_audit['reset_ticks']:
                rej.append('failed_endpoint_or_reset_or_envelope')
            if not queue_audit['queue_audit_ok']:
                rej.append('queue_29d_audit_failed')
            for gr in full_audit['full_window_gate_rejections']:
                if gr not in rej:
                    rej.append(gr)
            timed_out = bool(self.spec.get('arm') == 'ret_causal' and ra_e is None)
            if timed_out:
                rej.append('causal_handback_timeout_not_recovered')

            diag_acc = len(rej) == 0
            manifest_windows[str(eid)] = {
                'accepted': diag_acc,
                'rejection': None if diag_acc else rej[0],
                'all_rejection_reasons': rej,
                'start_tick': start,
                'return_after': ra_e,
                'timed_out': timed_out,
            }
            branch_reports[str(eid)] = {
                'env': eid,
                'sample_category': plan_entry['sample_category'],
                'risk_tick': int(plan_entry['risk_tick']),
                'start_tick': start,
                'return_after': ra_e,
                'handback_tick': hb_tick,
                'timed_out': timed_out,
                'arm': self.spec.get('arm'),
                'baseline_row': plan_entry['baseline_row'],
                'branch_row': row,
                'live_tick_count': live_ticks,
                'final_progress_from_origin_m': final_prog,
                'max_lateral_from_initial_m': max_lat,
                'endpoint_and_envelope_ok': endpoint_ok,
                'prefix_matched': prefix_matched,
                'diagnostic_prefix_sha256': expected_prefix,
                'branch_prefix_sha256': branch_prefix,
                'input_fingerprint_at_hb': fp_at_hb,
                'prefix_sha256_at_hb': prefix_hb,
                'queue_29d_audit': queue_audit,
                'full_delay_tail_audit': full_audit,
                'hb_boundary_jump': hb_boundary,
                'heading_tracking': head_tr,
                'diagnostic_accepted': diag_acc,
                'rejection_reasons': rej,
            }

        if cand_pfx_map:
            (out_dir / 'candidate_handback_prefixes.json').write_text(json.dumps(cand_pfx_map, indent=2, sort_keys=True) + '\n')

        payload = {
            'schema_version': 'il5_branch_audit.v1',
            'condition': self.spec.get('condition'),
            'arm': self.spec.get('arm'),
            'return_after_map': {str(k): v for k, v in self.return_after_map.items()},
            'deterministic_torch_enabled': self.det_enabled,
            'metadata': meta,
            'result': result,
            'schedule_alignment': schedule_alignment,
            'student_target_limit_audit': student_limits,
            'branches': branch_reports,
        }
        (out_dir / 'il5_branch_audit.json').write_text(json.dumps(payload, indent=2, sort_keys=True) + '\n')
        (out_dir / 'il5_manifest.json').write_text(json.dumps({'metadata': meta, 'windows': manifest_windows, 'result': result}, indent=2, sort_keys=True) + '\n')


def extract_trajectory_envelope_safe(source: dict[str, Any], eid: int) -> dict[str, Any]:
    return extract_trajectory_envelope(source, eid)


def make_hook(args: Any, student: Any, online: Any, trace: Any) -> R5Collector:
    return R5Collector(args, student, online, trace)
