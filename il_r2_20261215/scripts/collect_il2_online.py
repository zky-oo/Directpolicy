"""Hook for eval_r2.py to diagnose new R5 episodes and retain verified IL windows."""
from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path

import numpy as np

from collect_il2_windows import (
    ACTION_ATOL_RAD, AnchorWindows, BASELINE_SHA256, CONTROL_DT, HORIZON, JOINT_VELOCITY, LOAD_JOINTS,
    NORMALIZER_SHA256, OBSERVATION_SPEC, PHYSICS_DT, RecoveryWindow, STUDENT_PREVIOUS_TARGET,
    SUBSTEPS, TEACHER_SHA256, sha256_file, teacher_label,
)

SPEC_PATH = Path(os.environ['IL2_SPEC'])
SPEC = json.loads(SPEC_PATH.read_text())
SHADOW_TEACHER = SPEC['mode'] != 'anchor'
LEADS = (15, 10, 5)
TRAIN_SEEDS = range(61215011, 61215019)
VALIDATION_SEEDS = range(61215031, 61215035)
ANCHOR_SEEDS = range(61215051, 61215059)
R5_DIR = Path('/data/g1_stairs_work/multiskill_20261206')
NORMALIZER = R5_DIR.parent / 'g1_hardware_dp_20261123/normalizer.json'
PREFIX_FIELDS = (
    'root', 'q', 'dq', 'command', 'student_command', 'student_raw', 'last_target', 'target',
    'raw_exec', 'enqueued', 'teacher_use', 'live', 'live_next', 'foot_force4', 'post_root',
)
FLAT_TICKS = (33, 44, 55, 69, 130, 244, 286, 430)
MOVING_TICKS = (48, 78, 105, 140, 194, 245, 310, 388)


def signature(meta: dict, spec: dict) -> dict:
    return dict(
        baseline_sha256=BASELINE_SHA256,
        normalizer_sha256=NORMALIZER_SHA256,
        teacher_sha256=TEACHER_SHA256 if SHADOW_TEACHER else None,
        terrain=spec['terrain'], seed=spec['seed'], split=spec['split'],
        delay_physics_ticks=int(meta['delay_ticks']), onboard=bool(meta['onboard']),
        harness_source_sha256=str(meta['source_sha256']), hook_evaluator_sha256=sha256_file(Path(__file__).with_name('eval_r2.py')),
        collection_hook_sha256=sha256_file(Path(__file__)),
        run_parameters=spec['params'],
    )


def prefix_sha256(trace, eid: int, start: int, online_sha256: str) -> str:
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


def diagnostic_failure_anchor(gravity: np.ndarray, root_vz: np.ndarray, knee: np.ndarray) -> tuple[int, list[str]]:
    """Align retrospective failure onset with the independent recovery diagnosis."""
    if len(gravity) == 0:
        raise ValueError('Episode has no live control ticks')
    roll = np.degrees(np.arctan2(-gravity[:, 1], -gravity[:, 2]))
    tilt = np.degrees(np.arccos(np.clip(-gravity[:, 2], -1.0, 1.0)))
    extension = np.zeros(len(knee), dtype=bool)
    extension[4:] = (knee[:-4] - knee[4:] >= 1.20).any(axis=1)
    begin = max(30, len(gravity) - 60)
    hits = {}
    for name, mask, minimum in (
        ('roll', np.abs(roll) >= 15.0, 3), ('tilt', tilt >= 22.0, 3),
        ('fall', root_vz <= -0.90, 2), ('extend', extension, 1),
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


def risk_tick(trace, eid: int, row: dict) -> tuple[int | None, list[str], str]:
    live = np.stack(trace.rows['live'])[:, eid]
    length = int(live.sum())
    if not live[:length].all() or live[length:].any():
        raise ValueError(f'Non-contiguous baseline episode: {eid=}')
    gravity = np.stack(trace.rows['gravity'])[:, eid]
    root_vz = np.stack(trace.rows['root'])[:, eid, 9]
    knee = np.stack(trace.rows['target'])[:, eid, [3, 9]]
    if not (row['passed'] and row['survived']):
        tick, reasons = diagnostic_failure_anchor(gravity[:length], root_vz[:length], knee[:length])
        return tick, reasons, 'failure_recovery'

    ready = np.asarray(trace.rows['student_alpha']) >= 1.0
    command = np.stack(trace.rows['student_command'])[:, eid, 0]
    height = np.stack(trace.rows['base_h'])[:, eid]
    extension = np.zeros_like(ready)
    extension[4:] = (knee[:-4] - knee[4:] >= 1.20).any(axis=1)
    risks = dict(drop=root_vz <= -0.90, low_base=height < 0.54,
                 tilt=-gravity[:, 2] < np.cos(np.radians(18.0)), four_tick_knee_extension=extension)
    eligible = ready & (command >= 0.20) & live
    ticks = np.arange(len(live))
    tail_ticks = (int(trace.meta['delay_ticks']) + SUBSTEPS - 1) // SUBSTEPS
    eligible &= (ticks >= 55) & (ticks - min(LEADS) + HORIZON + tail_ticks <= len(live))
    candidates = np.flatnonzero(eligible & np.logical_or.reduce(list(risks.values())))
    if not len(candidates):
        return None, [], 'maintenance'
    tick = int(candidates[0])
    return tick, [name for name, flagged in risks.items() if flagged[tick]], 'maintenance'


def applied_queue_ticks(trace, eid: int, tick: int, enqueued: np.ndarray) -> np.ndarray:
    """Validate source indices against the actual queue, then the post-delay clipping."""
    indices = list(trace.meta['diagnostic_joints'])
    delay = int(trace.meta['delay_ticks'])
    absolute_substep = tick * SUBSTEPS
    before_ids = (np.arange(absolute_substep - delay, absolute_substep) // SUBSTEPS).astype(np.int32)
    expected = enqueued[np.maximum(before_ids, 0)][:, indices].copy()
    stand = np.asarray(trace.meta['standing_target'])
    if stand.ndim == 2:
        stand = stand[eid]
    expected[before_ids < 0] = stand[indices]
    actual = trace.rows['queue_before'][tick][:, eid]
    if not np.array_equal(expected, actual):
        raise ValueError(f'Queued targets differ from their recorded entry ticks: {eid=}, {tick=}')
    source_ids = (np.arange(absolute_substep - delay, absolute_substep - delay + SUBSTEPS) // SUBSTEPS).astype(np.int32)
    selected = enqueued[np.maximum(source_ids, 0)].copy()
    selected[source_ids < 0] = stand
    clipped = np.clip(selected, trace.meta['harness_lower'], trace.meta['harness_upper'])
    if not np.array_equal(clipped, trace.rows['delayed_clamped'][tick][eid]):
        raise ValueError(f'Delayed targets differ from the applied FIFO before slew/effort limits: {eid=}, {tick=}')
    return source_ids


def verify_student_target_limits(trace) -> dict:
    lower, upper = (trace.meta[k] for k in ('harness_lower', 'harness_upper'))
    limits = np.asarray(trace.meta['dof_limits'])
    upper_reference = np.asarray(trace.meta['standing_target'])[15:]
    expected_lower, expected_upper = limits[:, 0] + 0.025, limits[:, 1] - 0.025
    expected_lower[15:] = np.maximum(expected_lower[15:], upper_reference - 0.20)
    expected_upper[15:] = np.minimum(expected_upper[15:], upper_reference + 0.20)
    if not np.array_equal(lower, expected_lower) or not np.array_equal(upper, expected_upper):
        raise ValueError('Student execution bounds differ from hard limits plus arm clamp')
    student = np.stack(trace.rows['student_target'])
    sources = np.stack(trace.rows['teacher_use'])
    live = np.stack(trace.rows['live'])
    enqueued = np.stack(trace.rows['enqueued'])
    student_enqueued = live & ~sources
    if (np.any(student[live] < lower - ACTION_ATOL_RAD) or np.any(student[live] > upper + ACTION_ATOL_RAD)
            or not np.allclose(student[student_enqueued], enqueued[student_enqueued], atol=ACTION_ATOL_RAD, rtol=0.0)):
        raise ValueError('Student commanded limits or queue entry differ from the shared position bounds')
    return dict(student_live_action_frames=int(student_enqueued.sum()),
                checked_joints=len(lower), arm_clamp_rad=0.20, hard_margin_rad=0.025)


def verify_student_pre_handover_history(trace, eid: int, start: int, observed_targets: np.ndarray) -> np.ndarray:
    if start < 10 or any(trace.rows['teacher_use'][tick][eid] for tick in range(start)):
        raise ValueError('The handover does not have a complete student-only prefix')
    recorded_history = np.stack([v[eid] for v in trace.rows['last_target'][start - 9:start + 1]])
    previous_student_targets = np.stack([v[eid] for v in trace.rows['target'][start - 10:start]])
    if (not np.array_equal(recorded_history, previous_student_targets)
            or not np.allclose(observed_targets, recorded_history, atol=ACTION_ATOL_RAD, rtol=0.0)):
        raise ValueError(f'Student sampler target history differs from the ten actual pre-handover requests: {eid=}, {start=}')
    return recorded_history


class OnlineCollector:
    def __init__(self, args, student, online, trace):
        self.args = args
        self.online = online
        self.trace = trace
        self.mode = SPEC['mode']
        self.parameters = SPEC['params']
        expectations = {k: getattr(args, k) for k in self.parameters}
        if expectations != self.parameters or args.seed != SPEC['seed'] or args.terrain != SPEC['terrain']:
            raise ValueError('IL2 spec differs from evaluator arguments')
        seeds = {'train': TRAIN_SEEDS, 'validation': VALIDATION_SEEDS, 'anchor': ANCHOR_SEEDS}[SPEC['split']]
        if args.seed not in seeds or (self.mode == 'anchor') != (SPEC['split'] == 'anchor'):
            raise ValueError('Terrain seed does not belong to its predefined split')
        if args.cfg_mode != 'off' or args.no_fuse or not args.noisy_depth or args.r2_return_after is not None:
            raise ValueError('IL2 expects noisy depth, deterministic CFG off, and the R5 fusion and takeover settings')
        if sha256_file(args.checkpoint) != BASELINE_SHA256:
            raise ValueError('IL2 requires the frozen R5 checkpoint')
        if sha256_file(NORMALIZER) != NORMALIZER_SHA256:
            raise ValueError('IL2 requires the frozen R5 normalizer')
        state_normalization = json.loads(NORMALIZER.read_text())['fields']['state']
        self.dq_mean, self.dq_std = (np.asarray(state_normalization[key], dtype=np.float32)[JOINT_VELOCITY]
                                     for key in ('mean', 'std'))
        self.previous_target_mean, self.previous_target_std = (
            np.asarray(state_normalization[key], dtype=np.float32)[STUDENT_PREVIOUS_TARGET] for key in ('mean', 'std')
        )
        if SHADOW_TEACHER and sha256_file(R5_DIR / 'teachers/accepted' / (args.terrain + '.pt')) != TEACHER_SHA256:
            raise ValueError('IL2 requires the accepted staircase teacher')
        if self.mode == 'branch':
            if args.r2_mode != 'takeover':
                raise ValueError('Recovery collection requires scheduled takeover')
            self.diagnosis = json.loads(Path(SPEC['diagnosis']).read_text())
            self.planned = dict((int(eid), int(tick)) for eid, tick in json.loads(args.r2_switch.read_text()).items())
            self.windows = {eid: RecoveryWindow(tick, (5 * args.delay_substeps + 1) // 2)
                            for eid, tick in self.planned.items()}
            # The evaluator already bound the recorder method, which reads these instance attributes.
            # The teacher, FIFO, and actuator still use the unchanged evaluation entry point.
            trace.joints = list(range(29))
            trace.substep = np.full((*trace.substep.shape[:-1], len(trace.joints)), np.nan, dtype=np.float32)
        else:
            if args.r2_mode != 'student':
                raise ValueError('IL2 diagnosis/anchor cannot actuate any teacher action')
            self.windows = {}
        self.anchors = AnchorWindows()
        self.online_ticks = set()
        fingerprint_eids = range(args.num_envs) if self.mode == 'diagnose' else self.windows
        self.input_digest = {eid: hashlib.sha256() for eid in fingerprint_eids}
        self.input_fingerprints = {}
        self.base_denoise = student.sampler.denoise
        student.sampler.denoise = self.wrap(student)

    def wrap(self, student):
        def denoise(obs, za, zs):
            tick = round(student.now / CONTROL_DT)
            if abs(student.now - tick * CONTROL_DT) > 1e-6:
                raise ValueError('Student callback time is not on the control clock')
            self.online_ticks.add(tick)
            if self.input_digest:
                self.fingerprint_inputs(tick, obs)
            for eid, window in self.windows.items():
                window.capture_observation(tick, obs, eid)
            if self.mode == 'anchor':
                ticks = FLAT_TICKS if self.args.terrain == 'flat' else MOVING_TICKS
                if tick in ticks:
                    offset = ticks.index(tick) % 2
                    for eid in range(offset, self.args.num_envs, 2):
                        self.anchors.capture_observation(tick, obs, eid)
            return self.base_denoise(obs, za, zs)
        return denoise

    def fingerprint_inputs(self, tick: int, obs: dict) -> None:
        small = {key: obs[key].detach().cpu().numpy() for key in OBSERVATION_SPEC
                 if key not in ('pointmap', 'depth_age')}
        fingerprints = {}
        for eid, digest in self.input_digest.items():
            digest.update(tick.to_bytes(4, 'little'))
            for value in small.values():
                digest.update(np.ascontiguousarray(value[eid]).tobytes())
            # The adapter stacks these same float32 arrays into the sampler input.
            pointmap = self.online.maps[eid]
            ages = self.online.ages[eid]
            digest.update(memoryview(np.ascontiguousarray(pointmap)))
            digest.update(memoryview(np.ascontiguousarray(ages)))
            fingerprints[eid] = digest.hexdigest()
            if eid not in self.windows:
                continue
            recovery = self.windows[eid]
            recovery.capture_dq_history(tick, small['state'][eid], self.dq_mean, self.dq_std)
            if tick == recovery.start_tick:
                np.testing.assert_array_equal(pointmap, obs['pointmap'][eid].detach().cpu().numpy())
                np.testing.assert_array_equal(ages, obs['depth_age'][eid].detach().cpu().numpy())
        self.input_fingerprints[tick] = fingerprints

    def step(self, step, state114, was_live, **kwargs):
        for eid, window in self.windows.items():
            offset = step - window.start_tick
            if not was_live[eid] or not 0 <= offset < window.target_horizon:
                continue
            observed = window.observation_dq_histories.get(offset)
            if observed is not None:
                np.testing.assert_allclose(observed[-1], state114[eid, JOINT_VELOCITY], rtol=0.0, atol=1.0e-5)

    def finish(self, rows, result):
        trace = self.trace
        if not np.isclose(trace.meta['dt'], CONTROL_DT) or not np.isclose(trace.meta['sim_dt'], PHYSICS_DT):
            raise ValueError('Wrong physics or control period')
        if tuple(trace.meta['diagnostic_joints']) != LOAD_JOINTS:
            raise ValueError('Wrong knee/ankle telemetry order')
        meta = signature(trace.meta, SPEC)
        student_limits = verify_student_target_limits(trace)
        out = self.args.output
        if self.mode == 'diagnose':
            proposals = {}
            diagnoses = {}
            for row in rows:
                eid = row['env']
                risk, reasons, category = risk_tick(trace, eid, row)
                if risk is None:
                    continue
                switches = [risk - lead for lead in LEADS if risk - lead >= 10 and risk - lead in self.online_ticks
                            and trace.rows['student_alpha'][risk - lead] >= 1.0
                            and trace.rows['student_command'][risk - lead][eid, 0] >= 0.20]
                prefixes = {str(tick): prefix_sha256(trace, eid, tick, self.input_fingerprints[tick][eid]) for tick in switches}
                diagnoses[str(eid)] = dict(risk_tick=risk, reasons=reasons, switches=prefixes, student_result=row,
                                           sample_category=category)
                if prefixes:
                    proposals[str(eid)] = diagnoses[str(eid)]
            data = dict(metadata=meta, candidates=proposals, diagnoses=diagnoses, result=result,
                        student_target_limit_audit=student_limits)
        elif self.mode == 'anchor':
            accepted = {row['env'] for row in rows if row['passed'] and row['survived']}
            data = dict(metadata=meta, anchor=self.anchors.save(out / 'anchor.npz', meta, accepted), result=result,
                        student_target_limit_audit=student_limits)
        else:
            if self.diagnosis['metadata'] != meta:
                raise ValueError('Diagnosis and recovery parameters or interpreter sources differ')
            data = dict(metadata=meta, windows={}, result=result, student_target_limit_audit=student_limits)
            limits = np.asarray(trace.meta['torque_limits'], dtype=np.float32).squeeze()
            if limits.shape != (29,) or (limits <= 0.0).any():
                raise ValueError('Invalid effort limits')
            for eid, window in self.windows.items():
                start = window.start_tick
                proposal = self.diagnosis['candidates'][str(eid)]
                if start != int(trace.meta['start_switch'][eid]):
                    raise ValueError('Switched at a different tick from the intervention plan')
                prefix = prefix_sha256(trace, eid, start, self.input_fingerprints[start][eid])
                row = dict(next(row for row in rows if row['env'] == eid))
                post = np.stack([v[eid] for v in trace.rows['post_root']])
                row['final_progress_from_origin_m'] = float(post[-1, 0] - trace.meta['origins'][eid, 0])
                row['max_lateral_from_initial_m'] = float(np.max(np.abs(post[:, 1] - trace.meta['initial'][eid, 1])))
                tau = np.stack([v[eid][:, LOAD_JOINTS] for v in trace.rows['tau']]) / limits[list(LOAD_JOINTS)]
                targets = np.stack([v[eid] for v in trace.rows['target']])
                enqueued = np.stack([v[eid] for v in trace.rows['enqueued']])
                actual_delayed = np.stack([v[eid] for v in trace.rows['delayed_clamped']])
                raw_teacher = np.stack([v[eid] for v in trace.rows['teacher_raw']])
                label_inputs = dict(action_default_rad=trace.meta['default_q'][eid], action_scale=trace.meta['action_scales'],
                                    position_lower_rad=trace.meta['harness_lower'], position_upper_rad=trace.meta['harness_upper'])
                raw_targets, clipped_targets = teacher_label(raw_teacher, *label_inputs.values())
                sampler_history = window.observations[0]['state'][:, STUDENT_PREVIOUS_TARGET]
                sampler_history = sampler_history * self.previous_target_std + self.previous_target_mean
                previous_target_history = verify_student_pre_handover_history(trace, eid, start, sampler_history)
                for tick in range(start, len(trace.rows['step'])):
                    if not trace.rows['live'][tick][eid]:
                        break
                    if (not np.allclose(raw_targets[tick], targets[tick], atol=ACTION_ATOL_RAD, rtol=0.0)
                            or not np.allclose(raw_targets[tick], enqueued[tick], atol=ACTION_ATOL_RAD, rtol=0.0)
                            or not np.array_equal(raw_teacher[tick], trace.rows['raw_exec'][tick][eid])):
                        raise ValueError(f'Teacher native action or physical queue entry mismatch: {eid=}, {tick=}')
                    window.capture_step(
                        tick, bool(trace.rows['teacher_use'][tick][eid]), raw_teacher[tick], raw_targets[tick],
                        enqueued[tick], clipped_targets[tick],
                        applied_queue_ticks(trace, eid, tick, enqueued), tau[tick], bool(trace.rows['reset'][tick][eid]),
                    )
                selected = dict(meta, env=eid, risk_tick=proposal['risk_tick'], risk_reasons=proposal['reasons'],
                                branch_prefix_sha256=prefix, diagnostic_prefix_sha256=proposal['switches'][str(start)],
                                baseline_row=proposal['student_result'], sample_category=proposal['sample_category'],
                                student_target_limit_audit=student_limits)
                end = start + len(window.tau_ratios)
                category = 'recovery' if proposal['sample_category'] == 'failure_recovery' else 'maintenance'
                data['windows'][str(eid)] = window.filter_and_save(
                    out / f'{category}_e{eid:02d}.npz', selected, row, targets[:end], tau[:end], actual_delayed[:end],
                    label_inputs, previous_target_history)
                data['windows'][str(eid)]['sample_category'] = proposal['sample_category']
        (out / 'il2_manifest.json').write_text(json.dumps(data, indent=2, sort_keys=True) + '\n')


def make_hook(args, student, online, trace):
    return OnlineCollector(args, student, online, trace)
