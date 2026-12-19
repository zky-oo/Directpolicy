"""Validate and store compact, causal online R5/teacher observation windows."""
from __future__ import annotations

from dataclasses import dataclass, field
import hashlib
import json
from pathlib import Path
import re

import numpy as np

BASELINE_SHA256 = 'c3864af936e34981f21e0da624551958ca0269c3f748e39f183c8a21d78d395e'
TEACHER_SHA256 = 'e89febf95b6e35e7de1ee5cf82531b068db3a7d5603d0d8fb3eddb538cb1c7a5'
NORMALIZER_SHA256 = '0d17c96c730212fbfb4ca7a0459d51adb810da87a46666eca94a5a8a3faf19d8'
HORIZON = 20
CONTROL_DT = 0.02
PHYSICS_DT = 0.002
SUBSTEPS = 10
STUDENT_PREVIOUS_TARGET = slice(67, 96)
LOAD_JOINTS = (3, 4, 5, 9, 10, 11)  # left knee/ankle and then right knee/ankle
SATURATION_SUBSTEPS = 10  # 20 ms at 500 Hz
FOUR_TICK_KNEE_EXTENSION_RAD = 1.20
MAX_OBS_ABS_DQ_RAD_S = 18.0
JOINT_VELOCITY = slice(29, 58)
ACTION_ATOL_RAD = 2.0e-6
OBSERVATION_SPEC = {
    'state': ((10, 114), np.float32),
    'base_velocity_valid': ((10,), np.bool_),
    'command': ((10, 3), np.float32),
    'upper_reference': ((10, 15), np.float32),
    'pointmap': ((4, 4, 54, 96), np.float32),
    'depth_age': ((4,), np.float32),
}


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open('rb') as src:
        for block in iter(lambda: src.read(1024 * 1024), b''):
            digest.update(block)
    return digest.hexdigest()


def observation_snapshot(observation: dict, eid: int) -> dict:
    """Copy only one row of the inputs passed to the actual student sampler."""
    if set(observation) != set(OBSERVATION_SPEC):
        raise ValueError(f'Unexpected input fields {sorted(observation)}')
    out = {}
    for key, (shape, dtype) in OBSERVATION_SPEC.items():
        value = observation[key][eid]
        if hasattr(value, 'detach'):
            value = value.detach().cpu().numpy()
        value = np.ascontiguousarray(value)
        if value.shape != shape or value.dtype != dtype or not np.isfinite(value).all():
            raise ValueError(f'Invalid online observation {key}: {(value.shape, value.dtype)}')
        out[key] = value.copy()
    if (out['depth_age'] < 0).any() or not np.isin(out['upper_reference'][:, -1], (0.0, 1.0)).all():
        raise ValueError('Invalid depth age or upper-reference history mask')
    return out


def digest_observations(obs: dict) -> str:
    digest = hashlib.sha256()
    for key in OBSERVATION_SPEC:
        digest.update(key.encode())
        digest.update(np.ascontiguousarray(obs[key]).tobytes())
    return digest.hexdigest()


def write_archive(path: Path, metadata: dict, arrays: dict) -> None:
    if path.exists():
        raise FileExistsError(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix('.pending')
    try:
        with tmp.open('xb') as handle:
            np.savez_compressed(handle, metadata=np.asarray(json.dumps(metadata, sort_keys=True)), **arrays)
        tmp.rename(path)
    finally:
        tmp.unlink(missing_ok=True)


def longest_run(mask: np.ndarray) -> np.ndarray:
    streak = np.zeros(mask.shape[-1], dtype=np.int32)
    peak = streak.copy()
    for row in mask.reshape(-1, mask.shape[-1]):
        streak = np.where(row, streak + 1, 0)
        peak = np.maximum(peak, streak)
    return peak


def teacher_label(raw: np.ndarray, default: np.ndarray, scales: np.ndarray, lower: np.ndarray,
                  upper: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Absolute action target and its stateless, pre-slew supervisory label."""
    raw_rad = default + np.clip(raw, -100.0, 100.0) * scales
    return raw_rad, np.clip(raw_rad, lower, upper)


def clipping_summary(before: np.ndarray, label: np.ndarray) -> dict:
    diff = np.abs(before - label)
    changed = diff > ACTION_ATOL_RAD
    return dict(
        changed_joint_frames=int(changed.sum()), changed_legs_joint_frames=int(changed[:, :12].sum()),
        changed_arm_joint_frames=int(changed[:, 15:].sum()), frames_with_change=int(changed.any(axis=1).sum()),
        changed_by_joint=changed.sum(axis=0).tolist(), max_change_rad=float(diff.max(initial=0.0)),
        max_leg_change_rad=float(diff[:, :12].max(initial=0.0)),
    )


@dataclass
class RecoveryWindow:
    """Track the first twenty teacher ticks, starting only at the student handover."""

    start_tick: int
    delay_physics_ticks: int
    observations: dict = field(default_factory=dict)
    observation_dq_histories: dict = field(default_factory=dict)
    raw_teacher_actions: list = field(default_factory=list)
    teacher_targets: list = field(default_factory=list)
    dispatched_targets: list = field(default_factory=list)
    desired_targets: list = field(default_factory=list)
    queued_ticks: list = field(default_factory=list)
    tau_ratios: list = field(default_factory=list)
    reset_ticks: list = field(default_factory=list)

    @property
    def target_horizon(self) -> int:
        return HORIZON

    def capture_observation(self, tick: int, observation: dict, eid: int) -> None:
        offset = tick - self.start_tick
        if offset == 0:
            if offset in self.observations:
                raise ValueError(f'Duplicate network input on tick {tick}')
            self.observations[offset] = observation_snapshot(observation, eid)

    def capture_dq_history(self, tick: int, normalized_state: np.ndarray, mean: np.ndarray, std: np.ndarray) -> None:
        offset = tick - self.start_tick
        if 0 <= offset < self.target_horizon:
            dq = normalized_state[:, JOINT_VELOCITY] * std + mean
            if dq.shape != (10, 29) or not np.isfinite(dq).all() or offset in self.observation_dq_histories:
                raise ValueError(f'Invalid online joint-velocity history at {tick=}')
            self.observation_dq_histories[offset] = dq.copy()

    def capture_step(
        self,
        tick: int,
        source_teacher: bool,
        teacher_raw: np.ndarray,
        teacher_target: np.ndarray,
        dispatched_target: np.ndarray,
        clipped_desired: np.ndarray,
        queued_ticks: np.ndarray,
        signed_tau_ratio: np.ndarray,
        reset: bool,
    ) -> None:
        offset = tick - self.start_tick
        if offset != len(self.tau_ratios) or not source_teacher:
            raise ValueError(f'Discontinuous recovery control on tick {tick}')
        queued = np.asarray(queued_ticks, dtype=np.int32)
        tau = np.asarray(signed_tau_ratio, dtype=np.float32)
        if queued.shape != (SUBSTEPS,) or tau.shape != (SUBSTEPS, len(LOAD_JOINTS)):
            raise ValueError(f'Invalid 500 Hz telemetry shape on tick {tick}')
        if not np.isfinite(tau).all():
            raise ValueError(f'Nonfinite effort on tick {tick}')
        expected_queued = (np.arange(SUBSTEPS) + tick * SUBSTEPS - self.delay_physics_ticks) // SUBSTEPS
        if not np.array_equal(queued, expected_queued):
            raise ValueError(f'Incoming 500 Hz delay queue mismatch on tick {tick}')
        self.tau_ratios.append(tau.copy())
        if reset:
            self.reset_ticks.append(tick)
        if offset < self.target_horizon:
            native = np.asarray(teacher_raw, dtype=np.float32)
            target = np.asarray(teacher_target, dtype=np.float32)
            dispatched = np.asarray(dispatched_target, dtype=np.float32)
            desired = np.asarray(clipped_desired, dtype=np.float32)
            if any(v.shape != (29,) or not np.isfinite(v).all() for v in (native, target, dispatched, desired)):
                raise ValueError(f'Invalid teacher target on tick {tick}')
            self.raw_teacher_actions.append(native.copy())
            self.teacher_targets.append(target.copy())
            self.dispatched_targets.append(dispatched.copy())
            self.desired_targets.append(desired.copy())
            self.queued_ticks.append(queued.copy())

    def filter_and_save(
        self,
        path: Path,
        metadata: dict,
        terminal_row: dict,
        episode_targets: np.ndarray,
        episode_effort_ratio: np.ndarray,
        episode_delayed_full: np.ndarray,
        label_limits: dict,
        student_previous_target_history: np.ndarray,
    ) -> dict:
        tau = np.asarray(self.tau_ratios, dtype=np.float32).reshape(-1, SUBSTEPS, len(LOAD_JOINTS))
        primary_tail = HORIZON * SUBSTEPS + self.delay_physics_ticks
        tau_flat = tau.reshape(-1, len(LOAD_JOINTS))
        full_flat = episode_effort_ratio.reshape(-1, len(LOAD_JOINTS))
        episode_start = self.start_tick * SUBSTEPS

        def summarize(force: np.ndarray) -> dict:
            return dict(abs_run=longest_run(np.abs(force) >= 0.95).tolist(),
                        same_sign_run=np.maximum(longest_run(force >= 0.95), longest_run(force <= -0.95)).tolist())

        audit_regions = {
            'episode': summarize(full_flat),
            'student_prefix': summarize(full_flat[:episode_start]),
            'primary_recovery_and_delay_tail': summarize(tau_flat[:primary_tail]),
            'after_primary_recovery': summarize(tau_flat[primary_tail:]),
        }
        knee = np.asarray(episode_targets, dtype=np.float32)[:, [3, 9]]
        stop = self.start_tick + (primary_tail + SUBSTEPS - 1) // SUBSTEPS
        recovery_knee = knee[max(0, self.start_tick - 4):stop]
        extension = np.maximum(0, (recovery_knee[:-4] - recovery_knee[4:]).max(axis=0, initial=0.0))
        activity = summarize(tau_flat[:primary_tail])
        required_dq = [self.observation_dq_histories[i] for i in range(HORIZON)
                       if i in self.observation_dq_histories]
        dq = np.asarray(required_dq, dtype=np.float32).reshape(-1, 10, 29)
        high_dq = np.abs(dq) > MAX_OBS_ABS_DQ_RAD_S
        checks = dict(
            saturation=activity, max_four_tick_knee_extension_rad=extension.tolist(),
            observed_joint_dq=dict(
                threshold_rad_s=MAX_OBS_ABS_DQ_RAD_S, sampler_ticks=len(dq),
                newest_frame_exceedances=high_dq[:, -1].sum(axis=0).tolist(),
                history_exceedances=high_dq.sum(axis=(0, 1)).tolist(),
                peak_abs_rad_s=np.abs(dq).max(axis=(0, 1), initial=0.0).tolist(),
            ),
            teacher_clipping=clipping_summary(np.asarray(self.teacher_targets[:HORIZON]).reshape(-1, 29),
                                              np.asarray(self.desired_targets[:HORIZON]).reshape(-1, 29)),
        )
        if 0 not in self.observations or len(self.teacher_targets) != HORIZON:
            checks['rejection'] = 'incomplete_online_input_or_teacher_action_window'
        elif len(dq) != HORIZON or high_dq.any():
            checks['rejection'] = 'incomplete_or_excess_joint_velocity_in_student_history'
        elif len(tau_flat) < primary_tail:
            checks['rejection'] = 'incomplete_queue_drain'
        elif max(activity['abs_run']) >= SATURATION_SUBSTEPS:
            checks['rejection'] = 'sustained_500hz_effort_saturation'
        elif (extension >= FOUR_TICK_KNEE_EXTENSION_RAD).any():
            checks['rejection'] = 'four_tick_knee_extension'
        arrays = {}
        hashes = metadata.get('branch_prefix_sha256', ''), metadata.get('diagnostic_prefix_sha256', '')
        audit = dict(
            saturation_run_substeps=audit_regions,
            limit_saturation_substeps=SATURATION_SUBSTEPS,
            window_audit=checks,
            reset_ticks=self.reset_ticks,
            teacher_episode_ticks=len(tau),
        )
        if not all(isinstance(d, str) and re.fullmatch('[a-f0-9]{64}', d) for d in hashes) or hashes[0] != hashes[1]:
            audit['rejection'] = 'student_prefix_unmatched'
        elif not terminal_row['passed'] or not terminal_row['survived'] or self.reset_ticks:
            audit['rejection'] = 'failed_or_reset_before_terminal'
        elif terminal_row['final_progress_from_origin_m'] < 4.0 or terminal_row['max_lateral_from_initial_m'] > 3.5:
            audit['rejection'] = 'failed_final_tile_exit_or_lateral_envelope'
        elif 'rejection' in checks:
            audit['rejection'] = checks['rejection']
        if 'rejection' in audit:
            return audit
        applied_start = self.start_tick * SUBSTEPS + self.delay_physics_ticks
        applied_end = applied_start + HORIZON * SUBSTEPS
        actual = episode_delayed_full.reshape(-1, 29)[applied_start:applied_end].reshape(HORIZON, SUBSTEPS, 29)
        labels = np.stack(self.desired_targets)
        if not np.allclose(labels[:, None, :], actual, atol=ACTION_ATOL_RAD, rtol=0.0):
            raise ValueError('Teacher labels differ from the actual 500 Hz full-joint post-FIFO pre-slew target')
        for key in OBSERVATION_SPEC:
            arrays[key] = self.observations[0][key][None]
        arrays.update(
            observation_tick=np.asarray([self.start_tick], dtype=np.int32),
            teacher_tick=self.start_tick + np.arange(HORIZON, dtype=np.int32),
            teacher_raw_action=np.stack(self.raw_teacher_actions),
            teacher_raw_target_rad=np.stack(self.teacher_targets),
            teacher_queue_target_rad=np.stack(self.dispatched_targets),
            teacher_pre_slew_label_rad=labels,
            teacher_actual_delayed_clamped_rad=actual,
            student_observed_dq_history_rad_s=np.stack([self.observation_dq_histories[t] for t in range(HORIZON)]),
            student_previous_target_history_rad=student_previous_target_history,
            applied_source_tick=np.stack(self.queued_ticks),
            signed_effort_ratio=tau,
            **label_limits,
        )
        metadata = dict(metadata, schema='il2_online_recovery_v3', observation_source='student_sampler_at_first_teacher_tick',
                        label_source='stateless_hard_and_arm_clip_verified_against_500hz_delay_queue_before_slew',
                        teacher_action_history='original_raw_action_manager_input',
                        control_dt=CONTROL_DT, physics_dt=PHYSICS_DT, delay_physics_ticks=self.delay_physics_ticks,
                        terminal_row=terminal_row, **audit)
        metadata['observation_sha256'] = digest_observations(arrays)
        write_archive(path, metadata, arrays)
        return dict(audit, path=str(path), accepted=True)


class AnchorWindows:
    """Keep sparse initial/moving online inputs for multi-terrain behavioral retention."""

    def __init__(self):
        self.observations = []
        self.keys = []

    def capture_observation(self, tick: int, observation: dict, eid: int) -> None:
        key = (tick, eid)
        if key in self.keys:
            raise ValueError(f'Duplicate anchor observation {key}')
        self.keys.append(key)
        self.observations.append(observation_snapshot(observation, eid))

    def save(self, path: Path, metadata: dict, eligible_eids: set) -> dict:
        chosen = [i for i, (_, eid) in enumerate(self.keys) if eid in eligible_eids]
        if not chosen:
            raise ValueError('No eligible online anchor observations')
        arrays = {key: np.stack([self.observations[i][key] for i in chosen]) for key in OBSERVATION_SPEC}
        arrays['online_tick_eid'] = np.asarray([self.keys[i] for i in chosen], dtype=np.int32)
        metadata = dict(metadata, schema='il2_online_anchor_v1', observation_source='student_sampler',
                        observation_sha256=digest_observations(arrays))
        write_archive(path, metadata, arrays)
        return dict(path=str(path), n_observations=len(chosen))
