"""Condition 50 Hz control on a causal upper-body command and align adjacent plans."""

from collections import deque

import numpy as np
import torch

from policy import HISTORY, UPPER_REFERENCE_DIM


OVERLAP_STEPS = 3
NEW_PLAN_WEIGHT = 0.25


def fuse_actions(previous, current):
    return previous.lerp(current, NEW_PLAN_WEIGHT)


class ReferenceControl:
    """Mixin for a native student adapter that replans every control tick."""

    def __init__(self, *args, default_upper_reference=None, **kwargs):
        super().__init__(*args, **kwargs)
        if self.model.upper_reference is None or self.rolling or self.guidance_scale != 0.:
            raise ValueError('Reference control requires its checkpoint and fresh, unguided sampling')
        if self.ddim_steps != 2:
            raise ValueError('Reference control requires the trained two-pass DDIM schedule')
        self.replan_frames = 1
        self.reference_history = deque(maxlen=HISTORY)
        self.previous_plan = None
        self.previous_command = None
        self.previous_plan_time = None
        self.now = None
        self.default_upper_reference = default_upper_reference
        source = 'recorded_flat_joint_pose' if default_upper_reference is not None else 'nominal_absolute_joint_pose'
        self.info.update(upper_reference_default=source,
                         plan_overlap_steps=OVERLAP_STEPS, new_plan_weight=NEW_PLAN_WEIGHT)

    def step(self, state, velocity_valid, bank, now, defaults, scales, command, upper_reference=None):
        if upper_reference is None:
            upper_reference = (defaults[:, -UPPER_REFERENCE_DIM:] if self.default_upper_reference is None
                               else np.broadcast_to(self.default_upper_reference, (self.count, UPPER_REFERENCE_DIM)))
        ref = np.asarray(upper_reference, dtype=np.float32)
        if ref.shape != (self.count, UPPER_REFERENCE_DIM) or not np.isfinite(ref).all():
            raise ValueError('Upper-body command must be a finite [B,14] absolute joint pose in radians')
        self.reference_history.append(np.pad(ref, ((0, 0), (0, 1)), constant_values=1))
        self.now = float(now)
        return super().step(state, velocity_valid, bank, now, defaults, scales, command)

    def observation(self, bank, now):
        values = super().observation(bank, now)
        if values is not None:
            history = np.stack(self.reference_history, axis=1)
            values['upper_reference'] = torch.as_tensor(history, device=self.device)
        return values

    def plan(self, obs, command, anchor_delta, diagnostic):
        sample, buffer = super().plan(obs, command, anchor_delta, diagnostic)
        current = sample[:, :OVERLAP_STEPS + 1].clone()
        if self.previous_plan_time is not None and abs(self.now-self.previous_plan_time-.02) < 1e-5:
            unchanged = torch.as_tensor((command == self.previous_command).all(axis=-1), device=self.device)
            combined = fuse_actions(self.previous_plan[:, 1:], current[:, :OVERLAP_STEPS])
            current[:, :OVERLAP_STEPS] = torch.where(unchanged[:, None, None], combined,
                                                     current[:, :OVERLAP_STEPS])
        self.previous_plan = current
        self.previous_command = command.copy()
        self.previous_plan_time = self.now
        return current, buffer
