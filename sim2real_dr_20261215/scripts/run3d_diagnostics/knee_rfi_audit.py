"""Observe normalized draws, injected torque and effective clipped torque."""
from __future__ import annotations

import hashlib

import numpy as np


class KneeRfiAudit:
    def __init__(self, compute, term, knee_indices, steps, decimation, torch):
        self.compute = compute
        self.torch = torch
        self.term = term
        self.knee_indices = knee_indices
        self.decimation = decimation
        self.calls = 0
        self.dof = len(term.env.robot_config.dof_names)
        self.expected_scale = torch.ones_like(term._rfi_lim_scale)
        self.expected_scale[:, knee_indices] = 0.0
        self.injection_hash = hashlib.sha256()
        self.draw_hash = hashlib.sha256()
        self.names = (
            "full_unclipped_injection_abs_sum",
            "actual_unclipped_injection_abs_sum",
            "full_clipped_minus_pd_abs_sum",
            "actual_clipped_minus_pd_abs_sum",
            "full_minus_actual_clipped_abs_sum",
            "max_abs_unclipped_actual_error",
            "max_abs_clipped_actual_error",
            "max_abs_scale_error",
            "max_abs_full_minus_actual_outside_knees",
        )
        shape = (steps * decimation, len(self.names), self.dof)
        self.samples = torch.zeros(shape, dtype=torch.float32, device=term._rfi_lim_scale.device)

    def __call__(self, **kwargs):
        torque, injection = self.compute(**kwargs)
        if injection is None:
            raise RuntimeError("Knee-only audit was called without active RFI")
        torch = self.torch
        limit = kwargs["torque_limits"]
        draw = kwargs["rfi_u"]
        full_injection = draw * float(kwargs["rfi_lim"]) * limit
        expected = full_injection * self.expected_scale
        pd_args = dict(kwargs, randomize_torque_rfi=False, rfi_u=None, clip_torques=False)
        pd, _ = self.compute(**pd_args)
        full, zero, masked = pd + full_injection, pd, pd + expected
        if kwargs["clip_torques"]:
            full, zero, masked = (torch.clip(x, -limit, limit) for x in (full, zero, masked))

        def l1(tensor):
            return tensor.abs().sum(dim=0)

        def maximum(tensor):
            return tensor.abs().amax(dim=0)

        row = torch.stack((
            l1(full_injection), l1(injection), l1(full - zero), l1(torque - zero), l1(full - torque),
            maximum(injection - expected), maximum(torque - masked),
            maximum(kwargs["rfi_lim_scale"] - self.expected_scale),
            maximum((full - torque) * self.expected_scale),
        ))
        self.samples[self.calls] = row
        self.calls += 1
        self.draw_hash.update(draw.detach().cpu().contiguous().numpy().tobytes())
        self.injection_hash.update(injection.detach().cpu().contiguous().numpy().tobytes())
        return torque, injection

    def resolve(self, expected_draw_sha256):
        assert self.calls == self.samples.shape[0]
        assert self.draw_hash.hexdigest() == expected_draw_sha256
        sample = self.samples.detach().cpu().numpy()
        totals = dict(zip(self.names[:5], sample[:, :5].sum(axis=0, dtype=np.float64).tolist()))
        errors = dict(zip(self.names[5:], sample[:, 5:].max(axis=0).tolist()))
        assert all(max(values) == 0.0 for values in errors.values()), errors
        clipped_difference = np.asarray(totals["full_minus_actual_clipped_abs_sum"])
        assert (clipped_difference[self.knee_indices] > 0.0).all()
        non_knee = np.asarray(totals["actual_unclipped_injection_abs_sum"]) > 0.0
        assert not non_knee[self.knee_indices].any() and int(non_knee.sum()) == self.dof - len(self.knee_indices)
        meta = {
            "rows": self.calls,
            "applied_draw_sha256": self.draw_hash.hexdigest(),
            "actual_unclipped_injection_sha256": self.injection_hash.hexdigest(),
            "totals_Nm": totals,
            "max_errors": errors,
            "counterfactual": "full/zero clipped torque at the same realized masked-arm state, not replayed trajectories",
        }
        return sample, meta
