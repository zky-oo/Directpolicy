"""Map pelvis-frame sole target errors into a bounded G1 leg correction."""
from __future__ import annotations

import numpy as np
import torch


def leg_chains(fk):
    parents = {joint[1]: joint for joint in fk.joints}
    chains = []
    for side in ("left", "right"):
        link = side + "_ankle_roll_link"
        chain = []
        while link != fk.root:
            joint = parents[link]
            chain.append(joint)
            link = joint[0]
        chains.append(list(reversed(chain)))
    if any(len(chain) != 6 or any(joint[-1] is None for joint in chain) for chain in chains):
        raise ValueError("Expected two native six-DoF G1 legs")
    return chains


class FootTargetCorrection:
    def __init__(self, fk, device):
        chains = leg_chains(fk)

        def field(i):
            return torch.as_tensor(np.stack([[joint[i] for joint in chain] for chain in chains]),
                                   dtype=torch.float32, device=device)

        self.origins = field(2)
        self.rotations = field(3)
        self.axes = field(4)
        self.indices = field(5).long()
        if self.indices.flatten().tolist() != list(range(12)):
            raise ValueError("Unexpected native G1 leg joint order")
        self.identity = torch.eye(3, dtype=torch.float32, device=device)
        self.damping = 0.018 * torch.eye(6, dtype=torch.float32, device=device)
        self.offsets = torch.as_tensor(np.stack([fk.sole_offsets[s] for s in ("left", "right")]),
                                       dtype=torch.float32, device=device)
        x, y, z = self.axes.unbind(-1)
        zero = torch.zeros_like(x)
        self.skew = torch.stack((zero, -z, y, z, zero, -x, -y, x, zero), dim=-1).reshape(2, 6, 3, 3)
        self.outer = self.axes[..., :, None] * self.axes[..., None, :]
        self.axis_weights = self.identity.new_tensor([1.0, 1.0, 1.45, 0.20, 0.20, 0.18])

    def forward_legs(self, q):
        angles = q[:, self.indices]
        cosine = angles.cos()[..., None, None]
        sine = angles.sin()[..., None, None]
        rodrigues = cosine * self.identity + (1.0 - cosine) * self.outer + sine * self.skew
        rotation = self.identity.expand(len(q), 2, -1, -1)
        position = q.new_zeros((len(q), 2, 3))
        pivots, axes = [], []
        for i in range(6):
            position = position + (rotation @ self.origins[:, i, :, None]).squeeze(-1)
            rotation = rotation @ self.rotations[:, i]
            pivots.append(position)
            axes.append((rotation @ self.axes[:, i, :, None]).squeeze(-1))
            rotation = rotation @ rodrigues[:, :, i]
        soles = position + (rotation @ self.offsets[..., None]).squeeze(-1)
        pivots = torch.stack(pivots, dim=-2)
        axes = torch.stack(axes, dim=-2)
        jac_pos = torch.linalg.cross(axes, soles[:, :, None] - pivots, dim=-1)
        jac = torch.cat((jac_pos, axes), dim=-1).transpose(-2, -1)
        return soles, jac

    def __call__(self, q_ref, sole_ref, root_ref_orientation, gain):
        soles, jac = self.forward_legs(q_ref)
        # The reference pelvis rotation also rotates the foot orientation from FK.
        quat = root_ref_orientation
        orientation = 2.0 * quat[:, :3] * torch.where(quat[:, 3:] >= 0, 1.0, -1.0)
        residual = torch.cat(((sole_ref - soles).clamp(-0.12, 0.12),
                              orientation[:, None].expand(-1, 2, -1).clamp(-0.30, 0.30)), dim=-1)
        jac = jac * self.axis_weights[:, None]
        residual = residual * self.axis_weights
        system = jac @ jac.transpose(-1, -2) + self.damping
        correction = (jac.transpose(-1, -2) @ torch.linalg.solve_ex(system, residual[..., None]).result).squeeze(-1)
        action = torch.zeros_like(q_ref)
        action[:, :12] = (gain * correction).reshape(len(q_ref), 12).clamp(-0.16, 0.16)
        return action
