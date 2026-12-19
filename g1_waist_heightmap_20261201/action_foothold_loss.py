"""Exact differentiable PyTorch G1 leg FK and direct action-head foothold supervision."""
import math
import torch
from torch import nn
from torch.nn import functional as F

from foothold_loss import (
    HEEL,
    SOLE,
    TOE,
    foothold_points,
    masked_mean,
    rot6d_to_matrix,
    sample_support,
    sample_terrain,
    terrain_maps,
)
from policy import CONTACT_SLICE, STATE_DIM, continuous_state


def _rpy_matrix(r, p, y):
    def rx(a):
        c, s = math.cos(a), math.sin(a)
        return ((1.0, 0.0, 0.0), (0.0, c, -s), (0.0, s, c))

    def ry(a):
        c, s = math.cos(a), math.sin(a)
        return ((c, 0.0, s), (0.0, 1.0, 0.0), (-s, 0.0, c))

    def rz(a):
        c, s = math.cos(a), math.sin(a)
        return ((c, -s, 0.0), (s, c, 0.0), (0.0, 0.0, 1.0))

    mat = lambda m: torch.tensor(m, dtype=torch.float64)
    return (mat(rz(y)) @ mat(ry(p)) @ mat(rx(r))).to(torch.float32)


def _axis_rot(angle, axis_idx):
    """Batched elementary rotation around axis 0 (x), 1 (y), or 2 (z)."""
    c = torch.cos(angle)
    s = torch.sin(angle)
    one = torch.ones_like(c)
    zero = torch.zeros_like(c)
    if axis_idx == 0:
        row0 = torch.stack((one, zero, zero), dim=-1)
        row1 = torch.stack((zero, c, -s), dim=-1)
        row2 = torch.stack((zero, s, c), dim=-1)
    elif axis_idx == 1:
        row0 = torch.stack((c, zero, s), dim=-1)
        row1 = torch.stack((zero, one, zero), dim=-1)
        row2 = torch.stack((-s, zero, c), dim=-1)
    elif axis_idx == 2:
        row0 = torch.stack((c, -s, zero), dim=-1)
        row1 = torch.stack((s, c, zero), dim=-1)
        row2 = torch.stack((zero, zero, one), dim=-1)
    else:
        raise ValueError("Invalid axis index: {}".format(axis_idx))
    return torch.stack((row0, row1, row2), dim=-2)


class G1LegFK(nn.Module):
    """Differentiable 6-DOF left/right G1 leg FK from g1_29dof_rev_1_0.urdf."""

    # (xyz_left, xyz_right) for hip_pitch, hip_roll, hip_yaw, knee, ankle_pitch, ankle_roll
    _XYZ_LEFT = (
        (0.0, 0.064452, -0.1027),
        (0.0, 0.052, -0.030465),
        (0.025001, 0.0, -0.12412),
        (-0.078273, 0.0021489, -0.17734),
        (0.0, -9.4445e-05, -0.30001),
        (0.0, 0.0, -0.017558),
    )
    _XYZ_RIGHT = (
        (0.0, -0.064452, -0.1027),
        (0.0, -0.052, -0.030465),
        (0.025001, 0.0, -0.12412),
        (-0.078273, -0.0021489, -0.17734),
        (0.0, 9.4445e-05, -0.30001),
        (0.0, 0.0, -0.017558),
    )
    _RPY = (
        (0.0, 0.0, 0.0),
        (0.0, -0.1749, 0.0),
        (0.0, 0.0, 0.0),
        (0.0, 0.1749, 0.0),
        (0.0, 0.0, 0.0),
        (0.0, 0.0, 0.0),
    )
    # Axes: y, x, z, y, y, x
    AXES = (1, 0, 2, 1, 1, 0)
    SOLE_OFFSET = (0.035, 0.0, -0.035)
    POINT_OFFSETS = (
        (0.035, 0.0, -0.035),   # SOLE
        (0.120, 0.0, -0.035),   # TOE
        (-0.050, 0.0, -0.035),  # HEEL
    )

    def __init__(self):
        super().__init__()
        xyz = torch.tensor((self._XYZ_LEFT, self._XYZ_RIGHT), dtype=torch.float32)  # (2, 6, 3)
        origin_r = torch.stack([_rpy_matrix(*rpy) for rpy in self._RPY], dim=0)     # (6, 3, 3)
        self.register_buffer("xyz", xyz)
        self.register_buffer("origin_r", origin_r)
        self.register_buffer("sole_offset", torch.tensor(self.SOLE_OFFSET, dtype=torch.float32))
        self.register_buffer("point_offsets", torch.tensor(self.POINT_OFFSETS, dtype=torch.float32))

    def forward_kinematics(self, q_12):
        """Return ankle_roll_link (pos, rot) in pelvis body frame: (..., 2, 3), (..., 2, 3, 3)."""
        if q_12.shape[-1] != 12:
            raise ValueError("Expected 12 leg joints, got shape {}".format(tuple(q_12.shape)))
        q_legs = q_12.reshape(*q_12.shape[:-1], 2, 6)
        dtype = q_legs.dtype
        xyz = self.xyz.to(dtype=dtype)
        origin_r = self.origin_r.to(dtype=dtype)
        batch_shape = q_legs.shape[:-1]  # (..., 2)
        pos = torch.zeros((*batch_shape, 3), device=q_legs.device, dtype=dtype)
        rot = torch.eye(3, device=q_legs.device, dtype=dtype).expand(*batch_shape, 3, 3).clone()
        for j, axis_idx in enumerate(self.AXES):
            pos = pos + torch.einsum("...ij,fj->...fi" if False else "...ij,...j->...i", rot, xyz[:, j])
            pre_r = rot @ origin_r[j]
            rot = pre_r @ _axis_rot(q_legs[..., j], axis_idx)
        return pos, rot

    def forward_points(self, q_12):
        """Return (..., 2, 3[SOLE, TOE, HEEL], 3) foot points in pelvis body frame."""
        pos, rot = self.forward_kinematics(q_12)
        offsets = self.point_offsets.to(dtype=q_12.dtype)
        # rot: (..., 2, 3, 3), offsets: (3, 3) -> (..., 2, 3, 3)
        return pos.unsqueeze(-2) + (rot @ offsets.T).transpose(-2, -1)

    def forward(self, q_12):
        """Return (..., 2, 3) sole positions in pelvis body frame."""
        pos, rot = self.forward_kinematics(q_12)
        offset = self.sole_offset.to(dtype=q_12.dtype)
        return pos + torch.einsum("...ij,j->...i", rot, offset)


class ActionFootholdLoss(nn.Module):
    """Differentiable 3D foothold supervision directly on predicted_action (q_target)."""

    def __init__(self, normalizer):
        super().__init__()
        act_stats = normalizer["fields"]["action"]
        act_mean = torch.as_tensor(act_stats["mean"], dtype=torch.float32)
        act_std = torch.as_tensor(act_stats["std"], dtype=torch.float32)
        if act_mean.shape != (29,) or act_std.shape != (29,) or not (act_std > 0).all():
            raise ValueError("Invalid action normalizer")
        self.register_buffer("act_mean", act_mean)
        self.register_buffer("act_std", act_std)

        state_stats = normalizer["fields"]["future_state"]
        state_mean = torch.as_tensor(state_stats["mean"], dtype=torch.float32)
        state_std = torch.as_tensor(state_stats["std"], dtype=torch.float32)
        if state_mean.shape != (STATE_DIM,) or state_std.shape != state_mean.shape or not (state_std > 0).all():
            raise ValueError("Invalid future_state normalizer")
        self.register_buffer("cont_mean", continuous_state(state_mean))
        self.register_buffer("cont_std", continuous_state(state_std))
        self.fk = G1LegFK()

    def forward(self, predicted_action, gt_action, gt_future_state, height_scan,
                foot_contact=None, stair_mask=None):
        """Return four scalar action-head foothold loss terms.

        predicted_action, gt_action: normalized (B, H, 29)
        gt_future_state: normalized (B, H, 208) or continuous (B, H, 204)
        height_scan: (B, 16, 10)
        """
        if gt_future_state.shape[-1] == STATE_DIM:
            if foot_contact is None:
                foot_contact = gt_future_state[..., CONTACT_SLICE]
            gt_cont = continuous_state(gt_future_state)
        else:
            gt_cont = gt_future_state
            if foot_contact is None:
                raise ValueError("Continuous teacher state requires raw foot_contact")

        pred_q = predicted_action.float() * self.act_std + self.act_mean
        gt_q = gt_action.detach().float() * self.act_std + self.act_mean
        gt_state = gt_cont.detach().float() * self.cont_std + self.cont_mean

        pts_pred_b = self.fk.forward_points(pred_q[..., :12])
        pts_gt_b = self.fk.forward_points(gt_q[..., :12])
        delta_pts_b = pts_pred_b - pts_gt_b

        r_root_h = rot6d_to_matrix(gt_state[..., 183:189])
        delta_pts_h = torch.einsum("btij,btfpj->btfpi", r_root_h, delta_pts_b)
        gt_pts_h = foothold_points(gt_state)
        pred_pts_h = gt_pts_h + delta_pts_h

        height, edge, valid = terrain_maps(height_scan.detach().to(pred_pts_h.dtype))
        pred_xy = pred_pts_h[..., :2]
        gt_xy = gt_pts_h[..., :2]
        pred_h = sample_terrain(height, pred_xy)
        gt_h = sample_terrain(height, gt_xy)
        supported = sample_support(valid, pred_xy.detach()) & sample_support(valid, gt_xy)
        stance = (foot_contact > 0.5).unflatten(-1, (2, 2)).any(-1)

        # 1. L_act_fk_pos: Smooth-L1 on delta_sole_h (2x x/z, 1x y, 3x boost on stair/approach ticks)
        delta_sole_h = delta_pts_h[..., SOLE, :]
        fk_pos_elem = F.smooth_l1_loss(delta_sole_h, torch.zeros_like(delta_sole_h),
                                       beta=0.02, reduction="none")
        axis_weights = delta_sole_h.new_tensor((2.0, 1.0, 2.0))
        scan_stair = (height.amax((-2, -1)) - height.amin((-2, -1))) > 0.04
        if stair_mask is None:
            is_stair = scan_stair[:, None]
        else:
            is_stair = stair_mask.to(device=delta_sole_h.device, dtype=torch.bool)
            if is_stair.ndim == 1:
                is_stair = is_stair[:, None]
            is_stair = is_stair | scan_stair[:, None]
        boost = torch.where(is_stair, 3.0, 1.0)[..., None, None]
        l_act_fk_pos = (fk_pos_elem * axis_weights * boost).mean()

        # 2. L_act_edge: edge margin on clean stance ticks
        stance_valid = stance & supported[..., SOLE]
        edge_pred = sample_terrain(edge, pred_xy[..., SOLE, :])
        edge_gt = sample_terrain(edge, gt_xy[..., SOLE, :])
        edge_violation = (edge_pred - 0.35).relu()
        l_act_edge = masked_mean(edge_violation, stance_valid & (edge_gt < 0.35))

        # 3. L_act_clear: swing clearance margin (2.5 cm target cap)
        pred_z = pred_pts_h[..., SOLE, 2]
        gt_z = gt_pts_h[..., SOLE, 2]
        pred_clear = pred_z - pred_h.amax(-1)
        gt_clear = gt_z - gt_h.amax(-1)
        clear_violation = (gt_clear.clamp(max=0.025) - pred_clear).relu()
        l_act_clear = masked_mean(clear_violation, ~stance & supported.all(-1))

        # 4. L_act_stance_z: stance sole ground contact height match
        pred_gap = pred_z - pred_h[..., SOLE]
        gt_gap = gt_z - gt_h[..., SOLE]
        stance_error = F.smooth_l1_loss(pred_gap, gt_gap, beta=0.02, reduction="none")
        l_act_stance_z = masked_mean(stance_error, stance_valid)

        return {
            "L_act_fk_pos": l_act_fk_pos,
            "L_act_edge": l_act_edge,
            "L_act_clear": l_act_clear,
            "L_act_stance_z": l_act_stance_z,
        }
