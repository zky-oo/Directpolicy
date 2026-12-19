"""Differentiable foothold supervision in the anchor pelvis-heading frame."""
import torch
from torch import nn
from torch.nn import functional as F

from policy import CONTACT_SLICE, STATE_DIM, continuous_state

DX = 1.6 / 15
DY = 1.0 / 9
SOLE, TOE, HEEL = range(3)


def rot6d_to_matrix(r6):
    c1 = F.normalize(r6[..., :3], dim=-1, eps=1e-6)
    second = r6[..., 3:]
    c2 = F.normalize(second - c1 * (c1 * second).sum(-1, keepdim=True), dim=-1, eps=1e-6)
    c3 = torch.cross(c1, c2, dim=-1)
    return torch.stack((c1, c2, c3), dim=-1)


def foothold_points(state):
    """Return (batch, ticks, feet, sole/toe/heel, xyz) in meters."""
    ankle = state[..., 54:60].unflatten(-1, (2, 3))
    rotation = rot6d_to_matrix(state[..., 192:204].unflatten(-1, (2, 6)))
    offsets = state.new_tensor(((0.035, 0, -0.035), (0.120, 0, -0.035),
                                (-0.050, 0, -0.035)))
    return ankle.unsqueeze(-2) + (rotation @ offsets.T).transpose(-2, -1)


def terrain_maps(height_scan):
    height = -(height_scan + 0.7)
    valid = height_scan.abs() < 0.495
    sx = (height[:, 1:, :] - height[:, :-1, :]).abs() / DX
    sy = (height[:, :, 1:] - height[:, :, :-1]).abs() / DY
    adjacent_x = torch.maximum(F.pad(sx, (0, 0, 1, 0)), F.pad(sx, (0, 0, 0, 1)))
    adjacent_y = torch.maximum(F.pad(sy, (1, 0)), F.pad(sy, (0, 1)))
    slopes = torch.maximum(adjacent_x, adjacent_y)
    edge = F.max_pool2d(slopes[:, None], 3, stride=1, padding=1)[:, 0]
    return height, edge, valid


def sample_terrain(terrain, xy):
    """Sample (B, H[x], W[y]) at (B, ..., 2[x,y])."""
    grid = torch.stack((xy[..., 1] / 0.5, xy[..., 0] / 0.8), dim=-1)
    sampled = F.grid_sample(terrain[:, None], grid.reshape(xy.shape[0], -1, 1, 2),
                            mode="bilinear", padding_mode="border", align_corners=True)
    return sampled.reshape(xy.shape[:-1])


def sample_support(valid, xy):
    return ((xy[..., 0].abs() <= 0.78) & (xy[..., 1].abs() <= 0.48)
            & (sample_terrain(valid.to(xy.dtype), xy) > 0.95))


def masked_mean(values, mask):
    return torch.where(mask, values, 0.0).sum() / mask.sum().clamp_min(1)


class FootholdLoss(nn.Module):
    def __init__(self, normalizer):
        super().__init__()
        stats = normalizer["fields"]["future_state"]
        mean = torch.as_tensor(stats["mean"], dtype=torch.float32)
        std = torch.as_tensor(stats["std"], dtype=torch.float32)
        if mean.shape != (STATE_DIM,) or std.shape != mean.shape or not (std > 0).all():
            raise ValueError("Invalid future_state normalizer")
        self.register_buffer("cont_mean", continuous_state(mean))
        self.register_buffer("cont_std", continuous_state(std))

    def forward(self, predicted_state, gt_future_state, height_scan, foot_contact=None):
        """Return four scalar terms. Both states use normalized coordinates.

        The teacher state may be full or continuous. Supply raw foot contacts
        explicitly when the teacher state has already had its contacts removed.
        """
        if gt_future_state.shape[-1] == STATE_DIM:
            if foot_contact is None:
                foot_contact = gt_future_state[..., CONTACT_SLICE]
            gt_cont = continuous_state(gt_future_state)
        else:
            gt_cont = gt_future_state
            if foot_contact is None:
                raise ValueError("Continuous teacher state requires raw foot_contact")
        gt_cont = gt_cont.detach()
        pred = foothold_points(predicted_state * self.cont_std + self.cont_mean)
        gt = foothold_points(gt_cont * self.cont_std + self.cont_mean)
        height, edge, valid = terrain_maps(height_scan.detach().to(pred.dtype))
        pred_xy, gt_xy = pred[..., :2], gt[..., :2]
        pred_h, gt_h = sample_terrain(height, pred_xy), sample_terrain(height, gt_xy)
        supported = sample_support(valid, pred_xy.detach()) & sample_support(valid, gt_xy)
        stance = (foot_contact > 0.5).unflatten(-1, (2, 2)).any(-1)
        pred_z, gt_z = pred[..., SOLE, 2], gt[..., SOLE, 2]
        # Subtract clearance before applying the margin to preserve exact
        # cancellation even when the teacher sole is below the sampled ground.
        pred_clear = pred_z - pred_h.amax(-1)
        gt_clear = gt_z - gt_h.amax(-1)
        clear_violation = (gt_clear.clamp(max=0.02) - pred_clear).relu()
        swing_error = F.smooth_l1_loss(clear_violation, torch.zeros_like(clear_violation),
                                       beta=0.02, reduction="none")
        pred_gap = pred_z - pred_h[..., SOLE]
        gt_gap = gt_z - gt_h[..., SOLE]
        stance_error = F.smooth_l1_loss(pred_gap, gt_gap, beta=0.02, reduction="none")
        stance_valid = stance & supported[..., SOLE]
        edge_pred = sample_terrain(edge, pred_xy[..., SOLE, :])
        edge_gt = sample_terrain(edge, gt_xy[..., SOLE, :])
        edge_violation = (edge_pred - 0.35).relu()
        edge_error = F.smooth_l1_loss(edge_violation, torch.zeros_like(edge_violation),
                                      beta=0.10, reduction="none")
        return {
            "L_foot_pos": F.smooth_l1_loss(predicted_state[..., 54:60], gt_cont[..., 54:60])
            + F.smooth_l1_loss(pred, gt, beta=0.05),
            "L_swing_clear": masked_mean(swing_error, ~stance & supported.all(-1)),
            "L_stance_z": masked_mean(stance_error, stance_valid),
            "L_edge": masked_mean(edge_error,
                                  stance_valid & (edge_gt < 0.35)),
        }


def foothold_loss(predicted_state, gt_future_state, height_scan, normalizer, foot_contact=None):
    criterion = FootholdLoss(normalizer).to(device=predicted_state.device, dtype=predicted_state.dtype)
    return criterion(predicted_state, gt_future_state, height_scan, foot_contact)
