"""R8-v2 training objective: diffusion + deployment-aligned adjacent + foothold.

The base and foothold terms are the original PointMap training terms.  The
adjacent term keeps the original reconstruction + consistency + executed
structure, but aligns prediction and temporal fusion with deployment:

* two-pass DDIM uses zero initial noise (det_z0=True), matching
  PointMapStudentAdapter.plan and bc_train.evaluate_val;
* Only pairs with both command histories valid supervise any adjacent term.
  CFG dropout still trains the base and foothold branches. Fixed-size forwards
  keep DDP calls identical across ranks, even with zero valid pairs.
* reconstruction uses the first 4 predicted ticks; consistency uses the 3-tick
  overlap and weights each pair's squared error by the same runtime command
  continuity used by fusion, then averages over all valid pairs including jumps;
* executed uses PointMapStudentAdapter.plan's moving/standing and command-delta
  weights (W_MOVE=0.75, W_STOP=0.25, threshold 0.01, delta scale 0.1).

On CUDA during training, only the two-pass model computation runs under bf16
autocast; the reconstruction/consistency/executed regressions, foothold terrain
geometry, scalar total, and validation `predict()` stay float32.

The executed term here is the explicit two-window *pairwise* approximation:
it fuses P_t[:, 1:4] with P_{t+1}[:, :3].  Full deployment recursively fuses
the already-fused previous plan F_t; that needs t-2/t-1 observations and the
previous plan (and timing/episode/reset metadata), which are not part of the
current rt_data.fetch() batch contract.  Pairwise fusion is exact only when
the prior plan has no older contribution (cold start) or older weights are 0.
"""
from __future__ import annotations

from pathlib import Path
import sys

import torch
from torch import nn

HERE = Path(__file__).resolve().parent
REPO_ROOT = HERE.parent
REMOTE_WORK_ROOT = Path("/data/g1_stairs_work")
_MODEL_REL_DIRS = (
    "g1_waist_heightmap_20261201/plan_b_pointmap",
    "g1_head_stairs_20261127",
    "g1_waist_heightmap_20261201",
    "g1_reference_continuity_20261121/src",
    "g1_reference_continuity_20261121/train",
    "ref_runtime/src",
)


def _setup_model_paths() -> None:
    if str(HERE) not in sys.path:
        sys.path.insert(0, str(HERE))
    for rel in _MODEL_REL_DIRS:
        path = REPO_ROOT / rel
        if not path.is_dir():
            path = REMOTE_WORK_ROOT / rel
        if path.is_dir() and str(path) not in sys.path:
            sys.path.insert(0, str(path))


_setup_model_paths()

from foothold_loss import FootholdLoss  # noqa: E402
from g1_noise import training_noise  # noqa: E402
from policy import ACTION_DIM, CONTINUOUS_DIM, HORIZON, losses  # noqa: E402

ADJ_WEIGHT = 0.5
GEOM_RAMP_STEPS = 2000.0
FOOT_WEIGHTS = dict(L_foot_pos=0.25, L_swing_clear=2.0, L_stance_z=2.0, L_edge=0.15)
OVERLAP_STEPS = 3
W_MOVE = 0.75
W_STOP = 0.25
MOVE_THRESHOLD = 0.01
CMD_DELTA_SCALE = 0.1
ADJ_FUSION_MODE = "pairwise_two_window_approx"


def _command_continuity(cmd_curr: torch.Tensor, cmd_prev: torch.Tensor) -> torch.Tensor:
    """Same command continuity used by deployment fusion for a tick pair."""
    delta = (cmd_curr - cmd_prev).abs().amax(dim=-1)
    return torch.clamp(1.0 - delta / CMD_DELTA_SCALE, 0.0, 1.0)


def _deployment_old_weight(cmd_curr: torch.Tensor, cmd_prev: torch.Tensor) -> torch.Tensor:
    """PointMapStudentAdapter.plan old-plan weight for a consecutive tick pair."""
    continuity = _command_continuity(cmd_curr, cmd_prev)
    moving = cmd_curr.abs().amax(dim=-1) >= MOVE_THRESHOLD
    return torch.where(moving, 1.0 - W_MOVE, 1.0 - W_STOP) * continuity


def _pair_mean(values, valid):
    """Exclude unconditional pairs from both numerator and denominator."""
    if valid is None:
        return values.mean()
    return values.masked_fill(~valid, 0.0).sum() / valid.sum().clamp_min(1)


def _pair_mse(pred, target):
    return (pred - target).square().flatten(1).mean(dim=1)


def _consistency_loss(
    earlier: torch.Tensor,
    later: torch.Tensor,
    cmd_curr: torch.Tensor,
    cmd_prev: torch.Tensor,
    valid=None,
) -> torch.Tensor:
    """Average continuity-weighted overlap MSE without rescaling by continuity."""
    per_pair = _pair_mse(earlier, later)
    continuity = _command_continuity(cmd_curr, cmd_prev)
    return _pair_mean(continuity * per_pair, valid)


def _fuse_pairwise(earlier: torch.Tensor, later: torch.Tensor, weight_old: torch.Tensor) -> torch.Tensor:
    """Deployment slot-[:3] fusion with raw earlier plan (pairwise approximation)."""
    return later.lerp(earlier, weight_old[:, None, None])


class _LossAdapter:
    """Expose the base model call used by policy.losses and encode_pointmap."""

    def __init__(self, model: nn.Module):
        self.model = model
        self.predicted_state = None

    def encode_depth(self, obs):
        base = self.model.module if hasattr(self.model, "module") else self.model
        return base.encode_pointmap(obs)

    def __call__(self, obs, action, state, action_t, state_t, depth_condition=None):
        result = self.model(obs, action, state, action_t, state_t, pm_condition=depth_condition)
        if depth_condition is None:
            self.predicted_state = result[1]
        return result


def _training_amp_enabled(training: bool, device_type: str) -> bool:
    return bool(training and device_type == "cuda")


def _two_pass_predictions(adapter: _LossAdapter, diffusion, obs, shape, *, amp: bool = False):
    """Zero-initial-noise two-pass DDIM action prediction (deployment det_z0=True)."""
    device_type = obs["state"].device.type
    # Cached casts created under no_grad at t99 can detach t49 from the
    # model weights. Disable caching for both passes, even inside outer AMP.
    with torch.autocast(device_type=device_type, dtype=torch.bfloat16, enabled=bool(amp),
                        cache_enabled=False):
        device = obs["state"].device
        high = torch.full(shape, diffusion.num_steps - 1, dtype=torch.long, device=device)
        mid = high - diffusion.num_steps // 2
        action = torch.zeros((*shape, ACTION_DIM), device=device)
        state = torch.zeros((*shape, CONTINUOUS_DIM), device=device)
        depth = adapter.encode_depth(obs)
        with torch.no_grad():
            a0, s0, _ = adapter(obs, action, state, high, high, depth_condition=depth.detach())
            action = diffusion.ddim_step(action, a0.float(), high, mid)
            state = diffusion.ddim_step(state, s0.float(), high, mid)
        return adapter(obs, action, state, mid, mid, depth_condition=depth)[0].float()


@torch.no_grad()
def predict(model, diffusion, obs):
    """[B, 20, 29] standardized zero-noise two-pass CFG-off conditional action."""
    obs = dict(obs)
    obs.pop("command_valid", None)
    batch_size = obs["state"].shape[0]
    adapter = _LossAdapter(model)
    return _two_pass_predictions(adapter, diffusion, obs, (batch_size, HORIZON))


class Objective(nn.Module):
    def __init__(self, norm):
        super().__init__()
        self.foothold = FootholdLoss(norm)

    def forward(self, model, diffusion, batch, pair_rows, following, step):
        adapter = _LossAdapter(model)
        noise = training_noise(batch, diffusion)
        device_type = batch["action"].device.type
        amp = _training_amp_enabled(self.training, device_type)
        with torch.autocast(device_type=device_type, dtype=torch.bfloat16, enabled=amp):
            base, base_terms = losses(adapter, diffusion, batch, fixed_noise=noise)
        base = base.float()
        n_pairs = int(pair_rows.numel())
        with torch.autocast(device_type=device_type, enabled=False):
            foot = self.foothold(adapter.predicted_state.float(), batch["future_state"],
                                 batch["height_scan"])
            geom = sum(FOOT_WEIGHTS[k] * v for k, v in foot.items())
            alpha = 0.25 + 0.75 * diffusion.alpha_bar[noise[1]].mean()
            ramp = min(1.0, float(step) / GEOM_RAMP_STEPS)
            if n_pairs:
                obs = {k: torch.cat((v[pair_rows], following["obs"][k]))
                       for k, v in batch["obs"].items()}
                target = torch.cat((batch["action"][pair_rows], following["action"]))
                # rt_train broadcasts one CFG bit over history and shares it
                # between windows. Reject a partially masked history as well.
                prev_valid, next_valid = obs["command_valid"].all(dim=1).chunk(2)
                pair_valid = prev_valid & next_valid
            else:
                pair_valid = pair_rows.new_empty(0, dtype=torch.bool)
                adj = base.new_zeros(())
                reconstruction = consistency = executed = adj
        if n_pairs:
            preds = _two_pass_predictions(adapter, diffusion, obs, target.shape[:2], amp=amp)
            with torch.autocast(device_type=device_type, enabled=False):
                previous, nxt = preds.float().chunk(2)
                earlier = previous[:, 1:OVERLAP_STEPS + 1]
                later = nxt[:, :OVERLAP_STEPS]
                target_now = following["action"][:, :OVERLAP_STEPS].float()
                rec = _pair_mse(preds[:, :OVERLAP_STEPS + 1],
                                target[:, :OVERLAP_STEPS + 1].float())
                rec_prev, rec_next = rec.chunk(2)
                reconstruction = _pair_mean(0.5 * (rec_prev + rec_next), pair_valid)
                consistency = _consistency_loss(
                    earlier, later, following["cmd_raw"], batch["cmd_raw"][pair_rows],
                    pair_valid,
                )
                weight_old = _deployment_old_weight(following["cmd_raw"],
                                                    batch["cmd_raw"][pair_rows])
                fused = _fuse_pairwise(earlier, later, weight_old)
                executed = _pair_mean(_pair_mse(fused, target_now), pair_valid)
                adj = reconstruction + consistency + executed
        with torch.autocast(device_type=device_type, enabled=False):
            total = base.float() + ADJ_WEIGHT * adj + ramp * alpha * geom
        terms = {
            "base": base.detach(),
            "adj": adj.detach(),
            "geom": geom.detach(),
            "adj_reconstruction": reconstruction.detach(),
            "adj_consistency": consistency.detach(),
            "adj_executed": executed.detach(),
            "alpha": alpha.detach(),
            "ramp": torch.tensor(ramp, device=base.device, dtype=torch.float32),
            "adj_pairs": torch.tensor(n_pairs, device=base.device, dtype=torch.int64),
            "adj_valid_pairs": pair_valid.sum(),
            "command_valid_mean": batch["obs"]["command_valid"].float().mean().detach(),
            "foot_L_foot_pos": foot["L_foot_pos"].detach(),
            "foot_L_swing_clear": foot["L_swing_clear"].detach(),
            "foot_L_stance_z": foot["L_stance_z"].detach(),
            "foot_L_edge": foot["L_edge"].detach(),
        }
        terms.update({k: v.detach().float() for k, v in base_terms.items()})
        return total, terms
