"""P1 mixed objective. Only BC observes future supervision."""
import torch
from torch import nn
from torch.nn import functional as F

from rt_loss import Objective, _deployment_old_weight

BC_WEIGHT = 0.70
D_WEIGHT = 0.30
P_UNCOND = 0.15
BC_BACKBONE_STEP = 30000


class _ForceNoAutocastCache:
    """Force every nested autocast context to disable its cast cache.

    rt_loss.Objective creates its own bf16 autocast scopes without passing
    cache_enabled. Nested autocast would otherwise re-enable the cast cache
    inside the wrapped BC branch and could detach casts made under the
    first-pass no_grad path. Wrapping torch.autocast for the duration of the
    BC call keeps the existing Objective unmodified while guaranteeing
    cache_enabled=False for every BC model forward.
    """

    def __enter__(self):
        self._original = torch.autocast
        original = self._original

        def wrapped(*args, **kwargs):
            kwargs["cache_enabled"] = False
            return original(*args, **kwargs)

        torch.autocast = wrapped
        return self

    def __exit__(self, exc_type, exc, tb):
        torch.autocast = self._original
        return False


def two_pass(model, diffusion, obs, *, amp=False, trace=False):
    """Differentiable CFG-off, det_z0. Encode one pointmap memory for both passes."""
    if diffusion.num_steps != 100 or diffusion.schedule != "cosine_zero_snr_v2":
        raise ValueError("P1 requires 100-step cosine_zero_snr_v2")
    device = obs["state"].device
    shape = (len(obs["state"]), 20)
    obs = dict(obs, command_valid=torch.ones_like(obs["base_velocity_valid"], dtype=torch.bool))
    high = torch.full(shape, 99, dtype=torch.long, device=device)
    middle = torch.full_like(high, 49)
    action = torch.zeros((*shape, 29), dtype=torch.float32, device=device)
    state = torch.zeros((*shape, 204), dtype=torch.float32, device=device)
    with torch.autocast(device.type, dtype=torch.bfloat16, enabled=amp, cache_enabled=False):
        memory = model.encode_pointmap(obs)
        p, q, _ = model(obs, action, state, high, high, pm_condition=memory)
    with torch.autocast(device.type, enabled=False, cache_enabled=False):
        c = diffusion.alpha_bar[49].float().sqrt()
        a49, s49 = c * p.float(), c * q.float()
    with torch.autocast(device.type, dtype=torch.bfloat16, enabled=amp, cache_enabled=False):
        u, _, _ = model(obs, a49, s49, middle, middle, pm_condition=memory)
    if trace:
        return u.float(), (p, q, a49, s49)
    return u.float()


@torch.no_grad()
def diagnostics(z, y, meta, std, mean):
    weight = _deployment_old_weight(meta["cmd"], meta["prev_cmd"])
    weight = torch.where(meta["prev_ready"], weight, torch.zeros_like(weight))
    fused = torch.lerp(z, meta["prev_fused4"][:, 1], weight[:, None])
    stats = dict(d_raw_mae_rad=((z - y) * std).abs().mean(),
                 d_fused_mae_rad=((fused - y) * std).abs().mean(),
                 d_old_weight=weight.mean())
    if "student_target" in meta:
        stats["d_recorded_target_mae_rad"] = (meta["student_target"] - (mean + std * y)).abs().mean()
    if "limits" in meta and "stand" in meta:
        decoded = mean + fused * std
        upper = meta["upper"]
        if "scales" in meta:
            raw = ((decoded - meta["defaults"]) / meta["scales"]).clamp(-100, 100)
            decoded = meta["defaults"] + raw * meta["scales"]
        target = torch.lerp(meta["stand"], decoded, meta["alpha"][:, None])
        target[:, 15:] = torch.clamp(target[:, 15:], upper - .2, upper + .2)
        limits = meta["limits"]
        target = torch.clamp(target, limits[..., 0] + .025, limits[..., 1] - .025)
        stats["d_target_mae_rad"] = (target - (mean + std * y)).abs().mean()
    return stats


def dagger_loss(model, diffusion, batch, std, mean, *, amp=False, beta=1.0):
    obs, y, meta = batch
    action = two_pass(model, diffusion, obs, amp=amp)
    with torch.autocast(action.device.type, enabled=False, cache_enabled=False):
        z = action[:, 0, :]
        if y.shape != z.shape:
            raise ValueError("D supervision is strictly one 29-vector per example")
        loss = F.smooth_l1_loss(z, y.float(), beta=float(beta), reduction="mean")
        return loss, diagnostics(z, y.float(), meta, std, mean)


def gradient_report(model, bc, d):
    """Local unweighted VJPs only. Do not accumulate .grad or start a DDP reduction."""
    params = tuple(p for p in model.parameters() if p.requires_grad)
    g = torch.autograd.grad(bc, params, retain_graph=True, allow_unused=True)
    h = torch.autograd.grad(d, params, retain_graph=True, allow_unused=True)
    def dot(a, b):
        return torch.stack([(x.float() * y.float()).sum() for x, y in zip(a, b)
                            if x is not None and y is not None]).sum()
    ng, nh = dot(g, g).sqrt(), dot(h, h).sqrt()
    return dict(bc_grad_norm=ng, d_grad_norm=nh,
                grad_cosine=dot(g, h) / (ng * nh).clamp_min(1.e-20))


class DaggerObjective(nn.Module):
    def __init__(self, norm, d_beta=1.0):
        super().__init__()
        self.bc = Objective(norm)
        self.d_beta = float(d_beta)
        for key in ("mean", "std"):
            self.register_buffer(key, torch.tensor(norm["fields"]["action"][key], dtype=torch.float32))

    def forward(self, model, diffusion, batch, pair_rows, following, dagger, step, audit=False):
        device = batch["action"].device
        # Objective's own autocast scopes are forced to cache_enabled=False.
        with _ForceNoAutocastCache():
            with torch.autocast(device.type, enabled=False, cache_enabled=False):
                bc, terms = self.bc(model, diffusion, batch, pair_rows, following,
                                    BC_BACKBONE_STEP + step)
        d, readouts = dagger_loss(model, diffusion, dagger, self.std, self.mean,
                                  amp=self.training and device.type == "cuda",
                                  beta=self.d_beta)
        with torch.autocast(device.type, enabled=False, cache_enabled=False):
            total = BC_WEIGHT * bc.float() + D_WEIGHT * d.float()
            terms.update(readouts)
            terms.update(loss_bc=bc.detach(), loss_d=d.detach(), loss=total.detach())
            if audit:
                terms.update(gradient_report(model, bc, d))
        return total, terms


class DaggerTrainModule(nn.Module):
    """The sole DDP boundary. Save self.model.state_dict() without wrapper keys."""
    def __init__(self, model, objective):
        super().__init__()
        self.model = model
        self.objective = objective

    def forward(self, *args, **kwargs):
        return self.objective(self.model, *args, **kwargs)

