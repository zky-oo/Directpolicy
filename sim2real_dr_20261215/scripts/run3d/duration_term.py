"""Duration-aware torque penalty for G1 Run3D (standalone PyTorch).

duration_cost(torques, limits) -> [N]
  r = |torques| / limits                     [N, 10, 15]
  w = clamp((r - 0.85) / 0.10, 0, 1)         linear ramp 0.85 -> 0.95, then held at 1
  cost = w.mean(dim=1).sum(dim=1)            mean over 10 substeps per joint, sum over 15 joints

No GPU-to-host synchronization: only shape/dtype metadata are inspected and the
value path uses pure elementwise tensor ops (no .item(), .cpu(), .any(), boolean
indexing, etc.). limits must be strictly positive; that precondition is not
value-checked at runtime precisely to avoid a device sync.
"""

from __future__ import annotations

import torch

SUBSTEPS = 10
NUM_JOINTS = 15
RAMP_START = 0.85
RAMP_END = 0.95
_RAMP_SPAN = RAMP_END - RAMP_START


def duration_cost(torques: torch.Tensor, limits: torch.Tensor) -> torch.Tensor:
    """Per-sample sustained high-torque cost.

    Args:
        torques: [N, 10, 15] commanded torques per physics substep.
        limits: [15] strictly positive torque upper limits (same units as torques).

    Returns:
        [N] tensor with one scalar cost per sample.
    """
    if not isinstance(torques, torch.Tensor) or not isinstance(limits, torch.Tensor):
        raise TypeError("torques and limits must be torch.Tensor")
    if torques.ndim != 3 or torques.shape[1] != SUBSTEPS or torques.shape[2] != NUM_JOINTS:
        raise ValueError(
            f"torques must have shape [N, {SUBSTEPS}, {NUM_JOINTS}], got {tuple(torques.shape)}"
        )
    if limits.ndim != 1 or limits.shape[0] != NUM_JOINTS:
        raise ValueError(f"limits must have shape [{NUM_JOINTS}], got {tuple(limits.shape)}")
    if not torques.is_floating_point() or not limits.is_floating_point():
        raise TypeError("torques and limits must be floating-point tensors")

    lim = limits.to(device=torques.device, dtype=torques.dtype)
    ratio = torques.abs() / lim  # [N, 10, 15], broadcasts over N and substeps
    weight = ((ratio - RAMP_START) / _RAMP_SPAN).clamp(min=0.0, max=1.0)
    return weight.mean(dim=1).sum(dim=1)  # [N, 15] -> [N]


def test_duration_cost_cpu() -> None:
    """CPU tests: sign symmetry, equal-peak/different-duration, 15-joint coverage, 0.90."""
    limits = torch.linspace(40.0, 120.0, NUM_JOINTS, dtype=torch.float32)

    # 1) Positive / negative torque symmetry (bitwise identical via abs).
    g = torch.Generator().manual_seed(0)
    raw = torch.rand(4, SUBSTEPS, NUM_JOINTS, generator=g) * 1.2 * limits
    pos = duration_cost(raw, limits)
    neg = duration_cost(-raw, limits)
    assert pos.shape == (4,), pos.shape
    assert torch.equal(pos, neg)
    assert torch.allclose(pos, duration_cost(raw.abs(), limits), atol=0.0, rtol=0.0)

    # 2) Ramp checkpoints: 0 below 0.85, linear 0.85..0.95, 1 above 0.95; 0.90 -> 0.5.
    for ratio, w in [(0.0, 0.0), (0.80, 0.0), (0.85, 0.0), (0.90, 0.5), (0.95, 1.0), (1.30, 1.0)]:
        t = ratio * limits
        t = t.unsqueeze(0).unsqueeze(0).expand(1, SUBSTEPS, NUM_JOINTS).contiguous()
        got = duration_cost(t, limits)
        assert got.shape == (1,), got.shape
        assert torch.allclose(got, torch.tensor([NUM_JOINTS * w], dtype=torch.float32), atol=1e-5), (
            f"ratio {ratio}: got {got.item()}, expected {NUM_JOINTS * w}"
        )

    # 3) Same peak magnitude, different duration -> different cost (mean over 10 substeps).
    peaks = torch.zeros(3, SUBSTEPS, NUM_JOINTS, dtype=torch.float32)
    for i, active in enumerate([1, 5, 10]):
        peaks[i, :active, 0] = 0.95 * limits[0]  # weight 1.0 on `active` substeps, joint 0 only
    expected = torch.tensor([0.1, 0.5, 1.0], dtype=torch.float32)
    got = duration_cost(peaks, limits)
    assert got.shape == (3,), got.shape
    assert torch.allclose(got, expected, atol=1e-5), got

    # 4) All 15 joints covered independently, with per-joint limit scaling.
    single = torch.zeros(NUM_JOINTS, SUBSTEPS, NUM_JOINTS, dtype=torch.float32)
    for j in range(NUM_JOINTS):
        single[j, :, j] = limits[j]  # ratio 1.0 for joint j only -> cost 1.0
    per_joint = duration_cost(single, limits)
    assert torch.allclose(per_joint, torch.ones(NUM_JOINTS), atol=1e-5), per_joint

    all_j = (0.90 * limits).expand(1, SUBSTEPS, NUM_JOINTS).contiguous()
    total = duration_cost(all_j, limits)
    assert torch.allclose(total, torch.tensor([0.5 * NUM_JOINTS]), atol=1e-5), total
    # 0.90 ramp is 0.5 on every joint regardless of absolute limit magnitude.
    scale = 3.0
    total_scaled = duration_cost(all_j * scale, limits * scale)
    assert torch.allclose(total_scaled, total, atol=1e-6)

    # 5) N=0 and N=1 shape handling.
    assert duration_cost(torch.zeros(0, SUBSTEPS, NUM_JOINTS), limits).shape == (0,)
    assert duration_cost(torch.zeros(1, SUBSTEPS, NUM_JOINTS), limits).shape == (1,)

    # 6) Autograd flows and gradient is zero below the ramp start.
    t = (0.90 * limits).expand(2, SUBSTEPS, NUM_JOINTS).clone().requires_grad_(True)
    out = duration_cost(t, limits)
    out.sum().backward()
    assert t.grad is not None and t.grad.shape == t.shape
    low = torch.zeros(1, SUBSTEPS, NUM_JOINTS, requires_grad=True)
    duration_cost(low, limits).sum().backward()
    assert torch.equal(low.grad, torch.zeros_like(low))

    # 7) Wrong shapes / dtypes raise.
    def expect(exc, fn):
        try:
            fn()
        except exc:
            return
        raise AssertionError(f"expected {exc.__name__}")

    expect(ValueError, lambda: duration_cost(torch.zeros(10, NUM_JOINTS), limits))
    expect(ValueError, lambda: duration_cost(torch.zeros(2, 9, NUM_JOINTS), limits))
    expect(ValueError, lambda: duration_cost(torch.zeros(2, SUBSTEPS, 14), limits))
    expect(ValueError, lambda: duration_cost(torch.zeros(2, SUBSTEPS, NUM_JOINTS, 1), limits))
    expect(ValueError, lambda: duration_cost(torch.zeros(2, SUBSTEPS, NUM_JOINTS), torch.ones(14)))
    expect(ValueError, lambda: duration_cost(torch.zeros(2, SUBSTEPS, NUM_JOINTS), torch.ones(1, NUM_JOINTS)))
    expect(TypeError, lambda: duration_cost(torch.zeros(2, SUBSTEPS, NUM_JOINTS, dtype=torch.int64), limits))
    expect(TypeError, lambda: duration_cost(torch.zeros(2, SUBSTEPS, NUM_JOINTS), torch.ones(NUM_JOINTS, dtype=torch.int64)))


if __name__ == "__main__":
    test_duration_cost_cpu()
    print("duration_cost CPU tests passed")
