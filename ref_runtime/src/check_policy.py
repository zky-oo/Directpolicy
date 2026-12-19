"""Check data alignment, denoising, guidance, and rolling-buffer behavior."""

import argparse
import json

import torch
from torch.utils.data._utils.collate import default_collate

from policy import Diffusion, JointDenoiser, sample_two_steps, velocity_cost
from teacher_recording_v2.teacher_dataset import TeacherDataset
from train import move_batch


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--manifest", required=True)
    parser.add_argument("--normalizer", required=True)
    args = parser.parse_args()
    device = torch.device("cuda:0")
    dataset = TeacherDataset(args.manifest, split="train", normalizer=args.normalizer,
                             velocity_dropout=0.0, velocity_commands_only=True)
    raw = default_collate([dataset[0], dataset[len(dataset) // 2]])
    batch = move_batch(raw, device)
    norm = json.load(open(args.normalizer))["fields"]["future_state"]
    mean = torch.tensor(norm["mean"], device=device)
    std = torch.tensor(norm["std"], device=device)
    model = JointDenoiser().to(device).eval()
    diffusion = Diffusion(device)

    synthetic = torch.zeros(1, 20, 208, device=device)
    synthetic[..., 91] = 0.5
    synthetic[..., 184] = 1.0
    synthetic[..., 191] = 0.25
    command = torch.tensor([[0.5, 0.0, 0.25]], device=device)
    assert velocity_cost(synthetic, command, torch.zeros_like(mean), torch.ones_like(std)) < 1e-10

    target = batch["future_state"].detach().clone().requires_grad_(True)
    physical = torch.tensor([[0.5, 0.0, 0.0], [0.5, 0.0, 0.0]], device=device)
    before = velocity_cost(target, physical, mean, std)
    gradient, = torch.autograd.grad(before, target)
    assert torch.isfinite(gradient).all()
    assert torch.count_nonzero(gradient[..., 192:196]) == 0
    after = velocity_cost((target - 0.001 * gradient).detach(), physical, mean, std)
    assert after < before

    t = torch.full((2, 20), 99, dtype=torch.long, device=device)
    clean = batch["action"]
    noise = torch.randn_like(clean)
    noisy = diffusion.q_sample(clean, t, noise)
    recovered = diffusion.ddim_step(noisy, clean, t, torch.full_like(t, -1))
    assert torch.allclose(recovered, clean, atol=1e-6)

    torch.manual_seed(901)
    base, _, base_buffer = sample_two_steps(model, diffusion, batch["obs"], norm)
    torch.manual_seed(901)
    guided, _, guided_buffer = sample_two_steps(
        model, diffusion, batch["obs"], norm, physical, guidance_scale=1.0
    )
    effect = (guided[:, :4] - base[:, :4]).abs().max()
    assert torch.isfinite(guided).all() and effect > 1e-7
    assert base_buffer["state"].shape == (2, 16, 204)
    assert guided_buffer["action"].shape == (2, 16, 29)
    rolled, future, _ = sample_two_steps(
        model, diffusion, batch["obs"], norm, physical, guidance_scale=1.0,
        buffer=guided_buffer,
        anchor_delta={'translation_old': torch.zeros(2, 3, device=device),
                      'yaw_delta': torch.zeros(2, device=device)},
    )
    assert rolled.shape == (2, 20, 29) and future.shape == (2, 20, 208)
    assert torch.isfinite(rolled).all() and torch.isfinite(future).all()
    print(json.dumps({
        "event": "policy_check_passed",
        "samples": 2,
        "synthetic_heading": True,
        "contact_gradient_zero": True,
        "guidance_gradient_cost_before": float(before),
        "guidance_gradient_cost_after": float(after),
        "first_action_guidance_max_difference": float(effect),
        "rolling_buffer": True,
    }), flush=True)


if __name__ == "__main__":
    main()
