"""Train the depth-conditioned joint diffusion pilot on qualified demonstrations."""

import argparse
import copy
import hashlib
import json
import math
import os
from pathlib import Path
import random
import time

import numpy as np
import torch
from torch.utils.data import DataLoader, Subset

from policy import DIFFUSION_SCHEDULE, POLICY_FORMAT, SMOKE_FORMAT, Diffusion, JointDenoiser, losses, sample_actions
from teacher_recording_v2.teacher_dataset import TeacherDataset
from teacher_transition.command_sampling import build_mixed_loader


POLICY_KEYS = ("state", "depth", "depth_valid", "depth_age", "base_velocity_valid", "command")
ORIGINAL_ROOT = Path("/home/zky/RPL_eval_20261024")
# Audited readable-pool sizes (2026-11-18): frozen manifest minus the 400 deleted
# teacher_recording_v2/crossed_20261107 H5s. Keep exact fail-fast: any further shift refuses to train.
EXPECTED_TRAIN_WINDOWS = 293555
EXPECTED_VAL_WINDOWS = 32465


def sha256(path):
    digest = hashlib.sha256()
    with open(path, "rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def load_manifest(path, data_root):
    manifest = json.loads(Path(path).read_text())
    if len(manifest["episodes"]) < 550:
        raise ValueError("Expected at least the frozen 550-episode mixed manifest")
    if data_root is not None:
        root = Path(data_root).resolve()
        for episode in manifest["episodes"]:
            relative = Path(episode["path"]).relative_to(ORIGINAL_ROOT)
            episode["path"] = str(root / relative)
    return manifest


def move_batch(batch, device):
    return {
        "obs": {key: batch["obs"][key].to(device, non_blocking=True) for key in POLICY_KEYS},
        "action": batch["action"].to(device, non_blocking=True),
        "future_state": batch["future_state"].to(device, non_blocking=True),
    }


def data_loaders(args, seed):
    manifest = load_manifest(args.manifest, args.data_root)
    norm = json.loads(Path(args.normalizer).read_text())
    train = TeacherDataset(manifest, split="train", normalizer=norm, velocity_dropout=0.2,
                           velocity_commands_only=True)
    loader = build_mixed_loader(
        train,
        batch_size=args.batch_size,
        num_workers=args.workers,
        seed=seed,
        balanced_fraction=0.8,
        transition_fraction=0.25,
    )
    if not getattr(args, 'record_readable_cohort', False) and len(train) != EXPECTED_TRAIN_WINDOWS:
        raise ValueError("Training windows differ from audited readable pool")
    if args.overfit_steps:
        return loader, None
    val = TeacherDataset(manifest, split="val", normalizer=norm, velocity_dropout=0.0,
                         velocity_commands_only=True)
    if not getattr(args, 'record_readable_cohort', False) and len(val) != EXPECTED_VAL_WINDOWS:
        raise ValueError("Validation windows differ from audited readable pool")
    generator = torch.Generator().manual_seed(48151)
    indexes = torch.randperm(len(val), generator=generator)[:min(args.val_windows, len(val))]
    validation = DataLoader(Subset(val, indexes.tolist()), batch_size=args.batch_size,
                            num_workers=args.workers, shuffle=False)
    return loader, validation


def fixed_noise(batch, diffusion):
    device = batch["action"].device
    shape = batch["action"].shape[:2]
    return (
        torch.randint(diffusion.num_steps, shape, device=device),
        torch.randint(diffusion.num_steps, shape, device=device),
        torch.randn_like(batch["action"]),
        torch.randn(*shape, 204, device=device),
    )


def validate(model, diffusion, loader, device):
    model.eval()
    total, action, count = 0.0, 0.0, 0
    generation_action, generation_count = 0.0, 0
    device_index = device.index if device.index is not None else 0
    with torch.random.fork_rng(devices=[device_index]):
        torch.manual_seed(78231)
        torch.cuda.manual_seed(78231)
        with torch.no_grad():
            for raw in loader:
                batch = move_batch(raw, device)
                with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
                    loss, parts = losses(model, diffusion, batch)
                size = batch["action"].shape[0]
                total += float(loss) * size
                action += float(parts["action"]) * size
                count += size
                if generation_count < 64:
                    generated, _, _ = sample_actions(model, diffusion, batch['obs'],
                                                      loader.dataset.dataset.normalizer['fields']['future_state'])
                    used = min(size, 64-generation_count)
                    error = torch.nn.functional.smooth_l1_loss(generated[:used, :4].float(), batch['action'][:used, :4].float())
                    generation_action += float(error)*used
                    generation_count += used
    model.train()
    return {"loss": total / count, "action": action / count, "windows": count,
            "pure_noise_prefix_action_huber": generation_action/generation_count,
            "generation_windows": generation_count, "metric_kind": "offline_not_closed_loop"}


def save_checkpoint(path, model, ema, optimizer, step, args, best):
    payload = {
        "format": POLICY_FORMAT,
        "diffusion": {"schedule": DIFFUSION_SCHEDULE, "num_steps": 100},
        "model_config": getattr(model, "model_config", {}),
        "step": step,
        "seed": args.seed,
        "model": model.state_dict(),
        "ema": ema.state_dict(),
        "optimizer": optimizer.state_dict(),
        "best_val_action": best,
        "manifest_sha256": sha256(args.manifest),
        "normalizer_sha256": sha256(args.normalizer),
        "args": vars(args),
        "torch_rng": torch.get_rng_state(),
        "cuda_rng": torch.cuda.get_rng_state(),
        "numpy_rng": np.random.get_state(),
        "python_rng": random.getstate(),
    }
    temporary = path.with_suffix(".partial")
    torch.save(payload, temporary)
    os.replace(temporary, path)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--manifest", required=True)
    parser.add_argument("--normalizer", required=True)
    parser.add_argument("--data-root")
    parser.add_argument("--run-dir", required=True)
    parser.add_argument("--seed", type=int, default=101)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--accumulate", type=int, default=2)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--steps", type=int, default=50000)
    parser.add_argument("--warmup", type=int, default=2000)
    parser.add_argument("--val-every", type=int, default=2000)
    parser.add_argument("--val-windows", type=int, default=2048)
    parser.add_argument("--log-every", type=int, default=100)
    parser.add_argument("--overfit-steps", type=int, default=0)
    parser.add_argument("--overfit-save", help="Optional path for the disposable single-batch smoke model")
    parser.add_argument("--resume")
    args = parser.parse_args()
    if not torch.cuda.is_available() or not torch.cuda.is_bf16_supported():
        raise RuntimeError("Pilot requires a CUDA GPU with bf16 support")
    if args.batch_size * args.accumulate != 64 and not args.overfit_steps:
        raise ValueError("Pilot effective batch must be 64")
    if min(args.batch_size, args.accumulate, args.steps, args.val_every, args.log_every) <= 0:
        raise ValueError("Batch size and step counts must be positive")
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    torch.cuda.manual_seed_all(args.seed)
    device = torch.device("cuda:0")
    torch.backends.cuda.matmul.allow_tf32 = True
    run_dir = Path(args.run_dir)
    run_dir.mkdir(parents=True, exist_ok=True)
    model = JointDenoiser().to(device)
    diffusion = Diffusion(device)
    ema = copy.deepcopy(model).eval()
    ema.requires_grad_(False)
    optimizer = torch.optim.AdamW(model.parameters(), lr=2e-4, weight_decay=1e-4)
    step, best = 0, float("inf")
    if args.resume:
        saved = torch.load(args.resume, map_location=device, weights_only=False)
        if saved.get('format') != POLICY_FORMAT or saved.get('diffusion') != diffusion.config():
            raise ValueError('Cannot resume a legacy or differently scheduled model into v2 training')
        if saved["manifest_sha256"] != sha256(args.manifest) or saved["normalizer_sha256"] != sha256(args.normalizer):
            raise ValueError("Checkpoint dataset hashes do not match")
        if saved["seed"] != args.seed:
            raise ValueError("Checkpoint seed differs")
        model.load_state_dict(saved["model"])
        ema.load_state_dict(saved["ema"])
        optimizer.load_state_dict(saved["optimizer"])
        step, best = int(saved["step"]), float(saved["best_val_action"])
        torch.set_rng_state(saved["torch_rng"].cpu())
        torch.cuda.set_rng_state(saved["cuda_rng"].cpu())
        np.random.set_state(saved["numpy_rng"])
        random.setstate(saved["python_rng"])
    loader, validation = data_loaders(args, seed=args.seed + step)
    print(json.dumps({
        "event": "start",
        "seed": args.seed,
        "parameters": sum(parameter.numel() for parameter in model.parameters()),
        "train_windows": len(loader.dataset),
        "val_windows": len(validation.dataset) if validation is not None else 0,
        "manifest_sha256": sha256(args.manifest),
        "normalizer_sha256": sha256(args.normalizer),
        "format": POLICY_FORMAT,
        "diffusion": diffusion.config(),
        "device": torch.cuda.get_device_name(0),
        "step": step,
    }), flush=True)
    batches = iter(loader)
    overfit_batch = None
    overfit_noise = None
    first_loss = None
    target = args.overfit_steps if args.overfit_steps else args.steps
    started = time.monotonic()
    while step < target:
        optimizer.zero_grad(set_to_none=True)
        parts = None
        aggregate = 0.0
        for _ in range(args.accumulate if not args.overfit_steps else 1):
            if args.overfit_steps and overfit_batch is not None:
                batch = overfit_batch
            else:
                try:
                    batch = move_batch(next(batches), device)
                except StopIteration:
                    batches = iter(loader)
                    batch = move_batch(next(batches), device)
                if args.overfit_steps:
                    overfit_batch = batch
                    overfit_noise = fixed_noise(batch, diffusion)
            with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
                loss, parts = losses(model, diffusion, batch, overfit_noise)
            if not torch.isfinite(loss):
                raise RuntimeError("Non-finite training loss at step " + str(step))
            denominator = args.accumulate if not args.overfit_steps else 1
            (loss / denominator).backward()
            aggregate += float(loss.detach()) / denominator
        if first_loss is None:
            first_loss = aggregate
        norm = torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0, error_if_nonfinite=True)
        next_step = step + 1
        if args.overfit_steps:
            lr_scale = 1.0
        elif next_step <= args.warmup:
            lr_scale = next_step / max(1, args.warmup)
        else:
            fraction = (next_step - args.warmup) / max(1, args.steps - args.warmup)
            lr_scale = 0.5 * (1.0 + math.cos(math.pi * min(fraction, 1.0)))
        for group in optimizer.param_groups:
            group["lr"] = 2e-4 * lr_scale
        optimizer.step()
        with torch.no_grad():
            for target_param, source_param in zip(ema.parameters(), model.parameters()):
                target_param.lerp_(source_param, 0.001)
        step = next_step
        if step == 1 or step % args.log_every == 0 or step == target:
            record = {"event": "train", "step": step, "loss": aggregate, "grad_norm": float(norm),
                      "lr": optimizer.param_groups[0]["lr"], "elapsed_s": time.monotonic() - started}
            record.update({name: float(value) for name, value in parts.items()})
            print(json.dumps(record), flush=True)
        if not args.overfit_steps and (step % args.val_every == 0 or step == target):
            metrics = validate(ema, diffusion, validation, device)
            print(json.dumps({"event": "val", "step": step, **metrics}), flush=True)
            if metrics["action"] < best:
                best = metrics["action"]
                save_checkpoint(run_dir / "best.pt", model, ema, optimizer, step, args, best)
            save_checkpoint(run_dir / "last.pt", model, ema, optimizer, step, args, best)
    if args.overfit_steps:
        print(json.dumps({"event": "overfit", "first_loss": first_loss, "last_loss": aggregate}), flush=True)
        if aggregate >= first_loss * 0.7:
            raise RuntimeError("Fixed-batch loss failed to decrease by 30 percent")
        if args.overfit_save:
            torch.save({"format": SMOKE_FORMAT, "model": model.state_dict(),
                        "diffusion": diffusion.config(), "model_config": {},
                        "manifest_sha256": sha256(args.manifest),
                        "normalizer_sha256": sha256(args.normalizer)}, args.overfit_save)


if __name__ == "__main__":
    main()
