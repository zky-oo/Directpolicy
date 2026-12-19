"""Stage-1 supervised adaptation of the v8d EMA to the waist D455."""
import copy
import json
from pathlib import Path
import shutil
import time
from collections import Counter

from waist_training_common import (
    HERE, CAMERA_POSE_SHA, D455CleanAugmentation, balanced_batches, build_sampling_pools,
    collect_waist_episodes, training_windows,
)
import numpy as np
import torch
from torch.utils.data import DataLoader

from checkpoint_io import file_sha256
from cmdcfg_v3 import load_cmdcfg_v3_policy
from fit_head_stairs_v8d_cmdcfg import lr_factor
from g1_noise import TRAINING_NOISE_RECIPE, training_noise
from policy import POLICY_FORMAT, losses
from reference_training import adjacent_loss, collate_pairs, move_reference_batch
from train import move_batch

ROOT = Path('/var/tmp/g1_reference_continuity_20261121')
NORM = Path('/var/tmp/g1_hardware_dp_20261123/normalizer.json')
BASE = Path('/var/tmp/g1_head_stairs_20261127/stairs_v8d_cmdcfg_weights/student_final.pt')
BASE_SHA = 'f1b03cf84d354bd4592411ce842fe4b1cfb453d839f54641953ef710a8fd3ab1'
OUTPUT = HERE / 'waist_v1_cmdcfg_weights'
SEED = 20261201
PHASE1, PHASE2 = 300, 3600
EMA_RATE, ADJACENT_WEIGHT = .995, .5
ACCUMULATION = 2


def save_json(path, data):
    pending = path.with_suffix('.pending')
    pending.write_text(json.dumps(data, indent=2, allow_nan=False) + '\n')
    pending.replace(path)


def disk_check(reserve=0):
    free = shutil.disk_usage(HERE).free
    if free < 6 * 2**30 + reserve:
        raise RuntimeError(f'Disk reserve reached with {free} bytes available')
    return free


def log(**record):
    print(json.dumps(record, allow_nan=False), flush=True)


def main():
    disk_check()
    if (OUTPUT / 'student_final.pt').exists():
        raise FileExistsError(OUTPUT)
    if file_sha256(BASE) != BASE_SHA:
        raise ValueError('v8d warm-start SHA-256 mismatch')
    torch.manual_seed(SEED)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.use_deterministic_algorithms(True)
    pose_path = ROOT / 'reference_pose.json'
    pose = np.asarray(json.loads(pose_path.read_text())['pose_rad'], np.float32)
    norm = json.loads(NORM.read_text())
    rows, excluded = collect_waist_episodes(pose)
    train, anchors = training_windows(rows, norm, ROOT / 'upper_reference.h5')
    pools, can_pair = build_sampling_pools(train)
    draws = Counter()
    batches = balanced_batches(pools, can_pair, (PHASE1 + PHASE2) * ACCUMULATION, SEED, draws)
    loader = iter(DataLoader(train, batch_sampler=batches, collate_fn=collate_pairs,
                             num_workers=2, pin_memory=True, prefetch_factor=2))
    ema, diffusion, _ = load_cmdcfg_v3_policy(BASE, NORM, 'cuda', BASE.parent / 'training_manifest.json')
    model = copy.deepcopy(ema).train()
    depth = list(model.depth.parameters())
    null = list(model.proprio_null.parameters())
    backbone = [p for name, p in model.named_parameters() if not name.startswith(('depth.', 'proprio_null.'))]
    model.depth.requires_grad_(True)
    model.proprio_null.requires_grad_(True)
    optimizer = torch.optim.AdamW([*depth, *null], lr=3e-4, weight_decay=1e-4)
    augment = D455CleanAugmentation(SEED + 1)
    counts = Counter(f"{r['split']}/{r['source_group']}" for r in rows)
    log(event='preflight', episodes=counts, excluded=excluded, windows=len(train), causal_anchors=anchors,
        strata={'/'.join(tag): len(pool) for tag, pool in pools.items()}, free_bytes=disk_check())
    OUTPUT.mkdir(exist_ok=True)
    save_json(OUTPUT / 'collection_manifest.json', dict(episodes=rows, excluded=excluded))
    started = time.monotonic()
    trace = []
    for step in range(1, PHASE1 + PHASE2 + 1):
        if step <= PHASE1:
            rates = [3e-4 * lr_factor(step, 20, PHASE1, .2)]
            phase, phase_step, p_uncond = 1, step, .25
        else:
            phase, phase_step, p_uncond = 2, step - PHASE1, .15
            factor = lr_factor(phase_step, 150, PHASE2, .15)
            rates = [peak * factor for peak in (6e-5, 1.5e-4, 1.2e-4)]
        for group, rate in zip(optimizer.param_groups, rates):
            group['lr'] = rate
        optimizer.zero_grad(set_to_none=True)
        totals = np.zeros(3)
        for _ in range(ACCUMULATION):
            raw, indices, following = next(loader)
            if indices is None or len(indices) != 8:
                raise RuntimeError(f'Expected eight adjacent pairs at step {step}')
            current = move_reference_batch(raw, 'cuda', move_batch)
            next_window = move_reference_batch(following, 'cuda', move_batch)
            augment(current, next_window, indices, p_uncond)
            indices = indices.to('cuda')
            with torch.autocast(device_type='cuda', dtype=torch.bfloat16):
                base, _ = losses(model, diffusion, current, training_noise(current, diffusion))
                adjacent, _ = adjacent_loss(model, diffusion, current, indices, next_window)
                loss = base + ADJACENT_WEIGHT * adjacent
            if not torch.isfinite(loss):
                raise RuntimeError(f'Nonfinite loss at step {step}')
            (loss / ACCUMULATION).backward()
            totals += np.array([loss.item(), base.item(), adjacent.item()]) / ACCUMULATION
        grad = torch.nn.utils.clip_grad_norm_(model.parameters(), 1., error_if_nonfinite=True)
        optimizer.step()
        if phase == 2:
            with torch.no_grad():
                torch._foreach_lerp_(list(ema.parameters()), list(model.parameters()), 1. - EMA_RATE)
        trace.append(totals)
        if phase_step in (1, PHASE1 if phase == 1 else PHASE2) or step % 100 == 0:
            log(event='train', phase=phase, phase_step=phase_step, step=step, losses=totals.tolist(),
                phase_recent_mean=np.mean(trace[-min(100, phase_step):], axis=0).tolist(),
                elapsed_s=round(time.monotonic() - started, 1), grad=grad.item(), lr=rates,
                free_bytes=disk_check())
        if step == PHASE1:
            for name, value in model.state_dict().items():
                if not name.startswith(('depth.', 'proprio_null.')) and not torch.equal(value, ema.state_dict()[name]):
                    raise RuntimeError(f'Frozen phase-1 tensor changed: {name}')
            ema.load_state_dict(model.state_dict(), strict=True)
            model.requires_grad_(True)
            optimizer = torch.optim.AdamW([{'params': group} for group in (backbone, depth, null)],
                                          weight_decay=1e-4)

    curve = np.asarray(trace)
    columns = ['total', 'base', 'adjacent_unweighted']
    curve_file = OUTPUT / 'loss_curve.csv'
    np.savetxt(curve_file, np.column_stack((np.arange(1, len(trace) + 1), curve)), delimiter=',',
               header=','.join(['step', *columns]), comments='', fmt=['%d', '%.9g', '%.9g', '%.9g'])
    summaries = {}
    for name, values in [('phase1', curve[:PHASE1]), ('phase2', curve[PHASE1:])]:
        summaries[name] = dict(first=values[0].tolist(), last=values[-1].tolist(),
                               first_100=values[:100].mean(axis=0).tolist(),
                               last_100=values[-100:].mean(axis=0).tolist())
    manifest = OUTPUT / 'training_manifest.json'
    save_json(manifest, dict(
        recipe='waist_v1_cmdcfg', seed=SEED, steps=len(trace), camera='camera_waist_d455.json',
        camera_pose_sha256=CAMERA_POSE_SHA, d455_fov_mask=True, baseline_m=.095, ref_locked=True,
        base_checkpoint=str(BASE), base_weights_sha256=BASE_SHA, normalizer_sha256=file_sha256(NORM),
        deployment_reference_sha256=file_sha256(pose_path), code_sha256={
            p.name: file_sha256(p) for p in (Path(__file__), HERE / 'waist_training_common.py',
                                            HERE / 'waist_camera.py')},
        collection_sha256=file_sha256(OUTPUT / 'collection_manifest.json'), dataset_counts=counts,
        train_windows=len(train), causal_anchors=anchors, gradient_accumulation=ACCUMULATION,
        sampled_stairs=sum(v for k, v in draws.items() if k[0] == 'stairs'), sampled_total=sum(draws.values()),
        sampler_draws={'/'.join(k): v for k, v in draws.items()}, adjacent_weight=ADJACENT_WEIGHT,
        phase1=dict(steps=PHASE1, warmup=20, lr_peak=3e-4, lr_final=6e-5, p_uncond=.25,
                    trainable=['depth', 'proprio_null'], ema_synced=True),
        phase2=dict(steps=PHASE2, warmup=150, lr_peak=dict(backbone=6e-5, depth=1.5e-4, proprio_null=1.2e-4),
                    lr_final_factor=.15, p_uncond=.15, ema_decay=EMA_RATE),
        depth_augmentation=dict(p_geom=.40, dy_px=[-1, 1], scale=[.98, 1.02], bias_m=[-.01, .01],
                                relative_noise=.005, dropout=.01, p_hole=.15, blobs=[1, 2],
                                fov_area_fraction=[.02, .06], invalid_fill=1., observed=augment.counts),
        training_noise=TRAINING_NOISE_RECIPE, model_config=model.model_config, diffusion=diffusion.config(),
        loss=dict(columns=columns, **summaries), loss_curve_sha256=file_sha256(curve_file)))
    target = OUTPUT / 'student_final.pt'
    disk_check(256 * 2**20)
    for module in (model, ema):
        if not all(torch.isfinite(p).all().item() for p in module.parameters()):
            raise RuntimeError('Nonfinite final parameters')
    pending = target.with_suffix('.pending')
    torch.save(dict(format=POLICY_FORMAT, step=len(trace), seed=SEED, model=model.state_dict(),
                    ema=ema.state_dict(), model_config=model.model_config, diffusion=diffusion.config(),
                    normalizer_sha256=file_sha256(NORM), manifest_sha256=file_sha256(manifest)), pending)
    pending.replace(target)
    marker = dict(checkpoint_sha256=file_sha256(target), optimizer_steps=len(trace),
                  manifest_sha256=file_sha256(manifest), free_bytes=disk_check())
    save_json(OUTPUT / 'completed.json', marker)
    log(event='completed', **marker)


if __name__ == '__main__':
    main()

