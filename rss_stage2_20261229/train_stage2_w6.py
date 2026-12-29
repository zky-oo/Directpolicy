#!/usr/bin/env python3
"""RSS 2027 Stage 2 Week-6 controlled training suite.

Supports five recipes under identical archived waist_v2 data, warm-start from
waist_v1, minibatch ordering (per seed), augmentation RNG, and 3,000-step budget:
  - separated           : CommandCFGDenoiserV2 (separated proprio_null encoder)
  - shared_null         : SharedProprioDenoiser(learned_null=True)
  - zero_fill           : SharedProprioDenoiser(learned_null=False)
  - det_reg_matched_aux : Identical CommandCFGDenoiserV2 warm-start + identical
                          action/delta/future-state/contact/adjacent losses,
                          single deterministic pass at (z=0, t=49) (no diffusion)
  - recovery_step1      : Identical CommandCFGDenoiserV2 & shared trajectories,
                          supervising ONLY single-step (h=0) teacher labels on
                          waist_dagger recovery windows vs full 20-step windows.

Python 3.8 compatible. Never modifies archived waist_v2 / Wave-2 artifacts.
"""
import argparse
from bisect import bisect_right
from collections import Counter
import copy
from itertools import islice
import json
import os
from pathlib import Path
import shutil
import sys
import time

DATA = Path('/data/g1_stairs_work')
WAVE2 = DATA / 'g1_waist_heightmap_20261201' / 'rss2027_waist_wave2'
if str(WAVE2) not in sys.path:
    sys.path.insert(0, str(WAVE2))

import isaacgym  # noqa: F401  (IsaacGym must import before torch)

import numpy as np
import torch
from torch.nn import functional as F
from torch.utils.data import DataLoader

import baseline_models as bm
import fit_waist_v2_cmdcfg as native
from waist_training_common import (
    balanced_batches, build_sampling_pools, collect_waist_episodes, training_windows, windows,
)
import train_wave2 as tw
from checkpoint_io import file_sha256
from cmdcfg_v3 import CommandCFGDenoiserV2, TwoPassCmdCFGv3, load_cmdcfg_v3_policy
from policy import ACTION_DIM, CONTACT_SLICE, CONTINUOUS_DIM, HORIZON, continuous_state
from reference_training import OVERLAP_STEPS, fuse_actions

RECIPES = (
    'separated',
    'shared_null',
    'zero_fill',
    'det_reg_matched_aux',
    'recovery_step1',
)
STAGE2_FORMAT = 'rss_stage2_w6_v1'


def build_stair_mask(train):
    """Per-window boolean mask identifying stairs_dly trajectories (shared-trajectory step-1 ablation)."""
    mask = np.zeros(len(train), dtype=bool)
    begin = 0
    for row, end in zip(train.episodes, train.ends):
        if row['terrain'] == 'stairs_up':
            mask[begin:end] = True
        begin = end
    return mask


def load_intact_datasets():
    pose = np.asarray(json.loads((native.ROOT / 'reference_pose.json').read_text())['pose_rad'], np.float32)
    norm = json.loads(native.NORM.read_text())
    rows, excluded = collect_waist_episodes(pose, include_dagger=False)
    reference = native.ROOT / 'upper_reference.h5'
    train, anchors = training_windows(rows, norm, reference)
    validation = {
        group: windows([row for row in rows if row['source_group'] == group], 'val', norm, reference)
        for group in sorted({row['source_group'] for row in rows if row['split'] == 'val'})
    }
    counts = Counter('%s/%s' % (row['split'], row['source_group']) for row in rows)
    pools, pairable = build_sampling_pools(train)
    return train, validation, pools, pairable, counts, anchors, rows


class IndexedWrapper:
    """Attach is_dagger flag to each yielded (current, following) pair without altering RNG."""
    def __init__(self, dataset, dagger_mask):
        self.dataset = dataset
        self.dagger_mask = dagger_mask

    def __len__(self):
        return len(self.dataset)

    def __getitem__(self, item):
        index = item[0] if isinstance(item, tuple) else item
        out = self.dataset[item]
        is_dag = bool(self.dagger_mask[index])
        if isinstance(item, tuple):
            sample, following = out
            sample = dict(sample, is_dagger=is_dag)
            return sample, following
        return dict(out, is_dagger=is_dag)


def det_forward_matched_aux(model, obs, shape):
    """Single deterministic pass through CommandCFGDenoiserV2 at z=0, t=49."""
    device = obs['state'].device
    dtype = obs['state'].dtype
    z_a = torch.zeros((*shape, ACTION_DIM), device=device, dtype=dtype)
    z_s = torch.zeros((*shape, CONTINUOUS_DIM), device=device, dtype=dtype)
    t_mid = torch.full(shape, 49, dtype=torch.long, device=device)
    return model(obs, z_a, z_s, t_mid, t_mid)


def matched_aux_regression_losses(model, current, indices, following):
    """Exact same action/delta/future-state/contact + adjacent losses as diffusion."""
    action = current['action']
    future = current['future_state']
    state = continuous_state(future)
    pred_action, pred_state, contact_logits = det_forward_matched_aux(
        model, current['obs'], action.shape[:2]
    )
    action_loss = F.smooth_l1_loss(pred_action.float(), action.float())
    delta_loss = F.smooth_l1_loss(
        (pred_action[:, 1:] - pred_action[:, :-1]).float(),
        (action[:, 1:] - action[:, :-1]).float(),
    )
    state_loss = F.mse_loss(pred_state.float(), state.float())
    contact_loss = F.binary_cross_entropy_with_logits(
        contact_logits.float(), future[..., CONTACT_SLICE].float()
    )
    base = action_loss + 0.02 * delta_loss + 0.1 * state_loss + 0.1 * contact_loss

    obs_adj = {k: torch.cat((v[indices], following['obs'][k])) for k, v in current['obs'].items()}
    target_adj = torch.cat((current['action'][indices], following['action']))
    preds_adj = det_forward_matched_aux(model, obs_adj, target_adj.shape[:2])[0].float()
    prev, next_plan = preds_adj.chunk(2)
    earlier = prev[:, 1:OVERLAP_STEPS + 1]
    later = next_plan[:, :OVERLAP_STEPS]
    target_now = following['action'][:, :OVERLAP_STEPS].float()
    reconstruction = F.mse_loss(preds_adj[:, :OVERLAP_STEPS + 1], target_adj[:, :OVERLAP_STEPS + 1].float())
    consistency = F.mse_loss(earlier, later)
    executed = F.mse_loss(fuse_actions(earlier, later), target_now)
    adj = reconstruction + consistency + executed
    return base, adj


def step1_recovery_losses(model, diffusion, current, indices, following, is_dagger, fixed_noise):
    """Same trajectories/weights/noise, but supervise ONLY h=0 on waist_dagger samples."""
    action = current['action']
    future = current['future_state']
    state = continuous_state(future)
    action_t, state_t, action_noise, state_noise = fixed_noise
    noisy_action = diffusion.q_sample(action, action_t, action_noise)
    noisy_state = diffusion.q_sample(state, state_t, state_noise)
    pred_action, pred_state, contact_logits = model(
        current['obs'], noisy_action, noisy_state, action_t, state_t
    )
    B, T = action.shape[:2]
    # Non-DAgger samples: full 20-step supervision; DAgger samples: h=0 single-step only.
    t_mask = torch.ones((B, T), device=action.device, dtype=torch.float32)
    if is_dagger.any():
        t_mask[is_dagger, 1:] = 0.0
    d_mask = (~is_dagger).to(torch.float32)  # (B,)

    a_elem = F.smooth_l1_loss(pred_action.float(), action.float(), reduction='none').mean(dim=-1)
    action_loss = (a_elem * t_mask).sum() / t_mask.sum().clamp_min(1.0)

    if d_mask.sum() > 0:
        dl_elem = F.smooth_l1_loss(
            (pred_action[:, 1:] - pred_action[:, :-1]).float(),
            (action[:, 1:] - action[:, :-1]).float(),
            reduction='none',
        ).mean(dim=(1, 2))
        delta_loss = (dl_elem * d_mask).sum() / d_mask.sum().clamp_min(1.0)
    else:
        delta_loss = pred_action.new_zeros((), dtype=torch.float32)

    s_elem = F.mse_loss(pred_state.float(), state.float(), reduction='none').mean(dim=-1)
    state_loss = (s_elem * t_mask).sum() / t_mask.sum().clamp_min(1.0)

    c_elem = F.binary_cross_entropy_with_logits(
        contact_logits.float(), future[..., CONTACT_SLICE].float(), reduction='none'
    ).mean(dim=-1)
    contact_loss = (c_elem * t_mask).sum() / t_mask.sum().clamp_min(1.0)

    base = action_loss + 0.02 * delta_loss + 0.1 * state_loss + 0.1 * contact_loss

    # Exclude waist_dagger samples from multi-step (h=0..3) adjacent loss so DAgger
    # recovery windows receive strictly single-step (h=0) teacher supervision only.
    keep_pair = ~is_dagger[indices]
    if keep_pair.any():
        keep_idx = indices[keep_pair]
        keep_follow = {
            k: ({sk: sv[keep_pair] for sk, sv in v.items()} if isinstance(v, dict) else v[keep_pair])
            for k, v in following.items()
        }
        adj, _ = native.adjacent_loss(model, diffusion, current, keep_idx, keep_follow)
    else:
        adj = pred_action.new_zeros((), dtype=torch.float32)
    return base, adj


def make_recipe_model(recipe, v1):
    cfg = dict(v1.model_config)
    cfg.pop('experiment_model', None)
    if recipe in ('separated', 'det_reg_matched_aux', 'recovery_step1'):
        model = CommandCFGDenoiserV2(**cfg)
        model.model_config['experiment_model'] = recipe
    elif recipe == 'shared_null':
        model = bm.SharedProprioDenoiser(learned_null=True, **cfg)
        model.model_config['experiment_model'] = 'waist_shared_null_token'
    elif recipe == 'zero_fill':
        model = bm.SharedProprioDenoiser(learned_null=False, **cfg)
        model.model_config['experiment_model'] = 'waist_std_zero'
    else:
        raise ValueError('Unknown recipe: %s' % recipe)
    added, removed = bm.initialize_from_v1(model, v1)
    return model, added, removed


def train_one_step(step, recipe, model, ema, optimizer, batches, augment, diffusion):
    factor = native.lr_factor(step, native.WARMUP, native.STEPS, native.FINAL_LR_FACTOR)
    rates = [peak * factor for peak in (native.PEAK_LR, native.PEAK_DEPTH_LR, native.PEAK_NULL_LR)]
    for group, rate in zip(optimizer.param_groups, rates):
        group['lr'] = rate
    optimizer.zero_grad(set_to_none=True)
    totals = np.zeros(3, dtype=np.float64)
    for _ in range(native.ACCUMULATION):
        raw, indices, following = next(batches)
        if indices is None or len(indices) != 8:
            raise RuntimeError('Expected eight adjacent pairs at step %d' % step)
        is_dagger = raw.pop('is_dagger').to('cuda', non_blocking=True)
        current = native.move_reference_batch(raw, 'cuda', native.move_batch)
        next_window = native.move_reference_batch(following, 'cuda', native.move_batch)
        augment(current, next_window, indices, native.P_UNCOND)
        indices = indices.to('cuda')
        with torch.autocast(device_type='cuda', dtype=torch.bfloat16):
            if recipe == 'det_reg_matched_aux':
                base, adjacent = matched_aux_regression_losses(model, current, indices, next_window)
            elif recipe == 'recovery_step1':
                noise = native.training_noise(current, diffusion)
                base, adjacent = step1_recovery_losses(
                    model, diffusion, current, indices, next_window, is_dagger, noise
                )
            else:
                base, _ = native.losses(model, diffusion, current, native.training_noise(current, diffusion))
                adjacent, _ = native.adjacent_loss(model, diffusion, current, indices, next_window)
            loss = base + native.ADJACENT_WEIGHT * adjacent
        if not torch.isfinite(loss):
            raise RuntimeError('Nonfinite loss at step %d' % step)
        (loss / native.ACCUMULATION).backward()
        totals += np.array([loss.item(), base.item(), adjacent.item()], dtype=np.float64) / native.ACCUMULATION
    grad = float(torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0).item())
    if not np.isfinite(grad):
        raise RuntimeError('Nonfinite gradient norm at step %d' % step)
    optimizer.step()
    with torch.no_grad():
        for target, source in zip(ema.parameters(), model.parameters()):
            target.lerp_(source, 1.0 - native.EMA_RATE)
    return totals.tolist(), grad, rates[0]


@torch.no_grad()
def evaluate_validation(recipe, ema, diffusion, validation, max_windows=256):
    ema.eval()
    sampler = None if recipe == 'det_reg_matched_aux' else TwoPassCmdCFGv3(ema, diffusion, 'off', 1.0).to('cuda').eval()
    results = {}
    for group, ds in validation.items():
        n = len(ds)
        if n > max_windows:
            idx = np.linspace(0, n - 1, max_windows, dtype=np.int64).tolist()
            sub = torch.utils.data.Subset(ds, idx)
        else:
            sub = ds
        loader = DataLoader(sub, batch_size=32, shuffle=False, num_workers=2, pin_memory=True)
        sq_err, count = 0.0, 0
        for raw in loader:
            batch = native.move_reference_batch(raw, 'cuda', native.move_batch)
            obs = batch['obs']
            target = batch['action'][:, :4].float()
            B, T = batch['action'].shape[:2]
            if recipe == 'det_reg_matched_aux':
                pred = det_forward_matched_aux(ema, obs, (B, T))[0][:, :4].float()
            else:
                za = torch.zeros((B, T, ACTION_DIM), device='cuda')
                zs = torch.zeros((B, T, CONTINUOUS_DIM), device='cuda')
                pred = sampler.denoise(obs, za, zs)[0][:, :4].float()
            sq_err += float(((pred - target) ** 2).sum().item())
            count += int(target.numel())
        results[group] = dict(mse_prefix4=sq_err / max(1, count), windows=len(sub), total_windows=n)
    return results


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--model', required=True, choices=RECIPES)
    p.add_argument('--seed', type=int, required=True)
    p.add_argument('--output', type=Path, required=True)
    p.add_argument('--steps', type=int, default=native.STEPS)
    p.add_argument('--sanity', action='store_true')
    args = p.parse_args()

    out = args.output.resolve()
    out.mkdir(parents=True, exist_ok=True)
    marker_file = out / 'completed.json'
    ckpt_file = out / 'student_final.pt'
    manifest_file = out / 'training_manifest.json'
    curve_file = out / 'loss_curve.csv'

    if marker_file.exists() and not args.sanity:
        marker = json.loads(marker_file.read_text())
        if file_sha256(ckpt_file) == marker['checkpoint_sha256'] and marker['optimizer_steps'] == args.steps:
            native.log(event='already_completed', model=args.model, seed=args.seed, **marker)
            return

    archive, _, archive_sha = tw.read_archive()
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.use_deterministic_algorithms(True)

    train, validation, pools, pairable, counts, anchors, rows = load_intact_datasets()
    dagger_mask = build_stair_mask(train)
    wrapped_train = IndexedWrapper(train, dagger_mask)

    draws = Counter()
    batch_count = (2 if args.sanity else args.steps) * native.ACCUMULATION
    batch_specs = balanced_batches(pools, pairable, batch_count, args.seed, draws)
    batches = iter(DataLoader(
        wrapped_train, batch_sampler=batch_specs, collate_fn=native.collate_pairs,
        num_workers=2, pin_memory=True, prefetch_factor=2,
    ))

    v1, diffusion, _ = load_cmdcfg_v3_policy(
        native.BASE, native.NORM, 'cpu', native.BASE.parent / 'training_manifest.json'
    )
    model, added, removed = make_recipe_model(args.model, v1)
    schedule = diffusion.config()
    del v1
    diffusion = bm.Diffusion(torch.device('cuda'), **schedule)
    model = model.to('cuda').train().requires_grad_(True)
    ema = copy.deepcopy(model).eval().requires_grad_(False)
    optimizer = tw.optimizer_for(model)
    augment = native.D455CleanAugmentation(args.seed + 1)

    t0 = time.time()
    native.log(
        event='preflight', recipe=args.model, seed=args.seed, steps=args.steps,
        train_windows=len(train), dagger_windows=int(dagger_mask.sum()),
        added_tensors=added, removed_tensors=removed,
        gpu=os.environ.get('CUDA_VISIBLE_DEVICES', '?'),
    )
    if args.sanity:
        losses, grad, lr = train_one_step(1, args.model, model, ema, optimizer, batches, augment, diffusion)
        native.log(event='sanity_ok', recipe=args.model, seed=args.seed, losses=losses, grad=grad, lr=lr)
        return

    before = evaluate_validation(args.model, ema, diffusion, validation)
    native.log(event='validation', stage='before', metrics=before)
    trace = []
    for step in range(1, args.steps + 1):
        losses, grad, lr = train_one_step(step, args.model, model, ema, optimizer, batches, augment, diffusion)
        trace.append(losses)
        if step == 1 or step % 500 == 0 or step == args.steps:
            native.log(
                event='progress', recipe=args.model, seed=args.seed, step=step,
                total=round(losses[0], 5), base=round(losses[1], 5), adj=round(losses[2], 5),
                grad=round(grad, 4), lr=lr, elapsed_s=round(time.time() - t0, 1),
            )

    after = evaluate_validation(args.model, ema, diffusion, validation)
    native.log(event='validation', stage='after', metrics=after)

    curve = np.asarray(trace, dtype=np.float64)
    np.savetxt(
        curve_file, np.column_stack((np.arange(1, len(trace) + 1), curve)),
        delimiter=',', header='step,total,base,adjacent_unweighted', comments='',
        fmt=['%d', '%.9g', '%.9g', '%.9g'],
    )
    for mod in (model, ema):
        if not all(torch.isfinite(p).all().item() for p in mod.parameters()):
            raise RuntimeError('Nonfinite final parameters')

    model_diffusion = None if args.model == 'det_reg_matched_aux' else schedule
    manifest = dict(
        stage2_format=STAGE2_FORMAT,
        recipe=args.model,
        seed=args.seed,
        steps=args.steps,
        waist_v2_manifest_sha256=archive_sha,
        base_checkpoint=str(native.BASE.resolve()),
        base_checkpoint_sha256=native.BASE_SHA,
        normalizer_sha256=file_sha256(native.NORM),
        camera_pose_sha256=tw.CAMERA_SHA,
        collection_sha256=archive['collection_sha256'],
        train_windows=len(train),
        dagger_windows=int(dagger_mask.sum()),
        added_tensors=added,
        removed_tensors=removed,
        parameter_count=sum(p.numel() for p in model.parameters()),
        model_config=model.model_config,
        diffusion=model_diffusion,
        validation=dict(before=before, after=after),
        loss_first=curve[0].tolist(),
        loss_last=curve[-1].tolist(),
        loss_last100_mean=curve[-100:].mean(axis=0).tolist(),
        loss_curve_sha256=file_sha256(curve_file),
        elapsed_s=round(time.time() - t0, 1),
    )
    native.save_json(manifest_file, manifest)
    tw.atomic_checkpoint(ckpt_file, dict(
        format=STAGE2_FORMAT,
        experiment_model=model.model_config.get('experiment_model', args.model),
        recipe=args.model,
        step=len(trace),
        seed=args.seed,
        model=model.state_dict(),
        ema=ema.state_dict(),
        model_config=model.model_config,
        diffusion=model_diffusion,
        normalizer_sha256=file_sha256(native.NORM),
        manifest_sha256=file_sha256(manifest_file),
    ))
    if file_sha256(tw.BASELINE_DIR / 'student_final.pt') != tw.WAIST_V2_SHA:
        raise RuntimeError('Archived waist_v2 changed during training')
    marker = dict(
        recipe=args.model,
        seed=args.seed,
        optimizer_steps=len(trace),
        checkpoint_sha256=file_sha256(ckpt_file),
        manifest_sha256=file_sha256(manifest_file),
        loss_curve_sha256=file_sha256(curve_file),
        elapsed_s=round(time.time() - t0, 1),
    )
    native.save_json(marker_file, marker)
    native.log(event='completed', **marker)


if __name__ == '__main__':
    main()
