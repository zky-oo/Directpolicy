"""Fine-tune v6 with learned null velocity commands and mild D435i depth holes."""
from collections import Counter
import copy
import json
import math
from pathlib import Path
import sys
import time

import numpy as np
import torch
from torch.utils.data import DataLoader, default_collate

from checkpoint_io import file_sha256, load_policy
from cmdcfg_policy import CommandCFGDenoiser, TwoPassCmdCFG, with_command_valid
from fit_head_stairs_v6 import augment_depth_pair
from fit_head_stairs_v7 import (
    ACCUMULATION, ACTIVE_PHASES, ADJACENT_WEIGHT, EMA_RATE, EVAL_SEED, FOV, FOV_PIXELS,
    GIB, GROUPS, HERE, PAIRS_PER_SLOT, SEED, SLOT_SIZE, STOP_PHASES, VAL_SEEDS, WARMUP,
    build_pools, check_disk, collect_episodes, dataset_counts, enforce_hole_value, save_json, windows,
)
from g1_noise import TRAINING_NOISE_RECIPE, training_noise
from policy import ACTION_DIM, CONTINUOUS_DIM, DEPTH_HISTORY, HISTORY, HORIZON, POLICY_FORMAT, PROPRIO_DIM, losses
from reference_training import adjacent_loss, collate_pairs, move_reference_batch
from train import move_batch

ROOT = Path('/var/tmp/g1_reference_continuity_20261121')
NORM = Path('/var/tmp/g1_hardware_dp_20261123/normalizer.json')
BASE = HERE / 'stairs_v6_weights/student_final.pt'
BASE_SHA = '6973e28738621499f2475d4fb7ea0aa88238c1f4796355f7360219ff51248017'
OUTPUT = HERE / 'stairs_v8_cmdcfg_weights'
STEPS = 3000
PEAK_LR = 1e-4
P_UNCOND = 0.12
P_HOLE = 0.20


def balanced_batches(stair, flat, can_pair, slot_count, draws):
    rng = np.random.default_rng(SEED)
    for slot in range(slot_count):
        phases = ('step1_approach', 'climbing')
        other = STOP_PHASES[(slot // 4) % 2]
        active = ACTIVE_PHASES[slot % 2]
        stair_tags = [
            ('stairs_dly25', 'high', phases[0]),
            ('stairs_dly25', 'high', phases[1]),
            ('stairs_dly25', 'high', phases[(slot // 2) % 2]),
            ('stairs_dly', 'high', phases[slot % 2]),
            ('stairs_dly', 'all', 'all'),
            ('stairs_ref_v2', 'high', phases[(slot + 1) % 2]),
            ('stairs_ref_v2', 'all', 'all'),
        ]
        flat_tags = [
            ('flat_dly', 'forward', active),
            ('flat_turn_dly', 'forward', other),
            ('flat_turn_dly', 'inplace_left', other if slot % 8 == 0 else active),
            ('flat_turn_dly', 'inplace_right', other if slot % 8 == 4 else active),
        ]
        for side_idx, side in enumerate(('left', 'right')):
            flat_tags.extend([
                ('flat_turn_dly', f'walk_turn_{side}', active),
                ('flat_turn_dly', f'walk_turn_{side}', other if slot % 2 == side_idx else active),
            ])
        flat_tags.append(('flat_clean', 'forward', other))
        tags = stair_tags + flat_tags
        pools = [stair[tag] for tag in stair_tags] + [flat[tag] for tag in flat_tags]
        if any(not len(pool) for pool in pools):
            raise ValueError(f'Empty sampling stratum in slot {slot}: {tags}')
        order = rng.permutation(SLOT_SIZE)
        indices = np.array([rng.choice(pool) for pool in pools])
        pair_positions = [pos for pos in order if can_pair[indices[pos]]]
        for pos in order:
            if len(pair_positions) >= PAIRS_PER_SLOT:
                break
            if not can_pair[indices[pos]]:
                eligible = pools[pos][can_pair[pools[pos]]]
                if len(eligible):
                    indices[pos] = rng.choice(eligible)
                    pair_positions.append(pos)
        if len(pair_positions) < PAIRS_PER_SLOT:
            raise ValueError(f'Fewer than eight adjacent pairs in slot {slot}')
        assert sum(tag[2] in ACTIVE_PHASES for tag in flat_tags[4:8]) == 3
        paired = set(pair_positions[:PAIRS_PER_SLOT])
        draws.update(tags)
        yield [(int(indices[pos]), pos in paired) for pos in order]


def hole_blobs(rng, count, pixels):
    # Use a separate horizontal region for each ellipse and select a fixed total area.
    holes = np.zeros((42, 76), dtype=bool)
    cuts = np.linspace(0, 76, count + 1, dtype=int)
    for i, (left, right) in enumerate(zip(cuts, cuts[1:])):
        height, width = 42, right - left
        row, col = np.ogrid[:height, :width]
        y, x = rng.uniform(.28, .72, size=2)
        aspect = rng.uniform(.65, 1.55)
        scores = ((row - y * height) / aspect) ** 2 + ((col - x * width) * aspect) ** 2
        take = pixels // count + (i < pixels % count)
        selected = np.argpartition(scores.ravel(), take - 1)[:take]
        block = np.zeros(height * width, dtype=bool)
        block[selected] = True
        holes[:, left:right] = block.reshape(height, width)
    return holes


class ObservationAugmentation:
    def __init__(self, seed):
        self.commands = np.random.default_rng(seed)
        self.holes = np.random.default_rng(seed + 1)
        self.counts = Counter()

    @torch.no_grad()
    def __call__(self, current, following, indices):
        augment_depth_pair(current, following, indices, p=.40)
        obs = current['obs']
        batch = len(obs['depth'])
        geometry = np.zeros((batch, 54, 96), dtype=bool)
        for i in np.flatnonzero(self.holes.random(batch) < P_HOLE):
            count = int(self.holes.integers(1, 4))
            pixels = int(self.holes.integers(math.ceil(.05 * FOV_PIXELS), math.floor(.15 * FOV_PIXELS) + 1))
            geometry[i][FOV] = hole_blobs(self.holes, count, pixels)
            self.counts.update(hole_samples=1, hole_fov_pixels=pixels)
        holes = torch.from_numpy(geometry).to(obs['depth'].device)[:, None, None]
        keep = self.commands.random(batch) >= P_UNCOND
        valid = torch.from_numpy(keep).to(obs['depth'].device)
        self.counts.update(samples=batch, null_command_samples=int((~keep).sum()))
        for values, hole, command_valid in (
            (obs, holes, valid), (following['obs'], holes[indices], valid[indices]),
        ):
            values['depth_valid'] = values['depth_valid'].masked_fill(hole, 0)
            enforce_hole_value(values)
            values['command_valid'] = command_valid[:, None].expand_as(values['base_velocity_valid'])
            values['command'] = values['command'].masked_fill(~values['command_valid'][..., None], 0.)


def noise(batch, device, rng):
    za = torch.randn((batch, HORIZON, ACTION_DIM), device=device, generator=rng)
    zs = torch.randn((batch, HORIZON, CONTINUOUS_DIM), device=device, generator=rng)
    return za, zs


@torch.inference_mode()
def test_initialization(base, model, val):
    device = model.position.device
    rng = torch.Generator(device=device).manual_seed(72120)
    rand = lambda *shape: torch.randn(shape, generator=rng, device=device)
    obs = dict(state=rand(8, HISTORY, PROPRIO_DIM), base_velocity_valid=rand(8, HISTORY) > 0,
               command=rand(8, HISTORY, 3), upper_reference=rand(8, HISTORY, 15),
               depth=rand(8, DEPTH_HISTORY, 1, 54, 96), depth_valid=(rand(8, DEPTH_HISTORY, 1, 54, 96) > 0).float(),
               depth_age=rand(8, DEPTH_HISTORY).abs())
    comparisons = {'random': obs}
    for split, data in val.items():
        batch = default_collate([data[i] for i in np.linspace(0, len(data) - 1, 16, dtype=int)])
        comparisons[split] = move_reference_batch(batch, device, move_batch)['obs']
    results = {}
    for label, values in comparisons.items():
        enforce_hole_value(values)
        batch_size = len(values['state'])
        za, zs = noise(batch_size, device, rng)
        times = [torch.full_like(za[..., 0], t, dtype=torch.long) for t in (99, 49)]
        max_error = np.zeros(3)
        for t in times:
            expected = base(values, za, zs, t, t)
            actual = model(with_command_valid(values, True), za, zs, t, t)
            max_error = np.maximum(max_error, [(a - b).abs().max().item() for a, b in zip(actual, expected)])
        if not (max_error < 1e-5).all():
            raise AssertionError(f'v6 initialization mismatch for {label}: {max_error}')
        results[label] = dict(windows=batch_size, action=float(max_error[0]),
                              state=float(max_error[1]), contact=float(max_error[2]))
    null = with_command_valid(obs, False)
    erased = dict(null, command=torch.zeros_like(obs['command']))
    torch.testing.assert_close(model.encode_history(null), model.encode_history(erased), atol=0, rtol=0)
    zero = with_command_valid(erased, True)
    zero_before = model.encode_history(zero)
    model.null_command_embed.fill_(.125)
    torch.testing.assert_close(model.encode_history(zero), zero_before, atol=0, rtol=0)
    torch.testing.assert_close(model.encode_history(null) - zero_before,
                               torch.full_like(zero_before, .125), atol=1e-6, rtol=0)
    model.null_command_embed.zero_()
    return results


@torch.inference_mode()
def evaluate(model, diffusion, dataset, norm, split, stage):
    loader = DataLoader(dataset, batch_size=SLOT_SIZE, num_workers=2, pin_memory=True)
    sampler = TwoPassCmdCFG(model, diffusion).to('cuda')
    rng = torch.Generator(device='cuda').manual_seed(EVAL_SEED)
    started = time.monotonic()
    totals = torch.zeros((7, 4), device='cuda', dtype=torch.float64)
    cmd_stats = norm['fields']['command']
    mean, std = (torch.tensor(cmd_stats[key][:3], device='cuda') for key in ('mean', 'std'))
    for raw in loader:
        batch = move_reference_batch(raw, 'cuda', move_batch)
        obs = batch['obs']
        enforce_hole_value(obs)
        za, zs = noise(len(obs['state']), 'cuda', rng)
        # Same two normal draws and same depth for the two independently sampled branches.
        pair = {key: torch.cat((value, value)) for key, value in obs.items()}
        pair['command_valid'] = torch.cat((with_command_valid(obs, True)['command_valid'],
                                           with_command_valid(obs, False)['command_valid']))
        prediction, _ = sampler.denoise(pair, torch.cat((za, za)), torch.cat((zs, zs)))
        cond, uncond = dataset.decode_action(prediction[:, :4]).chunk(2)
        target = dataset.decode_action(batch['action'][:, :4])
        values = torch.stack(((cond - target).abs().mean((1, 2)), (uncond - target).abs().mean((1, 2)),
                              (cond - uncond).abs().mean((1, 2)), torch.ones_like(cond[:, 0, 0])), dim=-1)
        raw_cmd = obs['command'] * std + mean
        moving = raw_cmd[:, -1, 0].abs() > .01
        turning = raw_cmd[:, -1, 2].abs() > .01
        standing = ~(raw_cmd.abs() > .01).any(dim=(1, 2))
        masks = torch.stack((torch.ones_like(moving), standing, moving | turning,
                             moving & ~turning, turning & ~moving, turning & moving,
                             ~(standing | moving | turning)))
        totals += masks.to(torch.float64) @ values.to(torch.float64)
    metrics = {}
    labels = ('all', 'stand_all_10_history_steps', 'active', 'forward', 'inplace_turn', 'walk_turn', 'stop_transition')
    for label, (cond_error, null_error, delta, count) in zip(labels, totals.cpu().tolist()):
        if count:
            metrics[label] = dict(windows=int(count), cond_mae_rad=cond_error / count,
                                  uncond_mae_rad=null_error / count, mean_abs_cond_uncond_rad=delta / count)
    if not torch.isfinite(totals).all() or metrics['all']['windows'] != len(dataset):
        raise ValueError(f'Invalid validation metrics: {split}')
    log(event='validation', stage=stage, split=split, metrics=metrics, elapsed_s=round(time.monotonic() - started, 1))
    return metrics


def log(**record):
    print(json.dumps(record, allow_nan=False), flush=True)


def main():
    check_disk(HERE)
    if any((OUTPUT / name).exists() for name in ('student_final.pt', 'completed.json')):
        raise FileExistsError(OUTPUT)
    if file_sha256(BASE) != BASE_SHA:
        raise ValueError(f'Unexpected v6 checkpoint SHA-256: {BASE}')
    torch.manual_seed(SEED)
    torch.cuda.manual_seed_all(SEED)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cudnn.benchmark = False
    torch.use_deterministic_algorithms(True)
    torch.cuda.set_per_process_memory_fraction(min(1., 4 * GIB / torch.cuda.get_device_properties(0).total_memory))
    norm = json.loads(NORM.read_text())
    pose_path = ROOT / 'reference_pose.json'
    pose = np.asarray(json.loads(pose_path.read_text())['pose_rad'], dtype=np.float32)
    camera = file_sha256(HERE / 'camera.json')
    sidecar = ROOT / 'upper_reference.h5'
    rows, excluded = collect_episodes(pose, camera)
    if excluded['reverse'] or any(row['cmd_vx_min'] < 0 for row in rows):
        raise ValueError('Unexpected reverse commands in the requested dataset')
    counts = dataset_counts(rows)
    train = windows(rows, 'train', norm, sidecar)
    val = {split: windows([row for row in rows if row['source_group'] == split], 'val', norm, sidecar)
           for split in VAL_SEEDS}
    stair, flat, can_pair = build_pools(train)
    list(balanced_batches(stair, flat, can_pair, 8, Counter()))
    OUTPUT.mkdir(exist_ok=True)
    collection = OUTPUT / 'collection_manifest.json'
    save_json(collection, dict(camera_pose_sha256=camera, episodes=rows, excluded=excluded))
    log(event='preflight', dataset_counts=counts, excluded=excluded, pairable_windows=int(can_pair.sum()),
        base_sha256=BASE_SHA, torch_version=torch.__version__, free_bytes=check_disk(HERE))

    base, diffusion, _ = load_policy(BASE, NORM, 'cuda', BASE.parent / 'training_manifest.json')
    model = CommandCFGDenoiser.from_v6(base).eval()
    # The 54x96 input reaches the adaptive pool as 4x6. Its 3x6 output
    # uses overlapping 2x1 windows at stride 1, which has deterministic CUDA backward.
    if not isinstance(model.depth[12], torch.nn.AdaptiveAvgPool2d) or model.depth[12].output_size != (3, 6):
        raise ValueError('Unexpected v6 depth pooling architecture')
    model.depth[12] = torch.nn.AvgPool2d((2, 1), stride=1)
    initialization = test_initialization(base, model, val)
    log(event='initialization_parity', max_abs=initialization, null_channel_test='pass', atol=1e-5)
    del base
    ema = copy.deepcopy(model).eval().requires_grad_(False)
    before = {split: evaluate(ema, diffusion, data, norm, split, 'before') for split, data in val.items()}

    draws = Counter()
    sampler = balanced_batches(stair, flat, can_pair, STEPS * ACCUMULATION, draws)
    loader = iter(DataLoader(train, batch_sampler=sampler, num_workers=2, collate_fn=collate_pairs,
                             pin_memory=True, prefetch_factor=2))
    augment = ObservationAugmentation(SEED + 1)
    model.train().requires_grad_(True)
    optimizer = torch.optim.AdamW(model.parameters(), lr=PEAK_LR, weight_decay=1e-4)
    started = time.monotonic()
    trace = []
    for step in range(1, STEPS + 1):
        optimizer.zero_grad(set_to_none=True)
        totals = np.zeros(3)
        for _ in range(ACCUMULATION):
            raw, indices, following = next(loader)
            if indices is None or len(indices) < PAIRS_PER_SLOT:
                raise RuntimeError(f'Invalid adjacent pair count at step {step}')
            current = move_reference_batch(raw, 'cuda', move_batch)
            next_window = move_reference_batch(following, 'cuda', move_batch)
            indices = indices.to('cuda', non_blocking=True)
            augment(current, next_window, indices)
            with torch.autocast(device_type='cuda', dtype=torch.bfloat16):
                base_loss, _ = losses(model, diffusion, current, training_noise(current, diffusion))
                adjacent, _ = adjacent_loss(model, diffusion, current, indices, next_window)
                loss = base_loss + ADJACENT_WEIGHT * adjacent
            if not torch.isfinite(loss):
                raise RuntimeError(f'Nonfinite loss at step {step}')
            (loss / ACCUMULATION).backward()
            totals += np.array([loss.item(), base_loss.item(), adjacent.item()]) / ACCUMULATION
        grad = torch.nn.utils.clip_grad_norm_(model.parameters(), 1., error_if_nonfinite=True)
        if step <= WARMUP:
            lr = PEAK_LR * step / WARMUP
        else:
            progress = (step - WARMUP) / (STEPS - WARMUP)
            lr = PEAK_LR * (.15 + .85 * .5 * (1. + math.cos(math.pi * progress)))
        for group in optimizer.param_groups:
            group['lr'] = lr
        optimizer.step()
        with torch.no_grad():
            for dst, src in zip(ema.parameters(), model.parameters()):
                dst.lerp_(src, EMA_RATE)
        trace.append(totals)
        if step == 1 or step % 200 == 0:
            check_disk(HERE)
            log(event='train', step=step, loss=float(totals[0]), grad_norm=grad.item(), lr=lr,
                mean_last_200=np.mean(trace[-200:], axis=0).tolist(),
                elapsed_s=round(time.monotonic() - started, 1))

    del optimizer, loader, current, next_window, raw, following, loss, base_loss, adjacent
    torch.cuda.empty_cache()
    after = {split: evaluate(ema, diffusion, data, norm, split, 'after') for split, data in val.items()}
    curve = np.asarray(trace)
    loss_summary = dict(
        columns=['total', 'base', 'adjacent_unweighted'], first=curve[0].tolist(), last=curve[-1].tolist(),
        minimum=curve.min(axis=0).tolist(), maximum=curve.max(axis=0).tolist(),
        first_200_mean=curve[:200].mean(axis=0).tolist(), last_200_mean=curve[-200:].mean(axis=0).tolist(),
    )
    np.savetxt(OUTPUT / 'loss_curve.csv', np.column_stack((np.arange(1, STEPS + 1), curve)), delimiter=',',
               header='step,total,base,adjacent_unweighted', comments='', fmt=['%d', '%.9g', '%.9g', '%.9g'])
    scripts = [Path(__file__), HERE / 'cmdcfg_policy.py', HERE / 'fit_head_stairs_v6.py',
               HERE / 'fit_head_stairs_v7.py', HERE / 'run_stage4_cmdcfg.sh',
               ROOT / 'src/policy.py', ROOT / 'src/checkpoint_io.py', ROOT / 'train/reference_training.py']
    protocol = dict(
        recipe='stairs_v8_cmdcfg', controller='fresh_ddim2_overlap_50hz',
        command=sys.argv, steps=STEPS, seed=SEED, base_checkpoint=str(BASE), base_weights_sha256=BASE_SHA,
        model_config=model.model_config, diffusion=diffusion.config(),
        normalizer_sha256=file_sha256(NORM), deployment_reference_sha256=file_sha256(pose_path),
        reference_sidecar_sha256=file_sha256(sidecar), camera_pose_sha256=camera,
        code_sha256={str(path): file_sha256(path) for path in scripts},
        collection_sha256=file_sha256(collection), dataset_counts=counts, excluded=excluded,
        train_episodes=len(train.episodes), train_windows=len(train), pairable_windows=int(can_pair.sum()),
        delay_ms={group: sorted({row['action_delay_ms'] for row in rows if row['source_group'] == group})
                  for group in GROUPS},
        d435_fov_mask=True, ref_locked=True, forward_only=True, initialization_max_abs=initialization,
        validation_seeds=VAL_SEEDS, validation_noise_seed=EVAL_SEED, validation_ddim_times=[99, 49],
        validation_action_horizon=4, validation_velocity_valid_dropout=0.,
        validation_before=before, validation_after=after,
        samples_per_slot=SLOT_SIZE, gradient_accumulation=ACCUMULATION, pairs_per_slot=PAIRS_PER_SLOT,
        adjacent_loss_weight=ADJACENT_WEIGHT, ema_update_rate=EMA_RATE, warmup_steps=WARMUP,
        final_lr_factor=.15, peak_learning_rate=PEAK_LR, weight_decay=1e-4, grad_clip=1.,
        velocity_valid_dropout=1., training_noise=TRAINING_NOISE_RECIPE, p_uncond_cmd=P_UNCOND,
        depth_augmentation=dict(v6_probability=.4, dy_px=[-1, 1], scale=[.96, 1.05], bias_m=[-.02, .04],
                                relative_noise=.01, dropout=.01, invalid_fill=1., visual_null_probability=0.,
                                hole_probability=P_HOLE, blob_count=[1, 3], fov_area_fraction=[.05, .15],
                                fov_inclusive=[6, 47, 10, 85]),
        observed_augmentation=dict(augment.counts), sampler_draws={'/'.join(key): val for key, val in draws.items()},
        loss=loss_summary, loss_curve_sha256=file_sha256(OUTPUT / 'loss_curve.csv'),
        deterministic_algorithms=True, equivalent_training_pool='avg_pool_2x1_stride_1_on_4x6',
        torch_version=str(torch.__version__), cuda_version=torch.version.cuda,
        device=torch.cuda.get_device_name(0), peak_cuda_allocated_mib=torch.cuda.max_memory_allocated() / 2**20,
        peak_cuda_reserved_mib=torch.cuda.max_memory_reserved() / 2**20,
    )
    for module in (model, ema):
        if not all(torch.isfinite(value).all().item() for value in module.state_dict().values()):
            raise RuntimeError('Nonfinite checkpoint weights')
    if check_disk(OUTPUT) - 256 * 2**20 < 6 * GIB:
        raise RuntimeError('Final checkpoint would reduce available space below 6 GiB')
    manifest = OUTPUT / 'training_manifest.json'
    save_json(manifest, protocol)
    target = OUTPUT / 'student_final.pt'
    pending = target.with_suffix('.pending')
    torch.save(dict(format=POLICY_FORMAT, step=STEPS, seed=SEED, model=model.state_dict(), ema=ema.state_dict(),
                    model_config=model.model_config, diffusion=diffusion.config(), normalizer_sha256=file_sha256(NORM),
                    manifest_sha256=file_sha256(manifest)), pending)
    pending.replace(target)
    result = dict(checkpoint_sha256=file_sha256(target), training_manifest=manifest.name,
                  manifest_sha256=file_sha256(manifest), optimizer_steps=STEPS,
                  disk_available_bytes=check_disk(OUTPUT))
    save_json(OUTPUT / 'completed.json', result)
    log(event='completed', **result)


if __name__ == '__main__':
    main()
