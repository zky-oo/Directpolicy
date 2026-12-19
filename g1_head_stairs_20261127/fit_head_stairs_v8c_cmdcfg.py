"""Fine-tune v6 as stairs_v8c_cmdcfg with balanced data and causal onset anchors."""
from collections import Counter, defaultdict
import copy
import json
import math
from pathlib import Path
import sys
import time

import h5py
import numpy as np
import torch
from torch.utils.data import DataLoader

from checkpoint_io import file_sha256, load_policy
from cmdcfg_v2 import CommandCFGDenoiser
from fit_head_stairs_v8_cmdcfg import evaluate, hole_blobs, test_initialization
from fit_head_stairs_v6 import augment_depth_pair
from fit_head_stairs_v7 import (
    ACCUMULATION, ADJACENT_WEIGHT, EMA_RATE, EVAL_SEED, FOV, FOV_PIXELS,
    GIB, GROUPS, HERE, PAIRS_PER_SLOT, SEED, SLOT_SIZE, VAL_SEEDS, WARMUP,
    check_disk, collect_episodes, dataset_counts, enforce_hole_value, save_json, stair_phases, windows,
)
from g1_noise import TRAINING_NOISE_RECIPE, training_noise
from policy import POLICY_FORMAT, losses
from reference_training import ReferenceWindows, adjacent_loss, collate_pairs, move_reference_batch
from teacher_recording_v2.teacher_dataset import TeacherDataset
from train import move_batch

ROOT = Path('/var/tmp/g1_reference_continuity_20261121')
NORM = Path('/var/tmp/g1_hardware_dp_20261123/normalizer.json')
BASE = HERE / 'stairs_v6_weights/student_final.pt'
BASE_SHA = '6973e28738621499f2475d4fb7ea0aa88238c1f4796355f7360219ff51248017'
OUTPUT = HERE / 'stairs_v8c_cmdcfg_weights'
STEPS = 2400
PEAK_LR = 6.0e-5
P_UNCOND = 0.10
P_HOLE = 0.20
SLOT_PERIOD = 180  # LCM of 6, 9, 12, and 10


def inject_causal_onset_anchors(dataset):
    added = Counter()
    for i, row in enumerate(dataset.episodes):
        if row['split'] != 'train':
            raise ValueError('Causal onset anchors are only for the training dataset')
        if row['terrain'] != 'flat':
            continue
        with h5py.File(row['path'], 'r') as episode:
            command = episode['command'][:, :3]
            depth_indices = episode['depth_selected_indices'][:]
            state_length = len(episode['state'])
            depth_length = len(episode['depth'])
            if not (len(command) == len(depth_indices) == state_length
                    == len(episode['action']) == len(episode['ref_upper_dof'])):
                raise ValueError(f"Onset arrays are misaligned: {row['path']}")
        active = (command[:, 0] > 0) | (command[:, 2] != 0)
        starts = np.flatnonzero(active & ~np.r_[False, active[:-1]])
        ticks = []
        for start in starts:
            candidates = np.arange(max(9, start + 1), min(start + 18, state_length - 20))
            selected = depth_indices[candidates]
            valid_depth = ((selected >= 0) & (selected < depth_length)).all(axis=1)
            ticks.extend(candidates[active[candidates] & valid_depth])
        anchors = dataset.anchors[i]
        merged = np.union1d(anchors, np.asarray(ticks, dtype=anchors.dtype))
        dataset.anchors[i] = merged
        added[row['source_group']] += len(merged) - len(anchors)
    dataset.counts = [len(anchors) for anchors in dataset.anchors]
    dataset.cumulative = np.cumsum(dataset.counts)
    return added


def training_windows(rows, norm, sidecar):
    dataset = TeacherDataset(
        {'future_offset_steps': 1, 'episodes': rows}, 'train', normalizer=None,
        velocity_dropout=1.0, velocity_commands_only=True,
    )
    expected = sum(row['train_windows'] for row in rows if row['split'] == 'train')
    if len(dataset) != expected:
        raise ValueError('Training dataset did not load every qualified window')
    dataset.normalizer = norm
    added = inject_causal_onset_anchors(dataset)
    train = ReferenceWindows(dataset, sidecar)
    if (len(train.episodes) != sum(row['split'] == 'train' for row in rows)
            or not len(train.episodes) == len(dataset.anchors) == len(train.counts) == len(train.ends)
            or any(len(anchors) != count or np.any(np.diff(anchors) <= 0)
                   for anchors, count in zip(dataset.anchors, train.counts))
            or not np.array_equal(train.ends, dataset.cumulative)
            or train.ends[-1] != len(train) or len(train) != expected + sum(added.values())):
        raise ValueError('Inconsistent training episode offsets after onset injection')
    return train, added


def flat_profile_phases(command, anchors):
    vx, vy, yaw = command[:, :3].T
    if np.any(vy != 0) or (yaw.min() < 0 < yaw.max()):
        raise ValueError('Flat episodes must have no lateral command and a single yaw direction')
    moving, turning = vx > 0, yaw != 0
    active = moving | turning
    if turning.any():
        if moving.any() and not np.array_equal(moving, turning):
            raise ValueError('Walk-turn commands must apply forward speed and yaw simultaneously')
        side = 'left' if yaw.max() > 0 else 'right'
        profile = ('walk_turn_' if moving.any() else 'inplace_') + side
    elif moving.any():
        profile = 'forward'
    else:
        raise ValueError('Missing flat movement command')
    previously_active = np.r_[False, active[:-1]]
    starts = np.flatnonzero(active & ~previously_active)
    stops = np.flatnonzero(~active & previously_active)
    for tick in anchors:
        if tick < starts[0]:
            yield profile, 'first_stand'
        elif active[tick]:
            age = tick - starts[np.searchsorted(starts, tick, side='right') - 1]
            if age == 0:
                yield profile, None
            elif age <= 17:
                yield profile, 'onset'
            else:
                yield profile, 'start' if age < 32 else 'walk'
        else:
            stop_index = np.searchsorted(stops, tick, side='right') - 1
            if stop_index < 0:
                raise ValueError(f'Inactive tick {tick} after an onset has no preceding stop')
            yield profile, 'stop' if tick - stops[stop_index] < 35 else 'settled'


def build_pools(train):
    stair = defaultdict(list)
    flat = defaultdict(list)
    can_pair = np.zeros(len(train), dtype=bool)
    begin = 0
    for row, anchors, end in zip(train.episodes, train.dataset.anchors, train.ends):
        group = row['source_group']
        level = row['terrain_level']
        with h5py.File(row['path'], 'r') as episode:
            commands = episode['command'][:, :3]
            can_pair[begin:end - 1] = (
                (np.diff(anchors) == 1)
                & np.all(commands[anchors[:-1]] == commands[anchors[1:]], axis=1)
            )
            if row['terrain'] == 'stairs_up':
                for i, phase in enumerate(stair_phases(episode, anchors), begin):
                    stair[group, level, phase].append(i)
                    stair[group, 'all', 'all'].append(i)
                    if level >= 5:
                        stair[group, 'high', phase].append(i)
            else:
                for i, (profile, phase) in enumerate(flat_profile_phases(commands, anchors), begin):
                    if phase is not None:
                        flat[group, profile, phase].append(i)
        begin = end
    return ({key: np.asarray(value) for key, value in stair.items()},
            {key: np.asarray(value) for key, value in flat.items()}, can_pair)


def preferred_stair_pools(train, stair):
    """Filter the two delayed high-stair strata by each full episode's mean vx."""
    eligible = np.repeat(
        [row['cmd_vx_mean'] >= .35 for row in train.episodes],
        [len(anchors) for anchors in train.dataset.anchors],
    )
    for phase in ('step1_approach', 'climbing'):
        tag = ('stairs_dly25', 'high', phase)
        pool = stair.get(tag, np.array([], dtype=np.int64))
        preferred = pool[eligible[pool]]
        if not len(preferred):
            raise ValueError(f'No high stair windows at cmd_vx_mean >= 0.35: {tag}')
        stair['stairs_dly25', 'high_vx_ge_0.35', phase] = preferred


def slot_tags(slot):
    approach, climbing = 'step1_approach', 'climbing'
    forward = ('flat_turn_dly', 'flat_dly', 'flat_clean')[slot % 3]
    onset_forward = ('flat_dly', 'flat_clean', 'flat_turn_dly')[slot % 3]
    turn_phases = ('onset', 'start', 'walk')
    inplace_phases = (
        'onset', 'start', 'walk', 'first_stand',
        'onset', 'start', 'walk', 'stop',
        'onset', 'start', 'walk', 'settled',
    )
    side = ('left', 'right')[slot % 2]
    return (
        ('stairs_dly', 'high', approach),
        ('stairs_dly', 'high', climbing),
        ('stairs_dly', 'all', 'all'),
        ('stairs_dly25', 'high_vx_ge_0.35', approach),
        ('stairs_dly25', 'high_vx_ge_0.35', climbing),
        ('stairs_dly25', 'all', 'all'),
        ('stairs_ref_v2', 'high', approach),
        ('stairs_ref_v2', 'high', climbing),
        (forward, 'forward', ('start', 'walk')[(slot // 3) % 2]),
        (onset_forward, 'forward', 'onset'),
        (forward, 'forward', ('first_stand', 'stop', 'settled')[(slot // 3) % 3]),
        ('flat_turn_dly', 'inplace_left', inplace_phases[slot % 12]),
        ('flat_turn_dly', 'inplace_right', inplace_phases[(slot + 4) % 12]),
        ('flat_turn_dly', 'walk_turn_left', turn_phases[slot % 3]),
        ('flat_turn_dly', 'walk_turn_right', turn_phases[(slot + 1) % 3]),
        ('flat_turn_dly', f'walk_turn_{side}', ('walk', 'start', 'stop', 'settled', 'first_stand')[(slot // 2) % 5]),
    )


def sampling_strata(pools, can_pair):
    # Slot 10 has period 9, so the full schedule repeats every 180 slots.
    counts = {}
    for slot in range(SLOT_PERIOD):
        tags = slot_tags(slot)
        assert len(tags) == SLOT_SIZE and all(tag[0].startswith('stairs') for tag in tags[:8])
        assert all(tag[0].startswith('flat') for tag in tags[8:])
        for tag in tags:
            if tag not in pools or not len(pools[tag]):
                raise ValueError(f'Empty sampling stratum: {tag}')
            if '/'.join(tag) not in counts:
                counts['/'.join(tag)] = dict(windows=len(pools[tag]), pairable=int(can_pair[pools[tag]].sum()))
        candidates = [pools[tag][can_pair[pools[tag]]] for tag in tags]
        if (sum(bool(len(indices)) for indices in candidates) < PAIRS_PER_SLOT
                or len(np.unique(np.concatenate(candidates))) < PAIRS_PER_SLOT):
            raise ValueError(f'Fewer than eight feasible adjacent pairs for slot {slot}')
    return counts


def balanced_batches(pools, can_pair, slot_count, draws):
    rng = np.random.default_rng(SEED)
    pairable = {tag: pool[can_pair[pool]] for tag, pool in pools.items()}
    for slot in range(slot_count):
        tags = slot_tags(slot)
        order = rng.permutation(SLOT_SIZE)
        indices = np.array([rng.choice(pools[tag]) for tag in tags])
        pair_positions = [pos for pos in order if can_pair[indices[pos]]]
        for pos in order:
            if len(pair_positions) >= PAIRS_PER_SLOT:
                break
            eligible = pairable[tags[pos]]
            if not can_pair[indices[pos]] and len(eligible):
                indices[pos] = rng.choice(eligible)
                pair_positions.append(pos)
        if len(pair_positions) < PAIRS_PER_SLOT:
            raise ValueError(f'Fewer than eight adjacent pairs in slot {slot}')
        paired = set(pair_positions[:PAIRS_PER_SLOT])
        draws.update(tags)
        yield [(int(indices[pos]), pos in paired) for pos in order]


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
    for row in rows:
        with h5py.File(row['path'], 'r') as episode:
            row['cmd_vx_mean'] = float(episode['command'][:, 0].mean(dtype=np.float64))
    counts = dataset_counts(rows)
    train, anchors_added = training_windows(rows, norm, sidecar)
    val = {split: windows([row for row in rows if row['source_group'] == split], 'val', norm, sidecar)
           for split in VAL_SEEDS}
    stair, flat, can_pair = build_pools(train)
    preferred_stair_pools(train, stair)
    pools = {**stair, **flat}
    strata = sampling_strata(pools, can_pair)
    assert SEED == 202611289
    OUTPUT.mkdir(exist_ok=True)
    collection = OUTPUT / 'collection_manifest.json'
    save_json(collection, dict(camera_pose_sha256=camera, episodes=rows, excluded=excluded))
    log(event='preflight', dataset_counts=counts, excluded=excluded, pairable_windows=int(can_pair.sum()),
        train_windows=len(train), causal_anchors_added=dict(anchors_added), slot_period=SLOT_PERIOD,
        strata=strata, base_sha256=BASE_SHA, torch_version=torch.__version__, free_bytes=check_disk(HERE))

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
    slot_count = STEPS * ACCUMULATION
    sampler = balanced_batches(pools, can_pair, slot_count, draws)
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
            if indices is None or len(indices) != PAIRS_PER_SLOT:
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
    assert sum(draws.values()) == slot_count * SLOT_SIZE
    assert sum(n for key, n in draws.items() if key[0].startswith('stairs')) == slot_count * 8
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
               HERE / 'fit_head_stairs_v7.py', HERE / 'fit_head_stairs_v8_cmdcfg.py',
               HERE / 'cmdcfg_v2.py', HERE / 'run_stage6a_v8c_cmdcfg.sh',
               ROOT / 'src/policy.py', ROOT / 'src/checkpoint_io.py', ROOT / 'train/reference_training.py']
    protocol = dict(
        recipe='stairs_v8c_cmdcfg', controller='fresh_ddim2_overlap_50hz',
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
        samples_per_slot=SLOT_SIZE, stairs_per_slot=8, flat_per_slot=8, slots=slot_count,
        gradient_accumulation=ACCUMULATION, pairs_per_slot=PAIRS_PER_SLOT,
        sampled_windows=slot_count * SLOT_SIZE, sampled_adjacent_pairs=slot_count * PAIRS_PER_SLOT,
        sampler_strata=strata, sampler_slot_period=SLOT_PERIOD, causal_anchors_added=dict(anchors_added),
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
