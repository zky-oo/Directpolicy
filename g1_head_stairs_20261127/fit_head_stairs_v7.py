"""Fine-tune the 50 Hz D435i student on long stairs and forward/turn episodes."""
import argparse
from collections import Counter, defaultdict
import copy
import importlib.util
import json
import math
from pathlib import Path
import shutil
import sys
import time

import h5py
import numpy as np
import torch
from torch.utils.data import DataLoader

from checkpoint_io import file_sha256, load_policy
from g1_noise import TRAINING_NOISE_RECIPE, training_noise
from policy import POLICY_FORMAT, losses, sample_actions
from reference_training import ReferenceWindows, adjacent_loss, collate_pairs, move_reference_batch
from teacher_recording_v2.teacher_dataset import TeacherDataset
from train import move_batch

HERE = Path(__file__).resolve().parent
BASE_SHA = '5f1b9b1210369452a6ba67d20837444b8edf863d0af0c83edc554ed0a455a633'
SEED = 202611289
EVAL_SEED = 91513
SLOT_SIZE = 16
PAIRS_PER_SLOT = 8
ACCUMULATION = 2
EMA_RATE = 0.02
ADJACENT_WEIGHT = 0.45
WARMUP = 50
GIB = 1024 ** 3
GROUPS = {
    'stairs_dly25': ('stairs_dly25_72*', (4, 5)),
    'stairs_dly': ('stairs_dly_66*', (2, 3, 4)),
    'stairs_ref_v2': ('stairs_ref_v2_*', (0,)),
    'flat_turn_dly': ('flat_turn_dly_71*', (3, 4, 5)),
    'flat_dly': ('flat_dly_68*', (2, 3, 4)),
    'flat_clean': ('flat_clean_62*', (0,)),
}
VAL_SEEDS = {
    'stairs_dly25': (72101, 72102),
    'stairs_dly': (66101, 66102),
    'flat_turn_dly': (71101, 71102),
    'flat_clean': (62101, 62102),
}
FORWARD_GROUPS = ('flat_turn_dly', 'flat_dly', 'flat_clean')
ACTIVE_PHASES = ('start', 'walk')
STOP_PHASES = ('stop', 'settled')
FLAT_PHASES = ACTIVE_PHASES + STOP_PHASES
CLIMB_PHASES = ('step1_approach', 'climbing')
FOV = np.s_[6:48, 10:86]
ROWS, COLS = np.ogrid[:54, :96]
FOV_PIXELS = 42 * 76


def save_json(path, data):
    staging = path.with_suffix('.pending')
    staging.write_text(json.dumps(data, indent=2, allow_nan=False) + '\n')
    staging.replace(path)


def check_disk(path):
    free = shutil.disk_usage(path).free
    if free < 6 * GIB:
        raise RuntimeError(f'Insufficient disk space at {path}: {free / GIB:.2f} GiB free')
    return free


def action_delay_substeps(episode, allowed):
    attrs = episode.attrs
    if 'delay_substeps' in attrs:
        delay = int(attrs['delay_substeps'])
        if delay not in allowed or not np.isclose(attrs['action_delay_s'], delay * 0.005):
            raise ValueError(f'Unexpected recorded action delay in {episode.filename}')
        return delay

    # Legacy collectors lack delay metadata. Recover the causal delay from the
    # repeated PD target whose clipped torques match the substep recording.
    defaults, kp, kd, limits = (
        np.asarray(json.loads(attrs[key]), dtype=np.float32)
        for key in ('default_joint_pos', 'pd_kp', 'pd_kd', 'effort_limits_Nm')
    )
    q = episode['physics_q_pre'][:]
    dq = episode['physics_dq_pre'][:]
    actual_tau = episode['physics_tau_applied'][:]
    targets = np.repeat(episode['action'][:], 4, axis=0)
    matches = []
    for delay in allowed:
        shifted = np.concatenate((np.tile(defaults, (delay, 1)), targets[:len(targets) - delay]))
        expected_tau = np.clip(kp * (shifted.reshape(q.shape) - q) - kd * dq, -limits, limits)
        if np.allclose(expected_tau, actual_tau, atol=5e-4, rtol=0):
            matches.append(delay)
    if len(matches) != 1:
        raise ValueError(f'Action delay could not be verified in {episode.filename}: {matches}')
    return matches[0]


def collect_episodes(deploy_ref, camera_sha):
    episodes = []
    excluded = Counter(wood_dly=0, narrow_stairs=0, reverse=0, unqualified=0, unused_val=0)
    for group, (pattern, allowed_delays) in GROUPS.items():
        folders = sorted(path for path in HERE.glob(pattern) if path.is_dir())
        if not folders:
            raise ValueError(f'No collection directories for {pattern}')
        for folder in folders:
            folder_seed = int(folder.name.rsplit('_', 1)[1])
            summary = json.loads((folder / 'recording_summary.json').read_text())
            for receipt in summary['files']:
                path = folder / Path(receipt['path']).name
                with h5py.File(path, 'r') as episode:
                    attrs = episode.attrs
                    split = str(attrs['split'])
                    seed = int(attrs['terrain_seed'])
                    if split not in ('train', 'val') or split != receipt['split'] or seed != folder_seed:
                        raise ValueError(f'Split or seed mismatch: {path}')
                    if seed in VAL_SEEDS.get(group, ()) and split != 'val':
                        raise ValueError(f'Validation seed marked as training: {path}')
                    if split == 'val' and seed not in VAL_SEEDS.get(group, ()):
                        excluded['unused_val'] += 1
                        continue
                    count = int(episode['train_window_valid'][:].sum())
                    if bool(attrs['success']) != receipt['success'] or count != receipt['train_windows']:
                        raise ValueError(f'Qualification mismatch: {path}')
                    command = episode['command'][:, :3]
                    if not np.isfinite(command).all():
                        raise ValueError(f'Invalid command: {path}')
                    if command[:, 0].min() < -0.05:
                        excluded['reverse'] += 1
                        continue
                    if not receipt['success'] or not count:
                        excluded['unqualified'] += 1
                        continue
                    terrain = str(attrs['terrain_type'])
                    level = int(attrs['terrain_level'])
                    if terrain != ('stairs_up' if group.startswith('stairs') else 'flat'):
                        raise ValueError(f'Unexpected terrain: {path}')
                    if attrs.get('camera_pose_sha256') != camera_sha or not bool(attrs.get('d435_fov_mask')):
                        raise ValueError(f'Camera provenance mismatch: {path}')
                    if not np.isclose(attrs['control_dt'], .02) or not np.isclose(attrs['physics_dt'], .005):
                        raise ValueError(f'Control/physics timing mismatch: {path}')
                    ref = episode['ref_upper_dof'][:]
                    if not bool(attrs.get('ref_locked', True)) or not np.array_equal(
                        ref, np.broadcast_to(deploy_ref, (len(command), len(deploy_ref)))
                    ):
                        raise ValueError(f'Deployment upper DOF reference mismatch: {path}')
                    delay = action_delay_substeps(episode, allowed_delays)
                    episode_id = str(attrs['episode_id'])
                    geometry = str(attrs['terrain_geometry_sha256'])
                episodes.append(dict(
                    path=str(path), episode_id=episode_id, split=split, terrain_seed=seed,
                    terrain_level=level, terrain=terrain, source_group=group,
                    action_delay_ms=5 * delay, geometry_sha256=geometry, ref_upper_max_error_rad=0.0,
                    cmd_vx_min=float(command[:, 0].min()), qualified=True, source_qualified=True,
                    train_windows=count, sha256=file_sha256(path),
                ))

    for key in ('path', 'episode_id', 'sha256'):
        if len({row[key] for row in episodes}) != len(episodes):
            raise ValueError(f'Duplicate episode {key}')
    for key in ('terrain_seed', 'geometry_sha256'):
        train_keys, val_keys = (
            {row[key] for row in episodes if row['split'] == split
             and (key == 'terrain_seed' or row['terrain'] == 'stairs_up')}
            for split in ('train', 'val')
        )
        if train_keys & val_keys:
            raise ValueError(f'Train/validation overlap on {key}: {train_keys & val_keys}')
    for group, seeds in VAL_SEEDS.items():
        observed = {row['terrain_seed'] for row in episodes if row['split'] == 'val' and row['source_group'] == group}
        if observed != set(seeds):
            raise ValueError(f'Unexpected validation seeds for {group}: {observed}')
    return episodes, excluded


def windows(rows, split, norm, sidecar):
    dataset = TeacherDataset(
        {'future_offset_steps': 1, 'episodes': rows}, split, normalizer=None,
        velocity_dropout=1.0 if split == 'train' else 0.0, velocity_commands_only=True,
    )
    if len(dataset) != sum(row['train_windows'] for row in rows if row['split'] == split):
        raise ValueError(f'Dataset did not load every qualified {split} window')
    dataset.normalizer = norm
    return ReferenceWindows(dataset, sidecar)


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
    starts = np.flatnonzero(active & ~np.r_[False, active[:-1]])
    stops = np.flatnonzero(~active & np.r_[False, active[:-1]])
    for tick in anchors:
        if tick < starts[0]:
            yield profile, 'first_stand'
        elif active[tick]:
            start = starts[np.searchsorted(starts, tick, side='right') - 1]
            yield profile, 'start' if tick - start < 32 else 'walk'
        else:
            stop = stops[np.searchsorted(stops, tick, side='right') - 1]
            yield profile, 'stop' if tick - stop < 35 else 'settled'


def stair_phases(episode, anchors):
    joint_pos = episode['joint_pos'][:]
    z = episode['root_pos'][:, 2]
    knees = np.maximum(joint_pos[:, 3], joint_pos[:, 9])
    lifts = np.flatnonzero((knees > 1.25) | ((z - z[0]) > 0.05))
    if not len(lifts):
        raise ValueError(f'No first stair lift in {episode.filename}')
    lift = lifts[0]
    top = z.max() - 0.04
    for tick in anchors:
        if lift - 45 <= tick <= lift + 25:
            yield 'step1_approach'
        elif tick > lift + 25 and z[tick] < top:
            yield 'climbing'
        else:
            yield 'other'


def build_pools(train):
    stair = defaultdict(list)
    flat = defaultdict(list)
    can_pair = np.zeros(len(train), dtype=bool)
    begin = 0
    for row, anchors in zip(train.episodes, train.dataset.anchors):
        group = row['source_group']
        level = row['terrain_level']
        with h5py.File(row['path'], 'r') as episode:
            commands = episode['command'][:, :3]
            end = begin + len(anchors)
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
                    flat[group, profile, phase].append(i)
        begin += len(anchors)
    return ({key: np.asarray(value) for key, value in stair.items()},
            {key: np.asarray(value) for key, value in flat.items()}, can_pair)


def balanced_batches(stair, flat, can_pair, slot_count, seed, draws):
    rng = np.random.default_rng(seed)
    for slot in range(slot_count):
        pools = []
        tags = []
        for i, level in enumerate(range(4, 8)):
            phase = 'other' if i == slot % 4 and slot % 2 == 0 else CLIMB_PHASES[(i + slot) % 2]
            pools.append(stair['stairs_dly25', level, phase])
            tags.append((f'stairs_dly25_L{level}', phase))
        for i, phase in enumerate(CLIMB_PHASES):
            scope, phase = ('all', 'all') if slot % 4 == i else ('high', phase)
            pools.append(stair['stairs_dly', scope, phase])
            tags.append(('stairs_dly', phase))
        scope, phase = ('all', 'all') if slot % 4 == 3 else ('high', CLIMB_PHASES[slot % 2])
        pools.append(stair['stairs_ref_v2', scope, phase])
        tags.append(('stairs_ref_v2', phase))

        for i, group in enumerate(FORWARD_GROUPS):
            phase = FLAT_PHASES[(slot + i) % 4]
            pools.append(flat[group, 'forward', phase])
            tags.append((f'{group}/forward', phase))
        for i, side in enumerate(('left', 'right')):
            group = FORWARD_GROUPS[(slot + i) % 3]
            phase = STOP_PHASES[(slot // 4) % 2] if slot % 4 == i else ACTIVE_PHASES[(slot + i) % 2]
            profile = f'inplace_{side}'
            pools.append(flat[group, profile, phase])
            tags.append((profile, phase))

            profile = f'walk_turn_{side}'
            for j in range(2):
                phase = STOP_PHASES[(slot // 2) % 2] if slot % 2 == i and j == 1 else ACTIVE_PHASES[(slot + j) % 2]
                pools.append(flat['flat_turn_dly', profile, phase])
                tags.append((profile, phase))

        indices = np.asarray([rng.choice(pool) for pool in pools])
        order = rng.permutation(SLOT_SIZE)
        eligible = [int(pos) for pos in order if can_pair[indices[pos]]]
        if len(eligible) < PAIRS_PER_SLOT:
            for pos in order:
                if can_pair[indices[pos]]:
                    continue
                pool = pools[pos][can_pair[pools[pos]]]
                if len(pool):
                    indices[pos] = rng.choice(pool)
                    eligible.append(int(pos))
                if len(eligible) == PAIRS_PER_SLOT:
                    break
        if len(eligible) < PAIRS_PER_SLOT:
            raise ValueError('Fewer than eight pairable consecutive windows in slot')
        paired = set(eligible[:PAIRS_PER_SLOT])
        draws.update(tags)
        yield [(int(indices[pos]), pos in paired) for pos in order]


def enforce_hole_value(obs):
    depth = obs['depth']
    obs['depth'] = torch.where(obs['depth_valid'] > 0.5, depth, torch.ones_like(depth))


def heavy_holes(rng):
    while True:
        holes = rng.random((54, 96)) < rng.uniform(.03, .12)
        for _ in range(rng.integers(2, 7)):
            height, width = rng.integers(3, 15), rng.integers(5, 27)
            row, col = rng.integers(8, 48), rng.integers(10, 86)
            dy, dx = ROWS - row, COLS - col
            if rng.random() < .5:
                holes |= (dy >= -(height // 2)) & (dy < height - height // 2) & (
                    (dx >= -(width // 2)) & (dx < width - width // 2)
                )
            else:
                holes |= (2 * dy / height) ** 2 + (2 * dx / width) ** 2 <= 1
        if rng.random() < .5:
            row, col = rng.integers(8, 48), rng.integers(10, 86)
            height, width = rng.integers(1, 4), rng.integers(14, 56)
            holes[row:row + height, col:min(col + width, 86)] = True
        coverage = holes[FOV].mean()
        if .15 <= coverage <= .45:
            return holes, coverage


class DepthAugmentation:
    """One spatial mask and noise field per sample, shared over both histories."""

    def __init__(self, seed):
        self.rng = np.random.default_rng(seed)
        self.counts = Counter()
        self.heavy_coverages = []

    @torch.no_grad()
    def __call__(self, current, following, indices):
        obs = current['obs']
        n, _, _, height, width = obs['depth'].shape
        if (height, width) != (54, 96):
            raise ValueError('Unexpected depth resolution')
        rng = self.rng
        null = rng.random(n) < .15
        modes = rng.choice(('clean', 'light', 'heavy'), size=n, p=(.20, .25, .55))
        modes[null] = 'null'
        self.counts.update(modes.tolist())
        shift = np.zeros(n, dtype=np.int64)
        scale = np.ones(n, dtype=np.float32)
        bias = np.zeros(n, dtype=np.float32)
        sigma = np.zeros(n, dtype=np.float32)
        holes = np.zeros((n, height, width), dtype=bool)
        for i, mode in enumerate(modes):
            if mode == 'light':
                shift[i] = rng.integers(-1, 2)
                scale[i] = rng.uniform(.96, 1.06)
                bias[i] = rng.uniform(-.03, .08)
                sigma[i] = rng.uniform(.01, .02)
                holes[i] = rng.random((height, width)) < rng.uniform(.05, .15)
            elif mode == 'heavy':
                shift[i] = rng.integers(-2, 3)
                scale[i] = rng.uniform(.94, 1.08)
                bias[i] = rng.uniform(-.05, .20)
                sigma[i] = rng.uniform(.01, .025)
                holes[i], coverage = heavy_holes(rng)
                self.heavy_coverages.append(coverage)
        device = obs['depth'].device
        dy = torch.as_tensor(shift, device=device).view(n, 1, 1, 1, 1)
        source_row = torch.arange(height, device=device).view(1, 1, 1, height, 1) - dy
        hole_mask = torch.as_tensor(holes, device=device)[:, None, None]
        scale = torch.as_tensor(scale, device=device).view(n, 1, 1, 1, 1)
        bias = torch.as_tensor(bias, device=device).view(n, 1, 1, 1, 1)
        sigma = torch.as_tensor(sigma, device=device).view(n, 1, 1, 1, 1)
        noise = torch.randn((n, 1, 1, height, width), device=device) * sigma
        geometric = torch.as_tensor(np.isin(modes, ('light', 'heavy')), device=device).view(n, 1, 1, 1, 1)
        unconditional = torch.as_tensor(null, device=device).view(n, 1, 1, 1, 1)
        transform = (source_row, hole_mask, scale, bias, noise, geometric, unconditional)
        self.apply(obs, transform)
        if following is not None:
            self.apply(following['obs'], tuple(value[indices] for value in transform))

    @staticmethod
    def apply(obs, transform):
        enforce_hole_value(obs)
        depth, valid = obs['depth'], obs['depth_valid']
        rows, holes, scale, bias, noise, geometric, null = transform
        gather_rows = rows.clamp(0, depth.shape[-2] - 1).expand_as(depth)
        shifted_depth = depth.gather(-2, gather_rows)
        shifted_valid = valid.gather(-2, gather_rows) > .5
        shifted_valid &= (rows >= 0) & (rows < depth.shape[-2]) & ~holes
        meters = ((shifted_depth * .95 + 1.05) * scale + bias) * (1 + noise)
        shifted_valid &= (meters > .10) & (meters < 2.0)
        aug_depth = (meters.clamp(.10, 2.0) - 1.05) / .95
        out_valid = torch.where(geometric, shifted_valid.to(valid.dtype), valid)
        obs['depth_valid'] = torch.where(null, torch.zeros_like(valid), out_valid)
        obs['depth'] = torch.where(geometric, aug_depth, depth)
        enforce_hole_value(obs)

    def summary(self):
        coverage = np.asarray(self.heavy_coverages)
        return dict(
            counts=dict(self.counts), heavy_fov_hole_fraction_min=float(coverage.min()),
            heavy_fov_hole_fraction_mean=float(coverage.mean()),
            heavy_fov_hole_fraction_max=float(coverage.max()),
        )


@torch.no_grad()
def evaluate_mae(model, diffusion, dataset, norm, split, stage):
    started = time.monotonic()
    loader = DataLoader(dataset, batch_size=SLOT_SIZE, shuffle=False, num_workers=2, pin_memory=True)
    generator = torch.Generator(device='cuda').manual_seed(EVAL_SEED)
    total, count = 0.0, 0
    for raw in loader:
        batch = move_reference_batch(raw, 'cuda', move_batch)
        enforce_hole_value(batch['obs'])
        prediction, _, _ = sample_actions(
            model, diffusion, batch['obs'], norm['fields']['future_state'], ddim_steps=2, generator=generator,
        )
        error = (dataset.decode_action(prediction[:, :4]) - dataset.decode_action(batch['action'][:, :4]))
        total += error.abs().mean((1, 2)).sum().item()
        count += len(error)
    if count != len(dataset) or not math.isfinite(total):
        raise ValueError(f'Incomplete or nonfinite validation for {split}')
    mae = total / count
    print(json.dumps(dict(event='validation', stage=stage, split=split, windows=count, mae_rad=mae,
                          elapsed_s=round(time.monotonic() - started, 1))), flush=True)
    return mae


def dataset_counts(rows):
    counts = {group: {'train': {'episodes': 0, 'windows': 0}, 'val': {'episodes': 0, 'windows': 0}}
              for group in (*GROUPS, 'wood_dly', 'narrow_stairs')}
    for row in rows:
        count = counts[row['source_group']][row['split']]
        count['episodes'] += 1
        count['windows'] += row['train_windows']
    return counts


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('root', type=Path)
    parser.add_argument('metadata', type=Path)
    parser.add_argument('--steps', type=int, default=3000)
    parser.add_argument('--peak-lr', type=float, default=1.5e-4)
    parser.add_argument('--seed', type=int, default=SEED)
    parser.add_argument('--output', type=Path, default=HERE / 'stairs_v7_cfg_weights')
    args = parser.parse_args()

    check_disk(HERE)
    adapter_path = Path(importlib.util.find_spec('student_adapter').origin).resolve()
    if Path(sys.path[1]).resolve() != (args.root / 'eval').resolve() or adapter_path != (
        args.root / 'eval/student_adapter.py'
    ).resolve():
        raise ValueError(f'Expected the 50 Hz eval StudentAdapter first on PYTHONPATH, got {adapter_path}')
    torch.manual_seed(args.seed)
    torch.cuda.manual_seed_all(args.seed)
    total_memory = torch.cuda.get_device_properties(0).total_memory
    torch.cuda.set_per_process_memory_fraction(min(1.0, 4 * GIB / total_memory))
    checkpoint = HERE / 'final_weights/student_final.pt'
    if file_sha256(checkpoint) != BASE_SHA:
        raise ValueError(f'Unexpected initialization checkpoint SHA-256: {checkpoint}')
    norm_path = args.metadata / 'normalizer.json'
    normalizer_sha = file_sha256(norm_path)
    norm = json.loads(norm_path.read_text())
    pose_path = args.root / 'reference_pose.json'
    deploy_ref = np.asarray(json.loads(pose_path.read_text())['pose_rad'], np.float32)
    camera_sha = file_sha256(HERE / 'camera.json')
    sidecar = args.root / 'upper_reference.h5'

    rows, excluded = collect_episodes(deploy_ref, camera_sha)
    counts = dataset_counts(rows)
    train = windows(rows, 'train', norm, sidecar)
    val = {group: windows([r for r in rows if r['source_group'] == group], 'val', norm, sidecar)
           for group in VAL_SEEDS}
    stair, flat, can_pair = build_pools(train)
    # A complete sampling cycle exercises every split/phase before CUDA work.
    list(balanced_batches(stair, flat, can_pair, 24, args.seed, Counter()))
    weights = args.output
    weights.mkdir(parents=True, exist_ok=True)
    if any((weights / name).exists() for name in ('student_final.pt', 'completed.json')):
        raise FileExistsError(f'Output already contains a completed checkpoint: {weights}')
    collection_manifest = weights / 'collection_manifest.json'
    save_json(collection_manifest, dict(camera_pose_sha256=camera_sha, episodes=rows))
    print(json.dumps(dict(event='preflight', base_checkpoint=str(checkpoint), base_sha256=BASE_SHA,
                          student_adapter=str(adapter_path), dataset_counts=counts, excluded=excluded,
                          action_delay_ms={group: sorted({r['action_delay_ms'] for r in rows
                                                         if r['source_group'] == group}) for group in GROUPS},
                          train_episodes=len(train.episodes), train_windows=len(train),
                          pairable_windows=int(can_pair.sum()))), flush=True)

    model, diffusion, _ = load_policy(checkpoint, norm_path, 'cuda', checkpoint.parent / 'training_manifest.json')
    ema = copy.deepcopy(model).eval()
    before = {group: evaluate_mae(ema, diffusion, data, norm, group, 'before') for group, data in val.items()}

    draws = Counter()
    sampler = balanced_batches(stair, flat, can_pair, args.steps * ACCUMULATION, args.seed, draws)
    loader = iter(DataLoader(train, batch_sampler=sampler, num_workers=2, collate_fn=collate_pairs,
                             pin_memory=True, prefetch_factor=2))
    augment = DepthAugmentation(args.seed + 1)
    model.train().requires_grad_(True)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.peak_lr, weight_decay=1e-4)
    start = time.monotonic()
    trace = []
    for step in range(1, args.steps + 1):
        optimizer.zero_grad(set_to_none=True)
        total, base_total, adjacent_total = 0.0, 0.0, 0.0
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
            total += loss.item() / ACCUMULATION
            base_total += base_loss.item() / ACCUMULATION
            adjacent_total += adjacent.item() / ACCUMULATION
        grad = torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0, error_if_nonfinite=True)
        if step <= WARMUP:
            lr = args.peak_lr * step / WARMUP
        else:
            progress = (step - WARMUP) / (args.steps - WARMUP)
            lr = args.peak_lr * (.15 + .85 * .5 * (1.0 + math.cos(math.pi * progress)))
        for group in optimizer.param_groups:
            group['lr'] = lr
        optimizer.step()
        with torch.no_grad():
            for dst, src in zip(ema.parameters(), model.parameters()):
                dst.lerp_(src, EMA_RATE)
        trace.append((total, base_total, adjacent_total))
        if step == 1 or step % 200 == 0 or step == args.steps:
            check_disk(HERE)
            print(json.dumps(dict(event='train', step=step, loss=total, grad_norm=grad.item(), lr=lr,
                                  mean_loss_last_200=float(np.mean(trace[-200:], axis=0)[0]),
                                  peak_cuda_allocated_mib=torch.cuda.max_memory_allocated() / 1024 ** 2,
                                  peak_cuda_reserved_mib=torch.cuda.max_memory_reserved() / 1024 ** 2,
                                  elapsed_s=round(time.monotonic() - start, 1))), flush=True)

    del optimizer, model, loader, current, next_window, raw, following, loss, base_loss, adjacent
    torch.cuda.empty_cache()
    after = {group: evaluate_mae(ema, diffusion, data, norm, group, 'after') for group, data in val.items()}
    check_disk(weights)
    mae = {group: dict(before=before[group], after=after[group], improved=after[group] < before[group])
           for group in VAL_SEEDS}
    if not all(torch.isfinite(value).all().item() for value in ema.state_dict().values()):
        raise RuntimeError('Nonfinite EMA state')
    curve = np.asarray(trace)
    loss_summary = dict(
        steps=len(trace), first=float(curve[0, 0]), last=float(curve[-1, 0]),
        min=float(curve[:, 0].min()), max=float(curve[:, 0].max()),
        first_200_mean=float(curve[:200, 0].mean()), last_200_mean=float(curve[-200:, 0].mean()),
        finite=True,
    )
    protocol = dict(
        recipe='g1_head_camera_d435fov_stairs_v7_cfg', controller='fresh_ddim2_overlap_50hz',
        command=sys.argv, steps=args.steps, seed=args.seed, base_weights_sha256=BASE_SHA,
        normalizer_sha256=normalizer_sha, deployment_reference_sha256=file_sha256(pose_path),
        training_policy_sha256=file_sha256(args.root / 'src/policy.py'),
        training_script_sha256=file_sha256(HERE / 'fit_head_stairs_v7.py'),
        collection_sha256=file_sha256(collection_manifest), camera_pose_sha256=camera_sha,
        d435_fov_mask=True, ref_locked=True, forward_only=True, dataset_counts=counts, excluded=excluded,
        train_episodes=len(train.episodes), train_windows=len(train),
        validation_seeds=VAL_SEEDS, validation_ddim_steps=2, validation_seed=EVAL_SEED,
        validation_action_horizon=4, val_mae_rad=mae,
        samples_per_slot=SLOT_SIZE, gradient_accumulation=ACCUMULATION,
        effective_batch_size=SLOT_SIZE * ACCUMULATION, pairs_per_slot=PAIRS_PER_SLOT,
        adjacent_loss_weight=ADJACENT_WEIGHT, ema_update_rate=EMA_RATE,
        warmup_steps=WARMUP, final_lr_factor=.15, peak_learning_rate=args.peak_lr,
        training_noise=TRAINING_NOISE_RECIPE, velocity_valid_dropout=1.0,
        invalid_normalized_depth=1.0, p_uncond=.15,
        conditional_augmentation_probs={'clean': .20, 'light': .25, 'heavy': .55},
        depth_augmentation=augment.summary(), loss=loss_summary,
        sampler_draws={f'{group}/{phase}': count for (group, phase), count in sorted(draws.items())},
        peak_cuda_allocated_mib=torch.cuda.max_memory_allocated() / 1024 ** 2,
        peak_cuda_reserved_mib=torch.cuda.max_memory_reserved() / 1024 ** 2,
    )
    # The checkpoint and final report cannot hash each other's full bytes.
    # Keep an immutable protocol for the existing checkpoint loader to verify.
    bound_manifest = weights / 'checkpoint_manifest.json'
    save_json(bound_manifest, protocol)
    target = weights / 'student_final.pt'
    pending = target.with_suffix('.pending')
    state = ema.state_dict()
    manifest_sha = file_sha256(bound_manifest)
    torch.save(dict(
        format=POLICY_FORMAT, step=args.steps, seed=args.seed, model=state, ema=state,
        model_config=ema.model_config, diffusion=diffusion.config(), normalizer_sha256=normalizer_sha,
        manifest_sha256=manifest_sha,
    ), pending)
    pending.replace(target)
    result = dict(
        checkpoint_sha256=file_sha256(target), checkpoint_manifest=bound_manifest.name,
        manifest_sha256=manifest_sha, optimizer_steps=args.steps, val_mae_rad=mae,
        all_validation_splits_improved=all(value['improved'] for value in mae.values()),
        nonfinite_loss_steps=0, disk_available_bytes=check_disk(weights),
    )
    save_json(weights / 'training_manifest.json', {**protocol, **result})
    save_json(weights / 'completed.json', result)
    print(json.dumps(dict(event='completed', **result)), flush=True)


if __name__ == '__main__':
    main()
