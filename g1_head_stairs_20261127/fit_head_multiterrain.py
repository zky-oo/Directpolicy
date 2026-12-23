"""Jointly adapt the multi-terrain G1 student to the real head camera + D435i FOV mask."""
import argparse
import copy
import json
from pathlib import Path
import time

import h5py
import numpy as np
import torch
from torch.utils.data import DataLoader, Subset

from checkpoint_io import file_sha256, load_policy
from g1_noise import TRAINING_NOISE_RECIPE, training_noise
from policy import POLICY_FORMAT, losses, sample_actions
from reference_training import ReferenceWindows, adjacent_loss, collate_pairs, move_reference_batch
from teacher_recording_v2.teacher_dataset import TeacherDataset
from train import move_batch

HERE = Path(__file__).resolve().parent
SEED = 20261127
BASE_SHA = '7ed5b0861649d0c2fa06a5e3d2f0c91a204fd86239cd17b7f29de1ecae1f3f02'


def save_json(path, data):
    staging = path.with_suffix('.pending')
    staging.write_text(json.dumps(data, indent=2, allow_nan=False) + '\n')
    staging.replace(path)


def collect_episodes():
    episodes = []
    camera_sha = file_sha256(HERE / 'camera.json')
    for summary in sorted(HERE.glob('*/recording_summary.json')):
        if not summary.parent.name.startswith(('stairs_up_', 'stairs_down_', 'slopes_', 'flat_', 'stairs_corr_')):
            continue
        data = json.loads(summary.read_text())
        for receipt in data['files']:
            if not receipt['success'] or receipt['train_windows'] == 0:
                continue
            path = summary.parent / Path(receipt['path']).name
            with h5py.File(path, 'r') as f:
                seed = int(f.attrs['terrain_seed'])
                split = str(f.attrs['split'])
                terrain = str(f.attrs['terrain_type'])
                level = int(f.attrs['terrain_level'])
                actual_windows = int(f['train_window_valid'][:].sum())
                if split not in ('train', 'val'):
                    raise ValueError(f'Unexpected split in {path}: {split}')
                if f.attrs.get('camera_pose_sha256') != camera_sha or not bool(f.attrs.get('d435_fov_mask', False)):
                    raise ValueError(f'Unexpected camera provenance: {path}')
                if not f.attrs['success'] or actual_windows != receipt['train_windows']:
                    raise ValueError(f'Qualification mismatch: {path}')
                chain = str(f.attrs.get('rollin_policy_sha256', ''))
                if chain:
                    student = f['student_applied'][:].astype(bool)
                    anchors = np.flatnonzero(f['train_window_valid'][:])
                    if student.sum() != f.attrs['student_control_frames'] or not student.any():
                        raise ValueError(f'Missing student roll-in: {path}')
                    if np.any(anchors <= np.flatnonzero(student)[-1]) or any(student[i:i + 20].any() for i in anchors):
                        raise ValueError(f'Nonteacher correction targets: {path}')
                episodes.append(dict(
                    path=str(path),
                    episode_id=str(f.attrs['episode_id']),
                    split=split,
                    rollin_policy_sha256=chain,
                    terrain_seed=seed,
                    terrain_level=level,
                    terrain=terrain,
                    qualified=True,
                    source_qualified=True,
                    train_windows=actual_windows,
                    sha256=file_sha256(path),
                ))
    if len({r['episode_id'] for r in episodes}) != len(episodes):
        raise ValueError('Duplicate episodes')
    return episodes


def windows(rows, split, norm, sidecar, dropout):
    dataset = TeacherDataset(
        {'future_offset_steps': 1, 'episodes': rows},
        split,
        normalizer=None,
        velocity_dropout=dropout,
        velocity_commands_only=True,
    )
    dataset.normalizer = norm
    return ReferenceWindows(dataset, sidecar)


def build_pools(dataset):
    stairs_up = {}
    other_terrain = {}
    flat = {}
    corrections = {}
    offset = 0
    for row, anchors in zip(dataset.episodes, dataset.dataset.anchors):
        t = row['terrain']
        lvl = int(row['terrain_level'])
        if row['rollin_policy_sha256']:
            corrections.setdefault(f'corr_lvl{lvl}', []).extend(range(offset, offset + len(anchors)))
        if t == 'stairs_up':
            bucket = 'lvl0' if lvl == 0 else ('lvl1_2' if lvl <= 2 else ('lvl3_4' if lvl <= 4 else 'lvl5_6'))
            stairs_up.setdefault(bucket, []).extend(range(offset, offset + len(anchors)))
        elif t in ('stairs_down', 'slopes'):
            other_terrain.setdefault(t, []).extend(range(offset, offset + len(anchors)))
        elif t == 'flat':
            with h5py.File(row['path'], 'r') as f:
                cmd = f['command'][:, :3]
            if cmd[:, 0].max() > 0.05:
                d = 'forward'
            elif cmd[:, 0].min() < -0.05:
                d = 'reverse'
            elif cmd[:, 2].max() > 0.05:
                d = 'turn_left'
            else:
                d = 'turn_right'
            mag = np.linalg.norm(cmd, axis=1)
            starts = np.flatnonzero((mag[1:] > 0) & (mag[:-1] == 0)) + 1
            stops = np.flatnonzero((mag[1:] == 0) & (mag[:-1] > 0)) + 1
            for i, tick in enumerate(anchors):
                if len(starts) and tick < starts[0]:
                    phase = 'first_stand'
                elif mag[tick] > 0:
                    phase = 'start' if len(starts[starts <= tick]) and tick - starts[starts <= tick][-1] < 32 else 'walk'
                else:
                    phase = 'stop' if len(stops[stops <= tick]) and tick - stops[stops <= tick][-1] < 35 else 'settled'
                flat.setdefault(f'{d}_{phase}', []).append(offset + i)
        offset += len(anchors)
    return stairs_up, flat, other_terrain, corrections


def balanced_batches(stairs_up, flat, other_terrain, corrections, batch_count, seed):
    rng = np.random.default_rng(seed)
    su_keys = sorted(stairs_up.keys())
    fl_keys = sorted(flat.keys())
    ot_keys = sorted(other_terrain.keys())
    co_keys = sorted(corrections.keys())
    # Weight higher stair levels more than level 0
    su_weights = np.array([1.0 if k == 'lvl0' else (2.0 if k == 'lvl1_2' else 3.0) for k in su_keys])
    su_weights /= su_weights.sum()
    for b in range(batch_count):
        indices = []
        # 8 stairs_up (or 4 stairs_up + 4 corrections if corrections exist)
        n_su = 4 if co_keys else 8
        for _ in range(n_su):
            k = rng.choice(su_keys, p=su_weights)
            indices.append(int(rng.choice(stairs_up[k])))
        if co_keys:
            for i in range(4):
                k = co_keys[(b + i) % len(co_keys)]
                indices.append(int(rng.choice(corrections[k])))
        # 6 flat_multidir across directions & phases
        for i in range(6):
            k = fl_keys[(b * 6 + i) % len(fl_keys)]
            indices.append(int(rng.choice(flat[k])))
        # 2 stairs_down / slopes
        for i in range(2):
            k = ot_keys[(b + i) % len(ot_keys)]
            indices.append(int(rng.choice(other_terrain[k])))
        rng.shuffle(indices)
        yield [(idx, i < 4) for i, idx in enumerate(indices)]


@torch.no_grad()
def evaluate_mae(model, diffusion, loader, dataset, norm):
    total = 0.0
    count = 0
    generator = torch.Generator(device='cuda').manual_seed(91513)
    for raw in loader:
        batch = move_reference_batch(raw, 'cuda', move_batch)
        output, _, _ = sample_actions(
            model, diffusion, batch['obs'], norm['fields']['future_state'],
            ddim_steps=2, generator=generator,
        )
        error = (dataset.decode_action(output[:, :4]) - dataset.decode_action(batch['action'][:, :4])).abs().mean((1, 2))
        total += error.sum().item()
        count += len(error)
    return total / max(1, count)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('root', type=Path)
    p.add_argument('metadata', type=Path)
    p.add_argument('--steps', type=int, default=800)
    p.add_argument('--peak-lr', type=float, default=3.0e-5)
    p.add_argument('--parent', type=Path)
    p.add_argument('--output', type=Path, default=HERE / 'weights')
    args = p.parse_args()

    torch.manual_seed(SEED)
    torch.cuda.manual_seed_all(SEED)
    norm_path = args.metadata / 'normalizer.json'
    norm = json.loads(norm_path.read_text())
    base_weights = args.parent or (args.root / 'stone_rescue_500_20261122/weights')
    expected_sha = (
        json.loads((args.parent / 'completed.json').read_text())['checkpoint_sha256']
        if args.parent else BASE_SHA
    )
    checkpoint = base_weights / 'student_final.pt'
    if file_sha256(checkpoint) != expected_sha:
        raise ValueError('Unexpected initialization checkpoint')
    sidecar = args.root / 'upper_reference.h5'

    data = collect_episodes()
    if args.parent:
        if set(r['rollin_policy_sha256'] for r in data if r['rollin_policy_sha256']) != {expected_sha}:
            raise ValueError('Corrections must come from parent checkpoint')

    weights = args.output
    weights.mkdir(parents=True, exist_ok=True)
    save_json(weights / 'collection_manifest.json', {
        'camera_pose_sha256': file_sha256(HERE / 'camera.json'),
        'episodes': data,
    })

    train = windows(data, 'train', norm, sidecar, 1.0)
    val_su = windows([r for r in data if r['terrain'] == 'stairs_up'], 'val', norm, sidecar, 0.0)
    val_fl = windows([r for r in data if r['terrain'] == 'flat'], 'val', norm, sidecar, 0.0)

    stairs_up, flat, other_terrain, corrections = build_pools(train)
    assert stairs_up and flat and other_terrain, (len(stairs_up), len(flat), len(other_terrain))

    su_val_idx = np.linspace(0, len(val_su) - 1, min(64, len(val_su)), dtype=int).tolist()
    fl_val_idx = np.linspace(0, len(val_fl) - 1, min(64, len(val_fl)), dtype=int).tolist()
    su_val_loader = DataLoader(Subset(val_su, su_val_idx), batch_size=8, num_workers=0)
    fl_val_loader = DataLoader(Subset(val_fl, fl_val_idx), batch_size=8, num_workers=0)

    sampler = list(balanced_batches(stairs_up, flat, other_terrain, corrections, args.steps * 2, SEED))
    fit_loader = iter(DataLoader(train, batch_sampler=sampler, num_workers=2, collate_fn=collate_pairs, pin_memory=True))

    model, diffusion, _ = load_policy(checkpoint, norm_path, 'cuda', base_weights / 'training_manifest.json')
    ema = copy.deepcopy(model).eval()
    before_su = evaluate_mae(ema, diffusion, su_val_loader, val_su, norm)
    before_fl = evaluate_mae(ema, diffusion, fl_val_loader, val_fl, norm)
    print(json.dumps(dict(
        event='preflight',
        train_episodes=len(train.episodes),
        stairs_up_val_episodes=len(val_su.episodes),
        flat_val_episodes=len(val_fl.episodes),
        stairs_up_windows={k: len(v) for k, v in stairs_up.items()},
        flat_pool_buckets=len(flat),
        other_terrain_windows={k: len(v) for k, v in other_terrain.items()},
        correction_windows={k: len(v) for k, v in corrections.items()},
        before_stairs_up_mae_rad=before_su,
        before_flat_mae_rad=before_fl,
    )), flush=True)

    model.train().requires_grad_(True)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.peak_lr, weight_decay=1e-4)
    start = time.monotonic()
    for step in range(1, args.steps + 1):
        optimizer.zero_grad(set_to_none=True)
        total = 0.0
        for slot in range(2):
            batch_raw, indices, following = next(fit_loader)
            current = move_reference_batch(batch_raw, 'cuda', move_batch)
            with torch.autocast(device_type='cuda', dtype=torch.bfloat16):
                loss, _ = losses(model, diffusion, current, training_noise(current, diffusion))
                if following is not None and slot == 0:
                    extra, _ = adjacent_loss(
                        model, diffusion, current, indices.to('cuda'),
                        move_reference_batch(following, 'cuda', move_batch),
                    )
                    loss = loss + 0.25 * extra
            if not torch.isfinite(loss):
                raise RuntimeError(f'Nonfinite loss at step {step}')
            (loss / 2).backward()
            total += loss.item() / 2
        grad = torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0, error_if_nonfinite=True)
        lr = args.peak_lr * min(1.0, step / 30.0) * (0.25 + 0.75 * (1.0 - step / args.steps))
        for pg in optimizer.param_groups:
            pg['lr'] = lr
        optimizer.step()
        with torch.no_grad():
            for dst_p, src_p in zip(ema.parameters(), model.parameters()):
                dst_p.lerp_(src_p, 0.02)
        if step == 1 or step % 50 == 0 or step == args.steps:
            print(json.dumps(dict(
                event='train', step=step, loss=total, grad_norm=grad.item(),
                lr=lr, elapsed_s=round(time.monotonic() - start, 1),
            )), flush=True)

    after_su = evaluate_mae(ema, diffusion, su_val_loader, val_su, norm)
    after_fl = evaluate_mae(ema, diffusion, fl_val_loader, val_fl, norm)
    manifest = weights / 'training_manifest.json'
    protocol = dict(
        recipe='g1_head_camera_d435fov_multiterrain',
        controller='fresh_ddim2_overlap_50hz',
        steps=args.steps,
        seed=SEED,
        base_weights_sha256=expected_sha,
        normalizer_sha256=file_sha256(norm_path),
        deployment_reference_sha256=file_sha256(args.root / 'reference_pose.json'),
        training_policy_sha256=file_sha256(args.root / 'src/policy.py'),
        collection_sha256=file_sha256(weights / 'collection_manifest.json'),
        camera_pose_sha256=file_sha256(HERE / 'camera.json'),
        d435_fov_mask=True,
        training_noise=TRAINING_NOISE_RECIPE,
        train_episodes=len(train.episodes),
        train_windows=len(train),
        effective_batch_size=32,
        peak_learning_rate=args.peak_lr,
        velocity_valid_dropout=1.0,
    )
    save_json(manifest, protocol)
    target = weights / 'student_final.pt'
    pending = target.with_suffix('.pending')
    torch.save(dict(
        format=POLICY_FORMAT,
        step=args.steps,
        seed=SEED,
        ema=ema.state_dict(),
        model_config=ema.model_config,
        diffusion=diffusion.config(),
        normalizer_sha256=file_sha256(norm_path),
        manifest_sha256=file_sha256(manifest),
    ), pending)
    pending.replace(target)
    result = dict(
        checkpoint_sha256=file_sha256(target),
        optimizer_steps=args.steps,
        before_stairs_up_mae_rad=before_su,
        after_stairs_up_mae_rad=after_su,
        before_flat_mae_rad=before_fl,
        after_flat_mae_rad=after_fl,
    )
    save_json(weights / 'completed.json', result)
    print(json.dumps(dict(event='export', **result)), flush=True)


if __name__ == '__main__':
    main()
