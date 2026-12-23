"""Train focused forward + turns + stairs policy under real head camera + D435i FOV mask."""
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
SEED = 20261128
BASE_SHA = '7ed5b0861649d0c2fa06a5e3d2f0c91a204fd86239cd17b7f29de1ecae1f3f02'


def save_json(path, data):
    staging = path.with_suffix('.pending')
    staging.write_text(json.dumps(data, indent=2, allow_nan=False) + '\n')
    staging.replace(path)


def collect_episodes():
    episodes = []
    camera_sha = file_sha256(HERE / 'camera.json')
    for summary in sorted(HERE.glob('*/recording_summary.json')):
        if not summary.parent.name.startswith(('stairs_up_', 'stairs_down_', 'slopes_', 'flat_')):
            continue
        data = json.loads(summary.read_text())
        for receipt in data['files']:
            if not receipt['success'] or receipt.get('train_windows', 0) == 0:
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
                if terrain == 'flat' and f['command'][:, 0].min() < -0.05:
                    # User requested forward-only (no reverse).
                    continue
                episodes.append(dict(
                    path=str(path),
                    episode_id=str(f.attrs['episode_id']),
                    split=split,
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
    flat_fwd = {}
    flat_left = {}
    flat_right = {}
    offset = 0
    for row, anchors in zip(dataset.episodes, dataset.dataset.anchors):
        t = row['terrain']
        lvl = int(row['terrain_level'])
        if t == 'stairs_up':
            bucket = 'lvl0' if lvl == 0 else ('lvl1_2' if lvl <= 2 else ('lvl3_4' if lvl <= 4 else 'lvl5_6'))
            stairs_up.setdefault(bucket, []).extend(range(offset, offset + len(anchors)))
        elif t in ('stairs_down', 'slopes'):
            other_terrain.setdefault(t, []).extend(range(offset, offset + len(anchors)))
        elif t == 'flat':
            with h5py.File(row['path'], 'r') as f:
                cmd = f['command'][:, :3]
            if cmd[:, 0].max() > 0.05:
                target_pool = flat_fwd
            elif cmd[:, 2].max() > 0.05:
                target_pool = flat_left
            else:
                target_pool = flat_right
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
                target_pool.setdefault(phase, []).append(offset + i)
        offset += len(anchors)
    return stairs_up, flat_fwd, flat_left, flat_right, other_terrain


def balanced_batches(stairs_up, flat_fwd, flat_left, flat_right, other_terrain, batch_count, seed):
    rng = np.random.default_rng(seed)
    su_keys = ['lvl0', 'lvl1_2', 'lvl3_4', 'lvl5_6']
    assert all(k in stairs_up for k in su_keys), stairs_up.keys()
    su_weights = np.array([1.0, 2.0, 3.0, 3.5])
    su_weights /= su_weights.sum()
    fwd_keys = sorted(flat_fwd.keys())
    left_keys = sorted(flat_left.keys())
    right_keys = sorted(flat_right.keys())
    ot_keys = sorted(other_terrain.keys())

    for b in range(batch_count):
        indices = []
        # 9 stairs_up
        for _ in range(9):
            k = rng.choice(su_keys, p=su_weights)
            indices.append(int(rng.choice(stairs_up[k])))
        # 5 flat: 3 forward + 1 turn_left + 1 turn_right
        for i in range(3):
            indices.append(int(rng.choice(flat_fwd[fwd_keys[(b * 3 + i) % len(fwd_keys)]])))
        indices.append(int(rng.choice(flat_left[left_keys[b % len(left_keys)]])))
        indices.append(int(rng.choice(flat_right[right_keys[b % len(right_keys)]])))
        # 2 stairs_down / slopes
        for i in range(2):
            indices.append(int(rng.choice(other_terrain[ot_keys[(b + i) % len(ot_keys)]])))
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
    p.add_argument('--steps', type=int, default=1000)
    p.add_argument('--peak-lr', type=float, default=3.0e-5)
    p.add_argument('--output', type=Path, default=HERE / 'final_weights')
    args = p.parse_args()

    torch.manual_seed(SEED)
    torch.cuda.manual_seed_all(SEED)
    norm_path = args.metadata / 'normalizer.json'
    norm = json.loads(norm_path.read_text())
    base_weights = args.root / 'stone_rescue_500_20261122/weights'
    checkpoint = base_weights / 'student_final.pt'
    if file_sha256(checkpoint) != BASE_SHA:
        raise ValueError('Unexpected initialization checkpoint')
    sidecar = args.root / 'upper_reference.h5'

    data = collect_episodes()
    weights = args.output
    weights.mkdir(parents=True, exist_ok=True)
    save_json(weights / 'collection_manifest.json', {
        'camera_pose_sha256': file_sha256(HERE / 'camera.json'),
        'episodes': data,
    })

    train = windows(data, 'train', norm, sidecar, 1.0)
    val_su = windows([r for r in data if r['terrain'] == 'stairs_up'], 'val', norm, sidecar, 0.0)
    val_fl = windows([r for r in data if r['terrain'] == 'flat'], 'val', norm, sidecar, 0.0)

    stairs_up, flat_fwd, flat_left, flat_right, other_terrain = build_pools(train)
    su_val_idx = np.linspace(0, len(val_su) - 1, min(64, len(val_su)), dtype=int).tolist()
    fl_val_idx = np.linspace(0, len(val_fl) - 1, min(64, len(val_fl)), dtype=int).tolist()
    su_val_loader = DataLoader(Subset(val_su, su_val_idx), batch_size=8, num_workers=0)
    fl_val_loader = DataLoader(Subset(val_fl, fl_val_idx), batch_size=8, num_workers=0)

    sampler = list(balanced_batches(stairs_up, flat_fwd, flat_left, flat_right, other_terrain, args.steps * 2, SEED))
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
        flat_fwd_windows={k: len(v) for k, v in flat_fwd.items()},
        flat_left_windows={k: len(v) for k, v in flat_left.items()},
        flat_right_windows={k: len(v) for k, v in flat_right.items()},
        other_terrain_windows={k: len(v) for k, v in other_terrain.items()},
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
        if step == 1 or step % 100 == 0 or step == args.steps:
            print(json.dumps(dict(
                event='train', step=step, loss=total, grad_norm=grad.item(),
                lr=lr, elapsed_s=round(time.monotonic() - start, 1),
            )), flush=True)

    after_su = evaluate_mae(ema, diffusion, su_val_loader, val_su, norm)
    after_fl = evaluate_mae(ema, diffusion, fl_val_loader, val_fl, norm)
    manifest = weights / 'training_manifest.json'
    protocol = dict(
        recipe='g1_head_camera_d435fov_fwd_stairs',
        controller='fresh_ddim2_overlap_50hz',
        steps=args.steps,
        seed=SEED,
        base_weights_sha256=BASE_SHA,
        normalizer_sha256=file_sha256(norm_path),
        deployment_reference_sha256=file_sha256(args.root / 'reference_pose.json'),
        training_policy_sha256=file_sha256(args.root / 'src/policy.py'),
        collection_sha256=file_sha256(weights / 'collection_manifest.json'),
        camera_pose_sha256=file_sha256(HERE / 'camera.json'),
        d435_fov_mask=True,
        forward_only=True,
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
