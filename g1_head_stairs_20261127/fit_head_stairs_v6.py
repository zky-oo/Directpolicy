"""Fine-tune 50Hz head-camera student v6 on 10-20ms substep-delayed closed-loop Teacher trajectories + clean anchors."""
import argparse
import copy
import json
import math
from pathlib import Path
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
SEED = 202611289
BASE_SHA = '5f1b9b1210369452a6ba67d20837444b8edf863d0af0c83edc554ed0a455a633'


def save_json(path, data):
    staging = path.with_suffix('.pending')
    staging.write_text(json.dumps(data, indent=2, allow_nan=False) + '\n')
    staging.replace(path)


def collect_episodes(deploy_ref):
    episodes = []
    camera_sha = file_sha256(HERE / 'camera.json')
    prefixes = ('stairs_dly_', 'wood_dly_', 'flat_dly_', 'narrow_stairs_', 'stairs_ref_', 'flat_clean_', 'flat_')
    for summary in sorted(HERE.glob('*/recording_summary.json')):
        dname = summary.parent.name
        if not dname.startswith(prefixes):
            continue
        if dname.startswith('stairs_dly_'):
            group = 'stairs_dly'
        elif dname.startswith('wood_dly_'):
            group = 'wood_dly'
        elif dname.startswith('flat_dly_'):
            group = 'flat_dly'
        elif dname.startswith('narrow_stairs_'):
            group = 'narrow_stairs'
        elif dname.startswith('stairs_ref_v2_'):
            group = 'stairs_ref_v2'
        elif dname.startswith('stairs_ref_'):
            group = 'stairs_ref'
        elif dname.startswith('flat_clean_'):
            group = 'flat_clean'
        else:
            group = 'flat'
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
                cmd_vx_mean = float(f['command'][:, 0].mean())
                if terrain == 'flat' and f['command'][:, 0].min() < -0.05:
                    continue
                if 'ref_upper_dof' not in f:
                    raise ValueError(f'Missing ref_upper_dof in {path}')
                ref_err = float(np.abs(f['ref_upper_dof'][:] - deploy_ref).max())
                if ref_err >= 0.02:
                    raise ValueError(f'Upper-reference mismatch ({ref_err:.4f} rad) in {path}')
                episodes.append(dict(
                    path=str(path),
                    episode_id=str(f.attrs['episode_id']),
                    split=split,
                    terrain_seed=seed,
                    terrain_level=level,
                    terrain=terrain,
                    source_group=group,
                    cmd_vx_mean=cmd_vx_mean,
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


def classify_flat(path, anchors, offset, fwd_pool, left_pool, right_pool):
    with h5py.File(path, 'r') as f:
        cmd = f['command'][:, :3]
    if cmd[:, 0].max() > 0.05:
        target_pool = fwd_pool
    elif cmd[:, 2].max() > 0.05:
        target_pool = left_pool
    else:
        target_pool = right_pool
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


def _split_climb_phases(path, anchors, offset, pool):
    with h5py.File(path, 'r') as f:
        q = f['joint_pos'][:]
        z = f['root_pos'][:, 2]
    knees = np.maximum(q[:, 3], q[:, 9])
    lift = np.flatnonzero((knees > 1.25) | ((z - z[0]) > 0.05))
    first_lift = int(lift[0]) if len(lift) else len(z)
    top_thresh = float(z.max()) - 0.04
    for i, tick in enumerate(anchors):
        if first_lift - 45 <= tick <= first_lift + 25:
            pool['step1_approach'].append(offset + i)
        elif tick > first_lift + 25 and z[tick] < top_thresh:
            pool['climbing'].append(offset + i)
        else:
            pool['other'].append(offset + i)


def build_pools(dataset):
    wood_dly = {'step1_approach': [], 'climbing': [], 'other': []}
    narrow = {'step1_approach': [], 'climbing': [], 'other': []}
    stairs_dly = {'high': [], 'all': []}
    stairs_clean = {'high': [], 'all': []}
    fd_fwd, fd_left, fd_right = {}, {}, {}
    fc_fwd, fc_left, fc_right = {}, {}, {}
    offset = 0
    for row, anchors in zip(dataset.episodes, dataset.dataset.anchors):
        grp = row['source_group']
        idxs = range(offset, offset + len(anchors))
        if grp == 'wood_dly':
            _split_climb_phases(row['path'], anchors, offset, wood_dly)
        elif grp == 'narrow_stairs':
            _split_climb_phases(row['path'], anchors, offset, narrow)
        elif grp == 'stairs_dly':
            stairs_dly['all'].extend(idxs)
            if row['terrain_level'] >= 5:
                stairs_dly['high'].extend(idxs)
        elif grp in ('stairs_ref', 'stairs_ref_v2'):
            stairs_clean['all'].extend(idxs)
            if row['terrain_level'] >= 5:
                stairs_clean['high'].extend(idxs)
        elif grp == 'flat_dly':
            classify_flat(row['path'], anchors, offset, fd_fwd, fd_left, fd_right)
        elif grp in ('flat_clean', 'flat'):
            classify_flat(row['path'], anchors, offset, fc_fwd, fc_left, fc_right)
        offset += len(anchors)

    for pool in (wood_dly, narrow):
        all_w = pool['step1_approach'] + pool['climbing'] + pool['other']
        for k in ('step1_approach', 'climbing', 'other'):
            if not pool[k]:
                pool[k] = list(all_w)
    for pool in (stairs_dly, stairs_clean):
        if not pool['high']:
            pool['high'] = list(pool['all'])
    return stairs_dly, wood_dly, narrow, stairs_clean, (fd_fwd, fd_left, fd_right), (fc_fwd, fc_left, fc_right)


def pick_from_cycle(pool, step_idx, rng, cycle):
    for offset in range(len(cycle)):
        key = cycle[(step_idx + offset) % len(cycle)]
        if key in pool and pool[key]:
            return int(rng.choice(pool[key]))
    keys = sorted(pool.keys())
    return int(rng.choice(pool[keys[step_idx % len(keys)]]))


def balanced_batches(stairs_dly, wood_dly, narrow, stairs_clean, fd_pools, fc_pools, batch_count, seed):
    rng = np.random.default_rng(seed)
    fd_fwd, fd_left, fd_right = fd_pools
    fc_fwd, fc_left, fc_right = fc_pools
    cycle_all = ['first_stand', 'start', 'walk', 'stop', 'stop', 'settled', 'settled']
    cycle_stop = ['stop', 'settled']
    cycle_move = ['first_stand', 'start', 'walk']

    for b in range(batch_count):
        indices = []
        # 8 stair windows: 3 stairs_dly + 3 wood_dly + 1 narrow + 1 stairs_clean(L5-L7)
        indices.append(int(rng.choice(stairs_dly['high'])))
        indices.append(int(rng.choice(stairs_dly['high'])))
        indices.append(int(rng.choice(stairs_dly['all'])))
        indices.append(int(rng.choice(wood_dly['step1_approach'])))
        indices.append(int(rng.choice(wood_dly['climbing'])))
        indices.append(int(rng.choice(wood_dly['step1_approach'] if (b % 2 == 0) else wood_dly['climbing'])))
        indices.append(int(rng.choice(narrow['step1_approach'] if (b % 2 == 0) else narrow['climbing'])))
        indices.append(int(rng.choice(stairs_clean['high'])))
        # 8 flat windows: 5 flat_dly (2 fwd stop/settled, 1 fwd move, 1 left, 1 right) + 3 flat_clean/flat (1 fwd stop/settled, 1 left, 1 right)
        indices.append(pick_from_cycle(fd_fwd, 0, rng, cycle_stop))
        indices.append(pick_from_cycle(fd_fwd, 1, rng, cycle_stop))
        indices.append(pick_from_cycle(fd_fwd, b, rng, cycle_move))
        indices.append(pick_from_cycle(fd_left, b, rng, cycle_all))
        indices.append(pick_from_cycle(fd_right, b, rng, cycle_all))
        indices.append(pick_from_cycle(fc_fwd, b, rng, cycle_stop))
        indices.append(pick_from_cycle(fc_left, b, rng, cycle_all))
        indices.append(pick_from_cycle(fc_right, b, rng, cycle_all))
        rng.shuffle(indices)
        yield [(idx, i < 8) for i, idx in enumerate(indices)]


def _apply_depth_aug(depth, valid, apply_mask, dy_vals, scale_vals, bias_vals):
    b_size = depth.shape[0]
    out_d = depth.clone()
    out_v = valid.clone()
    for i in range(b_size):
        if not apply_mask[i]:
            continue
        dy = int(dy_vals[i])
        if dy > 0:
            shifted_d = torch.zeros_like(out_d[i])
            shifted_v = torch.zeros_like(out_v[i])
            shifted_d[:, :, dy:, :] = out_d[i, :, :, :-dy, :]
            shifted_v[:, :, dy:, :] = out_v[i, :, :, :-dy, :]
        elif dy < 0:
            s = -dy
            shifted_d = torch.zeros_like(out_d[i])
            shifted_v = torch.zeros_like(out_v[i])
            shifted_d[:, :, :-s, :] = out_d[i, :, :, s:, :]
            shifted_v[:, :, :-s, :] = out_v[i, :, :, s:, :]
        else:
            shifted_d = out_d[i]
            shifted_v = out_v[i]
        d_m = shifted_d * 0.95 + 1.05
        d_new = d_m * scale_vals[i] + bias_vals[i]
        d_new = d_new + torch.randn_like(d_new) * (0.010 * d_new.abs())
        drop = torch.rand_like(d_new) >= 0.010
        v_bool = (shifted_v > 0.5) & (d_new > 0.1) & (d_new < 2.0) & drop
        d_norm = (d_new.clamp(0.1, 2.0) - 1.05) / 0.95
        out_d[i] = torch.where(v_bool, d_norm, shifted_d)
        out_v[i] = v_bool.to(out_v.dtype)
    return out_d, out_v


@torch.no_grad()
def augment_depth_pair(current, following=None, indices=None, p=0.40):
    d = current['obs']['depth']
    v = current['obs']['depth_valid']
    bsz = d.shape[0]
    dev = d.device
    apply_mask = (torch.rand(bsz, device=dev) < p).tolist()
    dy_vals = torch.randint(-1, 2, (bsz,), device=dev).tolist()
    scale_vals = (0.96 + 0.09 * torch.rand(bsz, device=dev)).tolist()
    bias_vals = (-0.02 + 0.06 * torch.rand(bsz, device=dev)).tolist()
    current['obs']['depth'], current['obs']['depth_valid'] = _apply_depth_aug(
        d, v, apply_mask, dy_vals, scale_vals, bias_vals
    )
    if following is not None and indices is not None:
        idx_list = indices.tolist()
        f_apply = [apply_mask[j] for j in idx_list]
        f_dy = [dy_vals[j] for j in idx_list]
        f_scale = [scale_vals[j] for j in idx_list]
        f_bias = [bias_vals[j] for j in idx_list]
        following['obs']['depth'], following['obs']['depth_valid'] = _apply_depth_aug(
            following['obs']['depth'], following['obs']['depth_valid'],
            f_apply, f_dy, f_scale, f_bias,
        )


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
    p.add_argument('--steps', type=int, default=2600)
    p.add_argument('--peak-lr', type=float, default=3.0e-5)
    p.add_argument('--output', type=Path, default=HERE / 'stairs_v6_weights')
    args = p.parse_args()

    torch.manual_seed(SEED)
    torch.cuda.manual_seed_all(SEED)
    norm_path = args.metadata / 'normalizer.json'
    norm = json.loads(norm_path.read_text())
    base_weights = HERE / 'final_weights'
    checkpoint = base_weights / 'student_final.pt'
    if file_sha256(checkpoint) != BASE_SHA:
        raise ValueError('Unexpected initialization checkpoint')
    sidecar = args.root / 'upper_reference.h5'
    deploy_ref = np.asarray(json.loads((args.root / 'reference_pose.json').read_text())['pose_rad'], np.float32)

    data = collect_episodes(deploy_ref)
    weights = args.output
    weights.mkdir(parents=True, exist_ok=True)
    save_json(weights / 'collection_manifest.json', {
        'camera_pose_sha256': file_sha256(HERE / 'camera.json'),
        'episodes': data,
    })

    train = windows(data, 'train', norm, sidecar, 1.0)
    val_sd = windows([r for r in data if r['source_group'] == 'stairs_dly'], 'val', norm, sidecar, 0.0)
    val_wd = windows([r for r in data if r['source_group'] == 'wood_dly'], 'val', norm, sidecar, 0.0)
    val_fd = windows([r for r in data if r['source_group'] == 'flat_dly'], 'val', norm, sidecar, 0.0)
    val_fc = windows([r for r in data if r['source_group'] == 'flat_clean'], 'val', norm, sidecar, 0.0)

    sd_val_loader = DataLoader(val_sd, batch_size=32, shuffle=False, num_workers=1)
    wd_val_loader = DataLoader(val_wd, batch_size=32, shuffle=False, num_workers=1)
    fd_val_loader = DataLoader(val_fd, batch_size=32, shuffle=False, num_workers=1)
    fc_val_loader = DataLoader(val_fc, batch_size=32, shuffle=False, num_workers=1)

    stairs_dly, wood_dly, narrow, stairs_clean, fd_pools, fc_pools = build_pools(train)
    sampler = iter(balanced_batches(stairs_dly, wood_dly, narrow, stairs_clean, fd_pools, fc_pools, args.steps * 2, SEED))
    fit_loader = iter(DataLoader(train, batch_sampler=sampler, num_workers=2, collate_fn=collate_pairs, pin_memory=True))

    model, diffusion, _ = load_policy(checkpoint, norm_path, 'cuda', base_weights / 'training_manifest.json')
    ema = copy.deepcopy(model).eval()
    before_sd = evaluate_mae(ema, diffusion, sd_val_loader, val_sd, norm)
    before_wd = evaluate_mae(ema, diffusion, wd_val_loader, val_wd, norm)
    before_fd = evaluate_mae(ema, diffusion, fd_val_loader, val_fd, norm)
    before_fc = evaluate_mae(ema, diffusion, fc_val_loader, val_fc, norm)
    print(json.dumps(dict(
        event='preflight',
        train_episodes=len(train.episodes),
        stairs_dly_windows={k: len(v) for k, v in stairs_dly.items()},
        wood_dly_windows={k: len(v) for k, v in wood_dly.items()},
        narrow_windows={k: len(v) for k, v in narrow.items()},
        stairs_clean_windows={k: len(v) for k, v in stairs_clean.items()},
        flat_dly_windows={k: sum(len(x) for x in p.values()) for k, p in zip(('fwd', 'left', 'right'), fd_pools)},
        flat_clean_windows={k: sum(len(x) for x in p.values()) for k, p in zip(('fwd', 'left', 'right'), fc_pools)},
        before_stairs_dly_mae_rad=before_sd,
        before_wood_dly_mae_rad=before_wd,
        before_flat_dly_mae_rad=before_fd,
        before_flat_clean_mae_rad=before_fc,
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
            flw_moved = move_reference_batch(following, 'cuda', move_batch) if (following is not None and slot == 0) else None
            augment_depth_pair(current, flw_moved, indices, p=0.40)
            with torch.autocast(device_type='cuda', dtype=torch.bfloat16):
                loss, _ = losses(model, diffusion, current, training_noise(current, diffusion))
                if flw_moved is not None and slot == 0:
                    extra, _ = adjacent_loss(
                        model, diffusion, current, indices.to('cuda'), flw_moved,
                    )
                    loss = loss + 0.45 * extra
            if not torch.isfinite(loss):
                raise RuntimeError(f'Nonfinite loss at step {step}')
            (loss / 2).backward()
            total += loss.item() / 2
        grad = torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0, error_if_nonfinite=True)
        if step <= 50:
            lr = args.peak_lr * (step / 50.0)
        else:
            progress = (step - 50) / max(1, args.steps - 50)
            lr = args.peak_lr * (0.15 + 0.85 * 0.5 * (1.0 + math.cos(math.pi * progress)))
        for pg in optimizer.param_groups:
            pg['lr'] = lr
        optimizer.step()
        with torch.no_grad():
            for dst_p, src_p in zip(ema.parameters(), model.parameters()):
                dst_p.lerp_(src_p, 0.02)
        if step == 1 or step % 200 == 0 or step == args.steps:
            print(json.dumps(dict(
                event='train', step=step, loss=total, grad_norm=grad.item(),
                lr=lr, elapsed_s=round(time.monotonic() - start, 1),
            )), flush=True)

    after_sd = evaluate_mae(ema, diffusion, sd_val_loader, val_sd, norm)
    after_wd = evaluate_mae(ema, diffusion, wd_val_loader, val_wd, norm)
    after_fd = evaluate_mae(ema, diffusion, fd_val_loader, val_fd, norm)
    after_fc = evaluate_mae(ema, diffusion, fc_val_loader, val_fc, norm)
    manifest = weights / 'training_manifest.json'
    protocol = dict(
        recipe='g1_head_camera_d435fov_stairs_v6_delayed',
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
        narrow_stairs=True,
        wood_delayed=True,
        stairs_delayed=True,
        flat_delayed=True,
        ref_locked=True,
        forward_only=True,
        depth_aug_v6=True,
        adjacent_loss_weight=0.45,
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
        model=ema.state_dict(),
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
        before_stairs_dly_mae_rad=before_sd,
        after_stairs_dly_mae_rad=after_sd,
        before_wood_dly_mae_rad=before_wd,
        after_wood_dly_mae_rad=after_wd,
        before_flat_dly_mae_rad=before_fd,
        after_flat_dly_mae_rad=after_fd,
        before_flat_clean_mae_rad=before_fc,
        after_flat_clean_mae_rad=after_fc,
    )
    save_json(weights / 'completed.json', result)
    print(json.dumps(dict(event='completed', **result)), flush=True)


if __name__ == '__main__':
    main()
