"""Fine-tune 50Hz head-camera student for 1-tick latency, high stairs (L4-L7), low/high speed, and calm flat turns."""
import argparse
import copy
import json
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
SEED = 202611284
BASE_SHA = '5f1b9b1210369452a6ba67d20837444b8edf863d0af0c83edc554ed0a455a633'


def save_json(path, data):
    staging = path.with_suffix('.pending')
    staging.write_text(json.dumps(data, indent=2, allow_nan=False) + '\n')
    staging.replace(path)


def collect_episodes(deploy_ref):
    episodes = []
    camera_sha = file_sha256(HERE / 'camera.json')
    prefixes = ('narrow_stairs_', 'stairs_ref_', 'flat_clean_', 'flat_')
    for summary in sorted(HERE.glob('*/recording_summary.json')):
        dname = summary.parent.name
        if not dname.startswith(prefixes):
            continue
        if dname.startswith('narrow_stairs_'):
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


def build_pools(dataset):
    narrow = {'step1_approach': [], 'climbing': [], 'other': []}
    stair_pools = {'high_lowvx': [], 'high_nomvx': [], 'mid': []}
    fc_fwd, fc_left, fc_right = {}, {}, {}
    lg_fwd, lg_left, lg_right = {}, {}, {}
    offset = 0
    for row, anchors in zip(dataset.episodes, dataset.dataset.anchors):
        grp = row['source_group']
        if grp == 'narrow_stairs':
            with h5py.File(row['path'], 'r') as f:
                q = f['joint_pos'][:]
                z = f['root_pos'][:, 2]
            knees = np.maximum(q[:, 3], q[:, 9])
            lift = np.flatnonzero((knees > 1.25) | ((z - z[0]) > 0.05))
            first_lift = int(lift[0]) if len(lift) else len(z)
            top_thresh = float(z.max()) - 0.04
            for i, tick in enumerate(anchors):
                if first_lift - 45 <= tick <= first_lift + 25:
                    narrow['step1_approach'].append(offset + i)
                elif tick > first_lift + 25 and z[tick] < top_thresh:
                    narrow['climbing'].append(offset + i)
                else:
                    narrow['other'].append(offset + i)
        elif grp in ('stairs_ref', 'stairs_ref_v2'):
            idxs = range(offset, offset + len(anchors))
            if row['terrain_level'] >= 5:
                if row['cmd_vx_mean'] <= 0.35:
                    stair_pools['high_lowvx'].extend(idxs)
                else:
                    stair_pools['high_nomvx'].extend(idxs)
            else:
                stair_pools['mid'].extend(idxs)
        elif grp == 'flat_clean':
            classify_flat(row['path'], anchors, offset, fc_fwd, fc_left, fc_right)
        elif grp == 'flat':
            classify_flat(row['path'], anchors, offset, lg_fwd, lg_left, lg_right)
        offset += len(anchors)
    all_narrow = narrow['step1_approach'] + narrow['climbing'] + narrow['other']
    for k in ('step1_approach', 'climbing', 'other'):
        if not narrow[k]:
            narrow[k] = list(all_narrow)
    all_stairs = stair_pools['high_lowvx'] + stair_pools['high_nomvx'] + stair_pools['mid']
    for k in ('high_lowvx', 'high_nomvx', 'mid'):
        if not stair_pools[k]:
            stair_pools[k] = list(all_stairs)
    return narrow, stair_pools, (fc_fwd, fc_left, fc_right), (lg_fwd, lg_left, lg_right)


def pick_flat_fwd(pool, step_idx, rng):
    cycle = ['first_stand', 'start', 'walk', 'stop', 'stop', 'settled', 'settled']
    for offset in range(len(cycle)):
        key = cycle[(step_idx + offset) % len(cycle)]
        if key in pool and pool[key]:
            return int(rng.choice(pool[key]))
    keys = sorted(pool.keys())
    return int(rng.choice(pool[keys[step_idx % len(keys)]]))


def pick_phase(pool, step_idx, rng):
    keys = sorted(pool.keys())
    return int(rng.choice(pool[keys[step_idx % len(keys)]]))


def balanced_batches(narrow, stair_pools, fc_pools, lg_pools, batch_count, seed):
    rng = np.random.default_rng(seed)
    fc_fwd, fc_left, fc_right = fc_pools
    lg_fwd, lg_left, lg_right = lg_pools

    for b in range(batch_count):
        indices = []
        # 8 stair windows: 3 narrow_stairs + 5 standard stairs (2 high_lowvx + 2 high_nomvx + 1 mid)
        indices.append(int(rng.choice(narrow['step1_approach'])))
        indices.append(int(rng.choice(narrow['climbing'])))
        indices.append(int(rng.choice(narrow['step1_approach'] if (b % 2 == 0) else narrow['other'])))
        for _ in range(2):
            indices.append(int(rng.choice(stair_pools['high_lowvx'])))
        for _ in range(2):
            indices.append(int(rng.choice(stair_pools['high_nomvx'])))
        indices.append(int(rng.choice(stair_pools['mid'])))
        # 8 flat windows: 3 fc_fwd + 1 lg_fwd + 2 left + 2 right (80% clean / 20% legacy)
        for i in range(3):
            indices.append(pick_flat_fwd(fc_fwd, b * 3 + i, rng))
        indices.append(pick_flat_fwd(lg_fwd, b, rng))
        for _ in range(2):
            l_pool = fc_left if (fc_left and rng.random() < 0.80) else lg_left
            r_pool = fc_right if (fc_right and rng.random() < 0.80) else lg_right
            indices.append(pick_phase(l_pool, b + _, rng))
            indices.append(pick_phase(r_pool, b + _, rng))
        rng.shuffle(indices)
        yield [(idx, i < 6) for i, idx in enumerate(indices)]


def augment_state_gpu(batch, state_std):
    st = batch['obs']['state'].clone()
    B = st.shape[0]
    device = st.device
    # 1. 1-tick last_action lag (p=0.50)
    m_lag = torch.rand(B, device=device) < 0.50
    if m_lag.any():
        st[m_lag, 1:, 67:96] = st[m_lag, :-1, 67:96]
    # 2. Physical proprioception jitter (p=0.70)
    m_jit = torch.rand(B, device=device) < 0.70
    if m_jit.any():
        sigma = torch.zeros(114, device=device, dtype=st.dtype)
        sigma[0:29] = 0.015
        sigma[29:58] = 0.12
        sigma[58:61] = 0.025
        sigma[64:67] = 0.08
        sigma = sigma / state_std.to(dtype=st.dtype).clamp_min(1e-4)
        st[m_jit] = st[m_jit] + torch.randn_like(st[m_jit]) * sigma
    # 3. Older joint-history noise (p=0.25) to weaken proprioception shortcutting and sharpen depth cue
    m_hist = torch.rand(B, device=device) < 0.25
    if m_hist.any():
        st[m_hist, :5, :58] = st[m_hist, :5, :58] + torch.randn_like(st[m_hist, :5, :58]) * 0.03
    batch['obs']['state'] = st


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
    p.add_argument('--steps', type=int, default=2500)
    p.add_argument('--peak-lr', type=float, default=3.0e-5)
    p.add_argument('--output', type=Path, default=HERE / 'delay_robust_weights')
    args = p.parse_args()

    torch.manual_seed(SEED)
    torch.cuda.manual_seed_all(SEED)
    norm_path = args.metadata / 'normalizer.json'
    norm = json.loads(norm_path.read_text())
    state_std = torch.as_tensor(norm['fields']['state']['std'][:114], dtype=torch.float32, device='cuda')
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
    val_ns = windows([r for r in data if r['source_group'] == 'narrow_stairs'], 'val', norm, sidecar, 0.0)
    val_sr = windows([r for r in data if r['source_group'] == 'stairs_ref'], 'val', norm, sidecar, 0.0)
    val_sv2 = windows([r for r in data if r['source_group'] == 'stairs_ref_v2'], 'val', norm, sidecar, 0.0)
    val_fc = windows([r for r in data if r['source_group'] == 'flat_clean'], 'val', norm, sidecar, 0.0)

    ns_val_loader = DataLoader(val_ns, batch_size=32, shuffle=False, num_workers=1)
    sr_val_loader = DataLoader(val_sr, batch_size=32, shuffle=False, num_workers=1)
    sv2_val_loader = DataLoader(val_sv2, batch_size=32, shuffle=False, num_workers=1)
    fc_val_loader = DataLoader(val_fc, batch_size=32, shuffle=False, num_workers=1)

    narrow, stair_pools, fc_pools, lg_pools = build_pools(train)
    sampler = iter(balanced_batches(narrow, stair_pools, fc_pools, lg_pools, args.steps * 2, SEED))
    fit_loader = iter(DataLoader(train, batch_sampler=sampler, num_workers=2, collate_fn=collate_pairs, pin_memory=True))

    model, diffusion, _ = load_policy(checkpoint, norm_path, 'cuda', base_weights / 'training_manifest.json')
    ema = copy.deepcopy(model).eval()
    before_ns = evaluate_mae(ema, diffusion, ns_val_loader, val_ns, norm)
    before_sr = evaluate_mae(ema, diffusion, sr_val_loader, val_sr, norm)
    before_sv2 = evaluate_mae(ema, diffusion, sv2_val_loader, val_sv2, norm)
    before_fc = evaluate_mae(ema, diffusion, fc_val_loader, val_fc, norm)
    print(json.dumps(dict(
        event='preflight',
        train_episodes=len(train.episodes),
        narrow_windows={k: len(v) for k, v in narrow.items()},
        stair_pool_windows={k: len(v) for k, v in stair_pools.items()},
        flat_clean_windows={k: sum(len(x) for x in p.values()) for k, p in zip(('fwd', 'left', 'right'), fc_pools)},
        before_narrow_mae_rad=before_ns,
        before_stairs_ref_mae_rad=before_sr,
        before_stairs_v2_mae_rad=before_sv2,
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
            augment_state_gpu(current, state_std)
            with torch.autocast(device_type='cuda', dtype=torch.bfloat16):
                loss, _ = losses(model, diffusion, current, training_noise(current, diffusion))
                if following is not None and slot == 0:
                    extra, _ = adjacent_loss(
                        model, diffusion, current, indices.to('cuda'),
                        move_reference_batch(following, 'cuda', move_batch),
                    )
                    loss = loss + 0.20 * extra
            if not torch.isfinite(loss):
                raise RuntimeError(f'Nonfinite loss at step {step}')
            (loss / 2).backward()
            total += loss.item() / 2
        grad = torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0, error_if_nonfinite=True)
        lr = args.peak_lr * min(1.0, step / 50.0) * (0.25 + 0.75 * (1.0 - step / args.steps))
        for pg in optimizer.param_groups:
            pg['lr'] = lr
        optimizer.step()
        with torch.no_grad():
            for dst_p, src_p in zip(ema.parameters(), model.parameters()):
                dst_p.lerp_(src_p, 0.02)
        if step == 1 or step % 250 == 0 or step == args.steps:
            print(json.dumps(dict(
                event='train', step=step, loss=total, grad_norm=grad.item(),
                lr=lr, elapsed_s=round(time.monotonic() - start, 1),
            )), flush=True)

    after_ns = evaluate_mae(ema, diffusion, ns_val_loader, val_ns, norm)
    after_sr = evaluate_mae(ema, diffusion, sr_val_loader, val_sr, norm)
    after_sv2 = evaluate_mae(ema, diffusion, sv2_val_loader, val_sv2, norm)
    after_fc = evaluate_mae(ema, diffusion, fc_val_loader, val_fc, norm)
    manifest = weights / 'training_manifest.json'
    protocol = dict(
        recipe='g1_head_camera_d435fov_delay_robust_v3',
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
        ref_locked=True,
        forward_only=True,
        delay_augmentation=True,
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
        before_narrow_mae_rad=before_ns,
        after_narrow_mae_rad=after_ns,
        before_stairs_ref_mae_rad=before_sr,
        after_stairs_ref_mae_rad=after_sr,
        before_stairs_v2_mae_rad=before_sv2,
        after_stairs_v2_mae_rad=after_sv2,
        before_flat_clean_mae_rad=before_fc,
        after_flat_clean_mae_rad=after_fc,
    )
    save_json(weights / 'completed.json', result)
    print(json.dumps(dict(event='export', **result)), flush=True)


if __name__ == '__main__':
    main()
