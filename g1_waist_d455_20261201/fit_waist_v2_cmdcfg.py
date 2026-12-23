"""Round-1 DAgger fine-tuning from the waist D455 v1 EMA."""
import copy
import json
from pathlib import Path
import shutil
import time
from collections import Counter, defaultdict

import h5py

from waist_training_common import (
    HERE, CAMERA_POSE_SHA, D455CleanAugmentation, enforce_d455, flat_profile_phases, stair_phases, windows,
    collect_waist_episodes, training_windows,
)
import numpy as np
import torch
from torch.utils.data import DataLoader

from checkpoint_io import file_sha256
from cmdcfg_v3 import TwoPassCmdCFGv3, load_cmdcfg_v3_policy
from fit_head_stairs_v8d_cmdcfg import lr_factor
from g1_noise import TRAINING_NOISE_RECIPE, training_noise
from policy import ACTION_DIM, CONTINUOUS_DIM, HORIZON, POLICY_FORMAT, losses
from reference_training import adjacent_loss, collate_pairs, move_reference_batch
from train import move_batch

ROOT = Path('/var/tmp/g1_reference_continuity_20261121')
NORM = Path('/var/tmp/g1_hardware_dp_20261123/normalizer.json')
BASE = HERE / 'waist_v1_cmdcfg_weights/student_final.pt'
BASE_SHA = 'ab20d6ee3d893161a5a65b5c82a9355cb259f3a72ba2ea3b419fc3c47ae3a43a'
OUTPUT = HERE / 'waist_v2_cmdcfg_weights'
SEED = 20261202
STEPS, WARMUP = 3000, 150
PEAK_LR, PEAK_DEPTH_LR, PEAK_NULL_LR = 4.5e-5, 9.0e-5, 9.0e-5
FINAL_LR_FACTOR, P_UNCOND = .15, .15
DAGGER_SUMMARY = HERE / 'waist_dagger_collection_summary.json'
EVAL_SEED = 20261204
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


def sampling_pools(train):
    pools = defaultdict(list)
    pairable = np.zeros(len(train), dtype=bool)
    begin = 0
    for row, anchors, end in zip(train.episodes, train.dataset.anchors, train.ends):
        with h5py.File(row['path'], 'r') as episode:
            command = episode['command'][:, :3]
            pairable[begin:end - 1] = ((np.diff(anchors) == 1)
                                       & np.all(command[anchors[:-1]] == command[anchors[1:]], axis=1))
            if row['terrain'] == 'stairs_up':
                dagger = row['source_group'] == 'waist_dagger'
                delay = row['action_delay_ms']
                if delay not in (15, 20, 25):
                    raise ValueError(f'Unexpected stairs delay: {row}')
                group = 'dagger' if dagger else 'stairs25' if delay == 25 else 'stairs15_20'
                if dagger:
                    handoff = episode['dagger_handoff_valid'][:].astype(bool)
                    pools['dagger', 'handoff'].extend((begin + np.flatnonzero(handoff[anchors])).tolist())
                for index, phase in enumerate(stair_phases(episode, anchors), begin):
                    pools[group, 'all'].append(index)
                    if phase != 'other':
                        pools[group, phase].append(index)
            else:
                for index, (profile, phase) in enumerate(flat_profile_phases(command, anchors), begin):
                    if phase is not None:
                        pools[profile, phase].append(index)
        begin = end
    return {tag: np.asarray(indices, dtype=np.int64) for tag, indices in pools.items()}, pairable


def slot_tags(slot):
    active = ('onset', 'start', 'walk')
    stand = ('first_stand', 'stop', 'settled')
    return [
        ('dagger', 'handoff'), ('dagger', 'handoff'),
        ('dagger', 'step1_approach'), ('dagger', 'climbing'),
        *((group, phase) for group in ('stairs25', 'stairs15_20')
          for phase in ('step1_approach', 'climbing', 'all')),
        ('forward', ('start', 'walk')[slot % 2]), ('forward', 'onset'),
        ('forward', stand[(slot // 2) % len(stand)]),
        (('inplace_left', 'inplace_right')[slot % 2], (active + stand)[(slot // 2) % 6]),
        ('walk_turn_left', active[slot % 3]), ('walk_turn_right', active[(slot + 1) % 3]),
    ]


def training_batches(pools, pairable, count, draws):
    rng = np.random.default_rng(SEED)
    eligible = {tag: indices[pairable[indices]] for tag, indices in pools.items()}
    for slot in range(count):
        tags = slot_tags(slot)
        order = rng.permutation(len(tags))
        paired = set([i for i in order if len(eligible[tags[i]])][:8])
        if len(paired) != 8:
            raise ValueError(f'Fewer than eight feasible adjacent pairs in slot {slot}')
        draws.update(tags)
        yield [(int(rng.choice(eligible[tags[i]] if i in paired else pools[tags[i]])), i in paired)
               for i in order]


@torch.no_grad()
def evaluate(model, diffusion, validation, stage):
    sampler = TwoPassCmdCFGv3(model, diffusion, 'off', 1.).to('cuda').eval()
    metrics = {}
    for group, dataset in validation.items():
        generator = torch.Generator(device='cuda').manual_seed(EVAL_SEED)
        error, count = 0., 0
        for raw in DataLoader(dataset, batch_size=16, num_workers=2, pin_memory=True):
            batch = move_reference_batch(raw, 'cuda', move_batch)
            obs = batch['obs']
            enforce_d455(obs)
            size = len(batch['action'])
            noise = [torch.randn((size, HORIZON, width), generator=generator, device='cuda')
                     for width in (ACTION_DIM, CONTINUOUS_DIM)]
            prediction, _ = sampler.denoise(obs, *noise)
            estimate = dataset.decode_action(prediction[:, :4])
            target = dataset.decode_action(batch['action'][:, :4])
            error += (estimate - target).abs().mean((1, 2)).sum(dtype=torch.float64).item()
            count += size
        if count != len(dataset) or not count or not np.isfinite(error):
            raise ValueError(f'Invalid held-out MAE for {group}')
        metrics[group] = dict(windows=count, mae_rad=error / count)
    count = sum(row['windows'] for row in metrics.values())
    metrics['all'] = dict(windows=count,
                          mae_rad=sum(row['windows'] * row['mae_rad'] for row in metrics.values()) / count)
    log(event='validation', stage=stage, metrics=metrics, free_bytes=disk_check())
    return metrics


def main():
    disk_check()
    if (OUTPUT / 'student_final.pt').exists():
        raise FileExistsError(OUTPUT)
    if file_sha256(BASE) != BASE_SHA:
        raise ValueError('Waist v1 warm-start SHA-256 mismatch')
    if not json.loads(DAGGER_SUMMARY.read_text())['passed']:
        raise ValueError('Round-1 collection did not pass qualification')
    torch.manual_seed(SEED)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.use_deterministic_algorithms(True)
    pose_path = ROOT / 'reference_pose.json'
    pose = np.asarray(json.loads(pose_path.read_text())['pose_rad'], np.float32)
    norm = json.loads(NORM.read_text())
    rows, excluded = collect_waist_episodes(pose, include_dagger=True)
    train, anchors = training_windows(rows, norm, ROOT / 'upper_reference.h5')
    validation = {group: windows([row for row in rows if row['source_group'] == group],
                                 'val', norm, ROOT / 'upper_reference.h5')
                  for group in sorted({row['source_group'] for row in rows if row['split'] == 'val'})}
    pools, can_pair = sampling_pools(train)
    for slot in range(12):
        tags = slot_tags(slot)
        missing = set(tags) - pools.keys()
        if missing:
            raise ValueError(f'Missing required Round-1 sampling strata: {missing}')
    draws = Counter()
    batches = training_batches(pools, can_pair, STEPS * ACCUMULATION, draws)
    loader = iter(DataLoader(train, batch_sampler=batches, collate_fn=collate_pairs,
                             num_workers=2, pin_memory=True, prefetch_factor=2))
    ema, diffusion, _ = load_cmdcfg_v3_policy(BASE, NORM, 'cuda', BASE.parent / 'training_manifest.json')
    model = copy.deepcopy(ema).train().requires_grad_(True)
    depth = list(model.depth.parameters())
    null = list(model.proprio_null.parameters())
    backbone = [p for name, p in model.named_parameters() if not name.startswith(('depth.', 'proprio_null.'))]
    optimizer = torch.optim.AdamW([{'params': group} for group in (backbone, depth, null)],
                                  weight_decay=1e-4)
    augment = D455CleanAugmentation(SEED + 1)
    counts = Counter(f"{r['split']}/{r['source_group']}" for r in rows)
    log(event='preflight', episodes=counts, excluded=excluded, windows=len(train), causal_anchors=anchors,
        strata={'/'.join(tag): len(pool) for tag, pool in pools.items()}, free_bytes=disk_check())
    OUTPUT.mkdir(exist_ok=True)
    save_json(OUTPUT / 'collection_manifest.json', dict(episodes=rows, excluded=excluded))
    before = evaluate(ema, diffusion, validation, 'before')
    started = time.monotonic()
    trace = []
    for step in range(1, STEPS + 1):
        factor = lr_factor(step, WARMUP, STEPS, FINAL_LR_FACTOR)
        rates = [peak * factor for peak in (PEAK_LR, PEAK_DEPTH_LR, PEAK_NULL_LR)]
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
            augment(current, next_window, indices, P_UNCOND)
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
        with torch.no_grad():
            torch._foreach_lerp_(list(ema.parameters()), list(model.parameters()), 1. - EMA_RATE)
        trace.append(totals)
        if step == 1 or step % 100 == 0:
            log(event='train', step=step, losses=totals.tolist(),
                recent_mean=np.mean(trace[-100:], axis=0).tolist(),
                elapsed_s=round(time.monotonic() - started, 1), grad=grad.item(), lr=rates,
                free_bytes=disk_check())

    slots = STEPS * ACCUMULATION
    expected = {'dagger': 4, 'stairs25': 3, 'stairs15_20': 3}
    for group, per_slot in expected.items():
        assert sum(n for tag, n in draws.items() if tag[0] == group) == slots * per_slot
    assert draws['dagger', 'handoff'] == slots * 2
    assert sum(draws.values()) == slots * 16
    after = evaluate(ema, diffusion, validation, 'after')
    curve = np.asarray(trace)
    columns = ['total', 'base', 'adjacent_unweighted']
    curve_file = OUTPUT / 'waist_v2_loss_curve.csv'
    np.savetxt(curve_file, np.column_stack((np.arange(1, len(trace) + 1), curve)), delimiter=',',
               header=','.join(['step', *columns]), comments='', fmt=['%d', '%.9g', '%.9g', '%.9g'])
    summary = dict(first=curve[0].tolist(), last=curve[-1].tolist(),
                   first_100=curve[:100].mean(axis=0).tolist(),
                   last_100=curve[-100:].mean(axis=0).tolist())
    manifest = OUTPUT / 'training_manifest.json'
    save_json(manifest, dict(
        recipe='waist_v2_cmdcfg', seed=SEED, steps=len(trace), camera='camera_waist_d455.json',
        camera_pose_sha256=CAMERA_POSE_SHA, d455_fov_mask=True, baseline_m=.095, ref_locked=True,
        base_checkpoint=str(BASE), base_weights_sha256=BASE_SHA, normalizer_sha256=file_sha256(NORM),
        deployment_reference_sha256=file_sha256(pose_path), code_sha256={
            p.name: file_sha256(p) for p in (Path(__file__), HERE / 'waist_training_common.py',
                                            HERE / 'waist_camera.py')},
        collection_sha256=file_sha256(OUTPUT / 'collection_manifest.json'), dataset_counts=counts,
        train_windows=len(train), causal_anchors=anchors, gradient_accumulation=ACCUMULATION,
        dagger_summary_sha256=file_sha256(DAGGER_SUMMARY), include_dagger=True,
        slots=slots, stairs_per_slot=10, flat_per_slot=6, adjacent_pairs_per_slot=8,
        sampler_draws={'/'.join(k): v for k, v in draws.items()}, adjacent_weight=ADJACENT_WEIGHT,
        schedule=dict(warmup=WARMUP, lr_peak=dict(backbone=PEAK_LR, depth=PEAK_DEPTH_LR, proprio_null=PEAK_NULL_LR),
                      lr_final_factor=FINAL_LR_FACTOR, p_uncond=P_UNCOND, ema_decay=EMA_RATE),
        validation=dict(mode='off', seed=EVAL_SEED, action_horizon=4, before=before, after=after),
        depth_augmentation=dict(p_geom=.40, dy_px=[-1, 1], scale=[.98, 1.02], bias_m=[-.01, .01],
                                relative_noise=.005, dropout=.01, p_hole=.15, blobs=[1, 2],
                                fov_area_fraction=[.02, .06], invalid_fill=1., observed=augment.counts),
        training_noise=TRAINING_NOISE_RECIPE, model_config=model.model_config, diffusion=diffusion.config(),
        loss=dict(columns=columns, **summary), loss_curve_sha256=file_sha256(curve_file)))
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

