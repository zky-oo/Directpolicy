"""Warm up the command-free encoder, then fine-tune the v8d policy jointly."""
from collections import Counter
import copy
import json
import math
from pathlib import Path
import sys
import time

import h5py
import numpy as np
import torch
from torch.utils.data import DataLoader, default_collate

from checkpoint_io import file_sha256, load_policy
from cmdcfg_policy import TwoPassCmdCFG, with_command_valid
from cmdcfg_v3 import CommandCFGDenoiserV2
from fit_head_stairs_v6 import augment_depth_pair
from fit_head_stairs_v8_cmdcfg import evaluate, hole_blobs, noise
from fit_head_stairs_v8c_cmdcfg import (
    BASE, BASE_SHA, NORM, ROOT, SLOT_PERIOD, balanced_batches, build_pools, preferred_stair_pools,
    sampling_strata, training_windows,
)
from fit_head_stairs_v7 import (
    ACCUMULATION, ADJACENT_WEIGHT, EMA_RATE, EVAL_SEED, FOV, FOV_PIXELS,
    GIB, GROUPS, HERE, PAIRS_PER_SLOT, SEED, SLOT_SIZE, VAL_SEEDS, WARMUP,
    check_disk, collect_episodes, dataset_counts, enforce_hole_value, save_json, windows,
)
from g1_noise import TRAINING_NOISE_RECIPE, training_noise
from policy import DEPTH_HISTORY, HISTORY, POLICY_FORMAT, PROPRIO_DIM, losses
from probe_standing_v8d import SEEDS as STANDING_SEEDS, breakaway_norms, standing_actions, standing_fixture
from reference_training import adjacent_loss, collate_pairs, move_reference_batch
from train import move_batch

OUTPUT = HERE / 'stairs_v8d_cmdcfg_weights'
PHASE1_STEPS = 300
PHASE2_STEPS = 2100
STEPS = PHASE1_STEPS + PHASE2_STEPS
PHASE1_WARMUP = 20
PHASE1_PEAK_LR = 5.0e-4
PHASE1_FINAL_LR = 1.0e-4
PEAK_LR = 4.5e-5
PEAK_NULL_LR = 1.35e-4
P_UNCOND = 0.10
P_HOLE = 0.20
PROBE_STEPS = {0, 500, 1000, 1500, 2100}


class ObservationAugmentation:
    def __init__(self, seed):
        self.commands = np.random.default_rng(seed)
        self.holes = np.random.default_rng(seed + 1)
        self.counts = Counter()

    @torch.no_grad()
    def __call__(self, current, following, indices, p_uncond):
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
        keep = self.commands.random(batch) >= p_uncond
        valid = torch.from_numpy(keep).to(obs['depth'].device)
        self.counts.update(samples=batch, null_command_samples=int((~keep).sum()))
        for values, hole, command_valid in (
            (obs, holes, valid), (following['obs'], holes[indices], valid[indices]),
        ):
            values['depth_valid'] = values['depth_valid'].masked_fill(hole, 0)
            enforce_hole_value(values)
            values['command_valid'] = command_valid[:, None].expand_as(values['base_velocity_valid'])


def log(**record):
    print(json.dumps(record, allow_nan=False), flush=True)


@torch.inference_mode()
def check_conditioned_parity(base, model, diffusion, val):
    device = model.position.device
    rng = torch.Generator(device=device).manual_seed(72120)

    def rand(*shape):
        return torch.randn(shape, generator=rng, device=device)

    random = dict(
        state=rand(8, HISTORY, PROPRIO_DIM), base_velocity_valid=rand(8, HISTORY) > 0,
        command=rand(8, HISTORY, 3), upper_reference=rand(8, HISTORY, 15),
        depth=rand(8, DEPTH_HISTORY, 1, 54, 96),
        depth_valid=(rand(8, DEPTH_HISTORY, 1, 54, 96) > 0).float(),
        depth_age=rand(8, DEPTH_HISTORY).abs(),
    )
    comparisons = {'random': random}
    for split, data in val.items():
        batch = default_collate([data[i] for i in np.linspace(0, len(data) - 1, 16, dtype=int)])
        comparisons[split] = move_reference_batch(batch, device, move_batch)['obs']
    results = {}
    for label, obs in comparisons.items():
        enforce_hole_value(obs)
        za, zs = noise(len(obs['state']), device, rng)
        max_error = np.zeros(3)
        for tick in (99, 49):
            t = torch.full_like(za[..., 0], tick, dtype=torch.long)
            expected = base(obs, za, zs, t, t)
            actual = model(with_command_valid(obs, True), za, zs, t, t)
            max_error = np.maximum(max_error, [(a - b).abs().max().item() for a, b in zip(actual, expected)])
        if not (max_error < 1e-5).all():
            raise AssertionError(f'v6 conditioned mismatch for {label}: {max_error}')
        results[label] = dict(zip(('action', 'state', 'contact'), max_error.tolist()))

    null = with_command_valid(random, False)
    perturbation = rand(*random['command'].shape) * 17.
    changed = dict(null, command=random['command'] + perturbation)
    torch.testing.assert_close(model.encode_history(null), model.encode_history(changed), atol=0, rtol=0)
    sampler = TwoPassCmdCFG(model, diffusion).to(device).eval()
    za, zs = noise(len(null['state']), device, rng)
    expected, actual = sampler.denoise(null, za, zs), sampler.denoise(changed, za, zs)
    null_error = max((a - b).abs().max().item() for a, b in zip(actual, expected))
    if null_error != 0.:
        raise AssertionError(f'Null DDIM output changed under command perturbation: {null_error}')
    return dict(max_abs=results, null_command_max_abs=null_error, atol=1e-5)


def lr_factor(step, warmup, steps, final_factor):
    if step <= warmup:
        return step / warmup
    progress = (step - warmup) / (steps - warmup)
    return final_factor + (1. - final_factor) * .5 * (1. + math.cos(math.pi * progress))


def record_breakaway(curve, model, diffusion, fixture, norm, phase, phase_step):
    norms = breakaway_norms(standing_actions(model, diffusion, fixture, norm['fields']))
    row = dict(phase=phase, phase_step=phase_step, breakaway_l2_rad=norms)
    curve.append(row)
    log(event='standing_breakaway', **row)
    return norms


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
    if excluded['reverse'] or any(
        row['cmd_vx_min'] < 0 or row['terrain'] not in ('flat', 'stairs_up')
        or row['source_group'] not in GROUPS for row in rows
    ):
        raise ValueError('Found an episode outside the requested forward-only dataset')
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
    if sum(anchors_added.values()) != 2048:
        raise ValueError(f'Expected 2048 causal onset anchors, got {anchors_added}')
    if len(train.episodes) != 165 or len(train) != 82847:
        raise ValueError('Training data count differs from v8c')
    assert (SEED, ACCUMULATION, ADJACENT_WEIGHT, EMA_RATE, WARMUP) == (202611289, 2, .45, .02, 50)
    historical = json.loads((HERE / 'stairs_v8c_cmdcfg_weights/collection_manifest.json').read_text())
    if rows != historical['episodes']:
        raise ValueError('Qualified episodes differ from the v8c dataset')
    OUTPUT.mkdir(exist_ok=True)
    collection = OUTPUT / 'collection_manifest.json'
    save_json(collection, dict(camera_pose_sha256=camera, episodes=rows, excluded=excluded))
    log(event='preflight', dataset_counts=counts, excluded=excluded, pairable_windows=int(can_pair.sum()),
        train_windows=len(train), causal_anchors_added=dict(anchors_added), slot_period=SLOT_PERIOD,
        strata=strata, base_sha256=BASE_SHA, torch_version=torch.__version__, free_bytes=check_disk(HERE))

    base, diffusion, _ = load_policy(BASE, NORM, 'cuda', BASE.parent / 'training_manifest.json')
    model = CommandCFGDenoiserV2.from_v6(base).eval()
    for layer in model.modules():
        if isinstance(layer, torch.nn.modules.batchnorm._BatchNorm):
            raise ValueError('Phase 1 requires frozen normalization statistics')
        if isinstance(layer, torch.nn.modules.dropout._DropoutNd) and layer.p != 0.:
            raise ValueError('Phase 1 requires zero dropout in the frozen backbone')
    ema = copy.deepcopy(model).eval().requires_grad_(False)
    initialization = check_conditioned_parity(base, ema, diffusion, val)
    log(event='initialization_parity', **initialization)
    fixture = standing_fixture(norm)
    reference_norms = breakaway_norms(standing_actions(base, diffusion, fixture, norm['fields']))
    if round(reference_norms['0.35'], 3) != .157:
        raise ValueError(f'Unexpected v6 standing baseline: {reference_norms}')
    breakaway_curve = []
    record_breakaway(breakaway_curve, ema, diffusion, fixture, norm, 1, 0)
    before = {split: evaluate(ema, diffusion, data, norm, split, 'before') for split, data in val.items()}
    base.cpu()

    draws = Counter()
    slot_count = STEPS * ACCUMULATION
    sampler = balanced_batches(pools, can_pair, slot_count, draws)
    loader = iter(DataLoader(train, batch_sampler=sampler, num_workers=2, collate_fn=collate_pairs,
                             pin_memory=True, prefetch_factor=2))
    augment = ObservationAugmentation(SEED + 1)
    model.train().requires_grad_(False)
    model.proprio_null.requires_grad_(True)
    null_parameters = list(model.proprio_null.parameters())
    backbone_parameters = [param for name, param in model.named_parameters() if not name.startswith('proprio_null.')]
    optimizer = torch.optim.AdamW(null_parameters, lr=PHASE1_PEAK_LR, weight_decay=1e-4)
    started = time.monotonic()
    trace = []
    for step in range(1, STEPS + 1):
        phase = 1 if step <= PHASE1_STEPS else 2
        phase_step = step if phase == 1 else step - PHASE1_STEPS
        if phase == 1:
            factor = lr_factor(phase_step, PHASE1_WARMUP, PHASE1_STEPS, PHASE1_FINAL_LR / PHASE1_PEAK_LR)
            p_uncond = 1.
            rates = (PHASE1_PEAK_LR * factor,)
        else:
            factor = lr_factor(phase_step, WARMUP, PHASE2_STEPS, .15)
            p_uncond = P_UNCOND
            rates = (PEAK_LR * factor, PEAK_NULL_LR * factor)
        for group, rate in zip(optimizer.param_groups, rates):
            group['lr'] = rate
        optimizer.zero_grad(set_to_none=True)
        totals = np.zeros(3)
        for _ in range(ACCUMULATION):
            raw, indices, following = next(loader)
            if indices is None or len(indices) != PAIRS_PER_SLOT:
                raise RuntimeError(f'Invalid adjacent pair count at step {step}')
            current = move_reference_batch(raw, 'cuda', move_batch)
            next_window = move_reference_batch(following, 'cuda', move_batch)
            indices = indices.to('cuda', non_blocking=True)
            augment(current, next_window, indices, p_uncond)
            with torch.autocast(device_type='cuda', dtype=torch.bfloat16):
                base_loss, _ = losses(model, diffusion, current, training_noise(current, diffusion))
                adjacent, _ = adjacent_loss(model, diffusion, current, indices, next_window)
                loss = base_loss + ADJACENT_WEIGHT * adjacent
            if not torch.isfinite(loss):
                raise RuntimeError(f'Nonfinite loss at step {step}')
            (loss / ACCUMULATION).backward()
            totals += np.array([loss.item(), base_loss.item(), adjacent.item()]) / ACCUMULATION
        grad = torch.nn.utils.clip_grad_norm_(model.parameters(), 1., error_if_nonfinite=True)
        optimizer.step()
        if phase == 2:
            with torch.no_grad():
                for dst, src in zip(ema.parameters(), model.parameters()):
                    dst.lerp_(src, EMA_RATE)
        trace.append(totals)
        if phase_step == 1 or step % 200 == 0 or step in (PHASE1_STEPS, STEPS):
            check_disk(HERE)
            log(event='train', phase=phase, step=step, phase_step=phase_step, loss=float(totals[0]),
                grad_norm=grad.item(), backbone_lr=0. if phase == 1 else rates[0], null_lr=rates[-1],
                mean_last_200=np.mean(trace[-200:], axis=0).tolist(),
                elapsed_s=round(time.monotonic() - started, 1))
        if step == PHASE1_STEPS:
            ema.load_state_dict(model.state_dict(), strict=True)
            base.cuda()
            frozen = {name: value for name, value in ema.state_dict().items() if not name.startswith('proprio_null.')}
            for name, initial in base.state_dict().items():
                if not torch.equal(initial, frozen[name]):
                    raise AssertionError(f'Frozen parameter or buffer changed in Phase 1: {name}')
            phase1_parity = check_conditioned_parity(base, ema, diffusion, val)
            log(event='phase1_parity', frozen_backbone_exact=True, **phase1_parity)
            del base, frozen, initial
            warmup_norms = record_breakaway(breakaway_curve, ema, diffusion, fixture, norm, 1, PHASE1_STEPS)
            if any(abs(warmup_norms[speed] - reference_norms[speed]) >= 1e-5 for speed in reference_norms):
                raise AssertionError(f'Phase 1 standing mismatch: {warmup_norms} vs {reference_norms}')
            validation_phase1 = {
                split: evaluate(ema, diffusion, data, norm, split, 'phase1') for split, data in val.items()
            }
            record_breakaway(breakaway_curve, ema, diffusion, fixture, norm, 2, 0)
            model.requires_grad_(True)
            optimizer = torch.optim.AdamW(
                [{'params': backbone_parameters, 'lr': PEAK_LR},
                 {'params': null_parameters, 'lr': PEAK_NULL_LR}],
                weight_decay=1e-4,
            )
        if phase == 2 and phase_step in PROBE_STEPS:
            record_breakaway(breakaway_curve, ema, diffusion, fixture, norm, 2, phase_step)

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
               HERE / 'cmdcfg_v2.py', HERE / 'cmdcfg_v3.py', HERE / 'run_stage6a_v8d_cmdcfg.sh',
               HERE / 'fit_head_stairs_v8c_cmdcfg.py', HERE / 'probe_standing_v8d.py',
               HERE / 'eval_stairs_v8c_cmdcfg.py',
               ROOT / 'src/policy.py', ROOT / 'src/checkpoint_io.py', ROOT / 'train/reference_training.py']
    protocol = dict(
        recipe='stairs_v8d_cmdcfg', controller='fresh_ddim2_overlap_50hz',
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
        validation_before=before, validation_phase1=validation_phase1, validation_after=after,
        phase1_conditioned_parity=phase1_parity, phase1_frozen_backbone_exact=True,
        standing_probe=dict(source=fixture[1], seeds=list(STANDING_SEEDS), leg_action_indices=list(range(12)),
                            plan_index=0, v6_breakaway_l2_rad=reference_norms, curve=breakaway_curve),
        samples_per_slot=SLOT_SIZE, stairs_per_slot=8, flat_per_slot=8, slots=slot_count,
        gradient_accumulation=ACCUMULATION, pairs_per_slot=PAIRS_PER_SLOT,
        sampled_windows=slot_count * SLOT_SIZE, sampled_adjacent_pairs=slot_count * PAIRS_PER_SLOT,
        sampler_strata=strata, sampler_slot_period=SLOT_PERIOD, causal_anchors_added=dict(anchors_added),
        adjacent_loss_weight=ADJACENT_WEIGHT, weight_decay=1e-4, grad_clip=1.,
        phase1=dict(steps=PHASE1_STEPS, warmup_steps=PHASE1_WARMUP, p_uncond_cmd=1.,
                    peak_null_learning_rate=PHASE1_PEAK_LR, final_null_learning_rate=PHASE1_FINAL_LR,
                    trainable='proprio_null', ema_sync_at_end=True),
        phase2=dict(steps=PHASE2_STEPS, warmup_steps=WARMUP, p_uncond_cmd=P_UNCOND,
                    peak_backbone_learning_rate=PEAK_LR, peak_null_learning_rate=PEAK_NULL_LR,
                    final_lr_factor=.15, ema_update_rate=EMA_RATE),
        velocity_valid_dropout=1., training_noise=TRAINING_NOISE_RECIPE,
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
                  manifest_sha256=file_sha256(manifest), optimizer_steps=STEPS, phase1_steps=PHASE1_STEPS, phase2_steps=PHASE2_STEPS,
                  disk_available_bytes=check_disk(OUTPUT))
    save_json(OUTPUT / 'completed.json', result)
    log(event='completed', **result)


if __name__ == '__main__':
    main()
