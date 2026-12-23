"""Round-2 Iterative DAgger + wide-range 5-35% hole & bias augmentation -> stairs_v9b_cmdcfg."""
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
from torch.utils.data import DataLoader

from checkpoint_io import file_sha256, load_policy
from cmdcfg_v3 import load_cmdcfg_v3_policy
import fit_head_stairs_v7 as v7
from fit_head_stairs_v6 import augment_depth_pair
from fit_head_stairs_v8_cmdcfg import evaluate, hole_blobs
from fit_head_stairs_v8c_cmdcfg import (
    BASE, BASE_SHA, NORM, ROOT, SLOT_PERIOD,
    build_pools, preferred_stair_pools, training_windows,
)
from fit_head_stairs_v8d_cmdcfg import log, lr_factor, record_breakaway
from g1_noise import TRAINING_NOISE_RECIPE, training_noise
from policy import POLICY_FORMAT, losses
from probe_standing_v8d import SEEDS as STANDING_SEEDS, breakaway_norms, standing_actions, standing_fixture
from reference_training import adjacent_loss, collate_pairs, move_reference_batch
from train import move_batch

HERE = Path(__file__).resolve().parent
BASE_V9 = HERE / 'stairs_v9_cmdcfg_weights' / 'student_final.pt'
BASE_V9_MANIFEST = HERE / 'stairs_v9_cmdcfg_weights' / 'training_manifest.json'
BASE_V9_SHA = json.loads((HERE / 'stairs_v9_cmdcfg_weights' / 'completed.json').read_text())['checkpoint_sha256']
OUTPUT = HERE / 'stairs_v9b_cmdcfg_weights'

STEPS = 2400
WARMUP = 150
PEAK_LR = 3.5e-5
PEAK_NULL_LR = 7.0e-5
FINAL_LR_FACTOR = 0.15
P_UNCOND = 0.15
P_HOLE = 0.35
P_BIAS = 0.25
PROBE_STEPS = {0, 800, 1600, 2400}
SEED = 202611300

ACCUMULATION = v7.ACCUMULATION
ADJACENT_WEIGHT = v7.ADJACENT_WEIGHT
EMA_RATE = v7.EMA_RATE
EVAL_SEED = v7.EVAL_SEED
FOV = v7.FOV
FOV_PIXELS = v7.FOV_PIXELS
GIB = v7.GIB
PAIRS_PER_SLOT = v7.PAIRS_PER_SLOT
SLOT_SIZE = v7.SLOT_SIZE
VAL_SEEDS = v7.VAL_SEEDS


class ObservationAugmentationV9b:
    def __init__(self, seed):
        self.commands = np.random.default_rng(seed)
        self.holes = np.random.default_rng(seed + 1)
        self.biases = np.random.default_rng(seed + 2)
        self.counts = Counter()

    @torch.no_grad()
    def __call__(self, current, following, indices, p_uncond):
        augment_depth_pair(current, following, indices, p=.40)
        obs = current['obs']
        batch = len(obs['depth'])

        bias_arr = np.zeros(batch, dtype=np.float32)
        for i in np.flatnonzero(self.biases.random(batch) < P_BIAS):
            delta_m = float(self.biases.uniform(0.03, 0.12))
            bias_arr[i] = delta_m / 0.95
            self.counts.update(bias_samples=1)
        bias_t = torch.from_numpy(bias_arr).to(device=obs['depth'].device, dtype=obs['depth'].dtype)

        geometry = np.zeros((batch, 54, 96), dtype=bool)
        for i in np.flatnonzero(self.holes.random(batch) < P_HOLE):
            wide = bool(self.holes.random() < 0.50)
            if wide:
                count = int(self.holes.integers(2, 5))
                pixels = int(self.holes.integers(math.ceil(.15 * FOV_PIXELS), math.floor(.35 * FOV_PIXELS) + 1))
                self.counts.update(wide_hole_samples=1)
            else:
                count = int(self.holes.integers(1, 4))
                pixels = int(self.holes.integers(math.ceil(.05 * FOV_PIXELS), math.floor(.15 * FOV_PIXELS) + 1))
                self.counts.update(mild_hole_samples=1)
            geometry[i][FOV] = hole_blobs(self.holes, count, pixels)
            self.counts.update(hole_samples=1, hole_fov_pixels=pixels)

        holes = torch.from_numpy(geometry).to(obs['depth'].device)[:, None, None]
        keep = self.commands.random(batch) >= p_uncond
        valid = torch.from_numpy(keep).to(obs['depth'].device)
        self.counts.update(samples=batch, null_command_samples=int((~keep).sum()))
        for values, hole, command_valid, bias in (
            (obs, holes, valid, bias_t),
            (following['obs'], holes[indices], valid[indices], bias_t[indices]),
        ):
            if (bias != 0).any():
                shifted = torch.clamp(values['depth'] + bias[:, None, None, None, None], -1.0, 1.0)
                values['depth'] = torch.where(values['depth_valid'] > 0.5, shifted, values['depth'])
            values['depth_valid'] = values['depth_valid'].masked_fill(hole, 0)
            v7.enforce_hole_value(values)
            values['command_valid'] = command_valid[:, None].expand_as(values['base_velocity_valid'])


def build_v9b_pools(train):
    stair, flat, can_pair = build_pools(train)
    preferred_stair_pools(train, stair)
    handoff_r1 = []
    handoff_r2 = []
    begin = 0
    for row, anchors in zip(train.episodes, train.dataset.anchors):
        grp = row['source_group']
        if grp in ('stairs_dagger', 'stairs_dagger_r2'):
            with h5py.File(row['path'], 'r') as ep:
                ho = ep['dagger_handoff_valid'][:]
            mask = ho[anchors] > 0
            target_list = handoff_r1 if grp == 'stairs_dagger' else handoff_r2
            for i in np.flatnonzero(mask):
                target_list.append(begin + int(i))
        begin += len(anchors)
    if not handoff_r1 or not handoff_r2:
        raise RuntimeError(f'Missing handoff anchors: r1={len(handoff_r1)}, r2={len(handoff_r2)}')
    stair['stairs_dagger', 'handoff', 'all'] = np.asarray(handoff_r1, dtype=np.int64)
    stair['stairs_dagger_r2', 'handoff', 'all'] = np.asarray(handoff_r2, dtype=np.int64)
    for grp in ('stairs_dagger', 'stairs_dagger_r2'):
        for phase in ('step1_approach', 'climbing'):
            key = (grp, 'high', phase)
            if key not in stair or not len(stair[key]):
                stair[key] = stair[grp, 'all', 'all']
    return stair, flat, can_pair


def v9b_slot_tags(slot):
    forward = ('flat_turn_dly', 'flat_dly', 'flat_clean')[slot % 3]
    onset_forward = 'flat_turn_dly' if slot % 2 == 0 else 'flat_dly'
    turn_phases = ('onset', 'start', 'walk')
    inplace_phases = (
        'onset', 'start', 'walk', 'first_stand',
        'onset', 'start', 'walk', 'stop',
        'onset', 'start', 'walk', 'settled',
    )
    return (
        ('stairs_dagger_r2', 'handoff', 'all'),
        ('stairs_dagger_r2', 'all', 'all'),
        ('stairs_dagger', 'handoff', 'all'),
        ('stairs_dagger_r2', 'high', ('step1_approach', 'climbing')[slot % 2]),
        ('stairs_dly25', 'high_vx_ge_0.35', 'step1_approach'),
        ('stairs_dly25', 'high_vx_ge_0.35', 'climbing'),
        ('stairs_dly25', 'all', 'all'),
        ('stairs_dly', 'high', 'step1_approach'),
        ('stairs_dly', 'high', 'climbing'),
        ('stairs_dly', 'all', 'all'),
        (forward, 'forward', ('start', 'walk')[(slot // 3) % 2]),
        (onset_forward, 'forward', 'onset'),
        (forward, 'forward', ('first_stand', 'stop', 'settled')[(slot // 3) % 3]),
        ('flat_turn_dly', 'inplace_left' if slot % 2 == 0 else 'inplace_right', inplace_phases[(slot // 2) % 12]),
        ('flat_turn_dly', 'walk_turn_left', turn_phases[slot % 3]),
        ('flat_turn_dly', 'walk_turn_right', turn_phases[(slot + 1) % 3]),
    )


def v9b_sampling_strata(pools, can_pair):
    counts = {}
    for slot in range(SLOT_PERIOD):
        tags = v9b_slot_tags(slot)
        assert len(tags) == SLOT_SIZE
        assert all(tag[0].startswith('stairs') and tag[0] != 'stairs_ref_v2' for tag in tags[:10])
        assert all(tag[0].startswith('flat') for tag in tags[10:])
        for tag in tags:
            if tag not in pools or not len(pools[tag]):
                raise ValueError(f'Empty v9b sampling stratum: {tag}')
            k = '/'.join(tag)
            if k not in counts:
                counts[k] = dict(windows=len(pools[tag]), pairable=int(can_pair[pools[tag]].sum()))
        candidates = [pools[tag][can_pair[pools[tag]]] for tag in tags]
        if (sum(bool(len(indices)) for indices in candidates) < PAIRS_PER_SLOT
                or len(np.unique(np.concatenate(candidates))) < PAIRS_PER_SLOT):
            raise ValueError(f'Fewer than eight feasible adjacent pairs for slot {slot}')
    return counts


def v9b_balanced_batches(pools, can_pair, slot_count, draws):
    rng = np.random.default_rng(SEED)
    pairable = {tag: pool[can_pair[pool]] for tag, pool in pools.items()}
    for slot in range(slot_count):
        tags = v9b_slot_tags(slot)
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


def main():
    v7.check_disk(HERE)
    if any((OUTPUT / name).exists() for name in ('student_final.pt', 'completed.json')):
        raise FileExistsError(OUTPUT)
    if file_sha256(BASE_V9) != BASE_V9_SHA:
        raise ValueError(f'Unexpected v9 checkpoint SHA-256: {BASE_V9}')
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

    v9b_groups = dict(v7.GROUPS, stairs_dagger=('stairs_dagger_75*', (4, 5)),
                      stairs_dagger_r2=('stairs_dagger_r2_76*', (4, 5)))
    v7.GROUPS = v9b_groups
    rows, excluded = v7.collect_episodes(pose, camera)
    for row in rows:
        with h5py.File(row['path'], 'r') as episode:
            row['cmd_vx_mean'] = float(episode['command'][:, 0].mean(dtype=np.float64))

    counts = v7.dataset_counts(rows)
    train, anchors_added = training_windows(rows, norm, sidecar)
    val = {split: v7.windows([row for row in rows if row['source_group'] == split], 'val', norm, sidecar)
           for split in VAL_SEEDS}
    stair, flat, can_pair = build_v9b_pools(train)
    pools = {**stair, **flat}
    strata = v9b_sampling_strata(pools, can_pair)

    OUTPUT.mkdir(exist_ok=True)
    collection = OUTPUT / 'collection_manifest.json'
    v7.save_json(collection, dict(camera_pose_sha256=camera, episodes=rows, excluded=excluded))
    log(event='preflight', dataset_counts=counts, excluded=excluded, pairable_windows=int(can_pair.sum()),
        train_windows=len(train), causal_anchors_added=dict(anchors_added), slot_period=SLOT_PERIOD,
        strata=strata, base_v9_sha256=BASE_V9_SHA, torch_version=torch.__version__, free_bytes=v7.check_disk(HERE))

    base, _, _ = load_policy(BASE, NORM, 'cuda', BASE.parent / 'training_manifest.json')
    model, diffusion, _ = load_cmdcfg_v3_policy(BASE_V9, NORM, 'cuda', BASE_V9_MANIFEST)
    ema = copy.deepcopy(model).eval().requires_grad_(False)

    fixture = standing_fixture(norm)
    reference_norms = breakaway_norms(standing_actions(base, diffusion, fixture, norm['fields']))
    del base
    breakaway_curve = []
    record_breakaway(breakaway_curve, ema, diffusion, fixture, norm, 2, 0)
    before = {split: evaluate(ema, diffusion, data, norm, split, 'before') for split, data in val.items()}

    draws = Counter()
    slot_count = STEPS * ACCUMULATION
    sampler = v9b_balanced_batches(pools, can_pair, slot_count, draws)
    loader = iter(DataLoader(train, batch_sampler=sampler, num_workers=2, collate_fn=collate_pairs,
                             pin_memory=True, prefetch_factor=2))
    augment = ObservationAugmentationV9b(SEED + 1)

    model.train().requires_grad_(True)
    null_parameters = [param for name, param in model.named_parameters() if name.startswith('proprio_null.')]
    backbone_parameters = [param for name, param in model.named_parameters() if not name.startswith('proprio_null.')]
    optimizer = torch.optim.AdamW(
        [{'params': backbone_parameters, 'lr': PEAK_LR},
         {'params': null_parameters, 'lr': PEAK_NULL_LR}],
        weight_decay=1e-4,
    )

    started = time.monotonic()
    trace = []
    for step in range(1, STEPS + 1):
        factor = lr_factor(step, WARMUP, STEPS, FINAL_LR_FACTOR)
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
            augment(current, next_window, indices, P_UNCOND)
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
        with torch.no_grad():
            for dst, src in zip(ema.parameters(), model.parameters()):
                dst.lerp_(src, EMA_RATE)
        trace.append(totals)
        if step == 1 or step % 200 == 0 or step == STEPS:
            v7.check_disk(HERE)
            log(event='train', phase=2, step=step, phase_step=step, loss=float(totals[0]),
                grad_norm=grad.item(), backbone_lr=rates[0], null_lr=rates[1],
                mean_last_200=np.mean(trace[-200:], axis=0).tolist(),
                elapsed_s=round(time.monotonic() - started, 1))
        if step in PROBE_STEPS and step > 0:
            record_breakaway(breakaway_curve, ema, diffusion, fixture, norm, 2, step)

    assert sum(n for key, n in draws.items() if key[0].startswith('stairs')) == slot_count * 10
    after = {split: evaluate(ema, diffusion, data, norm, split, 'after') for split, data in val.items()}
    curve = np.asarray(trace)
    loss_summary = dict(
        columns=['total', 'base', 'adjacent_unweighted'], first=curve[0].tolist(), last=curve[-1].tolist(),
        mean_first_100=curve[:100].mean(axis=0).tolist(), mean_last_100=curve[-100:].mean(axis=0).tolist(),
        min=curve.min(axis=0).tolist(), max=curve.max(axis=0).tolist(), finite=bool(np.isfinite(curve).all()),
    )
    np.savetxt(OUTPUT / 'loss_curve.csv', np.column_stack((np.arange(1, STEPS + 1), curve)), delimiter=',',
               header='step,total,base,adjacent_unweighted', comments='', fmt=['%d', '%.9g', '%.9g', '%.9g'])
    scripts = [Path(__file__), HERE / 'collect_head_stairs_dagger.py', HERE / 'cmdcfg_v3.py',
               HERE / 'fit_head_stairs_v9_cmdcfg.py', HERE / 'fit_head_stairs_v7.py']
    protocol = dict(
        recipe='stairs_v9b_cmdcfg', controller='fresh_ddim2_overlap_50hz',
        command=sys.argv, steps=STEPS, seed=SEED, base_checkpoint=str(BASE_V9),
        base_weights_sha256=BASE_V9_SHA, v6_weights_sha256=BASE_SHA,
        model_config=ema.model_config, diffusion=diffusion.config(),
        normalizer_sha256=file_sha256(NORM), deployment_reference_sha256=file_sha256(pose_path),
        reference_sidecar_sha256=file_sha256(sidecar), camera_pose_sha256=camera,
        code_sha256={str(path): file_sha256(path) for path in scripts},
        collection_sha256=file_sha256(collection), dataset_counts=counts, excluded=excluded,
        train_episodes=len(train.episodes), train_windows=len(train), pairable_windows=int(can_pair.sum()),
        delay_ms={group: sorted({row['action_delay_ms'] for row in rows if row['source_group'] == group})
                  for group in v9b_groups},
        d435_fov_mask=True, ref_locked=True, forward_only=True, dagger_recovery=True, dagger_round=2,
        validation_seeds=VAL_SEEDS, validation_noise_seed=EVAL_SEED, validation_ddim_times=[99, 49],
        validation_action_horizon=4, validation_velocity_valid_dropout=0.,
        validation_before=before, validation_after=after,
        standing_probe=dict(source=fixture[1], seeds=list(STANDING_SEEDS), leg_action_indices=list(range(12)),
                            plan_index=0, v6_breakaway_l2_rad=reference_norms, curve=breakaway_curve),
        samples_per_slot=SLOT_SIZE, stairs_per_slot=10, flat_per_slot=6, slots=slot_count,
        gradient_accumulation=ACCUMULATION, pairs_per_slot=PAIRS_PER_SLOT,
        sampled_windows=slot_count * SLOT_SIZE, sampled_adjacent_pairs=slot_count * PAIRS_PER_SLOT,
        sampler_strata=strata, sampler_slot_period=SLOT_PERIOD, causal_anchors_added=dict(anchors_added),
        adjacent_loss_weight=ADJACENT_WEIGHT, weight_decay=1e-4, grad_clip=1.,
        joint_finetune=dict(steps=STEPS, warmup_steps=WARMUP, p_uncond_cmd=P_UNCOND,
                            peak_backbone_learning_rate=PEAK_LR, peak_null_learning_rate=PEAK_NULL_LR,
                            final_lr_factor=FINAL_LR_FACTOR, ema_update_rate=EMA_RATE),
        velocity_valid_dropout=1., training_noise=TRAINING_NOISE_RECIPE,
        depth_augmentation=dict(v6_probability=.4, hole_probability=P_HOLE, hole_fov_fraction=[.05, .35],
                                bias_probability=P_BIAS, bias_m=[.03, .12], invalid_fill=1.),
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
    if v7.check_disk(OUTPUT) - 256 * 2**20 < 6 * GIB:
        raise RuntimeError('Final checkpoint would reduce available space below 6 GiB')
    manifest = OUTPUT / 'training_manifest.json'
    v7.save_json(manifest, protocol)
    target = OUTPUT / 'student_final.pt'
    pending = target.with_suffix('.pending')
    torch.save(dict(format=POLICY_FORMAT, step=STEPS, seed=SEED, model=model.state_dict(), ema=ema.state_dict(),
                    model_config=model.model_config, diffusion=diffusion.config(), normalizer_sha256=file_sha256(NORM),
                    manifest_sha256=file_sha256(manifest)), pending)
    pending.replace(target)
    result = dict(checkpoint_sha256=file_sha256(target), training_manifest=manifest.name,
                  manifest_sha256=file_sha256(manifest), optimizer_steps=STEPS,
                  disk_available_bytes=v7.check_disk(OUTPUT))
    v7.save_json(OUTPUT / 'completed.json', result)
    log(event='completed', **result)


if __name__ == '__main__':
    main()
