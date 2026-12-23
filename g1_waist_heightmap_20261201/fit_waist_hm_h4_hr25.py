"""Train waist_hm_h4_hr25: 2.5 cm HR heightmap + direct action-head 3D FK foothold loss."""
import isaacgym  # before torch
import argparse
from bisect import bisect_right
from collections import Counter
import copy
import csv
import json
import os
from pathlib import Path
import shutil

import h5py
import numpy as np
import torch
from torch.nn import functional as F
from torch.utils.data import DataLoader, Dataset

from action_foothold_loss import ActionFootholdLoss
from checkpoint_io import file_sha256
import eval_waist_hm as eval_hm
from fit_head_stairs_v7 import TeacherDataset
from fit_waist_v2_cmdcfg import NORM, ROOT, lr_factor, sampling_pools, save_json
from foothold_loss import FootholdLoss
from g1_noise import TRAINING_NOISE_RECIPE, training_noise
from heightmap_hr25_cmdcfg import (
    HEIGHTMAP_SHAPE,
    HeightmapCommandCFGDenoiserHR,
    TwoPassHeightmapHR25CmdCFG,
    load_heightmap_hr25_cmdcfg_policy,
)
from local_heightmap_hr import DX, DY, x_centers, y_centers
from policy import Diffusion, POLICY_FORMAT, losses
from reference_training import ReferenceWindows, adjacent_loss, collate_pairs

HERE = Path(__file__).resolve().parent
CACHE = HERE / 'hm_cache_hr25'
BASE = HERE / 'waist_hm_h4_weights/student_final.pt'
BASE_SHA = 'e821ebfadc19dba3272c8bf5b4ad1d2481bc10bc8d39e698985b682e64de6a64'
OUTPUT = HERE / 'waist_hm_h4_hr25_weights'

HISTORY_WINDOW = 4
STEPS, WARMUP, ACCUMULATION = 5000, 200, 2
EMA_RATE = 0.995
P_UNCOND, ADJACENT_WEIGHT = 0.15, 0.5
PEAKS = (3e-4, 1e-4, 3.5e-5)
SEED = 20261209
FOOT_RAMP = 1
FOOT_WEIGHTS = dict(L_foot_pos=0.25, L_swing_clear=2.0, L_stance_z=2.0, L_edge=0.15)
ACT_FOOT_WEIGHTS = dict(L_act_fk_pos=0.50, L_act_edge=0.50, L_act_clear=3.0, L_act_stance_z=2.0)
RESERVE_BYTES = int(6.5 * 2**30)


def space(reserve=0):
    free = shutil.disk_usage('/var/tmp').free
    if free < RESERVE_BYTES + reserve:
        raise RuntimeError('Disk reserve reached: {:.3f} GiB free'.format(free / 2**30))
    return free


_CACHE_MEMO = {}


def cached_heightmaps(path):
    arr = _CACHE_MEMO.get(path)
    if arr is None:
        if len(_CACHE_MEMO) >= 256:
            _CACHE_MEMO.clear()
        arr = np.load(path, mmap_mode='r')
        _CACHE_MEMO[path] = arr
    return arr


class VelocityWindows(TeacherDataset):
    def __getitem__(self, index):
        sample = super().__getitem__(index)
        sample['obs']['command'] = sample['obs']['command'][:, :3]
        return sample


def clean_index():
    index = json.loads((CACHE / 'index.json').read_text())
    assert len(index) == 226
    assert not any(row['source_group'].startswith('hm_dagger_') for row in index.values())
    return index


class HeightmapDatasetHR25(Dataset):
    EXPECTED_EPISODES = 226

    def __init__(self, split, norm, index=None):
        if index is None:
            index = clean_index()
        assert len(index) == self.EXPECTED_EPISODES and {r['split'] for r in index.values()} == {'train', 'val'}
        seeds = [{r['terrain_seed'] for r in index.values() if r['split'] == part}
                 for part in ('train', 'val')]
        assert not (seeds[0] & seeds[1])
        rows = []
        for key, row in index.items():
            if row['split'] != split:
                continue
            with h5py.File(row['h5_path'], 'r') as h5:
                assert str(h5.attrs['split']) == split
                assert int(h5.attrs['terrain_seed']) == row['terrain_seed']
                count = int(h5['train_window_valid'][:].sum())
            rows.append(dict(row, path=row['h5_path'], episode_id=key,
                             train_windows=count, qualified=True, source_qualified=True))
        dataset = VelocityWindows(dict(future_offset_steps=1, episodes=rows), split,
                                  velocity_dropout=1.0)
        assert len(dataset) == sum(row['train_windows'] for row in rows)
        dataset.normalizer = norm
        self.reference = ReferenceWindows(dataset, ROOT / 'upper_reference.h5')
        self.episodes = self.reference.episodes
        self.dataset = self.reference.dataset
        self.ends = self.reference.ends

    def __len__(self):
        return len(self.reference)

    def add_map(self, sample, index):
        eid = bisect_right(self.ends, index)
        start = self.ends[eid - 1] if eid else 0
        anchor = self.dataset.anchors[eid][index - start]
        row = self.episodes[eid]
        obs = sample['obs']
        sample['obs'] = {k: obs[k] for k in
                         ('state', 'base_velocity_valid', 'command', 'upper_reference')}
        hm = np.array(cached_heightmaps(row['npy_path'])[anchor], dtype=np.float32)
        assert hm.shape == HEIGHTMAP_SHAPE
        sample['obs']['heightmap'] = torch.from_numpy(hm)
        with h5py.File(row['path'], 'r') as episode:
            scan = np.asarray(episode['height_scan'][anchor], dtype=np.float32).reshape(16, 10)
        sample['height_scan'] = torch.from_numpy(scan)
        sample['is_stair'] = torch.tensor(row['terrain'] == 'stairs_up', dtype=torch.bool)
        return {k: sample[k] for k in ('obs', 'action', 'future_state', 'height_scan', 'is_stair')}

    def __getitem__(self, item):
        value = self.reference[item]
        if not isinstance(item, tuple):
            return self.add_map(value, item)
        index, _ = item
        first, following = value
        return self.add_map(first, index), (None if following is None else
                                            self.add_map(following, index + 1))


def slots(slot):
    active = ('onset', 'start', 'walk')
    stand = ('first_stand', 'stop', 'settled')
    turns = ('inplace_left', 'inplace_right')
    stair_phases = ('step1_approach', 'climbing')
    hr27_phases = ('far_onset', 'far_approach', 'step1_approach', 'climbing')
    return ([('forward', active[slot % 3])] * 2 +
            [('forward', stand[slot % 3]),
             (turns[slot % 2], active[(slot // 2) % 3]),
             (turns[(slot + 1) % 2], stand[(slot // 2) % 3]),
             ('walk_turn_left', active[slot % 3]),
             ('walk_turn_right', active[(slot + 1) % 3])] +
            [('far_stairs', 'far_onset'),
             ('far_stairs', 'far_approach'),
             ('far_stairs', stair_phases[slot % 2]),
             ('teacher_hr27', hr27_phases[slot % 2]),
             ('teacher_hr27', hr27_phases[2 + (slot % 2)]),
             ('stairs25', stair_phases[slot % 2]),
             ('stairs25', stair_phases[(slot + 1) % 2]),
             ('stairs15_20', stair_phases[slot % 2]),
             ('stairs15_20', stair_phases[(slot + 1) % 2])])


def pools_for(dataset):
    pools, pairable = sampling_pools(dataset)
    special = np.zeros(len(dataset), dtype=bool)
    far_bins = {p: [] for p in ('far_onset', 'far_approach', 'step1_approach', 'climbing')}
    hr27_bins = {p: [] for p in ('far_onset', 'far_approach', 'step1_approach', 'climbing')}
    start = 0
    with np.load(CACHE / 'dx_to_riser.npz') as distances:
        for row, anchors, end in zip(dataset.episodes, dataset.dataset.anchors, dataset.ends):
            group = row['source_group']
            if group in ('far_stairs', 'teacher_hr27'):
                special[start:end] = True
                dx = distances[row['episode_id']][anchors]
                target = far_bins if group == 'far_stairs' else hr27_bins
                for phase, mask in zip(
                    ('far_onset', 'far_approach', 'step1_approach', 'climbing'),
                    ((anchors >= 15) & (anchors <= 75),
                     (dx >= 0.65) & (dx <= 2.2),
                     (dx >= -0.10) & (dx < 0.65),
                     dx < -0.10),
                ):
                    target[phase].extend(start + np.flatnonzero(mask))
            start = end
    pools = {tag: ids[~special[ids]] for tag, ids in pools.items()}
    pools.update({('far_stairs', phase): np.asarray(ids, dtype=np.int64) for phase, ids in far_bins.items()})
    pools.update({('teacher_hr27', phase): np.asarray(ids, dtype=np.int64) for phase, ids in hr27_bins.items()})

    required = set()
    draw_report = []
    for draw in range(12):
        tags = slots(draw)
        assert len(tags) == 16
        assert all(len(pools.get(tag, ())) for tag in tags), [t for t in tags if not len(pools.get(t, ()))]
        assert all(not tag[0].startswith('hm_dagger_') and tag[0] != 'dagger' for tag in tags)
        required.update(tags)
        pairable_slots = sum(bool(pairable[pools[tag]].any()) for tag in tags)
        assert pairable_slots >= 8
        draw_report.append(dict(draw=draw, slots=len(tags), pairable_slots=pairable_slots))
    strata = {'/'.join(tag): dict(anchors=len(pools[tag]), pairable=int(pairable[pools[tag]].sum()))
              for tag in sorted(required)}
    return pools, pairable, strata, draw_report


def batches(pools, pairable, count, drawn, seed=SEED, paired=True):
    rng = np.random.default_rng(seed)
    eligible = {tag: ids[pairable[ids]] for tag, ids in pools.items()}
    for draw in range(count):
        tags = slots(draw)
        order = rng.permutation(len(tags))
        pairs = set([i for i in order if len(eligible[tags[i]])][:8]) if paired else set()
        drawn.update(tags)
        yield [(int(rng.choice(eligible[tags[i]] if i in pairs else pools[tags[i]])), i in pairs)
               if paired else int(rng.choice(pools[tags[i]])) for i in order]


def move(batch):
    return {k: move(v) if isinstance(v, dict) else v.to('cuda', non_blocking=True)
            for k, v in batch.items()}


def randomize(hm):
    """Heightmap augmentation including blind-zone odometry jitter (+/-1.5 cm x/y, +/-1 cm z)."""
    b, _, nx, ny = hm.shape
    args = dict(device=hm.device, dtype=hm.dtype)
    valid = hm[:, 1] > 0
    blind = valid & (hm[:, 3] == 0)
    x = torch.as_tensor(x_centers, **args)
    y = torch.as_tensor(y_centers, **args)
    grid_y, grid_x = torch.meshgrid(
        torch.linspace(-1.0, 1.0, nx, **args),
        torch.linspace(-1.0, 1.0, ny, **args),
        indexing='ij',
    )
    grid = torch.stack((grid_x, grid_y), dim=-1)

    def uniform(shape, limit):
        return (2.0 * torch.rand(shape, **args) - 1.0) * limit

    # Blind-zone odometry x/y jitter (+/-1.5 cm)
    shift = uniform((b, 1, 1, 2), 0.015)
    shift *= hm.new_tensor([2.0 / (DY * (ny - 1)), 2.0 / (DX * (nx - 1))])
    warped = F.grid_sample(hm[:, :3] * blind[:, None], grid + shift, align_corners=True)
    mass = F.grid_sample(blind[:, None].float(), grid + shift, align_corners=True)
    warped = warped / mass.clamp_min(1e-6)
    jitter = blind & (torch.rand((b, 1, 1), **args) < 0.5) & (mass[:, 0] > 0.05)
    hm = hm.clone()
    hm[:, :3] = torch.where(jitter[:, None], warped, hm[:, :3])

    # Blind-zone z odometry jitter (+/-1.0 cm)
    blind_z_jitter = uniform((b, 1, 1), 0.010)
    hm[:, 0] = torch.where(blind, hm[:, 0] + blind_z_jitter, hm[:, 0])

    # Global height offset, tilt, and Gaussian sensor noise
    tilt = (x[None, :, None] * uniform((b, 1, 1), np.pi / 180.0).sin()
            + y[None, None, :] * uniform((b, 1, 1), np.pi / 180.0).sin())
    hm[:, 0] += uniform((b, 1, 1), 0.015) + tilt + torch.randn_like(hm[:, 0]) * 0.004
    drop = valid & (torch.rand_like(hm[:, 1]) < 0.02)
    hm.masked_fill_(drop[:, None], 0.0)
    hm[:, 0].masked_fill_(hm[:, 1] <= 0, 0.0)
    return hm


class LossModel:
    def __init__(self, model):
        self.model = model
        self.predicted_action = None
        self.predicted_state = None

    def encode_depth(self, obs):
        return self.model.encode_heightmap(obs)

    def __call__(self, obs, a, s, at, st, depth_condition=None):
        result = self.model(obs, a, s, at, st, hm_condition=depth_condition)
        if depth_condition is None:
            self.predicted_action = result[0]
            self.predicted_state = result[1]
        return result


def objective(model, diffusion, criterion, act_criterion, batch, step, indices=None, following=None):
    adapter = LossModel(model)
    noise = training_noise(batch, diffusion)
    base, terms = losses(adapter, diffusion, batch, noise)
    with torch.autocast(device_type='cuda', enabled=False):
        foot = criterion(adapter.predicted_state.float(), batch['future_state'], batch['height_scan'])
        act_foot = act_criterion(
            adapter.predicted_action.float(),
            batch['action'],
            batch['future_state'],
            batch['height_scan'],
            stair_mask=batch.get('is_stair'),
        )
    geometry = sum(FOOT_WEIGHTS[k] * v for k, v in foot.items())
    act_geometry = sum(ACT_FOOT_WEIGHTS[k] * v for k, v in act_foot.items())
    alpha = 0.25 + 0.75 * diffusion.alpha_bar[noise[1]].mean()
    adj = base.new_zeros(()) if indices is None else adjacent_loss(
        adapter, diffusion, batch, indices, following)[0]
    ramp = min(1.0, step / FOOT_RAMP)
    total = base + ADJACENT_WEIGHT * adj + ramp * alpha * (geometry + act_geometry)
    return total, dict(
        total=total,
        diffusion=base,
        adjacent=adj,
        foothold=geometry,
        act_foothold=act_geometry,
        **terms,
        **foot,
        **act_foot,
    )


@torch.no_grad()
def validate(model, diffusion, criterion, act_criterion, loader, limit=None):
    totals = Counter()
    count = 0
    with torch.random.fork_rng(devices=[torch.cuda.current_device()]):
        torch.manual_seed(20261204)
        for i, raw in enumerate(loader):
            batch = move(raw)
            size = len(batch['action'])
            _, terms = objective(model, diffusion, criterion, act_criterion, batch, FOOT_RAMP)
            totals.update({k: v.item() * size for k, v in terms.items()})
            count += size
            if limit is not None and i + 1 >= limit:
                break
    return {k: v / count for k, v in totals.items()}


@torch.no_grad()
def gate4b(model, diffusion, raw):
    batch = move(raw)
    obs = batch['obs']
    rng = torch.Generator(device='cuda').manual_seed(72120)
    a = torch.randn(batch['action'].shape, device='cuda', generator=rng)
    s = torch.randn((*a.shape[:2], model.state_in.in_features), device='cuda', generator=rng)
    t = torch.full(a.shape[:2], 49, dtype=torch.long, device='cuda')
    modified = dict(obs, command=obs['command'] + obs['command'].new_tensor([0.5, 0.0, 0.5]))
    null = torch.zeros_like(obs['base_velocity_valid'], dtype=torch.bool)

    def error(first, second):
        return max((x - y).abs().max().item() for x, y in zip(first, second))

    independence = error(model(dict(obs, command_valid=null), a, s, t, t),
                         model(dict(modified, command_valid=null), a, s, t, t))
    off = TwoPassHeightmapHR25CmdCFG(model, diffusion, 'off', 1.0).cuda().eval()
    baseline = off.denoise(obs, a, s)
    parity = {mode: error(TwoPassHeightmapHR25CmdCFG(model, diffusion, mode, 1.0).cuda().eval().denoise(obs, a, s),
                          baseline)
              for mode in ('cfg_step1', 'cfg_step2', 'cfg_both')}
    # Also verify oldest-6-frame invariance
    changed = {k: v.clone() if isinstance(v, torch.Tensor) else v for k, v in obs.items()}
    for key in ('state', 'command', 'base_velocity_valid', 'upper_reference'):
        if changed[key].dtype == torch.bool:
            changed[key][:, :6] = ~changed[key][:, :6]
        else:
            changed[key][:, :6] = 1e6
    oldest6_diff = error(model(obs, a, s, t, t), model(changed, a, s, t, t))
    passed = independence == 0.0 and max(parity.values()) <= 1e-5 and oldest6_diff == 0.0
    return dict(
        null_independence=independence,
        scale_one_parity=parity,
        oldest6_invariance_diff=oldest6_diff,
        passed=passed,
    )


def run_probe_diagnostic(target, manifest):
    orig_loader = eval_hm.load_heightmap_cmdcfg_policy
    orig_wrap = eval_hm.TwoPassHeightmapCmdCFG
    try:
        eval_hm.load_heightmap_cmdcfg_policy = load_heightmap_hr25_cmdcfg_policy
        eval_hm.TwoPassHeightmapCmdCFG = TwoPassHeightmapHR25CmdCFG
        return eval_hm.offline_command_probe(target, manifest, dataset_class=HeightmapDatasetHR25)
    finally:
        eval_hm.load_heightmap_cmdcfg_policy = orig_loader
        eval_hm.TwoPassHeightmapCmdCFG = orig_wrap


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--preflight', action='store_true')
    args = parser.parse_args()
    space(224 * 2**20)
    assert file_sha256(BASE) == BASE_SHA
    assert json.loads((HERE / 'gate0_heightmap_hr_verify.json').read_text())['gate0_hr_pass']
    norm = json.loads(NORM.read_text())
    index = clean_index()
    train = HeightmapDatasetHR25('train', norm, index)
    val = HeightmapDatasetHR25('val', norm, index)
    train_seeds = {row['terrain_seed'] for row in train.episodes}
    val_seeds = {row['terrain_seed'] for row in val.episodes}
    assert not (train_seeds & val_seeds)
    dataset_report = dict(
        total_episodes=len(index),
        train_episodes=len(train.episodes),
        val_episodes=len(val.episodes),
        hm_dagger_episodes=0,
        teacher_hr27_episodes=sum(1 for r in index.values() if r['source_group'] == 'teacher_hr27'),
        seed_overlap=len(train_seeds & val_seeds),
    )
    pools, pairable, strata, draw_report = pools_for(train)
    print(json.dumps(dict(dataset=dataset_report, strata=strata, draws=draw_report,
                          train_windows=len(train), val_windows=len(val))), flush=True)
    _, indices, _ = next(iter(DataLoader(
        train, batch_sampler=batches(pools, pairable, 1, Counter()), collate_fn=collate_pairs)))
    assert len(indices) == 8
    if args.preflight:
        return

    OUTPUT.mkdir()
    torch.manual_seed(SEED)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False

    ema = HeightmapCommandCFGDenoiserHR.from_waist_hm_h4(BASE).cuda().eval().requires_grad_(False)
    diffusion = Diffusion(torch.device('cuda'), schedule='cosine_zero_snr_v2', num_steps=100)
    model = copy.deepcopy(ema).train().requires_grad_(True)
    criterion = FootholdLoss(norm).cuda()
    act_criterion = ActionFootholdLoss(norm).cuda()

    groups = [[], [], []]
    for name, parameter in model.named_parameters():
        idx = (0 if name.startswith(('heightmap_encoder.', 'history_pos_embed'))
               else 1 if name.startswith('proprio_null.') else 2)
        groups[idx].append(parameter)
    assert all(groups)
    optimizer = torch.optim.AdamW([dict(params=g) for g in groups], weight_decay=1e-4)

    draws = Counter()
    loader = DataLoader(train, batch_sampler=batches(pools, pairable, STEPS * ACCUMULATION, draws),
                        collate_fn=collate_pairs, num_workers=2, pin_memory=True)
    options = dict(num_workers=2, pin_memory=True)
    train_eval_plan = list(batches(pools, pairable, 60, Counter(), seed=SEED + 1, paired=False))
    train_eval = DataLoader(train, batch_sampler=train_eval_plan, **options)
    validation = DataLoader(val, batch_size=16, **options)

    def metrics(m):
        return dict(
            train=validate(m, diffusion, criterion, act_criterion, train_eval),
            val=validate(m, diffusion, criterion, act_criterion, validation),
        )

    before = metrics(ema)
    gate_before = gate4b(ema, diffusion, next(iter(validation)))
    print(json.dumps(dict(before=before, gate4b_before=gate_before)), flush=True)
    iterator = iter(loader)
    curve = OUTPUT / 'loss_curve.csv'
    with curve.open('x') as stream:
        for step in range(1, STEPS + 1):
            factor = lr_factor(step, WARMUP, STEPS, 0.15)
            for group, peak in zip(optimizer.param_groups, PEAKS):
                group['lr'] = peak * factor
            optimizer.zero_grad(set_to_none=True)
            totals = Counter()
            for _ in range(ACCUMULATION):
                raw, indices, following = next(iterator)
                assert len(indices) == 8
                batch, following, indices = move(raw), move(following), indices.cuda()
                valid = torch.rand(len(batch['action']), device='cuda') >= P_UNCOND
                for data, command_valid in ((batch, valid), (following, valid[indices])):
                    obs = data['obs']
                    obs['command_valid'] = command_valid[:, None].expand_as(obs['base_velocity_valid'])
                    obs['heightmap'] = randomize(obs['heightmap'])
                with torch.autocast(device_type='cuda', dtype=torch.bfloat16):
                    total, terms = objective(model, diffusion, criterion, act_criterion, batch,
                                             step, indices, following)
                if not torch.isfinite(total):
                    raise RuntimeError('Nonfinite loss at step {}'.format(step))
                (total / ACCUMULATION).backward()
                totals.update({k: v.item() / ACCUMULATION for k, v in terms.items()})
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0, error_if_nonfinite=True)
            optimizer.step()
            with torch.no_grad():
                torch._foreach_lerp_(list(ema.parameters()), list(model.parameters()), 1.0 - EMA_RATE)
            trace = dict(step=step, **totals)
            if step == 1:
                writer = csv.DictWriter(stream, fieldnames=list(trace))
                writer.writeheader()
            writer.writerow(trace)
            if step == 1 or step % 100 == 0:
                space()
                stream.flush()
                print(json.dumps(trace, allow_nan=False), flush=True)

    after = metrics(ema)
    gate = gate4b(ema, diffusion, next(iter(validation)))
    expected_draws = Counter(tag for draw in range(STEPS * ACCUMULATION) for tag in slots(draw))
    assert draws == expected_draws
    manifest = OUTPUT / 'training_manifest.json'
    save_json(manifest, dict(
        recipe='waist_hm_h4_hr25',
        dataset=dataset_report,
        steps=STEPS,
        seed=SEED,
        warmup=WARMUP,
        accumulation=ACCUMULATION,
        ema_rate=EMA_RATE,
        p_uncond=P_UNCOND,
        adjacent_weight=ADJACENT_WEIGHT,
        foothold_weights=FOOT_WEIGHTS,
        action_foothold_weights=ACT_FOOT_WEIGHTS,
        foothold_ramp_steps=FOOT_RAMP,
        peak_learning_rates=PEAKS,
        cosine_end_factor=0.15,
        base_weights_sha256=BASE_SHA,
        cache_index_sha256=file_sha256(CACHE / 'index.json'),
        normalizer_sha256=file_sha256(NORM),
        loss_curve_sha256=file_sha256(curve),
        training_noise=TRAINING_NOISE_RECIPE,
        blind_zone_jitter=dict(xy_m=0.015, z_m=0.010),
        model_config=model.model_config,
        diffusion=diffusion.config(),
        losses=dict(before=before, after=after),
        gate4b_before=gate_before,
        gate4b=gate,
        peak_reserved_bytes=torch.cuda.max_memory_reserved(),
        strata=strata,
        preflight_draws=draw_report,
        sampler_draws={'/'.join(k): v for k, v in draws.items()},
    ))
    space(224 * 2**20)
    target = OUTPUT / 'student_final.pt'
    temporary = target.with_suffix('.pending')
    torch.save(dict(
        format=POLICY_FORMAT,
        step=STEPS,
        seed=SEED,
        model=model.state_dict(),
        ema=ema.state_dict(),
        diffusion=diffusion.config(),
        model_config=model.model_config,
        normalizer_sha256=file_sha256(NORM),
        manifest_sha256=file_sha256(manifest),
    ), temporary)
    temporary.replace(target)
    del model, optimizer, ema
    torch.cuda.empty_cache()

    probe = run_probe_diagnostic(target, manifest)
    save_json(OUTPUT / 'standing_command_probe.json', probe)
    report = dict(
        optimizer_steps=STEPS,
        checkpoint_sha256=file_sha256(target),
        manifest_sha256=file_sha256(manifest),
        gate4b=gate,
        standing_command_probe_diagnostic=probe,
        losses=dict(before=before, after=after),
        free_bytes=space(),
        passed=gate['passed'],
    )
    save_json(OUTPUT / 'completed.json', report)
    print(json.dumps(report), flush=True)
    if not report['passed']:
        raise RuntimeError('Gate 4B or invariance failed')


if __name__ == '__main__':
    main()
