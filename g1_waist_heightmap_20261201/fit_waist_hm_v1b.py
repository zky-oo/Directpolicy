"""Two-phase waist heightmap fine-tuning."""
import isaacgym  # before torch
import argparse
from bisect import bisect_right
from collections import Counter
from functools import lru_cache
import copy
import csv
import json
from pathlib import Path
import shutil
import subprocess

import h5py
import numpy as np
import torch
from torch.nn import functional as F
from torch.utils.data import Dataset, DataLoader

from checkpoint_io import file_sha256
from fit_waist_v2_cmdcfg import NORM, ROOT, lr_factor, save_json, sampling_pools, training_batches
from fit_head_stairs_v7 import TeacherDataset
from reference_training import ReferenceWindows
from reference_training import adjacent_loss, collate_pairs
from heightmap_cmdcfg import HeightmapCommandCFGDenoiser, TwoPassHeightmapCmdCFG, Diffusion, SCHEDULE
from policy import POLICY_FORMAT, losses
from g1_noise import TRAINING_NOISE_RECIPE, training_noise
from foothold_loss import FootholdLoss
from local_heightmap import x_centers, y_centers, DX, DY

HERE = Path(__file__).resolve().parent
CACHE = HERE / 'hm_cache'
BASE = HERE.parent / 'g1_waist_d455_20261201/waist_v2_cmdcfg_weights/student_final.pt'
PHASE1, PHASE2 = 500, 4500
STEPS, WARMUP1, WARMUP2, ACCUMULATION = PHASE1 + PHASE2, 30, 150, 2
PEAK_HM_LR, PEAK_NULL_LR, PEAK_BACKBONE_LR = 2e-4, 8e-5, 4e-5
EMA_RATE = .995
FOOT_RAMP = 200
SEED = 20261202
FOOT_WEIGHTS = dict(L_foot_pos=.25, L_swing_clear=2., L_stance_z=2., L_edge=.15)


def space(reserve=0):
    subprocess.run(['df', '-h', '/var/tmp'], check=True)
    free = shutil.disk_usage(HERE).free
    if free < 10 * 2**30 + reserve:
        raise RuntimeError('Insufficient disk reserve: {}'.format(free))
    return free


@lru_cache(maxsize=64)
def cached_heightmaps(path):
    return np.load(path, mmap_mode='r')


class VelocityWindows(TeacherDataset):
    def __getitem__(self, index):
        sample = super().__getitem__(index)
        sample['obs']['command'] = sample['obs']['command'][:, :3]
        return sample


class HeightmapDataset(Dataset):
    EXPECTED_EPISODES = 202

    def __init__(self, split, norm, index=None):
        if index is None:
            index = json.loads((CACHE / 'index.json').read_text())
        assert len(index) == self.EXPECTED_EPISODES and {r['split'] for r in index.values()} == {'train', 'val'}
        seeds = [{r['terrain_seed'] for r in index.values() if r['split'] == part}
                 for part in ('train', 'val')]
        assert not seeds[0] & seeds[1]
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
        assert hm.shape == (4, 40, 24)
        sample['obs']['heightmap'] = torch.from_numpy(hm)
        with h5py.File(row['path'], 'r') as episode:
            scan = np.asarray(episode['height_scan'][anchor], dtype=np.float32).reshape(16, 10)
        sample['height_scan'] = torch.from_numpy(scan)
        return {k: sample[k] for k in ('obs', 'action', 'future_state', 'height_scan')}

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
    return ([('forward', active[slot % 3])] * 2 +
            [('forward', stand[slot % 3]),
             (turns[slot % 2], active[(slot // 2) % 3]),
             (turns[(slot + 1) % 2], stand[(slot // 2) % 3]),
             ('walk_turn_left', active[slot % 3]),
             ('walk_turn_right', active[(slot + 1) % 3])] +
            [('far_stairs', 'far_approach')] * 3 +
            [('far_stairs', 'step1_approach'), ('far_stairs', 'climbing'),
             ('dagger', 'handoff'), ('dagger', 'climbing'),
             ('stairs25', stair_phases[slot % 2]),
             ('stairs15_20', stair_phases[(slot + 1) % 2])])


def pools_for(dataset):
    # Use the baseline phase logic, then remove far episodes from its stair pools.
    pools, pairable = sampling_pools(dataset)
    far = np.zeros(len(dataset), dtype=bool)
    bins = {phase: [] for phase in ('far_approach', 'step1_approach', 'climbing')}
    start = 0
    with np.load(CACHE / 'dx_to_riser.npz') as distances:
        for row, anchors, end in zip(dataset.episodes, dataset.dataset.anchors, dataset.ends):
            if row['source_group'] == 'far_stairs':
                far[start:end] = True
                dx = distances[row['episode_id']][anchors]
                for phase, mask in zip(bins, ((dx >= .65) & (dx <= 2.2),
                                             (dx >= -.10) & (dx < .65), dx < -.10)):
                    bins[phase].extend(start + np.flatnonzero(mask))
            start = end
    pools = {tag: ids[~far[ids]] for tag, ids in pools.items()}
    pools.update({('far_stairs', phase): np.asarray(ids, dtype=np.int64)
                  for phase, ids in bins.items()})
    for slot in range(36):
        missing = [tag for tag in slots(slot) if not len(pools.get(tag, ()))]
        if missing:
            raise ValueError('Empty sampling strata: {}'.format(missing))
    return pools, pairable


def batches(pools, pairable, count, draws):
    rng = np.random.default_rng(SEED)
    eligible = {tag: ids[pairable[ids]] for tag, ids in pools.items()}
    for slot in range(count):
        tags = slots(slot)
        order = rng.permutation(len(tags))
        paired = set([i for i in order if len(eligible[tags[i]])][:8])
        assert len(paired) == 8
        draws.update(tags)
        yield [(int(rng.choice(eligible[tags[i]] if i in paired else pools[tags[i]])),
                i in paired) for i in order]


def move(batch):
    return {k: move(v) if isinstance(v, dict) else v.to('cuda', non_blocking=True)
            for k, v in batch.items()}


def randomize(hm):
    b, _, nx, ny = hm.shape
    args = dict(device=hm.device, dtype=hm.dtype)
    valid = hm[:, 1] > 0
    blind = valid & (hm[:, 3] == 0)
    x = torch.as_tensor(x_centers, **args)
    y = torch.as_tensor(y_centers, **args)
    grid_y, grid_x = torch.meshgrid(
        torch.linspace(-1, 1, nx, **args), torch.linspace(-1, 1, ny, **args), indexing='ij')
    grid = torch.stack((grid_x, grid_y), dim=-1)
    def uniform(shape, limit):
        return (2 * torch.rand(shape, **args) - 1) * limit
    shift = uniform((b, 1, 1, 2), .025)
    shift *= hm.new_tensor([2 / (DY * (ny - 1)), 2 / (DX * (nx - 1))])
    warped = F.grid_sample(hm[:, :3] * blind[:, None], grid + shift, align_corners=True)
    mass = F.grid_sample(blind[:, None].float(), grid + shift, align_corners=True)
    warped = warped / mass.clamp_min(1e-6)
    jitter = blind & (torch.rand((b, 1, 1), **args) < .5) & (mass[:, 0] > .05)
    hm = hm.clone()
    hm[:, :3] = torch.where(jitter[:, None], warped, hm[:, :3])
    tilt = (x[None, :, None] * uniform((b, 1, 1), np.pi / 180).sin()
            + y[None, None, :] * uniform((b, 1, 1), np.pi / 180).sin())
    hm[:, 0] += uniform((b, 1, 1), .015) + tilt + torch.randn_like(hm[:, 0]) * .004
    drop = valid & (torch.rand_like(hm[:, 1]) < .02)
    hm.masked_fill_(drop[:, None], 0.)
    hm[:, 0].masked_fill_(hm[:, 1] <= 0, 0.)
    return hm


class LossModel:
    """Adapt the shared losses to heightmap features and retain the diffusion prediction."""
    def __init__(self, model):
        self.model = model
        self.predicted_state = None

    def encode_depth(self, obs):
        return self.model.encode_heightmap(obs)

    def __call__(self, obs, a, s, at, st, depth_condition=None):
        result = self.model(obs, a, s, at, st, hm_condition=depth_condition)
        if depth_condition is None:
            self.predicted_state = result[1]
        return result


def objective(model, diffusion, criterion, batch, step, indices=None, following=None):
    adapter = LossModel(model)
    noise = training_noise(batch, diffusion)
    base, terms = losses(adapter, diffusion, batch, noise)
    with torch.autocast(device_type='cuda', enabled=False):
        foot = criterion(adapter.predicted_state.float(), batch['future_state'], batch['height_scan'])
    geometry = sum(FOOT_WEIGHTS[k] * v for k, v in foot.items())
    alpha = .25 + .75 * diffusion.alpha_bar[noise[1]].mean()
    adj = base.new_zeros(()) if indices is None else adjacent_loss(
        adapter, diffusion, batch, indices, following)[0]
    total = base + .5 * adj + min(1., step / FOOT_RAMP) * alpha * geometry
    return total, dict(total=total, diffusion=base, adjacent=adj, foothold=geometry, **terms, **foot)


@torch.no_grad()
def validate(model, diffusion, criterion, loader, limit=None):
    totals = Counter()
    count = 0
    with torch.random.fork_rng(devices=[torch.cuda.current_device()]):
        torch.manual_seed(20261204)
        for i, raw in enumerate(loader):
            batch = move(raw)
            size = len(batch['action'])
            _, terms = objective(model, diffusion, criterion, batch, FOOT_RAMP)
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
    modified = dict(obs, command=obs['command'] + obs['command'].new_tensor([.5, 0., .5]))
    null = torch.zeros_like(obs['base_velocity_valid'], dtype=torch.bool)
    def error(first, second):
        return max((x-y).abs().max().item() for x, y in zip(first, second))
    independence = error(model(dict(obs, command_valid=null), a, s, t, t),
                         model(dict(modified, command_valid=null), a, s, t, t))
    off = TwoPassHeightmapCmdCFG(model, diffusion, 'off', 1.).cuda().eval()
    one = TwoPassHeightmapCmdCFG(model, diffusion, 'cfg_step2', 1.).cuda().eval()
    response = error(off.denoise(obs, a, s), off.denoise(modified, a, s))
    parity = error(off.denoise(obs, a, s), one.denoise(obs, a, s))
    return dict(command_response=response, null_independence=independence,
                scale_one_parity=parity, passed=response > 0 and independence == 0 and parity <= 1e-5)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--smoke', action='store_true')
    args = parser.parse_args()
    steps = 10 if args.smoke else STEPS
    output = HERE / ('waist_hm_v1b_smoke' if args.smoke else 'waist_hm_v1b_weights')
    space(224 * 2**20)
    gate0 = json.loads((HERE / "gate0_heightmap_verify.json").read_text())
    cache_report = json.loads((HERE / "hm_cache_summary.json").read_text())
    if not gate0["gate0_pass"] or not (cache_report["passed"] and
                                      cache_report.get("height_zero") == "lower_heading_frame_sole"):
        raise RuntimeError("Gate 0 and stance-foot-anchored cache verification must pass")
    output.mkdir(exist_ok=args.smoke)
    torch.manual_seed(SEED)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    norm = json.loads(NORM.read_text())
    train = HeightmapDataset('train', norm)
    val = HeightmapDataset('val', norm)
    pools, pairable = pools_for(train)
    strata = sorted({tag for slot in range(36) for tag in slots(slot)})
    print(json.dumps(dict(pool_sizes={"/".join(tag): len(pools[tag]) for tag in strata})), flush=True)
    draws = Counter()
    loader = DataLoader(train, batch_sampler=batches(pools, pairable, steps * ACCUMULATION, draws),
                        collate_fn=collate_pairs, num_workers=2, pin_memory=True)
    validation = DataLoader(val, batch_size=16, num_workers=2, pin_memory=True)
    ema = HeightmapCommandCFGDenoiser.from_waist_v2(BASE).cuda().eval().requires_grad_(False)
    model = copy.deepcopy(ema).train().requires_grad_(True)
    diffusion = Diffusion(torch.device('cuda'), **SCHEDULE)
    criterion = FootholdLoss(norm).cuda()
    groups = [[], [], []]
    for name, parameter in model.named_parameters():
        index = (0 if name.startswith(('heightmap_encoder.', 'history_pos_embed'))
                 else 1 if name.startswith('proprio_null.') else 2)
        groups[index].append(parameter)
    for parameter in groups[2]:
        parameter.requires_grad_(False)
    optimizer = torch.optim.AdamW([dict(params=g) for g in groups], weight_decay=1e-4)
    before = validate(ema, diffusion, criterion, validation, 4 if args.smoke else None)
    gate_before = gate4b(ema, diffusion, next(iter(validation)))
    print(json.dumps(dict(gate4b_before=gate_before, before=before, train_windows=len(train), val_windows=len(val))), flush=True)
    iterator = iter(loader)
    trace = []
    for step in range(1, steps + 1):
        if step <= PHASE1:
            rates = (3e-4, 3e-4, 0.)
            factor = lr_factor(step, WARMUP1, PHASE1, .30)
            p_uncond = .20
        else:
            if step == PHASE1 + 1:
                model.requires_grad_(True)
            rates = (PEAK_HM_LR, PEAK_NULL_LR, PEAK_BACKBONE_LR)
            factor = lr_factor(step - PHASE1, WARMUP2, PHASE2, .15)
            p_uncond = .15
        for group, peak in zip(optimizer.param_groups, rates):
            group['lr'] = peak * factor
        optimizer.zero_grad(set_to_none=True)
        totals = Counter()
        for _ in range(ACCUMULATION):
            raw, indices, following = next(iterator)
            assert indices is not None and len(indices) == 8
            batch, following, indices = move(raw), move(following), indices.cuda()
            valid = torch.rand(len(batch['action']), device='cuda') >= p_uncond
            for data, command_valid in ((batch, valid), (following, valid[indices])):
                obs = data['obs']
                obs['command_valid'] = command_valid[:, None].expand_as(obs['base_velocity_valid'])
                obs['heightmap'] = randomize(obs['heightmap'])
            with torch.autocast(device_type='cuda', dtype=torch.bfloat16):
                total, parts = objective(model, diffusion, criterion, batch, step, indices, following)
            if not torch.isfinite(total):
                raise RuntimeError('Nonfinite loss at step {}'.format(step))
            (total / ACCUMULATION).backward()
            totals.update({k: v.item() / ACCUMULATION for k, v in parts.items()})
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1., error_if_nonfinite=True)
        optimizer.step()
        with torch.no_grad():
            torch._foreach_lerp_(list(ema.parameters()), list(model.parameters()), 1. - EMA_RATE)
        trace.append(dict(step=step, **totals))
        if args.smoke or step == 1 or step % 100 == 0:
            print(json.dumps(trace[-1], allow_nan=False), flush=True)
        if step == 1 or step % 100 == 0:
            space()
    after = validate(ema, diffusion, criterion, validation, 4 if args.smoke else None)
    peak = torch.cuda.max_memory_reserved()
    curve = output / 'loss_curve.csv'
    with curve.open('w') as stream:
        writer = csv.DictWriter(stream, fieldnames=list(trace[0]))
        writer.writeheader()
        writer.writerows(trace)
    if args.smoke:
        trained = validate(model.eval(), diffusion, criterion, validation, 4)
        report = dict(before=before, after_ema=after, after_model=trained, peak_reserved_bytes=peak,
                      gate4b_before=gate_before,
                      gate4b_after=gate4b(ema, diffusion, next(iter(validation))),
                      passed=peak < 7 * 2**30 and all(np.isfinite(v) for v in trained.values()))
        save_json(output / 'completed.json', report)
        print(json.dumps(report), flush=True)
        if not report['passed']:
            raise RuntimeError('Smoke acceptance failed')
        return
    metrics = gate4b(ema, diffusion, next(iter(validation)))
    manifest = output / 'training_manifest.json'
    save_json(manifest, dict(recipe='waist_hm_v1b', steps=steps, seed=SEED,
                             base_weights_sha256=file_sha256(BASE), cache_index_sha256=file_sha256(CACHE / 'index.json'),
                             normalizer_sha256=file_sha256(NORM), loss_curve_sha256=file_sha256(curve),
                             training_noise=TRAINING_NOISE_RECIPE, model_config=model.model_config,
                             diffusion=diffusion.config(), validation=dict(before=before, after=after),
                             gate4b_before=gate_before, gate4b=metrics, peak_reserved_bytes=peak,
                             sampler_draws={'/'.join(k): v for k, v in draws.items()}))
    space(224 * 2**20)
    target = output / 'student_final.pt'
    temporary = target.with_suffix('.pending')
    torch.save(dict(format=POLICY_FORMAT, step=steps, seed=SEED, model=model.state_dict(), ema=ema.state_dict(),
                    diffusion=diffusion.config(), model_config=model.model_config,
                    normalizer_sha256=file_sha256(NORM), manifest_sha256=file_sha256(manifest)), temporary)
    temporary.replace(target)
    save_json(output / 'completed.json', dict(optimizer_steps=steps, checkpoint_sha256=file_sha256(target),
                                               manifest_sha256=file_sha256(manifest), free_bytes=space()))
    if not metrics['passed']:
        raise RuntimeError('Gate 4b failed: {}'.format(metrics))


if __name__ == '__main__':
    main()
