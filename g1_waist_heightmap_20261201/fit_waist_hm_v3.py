"""Step 4B-v3 onset, history regularization, and foothold fine-tuning."""
import isaacgym  # before torch
import argparse
from collections import Counter, defaultdict
import copy
import csv
import json

import h5py
import numpy as np
import torch
from torch.utils.data import DataLoader

from eval_waist_hm import offline_command_probe
from fit_waist_hm_v2 import BASE, BASE_SHA, HeightmapDataset as V2Dataset
from foothold_loss import masked_mean
from fit_waist_hm_v1b import (
    CACHE, HERE, NORM, EMA_RATE, LossModel, adjacent_loss, losses, training_noise,
    FootholdLoss, collate_pairs, file_sha256, gate4b, lr_factor, move,
    randomize, sampling_pools, save_json, POLICY_FORMAT, TRAINING_NOISE_RECIPE,
)
from heightmap_cmdcfg import load_heightmap_cmdcfg_policy
from step4_support import space
from waist_training_common import stair_phases

OUTPUT = HERE / 'waist_hm_v3_weights'
STEPS, WARMUP, ACCUMULATION = 3000, 150, 2
P_UNCOND, ADJACENT_WEIGHT = .15, .5
PEAKS = (1e-4, 4e-5, 2e-5)
SEED = 20261207


FOOT_RAMP = 1
FOOT_WEIGHTS = dict(L_foot_pos=.35, L_swing_clear=15., L_stance_z=3., L_edge=10.)
LEG_WEIGHT = .35


class HeightmapDataset(V2Dataset):
    def __init__(self, split, norm):
        super().__init__(split, norm)
        self.is_climb = np.zeros(len(self), dtype=bool)
        self.is_far_onset = np.zeros(len(self), dtype=bool)
        start = 0
        with np.load(CACHE / 'dx_to_riser.npz', allow_pickle=False) as distances:
            for row, anchors, end in zip(self.episodes, self.dataset.anchors, self.ends):
                dx = distances[row['episode_id']][anchors]
                if row['terrain'] == 'stairs_up':
                    self.is_climb[start:end] = (dx < .65) | np.isnan(dx)
                if row['source_group'] in ('far_stairs', 'hm_dagger_far'):
                    self.is_far_onset[start:end] = (anchors >= 15) & (anchors <= 75)
                start = end

    def add_map(self, sample, index):
        sample = super().add_map(sample, index)
        sample['is_climb'] = bool(self.is_climb[index])
        sample['is_far_onset'] = bool(self.is_far_onset[index])
        return sample


def slots(slot):
    active = ('onset', 'start', 'walk')
    stand = ('first_stand', 'stop', 'settled')
    turns = ('inplace_left', 'inplace_right')
    phases = ('step1_approach', 'climbing')
    return [
        ('forward', active[slot % 3]),
        ('forward', stand[slot % 3]),
        (turns[slot % 2], active[(slot // 2) % 3]),
        (turns[(slot + 1) % 2], stand[(slot // 2) % 3]),
        ('walk_turn_left', active[slot % 3]),
        ('walk_turn_right', active[(slot + 1) % 3]),
        ('far_stairs', 'far_onset'),
        ('hm_dagger_far', 'far_onset'),
        ('far_stairs', 'far_steady'),
        ('far_stairs', phases[slot % 2]),
        ('hm_dagger_far', 'handoff_or_climb'),
        ('hm_dagger_std', 'handoff_or_climb'),
        ('dagger', 'handoff'),
        ('dagger', 'climbing'),
        ('stairs25', phases[slot % 2]),
        ('stairs15_20', phases[(slot + 1) % 2]),
    ]


def pools_for(dataset):
    pools, pairable = sampling_pools(dataset)
    # Keep paired windows on the same side of the climbing regime boundary.
    pairable[:-1] &= dataset.is_climb[:-1] == dataset.is_climb[1:]
    excluded = np.zeros(len(dataset), dtype=bool)
    added = defaultdict(list)
    start = 0
    with np.load(CACHE / 'dx_to_riser.npz', allow_pickle=False) as distances:
        for row, anchors, end in zip(dataset.episodes, dataset.dataset.anchors, dataset.ends):
            group = row['source_group']
            if group == 'far_stairs' or group.startswith('hm_dagger_'):
                excluded[start:end] = True
                if group in ('hm_dagger_far', 'hm_dagger_std'):
                    with h5py.File(row['h5_path'], 'r') as h5:
                        handoff = h5['dagger_handoff_valid'][:][anchors].astype(bool)
                        phases = np.asarray(list(stair_phases(h5, anchors)))
                    preferred = handoff | np.isin(phases, ('step1_approach', 'climbing'))
                    added[group, 'handoff_or_climb'].extend(start + np.flatnonzero(preferred))
                if group in ('far_stairs', 'hm_dagger_far'):
                    added[group, 'far_onset'].extend(start + np.flatnonzero((anchors >= 15) & (anchors <= 75)))
                    if group == 'far_stairs':
                        dx = distances[row['episode_id']][anchors]
                        steady = (dx >= .65) & (dx <= 2.20) & (anchors > 75)
                        added[group, 'far_steady'].extend(start + np.flatnonzero(steady))
                        added[group, 'step1_approach'].extend(start + np.flatnonzero((dx >= -.10) & (dx < .65)))
                        added[group, 'climbing'].extend(start + np.flatnonzero(dx < -.10))
            start = end
    pools = {tag: indices[~excluded[indices]] for tag, indices in pools.items()}
    pools.update({tag: np.asarray(indices, dtype=np.int64) for tag, indices in added.items()})
    required = set()
    draw_report = []
    for slot in range(36):
        tags = slots(slot)
        assert len(tags) == 16
        assert not any(tag[0] == 'hm_dagger_flat' for tag in tags)
        for tag in tags:
            if not len(pools.get(tag, ())):
                raise ValueError('Empty training stratum at draw {}: {}'.format(slot, tag))
            required.add(tag)
        pairable_slots = int(sum(pairable[pools[tag]].any() for tag in tags))
        draw_report.append(dict(draw=slot, slots=len(tags), pairable_slots=pairable_slots))
        if pairable_slots < 8:
            raise ValueError('Fewer than 8 adjacent pairs at draw {}'.format(slot))
    report = {'/'.join(tag): dict(anchors=len(pools[tag]), pairable=int(pairable[pools[tag]].sum()))
              for tag in sorted(required)}
    return pools, pairable, report, draw_report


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


def stair_history_reg(batch, indices, following, draws=None):
    state = batch['obs']['state']
    if draws is None:
        draws = torch.rand(len(state), device=state.device)
    noisy = batch['is_climb'] & (draws < .25)
    replaced = batch['is_climb'] & (draws >= .25) & (draws < .50)
    for data, noise_mask, replace_mask in (
            (batch, noisy, replaced), (following, noisy[indices], replaced[indices])):
        history = data['obs']['state']
        older = history[:, :8]
        oldest_recent = history[:, 8:9]
        noisy_frames = older + torch.randn_like(older) * .08
        replacement = oldest_recent.expand_as(older) + torch.randn_like(older) * .04
        older.copy_(torch.where(noise_mask[:, None, None], noisy_frames,
                                torch.where(replace_mask[:, None, None], replacement, older)))


def verify_history_reg():
    current = torch.arange(40, dtype=torch.float32).reshape(4, 10, 1)
    indices = torch.tensor([2, 0, 3])
    following = current[indices].clone() + 100
    flags = torch.tensor([True, True, True, False])
    batch = dict(obs=dict(state=current.clone()), is_climb=flags)
    next_batch = dict(obs=dict(state=following.clone()), is_climb=flags[indices])
    stair_history_reg(batch, indices, next_batch, torch.tensor([.10, .60, .40, .10]))
    for original, data, changed in (
            (current, batch, [True, False, True, False]),
            (following, next_batch, [True, True, False])):
        result = data['obs']['state']
        assert torch.equal(result[:, 8:], original[:, 8:])
        assert torch.equal((result[:, :8] != original[:, :8]).any(dim=1).flatten(),
                           torch.tensor(changed))


class LegLossModel(LossModel):
    def __call__(self, obs, a, s, at, st, depth_condition=None):
        result = super().__call__(obs, a, s, at, st, depth_condition)
        if depth_condition is None:
            self.predicted_action = result[0]
        return result


def objective_v3(model, diffusion, criterion, batch, step, indices=None, following=None):
    adapter = LegLossModel(model)
    noise = training_noise(batch, diffusion)
    base, terms = losses(adapter, diffusion, batch, noise)
    with torch.autocast(device_type='cuda', enabled=False):
        # policy.losses predicts the clean normalized action directly.
        error = adapter.predicted_action[..., :12].float() - batch['action'][..., :12].float()
        leg = masked_mean(error.square().mean(dim=(-2, -1)), batch['is_climb'] | batch['is_far_onset'])
        foot = criterion(adapter.predicted_state.float(), batch['future_state'], batch['height_scan'])
    geometry = sum(FOOT_WEIGHTS[key] * value for key, value in foot.items())
    alpha = .25 + .75 * diffusion.alpha_bar[noise[1]].mean()
    adj = base.new_zeros(()) if indices is None else adjacent_loss(
        adapter, diffusion, batch, indices, following)[0]
    total = base + LEG_WEIGHT * leg + ADJACENT_WEIGHT * adj + min(1., step / FOOT_RAMP) * alpha * geometry
    return total, dict(total=total, diffusion=base, leg_action_mse=leg,
                       adjacent=adj, foothold=geometry, **terms, **foot)


@torch.no_grad()
def validate(model, diffusion, criterion, loader):
    totals = Counter()
    count = 0
    with torch.random.fork_rng(devices=[torch.cuda.current_device()]):
        torch.manual_seed(20261204)
        for raw in loader:
            batch = move(raw)
            size = len(batch['action'])
            _, terms = objective_v3(model, diffusion, criterion, batch, FOOT_RAMP)
            totals.update({key: value.item() * size for key, value in terms.items()})
            count += size
    return {key: value / count for key, value in totals.items()}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--preflight', action='store_true')
    args = parser.parse_args()
    space(224 * 2**20)
    assert file_sha256(BASE) == BASE_SHA
    assert json.loads((HERE / 'gate0_heightmap_verify.json').read_text())['gate0_pass']
    norm = json.loads(NORM.read_text())
    train = HeightmapDataset('train', norm)
    val = HeightmapDataset('val', norm)
    pools, pairable, strata, draw_report = pools_for(train)
    print(json.dumps(dict(strata=strata, draws=draw_report, train_windows=len(train), val_windows=len(val))), flush=True)
    for batch in batches(pools, pairable, len(draw_report), Counter()):
        assert len(batch) == 16
        assert sum(paired for _, paired in batch) == 8
        assert all(pairable[index] for index, paired in batch if paired)
    verify_history_reg()
    preflight_samples = next(iter(DataLoader(
        train, batch_sampler=batches(pools, pairable, 1, Counter()), collate_fn=collate_pairs)))
    current, indices, following = preflight_samples
    assert torch.equal(current['is_climb'][indices], following['is_climb'])
    assert current['is_far_onset'].dtype == following['is_far_onset'].dtype == torch.bool
    print('History regularization and paired regime collation passed', flush=True)
    if args.preflight:
        return

    OUTPUT.mkdir()
    torch.manual_seed(SEED)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    ema, diffusion, _ = load_heightmap_cmdcfg_policy(
        BASE, NORM, 'cuda', BASE.parent / 'training_manifest.json')
    model = copy.deepcopy(ema).train().requires_grad_(True)
    criterion = FootholdLoss(norm).cuda()
    groups = [[], [], []]
    for name, parameter in model.named_parameters():
        index = (0 if name.startswith(('heightmap_encoder.', 'history_pos_embed'))
                 else 1 if name.startswith('proprio_null.') else 2)
        groups[index].append(parameter)
    assert all(groups)
    optimizer = torch.optim.AdamW([dict(params=group) for group in groups], weight_decay=1e-4)

    draws = Counter()
    loader = DataLoader(train, batch_sampler=batches(pools, pairable, STEPS * ACCUMULATION, draws),
                        collate_fn=collate_pairs, num_workers=2, pin_memory=True)
    options = dict(num_workers=2, pin_memory=True)
    train_eval_plan = list(batches(pools, pairable, 60, Counter(), seed=SEED + 1, paired=False))
    train_eval = DataLoader(train, batch_sampler=train_eval_plan, **options)
    validation = DataLoader(val, batch_size=16, **options)

    def metrics(model):
        return dict(train=validate(model, diffusion, criterion, train_eval),
                    val=validate(model, diffusion, criterion, validation))

    before = metrics(ema)
    gate_before = gate4b(ema, diffusion, next(iter(validation)))
    print(json.dumps(dict(before=before, gate4b_before=gate_before)), flush=True)
    iterator = iter(loader)
    curve = OUTPUT / 'loss_curve.csv'
    with curve.open('x') as stream:
        for step in range(1, STEPS + 1):
            factor = lr_factor(step, WARMUP, STEPS, .15)
            for group, peak in zip(optimizer.param_groups, PEAKS):
                group['lr'] = peak * factor
            optimizer.zero_grad(set_to_none=True)
            totals = Counter()
            for _ in range(ACCUMULATION):
                raw, indices, following = next(iterator)
                assert len(indices) == 8
                batch, following, indices = move(raw), move(following), indices.cuda()
                stair_history_reg(batch, indices, following)
                valid = torch.rand(len(batch['action']), device='cuda') >= P_UNCOND
                for data, command_valid in ((batch, valid), (following, valid[indices])):
                    obs = data['obs']
                    obs['command_valid'] = command_valid[:, None].expand_as(obs['base_velocity_valid'])
                    obs['heightmap'] = randomize(obs['heightmap'])
                with torch.autocast(device_type='cuda', dtype=torch.bfloat16):
                    total, terms = objective_v3(model, diffusion, criterion, batch,
                                                step, indices, following)
                if not torch.isfinite(total):
                    raise RuntimeError('Nonfinite loss at step {}'.format(step))
                (total / ACCUMULATION).backward()
                totals.update({key: value.item() / ACCUMULATION for key, value in terms.items()})
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1., error_if_nonfinite=True)
            optimizer.step()
            with torch.no_grad():
                torch._foreach_lerp_(list(ema.parameters()), list(model.parameters()), 1. - EMA_RATE)
            trace = dict(step=step, **totals)
            if step == 1:
                writer = csv.DictWriter(stream, fieldnames=list(trace))
                writer.writeheader()
            writer.writerow(trace)
            space(report=step == 1 or step % 100 == 0)
            if step == 1 or step % 100 == 0:
                stream.flush()
                print(json.dumps(trace, allow_nan=False), flush=True)
    after = metrics(ema)
    gate = gate4b(ema, diffusion, next(iter(validation)))
    expected_draws = Counter(tag for draw in range(STEPS * ACCUMULATION) for tag in slots(draw))
    assert draws == expected_draws
    manifest = OUTPUT / 'training_manifest.json'
    save_json(manifest, dict(recipe='waist_hm_v3', steps=STEPS, seed=SEED,
                            warmup=WARMUP, accumulation=ACCUMULATION, ema_rate=EMA_RATE,
                            p_uncond=P_UNCOND, adjacent_weight=ADJACENT_WEIGHT, foothold_weights=FOOT_WEIGHTS,
                            foothold_ramp_steps=FOOT_RAMP, leg_action_weight=LEG_WEIGHT,
                            stair_history_reg=dict(p_noise=.25, p_replace=.25, noise_std=.08, replacement_std=.04), peak_learning_rates=PEAKS, cosine_end_factor=.15,
                            base_weights_sha256=BASE_SHA, cache_index_sha256=file_sha256(CACHE / 'index.json'),
                            normalizer_sha256=file_sha256(NORM), loss_curve_sha256=file_sha256(curve),
                            training_noise=TRAINING_NOISE_RECIPE, model_config=model.model_config,
                            diffusion=diffusion.config(), losses=dict(before=before, after=after),
                            gate4b_before=gate_before, gate4b=gate,
                            peak_reserved_bytes=torch.cuda.max_memory_reserved(), strata=strata, preflight_draws=draw_report,
                            sampler_draws={'/'.join(k): v for k, v in draws.items()}))
    space(224 * 2**20)
    target = OUTPUT / 'student_final.pt'
    temporary = target.with_suffix('.pending')
    torch.save(dict(format=POLICY_FORMAT, step=STEPS, seed=SEED, model=model.state_dict(), ema=ema.state_dict(),
                    diffusion=diffusion.config(), model_config=model.model_config,
                    normalizer_sha256=file_sha256(NORM), manifest_sha256=file_sha256(manifest)), temporary)
    temporary.replace(target)
    del model, optimizer, ema
    torch.cuda.empty_cache()
    probe = offline_command_probe(target, manifest, dataset_class=HeightmapDataset)
    save_json(OUTPUT / 'standing_command_probe.json', probe)
    report = dict(optimizer_steps=STEPS, checkpoint_sha256=file_sha256(target),
                  manifest_sha256=file_sha256(manifest), gate4b=gate, standing_command_probe=probe,
                  losses=dict(before=before, after=after), free_bytes=space(),
                  passed=gate['passed'] and probe['passed'])
    save_json(OUTPUT / 'completed.json', report)
    print(json.dumps(report), flush=True)
    if not report['passed']:
        raise RuntimeError('Gate 4B or standing command probe failed')


if __name__ == '__main__':
    main()
