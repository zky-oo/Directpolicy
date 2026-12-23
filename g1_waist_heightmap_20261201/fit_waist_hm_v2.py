"""Fine-tune the waist heightmap student on the audited Step 4A windows."""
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

from eval_waist_hm import offline_command_probe, paper
from fit_waist_hm_v1b import (
    CACHE, HERE, NORM, FOOT_WEIGHTS, EMA_RATE, HeightmapDataset as V1Dataset,
    FootholdLoss, collate_pairs, file_sha256, gate4b, lr_factor, move, objective,
    randomize, sampling_pools, save_json, validate, POLICY_FORMAT, TRAINING_NOISE_RECIPE,
)
from heightmap_cmdcfg import load_heightmap_cmdcfg_policy
from step4_support import space
from waist_training_common import stair_phases

BASE = HERE / 'waist_hm_v1b_weights/student_final.pt'
BASE_SHA = '156eb50b1cd9521b37671bc4c639cebb38184af364bff7fff30fc963ef404671'
SUMMARY = HERE / 'hm_dagger_collection_summary.json'
OUTPUT = HERE / 'waist_hm_v2_weights'
STEPS, WARMUP, ACCUMULATION = 3000, 150, 2
P_UNCOND, ADJACENT_WEIGHT = .15, .5
PEAKS = (8e-5, 8e-5, 3.5e-5)
SEED = 20261205
FLAT_PROFILES = tuple(paper.PROFILES)


class HeightmapDataset(V1Dataset):
    def __init__(self, split, norm):
        report = json.loads(SUMMARY.read_text())
        assert report['passed'] and report['cache_episodes'] == 202 + report['qualified']
        self.EXPECTED_EPISODES = report['cache_episodes']
        super().__init__(split, norm)


def slots(slot):
    active = ('onset', 'start', 'walk')
    stand = ('first_stand', 'stop', 'settled')
    phases = ('step1_approach', 'climbing')
    return (
        [('hm_dagger_flat', FLAT_PROFILES[(2 * slot + i) % 6]) for i in range(2)] +
        [('hm_dagger_far', 'far_approach')] * 2 +
        [('hm_dagger_far', 'handoff_or_climb')] * 2 +
        [('hm_dagger_std', 'handoff_or_climb')] * 2 +
        [('far_stairs', 'far_approach'),
         ('far_stairs', phases[slot % 2]),
         ('stairs25', phases[slot % 2]),
         ('stairs15_20', phases[(slot + 1) % 2]),
         ('forward', active[slot % 3]),
         ('forward', stand[slot % 3]),
         (('inplace_left', 'inplace_right')[slot % 2], (active + stand)[(slot // 2) % 6]),
         (('walk_turn_left', 'walk_turn_right')[slot % 2], active[slot % 3])])


def pools_for(dataset):
    pools, pairable = sampling_pools(dataset)
    excluded = np.zeros(len(dataset), dtype=bool)
    added = defaultdict(list)
    start = 0
    with np.load(CACHE / 'dx_to_riser.npz', allow_pickle=False) as distances:
        for row, anchors, end in zip(dataset.episodes, dataset.dataset.anchors, dataset.ends):
            group = row['source_group']
            if group == 'far_stairs' or group.startswith('hm_dagger_'):
                excluded[start:end] = True
                with h5py.File(row['h5_path'], 'r') as h5:
                    if group == 'hm_dagger_flat':
                        profile = h5.attrs['profile']
                        assert profile in FLAT_PROFILES
                        added[group, profile].extend(range(start, end))
                    if group in ('hm_dagger_far', 'hm_dagger_std'):
                        handoff = h5['dagger_handoff_valid'][:][anchors].astype(bool)
                        phases = np.asarray(list(stair_phases(h5, anchors)))
                        preferred = handoff | np.isin(phases, ('step1_approach', 'climbing'))
                        added[group, 'handoff_or_climb'].extend(start + np.flatnonzero(preferred))
                if group in ('far_stairs', 'hm_dagger_far'):
                    dx = distances[row['episode_id']][anchors]
                    added[group, 'far_approach'].extend(start + np.flatnonzero((dx >= .65) & (dx <= 2.2)))
                    if group == 'far_stairs':
                        added[group, 'step1_approach'].extend(start + np.flatnonzero((dx >= -.10) & (dx < .65)))
                        added[group, 'climbing'].extend(start + np.flatnonzero(dx < -.10))
            start = end
    pools = {tag: indices[~excluded[indices]] for tag, indices in pools.items()}
    pools.update({tag: np.asarray(indices, dtype=np.int64) for tag, indices in added.items()})
    required = set()
    for slot in range(12):
        tags = slots(slot)
        assert len(tags) == 16
        for tag in tags:
            if not len(pools.get(tag, ())):
                raise ValueError('Empty training stratum at draw {}: {}'.format(slot, tag))
            required.add(tag)
        if sum(pairable[pools[tag]].any() for tag in tags) < 8:
            raise ValueError('Fewer than 8 adjacent pairs at draw {}'.format(slot))
    report = {'/'.join(tag): dict(anchors=len(pools[tag]), pairable=int(pairable[pools[tag]].sum()))
              for tag in sorted(required)}
    return pools, pairable, report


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
    pools, pairable, strata = pools_for(train)
    print(json.dumps(dict(strata=strata, train_windows=len(train), val_windows=len(val))), flush=True)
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
                valid = torch.rand(len(batch['action']), device='cuda') >= P_UNCOND
                for data, command_valid in ((batch, valid), (following, valid[indices])):
                    obs = data['obs']
                    obs['command_valid'] = command_valid[:, None].expand_as(obs['base_velocity_valid'])
                    obs['heightmap'] = randomize(obs['heightmap'])
                with torch.autocast(device_type='cuda', dtype=torch.bfloat16):
                    total, terms = objective(model, diffusion, criterion, batch, step, indices, following)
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
    flat_draws = [draws['hm_dagger_flat', profile] for profile in FLAT_PROFILES]
    assert flat_draws == [2000] * 6 and sum(draws.values()) == 16 * STEPS * ACCUMULATION
    manifest = OUTPUT / 'training_manifest.json'
    save_json(manifest, dict(recipe='waist_hm_v2', steps=STEPS, seed=SEED,
                            warmup=WARMUP, accumulation=ACCUMULATION, ema_rate=EMA_RATE,
                            p_uncond=P_UNCOND, adjacent_weight=ADJACENT_WEIGHT, foothold_weights=FOOT_WEIGHTS,
                            peak_learning_rates=PEAKS, cosine_end_factor=.15,
                            base_weights_sha256=BASE_SHA, cache_index_sha256=file_sha256(CACHE / 'index.json'),
                            normalizer_sha256=file_sha256(NORM), loss_curve_sha256=file_sha256(curve),
                            training_noise=TRAINING_NOISE_RECIPE, model_config=model.model_config,
                            diffusion=diffusion.config(), losses=dict(before=before, after=after),
                            gate4b_before=gate_before, gate4b=gate,
                            peak_reserved_bytes=torch.cuda.max_memory_reserved(), strata=strata,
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
