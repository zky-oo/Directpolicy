"""Fine-tune the v1b EMA on the clean cache with four history tokens."""
import isaacgym  # before torch
import argparse
from collections import Counter
import copy
import csv
import json

import numpy as np
import torch
from torch.utils.data import DataLoader

from eval_waist_hm import offline_command_probe
from fit_waist_hm_v1b import (
    CACHE, HERE, NORM, EMA_RATE, HeightmapDataset as V1Dataset,
    FootholdLoss, FOOT_WEIGHTS, FOOT_RAMP as V1_FOOT_RAMP,
    collate_pairs, file_sha256, gate4b, lr_factor, move, objective,
    randomize, sampling_pools, save_json, validate, POLICY_FORMAT, TRAINING_NOISE_RECIPE,
)
from heightmap_cmdcfg import Diffusion, HeightmapCommandCFGDenoiser, load_heightmap_cmdcfg_policy
from step4_support import space

BASE = HERE / 'waist_hm_v1b_weights/student_final.pt'
BASE_SHA = '156eb50b1cd9521b37671bc4c639cebb38184af364bff7fff30fc963ef404671'
OUTPUT = HERE / 'waist_hm_h4_weights'
HISTORY_WINDOW = 4
STEPS, WARMUP, ACCUMULATION = 4000, 150, 2
P_UNCOND, ADJACENT_WEIGHT = .15, .5
PEAKS = (1.5e-4, 8e-5, 4e-5)
SEED = 20261208
FOOT_RAMP = 1


def clean_index():
    index = json.loads((CACHE / 'index.json').read_text())
    kept_episodes = {key: row for key, row in index.items()
                     if not row['source_group'].startswith('hm_dagger_')}
    assert len(kept_episodes) == 202
    return kept_episodes


class HeightmapDataset(V1Dataset):
    def __init__(self, split, norm, index=None):
        super().__init__(split, norm, index=clean_index() if index is None else index)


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
            [('far_stairs', 'far_onset')] + [('far_stairs', 'far_approach')] * 2 +
            [('far_stairs', 'step1_approach'), ('far_stairs', 'climbing'),
             ('dagger', 'handoff'), ('dagger', 'climbing'),
             ('stairs25', stair_phases[slot % 2]),
             ('stairs15_20', stair_phases[(slot + 1) % 2])])


def pools_for(dataset):
    # Use the baseline phase logic, then remove far episodes from its stair pools.
    pools, pairable = sampling_pools(dataset)
    far = np.zeros(len(dataset), dtype=bool)
    bins = {phase: [] for phase in ('far_onset', 'far_approach', 'step1_approach', 'climbing')}
    start = 0
    with np.load(CACHE / 'dx_to_riser.npz') as distances:
        for row, anchors, end in zip(dataset.episodes, dataset.dataset.anchors, dataset.ends):
            if row['source_group'] == 'far_stairs':
                far[start:end] = True
                dx = distances[row['episode_id']][anchors]
                for phase, mask in zip(bins, (((anchors >= 15) & (anchors <= 75)),
                                             (dx >= .65) & (dx <= 2.2),
                                             (dx >= -.10) & (dx < .65), dx < -.10)):
                    bins[phase].extend(start + np.flatnonzero(mask))
            start = end
    pools = {tag: ids[~far[ids]] for tag, ids in pools.items()}
    pools.update({('far_stairs', phase): np.asarray(ids, dtype=np.int64)
                  for phase, ids in bins.items()})
    required = set()
    draw_report = []
    for draw in range(12):
        tags = slots(draw)
        assert len(tags) == 16
        assert all(len(pools.get(tag, ())) for tag in tags)
        assert all(not tag[0].startswith('hm_dagger_') for tag in tags)
        required.update(tags)
        pairable_slots = sum(bool(pairable[pools[tag]].any()) for tag in tags)
        assert pairable_slots >= 8
        draw_report.append(dict(draw=draw, slots=len(tags), pairable_slots=pairable_slots))
    strata = {'/'.join(tag): dict(anchors=len(pools[tag]),
                                 pairable=int(pairable[pools[tag]].sum()))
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


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--preflight', action='store_true')
    args = parser.parse_args()
    space(224 * 2**20)
    assert file_sha256(BASE) == BASE_SHA
    assert json.loads((HERE / 'gate0_heightmap_verify.json').read_text())['gate0_pass']
    norm = json.loads(NORM.read_text())
    index = clean_index()
    train = HeightmapDataset('train', norm, index)
    val = HeightmapDataset('val', norm, index)
    train_seeds = {row['terrain_seed'] for row in train.episodes}
    val_seeds = {row['terrain_seed'] for row in val.episodes}
    assert not train_seeds & val_seeds
    dataset_report = dict(total_episodes=len(index), train_episodes=len(train.episodes),
                          val_episodes=len(val.episodes), hm_dagger_episodes=0,
                          seed_overlap=len(train_seeds & val_seeds))
    pools, pairable, strata, draw_report = pools_for(train)
    print(json.dumps(dict(dataset=dataset_report, strata=strata, draws=draw_report, train_windows=len(train), val_windows=len(val))), flush=True)
    for batch in batches(pools, pairable, len(draw_report), Counter()):
        assert len(batch) == 16
        assert sum(paired for _, paired in batch) == 8
        assert all(pairable[index] for index, paired in batch if paired)
    _, indices, _ = next(iter(DataLoader(
        train, batch_sampler=batches(pools, pairable, 1, Counter()), collate_fn=collate_pairs)))
    assert len(indices) == 8
    if args.preflight:
        return

    OUTPUT.mkdir()
    torch.manual_seed(SEED)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    baseline, base_diffusion, _ = load_heightmap_cmdcfg_policy(
        BASE, NORM, 'cpu', BASE.parent / 'training_manifest.json')
    assert baseline.history_window == 10
    ema = HeightmapCommandCFGDenoiser(**dict(baseline.model_config, history_window=HISTORY_WINDOW))
    ema.load_state_dict(baseline.state_dict(), strict=True)
    assert torch.equal(ema.history_pos_embed[:, -HISTORY_WINDOW:],
                       baseline.history_pos_embed[:, -HISTORY_WINDOW:])
    del baseline
    ema.cuda().eval().requires_grad_(False)
    diffusion = Diffusion(torch.device('cuda'), **base_diffusion.config())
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
                    total, terms = objective(model, diffusion, criterion, batch,
                                             V1_FOOT_RAMP if step >= FOOT_RAMP else 0,
                                             indices, following)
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
    save_json(manifest, dict(recipe='waist_hm_h4', dataset=dataset_report, steps=STEPS, seed=SEED,
                            warmup=WARMUP, accumulation=ACCUMULATION, ema_rate=EMA_RATE,
                            p_uncond=P_UNCOND, adjacent_weight=ADJACENT_WEIGHT, foothold_weights=FOOT_WEIGHTS,
                            foothold_ramp_steps=FOOT_RAMP, peak_learning_rates=PEAKS, cosine_end_factor=.15,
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
