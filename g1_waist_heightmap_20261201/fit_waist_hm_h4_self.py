"""Fine-tune the four-frame waist EMA on the clean and elite student caches."""
import isaacgym
import inspect
import json

import h5py
import numpy as np
import torch

import fit_waist_hm_h4 as h4
from eval_waist_hm import offline_command_probe, patch
from run_waist_h4_self_collection import CACHE, SUMMARY, gpu

BASE = h4.OUTPUT / 'student_final.pt'
BASE_SHA = 'e821ebfadc19dba3272c8bf5b4ad1d2481bc10bc8d39e698985b682e64de6a64'
OUTPUT = h4.HERE / 'waist_hm_h4_self_weights'
STEPS, WARMUP = 2000, 100
PEAKS = (6e-5, 4e-5, 1.5e-5)


def clean_index():
    baseline = h4.clean_index()
    assert all(not eid.startswith('hm_dagger_') and
               not row['source_group'].startswith('hm_dagger_') for eid, row in baseline.items())
    report = json.loads(SUMMARY.read_text())
    assert report['passed'] and report['status'] == 'passed'
    elite = json.loads((CACHE / 'index.json').read_text())
    assert len(elite) == report['kept_episodes'] and not baseline.keys() & elite.keys()
    with np.load(CACHE / 'train_window_valid.npz') as masks:
        assert set(masks.files) == set(elite)
        for eid, row in elite.items():
            with h5py.File(row['h5_path'], 'r') as episode:
                np.testing.assert_array_equal(episode['train_window_valid'][:], masks[eid])
    return dict(baseline, **elite)


class HeightmapDataset(h4.V1Dataset):
    def __init__(self, split, norm, index):
        self.EXPECTED_EPISODES = len(index)
        super().__init__(split, norm, index=index)


def slots(draw):
    original = h4.slots(draw)
    return original[:7] + [
        ('far_stairs', 'far_onset'),
        ('far_stairs', 'far_approach'),
        ('far_stairs', ('step1_approach', 'climbing')[draw % 2]),
        ('dagger', ('handoff', 'climbing')[draw % 2]),
        *original[-2:],
        ('self_far', 'L6_L7') if draw % 3 != 2 else ('self_far', 'all'),
        ('self_far', 'all'),
        ('self_std', 'all'),
    ]


def pools_for(dataset):
    clean = h4.HeightmapDataset('train', dataset.dataset.normalizer)
    pools, base_pairable, _, _ = h4.pools_for(clean)
    assert [r['episode_id'] for r in clean.episodes] == [
        r['episode_id'] for r in dataset.episodes[:len(clean.episodes)]]
    assert dataset.ends[len(clean.episodes)-1] == len(clean)
    pairable = np.zeros(len(dataset), dtype=bool)
    pairable[:len(clean)] = base_pairable
    elite = {('self_far', 'all'): [], ('self_far', 'L6_L7'): [], ('self_std', 'all'): []}
    start = len(clean)
    with np.load(CACHE / 'train_window_valid.npz') as masks:
        for row, anchors, end in list(zip(dataset.episodes, dataset.dataset.anchors,
                                           dataset.ends))[len(clean.episodes):]:
            assert np.array_equal(np.flatnonzero(masks[row['episode_id']]), anchors)
            with h5py.File(row['path'], 'r') as episode:
                cmd = episode['command'][:, :3]
            pairable[start:end-1] = (np.diff(anchors) == 1) & np.all(
                cmd[anchors[:-1]] == cmd[anchors[1:]], axis=1)
            offsets = list(range(start, end))
            group = row['source_group']
            elite[group, 'all'].extend(offsets)
            if group == 'self_far' and row['terrain_level'] in (6, 7):
                elite[group, 'L6_L7'].extend(offsets)
            start = end
    # L6/L7 representation may be entirely in self_std. In that case both
    # far slots use the available far elites.
    if not elite['self_far', 'L6_L7']:
        print('No far L6/L7 elites. Far slots use all qualified far episodes.', flush=True)
        elite['self_far', 'L6_L7'] = elite['self_far', 'all']
    pools.update({key: np.asarray(value, dtype=np.int64) for key, value in elite.items()})
    strata = {}
    draws = []
    for draw in range(12):
        tags = slots(draw)
        assert len(tags) == 16
        pair_slots = sum(bool(pairable[pools[tag]].any()) for tag in tags)
        assert all(len(pools[tag]) for tag in tags) and pair_slots >= 8
        draws.append(dict(draw=draw, slots=len(tags), pairable_slots=pair_slots))
        for tag in tags:
            strata['/'.join(tag)] = dict(anchors=len(pools[tag]), pairable=int(pairable[pools[tag]].sum()))
    return pools, pairable, strata, draws


@torch.inference_mode()
def invariance(model, diffusion, raw):
    from heightmap_cmdcfg import TwoPassHeightmapCmdCFG
    batch = h4.move(raw)
    obs = batch['obs']
    rng = torch.Generator(device='cuda').manual_seed(804)
    changed = dict(obs)
    for key in ('state', 'command', 'base_velocity_valid', 'upper_reference'):
        changed[key] = obs[key].clone()
        value = changed[key][:, :6]
        if value.dtype == torch.bool:
            value.logical_not_()
        else:
            value.copy_(torch.randn(value.shape, device=value.device, generator=rng) * 1e6)
    a = torch.randn(batch['action'].shape, device='cuda', generator=rng)
    s = torch.randn((*a.shape[:2], model.state_in.in_features), device='cuda', generator=rng)
    t = torch.full(a.shape[:2], 49, dtype=torch.long, device='cuda')
    flags = (torch.arange(10, device='cuda') % 2 == 0).expand(a.shape[0], -1)
    flipped = flags.clone()
    flipped[:, :6] = ~flipped[:, :6]
    direct = []
    for first, second in ((obs, changed), (dict(obs, command_valid=flags), dict(changed, command_valid=flipped))):
        direct.append([float((x-y).abs().max()) for x, y in
                       zip(model(first, a, s, t, t), model(second, a, s, t, t))])
    guided = TwoPassHeightmapCmdCFG(model, diffusion, 'cfg_step2', 1.2).cuda().eval()
    two_pass = [float((x-y).abs().max()) for x, y in
                zip(guided.denoise(obs, a, s), guided.denoise(changed, a, s))]
    maximum = max(two_pass + [delta for group in direct for delta in group])
    return dict(diff=maximum, direct=direct, two_pass=two_pass, passed=maximum == 0.0)


def main():
    gpu()
    scope = dict(vars(h4), BASE=BASE, BASE_SHA=BASE_SHA, OUTPUT=OUTPUT, STEPS=STEPS,
                 WARMUP=WARMUP, PEAKS=PEAKS, clean_index=clean_index, slots=slots,
                 HeightmapDataset=HeightmapDataset, pools_for=pools_for, invariance=invariance,
                 offline_command_probe=lambda target, manifest, **_: offline_command_probe(
                     target, manifest, dataset_class=h4.HeightmapDataset),
                 SELF_CACHE=CACHE)
    # Execute the existing optimizer, loss, EMA and validation loops verbatim.
    exec(compile(inspect.getsource(h4.batches), __file__, 'exec'), scope)
    source = inspect.getsource(h4.main)
    source = patch(source, "    assert baseline.history_window == 10", "    assert baseline.history_window == 4")
    source = patch(source, "else 1 if name.startswith('proprio_null.') else 2)",
                   "else 1 if name.startswith(('proprio.', 'proprio_null.', 'upper_reference.')) else 2)")
    source = patch(source, "    gate = gate4b(ema, diffusion, next(iter(validation)))",
                   "    fixture = next(iter(validation))\n    gate = gate4b(ema, diffusion, fixture)\n"
                   "    history_check = invariance(ema, diffusion, fixture)")
    source = patch(source, "recipe='waist_hm_h4'", "recipe='waist_hm_h4_self'")
    source = patch(source, "                            gate4b_before=gate_before, gate4b=gate,",
                   "                            gate4b_before=gate_before, gate4b=gate,\n"
                   "                            oldest6_invariance=history_check,\n"
                   "                            self_cache_index_sha256=file_sha256(SELF_CACHE / 'index.json'),")
    source = patch(source, "    report = dict(optimizer_steps=STEPS, checkpoint_sha256=file_sha256(target),",
                   "    diag = probe['variants']['cfg_step2_s1.2']\n"
                   "    cmd_cos = diag['cond_minus_null_cosine']\n"
                   "    gate.update(cmd_cos=cmd_cos, null_indep=diag['null_independence'],\n"
                   "                scale_one_parity=max(gate['scale_one_parity'], diag['scale_one_parity']))\n"
                   "    gate['passed'] = (gate['passed'] and cmd_cos is not None and cmd_cos > .50\n"
                   "                      and gate['null_indep'] == 0. and gate['scale_one_parity'] <= 1e-5)\n"
                   "    report = dict(optimizer_steps=STEPS, checkpoint_sha256=file_sha256(target),\n"
                   "                  oldest6_invariance=history_check,")
    source = patch(source, "passed=gate['passed'] and probe['passed'])",
                   "passed=gate['passed'] and history_check['passed'])")
    source = patch(source, "Gate 4B or standing command probe failed", "Gate 4B or oldest-six-frame invariance failed")
    exec(compile(source, __file__, 'exec'), scope)
    scope['main']()


if __name__ == '__main__':
    main()

