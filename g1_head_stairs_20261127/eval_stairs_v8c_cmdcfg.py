"""Run the historical knee-lift and matched standing breakaway probes on EMA weights."""
import argparse
import json

import h5py
import numpy as np
import torch

from checkpoint_io import file_sha256, load_policy
from cmdcfg_v2 import CommandCFGDenoiser, TwoPassCmdCFGv2, load_cmdcfg_policy, with_command_valid
from eval_stairs_v8_cmdcfg import HOLE_SEED, NOISE_SEED, PHASES, gate_inputs
from eval_stairs_v8b_cmdcfg import THRESHOLDS, finished_weights as finished_v8b
from fit_head_stairs_v8_cmdcfg import noise
from fit_head_stairs_v8c_cmdcfg import BASE, BASE_SHA, HERE, NORM, OUTPUT, ROOT, check_disk, save_json, windows

GATE = OUTPUT / 'knee_lift_gate.json'
BREAKAWAY_GATE = OUTPUT / 'standing_breakaway_gate.json'
VARIANTS = {'off': ('off', 1.), 'cfg_step2_s1.3': ('cfg_step2', 1.3), 'cfg_both_s1.3': ('cfg_both', 1.3)}
DEVICE = 'cuda'
ATOL = 2e-5


def finished_weights():
    marker = json.loads((OUTPUT / 'completed.json').read_text())
    manifest = OUTPUT / marker['training_manifest']
    checkpoint = OUTPUT / 'student_final.pt'
    pin = marker['checkpoint_sha256']
    if file_sha256(manifest) != marker['manifest_sha256'] or file_sha256(checkpoint) != pin:
        raise ValueError('Stage 6A-fix checkpoint or manifest hash mismatch')
    return checkpoint, manifest, pin


def probe(sampler, inputs, inputs_noise, stats, conditioned):
    mean, std = (np.asarray(stats['action'][key], np.float32) for key in ('mean', 'std'))
    result, baseline = {}, {}
    for scene, obs in inputs.items():
        invalid = obs['depth_valid'] <= .5
        if not torch.all(obs['depth'][invalid] == 1.):
            raise ValueError(f'Invalid Gate 4 hole fill: {scene}')
        action, _ = sampler.denoise(with_command_valid(obs, True) if conditioned else obs, *inputs_noise)
        knees = (action.cpu().numpy() * std + mean)[..., [3, 9]]
        result[scene] = {}
        for horizon in (20, 4, 1):
            peaks = knees[:, :horizon].max(axis=1)
            dominant = peaks.max(axis=1)
            if scene == 'flat':
                baseline[horizon] = dominant
            delta = dominant - baseline[horizon]
            result[scene][f'horizon_{horizon}'] = dict(
                kn_mean_rad=float(dominant.mean()), kn_by_phase_rad=dominant.tolist(),
                kn_by_leg_by_phase_rad=peaks.tolist(), d_kn_rad=float(delta.mean()),
                d_kn_by_phase_rad=delta.tolist(),
            )
    return result


def max_difference(a, b):
    return max((x - y).abs().max().item() for x, y in zip(a, b))


@torch.inference_mode()
def knee_lift():
    checkpoint, manifest, pin = finished_weights()
    if file_sha256(BASE) != BASE_SHA:
        raise ValueError('v6 Gate 4 checkpoint hash mismatch')
    inputs, stats, metadata = gate_inputs(DEVICE)
    inputs_noise = noise(len(PHASES), DEVICE, torch.Generator(device=DEVICE).manual_seed(NOISE_SEED))
    assert metadata['hole_seed'] == HOLE_SEED and metadata['noise_seed'] == NOISE_SEED
    base, diffusion, _ = load_policy(BASE, NORM, DEVICE, BASE.parent / 'training_manifest.json')
    baseline = TwoPassCmdCFGv2(base, diffusion).to(DEVICE).eval()
    results = {'v6': probe(baseline, inputs, inputs_noise, stats, False)}
    del baseline, base
    model, diffusion, _ = load_cmdcfg_policy(checkpoint, NORM, DEVICE, manifest)
    off = TwoPassCmdCFGv2(model, diffusion).to(DEVICE).eval()
    unit_error = {}
    for name, (mode, scale) in VARIANTS.items():
        sampler = TwoPassCmdCFGv2(model, diffusion, mode, scale).to(DEVICE).eval()
        results[name] = probe(sampler, inputs, inputs_noise, stats, True)
        if mode != 'off':
            unit = TwoPassCmdCFGv2(model, diffusion, mode, 1.).to(DEVICE).eval()
            unit_error[name] = {scene: max_difference(unit.denoise(obs, *inputs_noise),
                                                      off.denoise(obs, *inputs_noise))
                                for scene, obs in inputs.items()}
    mean, std = (torch.tensor(stats['command'][key][:3], device=DEVICE) for key in ('mean', 'std'))
    zero = dict(inputs['flat'], command=(-mean / std).expand_as(inputs['flat']['command']))
    changed = dict(zero, command=zero['command'] + 17.)
    null = off.denoise(with_command_valid(zero, False), *inputs_noise)
    null_other = off.denoise(with_command_valid(changed, False), *inputs_noise)
    conditioned_zero = off.denoise(with_command_valid(zero, True), *inputs_noise)
    null_error = max_difference(null, null_other)
    zero_vs_null = (conditioned_zero[0] - null[0]).abs().max().item()
    prev_gate = HERE / 'v7_cfg_ab_results.json'
    previous = json.loads(prev_gate.read_text())['gates']['gate4']['v6_s1.0']['results']
    d_kn = {label: {scene: data[scene]['horizon_20']['d_kn_rad'] for scene in THRESHOLDS}
            for label, data in results.items()}
    previous_error = {scene: abs(d_kn['v6'][scene] - previous[scene]['metrics']['horizon_20']['d_kn'])
                      for scene in THRESHOLDS}
    retention = {label: {scene: d_kn[label][scene] / d_kn['v6'][scene] for scene in THRESHOLDS}
                 for label in VARIANTS}
    retention_pass = {label: all(data[scene] >= threshold for scene, threshold in THRESHOLDS.items())
                      for label, data in retention.items()}
    checks = dict(historical_v6=all(err < ATOL for err in previous_error.values()),
                  off_retention=retention_pass['off'],
                  null_independence=null_error == 0. and zero_vs_null > 0.,
                  scale_one_parity=all(err <= ATOL for scene in unit_error.values() for err in scene.values()))
    passed = all(checks.values())
    summary = dict(passed=passed, checks=checks, required_retention=THRESHOLDS, retention=retention,
                   retention_pass_by_variant=retention_pass, d_kn_rad=d_kn,
                   null_command_max_abs=null_error, zero_conditioned_vs_null_action_max_abs=zero_vs_null,
                   scale_one_off_atol=ATOL, scale_one_off_max_abs=unit_error, historical_v6_max_abs=previous_error)
    save_json(GATE, dict(**summary, **metadata, v6_sha256=BASE_SHA, v8c_sha256=pin, horizon=20,
                         evaluator_sha256=file_sha256(__file__), sampler_sha256=file_sha256(HERE / 'cmdcfg_v2.py'),
                         previous_gate_sha256=file_sha256(prev_gate), results=results))
    print(json.dumps(summary), flush=True)
    return passed


def standing_observation(norm):
    historical_manifest = HERE / 'stairs_v8b_cmdcfg_weights/collection_manifest.json'
    path = HERE / 'flat_dly_68001/episode_001.h5'
    rows = [row for row in json.loads(historical_manifest.read_text())['episodes'] if row['path'] == str(path)]
    dataset = windows(rows, 'train', norm, ROOT / 'upper_reference.h5')
    with h5py.File(path, 'r') as episode:
        active = episode['command'][:, 0] > .01
        onset = int(np.flatnonzero(active)[0])
        tick = onset - 20
        assert tick >= 9 and not active[tick - 9:tick + 1].any()
    anchors = dataset.dataset.anchors[0]
    index = int(np.searchsorted(anchors, tick))
    if index == len(anchors) or anchors[index] != tick:
        raise ValueError(f'The matched standing probe anchor {tick} is absent')
    obs = {key: value.unsqueeze(0).to(DEVICE) for key, value in dataset[index]['obs'].items()}
    return obs, dict(path=str(path), sha256=file_sha256(path), onset_tick=onset, tick=tick,
                     label='standing(t0-20)', historical_collection_sha256=file_sha256(historical_manifest))


def standing_actions(model, diffusion, obs, arguments, stats, variants):
    samplers = {name: TwoPassCmdCFGv2(model, diffusion, mode, scale).to(DEVICE).eval()
                for name, (mode, scale) in variants.items()}
    cmd_mean, cmd_std = (np.asarray(stats['command'][key][:3], np.float32) for key in ('mean', 'std'))
    act_mean, act_std = (np.asarray(stats['action'][key], np.float32) for key in ('mean', 'std'))
    result = {name: {} for name in variants}
    for speed in (0., .35):
        command = (np.array([speed, 0., 0.], dtype=np.float32) - cmd_mean) / cmd_std
        case = dict(obs, command=torch.from_numpy(command).to(DEVICE).expand_as(obs['command']).contiguous())
        for name, sampler in samplers.items():
            predictions = [sampler.denoise(case, *draw)[0][0, 0].cpu().numpy() * act_std + act_mean
                           for draw in arguments]
            result[name][speed] = np.asarray(predictions)[:, :12]
    return result


@torch.no_grad()
def standing_breakaway():
    checkpoint, manifest, pin = finished_weights()
    if file_sha256(BASE) != BASE_SHA:
        raise ValueError('v6 standing probe checkpoint hash mismatch')
    base, diffusion, _ = load_policy(BASE, NORM, DEVICE, BASE.parent / 'training_manifest.json')
    norm = json.loads(NORM.read_text())
    obs, source = standing_observation(norm)
    seeds = (1000, 1001, 1002, 1003)
    arguments = [noise(1, DEVICE, torch.Generator(device=DEVICE).manual_seed(seed)) for seed in seeds]
    reference = CommandCFGDenoiser.from_v6(base).eval()
    results = {'v6': standing_actions(reference, diffusion, obs, arguments, norm['fields'],
                                      {'off': VARIANTS['off']})}
    del base, reference
    old_checkpoint, old_manifest, old_pin = finished_v8b()
    for name, path, protocol, variants in (
        ('v8b', old_checkpoint, old_manifest, {'off': VARIANTS['off']}),
        ('v8c', checkpoint, manifest, VARIANTS),
    ):
        model, diffusion, _ = load_cmdcfg_policy(path, NORM, DEVICE, protocol)
        model.depth[12] = torch.nn.AvgPool2d((2, 1), stride=1)
        results[name] = standing_actions(model, diffusion, obs, arguments, norm['fields'],
                                         {**variants, 'null': ('cfg_both', 0.)})
        del model
    mean = {name: {mode: {speed: actions.mean(axis=0) for speed, actions in by_speed.items()}
                   for mode, by_speed in modes.items()} for name, modes in results.items()}
    deltas = {name: {mode: by_speed[.35] - by_speed[0.] for mode, by_speed in modes.items()}
              for name, modes in mean.items()}
    magnitudes = {name: {mode: float(np.linalg.norm(delta)) for mode, delta in modes.items()}
                  for name, modes in deltas.items()}
    v6_delta = deltas['v6']['off']
    cfg_delta = mean['v8c']['off'][.35] - mean['v8c']['null'][.35]
    cosine = float(np.dot(cfg_delta, v6_delta) / (np.linalg.norm(cfg_delta) * np.linalg.norm(v6_delta) + 1e-8))
    baseline_match = round(magnitudes['v6']['off'], 3) == .157 and round(magnitudes['v8b']['off'], 3) == .010
    checks = dict(baseline_match=baseline_match, breakaway_norm=magnitudes['v8c']['off'] >= .08,
                  cfg_cosine=cosine > .50)
    passed = all(checks.values())
    summary = dict(passed=passed, checks=checks, source=source, seeds=seeds, plan_index=0,
                   controller='fresh_ddim2', leg_action_indices=list(range(12)),
                   command_history='all ten ticks set to test command',
                   v6_sha256=BASE_SHA, v8b_sha256=old_pin, v8c_sha256=pin,
                   breakaway_l2_rad=magnitudes, cosine_v8c_cond_minus_null_vs_v6_breakaway=cosine,
                   required_breakaway_l2_rad=.08, required_cosine_exclusive=.50,
                   v8c_cond_minus_null_legs_rad=cfg_delta.tolist())
    data = {name: {mode: {str(speed): vals.tolist() for speed, vals in modes.items()}
                   for mode, modes in policy.items()} for name, policy in results.items()}
    save_json(BREAKAWAY_GATE, dict(**summary, actions_by_seed_rad=data))
    print(json.dumps(summary), flush=True)
    return passed


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('gate', choices=('gate4', 'gate4b'), nargs='?', default='gate4')
    args = parser.parse_args()
    check_disk(HERE)
    passed = knee_lift() if args.gate == 'gate4' else standing_breakaway()
    raise SystemExit(0 if passed else 2)
