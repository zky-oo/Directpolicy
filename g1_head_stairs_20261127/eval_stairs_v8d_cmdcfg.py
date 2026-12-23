"""Evaluate v8d EMA depth retention and standing command response."""
import argparse
import json

import numpy as np
import torch

from checkpoint_io import file_sha256, load_policy
from cmdcfg_policy import TwoPassCmdCFG, with_command_valid
from cmdcfg_v3 import TwoPassCmdCFGv3, load_cmdcfg_v3_policy
from eval_stairs_v8_cmdcfg import HOLE_SEED, NOISE_SEED, PHASES, gate_inputs
from eval_stairs_v8c_cmdcfg import max_difference, probe
from fit_head_stairs_v8_cmdcfg import noise
from fit_head_stairs_v8d_cmdcfg import BASE, BASE_SHA, HERE, NORM, OUTPUT, check_disk, save_json
from probe_standing_v8d import SEEDS, breakaway_norms, breakaway_vectors, standing_actions, standing_fixture

GATE = OUTPUT / 'knee_lift_gate.json'
BREAKAWAY_GATE = OUTPUT / 'standing_breakaway_gate.json'
VARIANTS = {'off': ('off', 1.), 'cfg_step2_s1.3': ('cfg_step2', 1.3), 'cfg_both_s1.3': ('cfg_both', 1.3)}
THRESHOLDS = {'sim_clean': .9, 'sim_holes30': .8}
DEVICE = 'cuda'
ATOL = 1e-5


def finished_weights():
    marker = json.loads((OUTPUT / 'completed.json').read_text())
    manifest = OUTPUT / 'training_manifest.json'
    checkpoint = OUTPUT / 'student_final.pt'
    if marker['training_manifest'] != manifest.name or marker['optimizer_steps'] != 2400:
        raise ValueError('Unexpected v8d training completion marker')
    pin = marker['checkpoint_sha256']
    if file_sha256(manifest) != marker['manifest_sha256'] or file_sha256(checkpoint) != pin:
        raise ValueError('v8d checkpoint or manifest hash mismatch')
    return checkpoint, manifest, pin


def load_v6():
    if file_sha256(BASE) != BASE_SHA:
        raise ValueError('v6 checkpoint hash mismatch')
    return load_policy(BASE, NORM, DEVICE, BASE.parent / 'training_manifest.json')


@torch.inference_mode()
def knee_lift():
    checkpoint, manifest, pin = finished_weights()
    inputs, stats, metadata = gate_inputs(DEVICE)
    inputs_noise = noise(len(PHASES), DEVICE, torch.Generator(device=DEVICE).manual_seed(NOISE_SEED))
    assert metadata['hole_seed'] == HOLE_SEED and metadata['noise_seed'] == NOISE_SEED
    base, diffusion, _ = load_v6()
    baseline = TwoPassCmdCFGv3(base, diffusion).to(DEVICE).eval()
    results = {'v6': probe(baseline, inputs, inputs_noise, stats, False)}
    del baseline, base
    model, diffusion, _ = load_cmdcfg_v3_policy(checkpoint, NORM, DEVICE, manifest)
    off = TwoPassCmdCFGv3(model, diffusion).to(DEVICE).eval()
    for name, (mode, scale) in VARIANTS.items():
        sampler = TwoPassCmdCFGv3(model, diffusion, mode, scale).to(DEVICE).eval()
        results[name] = probe(sampler, inputs, inputs_noise, stats, False)
    unit_error = {}
    for mode in ('cfg_step1', 'cfg_step2', 'cfg_both'):
        unit = TwoPassCmdCFGv3(model, diffusion, mode, 1.).to(DEVICE).eval()
        unit_error[mode] = {scene: max_difference(unit.denoise(obs, *inputs_noise),
                                                off.denoise(obs, *inputs_noise))
                            for scene, obs in inputs.items()}

    mean, std = (torch.tensor(stats['command'][key][:3], device=DEVICE) for key in ('mean', 'std'))
    zero = with_command_valid(dict(inputs['flat'], command=(-mean / std).expand_as(inputs['flat']['command'])),
                              False)
    changed = dict(zero, command=zero['command'] + 17.)
    explicit = TwoPassCmdCFG(model, diffusion).to(DEVICE).eval()
    null = explicit.denoise(zero, *inputs_noise)
    null_other = explicit.denoise(changed, *inputs_noise)
    conditioned_zero = off.denoise(zero, *inputs_noise)
    null_error = max_difference(null, null_other)
    zero_vs_null = (conditioned_zero[0] - null[0]).abs().max().item()

    previous = json.loads((HERE / 'v7_cfg_ab_results.json').read_text())['gates']['gate4']['v6_s1.0']['results']
    d_kn = {label: {scene: data[scene]['horizon_20']['d_kn_rad'] for scene in THRESHOLDS}
            for label, data in results.items()}
    previous_error = {scene: abs(d_kn['v6'][scene] - previous[scene]['metrics']['horizon_20']['d_kn'])
                      for scene in THRESHOLDS}
    retention = {label: {scene: d_kn[label][scene] / d_kn['v6'][scene] for scene in THRESHOLDS}
                 for label in VARIANTS}
    retention_pass = {label: all(data[scene] >= threshold for scene, threshold in THRESHOLDS.items())
                      for label, data in retention.items()}
    checks = dict(historical_v6=all(err < 2e-5 for err in previous_error.values()),
                  all_variant_retention=all(retention_pass.values()),
                  null_independence=null_error == 0.,
                  scale_one_parity=all(err <= ATOL for scene in unit_error.values() for err in scene.values()))
    passed = all(checks.values())
    summary = dict(passed=passed, status='PASS' if passed else 'GATE_FAILED',
                   checks=checks, required_retention=THRESHOLDS, retention=retention,
                   retention_pass_by_variant=retention_pass, d_kn_rad=d_kn,
                   null_command_max_abs=null_error, zero_conditioned_vs_null_action_max_abs=zero_vs_null,
                   scale_one_off_atol=ATOL, scale_one_off_max_abs=unit_error, historical_v6_max_abs=previous_error)
    save_json(GATE, dict(**summary, **metadata, v6_sha256=BASE_SHA, v8d_sha256=pin, horizon=20,
                         evaluator_sha256=file_sha256(__file__), sampler_sha256=file_sha256(HERE / 'cmdcfg_v3.py'),
                         results=results))
    print(json.dumps(summary), flush=True)
    return passed


@torch.inference_mode()
def standing_breakaway():
    checkpoint, manifest, pin = finished_weights()
    norm = json.loads(NORM.read_text())
    fixture = standing_fixture(norm)
    base, diffusion, _ = load_v6()
    reference = standing_actions(base, diffusion, fixture, norm['fields'])
    del base
    model, diffusion, _ = load_cmdcfg_v3_policy(checkpoint, NORM, DEVICE, manifest)
    measured = standing_actions(model, diffusion, fixture, norm['fields'], include_null=True)
    reference_norms = breakaway_norms(reference)
    norms = breakaway_norms(measured)
    v6_delta = breakaway_vectors(reference)[.35]
    cfg_delta = measured['off'][.35].mean(axis=0) - measured['null'][.35].mean(axis=0)
    denominator = float(np.linalg.norm(cfg_delta) * np.linalg.norm(v6_delta))
    cosine = float(np.dot(cfg_delta, v6_delta) / denominator) if denominator > 0. else None
    checks = dict(baseline_match=round(reference_norms['0.35'], 3) == .157,
                  breakaway_0_35=norms['0.35'] >= .08, breakaway_0_50=norms['0.5'] >= .12,
                  cfg_cosine=cosine is not None and cosine > .50)
    passed = all(checks.values())
    summary = dict(passed=passed, status='PASS' if passed else 'GATE_FAILED',
                   checks=checks, source=fixture[1], seeds=SEEDS, plan_index=0,
                   controller='fresh_ddim2', leg_action_indices=list(range(12)),
                   command_history='all ten ticks set to test command',
                   v6_sha256=BASE_SHA, v8d_sha256=pin,
                   breakaway_l2_rad={'v6': reference_norms, 'v8d_off': norms},
                   cosine_v8d_cond_minus_null_vs_v6_breakaway=cosine, required_cosine_exclusive=.50,
                   required_breakaway_l2_rad={'0.35': .08, '0.5': .12},
                   v8d_cond_minus_null_legs_rad=cfg_delta.tolist())
    data = {name: {mode: {str(speed): batch.tolist() for speed, batch in actions.items()}
                   for mode, actions in policies.items()}
            for name, policies in (('v6', reference), ('v8d', measured))}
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
