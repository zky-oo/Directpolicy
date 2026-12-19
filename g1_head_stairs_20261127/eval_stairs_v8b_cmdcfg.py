"""Reproduce the eight-phase Gate 4 probe for v6 and conditional v8b."""
import json

import numpy as np
import torch

from checkpoint_io import file_sha256, load_policy
from cmdcfg_v2 import TwoPassCmdCFGv2, load_cmdcfg_policy, with_command_valid
from eval_stairs_v8_cmdcfg import HOLE_SEED, NOISE_SEED, PHASES, gate_inputs
from fit_head_stairs_v8_cmdcfg import noise
from fit_head_stairs_v8b_cmdcfg import BASE, BASE_SHA, HERE, NORM, OUTPUT, check_disk, save_json

GATE = OUTPUT / 'knee_lift_gate.json'
THRESHOLDS = {'sim_clean': .90, 'sim_holes30': .80}


def finished_weights():
    marker = json.loads((OUTPUT / 'completed.json').read_text())
    manifest = OUTPUT / marker['training_manifest']
    checkpoint = OUTPUT / 'student_final.pt'
    pin = marker['checkpoint_sha256']
    if file_sha256(manifest) != marker['manifest_sha256'] or file_sha256(checkpoint) != pin:
        raise ValueError('Stage 6A checkpoint or manifest hash mismatch')
    return checkpoint, manifest, pin


def required_gate(pin):
    gate = json.loads(GATE.read_text())
    if (gate['v8b_sha256'] != pin or gate['required_retention'] != THRESHOLDS or not gate['passed']
            or any(gate['retention'][scene] < threshold for scene, threshold in THRESHOLDS.items())):
        raise RuntimeError('The final v8b checkpoint must pass both Gate 4 thresholds')
    return gate


@torch.inference_mode()
def probe(model, diffusion, inputs, inputs_noise, stats, conditioned):
    sampler = TwoPassCmdCFGv2(model, diffusion).to(model.position.device).eval()
    mean, std = (np.asarray(stats['action'][key], np.float32) for key in ('mean', 'std'))
    result, baseline = {}, {}
    for scene, obs in inputs.items():
        invalid = obs['depth_valid'] <= .5
        if not torch.all(obs['depth'][invalid] == 1.):
            raise ValueError(f'Invalid Gate 4 hole fill: {scene}')
        a0, _ = sampler.denoise(with_command_valid(obs, True) if conditioned else obs, *inputs_noise)
        knees = (a0.cpu().numpy() * std + mean)[..., [3, 9]]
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


def main():
    check_disk(HERE)
    checkpoint, manifest, pin = finished_weights()
    if file_sha256(BASE) != BASE_SHA:
        raise ValueError('v6 Gate 4 checkpoint hash mismatch')
    device = 'cuda'
    inputs, stats, metadata = gate_inputs(device)
    args = noise(len(PHASES), device, torch.Generator(device=device).manual_seed(NOISE_SEED))
    assert metadata['hole_seed'] == HOLE_SEED and metadata['noise_seed'] == NOISE_SEED
    summary = {}
    for label, loader, weights, protocol in (
        ('v6', load_policy, BASE, BASE.parent / 'training_manifest.json'),
        ('v8b_cond', load_cmdcfg_policy, checkpoint, manifest),
    ):
        model, diffusion, _ = loader(weights, NORM, device, protocol)
        summary[label] = probe(model, diffusion, inputs, args, stats, label == 'v8b_cond')
        del model, diffusion
    previous_gate = HERE / 'v7_cfg_ab_results.json'
    previous = json.loads(previous_gate.read_text())['gates']['gate4']['v6_s1.0']['results']
    d_kn = {label: {scene: results[scene]['horizon_20']['d_kn_rad'] for scene in THRESHOLDS}
            for label, results in summary.items()}
    retention = {}
    for scene in THRESHOLDS:
        original = previous[scene]['metrics']['horizon_20']['d_kn']
        baseline = d_kn['v6'][scene]
        if baseline <= 0 or abs(original - baseline) >= 2e-5:
            raise ValueError(f'Historical v6 Gate 4 mismatch on {scene}: {original} vs {baseline}')
        retention[scene] = d_kn['v8b_cond'][scene] / baseline
    passed = all(retention[scene] >= threshold for scene, threshold in THRESHOLDS.items())
    gate = dict(**metadata, v6_sha256=BASE_SHA, v8b_sha256=pin, horizon=20,
                evaluator_sha256=file_sha256(__file__), sampler_sha256=file_sha256(HERE / 'cmdcfg_v2.py'),
                previous_gate_sha256=file_sha256(previous_gate),
                required_retention=THRESHOLDS, retention=retention, d_kn_rad=d_kn, passed=passed,
                results=summary)
    save_json(GATE, gate)
    print(json.dumps({key: gate[key] for key in ('passed', 'required_retention', 'retention', 'd_kn_rad')}),
          flush=True)
    return 0 if passed else 2


if __name__ == '__main__':
    raise SystemExit(main())
