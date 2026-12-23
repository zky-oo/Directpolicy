"""Run one six-profile flat batch on the pinned Wave 2 transport."""
import argparse
from functools import partial
import json
import math
import os
from pathlib import Path
import resource
import sys
from tempfile import TemporaryDirectory
from unittest.mock import patch

ROOT = Path(__file__).resolve().parent
WAVE = ROOT.parent / 'rss2027_waist_wave2'
BASELINE = WAVE / 'exp23a_dagger_cfg_waist.json'
sys.path.insert(0, str(WAVE))
import eval_wave2_batch as wave
from matrix_wave2 import PROFILES
from guidance import GuidedCmdCFG, observed_update, reference

single = wave.single
native_instrument = wave.instrument
native_config = single.paper.Config


def instrument(source, batch):
    source = native_instrument(source, batch)
    return wave.rep(source,
                    '                    s0, _ = coherent_update(s0, normalizer, command, config.guidance_scale)',
                    '                    raise AssertionError("Expected the waist_v2 coherent sampler")')


def write(path, result):
    pending = path.with_suffix('.partial')
    with pending.open('x') as handle:
        json.dump(result, handle, indent=2, allow_nan=False)
        handle.write('\n')
    os.link(str(pending), str(path))
    pending.unlink()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--seed', type=int, required=True, choices=(501, 502, 503, 601, 602, 603, 604, 605))
    parser.add_argument('--scale', type=float, required=True, choices=(.5, 1.))
    parser.add_argument('--smoke', action='store_true')
    args = parser.parse_args()
    assert not args.smoke or (args.seed, args.scale) == (501, .5)
    gpu = int(os.environ['CUDA_VISIBLE_DEVICES'])
    scale_tag = 'cg_coh_{:.1f}'.format(args.scale)
    label = '{}_{}'.format(scale_tag, args.seed)
    output = ROOT / ('smoke.json' if args.smoke else 'batches/' + label + '.json')
    if output.exists():
        raise FileExistsError(str(output))

    archived = json.loads(BASELINE.read_text())
    assert archived['complete']
    templates = {row['spec']['profile']: row for row in archived['episodes']
                 if row['spec']['model'] == 'waist_v2' and row['spec']['kind'] == 'flat'
                 and row['spec']['s_cmd'] == 1. and row['spec']['seed'] == args.seed}
    assert set(templates) == set(PROFILES)
    specs = [templates[profile]['spec'] for profile in PROFILES]
    native_path = ROOT.parent.parent / 'g1_reference_continuity_20261121' / 'src' / 'coherent_velocity_guidance.py'
    assert Path(reference.__file__).resolve().name == native_path.name
    assert single.paper.sha256(Path(reference.__file__).resolve()) == 'f3f14bd2dd71d9730804999e1ad706c16cdd775201ee257c1d6628d3e250783f'
    gradients = []

    def trace_gradient(gradient):
        gradients.append(float(gradient.detach().abs().max()))

    update = observed_update(trace_gradient) if args.smoke else reference.coherent_update

    def build(tag, model, diffusion, mode, scale):
        assert (tag, mode, scale) == ('waist_v2', 'off', 1.)
        sampler = GuidedCmdCFG(model, diffusion, mode, scale).to('cuda:0').eval()
        classifier_guided = sampler.classifier_guided
        sampler.classifier_guided = partial(classifier_guided, update=update)
        return sampler

    def patch_source(source, batch):
        source = instrument(source, batch)
        return wave.rep(source,
            '                action, state = self.sampler.classifier_guided(self.diffusion, obs, *self.noise, physical_command,\n'
            "                                                               self.stats['future_state'])",
            '                action, state = self.sampler.native.classifier_guided(\n'
            "                    self.diffusion, obs, *self.noise, physical_command, self.stats['future_state'], config.guidance_scale)")

    single.guard()
    with TemporaryDirectory(prefix=label + '-', dir=ROOT / 'stage') as stage:
        with patch.object(single, 'build_sampler', build), \
             patch.object(wave, 'instrument', patch_source), \
             patch.object(single.paper, 'Config', partial(native_config, guidance_mode='coherent', guidance_scale=args.scale)):
            rows = wave.native_functions()(specs, Path(stage))
    assert len(rows) == len(PROFILES) == 6
    numeric_metrics = ('mean_cost', 'tracking_cost', 'stop_cost', 'dz_m', 'plan_ms_mean', 'plan_ms_p95')
    for profile, row in zip(PROFILES, rows):
        metrics, audit = row['metrics'], row['audit']
        archived_row = templates[profile]
        assert row['spec'] == archived_row['spec']
        assert metrics.keys() == archived_row['metrics'].keys(), set(metrics) ^ set(archived_row['metrics'])
        assert audit.keys() == archived_row['audit'].keys(), set(audit) ^ set(archived_row['audit'])
        assert type(metrics['survived']) is bool
        assert all(math.isfinite(metrics[key]) for key in numeric_metrics)
        assert metrics['guidance_updates'] == metrics['replans'] > 0
        assert audit['gpu'] == gpu
        for key in ('camera', 'seconds', 'actuator_delay_ms', 'inference_backend',
                    'checkpoint_sha256', 'manifest_sha256', 'normalizer_sha256',
                    'terrain_geometry_sha256', 'windows'):
            actual, expected = audit[key], archived_row['audit'][key]
            if key == 'camera':
                actual = {k: v for k, v in actual.items() if k != 'masked_capture_ticks'}
                expected = {k: v for k, v in expected.items() if k != 'masked_capture_ticks'}
            assert json.loads(json.dumps(actual)) == expected, (key, actual, expected)
        row['id'] = '{}_{}'.format(scale_tag, archived_row['id'])
        row['gpu'] = gpu
        assert row.keys() == archived_row.keys()
    n_replans = sum(row['metrics']['replans'] for row in rows)
    smoke = None
    if args.smoke:
        assert len(gradients) == n_replans
        assert all(math.isfinite(g) for g in gradients)
        assert all(g > 0 for g in gradients)
        smoke = dict(gradient_calls=len(gradients), nonzero_gradient_calls=sum(g > 0 for g in gradients),
                     min_gradient_max_abs=min(gradients), max_gradient_max_abs=max(gradients),
                     finite_action_and_state_calls=n_replans, matching_schemas=len(rows))
    single.guard()
    write(output, dict(complete=True, arm=scale_tag, cfg_mode='off', guidance_mode='coherent',
                       guidance_scale=args.scale, seed=args.seed, num_envs=len(rows), smoke=smoke,
                       gpu=gpu, peak_rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
                       episodes=rows))
    print('COMPLETE', label, 'GPU', gpu, 'replans', n_replans, 'smoke', smoke)


if __name__ == '__main__':
    main()

