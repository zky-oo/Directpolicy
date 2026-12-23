"""Run the matched A, B-20ms and F Phase 1 comparisons."""
import isaacgym
import argparse
from pathlib import Path
import subprocess
import sys
import tempfile

import eval_waist_hm_h4_full as baseline
from run_waist_h4_self_collection import gpu

HERE = baseline.HERE
WEIGHTS = HERE / 'waist_hm_h4_self_weights'
REPORT = HERE / 'waist_hm_h4_self_phase1_eval.json'
SUITES = (('A', baseline.VARIANTS), ('B-20ms', baseline.GUIDED), ('F', baseline.GUIDED))


def checkpoint():
    target = WEIGHTS / 'student_final.pt'
    manifest = WEIGHTS / 'training_manifest.json'
    report = baseline.read(WEIGHTS / 'completed.json')
    meta = baseline.read(manifest)
    assert report['checkpoint_sha256'] == baseline.hm.file_sha256(target)
    assert report['manifest_sha256'] == baseline.hm.file_sha256(manifest)
    assert report['optimizer_steps'] == meta['steps'] == 2000
    assert meta['recipe'] == 'waist_hm_h4_self' and meta['model_config']['history_window'] == 4
    assert report['gate4b']['passed'] and report['oldest6_invariance']['diff'] == 0.
    return target, manifest, report


def worker(args):
    target, manifest, report = checkpoint()
    baseline.PIN = report['checkpoint_sha256']
    baseline.checkpoint = lambda: (target, manifest, report)
    baseline.worker(args)
    result = baseline.read(args.output)
    result['options']['model'] = 'waist_hm_h4_self'
    baseline.paper.save_json(args.output, result)


def benchmark():
    _, _, training = checkpoint()
    previous = baseline.read(baseline.PHASE1)
    assert previous['complete'] and previous['checkpoint_sha256'] == baseline.PIN
    state = dict(complete=False, checkpoint_sha256=training['checkpoint_sha256'], training=training,
                 baseline_checkpoint_sha256=baseline.PIN, baseline_results=previous['results'],
                 results={}, runs={}, paired_episodes={}, start_free_gib=baseline.disk(True))
    if REPORT.exists():
        state = baseline.read(REPORT)
        assert state['checkpoint_sha256'] == training['checkpoint_sha256']
    for suite, variants in SUITES:
        flat = suite == 'A'
        for variant in variants:
            rows, trackers = [], []
            for seed in baseline.waist.SEEDS:
                for batch in range(2 if flat else 1):
                    key = '{}/{}/{}/{}'.format(suite, variant, seed, batch)
                    old = previous['runs'][key]
                    if key not in state['runs']:
                        gpu()
                        baseline.disk(True)
                        print('START', key, flush=True)
                        with tempfile.TemporaryDirectory(dir=HERE, prefix='h4_self_eval_batch_') as scratch:
                            output = Path(scratch) / 'run.json'
                            subprocess.run([sys.executable, '-u', __file__, '--suite', suite,
                                            '--variant', variant, '--seed', str(seed), '--batch', str(batch),
                                            '--num-envs', '3' if flat else '4', '--output', str(output)],
                                           check=True, timeout=1200)
                            result = baseline.read(output)
                        assert result['physics_hz'] == old['physics_hz'] == 500
                        assert result['delay_applied_ms'] == old['delay_applied_ms']
                        for name, row in result['episodes'].items():
                            control = old['episodes'][name]
                            assert row['terrain_geometry_sha256'] == control['terrain_geometry_sha256']
                            if suite == 'F':
                                assert abs(row['lead_in_m'] - 2.2) < .002
                        state['runs'][key] = result
                        state['free_gib'] = baseline.disk(True)
                        baseline.paper.save_json(REPORT, state)
                        print('DONE', key, flush=True)
                    run = state['runs'][key]
                    state['paired_episodes'][key] = {
                        name: dict(waist_hm_h4=old['episodes'][name], waist_hm_h4_self=row)
                        for name, row in run['episodes'].items()}
                    rows.extend(run['episodes'].values())
                    trackers.extend(run['tracker_cpu_ms'])
            assert len(rows) == (18 if flat else 12)
            state['results'].setdefault(suite, {})[variant] = dict(
                baseline.aggregate(rows, suite), tracker_cpu_ms=baseline.hm.timing(trackers))
            baseline.paper.save_json(REPORT, state)
    state.update(complete=True, free_gib=baseline.disk(True))
    baseline.paper.save_json(REPORT, state)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--suite', choices=tuple(s for s, _ in SUITES))
    parser.add_argument('--variant', choices=baseline.VARIANTS)
    parser.add_argument('--seed', type=int)
    parser.add_argument('--batch', type=int, default=0)
    parser.add_argument('--num-envs', type=int, choices=(3, 4))
    parser.add_argument('--output', type=Path)
    args = parser.parse_args()
    if args.suite:
        worker(args)
    else:
        benchmark()


if __name__ == '__main__':
    main()

