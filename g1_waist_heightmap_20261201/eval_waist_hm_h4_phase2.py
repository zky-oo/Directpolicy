"""Complete the pinned H=4 benchmark using the archived Phase 1 batches."""
import isaacgym  # Before torch, including transitive imports.
import argparse
from pathlib import Path
import subprocess
import sys
import tempfile

import eval_waist_hm_h4_full as base

HERE = base.HERE
BEST = 'cfg_step2_s1.3'
SEEN = (501, 502, 503)
UNSEEN = (601, 602, 603)
PHASE1 = (
    ('A', base.VARIANTS, SEEN, 2),
    ('B-20ms', base.GUIDED, SEEN, 1),
    ('F', base.GUIDED, SEEN, 1),
)
PHASE2 = (
    ('B-20ms', ('off',), SEEN, 1),
    ('B-15ms', base.VARIANTS, SEEN, 1),
    ('B-20ms-d455', ('off', BEST), SEEN, 1),
    ('unseen-B-20ms', ('off', BEST), UNSEEN, 1),
    ('unseen-B-20ms-d455', ('off', BEST), UNSEEN, 1),
    ('F', ('off',), SEEN, 1),
)
PROGRESS = HERE / 'waist_hm_h4_phase2_progress.json'
OUTPUT = HERE / 'waist_hm_h4_vs_waist_v2.json'


def batch_keys(matrix):
    return ['{}/{}/{}/{}'.format(suite, variant, seed, batch)
            for suite, variants, seeds, count in matrix
            for variant in variants for seed in seeds for batch in range(count)]


def verify(key, run, baseline_f):
    suite, variant, seed, _ = key.split('/')
    assert run['checkpoint_sha256'] == base.PIN and run['seed'] == int(seed), key
    options = run['options']
    assert options['cfg_mode'] == base.waist.VARIANTS[variant][0], key
    assert options['cfg_scale'] == base.waist.VARIANTS[variant][1], key
    noisy = suite.endswith('-d455')
    assert run['depth'] == ('d455' if noisy else 'clean'), key
    assert run['camera']['depth_noise'] == noisy, key
    assert len(run['episodes']) == (3 if suite == 'A' else 4), key
    assert run['tracker_cpu_ms'] and all(run['tracker_capture_updates']), key
    assert run['delay_applied_ms'] == (16 if suite == 'B-15ms' else 20), key
    if suite == 'F':
        reference = baseline_f['batches']['waist_v2_off/' + seed]['episodes']
        for name, row in run['episodes'].items():
            assert row['terrain_geometry_sha256'] == reference[name]['terrain_geometry_sha256'], key
            assert abs(row['lead_in_m'] - 2.2) < .002, key


def summarize(runs):
    results = {}
    pairs = dict.fromkeys(tuple(key.split('/')[:2]) for key in runs)
    for suite, variant in pairs:
        group = [run for key, run in runs.items() if key.startswith(suite + '/' + variant + '/')]
        rows = [row for run in group for row in run['episodes'].values()]
        assert len(rows) == (18 if suite == 'A' else 12)
        timing = base.hm.timing([value for run in group for value in run['tracker_cpu_ms']])
        results.setdefault(suite, {})[variant] = dict(base.aggregate(rows, suite), tracker_cpu_ms=timing)
    return results


def benchmark():
    target, manifest, marker = base.checkpoint()
    start_free_gib = base.disk(True)
    archive = base.read(base.PHASE1)
    baseline_f = base.read(base.foothold.SUMMARY)
    phase1, phase2 = batch_keys(PHASE1), batch_keys(PHASE2)
    assert len(phase1) == 30 and len(phase2) == 33 and not set(phase1).intersection(phase2)
    assert archive['complete'] and archive['checkpoint_sha256'] == base.PIN and archive['s_best'] == BEST
    assert set(archive['runs']) == set(phase1)
    for key, run in archive['runs'].items():
        verify(key, run, baseline_f)

    phase2_runs = base.read(PROGRESS) if PROGRESS.exists() else {}
    assert set(phase2_runs).issubset(phase2)
    for key, run in phase2_runs.items():
        verify(key, run, baseline_f)
    for key in phase2:
        if key in phase2_runs:
            continue
        base.disk(True)
        suite, variant, seed, batch = key.split('/')
        print('START', key, flush=True)
        with tempfile.TemporaryDirectory(prefix='h4_phase2_batch_', dir=HERE) as work:
            output = Path(work) / 'result.json'
            subprocess.run([sys.executable, '-u', __file__, '--suite', suite, '--variant', variant,
                            '--seed', seed, '--batch', batch, '--num-envs', '4',
                            '--output', str(output)], check=True, timeout=1200)
            run = base.read(output)
            verify(key, run, baseline_f)
        base.disk(True)
        phase2_runs[key] = run
        base.paper.save_json(PROGRESS, phase2_runs)
        print('DONE', key, flush=True)

    runs = dict(archive['runs'], **phase2_runs)
    results = summarize(runs)
    comparison = base.comparison({'results': results}, baseline_f)
    comparison['waist_v2']['s_best'] = (
        base.read(base.waist.SUMMARY).get('s_best') if base.waist.SUMMARY.exists() else None)
    v1b_source = HERE / 'waist_hm_v1b_eval_summary.json'
    v1b_runs = base.read(v1b_source)['runs']
    timing = {name: base.hm.timing([value for run in group.values() for value in run['tracker_cpu_ms']])
              for name, group in (('waist_hm_h4', runs), ('waist_hm_v1b', v1b_runs))}
    thresholds = {'B-20ms-d455': 7, 'unseen-B-20ms': 6, 'unseen-B-20ms-d455': 6}
    flags = {}
    for suite, minimum in thresholds.items():
        passes = results[suite][BEST]['passes']
        flags[suite] = dict(passes=passes, episodes=12, minimum=minimum, collapse=passes < minimum)
    base.checkpoint()
    subprocess.run(['sha256sum', '-c', '--status', 'step_a_preserved.sha256'], cwd=HERE, check=True)
    data = dict(comparison, complete=True, checkpoint_sha256=base.PIN,
                checkpoint=str(target), training_manifest=str(manifest), s_best=BEST,
                history_windows={'waist_hm_h4': 4, 'waist_hm_v1b': 10},
                gate4b=marker['gate4b'], phase1_fast_gate=archive['fast_gate'],
                phase1_source=str(base.PHASE1), phase1_batches=phase1, phase2_batches=phase2,
                runs=runs, collapse_checks=flags, online_heightmaps_cpu_ms=timing,
                tracker_cpu_ms=timing['waist_hm_h4'], b15ms_applied_ms=16,
                cleanup=base.read(HERE / 'step_a_cleanup.json'),
                start_free_gib=start_free_gib, free_gib=base.disk(True))
    base.paper.save_json(OUTPUT, data)
    PROGRESS.unlink()
    print('COMPLETE', OUTPUT, flags, flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--suite', choices=tuple(suite for suite, _, _, _ in PHASE2))
    parser.add_argument('--variant', choices=base.VARIANTS)
    parser.add_argument('--seed', type=int)
    parser.add_argument('--batch', type=int, default=0)
    parser.add_argument('--num-envs', type=int, choices=(4,), default=4)
    parser.add_argument('--output', type=Path)
    args = parser.parse_args()
    if args.suite:
        base.worker(args)
    else:
        benchmark()
