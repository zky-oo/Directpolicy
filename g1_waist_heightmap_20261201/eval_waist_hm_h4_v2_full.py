"""Closed-loop Gate 4 for the pinned waist heightmap H=4 checkpoint."""
import isaacgym  # Must precede torch, including transitive imports.
import argparse
from collections import defaultdict
import inspect
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile

import numpy as np

import eval_waist_hm as hm

HERE, paper, waist, foothold = hm.HERE, hm.paper, hm.waist, hm.suite_f
PIN = 'f0561ea0d1032e4294959d2473e7af72a348b1e2bb95a544552738ac3537626e'
GUIDED = ('cfg_step2_s1.2', 'cfg_step2_s1.3')
VARIANTS = ('off',) + GUIDED
PHASE1 = HERE / 'waist_hm_h4_v2_phase1_eval.json'
FULL = HERE / 'waist_hm_v2_vs_waist_v2.json'


def disk(report=False):
    if report:
        subprocess.run(['df', '-h', '/var/tmp'], check=True)
    fs = os.statvfs('/var/tmp')
    free = fs.f_bavail * fs.f_frsize / 2**30
    if free < 6.5:
        raise RuntimeError('/var/tmp disk reserve reached: {:.4f} GiB'.format(free))
    return free


def checkpoint():
    root = HERE / 'waist_hm_h4_v2_weights'
    target, manifest = root / 'student_final.pt', root / 'training_manifest.json'
    marker = read(root / 'completed.json')
    meta = read(manifest)
    assert marker['optimizer_steps'] == 2500
    assert marker['checkpoint_sha256'] == PIN
    assert hm.file_sha256(target) == PIN
    assert hm.file_sha256(manifest) == marker['manifest_sha256']
    assert meta['gate4b']['passed']
    assert meta['model_config'].get('history_window') == 4
    return target, manifest, marker


def read(path):
    return json.loads(path.read_text())


def worker(args):
    import cmdcfg_policy

    disk()
    target, manifest, _ = checkpoint()
    flat, far = args.suite == 'A', args.suite == 'F'
    noisy = args.suite.endswith('-d455')
    delay = 3 if args.suite == 'B-15ms' else 4
    profiles = paper.PROFILE_BATCHES[args.batch] if flat else ()
    assert len(profiles or waist.LEVELS) == args.num_envs <= 4
    assert waist.SEEDS == paper.SEEDS == (501, 502, 503)
    assert waist.LEVELS == (4, 5, 6, 7)
    assert (paper.W_MOVE, paper.W_STOP, paper.RATE) == (.75, .25, .030)
    online = hm.OnlineHeightmaps(args.num_envs)
    # Reuse the v1b live adapter with the reference D455 noise toggle.
    source = hm.patch(inspect.getsource(hm.patched_runner),
                      "local['waist_batch_runner'](False)",
                      "local['waist_batch_runner'](NOISY)")
    scope = dict(vars(hm), NOISY=noisy)
    exec(compile(source, __file__, 'exec'), scope)
    runner, scope = scope['patched_runner'](args.suite, online)
    scope.update(COMMAND=waist.HERE / 'forward_stand_command.json',
                 PINS={'v8': PIN}, model_files=lambda name: (target, manifest),
                 DISK_GUARD=disk, disk_check=disk)
    cmdcfg_policy.TwoPassCmdCFG = hm.TwoPassHeightmapCmdCFG
    cmdcfg_policy.load_cmdcfg_policy = hm.load_heightmap_cmdcfg_policy
    if far:
        metrics = foothold.FootholdMetrics()
        metrics.reference = np.asarray(read(paper.POSE)['pose_rad'], dtype=np.float32)
        scope.update(METRICS=metrics, STAND_TICKS=foothold.STAND_TICKS,
                     UPHILL_CONFIG=foothold.uphill_config)
    setup = argparse.Namespace(mode='flat' if flat else 'stairs', seed=args.seed,
                               delay_substeps=delay, depth='d455' if noisy else 'clean',
                               seconds=14. if far else 10., profiles=profiles,
                               levels=waist.LEVELS, vx=.50 if far else .45)
    result = runner(setup, paper.Config('v8', *waist.VARIANTS[args.variant]),
                    args.output.parent / 'simulation')
    assert (result['physics_hz'], result['policy_hz'], result['delay_applied_ms']) == (
        500, 50, {3: 16, 4: 20}[delay])
    assert result['camera']['depth_noise'] == noisy
    assert len(result['episodes']) == args.num_envs and all(online.capture_updates)
    result.update(checkpoint_sha256=PIN, tracker_cpu_ms=online.cpu_ms,
                  tracker_capture_updates=online.capture_updates)
    result['options']['model'] = 'waist_hm_h4_v2'
    for row in result['episodes'].values():
        row.pop('plan_ms', None)
        if not flat:
            row['stair_criterion'] = row['survival_s'] >= setup.seconds and row['dz_m'] >= .80
    paper.save_json(args.output, result)


def aggregate(rows, suite):
    flat = suite == 'A'
    if suite == 'F':
        # The historical aggregate asserts the suite-wide count. The same
        # formulas apply to each level, including tick-weighted rates.
        assert len(rows) == 12
        source = hm.patch(inspect.getsource(foothold.aggregate),
                          '    assert len(rows) == 12\n', '')
        scope = dict(vars(foothold))
        exec(compile(source, __file__, 'exec'), scope)
        summarize = scope['aggregate']
    else:
        def summarize(group):
            result = dict(paper.screen_rank(group), **paper.overall(group))
            passes = sum(row['survival_rate' if flat else 'stair_criterion'] for row in group)
            result.update(episodes=len(group), passes=passes, pass_rate=passes / len(group),
                          mean_dz_m=paper.mean([r['dz_m'] for r in group]),
                          mean_dx_m=paper.mean([r['dx_m'] for r in group]),
                          vx_actual_mean=paper.mean([r['vx_actual_mean'] for r in group]))
            return result

    groups = defaultdict(list)
    for row in rows:
        groups[row['profile'] if flat else str(row['level'])].append(row)
    result = summarize(rows)
    result.update(max_knee_mean_rad=paper.mean([r['max_knee_rad'] for r in rows]))
    result['per_profile' if flat else 'per_level'] = {
        key: dict(summarize(group), max_knee_mean_rad=paper.mean([r['max_knee_rad'] for r in group]))
        for key, group in sorted(groups.items())}
    return result


def below(value, limit):
    return value is not None and value < limit


def comparison(state, baseline_f):
    v2 = read(waist.SUMMARY) if waist.SUMMARY.exists() else {}
    v1b = read(HERE / 'waist_hm_v1b_eval_summary.json')

    def suite_rows(runs, prefix):
        return [episode for key, run in runs.items() if key.startswith(prefix)
                for episode in run['episodes'].values()]

    v2_results = {}
    for suite, variants in v2.get('results', {}).items():
        v2_results[suite] = {variant: aggregate(suite_rows(v2['runs'], suite + '/' + variant + '/'), suite)
                             for variant in variants}
    teacher = {'F': aggregate(suite_rows(baseline_f['batches'], 'teacher/'), 'F')}
    teacher_a = paper.HERE / 'v8_cmdcfg_suiteA.json'
    teacher_b = paper.HERE / 'v8_cmdcfg_suiteBC.json'
    if teacher_a.exists() and teacher_b.exists():
        teacher['A'] = aggregate(suite_rows(read(teacher_a)['runs'], 'teacher/'), 'A')
        archived_stairs = read(teacher_b)['runs']
        for suite in ('B-15ms', 'B-20ms'):
            prefix = 'B_' + suite[2:] + '_clean/teacher/'
            rows = suite_rows(archived_stairs, prefix)
            # Recompute with the waist v2 finish-height criterion.
            rows = [dict(row, stair_criterion=row['survival_s'] >= 10. and row['dz_m'] >= .80)
                    for row in rows]
            assert len(rows) == 12
            teacher[suite] = aggregate(rows, suite)
    v2_results['F'] = {variant: aggregate(suite_rows(baseline_f['batches'], key + '/'), 'F')
                       for variant, key in hm.F_KEYS.items()}
    v1b_results = {suite: {variant: aggregate(suite_rows(v1b['runs'], suite + '/' + variant + '/'), suite)
                          for variant in variants}
                   for suite, variants in v1b['results'].items()}
    return dict(teacher=teacher, waist_v2=dict(best_cfg=v2.get('best_cfg'), results=v2_results),
                waist_hm_v1b=v1b_results,
                waist_hm_h4=read(HERE / 'waist_hm_h4_phase1_eval.json')['results'],
                waist_hm_h4_v2=state['results'],
                sources=dict(teacher=[str(path) for path in (foothold.SUMMARY, teacher_a, teacher_b)
                                      if path.exists()], waist_v2=[str(waist.SUMMARY), str(foothold.SUMMARY)],
                             waist_hm_v1b=str(HERE / 'waist_hm_v1b_eval_summary.json'),
                             waist_hm_h4=str(HERE / 'waist_hm_h4_phase1_eval.json')))


def benchmark():
    _, _, marker = checkpoint()
    baseline_f = read(foothold.SUMMARY)
    state = dict(checkpoint_sha256=PIN, gate4b=marker['gate4b'],
                 standing_command_probe=marker['standing_command_probe'], runs={}, results={},
                 start_free_gib=disk(True), complete=False)
    if PHASE1.exists():
        state = read(PHASE1)
        assert state['checkpoint_sha256'] == PIN

    def evaluate(suite, variants, destination):
        flat = suite == 'A'
        seeds = (601, 602, 603) if suite.startswith('unseen-') else waist.SEEDS
        for variant in variants:
            episodes, cpu = [], []
            for seed in seeds:
                for batch in range(2 if flat else 1):
                    key = '{}/{}/{}/{}'.format(suite, variant, seed, batch)
                    if key not in state['runs']:
                        disk(True)
                        print('START', key, flush=True)
                        with tempfile.TemporaryDirectory(prefix='h4_v2_eval_batch_', dir=HERE) as directory:
                            output = Path(directory) / 'result.json'
                            subprocess.run([sys.executable, '-u', __file__, '--suite', suite,
                                            '--variant', variant, '--seed', str(seed), '--batch', str(batch),
                                            '--num-envs', '3' if flat else '4', '--output', str(output)],
                                           check=True, timeout=1200)
                            run = read(output)
                        if suite == 'F':
                            reference = baseline_f['batches']['waist_v2_off/{}'.format(seed)]
                            for name, row in run['episodes'].items():
                                expected = reference['episodes'][name]
                                assert row['terrain_geometry_sha256'] == expected['terrain_geometry_sha256']
                                assert abs(row['lead_in_m'] - 2.2) < .002
                        state['runs'][key] = run
                        state['free_gib'] = disk(True)
                        paper.save_json(destination, state)
                        print('DONE', key, flush=True)
                    run = state['runs'][key]
                    episodes.extend(run['episodes'].values())
                    cpu.extend(run['tracker_cpu_ms'])
            assert len(episodes) == (18 if flat else 12)
            state['results'].setdefault(suite, {})[variant] = dict(
                aggregate(episodes, suite), tracker_cpu_ms=hm.timing(cpu))
            paper.save_json(destination, state)

    evaluate('A', VARIANTS, PHASE1)
    evaluate('B-20ms', GUIDED, PHASE1)
    evaluate('F', GUIDED, PHASE1)
    results = state['results']

    def rank(variant):
        f, b, a = (results[suite][variant] for suite in ('F', 'B-20ms', 'A'))
        false_lift = f['far_approach_false_lift_rate']
        return (-sum(row['passes'] for row in (f, b, a)),
                float('inf') if false_lift is None else false_lift,
                f['swing_riser_scuff_count'], a['mean_cost'])

    best = min(GUIDED, key=rank)
    a, b, f = (results[suite][best] for suite in ('A', 'B-20ms', 'F'))
    profile = a['per_profile']['fwd_0.35']
    clean = profile['mean_cost'] <= .22
    fast = dict(suite_a_18_of_18=a['passes'] == 18, fwd_035_clean=clean,
                stairs=f['passes'] >= 8 or b['passes'] >= 10)
    state.update(s_best=best, selection='overall passed episodes out of 42; ties by Suite F false lift, scuffs, Suite A cost',
                 fast_gate=dict(checks=fast, passed=all(fast.values())),
                 tracker_cpu_ms=hm.timing([value for run in state['runs'].values()
                                           for value in run['tracker_cpu_ms']]),
                 free_gib=disk(True), complete=True)
    for variant, summary in results['A'].items():
        for name, row in summary['per_profile'].items():
            print('SUITE A', variant, name, json.dumps({
                key: row[key] for key in ('passes', 'mean_cost', 'vx_actual_mean',
                                         'stop_speed_m_s', 'max_knee_mean_rad')
            }), flush=True)
    checkpoint()
    paper.save_json(PHASE1, state)
    print('PHASE1', json.dumps(state['fast_gate']), best, flush=True)
    if not all(fast.values()):
        return

    if FULL.exists():
        state = read(FULL)
        assert state['checkpoint_sha256'] == PIN and state['s_best'] == best
        results = state['results']
    state['complete'] = False
    for suite, variants in (
        ('B-20ms', ('off',)), ('B-15ms', VARIANTS), ('B-20ms-d455', ('off', best)),
        ('unseen-B-20ms', ('off', best)), ('unseen-B-20ms-d455', ('off', best)),
        ('F', ('off',)),
    ):
        evaluate(suite, variants, FULL)
    checks = dict(suite_a_18_of_18=a['passes'] == 18, suite_a_cost=below(a['mean_cost'], .165),
                  suite_a_stop=below(a['stop_speed_m_s'], .015),
                  b20_passes=b['passes'] >= 10, b20_d455_passes=results['B-20ms-d455'][best]['passes'] >= 10,
                  unseen_b20_passes=results['unseen-B-20ms'][best]['passes'] >= 9,
                  unseen_b20_d455_passes=results['unseen-B-20ms-d455'][best]['passes'] >= 9,
                  suite_f_passes=f['passes'] >= 9,
                  suite_f_false_lift=below(f['far_approach_false_lift_rate'], .06),
                  suite_f_first_lift_dx=below(f['first_step_lift_dx_m'], .50),
                  suite_f_tread_edge=below(f['stance_tread_edge_violation_rate'], .20),
                  suite_f_scuffs=f['swing_riser_scuff_count'] < 20)
    comparison_rows = comparison(state, baseline_f)
    checkpoint()
    state.update(comparison=comparison_rows, gate4=dict(checks=checks, passed=all(checks.values())),
                 tracker_cpu_ms=hm.timing([value for run in state['runs'].values()
                                           for value in run['tracker_cpu_ms']]),
                 free_gib=disk(True), complete=True)
    paper.save_json(FULL, state)
    print('GATE4', json.dumps(state['gate4']), flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--suite', choices=('A', 'B-20ms', 'B-15ms', 'B-20ms-d455',
                                            'unseen-B-20ms', 'unseen-B-20ms-d455', 'F'))
    parser.add_argument('--variant', choices=VARIANTS)
    parser.add_argument('--seed', type=int)
    parser.add_argument('--batch', type=int, default=0)
    parser.add_argument('--num-envs', type=int, choices=(3, 4), default=4)
    parser.add_argument('--output', type=Path)
    args = parser.parse_args()
    if args.suite:
        worker(args)
    else:
        benchmark()
