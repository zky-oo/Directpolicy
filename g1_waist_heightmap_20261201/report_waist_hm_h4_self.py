"""Render collection, training and matched Phase 1 results as Markdown."""
import csv
import json
import math
from pathlib import Path

HERE = Path(__file__).resolve().parent


def read(name):
    return json.loads((HERE / name).read_text())


def value(x, digits=3):
    return '—' if x is None else ('{:.%df}' % digits).format(x)


def percent(x):
    return value(None if x is None else 100. * x, 2)


def table(lines, headers, rows):
    lines.extend(['', '| ' + ' | '.join(headers) + ' |',
                  '| ' + ' | '.join(['---'] * len(headers)) + ' |'])
    lines.extend('| ' + ' | '.join(map(str, row)) + ' |' for row in rows)


def render():
    c = read('h4_self_dagger_collection_summary.json')
    lines = ['# Track 2 filtered student self-imitation', '', '## Collection', '',
             '{} of {} candidate episodes qualified. Collection status was {}.'.format(
                 c['kept_episodes'], c['total_candidates'], c['status']),
             'Free space was {:.2f} GiB at start, at least {:.2f} GiB at batch checkpoints, '
             'and {:.2f} GiB at collection end.'.format(*(c[k] / 2**30 for k in (
                 'start_free_bytes', 'minimum_observed_free_bytes', 'free_bytes')))]
    groups = ('self_far', 'self_std', 'all')
    table(lines, ['Group', 'L4 kept / tried', 'L5', 'L6', 'L7', 'Valid / eligible anchors', 'Retention (%)'],
          [[g, *['{}/{}'.format(c['kept_by_group_and_level'][g][str(l)],
                               c['candidates_by_group_and_level'][g][str(l)]) for l in (4, 5, 6, 7)],
            '{valid}/{eligible}'.format(**c['window_filter_retention'][g]),
            value(c['window_filter_retention'][g]['percent'], 2)] for g in groups])
    failures = ('survival', 'joint_limit_excess', 'dz', 'far_false_lift', 'tread_edge', 'scuffs', 'valid_windows')
    lines.extend(['', 'Failure counts overlap where an episode failed multiple checks.'])
    table(lines, ['Group', 'Level', *failures], [[g, l, *[
        c['rejection_histogram_by_group_and_level'][g][str(l)].get(f, 0) for f in failures]]
        for g in groups for l in (4, 5, 6, 7)])
    lines.extend(['', 'No Teacher action was executed. A standing target filled causal sensor history, then '
                  'the student controlled the robot directly. Imitation labels are the last PD target applied '
                  'in each control tick. The recorder verified equality with the next observation’s previous target.',
                  '', '## Training and Phase 1', ''])
    if not c['passed']:
        return lines + ['The collection gate blocked training and Phase 1. Keep waist_hm_h4 as the baseline '
                        'and defer Phase 2 and ONNX refresh for this track.']
    if not (HERE / 'waist_hm_h4_self_weights/completed.json').exists():
        return lines + ['Training completion receipt is unavailable.']
    t = read('waist_hm_h4_self_weights/completed.json')
    lines.append('{} optimizer steps. Oldest-six-frame invariance diff was {}.'.format(
        t['optimizer_steps'], t['oldest6_invariance']['diff']))
    table(lines, ['Gate 4B', 'Command cosine', 'Null independence', 'Scale-one parity'],
          [[t['gate4b'][k] for k in ('passed', 'cmd_cos', 'null_indep', 'scale_one_parity')]])
    losses = t['losses']
    table(lines, ['Loss', 'Train before', 'Train after', 'Validation before', 'Validation after'],
          [[k, *[value(losses[m][p][k], 6) for p in ('train', 'val') for m in ('before', 'after')]]
           for k in sorted(losses['before']['train']) if k != 'adjacent'])
    with (HERE / 'waist_hm_h4_self_weights/loss_curve.csv').open() as stream:
        last = list(csv.DictReader(stream))[-1]
    lines.extend(['', 'At step 2000 the batch adjacent loss was {:.6f}. The before/after evaluator '
                  'uses single anchors and does not evaluate adjacent loss.'.format(float(last['adjacent']))])
    p = t['standing_command_probe']['variants']['cfg_step2_s1.2']
    lines.extend(['', 'The diagnostic s1.2 offline response at 0.35 m/s was {:.6f} rad.'.format(
        p['breakaway_l2_rad']['0.35'])])
    ep = 'waist_hm_h4_self_phase1_eval.json'
    if not (HERE / ep).exists() or not read(ep)['complete']:
        return lines + ['', 'Phase 1 evaluation is incomplete.']
    e = read(ep)
    lines.extend(['', 'Baseline is waist_hm_h4. Self is waist_hm_h4_self. Rows match seeds, terrain and CFG.'])
    episode_rows = []
    for suite in ('A', 'B-20ms', 'F'):
        lines.extend(['', '### Suite ' + suite])
        flat = suite == 'A'
        pass_key = 'survival_rate' if flat else 'stair_criterion'
        rows = []
        for variant, result in e['results'][suite].items():
            matched = []
            for k, pairs in e['paired_episodes'].items():
                if not k.startswith(suite + '/' + variant + '/'):
                    continue
                seed = k.split('/')[2]
                for name, pair in pairs.items():
                    data = [pair[m] for m in ('waist_hm_h4', 'waist_hm_h4_self')]
                    matched.append(data)
                    def paired(field, fmt):
                        return ' → '.join(fmt(r.get(field)) for r in data)
                    episode_rows.append([suite, variant, seed, name, paired(pass_key, lambda x: str(int(x))),
                        paired('dz_m', value), paired('dx_m', value), paired('first_step_lift_dx_m', value),
                        paired('far_approach_false_lift_rate', percent),
                        paired('stance_tread_edge_violation_rate', percent),
                        paired('swing_riser_scuff_count', lambda x: '—' if x is None else str(x))])
            for i, (label, r) in enumerate((('Baseline', e['baseline_results'][suite][variant]), ('Self', result))):
                meas = [x[i] for x in matched]
                count = '{}/{}'.format(sum(x[pass_key] for x in meas), len(meas))
                if flat:
                    p = r['per_profile']['fwd_0.35']
                    tail = [value(r['mean_cost'], 4), value(p['vx_actual_mean']), value(p['mean_cost'], 4),
                            value(math.degrees(r['max_knee_mean_rad']), 1)]
                else:
                    tail = [value(r.get('mean_dz_m')), percent(r.get('far_approach_false_lift_rate')),
                            value(r.get('first_step_lift_dx_m')), percent(r.get('stance_tread_edge_violation_rate')),
                            r.get('swing_riser_scuff_count', '—')]
                rows.append([variant, label, count, *tail])
        headers = ['Mean cost', 'Fwd 0.35 (m/s)', 'Fwd 0.35 cost', 'Mean episode max knee (°)'] if flat else [
                   'Mean dz (m)', 'False lift (%)', 'Lift dx (m)', 'Tread edge (%)', 'Scuffs']
        table(lines, ['CFG', 'Model', 'Pass', *headers], rows)
    lines.extend(['', '### Decision', '',
                  'Keep waist_hm_h4 as the baseline. Defer Phase 2 and the ONNX refresh for this checkpoint. '
                  'Every CFG setting lost Suite A survival, and neither guided setting completed B-20ms. '
                  'The offline gate checks and training loss do not establish closed-loop stability.'])
    lines.extend(['', '### Matched episodes', '', 'Cells give baseline → self. Suite F supplies the foothold metrics.'])
    table(lines, ['Suite', 'CFG', 'Seed', 'Episode', 'Pass', 'dz (m)', 'Travel dx (m)', 'Lift dx (m)', 'False lift (%)',
                  'Tread edge (%)', 'Scuffs'], episode_rows)
    return lines


if __name__ == '__main__':
    (HERE / 'waist_hm_h4_self_report.md').write_text('\n'.join(render()) + '\n')

