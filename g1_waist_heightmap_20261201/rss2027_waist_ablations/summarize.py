"""Wave 1B matched replays, paired inference, and Markdown reporting."""
from collections import defaultdict
from itertools import combinations
import hashlib
import math
from pathlib import Path
import statistics

import numpy as np

from runner import (AV, AV20, CONTENT, DELAYS, LEADS, MASKED, MODELS, R20, R200,
                    ROOT, SUMMARY_NAMES, WORK, cache, guard, jobs21, jobs22,
                    read, sanity_jobs, write)

ENDPOINTS = ('first_tread_loaded_support', 'full_stair_ascent_pass')
TRACES = ('raw', 'issued')
THRESHOLD = 1e-6
Z = 1.959963984540054
NEWCOMBE = 'https://www.eiti.uottawa.ca/~nat/Courses/csi5388/Newcombe.1998.pdf'
A200 = 'AlwaysVis-200ms-blendON'
A200OFF = 'AlwaysVis-200ms-blendOFF'
A20OFF = 'AlwaysVis-20ms-blendOFF'
R200OFF = 'Reveal-200ms-blendOFF'
R20OFF = 'Reveal-20ms-blendOFF'
EXP21_CONTRASTS = {
    'waist_v2': [(R20, R200), (R200, R200OFF), (A200, R200),
                 (AV20, A200), (A200OFF, R200OFF), (R20, R20OFF)],
    'pm3d_r2': [(MASKED, R20), (R20, R20OFF), (AV20, A200),
                (A200, A200OFF), (AV20, A20OFF)],
}


def stats(values):
    values = [float(v) for v in values if v is not None]
    if not values:
        return dict(n=0, min=None, median=None, max=None)
    return dict(n=len(values), min=min(values), median=statistics.median(values), max=max(values))


def mean(values):
    values = [v for v in values if v is not None]
    return statistics.mean(values) if values else None


def wilson(k, n):
    p = k / n
    center = p + Z**2/(2*n)
    half = Z * math.sqrt(p*(1-p)/n + Z**2/(4*n*n))
    denominator = 1 + Z**2/n
    return [max(0., (center-half)/denominator), min(1., (center+half)/denominator)]


def rate(values):
    n, k = len(values), sum(values)
    return dict(count=k, n=n, percent=100*k/n, wilson95=wilson(k, n))


def paired_counts(both, wins, losses, neither):
    n = both + wins + losses + neither
    kx, ky = both + wins, both + losses
    px, py = kx/n, ky/n
    delta = px-py
    determinant = both*neither-wins*losses
    numerator = max(0, determinant-n/2) if determinant > 0 else determinant
    denominator = math.sqrt(kx*(n-kx)*ky*(n-ky))
    rho = numerator/denominator if denominator else 0.
    lx, ux = wilson(kx, n)
    ly, uy = wilson(ky, n)

    def half(a, b):
        return math.sqrt(max(0., a*a - 2*rho*a*b + b*b))

    discordant = wins + losses
    p = min(1., 2*sum(math.comb(discordant, i) for i in range(min(wins, losses)+1)) / 2**discordant)
    return dict(n=n, W=wins, L=losses, T=both+neither, both_pass=both, both_fail=neither,
                risk_difference=delta, mcnemar_p_exact_two_sided=p,
                newcombe95=[delta-half(px-lx, uy-py), delta+half(ux-px, py-ly)])


def stats_self_test():
    sample = paired_counts(20, 12, 2, 16)
    assert np.allclose(sample['newcombe95'], [.0562, .3292], atol=.00005), sample
    assert paired_counts(18, 0, 0, 2)['mcnemar_p_exact_two_sided'] == 1
    assert paired_counts(0, 5, 0, 15)['mcnemar_p_exact_two_sided'] == .0625
    assert paired_counts(20, 0, 0, 0)['newcombe95'][0] < 0
    reverse = paired_counts(20, 2, 12, 16)
    assert np.allclose(sample['newcombe95'], [-x for x in reversed(reverse['newcombe95'])])


def paired(left, right):
    out = {}
    for endpoint in ENDPOINTS:
        a = [bool(row[endpoint]) for row in left]
        b = [bool(row[endpoint]) for row in right]
        assert len(a) == len(b) == 20
        out[endpoint] = paired_counts(sum(x and y for x,y in zip(a,b)), sum(x and not y for x,y in zip(a,b)),
                                      sum(y and not x for x,y in zip(a,b)), sum(not (x or y) for x,y in zip(a,b)))
    return out


def load(job):
    row = read(job.output)
    path = WORK/'jobs'/row['trace']
    row['trace_sha256'] = hashlib.sha256(path.read_bytes()).hexdigest()
    with np.load(path, allow_pickle=False) as raw:
        trace = {key: raw[key] for key in raw.files}
    for key in TRACES:
        assert trace[key].shape == (row['frames'], 29)
        assert np.all(np.isfinite(trace[key]))
    assert trace['pre_hashes'].shape == (row['frames'],)
    boundaries = trace['plan_starts'][1:]
    raw_jump = trace['raw'][boundaries] - trace['raw'][boundaries-1]
    issued_jump = trace['issued'][boundaries] - trace['issued'][boundaries-1]
    for name, jump in (('raw_plan_boundary_jump', raw_jump), ('plan_boundary_jump', issued_jump)):
        row[name+'_l2_mean'] = float(np.linalg.norm(jump, axis=1).mean()) if len(jump) else None
        row[name+'_linf_max'] = float(np.abs(jump).max()) if len(jump) else None
    active = np.arange(row['frames']) >= row['first_ready_tick']
    for key in TRACES:
        flags = (np.abs(trace[key]-trace['q']) > .8).any(axis=1) & active
        assert np.array_equal(flags, trace[key+'_gap_guard'])
        assert int(flags.sum()) == row[key+'_gap_guard_count']
    clip = trace['slew_clipped_components_per_substep']
    assert len(clip) == 10*row['frames'] and float(clip.sum()/(29*len(clip))) == row['slew_clip_fraction']
    assert np.isfinite(row['torque_saturated_fraction']) and 0 <= row['torque_saturated_fraction'] <= 1
    if row['model'] == 'pm3d_r2':
        assert 'one_step_per_stair_ratio' in row and 'stance_tread_edge_violation_rate' in row
    if row['arm'].startswith('AlwaysVis'):
        assert row['depth_bank_fallback_count'] == 0
    assert row['gpu'] == job.gpu, (job.tag, row['gpu'], job.gpu)
    return row, trace


def earliest(*ticks):
    present = [tick for tick in ticks if tick is not None]
    return min(present) if present else None


def tick_of(row):
    return row['trigger']['tick'] if row['trigger'] is not None else None


def compare(a, b, pretrigger, prearrival):
    left, x = a
    right, y = b
    common = min(left['frames'], right['frames'])
    pretrigger = min(common, common if pretrigger is None else pretrigger)
    prearrival = min(common, common if prearrival is None else prearrival)
    mismatches = int(np.count_nonzero(x['pre_hashes'][:prearrival] != y['pre_hashes'][:prearrival]))
    out = dict(left=left['arm'], right=right['arm'], pretrigger_ticks=pretrigger,
               prearrival_ticks=prearrival, pre_hash_mismatch_count=mismatches,
               terrain_sha_mismatch_count=int(left['terrain_geometry_sha256'] != right['terrain_geometry_sha256']),
               pretrigger_max_abs_rad={}, prearrival_max_abs_rad={})
    for k in TRACES:
        gap = np.max(np.abs(x[k][:common]-y[k][:common]), axis=1)
        hits = np.flatnonzero(gap > THRESHOLD)
        out[k+'_divergence_ms'] = int(hits[0])*20 if len(hits) else None
        out[k+'_divergence_from_audit_boundary_ms'] = (int(hits[0])-prearrival)*20 if len(hits) else None
        out['pretrigger_max_abs_rad'][k] = float(np.max(gap[:pretrigger], initial=0))
        out['prearrival_max_abs_rad'][k] = float(np.max(gap[:prearrival], initial=0))
    return out


def paired_replay(a, b, exp):
    left, right = a[0], b[0]
    arms = (left['arm'], right['arm'])
    l_arm, r_arm = arms
    is_vis = [arm.startswith('AlwaysVis') for arm in arms]
    masked = [arm == MASKED or arm.startswith('Reveal-') for arm in arms]
    if all(masked):
        triggers = [tick_of(left), tick_of(right)]
        if exp in ('21', 'sanity'):
            assert triggers[0] == triggers[1], (left['job'], right['job'], triggers)
        trigger = earliest(*triggers)
        arrival = earliest(left['arrival_tick'], right['arrival_tick'])
    elif all(is_vis):
        trigger = earliest(tick_of(left), tick_of(right))
        arrival = earliest(left['effective_switch_tick'], right['effective_switch_tick'])
    elif all(arm.startswith('Stale-Depth-') for arm in arms):
        # The first delivery of the faster of two otherwise identical queues.
        trigger = arrival = earliest(left['first_depth_available_tick'], right['first_depth_available_tick'])
    else:
        # Sensor content or availability is already a treatment at the first
        # native delivery. Histories are expected to differ beyond that tick.
        trigger = arrival = 2
    check = compare(a, b, trigger, arrival)
    check['shared_prefix_verified'] = (check['pre_hash_mismatch_count'] == 0 and
        check['terrain_sha_mismatch_count'] == 0 and
        all(value == 0. for metric in ('pretrigger_max_abs_rad', 'prearrival_max_abs_rad')
            for value in check[metric].values()))
    return check


def sanity():
    guard()
    stats_self_test()
    rows = {job.model+' '+job.arm: load(job) for job in sanity_jobs() if job.arm != 'Flat-Cache'}
    with np.load(WORK/'flat_walk.npz', allow_pickle=False) as flat:
        flat_metadata = dict(frames=len(flat['depth_mm']), mode=str(flat['mode']),
                             source_profile=str(flat['source_profile']), camera_sha256=str(flat['camera_sha256']),
                             sha256=hashlib.sha256((WORK/'flat_walk.npz').read_bytes()).hexdigest())
    assert flat_metadata['mode'] == 'flat' and flat_metadata['frames'] >= 25
    all_pairs = {}
    observations = {}
    for model in MODELS:
        model_data = {row[0]['arm']: row for key,row in rows.items() if key.startswith(model+' ')}
        reference = AV20 if model == 'waist_v2' else AV
        checks = [paired_replay(model_data[x], model_data[y], 'sanity')
                  for x,y in combinations(model_data, 2)]
        for check in checks:
            assert check['shared_prefix_verified'], check
        all_pairs[model] = checks
        live, stale = model_data[reference][0], model_data['Stale-Depth-500ms'][0]
        assert live['first_ready_tick'] == stale['first_ready_tick'], (live, stale)
        assert stale['first_depth_available_tick'] == live['first_depth_available_tick']+25
        if model == 'pm3d_r2':
            assert stale['sparse_first_ingest_tick'] == live['sparse_first_ingest_tick']+25
        for arm in ('Sentinel-Valid1', 'Flat-Floor-Spoof'):
            row = model_data[arm][0]
            assert row['injected_frames'] == row['depth_frames']
            assert row['injected_valid_min'] == 1.
            assert (row['injected_depth_min_mm'] == 2000) == (arm == 'Sentinel-Valid1')
            assert row['camera_sha256'] == flat_metadata['camera_sha256']
        if model == 'waist_v2':
            for arm in (R200, R200OFF):
                row = model_data[arm][0]
                check = paired_replay(model_data[MASKED], model_data[arm], 'sanity')
                assert row['arrival_tick'] is not None and row['effective_switch_tick'] == row['arrival_tick']
                assert all(check[k+'_divergence_ms'] is not None and
                           check[k+'_divergence_ms'] >= row['arrival_tick'] * 20 > 0 for k in TRACES), check
                assert row['plan_boundary_jump_l2_mean'] > 0 and row['plan_boundary_jump_linf_max'] > 0
                assert 0 <= row['slew_clip_fraction'] <= 1
            assert paired_replay(model_data[R200], model_data[R200OFF], 'sanity')['issued_divergence_ms'] is not None
            for live_arm, reveal_arm in ((A200, R200), (A200OFF, R200OFF)):
                always, revealed = model_data[live_arm][0], model_data[reveal_arm][0]
                assert tick_of(always) == tick_of(revealed)
                assert always['effective_switch_tick'] == revealed['effective_switch_tick']
        observations[model] = {arm: row for arm,(row, _) in model_data.items()}
    write(WORK/'sanity.json', dict(gate_pass=True, config=dict(seed=601, level=5, distance=.25),
                                 flat_cache=flat_metadata, episodes=observations, paired_replays=all_pairs))
    print('WAVE 1B SANITY PASS', flush=True)


def summarize_arm(rows, audits):
    out = {endpoint: rate([row[endpoint] for row in rows]) for endpoint in ENDPOINTS}
    averages = {
        'mean_dz_m': 'dz_m', 'survival_s_mean': 'survival_s',
        'plan_boundary_jump_l2_mean': 'plan_boundary_jump_l2_mean',
        'raw_plan_boundary_jump_l2_mean': 'raw_plan_boundary_jump_l2_mean',
        'slew_clip_fraction_mean': 'slew_clip_fraction', 'raw_gap_guard_count_mean': 'raw_gap_guard_count',
        'issued_gap_guard_count_mean': 'issued_gap_guard_count',
        'torque_saturated_fraction_mean': 'torque_saturated_fraction',
        'one_step_per_stair_ratio': 'one_step_per_stair_ratio',
        'stance_tread_edge_violation_rate': 'stance_tread_edge_violation_rate',
    }
    out.update({label: mean(row.get(k) for row in rows) for label,k in averages.items()})
    out.update(plan_boundary_jump_linf_max=stats(row['plan_boundary_jump_linf_max'] for row in rows)['max'],
               raw_plan_boundary_jump_linf_max=stats(row['raw_plan_boundary_jump_linf_max'] for row in rows)['max'],
               depth_bank_fallback_count_total=sum(row['depth_bank_fallback_count'] for row in rows),
               pretrigger_max_abs_rad={k:max(a['pretrigger_max_abs_rad'][k] for a in audits) for k in TRACES},
               prearrival_max_abs_rad={k:max(a['prearrival_max_abs_rad'][k] for a in audits) for k in TRACES},
               pre_hash_mismatch_count=sum(a['pre_hash_mismatch_count'] for a in audits),
               terrain_sha_mismatch_count=sum(a['terrain_sha_mismatch_count'] for a in audits),
               arrival_to_ref_contact_ms=stats(row.get('arrival_to_ref_contact_ms') for row in rows),
               arrival_to_ref_contact_tick_ms=stats(row.get('arrival_to_ref_contact_tick_ms') for row in rows),
               median_contact_fallback_n=sum(row['contact_fallback'] for row in rows),
               triggered_n=sum(row['trigger'] is not None for row in rows),
               switched_n=sum(row['effective_switch_tick'] is not None for row in rows),
               control_ready_tick=stats(row['first_ready_tick'] for row in rows),
               sparse_first_ingest_tick=stats(row['sparse_first_ingest_tick'] for row in rows))
    for k in TRACES:
        by_opponent = defaultdict(list)
        for a in audits:
            opponent = a['left'] if rows[0]['arm'] == a['right'] else a['right']
            by_opponent[opponent].append(a[k+'_divergence_ms'])
        out[k+'_divergence_ms'] = {arm: stats(values) for arm,values in by_opponent.items()}
    if rows[0]['model'] == 'pm3d_r2':
        transitions = sum(row['total_climb_transitions'] for row in rows)
        stance_ticks = sum(row['climbing_stance_foot_ticks'] for row in rows)
        out.update(one_step_per_stair_ratio_pooled=(sum(row['one_step_transitions'] for row in rows)
                                                   / transitions if transitions else None),
                   one_step_total_transitions=transitions,
                   stance_tread_edge_violation_rate_pooled=(sum(row['tread_edge_violation_ticks'] for row in rows)
                                                            / stance_ticks if stance_ticks else None),
                   stance_tread_total_ticks=stance_ticks)
    return out


def verify_scenario(jobs):
    episodes = [load(job) for job in jobs]
    for left, right in combinations(episodes, 2):
        check = paired_replay(left, right, jobs[0].exp)
        if not check['shared_prefix_verified']:
            write(WORK/'failed_replay.json', dict(left=left[0]['job'], right=right[0]['job'], replay=check))
            raise AssertionError((left[0]['job'], right[0]['job'], check))


def summarize(exp, model, jobs):
    scenarios = defaultdict(list)
    for job in jobs:
        scenarios[(job.seed, job.level, job.distance)].append(job)
    assert len(scenarios) == 20
    per_arm, pair_checks = defaultdict(list), defaultdict(list)
    per_scenario = []
    for (seed, level, distance), group in sorted(scenarios.items()):
        guard()
        episodes = {job.arm: load(job) for job in group}
        for row, _ in episodes.values():
            per_arm[row['arm']].append(row)
        hashes = {row['terrain_geometry_sha256'] for row,_ in episodes.values()}
        assert len(hashes) == 1, (model, seed, level, distance, hashes)
        checks = []
        for left, right in combinations(episodes.values(),2):
            check = paired_replay(left, right, exp)
            assert check['shared_prefix_verified'], (model, seed, level, distance, check)
            checks.append(check)
            pair_checks[check['left']].append(check)
            pair_checks[check['right']].append(check)
        if exp == '21':
            reference = episodes[R20][0]
            for arm, (row, _) in episodes.items():
                if arm.startswith('AlwaysVis-') and arm != AV20:
                    assert tick_of(row) == tick_of(reference)
                    if reference['arrival_tick'] is not None and row['frames'] > reference['arrival_tick']:
                        assert row['effective_switch_tick'] == reference['arrival_tick']
                if arm.startswith('Reveal-') and arm != R20:
                    assert row['arrival_tick'] == reference['arrival_tick']
        else:
            ref = episodes[AV][0]
            for arm, (row, _) in episodes.items():
                if arm.startswith('Stale-'):
                    assert row['first_depth_available_tick'] == ref['first_depth_available_tick'] + row['depth_delay_ms']//20
                    if model == 'pm3d_r2':
                        assert row['sparse_first_ingest_tick'] == ref['sparse_first_ingest_tick'] + row['depth_delay_ms']//20
                    row['controller_activation_delta_ticks_vs_alwaysvis'] = row['first_ready_tick'] - ref['first_ready_tick']
        per_scenario.append(dict(seed=seed, level=level, distance_m=distance,
                                 terrain_geometry_sha256=next(iter(hashes)),
                                 episodes={arm: row for arm,(row, _) in episodes.items()}, replay=checks))
    comparisons = (EXP21_CONTRASTS[model] if exp == '21' else
                   [(arm, ref) for arm in per_arm if arm not in (AV, MASKED) for ref in (AV, MASKED)])
    paired_results = [dict(left=a, right=b, metrics=paired(per_arm[a], per_arm[b])) for a,b in comparisons]
    return dict(wave='1B', experiment='2.'+exp[-1], model=model, complete=True, paired_scenarios=20,
                episode_count=sum(map(len,per_arm.values())), endpoints=list(ENDPOINTS),
                methods=dict(binomial_ci='Wilson 95%', paired_ci='Newcombe 1998 method 10',
                             reference=NEWCOMBE, mcnemar='exact binomial two-sided, unadjusted',
                             threshold_rad=THRESHOLD, control_tick_ms=20, physics_substep_ms=2,
                             divergence_ms='absolute simulation time at first component difference > threshold',
                             shared_prefix='full causal state and arrived depth checked until the first arm treatment',
                             plan_jumps='issued and unblended 29-joint target changes from preceding tick to plan boundary',
                             slew='all joint components across all 500 Hz physics substeps',
                             pm_foothold_summary='means over defined episodes and separately pooled denominators'),
                arms={arm:summarize_arm(rows,pair_checks[arm]) for arm,rows in per_arm.items()},
                paired_contrasts=paired_results, scenarios=per_scenario)


def full():
    guard()
    stats_self_test()
    gate = read(WORK/'sanity.json')
    assert gate['gate_pass']
    data = {}
    for exp in ('21','22'):
        for model in MODELS:
            data[exp,model] = summarize(exp, model, jobs21(model) if exp=='21' else jobs22(model))
    assert sum(d['episode_count'] for d in data.values()) == 820
    for key, summary in data.items():
        write(ROOT/SUMMARY_NAMES[key], summary)
    print('WAVE 1B COMPLETE', {d['model']+' '+d['experiment']:d['episode_count'] for d in data.values()}, flush=True)


def table(headers, rows):
    print()
    for row in (headers, ['---']*len(headers), *rows):
        print('| '+' | '.join(map(str,row))+' |')
    print()


def fmt(value, digits=3):
    return '—' if value is None else '{:.{}f}'.format(value,digits)


def support_ci(metrics):
    low, high = [100*x for x in metrics['wilson95']]
    return '{}/{} ({:.0f}%, {:.1f}–{:.1f}%)'.format(metrics['count'],metrics['n'],metrics['percent'],low,high)


def report_arms(data, arms, lead=False):
    headers = ['Arm', 'First support (Wilson 95% CI)', 'Full ascent (Wilson 95% CI)', 'Mean Δz m',
               'Mean survival s', 'Issued jump L2 / L∞ rad','Slew %','Raw / issued gap guards',
               'Torque sat. %','Fallback total']
    if lead:
        headers += ['Arrival n/20; min / median / max ms', 'Median-reference n']
    if data['model']=='pm3d_r2':
        headers += ['One-step / edge violations % (pooled)']
    rows = []
    for arm in arms:
        r = data['arms'][arm]
        values = [arm, *(support_ci(r[k]) for k in ENDPOINTS), fmt(r['mean_dz_m']),fmt(r['survival_s_mean'],2),
                  fmt(r['plan_boundary_jump_l2_mean'])+' / '+fmt(r['plan_boundary_jump_linf_max']),
                  fmt(100*r['slew_clip_fraction_mean'],2),
                  fmt(r['raw_gap_guard_count_mean'],1)+' / '+fmt(r['issued_gap_guard_count_mean'],1),
                  fmt(100*r['torque_saturated_fraction_mean']),r['depth_bank_fallback_count_total']]
        if lead:
            a = r['arrival_to_ref_contact_ms']
            values += [str(a['n'])+'/20 · '+' / '.join(fmt(a[k],1) for k in ('min','median','max')),
                       r['median_contact_fallback_n']]
        if data['model']=='pm3d_r2':
            m = [r[k] for k in ('one_step_per_stair_ratio_pooled','stance_tread_edge_violation_rate_pooled')]
            values += [' / '.join(fmt(100*x if x is not None else None,1) for x in m)]
        rows.append(values)
    table(headers,rows)


def report_contrasts(data):
    def format_metric(r):
        lo, hi = [x*100 for x in r['newcombe95']]
        return '{}/{}/{} · {:+.0f} [{:+.1f}, {:+.1f}] · {:.4g}'.format(
            r['W'],r['L'],r['T'],100*r['risk_difference'],lo,hi,r['mcnemar_p_exact_two_sided'])

    table(['Left vs right','First support W/L/T · Δ pp [95% CI] · p','Full ascent W/L/T · Δ pp [95% CI] · p'],
          [(r['left']+' vs '+r['right'],*(format_metric(r['metrics'][k]) for k in ENDPOINTS))
           for r in data['paired_contrasts']])


def series(data, arms, endpoint):
    return ', '.join(str(data['arms'][arm][endpoint]['count'])+'/20' for arm in arms)


def assessment(data):
    print('## Scientific assessment\n')
    for model in MODELS:
        result = data['21',model]
        print('### '+model+' commitment and blending\n')
        for row in result['paired_contrasts']:
            r = row['metrics'][ENDPOINTS[1]]
            low, high = [100*x for x in r['newcombe95']]
            print('- {} versus {} changed full ascent by {:+.0f} percentage points (95% CI {:+.1f} to {:+.1f}, p={:.4g}).'.format(
                row['left'],row['right'],100*r['risk_difference'],low,high,r['mcnemar_p_exact_two_sided']))
        print()
    print('The late-reveal 20 versus 200 ms contrast isolates commitment with blending on. The same-commitment blend pairs estimate the benefit or cost of blending. '
          'The 200 ms reveal versus AlwaysVis contrasts compare prior visual access with the same switch and blend schedule. '
          'The two Exp 2.1 distances share seeds and terrain levels. The tests and intervals use the requested scenario pairs, and inference beyond this grid is limited by those repeated conditions and the discordant-pair counts.\n')

    print('### Lead time, stale vision, and validity\n')
    waist = data['22','waist_v2']
    leads = ['Reveal-Lead-{}ms'.format(ms) for ms in LEADS]
    print('For nominal leads of {} ms, waist_v2 first support was {} and full ascent was {}. '
          'The corresponding median actual leads were {} ms among episodes with delivery. Positive leads mean delivery preceded reference contact.'.format(
              ', '.join(map(str,LEADS)),series(waist,leads,ENDPOINTS[0]),series(waist,leads,ENDPOINTS[1]),
              ', '.join(fmt(waist['arms'][a]['arrival_to_ref_contact_ms']['median'],1) for a in leads)))
    for endpoint, label in zip(ENDPOINTS,('first-support','full-ascent')):
        counts = [waist['arms'][a][endpoint]['count'] for a in leads]
        crossings = [i for i in range(len(counts)-1) if counts[i]>=10 and counts[i+1]<10]
        if len(crossings)==1 and all(a>=b for a,b in zip(counts,counts[1:])):
            i = crossings[0]
            print('The {} rate crossed 50% between nominal leads of {} and {} ms on this grid.'.format(label,LEADS[i],LEADS[i+1]))
        else:
            print('The {} results did not establish a monotonic 50% crossing on this grid.'.format(label))
    print()
    for model in MODELS:
        result = data['22',model]
        delayed = [AV]+['Stale-Depth-{}ms'.format(ms) for ms in DELAYS]
        flags = [*CONTENT,AV]
        print('For **{}**, 0, 100, 200, 300, and 500 ms delays yielded first support of {} and full ascent of {}. '
              'Masked depth, forced-valid sentinel, forced-valid flat depth, and live stairs yielded first support of {} and full ascent of {}.\n'.format(
                  model,series(result,delayed,ENDPOINTS[0]),series(result,delayed,ENDPOINTS[1]),
                  series(result,flags,ENDPOINTS[0]),series(result,flags,ENDPOINTS[1])))
    print('Sentinel changes the validity input at fixed 2.0 m depth. Flat replay changes depth content at fixed asserted validity. '
          'PM3D projects valid sentinel pixels into its sparse map, so its flag manipulation can also change the resulting point cloud. '
          'Flat replay asserts validity even for the native 2.0 m fill pixels.\n')


def report():
    guard()
    gate = read(WORK/'sanity.json')
    first = read(WORK/'sanity_first_attempt.json')
    data = {key:read(ROOT/name) for key,name in SUMMARY_NAMES.items()}
    assert gate['gate_pass'] and all(row['complete'] for row in data.values())
    print('# Waist-Unified RSS 2027 Tier-2 · Wave 1B\n')
    print('InterHuman completed **820 IsaacGym episodes** on three RTX 3090 GPUs, plus sanity runs and flat-walk capture. '
          'Every matrix arm retained 20 paired scenarios. The outcomes below are simulation results.\n')
    print('## Harness and sanity gate\n')
    waist = gate['episodes']['waist_v2']
    tick, arrival = waist[R200]['trigger']['tick'], waist[R200]['arrival_tick']
    print('All AlwaysVis episodes used the native selector and had zero custom fallback calls. The seed 601, level 5, d=0.25 m sanity passed. '
          'The distance trigger occurred at tick {} and the first revealed frame became available at tick {}. '
          'The matched AlwaysVis and reveal commitment arms used both of those ticks, with the effective commitment and blend switch at frame availability. '
          'Before that boundary the reveal comparisons had exactly 0.0 rad raw and issued divergence. The live comparison against AlwaysVis-20ms had identical pre-trigger hashes.\n'.format(tick,arrival))
    print('The initial cross-GPU sanity pair had {:.5f} rad of pre-arrival raw difference. A same-GPU retry still drifted on two always-visible comparisons. The final replay pinned FP32 ATen convolutions and math attention, disabled TF32 and fused attention dispatch, and kept each scenario on one GPU. '
          'Across the full matrices, terrain SHA mismatch counts and shared-prefix hash mismatch counts were zero. '
          'A shared prefix ends when a pair first receives different sensor inputs or switches controller settings. Content and delay pairs can therefore have short shared prefixes.\n'.format(
              first['cross_gpu_example']['prearrival_max_abs_rad']['raw']))
    checks = {(x['left'],x['right']):x for x in gate['paired_replays']['waist_v2']}
    table(['Sanity arm vs Keep-Masked','Raw / issued divergence ms','Issued boundary jump L2 rad','Slew %'],
          [(a,' / '.join(str(checks[MASKED,a][k+'_divergence_ms']) for k in TRACES),
            fmt(waist[a]['plan_boundary_jump_l2_mean']),fmt(100*waist[a]['slew_clip_fraction'],2)) for a in (R200,R200OFF)])
    pm = gate['episodes']['pm3d_r2']
    print('Blend ON applies the native three-tick blend with the prior plan shifted by the elapsed commitment. Blend OFF suspends it at the matched switch. '
          'The flat cache contains {} rendered walking frames from the pinned D455 camera. Both models verified forced validity 1 and the requested sentinel and flat values. '
          'At 500 ms delay PM3D first ingested depth at tick {} versus tick {} live. '
          'Each ingestion was checked against delivery time and aligned using the capture-time pose. Proprioception and odometry remained live. Invalid depth slots preserved controller startup while the stale buffer filled and were excluded from PM3D ingestion.\n'.format(
              gate['flat_cache']['frames'],pm['Stale-Depth-500ms']['sparse_first_ingest_tick'],pm[AV]['sparse_first_ingest_tick']))
    print('Action divergence is the first 20 ms tick at which any joint differs by more than 1e-6 rad. Issued jump uses the prior tick and first tick of each new plan. '
          'The JSONs also carry unblended jumps. Gap counts use a 0.8 rad threshold. Slew is measured over joint components and 500 Hz substeps. '
          'Paired p-values are exact two-sided McNemar tests and are unadjusted. Paired 95% intervals use Newcombe method 10. [Newcombe (1998)]({})\n'.format(NEWCOMBE))
    for model in MODELS:
        result = data['21',model]
        print('## Exp 2.1 · '+model+'\n')
        report_arms(result,result['arms'])
        report_contrasts(result)
    for model in MODELS:
        result = data['22',model]
        print('## Exp 2.2 · '+model+'\n')
        if model=='waist_v2':
            print('### A · Contact-referenced reveal\n')
            report_arms(result,[AV]+['Reveal-Lead-{}ms'.format(ms) for ms in LEADS],lead=True)
        print('### B · Stale depth\n')
        report_arms(result,[AV]+['Stale-Depth-{}ms'.format(ms) for ms in DELAYS])
        print('### C · Validity and content\n')
        report_arms(result,[*CONTENT,AV])
        report_contrasts(result)
    assessment(data)
    print('### Anomalies and analysis boundaries\n')
    for model in MODELS:
        a,b = data['21',model],data['22',model]
        unswitched = {arm:20-row['switched_n'] for arm,row in a['arms'].items()
                      if arm not in (MASKED,AV20) and row['switched_n']<20}
        no_ref = sum(case['episodes'][AV]['first_tread_support_tick'] is None for case in b['scenarios'])
        startup = sum(bool(row.get('controller_activation_delta_ticks_vs_alwaysvis'))
                      for case in b['scenarios'] for row in case['episodes'].values())
        print('- {} had {} missing live reference contacts and {} stale episodes with a different activation tick from the live reference. {}'.format(
            model,no_ref,startup,'Unswitched Exp 2.1 trials by arm were '+', '.join('{} {}'.format(*x) for x in unswitched.items())+'.'
            if unswitched else 'All intervention trials reached their effective switch.'))
    print('- The waist contact ladder used the cohort median when a reference episode missed the tread. '
          'Conditional timing summaries use observed delivery, and endpoint rates retain all 20 episodes per rung.')
    print('- Waist_v2 uses the pinned long-stair outcome and PM3D uses the 14 s Suite R outcome. '
          'PM3D pooled foothold rates use eligible stair transitions and climbing stance-foot ticks as denominators.')
    print('- The Wave 1A files were verified against the pre-run SHA-256 manifest.')


if __name__ == '__main__':
    import sys
    report() if sys.argv[1:] == ['--report'] else full()
