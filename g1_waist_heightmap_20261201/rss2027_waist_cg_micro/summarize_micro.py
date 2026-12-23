"""Validate the complete micro-supplement and write the paired analysis."""
import argparse
from collections import Counter
from itertools import product
import json
import math
from pathlib import Path
import statistics
import sys

import numpy as np

ROOT = Path(__file__).resolve().parent
WAVE = ROOT.parent / 'rss2027_waist_wave2'
sys.path.insert(0, str(WAVE))
from summarize_wave2 import (BOOTSTRAP_SEED, N_BOOT, PROFILES, bootstrap_means, bootstrap_paired,
                             cluster_means, paired_counts, percentile95, sha, signed_rank)

ARCHIVE = WAVE / 'exp23a_dagger_cfg_waist.json'
OUTPUT = ROOT / 'waist_v2_predactor_cg_flat48.json'
DEV = (501, 502, 503)
UNSEEN = (601, 602, 603, 604, 605)
SPLITS = {'flat_dev': DEV, 'flat_unseen': UNSEEN, 'combined': DEV + UNSEEN}
BASELINES = {1.: 'off', 1.1: 'cfg_step2_s1.1', 1.2: 'cfg_step2_s1.2', 1.3: 'cfg_step2_s1.3'}
GUIDED = ('cg_coh_0.5', 'cg_coh_1.0')
DISPLAY_ARMS = ('off', 'cfg_step2_s1.2', 'cfg_step2_s1.3', *GUIDED)
METRICS = ('mean_cost', 'tracking_cost', 'stop_cost')
DESCRIPTIVES = (*METRICS, 'dz_m', 'plan_ms_mean', 'plan_ms_p95')
CHECKPOINT = '75d8c9e671e4ba567e27a69226619f513dd75714e4c572db1ddb728940ba3639'
CAMERA = 'fb381e39c33ad2e49c3dfbd42a040d7ea69e463d73513be78e0abe7adfcf955e'


def read(path):
    return json.loads(path.read_text())


def key(row):
    return (row['spec']['seed'], row['spec']['profile'])


def summarize(rows):
    return dict(episodes=len(rows), survivors=sum(row['metrics']['survived'] for row in rows),
                **{metric: statistics.mean(row['metrics'][metric] for row in rows)
                   for metric in DESCRIPTIVES})


def bootstrap(differences, seeds):
    if not set(seeds).intersection(DEV) or not set(seeds).intersection(UNSEEN):
        return bootstrap_paired(differences, seeds)
    rng = np.random.default_rng(BOOTSTRAP_SEED)
    cohorts = []
    for cohort in (DEV, UNSEEN):
        cohort_values = [(value, seed) for value, seed in zip(differences, seeds) if seed in cohort]
        values, blocks = zip(*cohort_values)
        cohorts.append(bootstrap_means(cluster_means(values, blocks), rng) * len(cohort_values))
    return percentile95((cohorts[0] + cohorts[1]) / len(seeds))


def compare(pairs):
    seeds = [key(treatment)[0] for treatment, _ in pairs]
    binary = [(a['metrics']['survived'], b['metrics']['survived']) for a, b in pairs]
    counts = Counter(binary)
    survival = paired_counts(counts[True, True], counts[True, False], counts[False, True], counts[False, False])
    survival.update(treatment_survivors=sum(a for a, _ in binary), control_survivors=sum(b for _, b in binary),
                    seed_block_bootstrap_95_ci=bootstrap([int(a)-int(b) for a, b in binary], seeds))
    costs = {}
    for metric in METRICS:
        diffs = [a['metrics'][metric] - b['metrics'][metric] for a, b in pairs]
        costs[metric] = dict(mean_difference=statistics.mean(diffs),
                             seed_block_bootstrap_95_ci=bootstrap(diffs, seeds), **signed_rank(diffs))
    return dict(survived=survival, **costs)


def collect():
    archived = read(ARCHIVE)
    assert archived['complete']
    baseline_rows = [row for row in archived['episodes']
                     if row['spec']['model'] == 'waist_v2' and row['spec']['kind'] == 'flat'
                     and row['spec']['s_cmd'] in BASELINES]
    arms = {name: {} for name in (*BASELINES.values(), *GUIDED)}
    for row in baseline_rows:
        index = arms[BASELINES[row['spec']['s_cmd']]]
        assert key(row) not in index
        index[key(row)] = row
    batches = []
    for arm, seed in product(GUIDED, DEV + UNSEEN):
        batch = read(ROOT / 'batches' / (arm + '_' + str(seed) + '.json'))
        assert batch['complete'] and batch['num_envs'] == len(batch['episodes']) == 6
        assert batch['arm'] == arm and batch['seed'] == seed and batch['smoke'] is None
        assert batch['cfg_mode'] == 'off' and batch['guidance_mode'] == 'coherent'
        assert batch['guidance_scale'] == float(arm.split('_')[-1])
        for row in batch['episodes']:
            pair = key(row)
            comparator = arms['off'][pair]
            assert pair[0] == seed and pair not in arms[arm] and row['spec'] == comparator['spec']
            assert row.keys() == comparator.keys()
            assert row['metrics'].keys() == comparator['metrics'].keys()
            assert row['metrics']['guidance_updates'] == row['metrics']['replans'] > 0
            arms[arm][pair] = row
        batches.append({key: value for key, value in batch.items() if key != 'episodes'})

    expected = set(product(DEV + UNSEEN, PROFILES))
    assert len(batches) == 16 and len(expected) == 48 and len(baseline_rows) == 192
    assert all(set(index) == expected for index in arms.values())
    assert {batch['gpu'] for batch in batches} == {0, 1, 2}
    for arm in arms.values():
        for row in arm.values():
            assert type(row['metrics']['survived']) is bool
            assert all(math.isfinite(row['metrics'][metric]) for metric in DESCRIPTIVES)
            assert row['spec']['delay_ms'] == row['audit']['actuator_delay_ms'] == 20
            assert row['audit']['seconds'] == 10.
            assert row['audit']['camera']['camera_pose_sha256'] == CAMERA
            assert row['audit']['camera']['simulator_pose_verified'] and not row['audit']['camera']['depth_noise']
            assert row['audit']['checkpoint_sha256'] == CHECKPOINT

    smoke = read(ROOT / 'smoke.json')
    assert smoke['complete'] and smoke['seed'] == 501 and smoke['guidance_scale'] == .5
    assert smoke['smoke']['nonzero_gradient_calls'] == smoke['smoke']['gradient_calls'] > 0
    assert smoke['smoke']['matching_schemas'] == 6
    deltas = {metric: [] for metric in (*METRICS, 'dz_m')}
    survival_matches = 0
    for row in smoke['episodes']:
        baseline = arms['off'][key(row)]
        row['gpu'] = smoke['gpu']
        assert row.keys() == baseline.keys() and row['metrics'].keys() == baseline['metrics'].keys()
        observed = arms[GUIDED[0]][key(row)]
        survival_matches += observed['metrics']['survived'] == row['metrics']['survived']
        for metric, values in deltas.items():
            values.append(abs(observed['metrics'][metric] - row['metrics'][metric]))
    smoke['production_repeat'] = dict(survival_matches=survival_matches,
                                       max_abs_metric_delta={metric: max(values) for metric, values in deltas.items()})
    latency = read(ROOT / 'latency.json')
    assert latency['complete'] and latency['physical_gpu'] == 0 and latency['warmup'] == 25
    assert latency['iterations'] >= 250
    assert len(latency['latency']['FP32']) == 4
    assert all(result['valid'] and len(result['samples_ms']) == result['n'] >= 250
               for result in latency['latency']['FP32'].values())

    summary, contrasts, episode_rows = {}, {}, []
    for split, seeds in SPLITS.items():
        pairs = list(product(seeds, PROFILES))
        summary[split] = {}
        for arm, index in arms.items():
            summaries = {profile: summarize([index[seed, profile] for seed in seeds]) for profile in PROFILES}
            summary[split][arm] = dict(**summarize([index[p] for p in pairs]), per_profile=summaries)
        contrasts[split] = []
        for arm, control in product(GUIDED, ('off', 'cfg_step2_s1.2')):
            matches = [(arms[arm][p], arms[control][p]) for p in pairs]
            by_profile = {profile: compare([(a, b) for a, b in matches if key(a)[1] == profile])
                          for profile in PROFILES}
            contrasts[split].append(dict(treatment=arm, reference=control, **compare(matches), per_profile=by_profile))
    for arm, index in arms.items():
        episode_rows.extend(dict(row, arm=arm, split='flat_dev' if seed in DEV else 'flat_unseen')
                            for (seed, _), row in sorted(index.items()))
    config_path = ROOT.parent.parent / 'g1_waist_d455_20261201' / 'export_waist_v2_cmdcfg' / 'export_step2_s1.2.json'
    export = read(config_path)
    protocol = dict(model='waist_v2', cfg_mode='off', guidance_mode='coherent', guidance_scales=[.5, 1.],
                    num_envs=6, delay_ms=20, seconds=10., precision='deterministic FP32 ATen / math SDPA',
                    profiles=PROFILES, split_seeds=SPLITS, pinned_checkpoint_sha256=CHECKPOINT, camera_sha256=CAMERA)
    return dict(complete=True, module='waist_v2_predactor_cg_flat48', protocol=protocol,
                provenance=dict(ref_exp23a=str(ARCHIVE), ref_exp23a_sha256=sha(ARCHIVE),
                                cfg_static_onnx_export_manifest=str(config_path),
                                cfg_static_onnx_export_manifest_sha256=sha(config_path),
                                cfg_static_onnx_export_metadata=export),
                methods=dict(paired_by=['seed', 'profile'],
                             signed_rank='exact two-sided conditional sign-randomization, midranks, drop zero differences',
                             survival='exact two-sided paired McNemar and paired Newcombe Method 10',
                             bootstrap='percentile, seed blocks with profiles kept together, stratified by split for combined',
                             closed_loop_latency='episode-weighted mean of each episode mean/p95, no pooling, concurrent simulations',
                             p_values='unadjusted; episode-wise tests do not model correlation among profiles sharing a seed'),
                bootstrap_replicates=N_BOOT, bootstrap_rng_seed=BOOTSTRAP_SEED, smoke=smoke, batches=batches,
                summary=summary, paired_contrasts=contrasts, latency_benchmark=latency, episodes=episode_rows)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('-o', '--output', choices=('-',), default='-')
    parser.parse_args()
    if OUTPUT.exists():
        data = read(OUTPUT)
        assert data['complete'] and data['module'] == 'waist_v2_predactor_cg_flat48'
    else:
        data = collect()
        pending = OUTPUT.with_suffix('.partial')
        pending.write_text(json.dumps(data, indent=2, allow_nan=False) + '\n')
        pending.replace(OUTPUT)
    from render_micro import render
    render(data)


if __name__ == '__main__':
    main()

