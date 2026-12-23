"""Validate Wave 2 outputs, summarize matched comparisons, and print the report."""
import argparse
from collections import defaultdict
import csv
import hashlib
import json
import math
from pathlib import Path
import statistics

import numpy as np

from runner_wave2_batch import valid_gpu


ROOT = Path(__file__).resolve().parent
N_BOOT = 10000
BOOTSTRAP_SEED = 272027
Z = 1.959963984540054
CAMERA_SHA = 'fb381e39c33ad2e49c3dfbd42a040d7ea69e463d73513be78e0abe7adfcf955e'
ARCHIVE_SHA = '71a662dec079eaa92264fd8a0d72cf7c1f8508e5717d97e8120235220704b3c1'
ARCHIVE_DENSE_SHA = '98657a94c90f0f572a447c032109e0d71bf1c42a757b6672311167fd589bf2c7'
WAIST_V2_SHA = '75d8c9e671e4ba567e27a69226619f513dd75714e4c572db1ddb728940ba3639'
ENDPOINTS = ('first_tread_loaded_support', 'full_stair_ascent_pass')
FLAT_METRICS = ('mean_cost', 'tracking_cost', 'stop_cost')
STAIR_MEANS = ('mean_dz_m', 'one_step_per_stair_ratio',
               'stance_tread_edge_violation_rate', 'mean_vx_m_s')
MODEL_METRICS = ('parameter_count', 'visual_token_count', 'history_window_length',
                 'visual_tokens_per_frame', 'visual_frames')
PROFILES = ('fwd_0.35', 'fwd_0.50', 'inplace_left', 'inplace_right',
            'walk_turn_left', 'walk_turn_right')
LIVE = 'LiveVis-50Hz'
STEPPED = 'SteppedVis-200ms-50HzProprio'
COMMIT = 'AlwaysVis-200ms-blendON'
FILENAMES = {
    '23a': 'exp23a_dagger_cfg_waist.json',
    '23b': 'exp23b_visual_token_waist.json',
    '23c': 'exp23c_frontend_ab_waist.json',
    '24a': 'exp24a_training_ablations_waist.json',
    '24b': 'exp24b_interface_control_waist.json',
}


def read_json(path):
    return json.loads(path.read_text())


def write_json(path, data):
    pending = path.with_suffix('.partial')
    pending.write_text(json.dumps(data, allow_nan=False, indent=2) + '\n')
    pending.replace(path)


def sha(path):
    digest = hashlib.sha256()
    with path.open('rb') as content:
        for block in iter(lambda: content.read(2**20), b''):
            digest.update(block)
    return digest.hexdigest()


def finite_mean(values):
    values = [float(value) for value in values if value is not None]
    if not all(map(math.isfinite, values)):
        raise ValueError('Nonfinite metric')
    return statistics.mean(values) if values else None


def wilson(k, n):
    p = k / n
    center = p + Z**2 / (2*n)
    half = Z * math.sqrt(p * (1-p) / n + Z**2 / (4*n*n))
    scale = 1 + Z**2 / n
    return max(0., (center-half)/scale), min(1., (center+half)/scale)


def paired_counts(both, wins, losses, neither):
    """Newcombe (1998) paired Method 10, as validated in Wave 1B."""
    n = both + wins + losses + neither
    kx, ky = both + wins, both + losses
    px, py = kx/n, ky/n
    delta = px - py
    det = both*neither - wins*losses
    numerator = max(0, det - n/2) if det > 0 else det
    denom = math.sqrt(kx*(n-kx)*ky*(n-ky))
    rho = numerator/denom if denom else 0.
    lx, ux = wilson(kx, n)
    ly, uy = wilson(ky, n)

    def half(a, b):
        return math.sqrt(max(0., a*a - 2*rho*a*b + b*b))

    discordant = wins + losses
    p = min(1., 2*sum(math.comb(discordant, i) for i in range(min(wins, losses)+1))
            / 2**discordant)
    return dict(n=n, W=wins, L=losses, T=both+neither, both_pass=both, both_fail=neither,
                risk_difference=delta, mcnemar_p_exact_two_sided=p,
                newcombe_method10_95_ci=[delta-half(px-lx, uy-py), delta+half(ux-px, py-ly)])


def signed_rank(deltas):
    """Exact sign-randomization distribution of Wilcoxon ranks, midranks for ties."""
    differences = [float(d) for d in deltas if d != 0]
    ordered = sorted(differences, key=abs)
    doubled_ranks = []
    start = 0
    while start < len(ordered):
        stop = start + 1
        while stop < len(ordered) and abs(ordered[stop]) == abs(ordered[start]):
            stop += 1
        doubled_ranks.extend([start+stop+1] * (stop-start))
        start = stop
    w_plus = sum(rank for rank, diff in zip(doubled_ranks, ordered) if diff > 0)
    total = sum(doubled_ranks)
    observed = abs(2*w_plus-total)
    counts = [1] + [0] * total
    for rank in doubled_ranks:
        for i in range(total, rank-1, -1):
            counts[i] += counts[i-rank]
    extreme = sum(number for value, number in enumerate(counts)
                  if abs(2*value-total) >= observed)
    return dict(n_pairs=len(deltas), n_nonzero=len(ordered), W_plus=w_plus/2,
                wilcoxon_p_exact_two_sided=extreme / 2**len(ordered))


def bootstrap_means(values, rng):
    values = np.asarray(values, dtype=np.float64)
    return values[rng.integers(0, len(values), size=(N_BOOT, len(values)))].mean(axis=1)


def percentile95(replicates):
    return np.percentile(replicates, [2.5, 97.5]).tolist()


def cluster_means(values, clusters):
    by_cluster = defaultdict(list)
    for value, cluster in zip(values, clusters):
        by_cluster[cluster].append(value)
    sizes = {len(group) for group in by_cluster.values()}
    if len(sizes) != 1:
        raise ValueError('Unequal scenario counts per seed in a balanced design')
    return [statistics.mean(items) for _, items in sorted(by_cluster.items())]


def bootstrap_paired(deltas, seeds):
    seed_means = cluster_means(deltas, seeds)
    return percentile95(bootstrap_means(seed_means, np.random.default_rng(BOOTSTRAP_SEED)))


def bootstrap_independent_seeds(unseen, dev, unseen_seeds, dev_seeds):
    rng = np.random.default_rng(BOOTSTRAP_SEED)
    u = bootstrap_means(cluster_means(unseen, unseen_seeds), rng)
    d = bootstrap_means(cluster_means(dev, dev_seeds), rng)
    return percentile95(u-d)


def binary(row, name):
    value = row['metrics'][name]
    if not isinstance(value, (int, bool)) or value not in (0, 1):
        raise ValueError('Expected Boolean {} for {}'.format(name, row['id']))
    return bool(value)


def scenario(row):
    spec = row['spec']
    return spec['seed'], spec.get('profile') if spec['kind'] == 'flat' else spec.get('level')


def pair(a, b):
    left = {scenario(row): row for row in a}
    right = {scenario(row): row for row in b}
    if len(left) != len(a) or len(right) != len(b) or left.keys() != right.keys():
        raise ValueError('Pairing scenarios do not match')
    pairs = [(left[k], right[k]) for k in sorted(left)]
    for x, y in pairs:
        hashes = [r['audit'].get('terrain_geometry_sha256') or
                  r['audit'].get('geometry_sha256') for r in (x,y)]
        if all(hashes) and hashes[0] != hashes[1]:
            raise ValueError('Paired terrain mismatch for {} and {}'.format(x['id'], y['id']))
    return pairs


def compare_binary(pairs, endpoint, use_cluster_bootstrap=True):
    x = [binary(a, endpoint) for a, _ in pairs]
    y = [binary(b, endpoint) for _, b in pairs]
    out = paired_counts(sum(a and b for a,b in zip(x,y)), sum(a and not b for a,b in zip(x,y)),
                        sum(b and not a for a,b in zip(x,y)), sum(not (a or b) for a,b in zip(x,y)))
    if use_cluster_bootstrap:
        out['cluster_by_seed_bootstrap95'] = bootstrap_paired(
            [int(a)-int(b) for a,b in zip(x,y)], [a['spec']['seed'] for a,_ in pairs])
    return out


def metric_value(row, name):
    value = row['metrics'][name]
    if value is None:
        return None
    if not math.isfinite(value):
        raise ValueError('Nonfinite {} for {}'.format(name, row['id']))
    return float(value)


def cost_comparison(pairs, metric):
    records = []
    for a, b in pairs:
        x, y = metric_value(a, metric), metric_value(b, metric)
        if x is None or y is None:
            raise ValueError('Missing flat cost in paired {}: {}, {}'.format(metric, a['id'], b['id']))
        records.append((x-y, a['spec']['seed']))
    deltas, seeds = zip(*records)
    return dict(signed_rank(deltas), mean_difference=statistics.mean(deltas),
                cluster_by_seed_bootstrap95=bootstrap_paired(deltas, seeds))


def split_comparison(dev_rows, unseen_rows, metric, off_dev=None, off_unseen=None):
    def data(rows, reference):
        if reference is not None:
            return [(a['spec'], metric_value(a, metric)-metric_value(b, metric))
                    for a,b in pair(rows, reference)]
        return [(row['spec'], metric_value(row, metric)) for row in rows]

    dev, unseen = data(dev_rows, off_dev), data(unseen_rows, off_unseen)
    d_profiles = cluster_means([v for _,v in dev], [s['profile'] for s,_ in dev])
    u_profiles = cluster_means([v for _,v in unseen], [s['profile'] for s,_ in unseen])
    d, u = [v for _,v in dev], [v for _,v in unseen]
    differences = [a-b for a,b in zip(u_profiles, d_profiles)]
    return dict(
        signed_rank(differences), mean_difference=statistics.mean(differences),
        paired_profile_bootstrap95=percentile95(
            bootstrap_means(differences, np.random.default_rng(BOOTSTRAP_SEED))),
        independent_seed_block_bootstrap95=bootstrap_independent_seeds(
            u,d,[s['seed'] for s,_ in unseen],[s['seed'] for s,_ in dev]),
        n_dev_seeds=len({s['seed'] for s,_ in dev}),
        n_unseen_seeds=len({s['seed'] for s,_ in unseen}),
        dev_mean=statistics.mean(d), unseen_mean=statistics.mean(u),
        profile_differences=dict(zip(sorted(PROFILES), differences)),
    )


def flat_metrics(rows):
    aggregate = {name: finite_mean(metric_value(row, name) for row in rows)
                 for name in FLAT_METRICS}
    return dict(aggregate, n=len(rows), survivors=sum(binary(row, 'survived') for row in rows))


def stair_metrics(rows):
    aggregate = {}
    for name in ENDPOINTS:
        k = sum(binary(row, name) for row in rows)
        aggregate[name] = dict(passes=k, n=len(rows), rate=k/len(rows), wilson95=wilson(k,len(rows)))
    aggregate.update({name: finite_mean(metric_value(row, name) for row in rows)
                      for name in STAIR_MEANS})
    aggregate['metric_denominators'] = {name: sum(row['metrics'][name] is not None for row in rows)
                                        for name in STAIR_MEANS}
    for name in MODEL_METRICS:
        values = {row['metrics'][name] for row in rows}
        if len(values) != 1 or None in values:
            raise ValueError('Inconsistent {} for {}'.format(name, rows[0]['spec']['model']))
        aggregate[name] = values.pop()
    return aggregate


def gather(root, manifest):
    groups = defaultdict(lambda: defaultdict(list))
    seen = set()
    expected_checkpoints={name: item['checkpoint']['sha256']
                          for name,item in manifest['provenance']['models'].items()}
    for job in manifest['jobs']:
        job_id = job['id']
        if job_id in seen:
            raise ValueError('Duplicate job {}'.format(job_id))
        seen.add(job_id)
        spec = job['spec']
        result = read_json(root/'jobs'/(job_id+'.json'))
        if result['spec'] != spec:
            raise ValueError('Job {} spec mismatch'.format(job_id))
        audit = result['audit']
        gpu = audit.get('gpu')
        if not valid_gpu(job, gpu):
            raise ValueError('Job {} has invalid physical GPU {}'.format(job_id, gpu))
        if spec['kind'] == 'train':
            expected_checkpoints[spec['model']] = result['metrics']['completion']['checkpoint_sha256']
        else:
            camera = audit.get('camera',{})
            if camera.get('camera_pose_sha256') != CAMERA_SHA:
                raise ValueError('Job {} has unexpected camera calibration'.format(job_id))
            if audit.get('checkpoint_sha256') != expected_checkpoints[spec['model']]:
                raise ValueError('Job {} checkpoint SHA conflicts with its pin'.format(job_id))
            if spec.get('also_det_reg') and audit.get('det_reg_checkpoint_sha256') != expected_checkpoints['waist_det_reg']:
                raise ValueError('Multimodality deterministic peer SHA conflict')
        result['spec'] = spec
        result.update(id=job_id, gpu=gpu)
        for use in job.get('uses', []):
            variant = spec.get('visual', 'shared')
            s_cmd = float(spec.get('s_cmd', 1))
            s_vis = spec.get('s_vis') if variant == 'channels' else None
            axis = (use['cell'], spec['model'], s_cmd, s_vis, spec.get('delay_ms'))
            groups[use['module']][axis].append(result)
    return groups


def expect(groups, cell, model, scale=1., vis=None, delay=None):
    matches = [rows for (c,m,s,v,d),rows in groups.items()
               if c == cell and m == model and s == scale and v == vis and (delay is None or delay == d)]
    if len(matches) != 1:
        raise ValueError('Expected one cell for {} {} {} {} {}'.format(cell,model,scale,vis,delay))
    return matches[0]


def subset(rows, seeds, conditions):
    target = {(seed, condition) for seed in seeds for condition in conditions}
    actual = {scenario(row) for row in rows}
    if target != actual or len(target) != len(rows):
        raise ValueError('Incomplete or duplicate {} scenarios. Missing {}. Extra {}.'
                         .format(rows[0]['spec'], sorted(target-actual), sorted(actual-target)))


def cell_record(axis, rows):
    cell, model, scale, vis, delay = axis
    return dict(cell=cell, model=model, s_cmd=scale, s_vis=vis, delay_ms=delay,
                protocol=rows[0]['spec'].get('protocol'),
                job_ids=[row['id'] for row in rows])


def comparison(cells, left, right, endpoints, **metadata):
    pairs = pair(left, right)
    return dict(metadata, contrast=cells, comparisons={
        name: compare_binary(pairs, name) for name in endpoints
    })


def exp23a(groups):
    cells, contrasts, all_splits, interactions = [], [], [], []
    comparisons_by_cfg = {}
    for axis, rows in sorted(groups.items()):
        cell, model, scale, _, _ = axis
        flat = cell.startswith('flat')
        subset(rows, range(501,504) if cell == 'flat_dev' else range(601,606),
               PROFILES if flat else (4,5,6,7))
        metrics = flat_metrics(rows) if flat else stair_metrics(rows)
        if flat:
            metrics['per_profile'] = {name: flat_metrics([r for r in rows if r['spec']['profile']==name])
                                      for name in PROFILES}
        cells.append(dict(cell_record(axis, rows), metrics=metrics))
        if scale == 1:
            continue
        off = expect(groups, cell, model)
        paired_cfg = comparison('CFG vs off', rows, off, ('survived',) if flat else ENDPOINTS,
                                cell=cell, model=model, s_cmd=scale)
        if flat:
            pairs = pair(rows,off)
            paired_cfg['costs'] = {m: cost_comparison(pairs,m) for m in FLAT_METRICS}
        contrasts.append(paired_cfg)
        comparisons_by_cfg[(cell,model,scale)] = paired_cfg
    for cohort, (pre,post), scales in (
        (('flat_dev','flat_unseen','stairs_clean','stairs_noisy'), ('waist_v1','waist_v2'), (1.,1.1,1.2,1.3)),
        (('flat_unseen','stairs_r'), ('pm3d_v1','pm3d_r2'), (1.,1.1,1.2,1.25,1.3)),
    ):
        for cell in cohort:
            flat = cell.startswith('flat')
            for scale in scales:
                a, b = expect(groups,cell,post,scale), expect(groups,cell,pre,scale)
                paired_dagger = comparison('Post-DAgger vs Pre-DAgger', a,b,
                                           ('survived',) if flat else ENDPOINTS,
                                           cell=cell, model=post, reference_model=pre, s_cmd=scale)
                if flat:
                    pairs = pair(a,b)
                    paired_dagger['costs'] = {m: cost_comparison(pairs,m) for m in FLAT_METRICS}
                contrasts.append(paired_dagger)
                if scale != 1.:
                    measure = ('survived',) + FLAT_METRICS if flat else ENDPOINTS
                    p = comparisons_by_cfg[(cell,pre,scale)]
                    q = comparisons_by_cfg[(cell,post,scale)]
                    for name in measure:
                        getter = ((lambda r,m: metric_value(r,m)) if name in FLAT_METRICS
                                  else (lambda r,m: int(binary(r,m))))
                        blocks = [pair(arm, expect(groups,cell,mod))
                                  for arm,mod in ((a,post),(b,pre))]
                        delta = [[getter(x,name)-getter(y,name) for x,y in block] for block in blocks]
                        effect = [post_d-pre_d for post_d,pre_d in zip(*delta)]
                        if name in FLAT_METRICS:
                            pre_d = p['costs'][name]['mean_difference']
                            post_d = q['costs'][name]['mean_difference']
                        else:
                            pre_d = p['comparisons'][name]['risk_difference']
                            post_d = q['comparisons'][name]['risk_difference']
                        interactions.append(dict(
                            factor='DAgger', cell=cell, model=post, reference_model=pre,
                            s_cmd=scale, metric=name, first_effect=pre_d, second_effect=post_d,
                            strictly_flips=pre_d*post_d < 0, interaction=statistics.mean(effect),
                            interaction_bootstrap95=bootstrap_paired(effect, [r['spec']['seed'] for r,_ in blocks[0]]),
                        ))
    for model in ('waist_v1','waist_v2'):
        for scale in (1.,1.1,1.2,1.3):
            d = expect(groups,'flat_dev',model,scale)
            u = expect(groups,'flat_unseen',model,scale)
            all_splits.append(dict(model=model, s_cmd=scale, contrast='Flat Unseen vs Flat Dev',
                                   costs={m: split_comparison(d,u,m) for m in FLAT_METRICS}))
            if scale == 1.:
                continue
            off_d = expect(groups,'flat_dev',model)
            off_u = expect(groups,'flat_unseen',model)
            for metric in FLAT_METRICS:
                stats = split_comparison(d,u,metric,off_d,off_u)
                left, right = stats['dev_mean'], stats['unseen_mean']
                interactions.append(dict(factor='Split', cell='flat_unseen vs flat_dev',
                                         model=model,s_cmd=scale,metric=metric,first_effect=left,
                                         second_effect=right,strictly_flips=left*right < 0,
                                         interaction=stats['mean_difference'],
                                         interaction_bootstrap95=stats['independent_seed_block_bootstrap95'],
                                         profile_paired_inference=stats))
            p = comparisons_by_cfg[('flat_dev',model,scale)]['comparisons']['survived']
            q = comparisons_by_cfg[('flat_unseen',model,scale)]['comparisons']['survived']
            xd = pair(d,off_d)
            xu = pair(u,off_u)
            differences = [[int(binary(a,'survived'))-int(binary(b,'survived')) for a,b in arms]
                           for arms in (xu,xd)]
            left, right = p['risk_difference'], q['risk_difference']
            interactions.append(dict(
                factor='Split', cell='flat_unseen vs flat_dev', model=model, s_cmd=scale,
                metric='survived', first_effect=left, second_effect=right, strictly_flips=left*right < 0,
                interaction=right-left, interaction_bootstrap95=bootstrap_independent_seeds(
                    *differences, [row['spec']['seed'] for row,_ in xu], [row['spec']['seed'] for row,_ in xd]),
            ))
    return dict(cells=cells, paired_contrasts=contrasts, dev_unseen_costs=all_splits,
                cfg_direction_and_interactions=interactions)


def exp23b(groups):
    cells, contrasts = [], []
    tested = set()
    for axis, rows in sorted(groups.items()):
        cell, model, scale, vis, _ = axis
        subset(rows, range(601,616) if model == 'waist_v2' else range(601,606), (4,5,6,7))
        cells.append(dict(cell_record(axis,rows), metrics=stair_metrics(rows)))

        def contrast(other, s, name):
            key = (axis,other,s)
            if key in tested:
                return
            tested.add(key)
            ref = expect(groups,other,model,s)
            contrasts.append(comparison(name,rows,ref,ENDPOINTS, model=model,
                                        cell=cell, s_cmd=scale, s_vis=vis,
                                        reference_cell=other, reference_s_cmd=s))

        if not (cell == 'shared' and scale == 1.):
            contrast('shared',1.,'Arm vs shared-vis off')
        if cell == 'drop':
            contrast('shared',scale,'Joint-null vs native command-only null')
        if cell == 'channels':
            contrast('shared',1.2,'Visual-scale sweep vs native command-only null')
    expected = {
        ('waist_v2','shared',1.,None), ('waist_v2','shared',1.2,None),
        ('waist_v2','shared',1.3,None), ('waist_v2','drop',1.2,None),
        ('waist_v2','drop',1.3,None), ('pm3d_r2','shared',1.,None),
        ('pm3d_r2','shared',1.25,None), ('pm3d_r2','drop',1.25,None),
    } | {('waist_v2','channels',1.2,v) for v in (0.,.5,1.,1.2)}
    actual = {(c['model'],c['cell'],c['s_cmd'],c['s_vis']) for c in cells}
    if actual != expected or len(cells) != len(expected):
        raise ValueError('Visual-token sweep matrix incomplete: {}'.format(expected-actual))
    return dict(cells=cells, paired_contrasts=contrasts)


def archive_reference(root, archive_path=None):
    src = archive_path or root.parent/'waist_hm_h4_vs_waist_v2.json'
    observed = sha(src)
    if observed != ARCHIVE_SHA:
        raise ValueError('Archive SHA mismatch: {}'.format(observed))
    raw = read_json(src)
    if not raw['complete'] or len(raw['checkpoint_sha256']) != 64:
        raise ValueError('Archive provenance incomplete')
    run_shas = {r['checkpoint_sha256'] for r in raw['runs'].values()}
    if run_shas != {raw['checkpoint_sha256']}:
        raise ValueError('Archive member checkpoint hashes conflict')
    dense = root.parent.parent/'g1_waist_d455_20261201'/'waist_v2_eval_summary.json'
    dense_hash = sha(dense)
    if dense_hash != ARCHIVE_DENSE_SHA:
        raise ValueError('Archived dense-reference SHA mismatch')
    source_result = read_json(dense)
    if source_result['checkpoint_sha256'] != WAIST_V2_SHA:
        raise ValueError('Archived dense checkpoint provenance conflicts')
    rows = []
    for suite in ('unseen-B-20ms','unseen-B-20ms-d455'):
        selected = [r for name,r in raw['runs'].items() if name.startswith(suite+'/')]
        if ({r['camera']['camera_pose_sha256'] for r in selected} != {CAMERA_SHA}
                or {r['seed'] for r in selected} != {601,602,603}
                or {r['delay_applied_ms'] for r in selected} != {20}):
            raise ValueError('Archived unseen stair parameters inconsistent')
        for model, data in (('waist_hm_h4',raw['waist_hm_h4']),('waist_v2',raw['waist_v2']['results'])):
            for cfg,row in data[suite].items():
                if model == 'waist_v2':
                    original = source_result['results'][suite][cfg]
                    for key in ('mean_dz_m','passes','episodes'):
                        if row[key] != original[key]:
                            raise ValueError('Dense archive/source metric mismatch for '+key)
                    dense_runs = [r for key,r in source_result['runs'].items()
                                  if key.startswith(suite+'/'+cfg+'/')]
                    if ({r['camera']['camera_pose_sha256'] for r in dense_runs} != {CAMERA_SHA}
                            or {r['seed'] for r in dense_runs} != {601,602,603}
                            or {r['delay_applied_ms'] for r in dense_runs} != {20}):
                        raise ValueError('Archived dense unseen stair parameters inconsistent')
                    dense_vx = finite_mean(ep['vx_actual_mean'] for r in dense_runs
                                           for ep in r['episodes'].values())
                    if not math.isclose(row['vx_actual_mean'],dense_vx,rel_tol=1e-12):
                        raise ValueError('Dense archive/source forward-velocity mismatch')
                rows.append(dict(model=model, suite=suite, cfg=cfg,
                                 seeds=[601,602,603], n=row['episodes'],
                                 archived_native_stair_passes=row['passes'],
                                 mean_dz_m=row['mean_dz_m'], mean_vx_m_s=row['vx_actual_mean'],
                                 history_window_length=raw['history_windows']['waist_hm_h4'] if model=='waist_hm_h4' else 4,
                                 same_wave2_endpoint_definition_verified=False))
    hm_binary = Path(raw['checkpoint'])
    hm_status = ('binary_present_sha_matches' if hm_binary.is_file() and sha(hm_binary) in run_shas
                 else 'checkpoint_sha_consistent_across_archived_records')
    return dict(label='Archived reference', archive_path=str(src), archive_sha256=observed,
                camera_pose_sha256=CAMERA_SHA, dense_source_sha256=dense_hash,
                archive_h4_checkpoint_sha256=raw['checkpoint_sha256'],
                archive_h4_checkpoint_verification=hm_status,
                archive_dense_checkpoint_sha256=WAIST_V2_SHA, rows=rows)


def exp23c(groups, root, archive_path=None):
    cells = []
    expected = {(protocol, model, step)
                for protocol in ('B_d455','R') for step in (20,30,40)
                for model in ('waist_v2','pm3d_r2','pm3d_v3b_hscan')}
    actual = {(cell,model,delay) for cell,model,_,_,delay in groups}
    if actual != expected or len(groups) != len(expected):
        raise ValueError('Frontend ladder missing cells: {}'.format(expected-actual))
    for axis, rows in sorted(groups.items()):
        subset(rows,range(601,606),(4,5,6,7))
        cells.append(dict(cell_record(axis,rows), metrics=stair_metrics(rows)))
    contrasts = []
    for protocol in ('B_d455','R'):
        for step in (20,30,40):
            ref = expect(groups,protocol,'waist_v2',1.2,delay=step)
            for model in ('pm3d_r2','pm3d_v3b_hscan'):
                candidate = expect(groups,protocol,model,1.2,delay=step)
                contrasts.append(comparison('Sparse checkpoint vs dense checkpoint',
                                            candidate,ref,ENDPOINTS, model=model,
                                            reference_model='waist_v2', protocol=protocol,delay_ms=step))
    return dict(cells=cells, paired_contrasts=contrasts,
                archived_reference=archive_reference(root,archive_path))


def training_artifacts(root, model):
    target = root/'models'/model
    manifest = read_json(target/'training_manifest.json')
    checkpoint_sha = sha(target/'student_final.pt')
    marker = read_json(target/'completed.json')
    if (marker['checkpoint_sha256'] != checkpoint_sha
            or marker['manifest_sha256'] != sha(target/'training_manifest.json')
            or marker['optimizer_steps'] != 3000):
        raise ValueError('Checkpoint completion provenance mismatch for '+model)
    csv_path = target/'loss_curve.csv'
    with csv_path.open(newline='') as handle:
        reader = csv.DictReader(handle)
        curve = list(reader)
    if len(curve) != 3000 or [int(row['step']) for row in curve] != list(range(1,3001)):
        raise ValueError('Incomplete 3000-step training curve for {}'.format(model))
    curve_sha = sha(csv_path)
    if manifest['loss_curve_sha256'] != curve_sha:
        raise ValueError('Training curve provenance mismatch for {}'.format(model))
    return dict(manifest=manifest, checkpoint_sha256=checkpoint_sha,
                loss_curve_fields=reader.fieldnames, loss_curve_sha256=curve_sha,
                loss_curve=curve)


def exp24a(groups, root):
    models = ('waist_std_zero','waist_sep_nowarm','waist_shared_null_token','waist_det_reg')
    training = {model: training_artifacts(root,model) for model in models}
    waist_v2_path = root.parent.parent/'g1_waist_d455_20261201'/'waist_v2_cmdcfg_weights'/'student_final.pt'
    reference_sha = sha(waist_v2_path)
    if reference_sha != WAIST_V2_SHA:
        raise ValueError('waist_v2 checkpoint SHA changed since startup')
    cells, standing, multimodality, contrasts = [], [], [], []
    for axis, rows in sorted(groups.items()):
        cell, model, scale, _, _ = axis
        if cell == 'standing':
            values = []
            for row in rows:
                metrics = dict(row['metrics'])
                if metrics.get('initial_forward_speed_m_s') is None:
                    matched = [r for r in expect(groups,'flat_dev',model,scale)
                               if r['spec']['seed'] == row['spec']['seed'] and
                               r['spec']['profile'] == 'fwd_0.35']
                    if len(matched) == 1:
                        metrics['initial_forward_speed_m_s'] = matched[0]['metrics'].get(
                            'initial_forward_speed_m_s')
                values.append(dict(metrics, seed=row['spec']['seed'], id=row['id']))
            standing.append(dict(cell_record(axis,rows), observations=values))
        elif cell == 'multimodality':
            for row in rows:
                multimodality.append(dict(row['metrics'], seed=row['spec']['seed'], id=row['id']))
        elif cell != 'training':
            flat = cell.startswith('flat')
            subset(rows,range(501,504) if cell=='flat_dev' else range(601,606),
                   PROFILES if flat else (4,5,6,7))
            cells.append(dict(cell_record(axis,rows),
                              metrics=flat_metrics(rows) if flat else stair_metrics(rows)))
            if scale != 1.:
                off = expect(groups,cell,model,1.)
                record = comparison('CFG vs off', rows,off,('survived',) if flat else ENDPOINTS,
                                    cell=cell,model=model,s_cmd=scale)
                if flat:
                    record['costs'] = {m: cost_comparison(pair(rows,off),m) for m in FLAT_METRICS}
                contrasts.append(record)
            if model != 'waist_v2':
                ref = expect(groups,cell,'waist_v2',scale)
                record = comparison('Baseline vs waist_v2', rows,ref,
                                    ('survived',) if flat else ENDPOINTS,
                                    cell=cell,model=model,s_cmd=scale)
                if flat:
                    record['costs'] = {m: cost_comparison(pair(rows,ref),m) for m in FLAT_METRICS}
                contrasts.append(record)
    base_cells = ('flat_dev','flat_unseen','stairs_clean','stairs_noisy')
    expected = {(c,m,s) for c in base_cells for m in models+('waist_v2',)
                for s in ((1.,) if m=='waist_det_reg' else (1.,1.2))}
    actual = {(c['cell'],c['model'],c['s_cmd']) for c in cells}
    if actual != expected or len(cells) != len(expected):
        raise ValueError('Training-ablation eval coverage incomplete: {}'.format(expected-actual))
    expected_standing = {(m,s) for _,m,s in expected}
    actual_standing = {(c['model'],c['s_cmd']) for c in standing}
    if actual_standing != expected_standing or len(standing) != len(expected_standing):
        raise ValueError('Standing probes incomplete: {}'.format(expected_standing-actual_standing))
    if len(multimodality) != 5 or {m['seed'] for m in multimodality} != set(range(601,606)):
        raise ValueError('Multimodality seed coverage incomplete')
    distributions = defaultdict(lambda: defaultdict(list))
    for row in multimodality:
        distances = row['distances']
        if {float(d) for d in distances} != {0.4,0.25,0.15}:
            raise ValueError('Multimodality distance coverage incomplete for seed {}'.format(row['seed']))
        for distance, probe in distances.items():
            if not probe or any(m not in probe or probe[m] is None for m in ('waist_v2','waist_det_reg')):
                # The approach may end before a target distance. Preserve the censoring reason.
                distributions[float(distance)]['censored_seeds'].append(row['seed'])
                continue
            if probe['waist_det_reg']['mean_pairwise_l2_rad'] != 0.:
                raise ValueError('Deterministic regression produced nonzero pairwise spread')
            for model in ('waist_v2','waist_det_reg'):
                distributions[float(distance)][model].append(probe[model])
    return dict(cells=cells, paired_contrasts=contrasts, standing=standing,
                multimodality=multimodality, multimodality_by_distance=dict(distributions),
                trainings=training, waist_v2_sha256_after_training=reference_sha)


def exp24b(groups):
    expected = {LIVE,'SteppedVis-100ms-50HzProprio',STEPPED,
                'SteppedVis-500ms-50HzProprio',COMMIT}
    cells, contrasts = [], []
    for model,scale in (('waist_v2',1.2),('pm3d_r2',1.25)):
        actual = {cell for cell,m,_,_,_ in groups if m == model}
        if actual != expected:
            raise ValueError('Interface table missing arms: {}'.format(expected-actual))
        for axis,rows in sorted(groups.items()):
            if axis[1] == model:
                subset(rows,range(601,611),(5,6))
                cells.append(dict(cell_record(axis,rows), metrics=stair_metrics(rows)))
        for other in (LIVE,COMMIT):
            contrasts.append(comparison('{} vs {}'.format(STEPPED,other),
                                        expect(groups,STEPPED,model,scale),
                                        expect(groups,other,model,scale), ENDPOINTS, model=model,
                                        cell=STEPPED,reference_cell=other))
    return dict(cells=cells, paired_contrasts=contrasts)


def text_table(headers, values):
    print('| '+' | '.join(headers)+' |')
    print('| '+' | '.join('---' for _ in headers)+' |')
    for row in values:
        print('| '+' | '.join(fmt(value) for value in row)+' |')
    print()


def fmt(value):
    if value is None:
        return '—'
    if isinstance(value,float):
        return '{:.4g}'.format(value)
    if isinstance(value,(tuple,list)):
        return ', '.join(fmt(v) for v in value)
    return str(value).replace('|','\\|').replace('\n',' ')


def count_text(metric):
    return '{}/{}'.format(metric['passes'],metric['n'])


def ratio_text(k, n):
    return '{}/{}'.format(k,n)


def fmt_ci(ci):
    return '[{}]'.format(fmt(ci))


def cell_label(cell):
    return '{} {}'.format(cell['model'],cell['cell'])


def print_flat(cells, profiles=False):
    rows=[]
    for item in cells:
        metrics = item['metrics']
        if profiles:
            breakdown = metrics['per_profile'].items()
        else:
            breakdown = ((None, metrics),)
        for profile, row in breakdown:
            rows.append([item['model'],item['cell'],item['s_cmd']]
                        + ([profile] if profiles else [])
                        + [ratio_text(row['survivors'],row['n'])] + [row[k] for k in FLAT_METRICS])
    text_table(['Checkpoint','Cohort','s']+(['Profile'] if profiles else [])
               + ['Survivors','Mean cost','Tracking cost','Stop cost'], rows)


def print_stairs(cells, architecture=False):
    rows=[]
    for item in cells:
        metrics=item['metrics']
        rows.append([item['model'],item['cell'],item['s_cmd'],item['s_vis'],item['delay_ms']]
                    + [count_text(metrics[k]) for k in ENDPOINTS]
                    + [metrics[k] for k in STAIR_MEANS]
                    + ([metrics[k] for k in MODEL_METRICS] if architecture else []))
    text_table(['Checkpoint','Protocol or arm','s cmd','s vis','Delay ms','First loaded support',
                'Full ascent','Mean dz m','One step per stair','Stance edge violation rate','Mean vx m/s']
               + (['Parameters','Total visual tokens','Proprio history ticks','Tokens per frame','Visual history frames'] if architecture else []),rows)


def print_binary_contrasts(contrasts, show_bootstrap=True):
    rows=[]
    for item in contrasts:
        for metric,result in item['comparisons'].items():
            left = '{}, {}'.format(item['model'], item.get('cell', item.get('protocol', '')))
            reference = item.get('reference_cell', item.get('reference_model', ''))
            rows.append([item['contrast'],left,reference,item.get('delay_ms'),
                         item.get('s_cmd'),item.get('s_vis'),item.get('reference_s_cmd'),metric,
                         result['n'],(result['W'],result['L'],result['T']),result['risk_difference'],
                         result['mcnemar_p_exact_two_sided'],
                         fmt_ci(result['newcombe_method10_95_ci'])]
                        + ([fmt_ci(result['cluster_by_seed_bootstrap95'])] if show_bootstrap else []))
    text_table(['Contrast','Checkpoint/cohort','Reference','Delay ms','s cmd','s vis','Reference s cmd',
                'Endpoint','Pairs','W, L, T','Rate difference','Exact McNemar p','95% Newcombe 10']
               + (['95% seed-bootstrap'] if show_bootstrap else []),rows)


def print_cost_contrasts(contrasts):
    rows=[]
    for item in contrasts:
        for metric,result in item.get('costs',{}).items():
            rows.append([item['contrast'],item['model'],item.get('reference_model'),item.get('cell','Dev/Unseen'),
                         item['s_cmd'],metric,result['n_pairs'],result['mean_difference'],
                         result['wilcoxon_p_exact_two_sided'],
                         fmt_ci(result.get('paired_profile_bootstrap95')) if 'paired_profile_bootstrap95' in result else None,
                         fmt_ci(result.get('cluster_by_seed_bootstrap95',result.get('independent_seed_block_bootstrap95')))])
    text_table(['Contrast','Checkpoint','Reference checkpoint','Cohort','s','Cost','Pairs','Mean difference',
                'Exact Wilcoxon p','95% profile-bootstrap','95% seed-bootstrap'],rows)


def print_training(training):
    summary = []
    for model,result in training.items():
        manifest = result['manifest']
        schedule = manifest.get('schedule',{})
        initialization = manifest.get('initialization',manifest.get('init'))
        if isinstance(initialization,dict):
            initialization = initialization.get('description',initialization.get('method'))
        summary.append((model,manifest.get('steps'),
                        manifest.get('warmup',schedule.get('warmup')),
                        manifest.get('p_uncond',schedule.get('p_uncond')),
                        initialization,manifest.get('loss_formula'),result['checkpoint_sha256']))
    text_table(['Checkpoint','Steps','Warmup steps','p uncond','Initialization','Loss','SHA-256'],summary)
    print('### Training curve checkpoints\n')
    rows=[]
    for model,result in training.items():
        curve=result['loss_curve']
        sample={0,len(curve)-1}
        step_field=next((key for key in ('step','optimizer_step','global_step') if key in curve[0]),None)
        for target in (150,500,1000,1500,2000,2500):
            if step_field is not None:
                sample.add(min(range(len(curve)), key=lambda i: abs(float(curve[i][step_field])-target)))
        for i in sorted(sample):
            record=curve[i]
            rows.append((model,record.get(step_field,i+1),record.get('total'),record.get('base'),
                         record.get('adjacent_unweighted')))
    text_table(['Checkpoint','Optimizer step','Total loss','Base loss','Unweighted adjacent loss'],rows)
    print('### Held-out action reconstruction\n')
    validation_rows=[]
    for model,result in training.items():
        validation=result['manifest'].get('validation',{})
        before,after = validation.get('before',{}),validation.get('after',{})
        for group in sorted(before.keys() & after.keys()):
            validation_rows.append((model,group,after[group]['windows'],before[group]['mae_rad'],
                                    after[group]['mae_rad']))
    if validation_rows:
        text_table(['Checkpoint','Held-out group','Windows','Before MAE rad','After MAE rad'],validation_rows)
    print('The direct regression and diffusion losses use different objectives. Held-out reconstruction '
          'and closed-loop metrics provide common scales for the comparison.\n')


def print_multimodality(multimodality):
    rows=[]
    for distance, models in sorted(multimodality.items(), reverse=True):
        for model in ('waist_v2','waist_det_reg'):
            items = models.get(model,[])
            pair_l2 = finite_mean(item['mean_pairwise_l2_rad'] for item in items)
            joint_sd = finite_mean(np.mean(item['leg_joint_std_rad']) for item in items
                                   if item.get('leg_joint_std_rad') is not None)
            rows.append([distance,model,len(items),joint_sd,pair_l2,models.get('censored_seeds',[])])
    text_table(['Distance m','Checkpoint','Observed seed-ticks','Mean leg joint SD rad',
                'Mean pairwise leg L2 rad','Censored seeds'],rows)


def print_claims_23a(data):
    flips=[x for x in data['cfg_direction_and_interactions'] if x['strictly_flips']]
    print('### Direction consistency\n')
    print('A strict flip requires opposite signs for the two point estimates. Zero effects are recorded as ties. '
          'Costs favor lower values, while endpoint rates favor higher values. Interactions use post minus pre '
          'or Unseen minus Dev changes in the CFG effect.\n')
    for axis in ('Split','DAgger'):
        all_contrasts=[x for x in data['cfg_direction_and_interactions'] if x['factor']==axis]
        reversals=[x for x in flips if x['factor']==axis]
        print('- {} had {} strict point-estimate flips among {} contrasts.'.format(axis,len(reversals),len(all_contrasts)))
    print()
    if flips:
        text_table(['Axis','Cohort','Checkpoint','s','Metric','First CFG effect','Second CFG effect',
                    'Interaction','95% seed-bootstrap'],
                   [[x['factor'],x['cell'],x['model'],x['s_cmd'],x['metric'],x['first_effect'],
                     x['second_effect'],x['interaction'],fmt_ci(x['interaction_bootstrap95'])] for x in flips])


def print_claims_23b(data):
    print('### Visual nulling and channel scale\n')
    for result in data['paired_contrasts']:
        if result['contrast'] == 'Joint-null vs native command-only null':
            a,b = [result['comparisons'][k] for k in ENDPOINTS]
            print('- {} at s={} changed first loaded support by {} percentage points and full ascent '
                  'by {} points when the unconditional visual tokens were dropped. Ascent W/L/T '
                  'was {} and its seed-bootstrap interval was {} on the rate scale.'.format(
                      result['model'],result['s_cmd'],fmt(100*a['risk_difference']),
                      fmt(100*b['risk_difference']),fmt((b['W'],b['L'],b['T'])),
                      fmt_ci(b['cluster_by_seed_bootstrap95'])))
    channels = [c for c in data['cells'] if c['cell']=='channels']
    for endpoint in ENDPOINTS:
        best = max(c['metrics'][endpoint]['passes'] for c in channels)
        print('- The channel-scale sweep reached its largest {} count, {}/60, at s vis {}.'.format(
            endpoint.replace('_',' '),best,fmt([c['s_vis'] for c in channels
                                                  if c['metrics'][endpoint]['passes']==best])))
    print()


def print_claims_23c(data):
    print('### Full-ascent counts across the matched delay ladder\n')
    for protocol in ('B_d455','R'):
        for model in ('waist_v2','pm3d_r2','pm3d_v3b_hscan'):
            cells=sorted([c for c in data['cells'] if c['cell']==protocol and c['model']==model],
                         key=lambda c:c['delay_ms'])
            counts=[count_text(c['metrics']['full_stair_ascent_pass']) for c in cells]
            print('- {} on {} had {} full ascents at 20, 30, and 40 ms.'.format(model,protocol,fmt(counts)))
    print()


def print_claims_24a(data):
    print('### Baseline comparisons at guidance off\n')
    for cohort in ('flat_unseen','stairs_clean','stairs_noisy'):
        cells=[c for c in data['cells'] if c['cell']==cohort and c['s_cmd']==1.]
        ref=next(c['metrics'] for c in cells if c['model']=='waist_v2')
        for c in cells:
            model=c['model']
            if model == 'waist_v2':
                continue
            metrics=c['metrics']
            if cohort == 'flat_unseen':
                print('- {} changed unseen flat mean cost by {} relative to waist_v2 '
                      'with survival {} versus {}.'.format(model,fmt(metrics['mean_cost']-ref['mean_cost']),
                            ratio_text(metrics['survivors'],metrics['n']),ratio_text(ref['survivors'],ref['n'])))
            else:
                print('- {} achieved {} full ascents on {}. waist_v2 achieved {}.'.format(
                    model,count_text(metrics['full_stair_ascent_pass']),cohort,
                    count_text(ref['full_stair_ascent_pass'])))
    print()
    print('Each baseline uses one trained checkpoint. Episode-level comparisons describe those checkpoints. The '
          'delivered ablations change initialization, null conditioning, and prediction targets in specific combinations. '
          'The manifest records which tensors were available for transfer and which were freshly initialized.\n')


def print_claims_24b(data):
    print('### Visual refresh and action commitment\n')
    for result in data['paired_contrasts']:
        first, ascent=[result['comparisons'][k] for k in ENDPOINTS]
        print('- {} changed first loaded support by {} percentage points and full ascent by {} points '
              'under {}. Newcombe full-ascent interval on the rate scale was {}.'.format(
                  result['model'],fmt(100*first['risk_difference']),fmt(100*ascent['risk_difference']),
                  result['contrast'],fmt_ci(ascent['newcombe_method10_95_ci'])))
    print()


def print_report(data, sanity, provenance):
    print('# Waist-Unified RSS 2027 Tier-2 Wave 2\n')
    print('All episodes in these tables are IsaacGym simulations. The point-map R2 checkpoint has '
          'a deployment history, and this wave did not measure physical-robot performance.\n')
    print('## Protocol and replay checks\n')
    print('- Calibration SHA-256 `{}`.'.format(CAMERA_SHA))
    print('- Sanity status `{}`. Same-GPU replay maximum absolute joint-position difference over the first 50 ticks `{}` rad.'.format(
        sanity.get('passed'),fmt(sanity.get('pretrigger_max_abs_rad'))))
    analytic=sanity.get('analytic',{})
    print('- Three-pass visual-scale-one parity maximum absolute difference was `{}`. Equal-scale joint-null '
          'parity maximum difference was `{}`. The deterministic regression repeat difference was `{}`. '
          'The gate logs the modulo refresh schedule and guard checks.'.format(
              fmt(analytic.get('channel_shared_max_abs')),fmt(analytic.get('channel_joint_max_abs')),
              fmt(analytic.get('det_reg_max_abs'))))
    print('- Tests are two-sided and p values are nominal. The experiments define many contrasts and '
          'the report treats individual values as descriptive evidence. Matched binary counts report '
          'treatment wins, losses, and ties. The Newcombe Method 10 interval is for the paired rate difference. '
          '[Newcombe 1998](https://www.eiti.uottawa.ca/~nat/Courses/csi5388/Newcombe.1998.pdf#page=7)')
    print('- The seed-cluster percentile intervals use {} resamples. Seeds are sampled as blocks with all '
          'their profiles or levels together. The exact McNemar test and Newcombe interval use episode '
          'pairs, so they may differ materially from the seed-cluster interval.'.format(N_BOOT))
    print('- Flat repeated conditions are compared with an exact signed-rank sign-randomization test '
          'using midranks and dropping zero differences. Dev and Unseen use distinct seeds. The split '
          'signed-rank comparison pairs six profile means and the direct seed-block bootstrap samples '
          'the two seed cohorts independently. Profiles share seeds within a split, and the six-profile '
          'test is descriptive for this driver set.\n')
    print('## Exp 2.3A — DAgger and command CFG\n')
    a=data['23a']
    print_claims_23a(a)
    flat=[x for x in a['cells'] if x['cell'].startswith('flat')]
    print('### Flat Dev and Unseen\n')
    print('Mean cost equally weights the native normalized tracking cost and stop cost. Reported survival '
          'and cost retain their own scales.\n')
    print_flat(flat)
    print('### Unseen stairs\n')
    print('The staircase tables show initial loaded support and the prespecified endpoint separately. '
          'The full-ascent flag uses episode survival and at least 0.80 m net rise. '
          'Stance and step ratios are averaged over episodes with a defined denominator, '
          'with the contributing counts recorded per cell.\n')
    print_stairs([x for x in a['cells'] if not x['cell'].startswith('flat')])
    print('### Paired binary contrasts\n')
    print_binary_contrasts(a['paired_contrasts'])
    print('### Flat cost contrasts\n')
    print_cost_contrasts(a['paired_contrasts']+a['dev_unseen_costs'])
    print('### Flat per-profile metrics\n')
    print_flat(flat,profiles=True)

    print('## Exp 2.3B — Visual-token guidance\n')
    b=data['23b']
    print('The joint-null arm replaces encoded visual content in the unconditional pass. The '
          'three-pass arm adds visual and command contrasts from the both-null, visual-only, '
          'and full predictions at coupling step 2.\n')
    print_claims_23b(b)
    print_stairs(b['cells'])
    print_binary_contrasts(b['paired_contrasts'])

    print('## Exp 2.3C — Frontend comparison\n')
    c=data['23c']
    print('B d455 uses the 10 s noisy camera protocol. Suite R r1527 uses a 14 s episode and a 2.0 m '
          'lead-in. The sparse Suite R models use deterministic z0. Guidance scale is 1.2 across '
          'the three current checkpoints. Frontend, training objective, and checkpoint provenance '
          'vary together in this comparison.\n')
    print_claims_23c(c)
    print_stairs(c['cells'],architecture=True)
    print_binary_contrasts(c['paired_contrasts'])
    print('### Archived heightmap reference\n')
    archive=c['archived_reference']
    print('Archive SHA-256 `{}`. The archive carries a consistent heightmap checkpoint hash '
          'across runs. Its archived dense metrics were verified against the pinned waist v2 source '
          'evaluation. These 12-episode cohorts use the archive’s native stair criterion.\n'.format(archive['archive_sha256']))
    text_table(['Checkpoint','Archived protocol','Guidance','Native stair passes','Mean dz m','Mean vx m/s','History frames'],
               [[r['model'],r['suite'],r['cfg'],ratio_text(r['archived_native_stair_passes'],r['n']),
                 r['mean_dz_m'],r['mean_vx_m_s'],r['history_window_length']] for r in archive['rows']])

    print('## Exp 2.4A — Training baselines and action dispersion\n')
    d=data['24a']
    print('The original waist_v2 SHA-256 was verified after training as `{}`.\n'.format(
        d['waist_v2_sha256_after_training']))
    print_training(d['trainings'])
    print_claims_24a(d)
    print('### Standing breakaway\n')
    text_table(['Checkpoint','s','Probe count','Mean breakaway L2 rad','Mean initial vx m/s'],
               [[x['model'],x['s_cmd'],len(x['observations']),
                 finite_mean(r['breakaway_l2_rad'] for r in x['observations']),
                 finite_mean(r['initial_forward_speed_m_s'] for r in x['observations'])]
                for x in d['standing']])
    print('### Closed-loop evaluations\n')
    print_flat([x for x in d['cells'] if x['cell'].startswith('flat')])
    print_stairs([x for x in d['cells'] if not x['cell'].startswith('flat')])
    print_binary_contrasts(d['paired_contrasts'])
    print_cost_contrasts(d['paired_contrasts'])
    print('### Action multimodality\n')
    print('The diffusion and direct regression heads were probed on the same approach observation. '
          'The 16 diffusion draws at each reached distance estimate within-observation spread. '
          'Clearance and landing quantities are action-to-kinematics proxies.\n')
    print_multimodality(d['multimodality_by_distance'])
    print_multimodality_details(d['multimodality'])

    print('## Exp 2.4B — Vision refresh and action commitment\n')
    e=data['24b']
    print('Live camera capture follows native 30 Hz timing. Stepped visibility updates at ticks 5, 10, or 25 '
          'apart and holds intervening samples. Stepped arms keep proprioception and replanning at 50 Hz. '
          'The 200 ms action-commitment arm keeps native visual acquisition and blends chunk boundaries. '
          'The sparse arms keep odometry live while holding the incoming visual keyframes.\n')
    print_claims_24b(e)
    print_stairs(e['cells'])
    print_binary_contrasts(e['paired_contrasts'])
    print('## Provenance\n')
    models=provenance.get('models',{})
    if isinstance(models,dict):
        for name, item in sorted(models.items()):
            if isinstance(item,dict):
                checkpoint=item.get('checkpoint',item)
                if isinstance(checkpoint,dict) and checkpoint.get('sha256'):
                    print('- {} `{}`.'.format(name,checkpoint['sha256']))
    print('- Wave 2 matrix, per-job outputs, sanity log, and runner progress are stored alongside the summaries.')


def print_multimodality_details(multimodality):
    rows=[]
    total=0
    for entry in multimodality:
        for distance, probe in sorted(entry['distances'].items(),key=lambda x:float(x[0]),reverse=True):
            if not probe or not probe.get('waist_v2'):
                continue
            total += 1
            diff = probe['waist_v2']
            for side,foot in sorted(diff['feet'].items()):
                for field in ('knee_split','clearance_split','terminal_x_split'):
                    candidate = foot[field]
                    if candidate['flag']:
                        rows.append([entry['seed'],float(distance),side,field,candidate['gap'],
                                     candidate['group_sizes'],candidate['group_means']])
    print('The exploratory split heuristic flagged {} foot-feature distributions across {} '
          'reached diffusion observation ticks. It requires two groups with at least four draws each '
          'and a gap meeting both the physical threshold and twice the within-group spread. '
          'These flags describe separations among sampled, unexecuted trajectories.\n'.format(len(rows),total))
    if rows:
        text_table(['Seed','Distance m','Foot','Flagged feature','Gap','Group sizes','Group means'],rows)


def self_test():
    assert np.allclose(paired_counts(20,12,2,16)['newcombe_method10_95_ci'], [.0562,.3292], atol=.00005)
    assert paired_counts(20,0,0,0)['mcnemar_p_exact_two_sided'] == 1.
    assert paired_counts(0,5,0,15)['mcnemar_p_exact_two_sided'] == .0625
    assert signed_rank([1,2,3])['wilcoxon_p_exact_two_sided'] == .25
    assert signed_rank([-1,-1,1,1])['wilcoxon_p_exact_two_sided'] == 1.
    assert signed_rank([0,0])['wilcoxon_p_exact_two_sided'] == 1.
    assert bootstrap_paired([1,1,1,1],[0,0,1,1]) == [1.,1.]


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--root',type=Path,default=ROOT)
    parser.add_argument('--archive',type=Path)
    parser.add_argument('--self-test',action='store_true')
    parser.add_argument('--module', choices=tuple(FILENAMES))
    args=parser.parse_args()
    self_test()
    if args.self_test:
        print('Wave 2 statistics self-test passed')
        return
    root=args.root.resolve()
    manifest=read_json(root/'matrix.json')
    sanity=read_json(root/'sanity.json')
    if sanity.get('passed') is not True or sanity.get('pretrigger_max_abs_rad') != 0.:
        raise ValueError('Wave 2 sanity result failed')
    if args.module:
        manifest['jobs'] = [job for job in manifest['jobs']
                            if any(use['module'] == args.module for use in job['uses'])]
    groups=gather(root,manifest)
    builders = {
        '23a': exp23a, '23b': exp23b,
        '23c': lambda rows: exp23c(rows, root, args.archive),
        '24a': lambda rows: exp24a(rows, root),
        '24b': exp24b,
    }
    selected = (args.module,) if args.module else tuple(builders)
    data = {module: builders[module](groups[module]) for module in selected}
    for module,output in data.items():
        records={r['id']:r for rows in groups[module].values() for r in rows if r['spec']['kind']!='train'}
        output.update(module=module, complete=True, bootstrap_replicates=N_BOOT,
                      bootstrap_rng_seed=BOOTSTRAP_SEED, sanity=sanity,
                      provenance=manifest['provenance'], episodes=list(records.values()))
    for module,output in data.items():
        write_json(root/FILENAMES[module],output)
    if args.module:
        print('Verified and wrote {}'.format(root / FILENAMES[args.module]))
    else:
        print_report(data,sanity,manifest['provenance'])


if __name__ == '__main__':
    main()
