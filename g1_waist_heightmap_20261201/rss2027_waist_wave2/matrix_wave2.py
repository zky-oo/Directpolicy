"""Wave 2 checkpoint pins and trial matrix."""
from collections import Counter
import hashlib
from itertools import product
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent
BASE = ROOT.parent.parent
WAIST = BASE / 'g1_waist_d455_20261201'
PLAN = ROOT.parent / 'plan_b_pointmap'
HEAD = BASE / 'g1_head_stairs_20261127'
WAVE1 = ROOT.parent / 'rss2027_waist_ablations'
ARCHIVE = ROOT.parent / 'waist_hm_h4_vs_waist_v2.json'
ARCHIVE_PIN = '71a662dec079eaa92264fd8a0d72cf7c1f8508e5717d97e8120235220704b3c1'
CAMERA_PIN = 'fb381e39c33ad2e49c3dfbd42a040d7ea69e463d73513be78e0abe7adfcf955e'
CHECKPOINTS = {
    'waist_v1': (WAIST / 'waist_v1_cmdcfg_weights', 'ab20d6ee3d893161a5a65b5c82a9355cb259f3a72ba2ea3b419fc3c47ae3a43a'),
    'waist_v2': (WAIST / 'waist_v2_cmdcfg_weights', '75d8c9e671e4ba567e27a69226619f513dd75714e4c572db1ddb728940ba3639'),
    'pm3d_v1': (PLAN / 'weights_sparse', 'cf7cf36296e387d72d6260ede510c5cd7027c003abc3f76951b69312eb5b8832'),
    'pm3d_r2': (PLAN / 'weights_sparse_dagger_r2', '300d9d71e501c4ecfbadc03b48df402c40823dda1b883fa2415ffa941a6a3156'),
    'pm3d_v3b_hscan': (PLAN / 'weights_sparse_v3b_hscan', 'df3c79d1476c0a9e0cdc8a28de1a7a5877d484cc7471e3906b87a94fe34a29b3'),
}
TRAINED = ('waist_std_zero', 'waist_sep_nowarm', 'waist_shared_null_token', 'waist_det_reg')
DEV = range(501, 504)
UNSEEN = range(601, 606)
LEVELS = (4, 5, 6, 7)
PROFILES = ('fwd_0.35', 'fwd_0.50', 'inplace_left', 'inplace_right', 'walk_turn_left', 'walk_turn_right')


def digest(path):
    hasher = hashlib.sha256()
    with path.open('rb') as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b''):
            hasher.update(block)
    return hasher.hexdigest()


def read(path):
    with path.open() as handle:
        return json.load(handle)


def write(path, value):
    partial = path.with_suffix(path.suffix + '.partial')
    with partial.open('w') as handle:
        json.dump(value, handle, allow_nan=False, indent=2)
        handle.write('\n')
    partial.replace(path)


def file_pin(path, expected=None):
    actual = digest(path)
    if expected and actual != expected:
        raise RuntimeError('SHA256 mismatch for {}: {} != {}'.format(path, actual, expected))
    return {'path': str(path), 'sha256': actual}


def provenance():
    from importlib.util import find_spec
    import sys
    sys.path.insert(0, str(PLAN))
    seen = {}
    for model, (directory, expected) in CHECKPOINTS.items():
        manifest = directory / 'training_manifest.json'
        marker = directory / 'completed.json'
        marker_info = read(marker) if marker.is_file() else {}
        seen[model] = {
            'checkpoint': file_pin(directory / 'student_final.pt', expected),
            'manifest': file_pin(manifest, marker_info.get('manifest_sha256')),
        }
        if marker_info.get('checkpoint_sha256', expected) != expected:
            raise RuntimeError('Completion record mismatch for {}'.format(model))
        if model.startswith('waist_') and read(manifest).get('camera_pose_sha256') != CAMERA_PIN:
            raise RuntimeError('Dense training camera mismatch for {}'.format(model))
    source_names = ('eval_waist_v2_full', 'eval_waist_v1_screen', 'fit_waist_v1_cmdcfg',
                    'fit_waist_v2_cmdcfg', 'waist_training_common', 'cmdcfg_v3',
                    'eval_v8_cmdcfg_paper', 'eval_waist_pm3d_sparse_dagger_r1',
                    'eval_waist_pm3d_sparse_dagger_r2', 'pointmap_cmdcfg', 'pointmap_sparse',
                    'eval_waist_hm_h4_hr25', 'eval_late_reveal_v9b', 'eval_v9b_paper_full')
    source_files = {}
    for source in source_names:
        spec = find_spec(source)
        if spec is None:
            raise RuntimeError('Cannot locate native source ' + source)
        source_files[source] = file_pin(Path(spec.origin).resolve())
    return {
        'models': seen,
        'camera': file_pin(WAIST / 'camera_waist_d455.json', CAMERA_PIN),
        'archive': file_pin(ARCHIVE, ARCHIVE_PIN),
        'archive_v2_source': file_pin(WAIST / 'waist_v2_eval_summary.json',
                                      '98657a94c90f0f572a447c032109e0d71bf1c42a757b6672311167fd589bf2c7'),
        'native_sources': source_files,
        'wave1_worker': file_pin(WAVE1 / 'worker.py'),
        'frontend_s_cmd': 1.2,
        'interface_s_cmd': {'waist_v2': 1.2, 'pm3d_r2': 1.25},
        'multimodality_protocol': 'B_clean, level 5, same observations for both checkpoints',
        'train_deterministic_cfg': 'single forward at s_cmd=1',
    }


def trial_matrix():
    jobs = {}
    training = {}

    def add(module, cell, spec, split=None):
        serialized = json.dumps(spec, sort_keys=True, separators=(',', ':'))
        if serialized not in jobs:
            kind, model = spec['kind'], spec['model']
            key = hashlib.sha256(serialized.encode('utf-8')).hexdigest()[:14]
            id_ = '{}-{}-{}'.format(kind, model, key)
            if kind == 'train':
                gpu = TRAINED.index(model) % 3
                training[model] = id_
            else:
                # Keep all models, CFG arms, delays and visual modes on the same
                # physical GPU for a matched scenario.
                scenario = PROFILES.index(spec['profile']) if kind == 'flat' else spec.get('level', 0)
                gpu = (spec['seed'] + 2 * scenario) % 3
            deps = [training[model]] if kind != 'train' and model in training else []
            if spec.get('also_det_reg'):
                deps.append(training['waist_det_reg'])
            jobs[serialized] = dict(id=id_, gpu=gpu, spec=spec, uses=[], prerequisites=deps)
        use = dict(module=module, cell=cell)
        if split:
            use['split'] = split
        jobs[serialized]['uses'].append(use)

    def flat(module, split, model, seeds, scales):
        for seed, profile, scale in product(seeds, PROFILES, scales):
            add(module, 'flat_' + split, dict(kind='flat', seed=seed, profile=profile, model=model,
                s_cmd=scale, delay_ms=20, visual='shared', refresh_ticks=1, commit_ticks=1), split)

    def stairs(module, cell, model, protocol, seeds, scales, levels=LEVELS, delay=20,
               visual='shared', s_vis=None, refresh=1, commit=1):
        for seed, level, scale in product(seeds, levels, scales):
            spec = dict(kind='stair', model=model, seed=seed, level=level, protocol=protocol,
                        s_cmd=scale, delay_ms=delay, visual=visual, refresh_ticks=refresh, commit_ticks=commit)
            if s_vis is not None:
                spec['s_vis'] = s_vis
            add(module, cell, spec)

    for model in TRAINED:
        add('24a', 'training', dict(kind='train', model=model))

    dense_scales = (1., 1.1, 1.2, 1.3)
    sparse_scales = (1., 1.1, 1.2, 1.25, 1.3)
    for model in ('waist_v1', 'waist_v2'):
        flat('23a', 'dev', model, DEV, dense_scales)
        flat('23a', 'unseen', model, UNSEEN, dense_scales)
        stairs('23a', 'stairs_clean', model, 'B_clean', UNSEEN, dense_scales)
        stairs('23a', 'stairs_noisy', model, 'B_d455', UNSEEN, dense_scales)
    for model in ('pm3d_v1', 'pm3d_r2'):
        stairs('23a', 'stairs_r', model, 'R', UNSEEN, sparse_scales)
        flat('23a', 'unseen', model, UNSEEN, sparse_scales)

    stairs('23b', 'shared', 'waist_v2', 'B_clean', range(601, 616), (1., 1.2, 1.3))
    stairs('23b', 'drop', 'waist_v2', 'B_clean', range(601, 616), (1.2, 1.3), visual='drop')
    for s_vis in (0., .5, 1., 1.2):
        stairs('23b', 'channels', 'waist_v2', 'B_clean', range(601, 616), (1.2,),
               visual='channels', s_vis=s_vis)
    stairs('23b', 'shared', 'pm3d_r2', 'R', UNSEEN, (1., 1.25))
    stairs('23b', 'drop', 'pm3d_r2', 'R', UNSEEN, (1.25,), visual='drop')

    for model, protocol, delay in product(('waist_v2', 'pm3d_r2', 'pm3d_v3b_hscan'),
                                          ('B_d455', 'R'), (20, 30, 40)):
        stairs('23c', protocol, model, protocol, UNSEEN, (1.2,), delay=delay)

    for model in ('waist_v2', *TRAINED):
        scales = (1.,) if model == 'waist_det_reg' else (1., 1.2)
        for scale in scales:
            add('24a', 'standing', dict(kind='standing', seed=501, model=model, s_cmd=scale))
        flat('24a', 'dev', model, DEV, scales)
        flat('24a', 'unseen', model, UNSEEN, scales)
        stairs('24a', 'stairs_clean', model, 'B_clean', UNSEEN, scales)
        stairs('24a', 'stairs_noisy', model, 'B_d455', UNSEEN, scales)
    for seed in UNSEEN:
        add('24a', 'multimodality', dict(kind='multimodality', model='waist_v2', also_det_reg=True,
            seed=seed, level=5, protocol='B_clean', delay_ms=20, s_cmd=1., visual='shared',
            refresh_ticks=1, commit_ticks=1))

    arms = (('LiveVis-50Hz', 1, 1), ('SteppedVis-100ms-50HzProprio', 5, 1),
            ('SteppedVis-200ms-50HzProprio', 10, 1), ('SteppedVis-500ms-50HzProprio', 25, 1),
            ('AlwaysVis-200ms-blendON', 1, 10))
    for model, protocol, scale in (('waist_v2', 'B_clean', 1.2), ('pm3d_r2', 'R', 1.25)):
        for cell, refresh, commit in arms:
            stairs('24b', cell, model, protocol, range(601, 611), (scale,), levels=(5, 6),
                   refresh=refresh, commit=commit)
    return list(jobs.values())


def inventory(jobs):
    return {
        'unique_jobs': len(jobs),
        'by_gpu': dict(Counter(str(job['gpu']) for job in jobs)),
        'by_module': dict(Counter(use['module'] for job in jobs for use in job['uses'])),
        'by_kind': dict(Counter(job['spec']['kind'] for job in jobs)),
    }
