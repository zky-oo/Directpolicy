"""Plan and execute paired B4 development rollouts and bounded H5 collection."""
import argparse
from collections import defaultdict
import hashlib
import itertools
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys

from b4_contract import (DDIM_STEPS, DEVELOPMENT_SEEDS, GOAL_DISTANCE, GUIDANCE_SCALE,
                         HORIZON_SECONDS, MATERIALS, OFFLINE_VAL_SEEDS, TRAIN_RECOVERY_SEEDS)
from runtime_contract import source_manifest, write_json

HOST_ROOT = Path('/home/zky/RPL_eval_20261024')
EVAL_WORK = Path('/var/tmp/b4_eval_root_20261115')
STUDENT_PYTHON = '/home/zky/miniconda3/envs/isaaclab/bin/python'
RECORDER = HOST_ROOT/'b2c_collect_v4/record_handoff_v4.py'
WARM = HOST_ROOT/'student_eval_b2c_v4_20261114/runs/b2c_v4_cmd_seed101/best.pt'
BASE_RUNS = Path('/var/tmp/b4_dose2_20261118/runs')
DEFAULT_POLICIES = {
    'warm': (WARM, '8b421ef2d18e60fbeae325dad5afa890a26fd8b3e7ddee66c93b5b56288b15e1'),
    'A': (BASE_RUNS/'b4_dose2_cap_20k/last.pt', 'ead3580b8c66f28beaef05235a1f83e8c8898141c731ec64000f24927cd3e40d'),
    'B': (BASE_RUNS/'b4_dose2_alll6_20k/last.pt', 'e9c31222fe4495972f037a59c71b609765efe65f7df6713d4ea833baa65c69eb'),
}
def development_case(manifest, spec):
    seed = int(spec['seed'])
    frozen = manifest['episodes']
    if seed in {row['terrain_seed'] for row in frozen} | set(OFFLINE_VAL_SEEDS) or not 0 <= seed < 2**31:
        raise ValueError('Development seed overlaps frozen training, validation or test scenes')
    friction = tuple(spec['material'])
    if friction not in MATERIALS:
        raise ValueError('Invalid development material')
    name = f'dev_down_l6_seed{seed}_material{MATERIALS.index(friction)}'
    row = dict(episode_id=name+'_env000', split='val', terrain='stairs_down', terrain_level=6,
               terrain_seed=seed, friction_static=friction[0], friction_dynamic=friction[1])
    return dict(case=name, rows=[row], mode='development',
                forbidden_geometry=sorted({row['terrain_geometry_sha256'] for row in frozen if row.get('terrain_geometry_sha256')}))


def digest(path):
    with Path(path).open('rb') as stream:
        checksum = hashlib.sha256()
        for block in iter(lambda: stream.read(1024*1024), b''):
            checksum.update(block)
        return checksum.hexdigest()


def eval_tasks(manifest, args):
    from evaluate_student import plan_cases

    probes = [dict(seed=seed, material=friction) for seed, friction in itertools.product(args.maps, MATERIALS)]
    tasks = []
    for spec in probes:
        scene = development_case(manifest, spec)
        name = scene['case']
        for sampler_seed in args.sampler_seeds:
            order = ['warm', 'A', 'B']
            rotation = (args.maps.index(spec['seed']) + args.sampler_seeds.index(sampler_seed) + MATERIALS.index(tuple(spec['material']))) % len(order)
            for arm in order[rotation:] + order[:rotation]:
                tasks.append(dict(stage='paired', case=name, spec=spec, arm=arm, sampler_seed=sampler_seed,
                                  expected=[row['episode_id'] for row in scene['rows']]))
    if args.replays:
        scene = development_case(manifest, probes[0])
        for repeat in range(args.replays):
            for arm in ('warm', 'A', 'B'):
                tasks.append(dict(stage='replay', case=scene['case'], spec=probes[0], arm=arm,
                                  sampler_seed=args.sampler_seeds[0], repeat=repeat,
                                  expected=[row['episode_id'] for row in scene['rows']]))
    for case in plan_cases(manifest, 'val'):
        row = case['rows'][0]
        if case['mode'] != 'flat' and not (row['terrain'] == 'stairs_up' and row['terrain_seed'] == 1000):
            continue
        for arm in ('warm', 'A', 'B'):
            tasks.append(dict(stage='guardrail', case=case['case'], arm=arm, sampler_seed=args.sampler_seeds[0],
                              expected=[row['episode_id'] for row in case['rows']]))
    return tasks


def replay_difference(first_file, second_file):
    import numpy as np

    with np.load(first_file) as first, np.load(second_file) as second:
        left, right = first['trace'], second['trace']
        length = min(len(left), len(right))
        result = {}
        for column, name in enumerate(('first_input_difference_frame', 'first_action_difference_frame')):
            indexes = np.flatnonzero(left[:length, column] != right[:length, column])
            result[name] = int(indexes[0]) if len(indexes) else length if len(left) != len(right) else None
        return result


def paired_summary(tasks, observed):
    pairs = defaultdict(dict)
    geometry_by_seed = defaultdict(set)
    for task, rows in zip(tasks, observed, strict=True):
        if task['stage'] == 'replay':
            continue
        for row in rows:
            geometry = row['terrain_geometry_sha256']
            if task['stage'] == 'paired':
                geometry_by_seed[task['spec']['seed']].add(geometry)
            key = (task['stage'], row['terrain'], row['terrain_level'], task['case'],
                   task['sampler_seed'], row['episode_id'])
            if task['arm'] in pairs[key]:
                raise ValueError(f'Duplicate policy observation: {key}')
            pairs[key][task['arm']] = row
    if any(len(values) > 1 for values in geometry_by_seed.values()):
        raise ValueError('Paired geometry varied within a development seed')
    unique_geometry = {geometry for group in geometry_by_seed.values() for geometry in group}
    if len(unique_geometry) != len(geometry_by_seed):
        raise ValueError('Different development seeds produced duplicate geometry')
    reports = defaultdict(list)
    for key, policies in sorted(pairs.items()):
        if set(policies) != {'warm', 'A', 'B'}:
            raise ValueError(f'Incomplete matched result: {key}')
        if len({row['terrain_geometry_sha256'] for row in policies.values()}) != 1:
            raise ValueError(f'Policy rollouts saw different terrains: {key}')
        metrics = ('success', 'survived_20s', 'reached_goal', 'joint_limit_pass')
        grouped = {arm: {name: row[name] for name in metrics} for arm, row in policies.items()}
        if key[1] == 'flat':
            for arm, row in policies.items():
                tracking = row.get('flat_command_tracking', [])
                grouped[arm]['all_flat_commands_tracked'] = bool(tracking and all(step['tracked'] for step in tracking))
        reports[f'{key[0]}/{key[1]}/L{key[2]}'].append(dict(
            case=key[3], sampler_seed=key[4], episode_id=key[5],
            geometry=policies['warm']['terrain_geometry_sha256'], metrics=grouped))
    return {'development_geometries': len(unique_geometry),
            'groups': {key: dict(paired_episodes=len(rows), counts={
                arm: {metric: sum(row['metrics'][arm][metric] for row in rows) for metric in rows[0]['metrics'][arm]}
                for arm in ('warm', 'A', 'B')}, comparisons={
                f'{arm}_vs_{reference}': dict(
                    wins=sum(row['metrics'][arm]['success'] > row['metrics'][reference]['success'] for row in rows),
                    losses=sum(row['metrics'][arm]['success'] < row['metrics'][reference]['success'] for row in rows))
                for arm, reference in [('A', 'warm'), ('B', 'warm'), ('B', 'A')]}, rows=rows)
                       for key, rows in reports.items()}}


def wrap(root, script, arguments):
    return ['bash', str(EVAL_WORK/'bin/b4_root_view_python.sh'), str(script), *map(str, arguments)]


def run_all(root, output, tasks, paths, execute, contacts):
    pins = {name: {'path': str(path), 'sha256': sha} for name, (path, sha) in paths.items()}
    receipt = dict(tasks=tasks, policies=pins, src=source_manifest(root/'src'),
                   manifest=digest(root/'metadata/dataset_manifest.json'), normalizer=digest(root/'metadata/normalizer.json'),
                   runtime={str(path): digest(path) for path in (
                       EVAL_WORK/'bin/b4_root_view_python.sh',
                       root/'reference/teacher_recording_v2/record_episodes.py',
                       root/'reference/teacher_flat_collection/record_flat_episodes.py',
                       root/'reference/teacher_transition/audit_approach.py')},
                   inference=dict(mode='coherent', scale=GUIDANCE_SCALE, ddim_steps=DDIM_STEPS, rolling=False))
    if not execute:
        print(json.dumps(receipt, indent=2))
        return
    for name, (path, expected) in paths.items():
        if digest(path) != expected:
            raise ValueError(f'Checkpoint hash mismatch for {name}')
    maps = {task['spec']['seed'] for task in tasks if 'spec' in task}
    import torch
    for path, _ in paths.values():
        checkpoint = torch.load(path, map_location='cpu', weights_only=False)
        for cohort in checkpoint.get('training_recipe', {}).get('data_cohorts', {}).values():
            if cohort and maps.intersection(cohort['seeds']):
                raise ValueError(f'Closed-loop development maps overlap a checkpoint training or selection cohort: {path}')
        del checkpoint
    output.mkdir(parents=True)
    write_json(output/'plan.json', receipt)
    observed, traces, replay, contacts_by_case = [], defaultdict(list), {}, []
    environment = {**os.environ, 'B4_EVAL_WORK': str(EVAL_WORK), 'B4_EVAL_REPO': str(root)}
    for number, task in enumerate(tasks):
        if shutil.disk_usage(output).free < 10.25 * 2**30:
            raise RuntimeError('B4 evaluation reached the disk reserve')
        destination = output/f'{number:04d}_{task["stage"]}_{task["arm"]}'
        destination.mkdir()
        arguments = ['--repo', root, '--tools', root/'reference', '--manifest', root/'metadata/dataset_manifest.json',
                     '--normalizer', root/'metadata/normalizer.json', '--checkpoint', paths[task['arm']][0],
                     '--device', 'cuda:0', '--guidance-mode', 'coherent', '--guidance-scale', GUIDANCE_SCALE,
                     '--ddim-steps', DDIM_STEPS, '--sampler-seed', task['sampler_seed'], '--split', 'val',
                     '--output', destination]
        if 'spec' in task:
            spec = destination/'case.json'
            write_json(spec, task['spec'])
            arguments += ['--development-case', spec]
        else:
            arguments += ['--case', task['case']]
        if task['stage'] == 'replay':
            arguments += ['--trace-replay']
        if contacts and task['stage'] == 'paired':
            arguments += ['--dump-frames', '--dump-contacts']
        with (destination/'rollout.log').open('x') as log:
            subprocess.run(wrap(root, root/'src/evaluate_student.py', arguments), env=environment,
                           stdout=log, stderr=subprocess.STDOUT, timeout=1800, check=True)
        files = sorted((destination/task['case']).glob('episode_*.metrics.json'))
        rows = [json.loads(file.read_text()) for file in files]
        if sorted(row['episode_id'] for row in rows) != sorted(task['expected']):
            raise ValueError(f'Missing or duplicate metrics: {destination}')
        if task['stage'] == 'paired' and (len(rows) != 1 or rows[0]['goal_distance_m'] != GOAL_DISTANCE):
            raise ValueError('Development recording does not match its route contract')
        if any(row['checkpoint_sha256'] != paths[task['arm']][1] for row in rows):
            raise ValueError('Checkpoint identity changed during evaluation')
        observed.append(rows)
        if task['stage'] == 'replay':
            traces[task['arm']].append(files[0].with_name(files[0].name.replace('.metrics.json', '.replay.npz')))
        if contacts and task['stage'] == 'paired':
            from b4_contacts import support_events
            for row in rows:
                frame_file = destination/task['case']/'frames'/(row['episode_id']+'.frames.npz')
                contacts_by_case.append(dict(task=task, events=support_events(frame_file)))
    for arm, files in traces.items():
        replay[arm] = [replay_difference(files[0], later) for later in files[1:]]
    write_json(output/'paired_summary.json', {**paired_summary(tasks, observed), 'same_seed_replay': replay,
                                             'contact_diagnostics': contacts})
    if contacts:
        write_json(output/'support_events.json', contacts_by_case)


def collection_plan(root, manifest, args):
    frozen_nontrain = {row['terrain_seed'] for row in manifest['episodes'] if row['split'] != 'train'}
    if args.kind == 'development':
        seeds = args.maps or OFFLINE_VAL_SEEDS
        if set(seeds) & ({row['terrain_seed'] for row in manifest['episodes']} | set(DEVELOPMENT_SEEDS) | set(TRAIN_RECOVERY_SEEDS)):
            raise ValueError('Offline validation maps overlap another cohort')
    else:
        seeds = args.maps or TRAIN_RECOVERY_SEEDS
        if set(seeds) & (frozen_nontrain | set(DEVELOPMENT_SEEDS) | set(OFFLINE_VAL_SEEDS)):
            raise ValueError('Recovery seeds overlap evaluation scenes')
        if not 9 <= args.takeover_min < args.takeover_max < 950:
            raise ValueError('Invalid takeover step bounds')
    if len(set(seeds)) != len(seeds) or any(not 0 <= seed < 2**31 for seed in seeds) or not 1 <= args.max_cases <= 15:
        raise ValueError('Distinct seeds and a case budget of 1–15 are required')
    if args.offset < 0:
        raise ValueError('Collection offset must be nonnegative')
    tasks = []
    for seed, friction in list(itertools.product(seeds, MATERIALS))[args.offset:args.offset+args.max_cases]:
        case = f'{args.kind}_seed{seed}_material{MATERIALS.index(friction)}'
        final = args.output/case
        flags = ['--repo', root, '--output', final, '--terrain', 'stairs_down', '--levels', 6,
                 '--num-envs', 1, '--seed', seed, '--seconds', HORIZON_SECONDS, '--goal-distance', GOAL_DISTANCE,
                 '--friction-static', friction[0], '--friction-dynamic', friction[1]]
        if args.kind == 'development':
            script = root/'reference/teacher_recording_v2/record_episodes.py'
            flags += ['--split', 'val']
        else:
            script = root/'src/b4_record_recovery.py'
            flags += ['--split', 'train', '--student-checkpoint', args.policy, '--student-sha256', args.policy_sha256,
                      '--student-normalizer', root/'metadata/normalizer.json', '--student-manifest',
                      root/'metadata/dataset_manifest.json', '--min-student-steps', args.takeover_min,
                      '--max-student-steps', args.takeover_max, '--min-progress', args.takeover_progress]
        tasks.append(dict(case=case, command=wrap(root, script, flags)))
    if not tasks:
        raise ValueError('No collection cases in the requested shard')
    return tasks


def collect(root, manifest, args):
    tasks = collection_plan(root, manifest, args)
    if not args.execute:
        print(json.dumps(tasks, indent=2))
        return
    args.output.mkdir(parents=True)
    logs = args.output/'logs'
    logs.mkdir()
    write_json(args.output/'plan.json', tasks)
    path = os.pathsep.join(map(str, (root/'src', HOST_ROOT, RECORDER.parent)))
    environment = {**os.environ, 'B4_EVAL_WORK': str(EVAL_WORK), 'B4_EVAL_REPO': str(root),
                   'PYTHONPATH': path + os.pathsep + os.environ.get('PYTHONPATH', '')}
    for task in tasks:
        if shutil.disk_usage(args.output).free < 11.5*2**30:
            raise RuntimeError('B4 H5 collection reached the disk reserve')
        with (logs/(task['case']+'.log')).open('x') as log:
            subprocess.run(task['command'], env=environment, stdout=log, stderr=subprocess.STDOUT,
                           timeout=1800, check=True)


def train_pair(root, args):
    if len(set(args.seeds)) != len(args.seeds) or len(args.seeds) < 2:
        raise ValueError('Training conclusions require at least two distinct training seeds')
    common = [STUDENT_PYTHON, str(root/'train_b4_finetune_candidate.py'), '--root', str(root),
              '--warm-start', str(args.warm), '--warm-start-sha256', args.warm_sha256,
              '--v4-sampling', 'down_l6', '--down-l6-scope', 'all', '--v4-main-mass', '0.2964',
              '--effective-l6-mass', str(args.mass), '--flat-recovery-slots', str(args.flat_slots),
              '--steps', str(args.steps), '--lr', '3e-5', '--warmup', str(min(200, args.steps)),
              '--val-every', '500', '--recovery-data', str(args.recovery_data.resolve()), '--development-data',
              str(args.development_data.resolve()), '--require-no-eval']
    tasks = [common + ['--seed', str(seed), '--event-mixture', str(mixture),
                       '--run-dir', str(args.output/f'seed_{seed}_{arm}')]
             for seed, (arm, mixture) in itertools.product(args.seeds, (('A', 0.), ('B', .5)))]
    if not args.execute:
        print(json.dumps(tasks, indent=2))
        return
    environment = {**os.environ, 'PYTHONDONTWRITEBYTECODE': '1'}
    subprocess.run(common + ['--audit-data'], env=environment, check=True)
    args.output.mkdir(parents=True)
    write_json(args.output/'plan.json', tasks)
    for command in tasks:
        subprocess.run(command, env=environment, check=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root', type=Path, default=Path(__file__).resolve().parents[1])
    commands = parser.add_subparsers(dest='mode', required=True)
    evaluate = commands.add_parser('evaluate')
    evaluate.add_argument('--output', type=Path, required=True)
    evaluate.add_argument('--execute', action='store_true')
    evaluate.add_argument('--maps', type=int, nargs='+', default=list(DEVELOPMENT_SEEDS))
    evaluate.add_argument('--sampler-seeds', type=int, nargs='+', default=[901, 902])
    evaluate.add_argument('--replays', type=int, default=2)
    evaluate.add_argument('--contacts', action='store_true')
    evaluate.add_argument('--policy', nargs=3, action='append', metavar=('ARM', 'PATH', 'SHA256'))
    capture = commands.add_parser('collect')
    capture.add_argument('kind', choices=['development', 'recovery'])
    capture.add_argument('--output', type=Path, required=True)
    capture.add_argument('--execute', action='store_true')
    capture.add_argument('--maps', type=int, nargs='+')
    capture.add_argument('--offset', type=int, default=0)
    capture.add_argument('--max-cases', type=int, default=5)
    capture.add_argument('--takeover-max', type=int, default=200)
    capture.add_argument('--takeover-min', type=int, default=45)
    capture.add_argument('--takeover-progress', type=float, default=0.)
    capture.add_argument('--policy', type=Path, default=WARM)
    capture.add_argument('--policy-sha256', default=DEFAULT_POLICIES['warm'][1])
    train = commands.add_parser('train-pair')
    train.add_argument('--output', type=Path, required=True)
    train.add_argument('--execute', action='store_true')
    train.add_argument('--recovery-data', type=Path, required=True)
    train.add_argument('--development-data', type=Path, required=True)
    train.add_argument('--seeds', type=int, nargs='+', default=[101, 202])
    train.add_argument('--mass', type=float, default=.05)
    train.add_argument('--flat-slots', type=int, default=2)
    train.add_argument('--steps', type=int, default=5000)
    train.add_argument('--warm', type=Path, default=WARM)
    train.add_argument('--warm-sha256', default=DEFAULT_POLICIES['warm'][1])
    args = parser.parse_args()
    root = args.root.resolve()
    args.output = args.output.resolve()
    if args.mode == 'train-pair':
        train_pair(root, args)
        return
    manifest = json.loads((root/'metadata/dataset_manifest.json').read_text())
    if args.mode == 'collect':
        collect(root, manifest, args)
        return
    if len(set(args.maps)) != len(args.maps) or len(args.maps) < 3:
        parser.error('Paired evaluation requires at least three distinct maps')
    if len(set(args.sampler_seeds)) != len(args.sampler_seeds) or len(args.sampler_seeds) < 2:
        parser.error('Paired evaluation requires at least two distinct sampler seeds')
    if set(args.maps) & set(TRAIN_RECOVERY_SEEDS):
        parser.error('Development maps overlap the recovery collection defaults')
    if args.replays < 2:
        parser.error('Specify at least two same-seed replay probes')
    policies = dict(DEFAULT_POLICIES)
    for name, path, sha in args.policy or []:
        if name not in policies:
            parser.error('Policy arm must be warm, A or B')
        policies[name] = (Path(path).resolve(), sha)
    run_all(root, args.output, eval_tasks(manifest, args), policies, args.execute, args.contacts)


if __name__ == '__main__':
    main()
