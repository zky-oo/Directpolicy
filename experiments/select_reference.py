"""Score reference-conditioned EMA candidates on the independent flat development split."""

import argparse
from collections import defaultdict
import json
import os
from pathlib import Path
from statistics import median
import subprocess
import sys

import evaluate as native


def development_plan(manifest):
    rows = native.load(manifest)['episodes']
    groups = defaultdict(list)
    for row in rows:
        if row['split'] == 'val' and row['qualified'] and row['terrain_level'] == 0:
            path = Path(row['path'])
            groups[path.parent.name].append(row)
    if len(groups) != 5 or any(len(group) != 4 for group in groups.values()):
        raise ValueError('Expected 20 independent flat development episodes')
    return dict(cases=[dict(case=case, mode='flat', cohort='development',
                            sampler_seed=801+i, contact=False,
                            rows=sorted(group, key=lambda row: row['episode_id']))
                       for i, (case, group) in enumerate(sorted(groups.items()))])


def case_results(path, case, pin):
    folder = path / case['case']
    summary = native.load(folder / 'recording_summary.json')
    expected = {row['episode_id']: row for row in case['rows']}
    rows = []
    for file in sorted(folder.glob('episode_*.metrics.json')):
        row = native.load(file)
        source = expected[row['episode_id']]
        controller = row['controller']
        if (row['checkpoint_sha256'] != pin or row['teacher_action_steps'] != 0
                or row['terrain_seed'] != source['terrain_seed']
                or row['terrain_geometry_sha256'] != source['terrain_geometry_sha256']
                or any(row[key] != source[key] for key in ('friction_static', 'friction_dynamic'))
                or controller['replan_frames'] != 1 or controller['guidance_scale'] != 0.
                or controller['upper_reference_default'] != 'recorded_flat_joint_pose'
                or controller['plan_overlap_steps'] != 3 or controller['new_plan_weight'] != .25):
            raise ValueError('Invalid development controller or scene')
        tracking = row['flat_command_tracking']
        success = row['survived_20s'] and row['joint_limit_pass'] and len(tracking) == 5 and all(
            segment['tracked'] for segment in tracking)
        if bool(row['success']) != bool(success):
            raise ValueError('Native development success differs from the flat predicate')
        rows.append(row)
    if len(rows) != summary['episodes'] or sorted(expected) != sorted(row['episode_id'] for row in rows):
        raise ValueError('Incomplete development rollouts')
    return rows


def evaluate(candidate, manifest, plan):
    receipt = native.load(candidate/'completed.json')
    protocol = native.load(candidate/'training_manifest.json')
    pin = receipt['checkpoint_sha256']
    if (not receipt['training_complete'] or not 0 < receipt['optimizer_steps'] <= protocol['steps']
            or protocol['recipe'] != 'g1_reference_continuity'
            or native.sha(candidate/'training_manifest.json') != receipt['manifest_sha256']
            or native.sha(candidate/'student_final.pt') != pin
            or protocol['training_policy_sha256'] != native.sha(native.POLICY_RUNTIME/'src/policy.py')
            or protocol['base_manifest_sha256'] != native.sha(manifest)):
        raise ValueError('Unverified reference candidate')
    result = candidate/'development_result.json'
    pose_path = native.POLICY_RUNTIME/'reference_pose.json'
    pose_hash = native.sha(pose_path)
    if native.load(pose_path)['train_manifest_sha256'] != protocol['base_manifest_sha256']:
        raise ValueError('Deployment reference was derived from a different training partition')
    if result.exists():
        prior = native.load(result)
        if prior['checkpoint_sha256'] != pin or prior['upper_reference_sha256'] != pose_hash:
            raise ValueError('Development result belongs to a different checkpoint')
        return prior
    native.stage_adapter()
    all_rows = []
    for index, case in enumerate(plan['cases']):
        target = candidate/'development_native'/f'{index:03d}'
        target.mkdir(parents=True, exist_ok=True)
        if not (target/case['case']/'recording_summary.json').exists():
            cmd = ['bash', str(native.RUNTIME/'bin/b4_root_view_python.sh'), str(Path(__file__).resolve()),
                   str(manifest), str(candidate), '--case', str(index), '--destination', str(target)]
            env = dict(os.environ, B4_EVAL_WORK=str(native.RUNTIME), B4_EVAL_REPO=str(native.POLICY_RUNTIME),
                       PYTHONPATH=str(native.POLICY_RUNTIME/'src'))
            with (target/'run.log').open('w') as log:
                run = subprocess.run(cmd, env=env, stdout=log, stderr=subprocess.STDOUT, timeout=420)
            if run.returncode not in (0, -11, 139):
                raise RuntimeError(f'Development simulator exited {run.returncode}: {target}/run.log')
        all_rows.extend(case_results(target, case, pin))
    score = dict(checkpoint_sha256=pin, steps=receipt['optimizer_steps'], episodes=all_rows,
                 success=sum(row['success'] for row in all_rows), survived=sum(row['survived_20s'] for row in all_rows),
                 stop_passed=sum(segment['tracked'] and not any(segment['target'])
                                 for row in all_rows for segment in row['flat_command_tracking']),
                 median_frames=median(row['frames'] for row in all_rows),
                 base_manifest_sha256=native.sha(manifest), upper_reference_sha256=pose_hash)
    native.save(result, score)
    print(json.dumps({k: v for k, v in score.items() if k != 'episodes'}), flush=True)
    return score


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('manifest', type=Path)
    parser.add_argument('candidates', nargs='+', type=Path)
    parser.add_argument('--case', type=int)
    parser.add_argument('--destination', type=Path)
    parser.add_argument('--selection', type=Path)
    args = parser.parse_args()
    plan = development_plan(args.manifest)
    if args.case is not None:
        native.child(args.case, args.destination, plan, False, args.candidates[0], 1, None)
    else:
        scores = [evaluate(candidate, args.manifest, plan) for candidate in args.candidates]
        if args.selection:
            chosen = max(range(len(scores)), key=lambda i: tuple(scores[i][field] for field in
                         ('success', 'stop_passed', 'survived', 'median_frames')))
            native.save(args.selection, dict(candidate=str(args.candidates[chosen]),
                        scores=[{k: v for k, v in score.items() if k != 'episodes'} for score in scores]))
