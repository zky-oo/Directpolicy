"""Score the complete, frozen v2 validation or test scenario list."""
import argparse
from collections import Counter
import json
import math
from pathlib import Path


DIRECTORY = Path(__file__).resolve().parent
SPLIT_SEEDS = {'val': 1000, 'test': 1100}
TERRAINS = ('stairs_up', 'stairs_down', 'slopes', 'stepping_stones_columns')
TEACHER_PROFILE = 'rpl_heightmap_privileged'
TASK = {
    'goal_distance_m': 6,
    'finish_half_width_m': 3.5,
    'horizon_s': 20,
    'control_dt_s': 0.02,
    'max_actual_joint_limit_excess_deg': 10,
    'command': [0.5, 0, 0, 0, 0],
}


def index_by_id(rows, label):
    index = {}
    for row in rows:
        episode_id = row['episode_id']
        if episode_id in index:
            raise ValueError(f'{label} contains duplicate episode_id {episode_id}')
        index[episode_id] = row
    return index


def require_coverage(expected, actual, label):
    missing = sorted(set(expected) - set(actual))
    extra = sorted(set(actual) - set(expected))
    if missing or extra:
        raise ValueError(f'{label} must cover all scenes. Missing {len(missing)} {missing[:3]}, '
                         f'extra {len(extra)} {extra[:3]}')


def load_scenes(path):
    data = json.loads(Path(path).read_text())
    if data['schema'] != 'rpl_teacher_v2_heldout_scenes' or data['task'] != TASK:
        raise ValueError('Expected the v2 heldout scenario index and task')
    scenes = data['scenes']
    index_by_id(scenes, 'Scene index')
    counts = Counter((row['split'], row['terrain'], row['terrain_seed']) for row in scenes)
    expected = Counter({(split, terrain, seed): 20 for split, seed in SPLIT_SEEDS.items()
                        for terrain in TERRAINS})
    if counts != expected:
        raise ValueError('The v2 scene index must have all 20 scenes per terrain per split')
    return scenes


def teacher_successes(scenes, dataset_manifest):
    if dataset_manifest['schema'] != 'teacher_dataset_manifest_v2' or dataset_manifest['rescore_legacy']:
        raise ValueError('Expected the original v2 dataset manifest')
    rows = [row for row in dataset_manifest['episodes'] if row['split'] in SPLIT_SEEDS]
    source = index_by_id(rows, 'Dataset manifest')
    scene_index = index_by_id(scenes, 'Scene index')
    require_coverage(scene_index, source, 'Dataset manifest')
    heldout = dataset_manifest['heldout_scene_ids']
    if len(heldout) != len(set(heldout)):
        raise ValueError('Duplicate IDs in heldout_scene_ids')
    require_coverage(scene_index, heldout, 'heldout_scene_ids')
    keys = ('split', 'terrain', 'terrain_seed', 'terrain_level', 'terrain_geometry_sha256',
            'friction_static', 'friction_dynamic')
    for episode_id, row in source.items():
        if any(row[key] != scene_index[episode_id][key] for key in keys):
            raise ValueError(f'Teacher scene metadata differs for {episode_id}')
        if type(row['qualified']) is not bool:
            raise ValueError(f'Expected a boolean teacher result for {episode_id}')
    return {episode_id: row['qualified'] for episode_id, row in source.items()}


def rollout_successes(scenes, rollouts):
    results = index_by_id(rollouts, 'Rollout results')
    require_coverage(index_by_id(scenes, 'Scene index'), results, 'Rollout results')
    successes = {}
    for episode_id, row in results.items():
        reached = row['reached_goal']
        survived = row['survived_20s']
        excess = row['actual_joint_limit_excess_deg']
        if type(reached) is not bool or type(survived) is not bool:
            raise ValueError(f'Expected boolean task checks for {episode_id}')
        if type(excess) not in (float, int) or not math.isfinite(excess) or excess < 0:
            raise ValueError(f'Invalid actual joint limit excess for {episode_id}')
        successes[episode_id] = reached and survived and excess <= TASK['max_actual_joint_limit_excess_deg']
    return successes


def summarize(results):
    total = len(results)
    successes = sum(row['success'] for row in results)
    p = successes / total
    z = 1.959963984540054
    scale = 1 + z * z / total
    center = (p + z * z / (2 * total)) / scale
    half = z * math.sqrt((p * (1 - p) + z * z / (4 * total)) / total) / scale
    return {'successes': successes, 'scenes': total, 'success_rate': p,
            'wilson_95_nominal': [max(0., center - half), min(1., center + half)]}


def score(scenes, successes, split, policy, observation_profile):
    rows = [{'episode_id': row['episode_id'], 'terrain': row['terrain'],
             'success': int(successes[row['episode_id']])} for row in scenes]
    return {
        'policy': policy,
        'observation_profile': observation_profile,
        'split': split,
        'overall': summarize(rows),
        'by_terrain': {terrain: summarize([row for row in rows if row['terrain'] == terrain])
                       for terrain in TERRAINS},
        'results': rows,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--split', choices=SPLIT_SEEDS, required=True)
    parser.add_argument('--scenes', type=Path, default=DIRECTORY / 'heldout_scenes.json')
    parser.add_argument('--dataset-manifest', type=Path,
                        default=DIRECTORY / 'pipeline_validation/dataset_manifest.json')
    parser.add_argument('--observation-profile', help='Input profile used by the rollout policy')
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument('--teacher', action='store_true', help='Score the recorded teacher')
    mode.add_argument('--rollouts', type=Path, help='Score a JSON array from a new policy')
    args = parser.parse_args()
    if args.rollouts and not (args.observation_profile or '').strip():
        parser.error('--rollouts requires --observation-profile')
    if args.teacher and args.observation_profile:
        parser.error(f'The teacher has the fixed observation profile {TEACHER_PROFILE}')
    try:
        scenes = load_scenes(args.scenes)
        selected = [row for row in scenes if row['split'] == args.split]
        if args.teacher:
            successes = teacher_successes(scenes, json.loads(args.dataset_manifest.read_text()))
        else:
            successes = rollout_successes(selected, json.loads(args.rollouts.read_text()))
        profile = TEACHER_PROFILE if args.teacher else args.observation_profile.strip()
        result = score(selected, successes, args.split, 'teacher' if args.teacher else 'rollout', profile)
    except (KeyError, TypeError, ValueError, OSError) as error:
        parser.error(str(error))
    print(json.dumps(result, indent=2))


if __name__ == '__main__':
    main()
