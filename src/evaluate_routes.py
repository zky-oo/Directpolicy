"""Evaluate a scoped EMA on matched stair and slope cases in Isaac Gym."""
import argparse
import json
from pathlib import Path
import subprocess
import sys
from types import SimpleNamespace

TERRAINS = ('stairs_up', 'stairs_down', 'slopes')


def read(path):
    return json.loads(path.read_text())


def run_case(args, case, manifest):
    import isaacgym  # Import before torch in the simulator environment.
    import evaluate_student as native
    import evaluation_bridge
    from checkpoint_io import file_sha256
    from reference_control import ReferenceControl
    from student_adapter import StudentAdapter

    if file_sha256(args.normalizer) != manifest['normalizer_sha256']:
        raise ValueError('Normalizer does not match the exported training protocol')
    if file_sha256(args.reference_pose) != manifest['deployment_reference_sha256']:
        raise ValueError('Upper-body reference does not match the exported training protocol')
    pose = read(args.reference_pose)['pose_rad']

    class ReferenceAdapter(ReferenceControl, StudentAdapter):
        def __init__(self, *options, **kwargs):
            super().__init__(*options, default_upper_reference=pose, **kwargs)

    evaluation_bridge.StudentAdapter = ReferenceAdapter
    build_source = native.build_source

    def fixed_columns(text, item, options):
        result = build_source(text, item, options)
        marker = '    cfg=core.add_clean_camera(core.configure(ckpt,args))\n'
        cols = int(case['terrain_cols'])
        return native.replace_once(result, marker, marker +
            f'    term=replace(cfg.terrain.terrain_term,num_cols={cols})\n'
            '    cfg=replace(cfg,terrain=replace(cfg.terrain,terrain_term=term))\n')

    native.build_source = fixed_columns
    native.run_case(SimpleNamespace(
        repo=args.sim_repo, tools=args.recorder_tools, output=args.output,
        checkpoint=args.checkpoint, normalizer=args.normalizer, manifest=args.training_manifest,
        device=args.device, guidance_scale=0., ddim_steps=2, guidance_mode='standard',
        rolling=False, allow_legacy_diagnostic=False, sampler_seed=case['sampler_seed'],
        teacher_push_map=None, trace_replay=False, dump_frames=False, dump_contacts=False,
    ), case)


def read_results(output, case, checkpoint_hash):
    results = []
    wanted = {row['episode_id'] for row in case['rows']}
    for path in sorted((output/case['case']).glob('*.metrics.json')):
        row = read(path)
        controller = row['controller']
        if (row['checkpoint_sha256'] != checkpoint_hash or row['teacher_action_steps'] != 0
                or controller['replans'] != controller['student_steps']
                or controller['new_plan_weight'] != .25):
            raise ValueError(f'Unexpected evaluation controller in {path}')
        results.append(dict(row, cohort=case['cohort'], case=case['case']))
    if len(results) != len(wanted) or {r['episode_id'] for r in results} != wanted:
        raise ValueError(f"Incomplete evaluation case {case['case']}")
    return results


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('plan', 'checkpoint', 'normalizer', 'training-manifest', 'reference-pose',
                 'sim-repo', 'recorder-tools', 'output'):
        parser.add_argument('--'+name, type=Path, required=True)
    parser.add_argument('--device', default='cuda:0')
    parser.add_argument('--native-python', type=Path, help='Optional Isaac Gym shell wrapper')
    parser.add_argument('--case-index', type=int, help=argparse.SUPPRESS)
    args = parser.parse_args()
    plan, manifest = read(args.plan), read(args.training_manifest)
    if manifest['controller'] != 'fresh_ddim2_overlap_50hz':
        raise ValueError('This evaluator requires the reference-conditioned 50 Hz controller')
    cases = {i: case for i, case in enumerate(plan['cases']) if case['mode'] == 'matched'
             and case['cohort'] in ('seen', 'unseen') and case['rows']
             and len({row['terrain'] for row in case['rows']}) == 1
             and case['rows'][0]['terrain'] in TERRAINS}
    if args.case_index is not None:
        return run_case(args, cases[args.case_index], manifest)
    if not cases:
        raise ValueError('No matched stair or slope cases in the plan')

    from hashlib import file_digest
    with args.checkpoint.open('rb') as f:
        checkpoint_hash = file_digest(f, 'sha256').hexdigest()
    args.output.mkdir(parents=True, exist_ok=True)
    command = ['bash', str(args.native_python)] if args.native_python else [sys.executable]
    rows = []
    for index, case in cases.items():
        target = args.output/case['case']
        if not (target/'recording_summary.json').is_file():
            subprocess.run(command + [str(Path(__file__).resolve()), *sys.argv[1:],
                                      '--case-index', str(index)], check=True)
        rows.extend(read_results(args.output, case, checkpoint_hash))
    summary = [{'terrain': terrain, 'cohort': cohort, 'trials': len(group),
                'passed': sum(row['success'] for row in group)}
               for terrain in TERRAINS for cohort in ('seen', 'unseen')
               if (group := [r for r in rows if r['terrain'] == terrain and r['cohort'] == cohort])]
    (args.output/'summary.json').write_text(json.dumps({'checkpoint_sha256': checkpoint_hash,
        'summary': summary, 'episodes': rows}, allow_nan=False, indent=2)+'\n')


if __name__ == '__main__':
    main()
