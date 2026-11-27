"""Run frozen validation/test cases through the native simulator, without UI."""
import argparse
from collections import defaultdict
import hashlib
import json
from pathlib import Path
import subprocess
import sys

from runtime_contract import require_functional_gate, source_manifest, write_json
from b0_6_push_consistency import check_case_coverage


def replace_once(source, before, after):
    if source.count(before) != 1:
        raise ValueError('Native recorder source no longer matches the reviewed hook: '+before[:80])
    return source.replace(before, after)


def plan_cases(manifest, split):
    groups = defaultdict(list)
    for row in manifest['episodes']:
        if row['split'] == split:
            groups[row['episode_id'].rsplit('_env', 1)[0]].append(row)
    cases = []
    for case, rows in sorted(groups.items()):
        rows.sort(key=lambda r: r['episode_id'])
        if [int(r['episode_id'].rsplit('_env', 1)[1]) for r in rows] != list(range(len(rows))):
            raise ValueError('Case environment index is incomplete')
        mode = 'approach' if '_approach_' in case else 'flat' if rows[0]['terrain'] == 'flat' else 'obstacle'
        cases.append({'case': case, 'mode': mode, 'rows': rows})
    ids = [r['episode_id'] for case in cases for r in case['rows']]
    expected = [r for r in manifest['heldout_scene_ids'] if r in set(ids)]
    if len(ids) != 115 or len(set(ids)) != 115 or set(ids) != set(expected):
        raise ValueError('Frozen split must contain all 115 scenes, including teacher failures')
    return cases


def build_source(source, case, settings):
    flat = case['mode'] == 'flat'
    before = "    from holosoma.agents.modules.module_utils import setup_ppo_actor_module\n"
    start = source.index(before)
    stop = source.index('    limits=npcopy(sim.hard_dof_pos_limits)', start)
    source = source[:start]+source[stop:]
    if case['mode'] == 'approach':
        marker = '    cfg=core.add_clean_camera(core.configure(ckpt,args))\n'
        source = replace_once(source, marker, marker +
            "    terrain_spec = cfg.terrain.terrain_term\n"
            "    spawn = replace(terrain_spec.spawn, xy_offset_terrain_mask=[], xy_offset_range_x_masked=[-.70,-.62], xy_offset_range_y_masked=[-.04,.04], query_terrain_height=True, use_grid_sampling=False)\n"
            "    cfg = replace(cfg, terrain=replace(cfg.terrain, terrain_term=replace(terrain_spec, platform_size=3.1, spawn=spawn)))\n")
    marker = '    fk_max=0.\n'
    source = replace_once(source, marker,
        '    from evaluation_bridge import EvaluationBridge\n' +
        '    student = EvaluationBridge(**'+repr(settings)+', terrain=terrain.terrain, terrain_config=cfg.terrain.terrain_term)\n'+marker)
    block = ("                actions=[]\n"
             "                for key in ['lower_body','upper_body']:\n"
             "                    packed=torch.cat([obs[k] for k in actor_cfg[key].input_dim],dim=1)\n"
             "                    actions.append(actors[key].act_inference({'actor_obs':packed}))\n"
             "                action=torch.cat(actions,dim=1);raw=npcopy(action);target=defaults+np.clip(raw,-100,100)*scales")
    cmd = "schedule[step,:,:3]" if flat else "np.tile([args.vx,0.,0.],(n,1)).astype(np.float32)"
    source = replace_once(source, block,
        '                action=student.step(state114,velocity_valid,bank,when,defaults,scales,'+cmd+',was_live)\n'
        '                raw=npcopy(action);target=defaults+np.clip(raw,-100,100)*scales')
    if settings.get('dump_contacts') and not flat:
        marker = '                commands5=np.tile([args.vx,0.,0.,0.,0.],(n,1)).astype(np.float32)\n'
        source = replace_once(source, marker, '                contact_center,contact_load=student.contact_centroids(contact_points,n)\n'+marker)
        source = replace_once(source, '                    foot_net_contact_force=npcopy(sim.contact_forces[:,feet]),',
                                '                    contact_center_native=contact_center,contact_load_native=contact_load,\n'
                                '                    foot_net_contact_force=npcopy(sim.contact_forces[:,feet]),')
    return replace_once(source, 'save_episode(path,a,bank.data[eid],info)',
                         'student.save_episode(path,a,bank.data[eid],info)')


def run_case(args, case):
    tools = args.tools.resolve()
    recorder = tools/('teacher_flat_collection/record_flat_episodes.py' if case['mode']=='flat' else 'teacher_recording_v2/record_episodes.py')
    output = args.output/case['case']
    expected_pushes = {}
    if case['mode'] == 'obstacle':
        scene_file = json.loads((tools/'teacher_recording_v2/heldout_scenes.json').read_text())
        expected_pushes = {r['episode_id']: r['scheduled_pushes'] for r in scene_file['scenes']}
    # 推扰期望表按 case 全覆盖门控: 教师配对表未收录的 case（例如 seed1020 的 approach 楼梯）
    # 不接断言, 也不致命; 半覆盖则是配置错误, 直接 fail-closed。
    push_map = {}
    if args.teacher_push_map:
        push_map = json.loads(args.teacher_push_map.read_text()).get('expected_push_schedule', {})
    covered = check_case_coverage([row['episode_id'] for row in case['rows']], push_map)
    expected_push_schedule = push_map if covered else None
    settings = dict(normalizer=str(args.normalizer.resolve()), checkpoint=str(args.checkpoint.resolve()),
                    manifest=str(args.manifest.resolve()), rows=case['rows'], output=str(output.resolve()),
                    options=dict(device=args.device, guidance_scale=args.guidance_scale, ddim_steps=args.ddim_steps,
                                 guidance_mode=args.guidance_mode,
                                 rolling=args.rolling, allow_legacy=args.allow_legacy_diagnostic, seed=args.sampler_seed),
                    approach_auditor=str(tools/'teacher_transition/audit_approach.py') if case['mode']=='approach' else None,
                    expected_pushes=expected_pushes)
    settings['trace_replay'] = args.trace_replay
    settings['forbidden_geometry'] = case.get('forbidden_geometry')
    if expected_push_schedule is not None:
        settings['expected_push_schedule'] = expected_push_schedule
        settings['require_push_flags'] = True
    if args.dump_frames:
        settings['frames_dump_dir'] = str(output.resolve()/'frames')
    if args.dump_contacts:
        if not args.dump_frames:
            raise ValueError('--dump-contacts requires --dump-frames')
        settings['dump_contacts'] = case['mode'] != 'flat'
    source = build_source(recorder.read_text(), case, settings)
    sys.path[:0] = [str(recorder.parent), str(tools/'teacher_recording_v2'), str(tools/'teacher_transition')]
    row = case['rows'][0]
    command = [str(recorder), '--repo', str(args.repo.resolve()), '--output', str(output.resolve()),
               '--seed', str(row['terrain_seed']), '--split', row['split'],
               '--friction-static', str(row['friction_static']), '--friction-dynamic', str(row['friction_dynamic'])]
    if case['mode'] != 'flat':
        command += ['--terrain', row['terrain'], '--num-envs', str(len(case['rows'])),
                    '--levels', ','.join(str(r['terrain_level']) for r in case['rows']), '--seconds', '20']
        if case['mode']=='obstacle' and row['terrain']!='stepping_stones_columns':
            command.append('--push')
    sys.argv = command
    exec(compile(source, str(recorder), 'exec'), {'__name__':'__main__', '__file__':str(recorder)})


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for name in ('repo','tools','manifest','normalizer','checkpoint','output'):
        p.add_argument('--'+name, type=Path, required=True)
    p.add_argument('--split', choices=['val','test'], required=True)
    p.add_argument('--device', default='cpu')
    p.add_argument('--guidance-scale', type=float, default=1.)
    p.add_argument('--guidance-mode', choices=['standard','coherent'], default='standard')
    p.add_argument('--ddim-steps', type=int, choices=[2,3,4,10], default=2)
    p.add_argument('--rolling', action='store_true')
    p.add_argument('--allow-legacy-diagnostic', action='store_true')
    p.add_argument('--sampler-seed', type=int, default=901)
    p.add_argument('--case', help=argparse.SUPPRESS)
    p.add_argument('--flat-only', action='store_true')
    p.add_argument('--max-cases', type=int)
    p.add_argument('--plan-only', action='store_true')
    p.add_argument('--write-functional-gate', type=Path)
    p.add_argument('--teacher-push-map', type=Path, help='Teacher push schedule map for stair scenes (fail-closed assertions)')
    p.add_argument('--dump-frames', action='store_true', help='Write per-frame npz next to each episode metrics')
    p.add_argument('--dump-contacts', action='store_true', help='Extend the --dump-frames npz with foot_pos/foot_vel/foot_contact (requires --dump-frames)')
    p.add_argument('--trace-replay', action='store_true')
    p.add_argument('--development-case', type=Path, help='A disjoint, single-scene B4 development case')
    args = p.parse_args()
    if args.guidance_mode == 'coherent' and (args.rolling or args.ddim_steps != 2):
        p.error('Coherent guidance currently supports fresh DDIM-2 only')
    manifest = json.loads(args.manifest.read_text())
    if args.development_case:
        if args.split != 'val' or args.case or args.write_functional_gate or args.teacher_push_map:
            p.error('Development case requires val and cannot write the frozen functional gate')
        from b4_protocol import development_case
        selected = development_case(manifest, json.loads(args.development_case.read_text()))
        if args.plan_only:
            print(json.dumps(selected))
            return
        return run_case(args, selected)
    cases = plan_cases(manifest, args.split)
    if args.case:
        selected = next(c for c in cases if c['case']==args.case)
        if (args.output/args.case).exists():
            p.error('Evaluation case already exists')
        return run_case(args, selected)
    if args.output.exists() and any(args.output.iterdir()):
        p.error('Evaluation output must be a new directory; old results are never overwritten')
    if args.max_cases is not None and args.max_cases < 1:
        p.error('--max-cases must be positive')
    selected = [c for c in cases if not args.flat_only or c['mode']=='flat']
    if args.max_cases:
        selected = selected[:args.max_cases]
    push_map = {}
    if args.teacher_push_map:
        push_map = json.loads(args.teacher_push_map.read_text()).get('expected_push_schedule', {})
    selected_ids = {row['episode_id'] for case in selected for row in case['rows']}
    plan = {'split':args.split, 'expected_scene_count':115,
            'selected_scene_count':sum(len(c['rows']) for c in selected), 'cases':selected,
            'teacher_push_map': {'path': str(args.teacher_push_map) if args.teacher_push_map else None,
                                 'covered_episodes': len(push_map),
                                 'selected_episodes_covered': len(selected_ids & set(push_map)),
                                 'selected_episodes_uncovered': sorted(selected_ids - set(push_map))},
            'source_sha256':source_manifest(Path(__file__).parent)}
    write_json(args.output/'evaluation_plan.json', plan)
    if args.plan_only:
        return
    failed_cases = []
    for case in selected:
        command = [sys.executable, str(Path(__file__).resolve()), *sys.argv[1:], '--case', case['case']]
        with (args.output/(case['case']+'.log')).open('w') as log:
            try:
                result = subprocess.run(command, stdout=log, stderr=subprocess.STDOUT, timeout=1800)
                if result.returncode:
                    failed_cases.append(case['case'])
            except subprocess.TimeoutExpired:
                failed_cases.append(case['case'])
        write_json(args.output/'progress.json', {'last_case':case['case'], 'execution_errors':failed_cases})
    rows = [json.loads(path.read_text()) for path in sorted(args.output.glob('*/episode_*.metrics.json'))]
    expected = {r['episode_id'] for c in cases for r in c['rows']}
    ids = [r['episode_id'] for r in rows]
    if len(ids)!=len(set(ids)) or set(ids)-expected:
        raise RuntimeError('Duplicate or extra rollout IDs')
    complete = set(ids)==expected and not failed_cases
    summary = dict(split=args.split, complete=complete, expected_scenes=115, measured_scenes=len(rows),
                   missing_scene_ids=sorted(expected-set(ids)), execution_errors=failed_cases,
                   success_rate=sum(r['success'] for r in rows)/115 if complete else None,
                   by_terrain={t:{'scenes':sum(r['terrain']==t for r in rows),
                                  'successes':sum(r['success'] for r in rows if r['terrain']==t)}
                               for t in sorted({r['terrain'] for r in rows})}, episodes=rows)
    write_json(args.output/'evaluation_results.json', summary)
    if args.write_functional_gate:
        gate = dict(kind='trained_policy_functional_gate_v2', split=args.split, passed=True,
                    source_sha256=plan['source_sha256'],
                    manifest_sha256=hashlib.sha256(args.manifest.read_bytes()).hexdigest(),
                    normalizer_sha256=hashlib.sha256(args.normalizer.read_bytes()).hexdigest(),
                    episodes=[r for r in rows if r['terrain']=='flat'])
        try:
            require_functional_gate(gate, Path(__file__).parent, gate['manifest_sha256'],gate['normalizer_sha256'],manifest)
            if failed_cases:
                raise ValueError('Evaluation contains execution errors')
        except ValueError as error:
            gate.update(passed=False, reason=str(error))
        write_json(args.write_functional_gate, gate)
    if failed_cases or (not args.flat_only and not args.max_cases and not complete):
        raise SystemExit('Evaluation incomplete; see execution errors and missing IDs')


if __name__ == '__main__':
    main()
