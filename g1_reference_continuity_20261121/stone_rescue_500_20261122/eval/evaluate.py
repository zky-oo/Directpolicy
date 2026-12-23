"""Replay paired G1 terrain benchmarks at one plan per control tick."""

import argparse
from collections import defaultdict
import fcntl
import hashlib
import json
import os
from pathlib import Path
import shutil
from statistics import median
import subprocess
import sys


DEST = Path(__file__).resolve().parent
TRAIN = Path('/var/tmp/g1_stone1000_train_20261120')
LEGACY = Path('/var/tmp/g1_recovery_train_20261119')
POLICY_RUNTIME = Path(os.environ.get('G1_POLICY_RUNTIME', LEGACY/'runtime'))
RUNTIME = Path('/var/tmp/b4_eval_root_20261115')
PLAN = Path('/var/tmp/g1_recovery_eval_20261119/plan.json')
CHECKPOINT_SHA = '779706b15d8ea31a0af71a86d2612a30d5e3d0ca7b85e8158878f2fef1cc85b3'
PRED_ACTOR_REVISION = 'ffabd76c5e8b2abb993034db902aeef0012e3b1e'
MATCH_FIELDS = ('terrain', 'terrain_level', 'terrain_geometry_sha256', 'terrain_seed',
                'friction_static', 'friction_dynamic', 'vx_command_mps')


def load(path):
    return json.loads(path.read_text())


def save(path, data):
    pending = path.with_suffix('.partial')
    pending.write_text(json.dumps(data, ensure_ascii=False, allow_nan=False, indent=2) + '\n')
    pending.replace(path)


def sha(path):
    with path.open('rb') as file:
        digest = hashlib.sha256()
        for block in iter(lambda: file.read(1 << 20), b''):
            digest.update(block)
        return digest.hexdigest()


def stage_adapter():
    # Preserve native bootstrap, PD conversion, sensor validation and diagnostics.
    # Only expose the sampler and queue length for the experiment.
    src = (LEGACY / 'runtime/src/student_adapter.py').read_text()
    changes = [
        ('        self.buffer, self.actions = None, deque()',
         '        self.replan_frames = 4\n        self.buffer, self.actions = None, deque()'),
        ('    def step(self, state, velocity_valid, bank, now, defaults, scales, command):',
         '''    def plan(self, obs, command, anchor_delta, diagnostic):
        sampler = sample_coherent_actions if self.guidance_mode == 'coherent' else sample_actions
        sample, _, buffer = sampler(
            self.model, self.diffusion, obs, self.stats['future_state'],
            torch.as_tensor(command, device=self.device), self.guidance_scale,
            buffer=self.buffer, anchor_delta=anchor_delta,
            ddim_steps=self.ddim_steps, diagnostics=diagnostic, generator=self.generator)
        return sample, buffer

    def step(self, state, velocity_valid, bank, now, defaults, scales, command):'''),
        ('''            sampler = sample_coherent_actions if self.guidance_mode == 'coherent' else sample_actions
            sample, _, new_buffer = sampler(self.model, self.diffusion, obs, self.stats['future_state'],
                                                   torch.as_tensor(command, device=self.device), self.guidance_scale,
                                                   buffer=self.buffer, anchor_delta=delta,
                                                   ddim_steps=self.ddim_steps, diagnostics=diagnostic,
                                                   generator=self.generator)''',
         '            sample, new_buffer = self.plan(obs, command, delta, diagnostic)'),
        ('sample[:, :4]', 'sample[:, :self.replan_frames]'),
    ]
    for original, replacement in changes:
        if src.count(original) != 1:
            raise ValueError('The native student adapter changed: ' + original.splitlines()[0])
        src = src.replace(original, replacement, 1)
    path = DEST / 'student_adapter.py'
    compile(src, str(path), 'exec')
    path.write_text(src)


def child(index, destination, plan, rolling, training_run, replan_frames, fresh_probe):
    import isaacgym
    import numpy as np

    sys.path.append(str(LEGACY))
    import evaluation_bridge
    import rerun_eval as replay
    if rolling:
        from rolling_student import RollingStudentAdapter as base
    else:
        from student_adapter import StudentAdapter as base
    if training_run != TRAIN and load(training_run/'training_manifest.json').get('controller') == 'fresh_ddim2_overlap_50hz':
        from reference_control import ReferenceControl

        reference = load(POLICY_RUNTIME/'reference_pose.json')['pose_rad']

        # This evaluator writes compact metrics, with no recordings or frame dumps.
        # Match the enclosing evaluation driver's disk reserve for metrics-only rollouts.
        native_build = replay.native_eval.build_source

        def reference_build(source, case, settings):
            source = replay.native_eval.replace_once(source,
                "ap.add_argument('--min-free-gib',type=float,default=10.)",
                "ap.add_argument('--min-free-gib',type=float,default=7.75)")
            return native_build(source, case, settings)

        replay.native_eval.build_source = reference_build

        class ReferenceAdapter(ReferenceControl, base):
            def __init__(self, *args, **kwargs):
                super().__init__(*args, default_upper_reference=reference, **kwargs)

        base = ReferenceAdapter

    class MeasuredAdapter(base):
        def __init__(self, *args, **kwargs):
            super().__init__(*args, **kwargs)
            self.replan_frames = replan_frames
            self.info['replan_frames'] = replan_frames
            self.plan_times = []
            if fresh_probe:
                self.info['fresh_probe'] = fresh_probe
            if fresh_probe == 'fixed_noise':
                self.initial_noise_state = self.generator.get_state()
            if fresh_probe == 'overlap':
                self.overlap_actions = None

        def plan(self, obs, command, anchor_delta, diagnostic):
            if fresh_probe == 'fixed_noise':
                self.generator.set_state(self.initial_noise_state)
            if fresh_probe == 'endpoints':
                from fresh_probe import sample_endpoints

                diagnostic['raw_prediction_costs'] = []
                return sample_endpoints(self.model, self.diffusion, obs, self.generator), None
            sample, buffer = super().plan(obs, command, anchor_delta, diagnostic)
            if fresh_probe == 'overlap':
                # Both terms refer to the same absolute future control ticks.
                # Blend the three remaining commands from the previous plan.
                if self.overlap_actions is not None:
                    sample[:, :3] = self.overlap_actions[:, 1:].lerp(sample[:, :3], .25)
                self.overlap_actions = sample[:, :4].clone()
            return sample, buffer

        def step(self, state, velocity_valid, bank, now, defaults, scales, command):
            before = self.replans
            result = super().step(state, velocity_valid, bank, now, defaults, scales, command)
            if self.replans > before:
                self.plan_times.append(float(now))
            return result

    original_save = evaluation_bridge.EvaluationBridge.save_episode

    def save_measured(self, path, arrays, depth, info):
        receipt = original_save(self, path, arrays, depth, info)
        path = Path(path)
        adapter = self.adapters[int(path.stem.rsplit('_', 1)[-1])]
        dt = float(info['control_dt'])
        if (not np.isclose(dt, .02, rtol=0, atol=1e-6)
                or len(adapter.plan_times) != adapter.replans
                or adapter.replans != (adapter.student_steps+replan_frames-1)//replan_frames
                or adapter.student_steps + adapter.bootstrap_steps != len(arrays['time'])
                or not np.allclose(np.diff(adapter.plan_times), dt*replan_frames, rtol=0, atol=1e-5)):
            raise ValueError('The controller did not execute at its requested replanning cadence')
        start = adapter.bootstrap_steps
        joints = np.asarray(arrays['q_target'][start:, :15], dtype=float)
        jumps = np.abs(np.diff(joints, axis=0)).mean(axis=1)
        values = dict(dt=dt, plan_us=np.rint(np.asarray(adapter.latencies)*1e6).astype(int).tolist(),
                      callback_us=np.rint(np.asarray(adapter.callback_latencies[start:])*1e6).astype(int).tolist(),
                      target_jump_rad=float(jumps.mean()) if len(jumps) else None)
        if adapter.info.get('upper_reference_default') and 'flat_command_tracking' in info:
            metrics_path = path.with_suffix('.metrics.json')
            metrics = load(metrics_path)
            planar = np.linalg.norm(arrays['post_root_pos'][:, :2]-arrays['root_pos'][:, :2], axis=1)/dt
            yaw_delta = self._heading(arrays['post_root_rot'])-self._heading(arrays['root_rot'])
            yaw_rate = np.abs((yaw_delta+np.pi)%(2*np.pi)-np.pi)/dt
            for segment in metrics['flat_command_tracking']:
                first, end = segment['start_step'], segment['end_step']
                if not any(segment['target']) and end-first == 200:
                    steady = slice(first+100, end)
                    segment['mean_planar_speed_mps'] = float(planar[steady].mean())
                    segment['mean_abs_yaw_rate_rad_s'] = float(yaw_rate[steady].mean())
            save(metrics_path, metrics)
        save(path.with_suffix('.cadence.json'), values)
        return receipt

    evaluation_bridge.StudentAdapter = MeasuredAdapter
    evaluation_bridge.EvaluationBridge.save_episode = save_measured
    replay.CHECKPOINT = training_run / 'student_final.pt'
    replay.DATA = training_run / 'training_manifest.json'
    replay.child(dict(plan['cases'][index], contact=False), destination)


def read_case(case, target, baseline, rolling, index, checkpoint_sha, previous_rolling, replan_frames,
              fresh_probe, reference_controller=False):
    output = target / case['case']
    summary = load(output / 'recording_summary.json')
    metrics = sorted(output.glob('episode_*.metrics.json'))
    if case['mode'] == 'flat':
        sources = sorted((TRAIN/'evaluation'/f'{index:03d}').glob(
            f'attempt*/{case["case"]}/recording_summary.json'))
        if not sources:
            raise ValueError('The flat baseline command schedules are missing')
        source = load(sources[0])
        old_flat = {r['episode_id']: r for r in source['files']}
        new_flat = {r['episode_id']: r for r in summary['files']}
    rows, timings = [], []
    for path in metrics:
        observed = load(path)
        old = baseline[observed['episode_id']]
        if (observed['checkpoint_sha256'] != checkpoint_sha
                or any(observed[key] != old[key] for key in MATCH_FIELDS)):
            raise ValueError('Unmatched rollout: ' + observed['episode_id'])
        d = observed['controller']
        timing = load(path.with_name(path.name.replace('.metrics.json', '.cadence.json')))
        expected_mode = 'predactor_intermediate' if rolling else 'fresh'
        if (observed['teacher_action_steps'] != 0 or d['rolling_mode'] != expected_mode
                or d.get('fresh_probe') != fresh_probe
                or d['guidance_scale'] != 0.0 or d['ddim_steps'] != 2 or d['replan_frames'] != replan_frames
                or d['replans'] != (d['student_steps']+replan_frames-1)//replan_frames
                or d['replans'] != len(timing['plan_us']) or d['student_steps'] != len(timing['callback_us'])
                or d['student_steps'] + d['bootstrap_steps'] != observed['frames']):
            raise ValueError('Unverified controller: ' + observed['episode_id'])
        if reference_controller and (d.get('upper_reference_default') != 'recorded_flat_joint_pose'
                                     or d.get('plan_overlap_steps') != 3 or d.get('new_plan_weight') != .25):
            raise ValueError('Unverified reference controller: ' + observed['episode_id'])
        reuse = d.get('action_cache_reuses', 0)
        reseeds = d.get('state_reseeds', 0)
        state_reuse = d.get('state_cache_reuses', 0)
        if rolling and (reuse != d['replans'] - 1 or reseeds + state_reuse != reuse):
            raise ValueError('Unverified diffusion cache: ' + observed['episode_id'])
        if case['mode'] == 'flat':
            old_command = old_flat[observed['episode_id']]
            new_command = new_flat[observed['episode_id']]
            if new_command['flat_schedule_sha256'] != old_command['flat_schedule_sha256']:
                raise ValueError('The flat baseline and rollout command schedules differ')
            tracking = observed['flat_command_tracking']
            task = len(tracking) == 5 and all(segment['tracked'] for segment in tracking)
        else:
            task = observed['reached_goal']
        success = observed['survived_20s'] and task and observed['joint_limit_pass']
        if bool(observed['success']) != bool(success):
            raise ValueError('Native success predicate changed')
        row = dict(old)
        for key in ('success', 'distance_m', 'frames', 'survived_20s', 'termination_reason',
                    'reached_goal', 'joint_limit_pass', 'actual_joint_limit_excess_deg'):
            row['baseline_' + key] = old[key]
            row[key] = observed[key]
        row.update(student_replans=d['replans'], baseline_student_replans=old['student_replans'],
                   checkpoint_sha256=checkpoint_sha, baseline_checkpoint_sha256=old['checkpoint_sha256'],
                   student_steps=d['student_steps'], action_cache_reuses=reuse,
                   state_reseeds=reseeds, state_cache_reuses=state_reuse,
                   lower_body_target_jump_rad=timing['target_jump_rad'])
        if case['mode'] == 'matched':
            for key in ('goal_distance_m', 'lateral_offset_max_abs_m', 'vx_rmse'):
                if key in observed:
                    row[key] = observed[key]
        if case['mode'] == 'flat':
            row.update(flat_schedule_sha256=new_command['flat_schedule_sha256'],
                       flat_command_tracking=tracking,
                       baseline_flat_command_tracking=old_command['flat_command_tracking'])
        if previous_rolling:
            prior = previous_rolling[observed['episode_id']]
            if any(prior[key] != observed[key] for key in MATCH_FIELDS):
                raise ValueError('Old rolling rollout does not match: ' + observed['episode_id'])
            if case['mode'] == 'flat' and prior['flat_schedule_sha256'] != row['flat_schedule_sha256']:
                raise ValueError('Old rolling flat command sequence differs')
            row['previous_rolling'] = {key:prior[key] for key in
                                       ('success','distance_m','frames','survived_20s','termination_reason')}
        rows.append(row)
        timings.append(timing)
    if len(rows) != summary['episodes'] or len(rows) != len(case['rows']) or {
            r['episode_id'] for r in rows} != {r['episode_id'] for r in case['rows']}:
        raise ValueError('Missing or duplicate native episodes')
    return rows, timings


def summarize(rows):
    groups = defaultdict(list)
    for row in rows:
        terrain, cohort, level = row['terrain'], row['cohort'], row['terrain_level']
        for key in ((terrain, 'all', 'all'), (terrain, 'all', level),
                    (terrain, cohort, 'all'), (terrain, cohort, level)):
            groups[key].append(row)
    result = [dict(terrain=terrain, cohort=cohort, level=level, n=len(group),
                 baseline_pass=sum(r['baseline_success'] for r in group),
                 candidate_pass=sum(r['success'] for r in group),
                 baseline_survived=sum(r['baseline_survived_20s'] for r in group),
                 candidate_survived=sum(r['survived_20s'] for r in group),
                 fail_to_pass=sum(r['success'] and not r['baseline_success'] for r in group),
                 pass_to_fail=sum(r['baseline_success'] and not r['success'] for r in group),
                 baseline_median_distance_m=median(r['baseline_distance_m'] for r in group),
                 candidate_median_distance_m=median(r['distance_m'] for r in group))
            for (terrain, cohort, level), group in sorted(groups.items(), key=lambda pair: str(pair[0]))]
    for entry in result:
        group = groups[(entry['terrain'], entry['cohort'], entry['level'])]
        if 'previous_rolling' in group[0]:
            old = [r['previous_rolling'] for r in group]
            entry.update(previous_rolling_pass=sum(r['success'] for r in old),
                         previous_rolling_survived=sum(r['survived_20s'] for r in old),
                         previous_rolling_median_distance_m=median(r['distance_m'] for r in old))
    return result


def latency(traces):
    traces = list(traces)
    values = sorted(v for trace in traces for v in trace)
    return dict(n=len(values), median_ms=median(values)/1000,
                p95_ms=values[(95*len(values)+99)//100-1]/1000,
                p99_ms=values[(99*len(values)+99)//100-1]/1000,
                max_ms=values[-1]/1000, over_20_ms=sum(v > 20000 for v in values),
                first_tick_over_20_ms=sum(trace[0] > 20000 for trace in traces if trace),
                later_tick_over_20_ms=sum(v > 20000 for trace in traces for v in trace[1:]))


def select_cases(plan, other_terrains):
    cases = plan['cases']
    if other_terrains:
        selected = [i for i, case in enumerate(cases)
                    if case['mode'] == 'flat'
                    or (case['mode'] == 'matched' and case['cohort'] in ('seen', 'unseen')
                        and case['rows'][0]['terrain'] in ('stairs_up', 'stairs_down', 'slopes'))]
        selected.sort(key=lambda i: (cases[i]['mode'] != 'flat', i))
        return selected, 140
    return [i for i, case in enumerate(cases)
            if case['mode'] == 'matched' and case['cohort'] in ('seen', 'unseen')
            and {r['terrain'] for r in case['rows']} == {'stepping_stones_columns'}
            and {r['terrain_level'] for r in case['rows']} == {4, 6}], 40


def run(plan, limit, rolling, other_terrains, training_run, flat_four_frame, fresh_probe, flat_only,
        matched_terrain_only=False, stairs_only=False, stones_only=False):
    path = TRAIN / 'evaluation_result.json'
    baseline_doc = load(path)
    if sha(TRAIN / 'student_final.pt') != CHECKPOINT_SHA or baseline_doc['checkpoint_sha256'] != CHECKPOINT_SHA:
        raise ValueError('Checkpoint does not match the previous evaluation')
    baseline = {r['episode_id']: r for r in baseline_doc['episodes']}
    chosen, expected = select_cases(plan, other_terrains)
    noise_module = DEST / 'g1_noise.py'
    if not noise_module.is_file():
        noise_module = DEST.parent / 'g1_train/g1_noise.py'
    if (rolling or training_run != TRAIN) and not noise_module.is_file():
        raise FileNotFoundError('The shared G1 rolling-noise module is missing')
    checkpoint_sha = CHECKPOINT_SHA
    previous_rolling = {}
    reference_controller = False
    if training_run != TRAIN:
        flat_and_obstacles, rest_count = select_cases(plan, True)
        stones, stone_count = select_cases(plan, False)
        chosen = sorted(flat_and_obstacles + stones,
                        key=lambda i: (plan['cases'][i]['mode'] != 'flat', i))
        expected = rest_count + stone_count
        manifest = training_run/'training_manifest.json'
        protocol = load(manifest)
        receipt = load(training_run/'completed.json')
        checkpoint_sha = receipt['checkpoint_sha256']
        step = receipt['optimizer_steps']
        eligible = step == protocol['steps']
        dev_result = training_run/'development_result.json'
        if (not eligible and protocol.get('controller') == 'fresh_ddim2_overlap_50hz'
                and 0 < step < protocol['steps'] and dev_result.is_file()):
            dev = load(dev_result)
            eligible = (dev['steps'] == step and dev['checkpoint_sha256'] == checkpoint_sha
                        and len(dev['episodes']) == 20
                        and dev['upper_reference_sha256'] == sha(POLICY_RUNTIME/'reference_pose.json'))
        if (not receipt['training_complete'] or sha(manifest) != receipt['manifest_sha256']
                or not eligible
                or sha(training_run/'student_final.pt') != checkpoint_sha
                or protocol['normalizer_sha256'] != plan['normalizer_sha256']
                or protocol['training_noise_sha256'] != sha(noise_module)):
            raise ValueError('The trained student or its training protocol failed verification')
        if ('training_policy_sha256' in protocol
                and protocol['training_policy_sha256'] != sha(POLICY_RUNTIME/'src/policy.py')):
            raise ValueError('The native inference policy differs from the training source')
        reference_controller = protocol.get('controller') == 'fresh_ddim2_overlap_50hz'
        if reference_controller and (rolling or flat_four_frame or fresh_probe):
            raise ValueError('Use the fresh 50 Hz reference controller without sampler overrides')
        if ('deployment_reference_sha256' in protocol
                and protocol['deployment_reference_sha256'] != sha(POLICY_RUNTIME/'reference_pose.json')):
            raise ValueError('The deployment reference differs from the training protocol')
        rolling_references = {}
        for archive_name in ('result.json', 'other_terrains_result.json'):
            archive_path = DEST / archive_name
            archive = load(archive_path)
            if (not archive['complete'] or archive['mode'] != 'predactor_intermediate'
                    or archive['checkpoint_sha256'] != CHECKPOINT_SHA
                    or archive['matched_plan_sha256'] != sha(PLAN)):
                raise ValueError('Unverified old rolling benchmark: ' + archive_name)
            rolling_references[archive_name] = sha(archive_path)
            previous_rolling.update({r['episode_id']:r for r in archive['episodes']})
        if len(previous_rolling) != expected:
            raise ValueError('The old rolling benchmark does not cover the new cases')
    replan_frames = 4 if flat_four_frame else 1
    flat_fresh = training_run != TRAIN and not rolling and not (matched_terrain_only or stairs_only or stones_only)
    if matched_terrain_only:
        terrain_order = ('stairs_up', 'stairs_down', 'slopes', 'stepping_stones_columns')
        chosen = sorted((i for i in chosen if plan['cases'][i]['mode'] == 'matched'),
                        key=lambda i: (terrain_order.index(plan['cases'][i]['rows'][0]['terrain']), i))
        expected = 160
    elif stairs_only:
        chosen = [i for i in chosen if plan['cases'][i]['mode']=='matched'
                  and plan['cases'][i]['rows'][0]['terrain'] in ('stairs_up','stairs_down')]
        expected = 80
    elif stones_only:
        chosen = [i for i in chosen if plan['cases'][i]['mode']=='matched'
                  and plan['cases'][i]['rows'][0]['terrain']=='stepping_stones_columns']
        expected = 40
    elif flat_fresh or flat_only:
        chosen = [i for i in chosen if plan['cases'][i]['mode'] == 'flat']
        expected = 20
    if sum(len(plan['cases'][i]['rows']) for i in chosen) != expected:
        raise ValueError(f'Expected {expected} paired terrain episodes')
    stage_adapter()
    rows, timings = [], []
    prefix = '' if rolling else 'fresh_'
    if matched_terrain_only:
        prefix = 'matched_terrain_50hz_'
    elif stairs_only:
        prefix = 'matched_stairs_50hz_'
    elif stones_only:
        prefix = 'matched_stones_50hz_'
    elif flat_four_frame:
        prefix = 'flat_12_5hz_'
    elif flat_only and rolling:
        prefix = 'flat_50hz_rolling_'
    elif flat_fresh:
        prefix = 'flat_50hz_fresh_'
    elif other_terrains:
        prefix += 'other_terrains_'
    if fresh_probe:
        prefix += fresh_probe + '_'
    output_dir = DEST if training_run == TRAIN else training_run
    for i in chosen[:limit]:
        case = plan['cases'][i]
        target = output_dir / (prefix + 'native') / f'{i:03d}'
        try:
            new_rows, new_timings = read_case(
                case, target, baseline, rolling, i, checkpoint_sha, previous_rolling, replan_frames, fresh_probe,
                reference_controller)
        except (OSError, KeyError, ValueError):
            if shutil.disk_usage(DEST).free < 7.75 * 2**30:
                raise RuntimeError('The evaluation disk reserve was reached')
            target.mkdir(parents=True, exist_ok=True)
            python_path = os.pathsep.join((str(POLICY_RUNTIME/'src'), str(noise_module.parent)))
            env = dict(os.environ, B4_EVAL_WORK=str(RUNTIME), B4_EVAL_REPO=str(POLICY_RUNTIME),
                       PYTHONPATH=python_path)
            command = ['bash', str(RUNTIME/'bin/b4_root_view_python.sh'), str(Path(__file__).resolve()),
                       '--case', str(i), '--destination', str(target), '--training-run', str(training_run)]
            if flat_four_frame:
                command.append('--flat-four-frame')
            elif not rolling:
                command.append('--fresh-control')
            if fresh_probe:
                command.extend(('--fresh-probe', fresh_probe))
            with (target/'run.log').open('w') as log:
                process = subprocess.run(command, stdout=log, stderr=subprocess.STDOUT, env=env, timeout=420)
            if process.returncode not in (0, -11, 139):
                raise RuntimeError(f'Native case {i} exited {process.returncode}: {target}/run.log')
            new_rows, new_timings = read_case(
                case, target, baseline, rolling, i, checkpoint_sha, previous_rolling, replan_frames, fresh_probe,
                reference_controller)
        rows.extend(new_rows)
        timings.extend(new_timings)
        print(json.dumps(dict(case=i, validated=len(rows), expected=expected, groups=summarize(rows))), flush=True)
    result = dict(mode='predactor_intermediate' if rolling else 'fresh',
                  checkpoint_sha256=checkpoint_sha, baseline_eval_sha256=sha(path),
                  matched_plan_sha256=sha(PLAN), predactor_upstream_revision=PRED_ACTOR_REVISION,
                  sampler_sha256=sha(DEST/'rolling_student.py' if rolling else POLICY_RUNTIME/'src/policy.py'),
                  normalizer_sha256=plan['normalizer_sha256'],
                  baseline_replan_hz=12.5, candidate_replan_hz=50/replan_frames,
                  execution_hz=50, guidance_scale=0.0,
                  ddim_calls_per_plan=2, complete=len(rows)==expected, groups=summarize(rows), episodes=rows,
                  planning_wall_ms=latency(t['plan_us'] for t in timings),
                  student_callback_wall_ms=latency(t['callback_us'] for t in timings))
    if rolling:
        result['noise_schedule_sha256'] = sha(noise_module)
    if reference_controller:
        result['reference_control_sha256'] = sha(POLICY_RUNTIME/'src/reference_control.py')
        result['upper_reference'] = load(POLICY_RUNTIME/'reference_pose.json')
        result['upper_reference_sha256'] = sha(POLICY_RUNTIME/'reference_pose.json')
    if fresh_probe:
        result['fresh_probe'] = fresh_probe
        result['probe_evaluator_sha256'] = sha(Path(__file__))
        if fresh_probe == 'endpoints':
            result['probe_sampler_sha256'] = sha(DEST/'fresh_probe.py')
        if fresh_probe == 'overlap':
            result['overlap_new_plan_weight'] = .25
    if previous_rolling:
        result.update(previous_rolling_eval_sha256=rolling_references, training=receipt, protocol=protocol)
    save(output_dir / (prefix + ('result.json' if result['complete'] else 'smoke_result.json')), result)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--case', type=int)
    parser.add_argument('--destination', type=Path)
    parser.add_argument('--limit', type=int)
    parser.add_argument('--training-run', type=Path, default=TRAIN,
                        help='Evaluate a new completed run over all paired terrains')
    parser.add_argument('--fresh-control', action='store_true')
    parser.add_argument('--flat-only', action='store_true',
                        help='Use only the frozen flat-ground evaluation cases')
    parser.add_argument('--matched-terrain-only', action='store_true',
                        help='Test a new 50 Hz checkpoint on the four seen and unseen matched terrain cohorts')
    parser.add_argument('--stairs-only', action='store_true', help='Test only the 80 frozen matched stair episodes')
    parser.add_argument('--stones-only', action='store_true')
    parser.add_argument('--fresh-probe', choices=('fixed_noise', 'endpoints', 'overlap'))
    parser.add_argument('--flat-four-frame', action='store_true',
                        help='Evaluate the new checkpoint on flat ground with the original 12.5 Hz controller')
    parser.add_argument('--other-terrains', action='store_true',
                        help='Test all flat cases and the matched stair and slope cases')
    args = parser.parse_args()
    training_run = args.training_run.resolve()
    if training_run != TRAIN and args.other_terrains:
        parser.error('--training-run already selects the benchmark terrains')
    if args.fresh_control and args.flat_four_frame:
        parser.error('Choose one fresh replanning cadence')
    if args.fresh_probe and (not args.fresh_control or training_run == TRAIN):
        parser.error('--fresh-probe requires a new --training-run and --fresh-control')
    if args.flat_four_frame and training_run == TRAIN:
        parser.error('--flat-four-frame requires a new --training-run')
    if args.flat_only and training_run == TRAIN:
        parser.error('--flat-only requires a new --training-run')
    if args.stones_only and (training_run == TRAIN or not args.fresh_control or args.flat_only
                            or args.stairs_only or args.matched_terrain_only or args.fresh_probe):
        parser.error('--stones-only requires the standard fresh 50 Hz checkpoint')
    if ((args.matched_terrain_only or args.stairs_only) and (training_run == TRAIN or not args.fresh_control
            or args.flat_only or args.flat_four_frame or args.fresh_probe or (args.matched_terrain_only and args.stairs_only))):
        parser.error('Select one matched evaluation with a new --training-run and standard --fresh-control')
    rolling = not (args.fresh_control or args.flat_four_frame)
    plan = load(PLAN)
    if args.case is not None:
        child(args.case, args.destination, plan, rolling, training_run, 4 if args.flat_four_frame else 1, args.fresh_probe)
    else:
        with (DEST/'eval.lock').open('a') as lock:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            run(plan, args.limit, rolling, args.other_terrains, training_run,
                args.flat_four_frame, args.fresh_probe, args.flat_only, args.matched_terrain_only, args.stairs_only, args.stones_only)
