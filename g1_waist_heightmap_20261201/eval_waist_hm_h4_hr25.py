"""Closed-loop evaluation for waist_hm_h4_hr25 (Suite A, B-20ms, F, and Suite R) + h4 Suite R baseline."""
import isaacgym  # Must precede torch, including transitive imports.
import argparse
from collections import defaultdict
import inspect
import json
import os
from pathlib import Path
import statistics
import subprocess
import sys
import tempfile
import time

import numpy as np

import eval_waist_hm as hm
from heightmap_hr25_cmdcfg import TwoPassHeightmapHR25CmdCFG, load_heightmap_hr25_cmdcfg_policy
from local_heightmap_hr import LocalHeightmapTrackerHR

HERE, paper, waist, foothold = hm.HERE, hm.paper, hm.waist, hm.suite_f
H4_PIN = 'e821ebfadc19dba3272c8bf5b4ad1d2481bc10bc8d39e698985b682e64de6a64'
GUIDED = ('cfg_step2_s1.2', 'cfg_step2_s1.3')
VARIANTS = ('off',) + GUIDED
PHASE1 = HERE / 'waist_hm_h4_hr25_phase1_eval.json'

SUITE_R_BATCHES = (
    dict(seed=501, batch=0, levels=(4, 5, 6), vx=0.40, delay_substeps=4, delay_ms=20),
    dict(seed=502, batch=1, levels=(5, 6, 7), vx=0.50, delay_substeps=4, delay_ms=20),
    dict(seed=503, batch=2, levels=(4, 5, 6), vx=0.40, delay_substeps=6, delay_ms=30),
    dict(seed=504, batch=3, levels=(5, 6, 7), vx=0.50, delay_substeps=6, delay_ms=30),
)


def disk(report=False):
    if report:
        subprocess.run(['df', '-h', '/var/tmp'], check=True)
    fs = os.statvfs('/var/tmp')
    free = fs.f_bavail * fs.f_frsize / 2**30
    if free < 6.5:
        raise RuntimeError('/var/tmp disk reserve reached: {:.4f} GiB'.format(free))
    return free


def read(path):
    return json.loads(path.read_text())


def hr25_checkpoint():
    root = HERE / 'waist_hm_h4_hr25_weights'
    target, manifest = root / 'student_final.pt', root / 'training_manifest.json'
    marker = read(root / 'completed.json')
    meta = read(manifest)
    assert marker['optimizer_steps'] == meta['steps'] == 5000 and meta['recipe'] == 'waist_hm_h4_hr25'
    pin = marker['checkpoint_sha256']
    assert hm.file_sha256(target) == pin
    assert hm.file_sha256(manifest) == marker['manifest_sha256']
    assert meta['gate4b']['passed']
    assert meta['model_config'].get('history_window') == 4
    assert tuple(meta['model_config'].get('heightmap_shape', ())) == (4, 64, 32)
    return target, manifest, marker, pin


def h4_checkpoint():
    root = HERE / 'waist_hm_h4_weights'
    target, manifest = root / 'student_final.pt', root / 'training_manifest.json'
    assert hm.file_sha256(target) == H4_PIN
    return target, manifest, H4_PIN


class OnlineHeightmapsHR:
    def __init__(self, count):
        self.trackers = [LocalHeightmapTrackerHR(dt=0.02) for _ in range(count)]
        self.stamps = [-1] * count
        self.maps = [None] * count
        self.cpu_ms = []
        self.capture_updates = [0] * count

    def update(self, eid, record, stamp, root_rot, joint_pos, sole_pos_b, sole_vel_b):
        if stamp < 0:
            stamp = self.stamps[eid]
        assert stamp >= self.stamps[eid]
        is_new = stamp != self.stamps[eid]
        inputs = {}
        start = time.thread_time_ns()
        if is_new:
            inputs = dict(depth_m=record['depth'][stamp].astype(np.float32) * 0.001,
                          valid=record['depth_valid'][stamp], K=record['depth_intrinsics'][stamp])
            self.capture_updates[eid] += 1
        self.maps[eid] = self.trackers[eid].update(
            sole_pos_b, sole_vel_b, root_rot, joint_pos, depth_is_new=is_new,
            depth_stamp=stamp, **inputs)
        self.cpu_ms.append((time.thread_time_ns() - start) / 1e6)
        self.stamps[eid] = stamp


def suite_r_config(cfg, replace):
    terrain = replace(
        cfg.terrain.terrain_term,
        stairs_offset=-0.15,
        stairs_ratio=0.0,
        fixed_step_height=0.0,
        step_width_range=[0.27, 0.27],
        random_step_height_range=[0.0, 0.0],
    )
    return replace(cfg, terrain=replace(cfg.terrain, terrain_term=terrain))


def one_step_per_stair_metrics(terrain, geometry, arrays, usable, riser=0.15):
    sole = arrays['sole_world'][:usable]
    force = arrays['foot_net_contact_force'][:usable]
    if usable < 25:
        return dict(one_step_per_stair_ratio=None, one_step_transitions=0, total_climb_transitions=0)
    z_spawn = float(foothold.height(terrain, [(geometry['x_spawn_m'], geometry['y_spawn_m'])])[0])
    ground = foothold.height(terrain, sole[..., :2])
    contact = np.linalg.norm(force, axis=-1) > 10.0
    riser_x = geometry['x_first_riser_m']
    landings = []
    for f in range(2):
        c = contact[:, f]
        padded = np.concatenate(([False], c, [False]))
        starts = np.flatnonzero(~padded[:-1] & padded[1:])
        ends = np.flatnonzero(padded[:-1] & ~padded[1:])
        for s, e in zip(starts, ends):
            if e - s < 3 or s < foothold.STAND_TICKS:
                continue
            sx = float(np.median(sole[s:e, f, 0]))
            if sx >= riser_x - 0.04:
                gz = float(np.median(ground[s:e, f]))
                step_idx = int(round((gz - z_spawn) / riser))
                if step_idx >= 1:
                    landings.append((int(s), f, step_idx))
    landings.sort(key=lambda item: item[0])
    if len(landings) < 2:
        return dict(one_step_per_stair_ratio=None, one_step_transitions=0, total_climb_transitions=0)
    max_idx = max(item[2] for item in landings)
    climb = []
    for item in landings:
        climb.append(item)
        if item[2] == max_idx:
            break
    if len(climb) < 2:
        return dict(one_step_per_stair_ratio=None, one_step_transitions=0, total_climb_transitions=0)
    deltas = [climb[i + 1][2] - climb[i][2] for i in range(len(climb) - 1)]
    one_step = sum(1 for d in deltas if d == 1)
    return dict(
        one_step_per_stair_ratio=one_step / len(deltas),
        one_step_transitions=one_step,
        total_climb_transitions=len(deltas),
    )


def make_suite_r_metrics():
    scan_source = inspect.getsource(foothold.FootholdMetrics)
    scan_source = hm.patch(scan_source, 'riser - 2.2', 'riser - 2.0')
    scan_source = hm.patch(scan_source, '2.0 <= riser - spawn_x <= 2.4',
                           'abs(riser - spawn_x - 2.0) < 0.001')
    scope = dict(np=np, height=foothold.height)
    exec(compile(scan_source, 'eval_foothold_suite.py', 'exec'), scope)
    BaseMetrics = scope['FootholdMetrics']

    class SuiteRMetrics(BaseMetrics):
        def episode(self, eid, row, arrays, usable):
            super().episode(eid, row, arrays, usable)
            row.update(one_step_per_stair_metrics(self.terrain, self.geometry[eid], arrays, usable))

    return SuiteRMetrics()


def worker(args):
    import cmdcfg_policy

    disk()
    if args.model == 'hr25':
        target, manifest, _, pin = hr25_checkpoint()
        online = OnlineHeightmapsHR(args.num_envs)
        cmdcfg_policy.TwoPassCmdCFG = TwoPassHeightmapHR25CmdCFG
        cmdcfg_policy.load_cmdcfg_policy = load_heightmap_hr25_cmdcfg_policy
        model_label = 'waist_hm_h4_hr25'
    else:
        target, manifest, pin = h4_checkpoint()
        online = hm.OnlineHeightmaps(args.num_envs)
        cmdcfg_policy.TwoPassCmdCFG = hm.TwoPassHeightmapCmdCFG
        cmdcfg_policy.load_cmdcfg_policy = hm.load_heightmap_cmdcfg_policy
        model_label = 'waist_hm_h4'

    flat = args.suite == 'A'
    far = args.suite == 'F'
    suite_r = args.suite == 'R'
    noisy = args.suite.endswith('-d455')
    if suite_r:
        delay = args.delay_substeps
        levels = tuple(int(x) for x in args.levels.split(','))
        vx = args.vx
    else:
        delay = 3 if args.suite == 'B-15ms' else 4
        levels = waist.LEVELS
        vx = 0.50 if far else 0.45
    profiles = paper.PROFILE_BATCHES[args.batch] if flat else ()

    runner_src = hm.patch(inspect.getsource(hm.patched_runner),
                          "local['waist_batch_runner'](False)",
                          "local['waist_batch_runner'](NOISY)")
    if suite_r:
        runner_src = hm.patch(runner_src, "far = suite == 'F'", "far = suite in ('F', 'R')")
    scope = dict(vars(hm), NOISY=noisy)
    exec(compile(runner_src, __file__, 'exec'), scope)
    runner, scope = scope['patched_runner'](args.suite, online)
    scope.update(COMMAND=waist.HERE / 'forward_stand_command.json',
                 PINS={'v8': pin}, model_files=lambda name: (target, manifest),
                 DISK_GUARD=disk, disk_check=disk)

    if far:
        metrics = foothold.FootholdMetrics()
        metrics.reference = np.asarray(read(paper.POSE)['pose_rad'], dtype=np.float32)
        scope.update(METRICS=metrics, STAND_TICKS=foothold.STAND_TICKS,
                     UPHILL_CONFIG=foothold.uphill_config)
    elif suite_r:
        metrics = make_suite_r_metrics()
        metrics.reference = np.asarray(read(paper.POSE)['pose_rad'], dtype=np.float32)
        scope.update(METRICS=metrics, STAND_TICKS=foothold.STAND_TICKS,
                     UPHILL_CONFIG=suite_r_config)

    setup = argparse.Namespace(
        mode='flat' if flat else 'stairs',
        seed=args.seed,
        delay_substeps=delay,
        depth='d455' if noisy else 'clean',
        seconds=14.0 if (far or suite_r) else 10.0,
        profiles=profiles,
        levels=levels,
        vx=vx,
    )
    result = runner(setup, paper.Config('v8', *waist.VARIANTS[args.variant]),
                    args.output.parent / 'simulation')
    expected_ms = {3: 16, 4: 20, 6: 30}[delay]
    assert (result['physics_hz'], result['policy_hz'], result['delay_applied_ms']) == (500, 50, expected_ms)
    assert len(result['episodes']) == args.num_envs and all(online.capture_updates)
    result.update(checkpoint_sha256=pin, tracker_cpu_ms=online.cpu_ms,
                  tracker_capture_updates=online.capture_updates)
    result['options']['model'] = model_label
    for row in result['episodes'].values():
        row.pop('plan_ms', None)
        if not flat:
            row['stair_criterion'] = row['survival_s'] >= setup.seconds and row['dz_m'] >= 0.80
        if suite_r:
            row['suite_r_vx'] = vx
            row['suite_r_delay_ms'] = expected_ms
    paper.save_json(args.output, result)


def aggregate(rows, suite):
    flat = suite == 'A'
    if suite in ('F', 'R'):
        assert len(rows) == 12
        source = hm.patch(inspect.getsource(foothold.aggregate),
                          '    assert len(rows) == 12\n', '')
        scope = dict(vars(foothold))
        exec(compile(source, __file__, 'exec'), scope)
        summarize = scope['aggregate']
    else:
        def summarize(group):
            result = dict(paper.screen_rank(group), **paper.overall(group))
            passes = sum(row['survival_rate' if flat else 'stair_criterion'] for row in group)
            result.update(episodes=len(group), passes=passes, pass_rate=passes / len(group),
                          mean_dz_m=paper.mean([r['dz_m'] for r in group]),
                          mean_dx_m=paper.mean([r['dx_m'] for r in group]),
                          vx_actual_mean=paper.mean([r['vx_actual_mean'] for r in group]))
            return result

    groups = defaultdict(list)
    for row in rows:
        groups[row['profile'] if flat else str(row['level'])].append(row)
    result = summarize(rows)
    result.update(max_knee_mean_rad=paper.mean([r['max_knee_rad'] for r in rows]))
    if suite == 'R':
        ratios = [r['one_step_per_stair_ratio'] for r in rows if r.get('one_step_per_stair_ratio') is not None]
        one_t = sum(r.get('one_step_transitions', 0) for r in rows)
        tot_t = sum(r.get('total_climb_transitions', 0) for r in rows)
        result.update(
            one_step_per_stair_mean_ratio=statistics.mean(ratios) if ratios else None,
            one_step_per_stair_ratio=(one_t / tot_t) if tot_t else None,
            one_step_transitions=one_t,
            total_climb_transitions=tot_t,
        )
        by_cond = {}
        for cond_name, pred in (
            ('vx_0.40', lambda r: abs(r['suite_r_vx'] - 0.40) < 1e-6),
            ('vx_0.50', lambda r: abs(r['suite_r_vx'] - 0.50) < 1e-6),
            ('delay_20ms', lambda r: r['suite_r_delay_ms'] == 20),
            ('delay_30ms', lambda r: r['suite_r_delay_ms'] == 30),
        ):
            sub = [r for r in rows if pred(r)]
            sub_one = sum(r.get('one_step_transitions', 0) for r in sub)
            sub_tot = sum(r.get('total_climb_transitions', 0) for r in sub)
            by_cond[cond_name] = dict(
                episodes=len(sub),
                passes=sum(r['stair_criterion'] for r in sub),
                mean_dz_m=statistics.mean(r['dz_m'] for r in sub),
                tread_edge=summarize(sub)['stance_tread_edge_violation_rate'],
                scuffs=sum(r['swing_riser_scuff_count'] for r in sub),
                one_step_per_stair_ratio=(sub_one / sub_tot) if sub_tot else None,
            )
        result['by_condition'] = by_cond
    result['per_profile' if flat else 'per_level'] = {
        key: dict(summarize(group), max_knee_mean_rad=paper.mean([r['max_knee_rad'] for r in group]))
        for key, group in sorted(groups.items())}
    return result


def benchmark():
    _, _, marker, pin = hr25_checkpoint()
    baseline_f = read(foothold.SUMMARY)
    state = dict(
        checkpoint_sha256=pin,
        h4_baseline_sha256=H4_PIN,
        gate4b=marker['gate4b'],
        standing_command_probe_diagnostic=marker['standing_command_probe_diagnostic'],
        runs={},
        results={},
        h4_baseline_runs={},
        h4_baseline_results={},
        start_free_gib=disk(True),
        complete=False,
    )
    if PHASE1.exists():
        state = read(PHASE1)
        assert state['checkpoint_sha256'] == pin

    def evaluate(suite, variants, model_tag='hr25'):
        flat = suite == 'A'
        suite_r = suite == 'R'
        runs_dict = state['runs'] if model_tag == 'hr25' else state['h4_baseline_runs']
        res_dict = state['results'] if model_tag == 'hr25' else state['h4_baseline_results']
        for variant in variants:
            episodes, cpu = [], []
            if suite_r:
                batch_specs = SUITE_R_BATCHES
            elif flat:
                batch_specs = [dict(seed=s, batch=b, levels=waist.LEVELS, vx=0.45, delay_substeps=4)
                               for s in waist.SEEDS for b in range(2)]
            else:
                batch_specs = [dict(seed=s, batch=0, levels=waist.LEVELS, vx=0.50, delay_substeps=4)
                               for s in waist.SEEDS]
            for spec in batch_specs:
                key = '{}/{}/{}/{}'.format(suite, variant, spec['seed'], spec['batch'])
                if key not in runs_dict:
                    disk(True)
                    print('START', model_tag, key, flush=True)
                    with tempfile.TemporaryDirectory(prefix='hr25_eval_', dir=HERE) as directory:
                        output = Path(directory) / 'result.json'
                        cmd = [
                            sys.executable, '-u', __file__,
                            '--model', model_tag,
                            '--suite', suite,
                            '--variant', variant,
                            '--seed', str(spec['seed']),
                            '--batch', str(spec['batch']),
                            '--num-envs', str(3 if (flat or suite_r) else 4),
                            '--vx', str(spec['vx']),
                            '--delay-substeps', str(spec['delay_substeps']),
                            '--levels', ','.join(map(str, spec['levels'])),
                            '--output', str(output),
                        ]
                        subprocess.run(cmd, check=True, timeout=1200)
                        run = json.loads(output.read_text())
                    if suite == 'F':
                        matched = baseline_f['batches']['{}/{}'.format(hm.F_KEYS['cfg_step2_s1.2'], spec['seed'])]
                        for name, episode in run['episodes'].items():
                            assert episode['terrain_geometry_sha256'] == matched['episodes'][name]['terrain_geometry_sha256']
                            assert abs(episode['lead_in_m'] - 2.2) < 0.002
                    elif suite == 'R':
                        for episode in run['episodes'].values():
                            assert abs(episode['lead_in_m'] - 2.0) < 0.002
                    runs_dict[key] = run
                    state['free_gib'] = disk(True)
                    paper.save_json(PHASE1, state)
                    print('DONE', model_tag, key, flush=True)
                run = runs_dict[key]
                episodes.extend(run['episodes'].values())
                cpu.extend(run['tracker_cpu_ms'])
            assert len(episodes) == (18 if flat else 12)
            res_dict.setdefault(suite, {})[variant] = dict(
                aggregate(episodes, suite),
                tracker_cpu_ms=hm.timing(cpu),
            )
            paper.save_json(PHASE1, state)

    evaluate('A', VARIANTS, 'hr25')
    evaluate('B-20ms', GUIDED, 'hr25')
    evaluate('F', GUIDED, 'hr25')
    evaluate('R', GUIDED, 'hr25')
    evaluate('R', ('cfg_step2_s1.3',), 'h4_base')

    results = state['results']
    def rank(variant):
        r, f, b, a = (results[s][variant] for s in ('R', 'F', 'B-20ms', 'A'))
        false_lift = f['far_approach_false_lift_rate']
        return (-sum(row['passes'] for row in (r, f, b, a)),
                float('inf') if false_lift is None else false_lift,
                f['swing_riser_scuff_count'] + r['swing_riser_scuff_count'],
                a['mean_cost'])

    best = min(GUIDED, key=rank)
    state.update(
        s_best=best,
        tracker_cpu_ms=hm.timing([v for run in state['runs'].values() for v in run['tracker_cpu_ms']]),
        free_gib=disk(True),
        complete=True,
    )
    paper.save_json(PHASE1, state)
    print('EVAL_COMPLETE best=', best, flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--model', choices=('hr25', 'h4_base'), default='hr25')
    parser.add_argument('--suite', choices=('A', 'B-20ms', 'F', 'R'))
    parser.add_argument('--variant', choices=VARIANTS)
    parser.add_argument('--seed', type=int)
    parser.add_argument('--batch', type=int, default=0)
    parser.add_argument('--num-envs', type=int, choices=(3, 4), default=4)
    parser.add_argument('--vx', type=float, default=0.50)
    parser.add_argument('--delay-substeps', type=int, default=4)
    parser.add_argument('--levels', default='4,5,6,7')
    parser.add_argument('--output', type=Path)
    args = parser.parse_args()
    if args.suite:
        worker(args)
    else:
        benchmark()
