"""Evaluate the waist heightmap policy with causal onboard tracker inputs."""
import isaacgym  # before torch
import argparse
import inspect
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import time

import numpy as np
import torch

import eval_waist_v2_full as waist
import eval_foothold_suite as suite_f
from heightmap_cmdcfg import TwoPassHeightmapCmdCFG, load_heightmap_cmdcfg_policy
from local_heightmap import LocalHeightmapTracker
from fit_waist_hm_v1b import HERE, space, file_sha256

paper = waist.paper
VARIANTS = {'off': ('off', 1.), 'cfg_step2_s1.2': ('cfg_step2', 1.2)}
F_KEYS = {'off': 'waist_v2_off', 'cfg_step2_s1.2': 'waist_v2_step2_s1.2'}
patch = suite_f.replace_once


class OnlineHeightmaps:
    def __init__(self, count):
        self.trackers = [LocalHeightmapTracker(dt=.02) for _ in range(count)]
        self.stamps = [-1] * count
        self.maps = [None] * count
        self.cpu_ms = []
        self.capture_updates = [0] * count

    def update(self, eid, record, stamp, root_rot, joint_pos, sole_pos_b, sole_vel_b):
        # A quality-filtered capture can be temporarily unavailable. Keep the
        # last consumed stamp and still advance stance odometry.
        if stamp < 0:
            stamp = self.stamps[eid]
        assert stamp >= self.stamps[eid]
        is_new = stamp != self.stamps[eid]
        inputs = {}
        start = time.thread_time_ns()
        if is_new:
            inputs = dict(depth_m=record['depth'][stamp].astype(np.float32) * .001,
                          valid=record['depth_valid'][stamp], K=record['depth_intrinsics'][stamp])
            self.capture_updates[eid] += 1
        self.maps[eid] = self.trackers[eid].update(
            sole_pos_b, sole_vel_b, root_rot, joint_pos, depth_is_new=is_new,
            depth_stamp=stamp, **inputs)
        self.cpu_ms.append((time.thread_time_ns() - start) / 1e6)
        self.stamps[eid] = stamp


def patched_runner(suite, online):
    far = suite == 'F'
    def patch_paper(source):
        if far:
            source = suite_f.patch_batch(source)
        source = patch(source, '            self.noise = None',
                       '            self.eid = len(ONLINE_ADAPTERS)\n'
                       '            ONLINE_ADAPTERS.append(self)\n'
                       '            self.noise = None')
        source = patch(source, "            obs = dict(obs, depth=torch.where(obs['depth_valid'] > 0, obs['depth'], 1.))",
                       "            obs = {key: obs[key] for key in "
                       "('state', 'base_velocity_valid', 'command', 'upper_reference')}\n"
                       "            obs['heightmap'] = torch.as_tensor(ONLINE.maps[self.eid][None], device=self.device)")
        source = patch(source, '        def actions(self, tick, teacher, state, bank, when, defaults, scales, live):',
                       '        def actions(self, tick, teacher, state, bank, when, defaults, scales, live, imu, q, sole_pos, sole_vel):\n'
                       '            if tick % 50 == 0:\n'
                       '                DISK_GUARD()\n'
                       '            for eid in np.flatnonzero(live):\n'
                       '                stamp = int(bank.select(eid, when)[0][-1])\n'
                       '                ONLINE.update(eid, bank.data[eid], stamp, imu[eid], q[eid], sole_pos[eid], sole_vel[eid])')
        source = patch(source, 'state114,bank,when,defaults,scales,was_live)',
                       'state114,bank,when,defaults,scales,was_live,root[:,3:7],q,footpos,footvel)')
        # Remove the teacher perception scan read from the student-only recorder path.
        source = patch(source, '    previous_argv = sys.argv',
                       '''    source = patch(source,
        "height_scan=npcopy(obs['perception_obs']).reshape(n,16,10),",
        "height_scan=np.zeros((n,16,10), dtype=np.float32),")
    if args.mode != 'flat' and not FAR:
        source = patch(source, '    env.reset_all()',
            '    compute_observations = env._compute_observations\\n'
            '    def locked_observations():\\n'
            '        commands()\\n'
            '        return compute_observations()\\n'
            '    env._compute_observations = locked_observations\\n'
            '    env.reset_all()')
    previous_argv = sys.argv''')
        return source

    source = inspect.getsource(waist.waist_batch_runner)
    source = patch(source, '    scope = dict(vars(paper),',
                   '    source = PATCH_PAPER(source)\n    scope = dict(vars(paper),')
    local = dict(vars(waist), PATCH_PAPER=patch_paper)
    exec(compile(source, __file__, 'exec'), local)
    runner, scope = local['waist_batch_runner'](False)
    scope.update(ONLINE=online, ONLINE_ADAPTERS=[], FAR=far, DISK_GUARD=paper.disk_check)
    return runner, scope


def checkpoint(tag):
    weights = HERE / ("waist_hm_{}_weights".format(tag))
    manifest = weights / 'training_manifest.json'
    target = weights / 'student_final.pt'
    marker = json.loads((weights / 'completed.json').read_text())
    assert marker['optimizer_steps'] == 5000
    assert marker['checkpoint_sha256'] == file_sha256(target)
    assert marker['manifest_sha256'] == file_sha256(manifest)
    metadata = json.loads(manifest.read_text())
    assert metadata['gate4b']['passed']
    return target, manifest, marker['checkpoint_sha256'], metadata


def worker(args):
    import cmdcfg_policy
    target, manifest, pin, _ = checkpoint(args.tag)
    assert (paper.W_MOVE, paper.W_STOP, paper.RATE) == (.75, .25, .030)
    flat, far = args.suite == 'A', args.suite == 'F'
    profiles = paper.PROFILE_BATCHES[args.batch] if flat else ()
    assert len(profiles or waist.LEVELS) == args.num_envs <= 4
    online = OnlineHeightmaps(args.num_envs)
    runner, scope = patched_runner(args.suite, online)
    scope.update(COMMAND=waist.HERE / 'forward_stand_command.json',
                 PINS={'v8': pin}, model_files=lambda name: (target, manifest))
    cmdcfg_policy.TwoPassCmdCFG = TwoPassHeightmapCmdCFG
    cmdcfg_policy.load_cmdcfg_policy = load_heightmap_cmdcfg_policy
    if far:
        metrics = suite_f.FootholdMetrics()
        metrics.reference = np.asarray(json.loads(paper.POSE.read_text())['pose_rad'], dtype=np.float32)
        scope.update(METRICS=metrics, STAND_TICKS=suite_f.STAND_TICKS,
                     UPHILL_CONFIG=suite_f.uphill_config)
    setup = argparse.Namespace(mode='flat' if flat else 'stairs', seed=args.seed,
                               delay_substeps=4, depth='clean', seconds=14. if far else 10.,
                               profiles=profiles, levels=waist.LEVELS, vx=.50 if far else .45)
    result = runner(setup, paper.Config('v8', *VARIANTS[args.variant]), args.output.parent / 'simulation')
    assert (result['physics_hz'], result['policy_hz'], result['delay_applied_ms']) == (500, 50, 20)
    assert len(result['episodes']) == args.num_envs and all(online.capture_updates)
    result.update(checkpoint_sha256=pin, tracker_cpu_ms=online.cpu_ms,
                  tracker_capture_updates=online.capture_updates)
    result['options']['model'] = 'waist_hm_{}'.format(args.tag)
    for row in result['episodes'].values():
        row.pop('plan_ms', None)
        if not flat:
            row['stair_criterion'] = row['survival_s'] >= setup.seconds and row['dz_m'] >= .80
    paper.save_json(args.output, result)


@torch.inference_mode()
def offline_command_probe(target, manifest, dataset_class=None):
    """Reproduce the waist-v2 standing breakaway thresholds on the same fixture."""
    import h5py
    from fit_waist_hm_v1b import HeightmapDataset, NORM
    from checkpoint_io import load_policy
    from probe_standing_v8d import SEEDS, standing_actions, breakaway_vectors
    from fit_head_stairs_v8_cmdcfg import noise

    norms = json.loads(NORM.read_text())
    held_out = (dataset_class or HeightmapDataset)('val', norms)
    start = 0
    for row, anchors, end in zip(held_out.episodes, held_out.dataset.anchors, held_out.ends):
        if row['source_group'] == 'flat_clean' and Path(row['path']).name == 'episode_000.h5':
            with h5py.File(row['path'], 'r') as episode:
                commands = episode['command'][:, :3]
            onset = np.flatnonzero(np.any(commands != 0., axis=1))[0]
            tick = int(onset) - 20
            index, = np.flatnonzero(anchors == tick)
            sample = held_out[start + int(index)]['obs']
            reference_obs = held_out.reference[start + int(index)]['obs']
            assert np.all(commands[tick - 9:tick + 1] == 0.)
            break
        start = end
    else:
        raise ValueError('Missing held-out flat standing window')
    device = 'cuda'
    model, diffusion, _ = load_heightmap_cmdcfg_policy(target, NORM, device, manifest)
    obs = {key: value[None].cuda() for key, value in sample.items()}
    old_obs = {key: value[None].cuda() for key, value in reference_obs.items()}
    from waist_training_common import enforce_d455
    enforce_d455(old_obs)
    draws = [noise(1, device, torch.Generator(device=device).manual_seed(seed)) for seed in SEEDS]
    v6_path = paper.model_files('v6')[0]
    assert file_sha256(v6_path) == paper.PINS['v6']
    v6, v6_diffusion, _ = load_policy(v6_path, NORM, device, v6_path.parent / 'training_manifest.json')
    old = standing_actions(v6, v6_diffusion, (old_obs, row['path'], draws), norms['fields'])
    v6_delta = breakaway_vectors(old)[.35]
    fields = norms['fields']
    mean, std = [obs['command'].new_tensor(fields['command'][key][:3]) for key in ('mean', 'std')]
    act_mean, act_std = [obs['command'].new_tensor(fields['action'][key]) for key in ('mean', 'std')]
    off = TwoPassHeightmapCmdCFG(model, diffusion, 'off', 1.).cuda().eval()

    def command(speed):
        normalized = (mean.new_tensor([speed, 0., 0.]) - mean) / std
        return dict(obs, command=normalized.expand_as(obs['command']).contiguous())

    def decode(prediction):
        return (prediction[0, 0] * act_std + act_mean)[:12].cpu().numpy()

    conditioned = {speed: np.mean([decode(off.denoise(command(speed), a, s)[0])
                                  for a, s in draws], axis=0) for speed in (0., .35, .50)}

    def null(case, a, s):
        case = dict(case, command_valid=torch.zeros_like(case['base_velocity_valid'], dtype=torch.bool))
        features = model.encode_heightmap(case)
        high, middle = [level.expand_as(a[..., 0]) for level in (off.high, off.middle)]
        pa, ps, _ = model(case, a, s, high, high, hm_condition=features)
        return model(case, pa * off.clean_scale + a * off.noise_scale,
                     ps * off.clean_scale + s * off.noise_scale, middle, middle,
                     hm_condition=features)[:2]

    def max_diff(first, second):
        return max((x - y).abs().max().item() for x, y in zip(first, second))

    null_035 = np.mean([decode(null(command(.35), a, s)[0]) for a, s in draws], axis=0)
    null_error = max(max_diff(null(command(0.), a, s), null(command(.50), a, s)) for a, s in draws)
    parity = {}
    for mode in ('cfg_step1', 'cfg_step2', 'cfg_both'):
        unit = TwoPassHeightmapCmdCFG(model, diffusion, mode, 1.).cuda().eval()
        parity[mode] = max(max_diff(unit.denoise(command(.35), a, s),
                                    off.denoise(command(.35), a, s)) for a, s in draws)
    response = conditioned[.35] - null_035
    denom = float(np.linalg.norm(response) * np.linalg.norm(v6_delta))
    cosine = float(np.dot(response, v6_delta) / denom) if denom else None
    variants = {}
    for name, (mode, scale) in {**VARIANTS, 'cfg_step2_s1.3': ('cfg_step2', 1.3)}.items():
        policy = TwoPassHeightmapCmdCFG(model, diffusion, mode, scale).cuda().eval()
        actions = conditioned if name == 'off' else {
            speed: np.mean([decode(policy.denoise(command(speed), a, s)[0])
                            for a, s in draws], axis=0) for speed in (0., .35, .50)}
        breakaway = {format(speed, '.2f'): float(np.linalg.norm(actions[speed] - actions[0.]))
                     for speed in (.35, .50)}
        passed = (breakaway['0.35'] >= .08 and breakaway['0.50'] >= .12
                  and cosine is not None and cosine > .50 and null_error == 0.
                  and max(parity.values()) <= 1e-5)
        variants[name] = dict(passed=passed, breakaway_l2_rad=breakaway,
                              cond_minus_null_cosine=cosine, null_independence=null_error,
                              scale_one_parity=max(parity.values()))
    return dict(passed=variants['cfg_step2_s1.2']['passed'], variants=variants,
                gate_variant='cfg_step2_s1.2', cosine_basis='unguided conditioned minus null',
                scale_one_parity_by_mode=parity, standing_tick=tick, standing_episode=row['path'],
                seeds=SEEDS, v6_reference_checkpoint_sha256=paper.PINS['v6'])


def timing(samples):
    return dict(count=len(samples), mean=float(np.mean(samples)),
                p50=float(np.percentile(samples, 50)), p95=float(np.percentile(samples, 95)),
                max=float(np.max(samples)))


def run_suite(args):
    summary = HERE / "waist_hm_{}_eval_summary.json".format(args.tag)
    target, manifest, pin, metadata = checkpoint(args.tag)
    baseline = json.loads(waist.SUMMARY.read_text())
    baseline_f = json.loads(suite_f.SUMMARY.read_text())
    results = dict(checkpoint_sha256=pin, gate4b=metadata['gate4b'],
                   validation=metadata['validation'], results={}, runs={}, complete=False)
    if summary.exists():
        results = json.loads(summary.read_text())
        assert results['checkpoint_sha256'] == pin
    if 'standing_command_probe' not in results:
        results['standing_command_probe'] = offline_command_probe(target, manifest)
        paper.save_json(summary, results)
        print(json.dumps(results['standing_command_probe']), flush=True)
    if not results['standing_command_probe']['passed']:
        results.update(status='standing_command_probe_failed', free_bytes=space(),
                       gate3b={variant: False for variant in VARIANTS}, complete=False)
        paper.save_json(summary, results)
        return 2
    for variant in VARIANTS:
        for suite in ('A', 'B-20ms', 'F'):
            episodes, cpu = [], []
            for seed in waist.SEEDS:
                for batch in range(2 if suite == 'A' else 1):
                    key = '{}/{}/{}/{}'.format(suite, variant, seed, batch)
                    if key not in results['runs']:
                        space(256 * 2**20)
                        print('START', key, flush=True)
                        with tempfile.TemporaryDirectory(prefix='waist_hm_eval_', dir=HERE) as work:
                            output = Path(work) / 'result.json'
                            subprocess.run([sys.executable, '-u', __file__, '--suite', suite,
                                            '--tag', args.tag, '--variant', variant, '--seed', str(seed), '--batch', str(batch),
                                            '--num-envs', str(min(args.num_envs, 3 if suite == 'A' else 4)),
                                            '--output', str(output)], check=True, timeout=1200)
                            run = json.loads(output.read_text())
                        if suite == 'F':
                            matched = baseline_f['batches']['{}/{}'.format(F_KEYS[variant], seed)]
                            for name, episode in run['episodes'].items():
                                assert episode['terrain_geometry_sha256'] == matched['episodes'][name]['terrain_geometry_sha256']
                        results['runs'][key] = run
                        paper.save_json(summary, results)
                        print('DONE', key, flush=True)
                    run = results['runs'][key]
                    episodes.extend(run['episodes'].values())
                    cpu.extend(run['tracker_cpu_ms'])
            if suite == 'F':
                row = suite_f.aggregate(episodes)
                old = baseline_f['results'][F_KEYS[variant]]
                gate = (len(episodes) == 12 and row['passes'] >= 9 and row['far_approach_false_lift_rate'] is not None
                        and row['far_approach_false_lift_rate'] < .06
                        and row['first_step_lift_dx_m'] is not None
                        and row['first_step_lift_dx_m'] < .50
                        and row['stance_tread_edge_violation_rate'] is not None
                        and row['stance_tread_edge_violation_rate'] < .20
                        and row['swing_riser_scuff_count'] < 20)
            else:
                old = baseline['results'][suite][variant]
                passes = sum(r['survival_rate' if suite == 'A' else 'stair_criterion'] for r in episodes)
                row = dict(paper.screen_rank(episodes), **paper.overall(episodes))
                row.update(episodes=len(episodes), passes=passes, pass_rate=passes / len(episodes))
                row['max_knee_mean_deg'] = float(np.rad2deg(row['max_knee_rad']))
                row['worst_episode_knee_deg'] = float(np.rad2deg(max(r['max_knee_rad'] for r in episodes)))
                gate = (passes == len(episodes) == 18 and row['mean_cost'] < .165
                        and row['max_knee_mean_deg'] < 82
                        and row['stop_speed_m_s'] is not None and row['stop_speed_m_s'] < .015
                        if suite == 'A' else len(episodes) == 12 and passes >= 9)
            results['results'].setdefault(suite, {})[variant] = dict(
                heightmap=row, waist_v2_cmdcfg=old, passed=gate, tracker_cpu_ms=timing(cpu))
            paper.save_json(summary, results)
    results.update(complete=True, free_bytes=space(), gate3b={
        variant: all(rows[variant]['passed'] for rows in results['results'].values())
        for variant in VARIANTS})
    paper.save_json(summary, results)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--tag', required=True, choices=('v1b',))
    parser.add_argument('--suite', choices=('A', 'B-20ms', 'F'))
    parser.add_argument('--variant', choices=tuple(VARIANTS))
    parser.add_argument('--seed', type=int)
    parser.add_argument('--batch', type=int, default=0)
    parser.add_argument('--num-envs', type=int, default=4)
    parser.add_argument('--output', type=Path)
    args = parser.parse_args()
    if args.suite:
        worker(args)
    else:
        sys.exit(run_suite(args))
