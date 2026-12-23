"""Run the pinned v8d EMA in the historical 50 Hz paper harness."""
import argparse
from contextlib import ExitStack, contextmanager
import fcntl
import json
import math
import os
from pathlib import Path
import shlex
import subprocess
import sys
import tempfile
import time
from unittest.mock import patch

import eval_v8_cmdcfg_paper as paper


HERE = Path(__file__).resolve().parent
WEIGHTS = HERE / 'stairs_v8d_cmdcfg_weights'
CHECKPOINT = WEIGHTS / 'student_final.pt'
MANIFEST = WEIGHTS / 'training_manifest.json'
PIN = 'f1b03cf84d354bd4592411ce842fe4b1cfb453d839f54641953ef710a8fd3ab1'
CONFIGS = {
    'v8d_off': paper.Config('v8d'),
    **{f'v8d_step2_s{scale}': paper.Config('v8d', 'cfg_step2', scale)
       for scale in (1.15, 1.2, 1.3, 1.5)},
    'v8d_both_s1.3': paper.Config('v8d', 'cfg_both', 1.3),
    'v8d_step1_s1.5': paper.Config('v8d', 'cfg_step1', 1.5),
    'v8d_cg_coh_0.5': paper.Config('v8d', guidance_mode='coherent', guidance_scale=.5),
}
STAIR_CONFIGS = dict(CONFIGS, **{'v8d_step2_s1.1': paper.Config('v8d', 'cfg_step2', 1.1)})
STAIR_B_CONFIGS = (
    'v8d_off', 'v8d_step2_s1.1', 'v8d_step2_s1.2', 'v8d_step2_s1.3',
    'v8d_both_s1.3', 'v8d_cg_coh_0.5',
)
STAIR_C_CONFIGS = tuple(name for name in STAIR_B_CONFIGS if name != 'v8d_step2_s1.2')
STAIR_GROUPS = {
    'B_15ms_clean': (3, 'clean', (4, 5, 6, 7)),
    'B_20ms_clean': (4, 'clean', (4, 5, 6, 7)),
    'C_20ms_mild15_8cm': (4, 'mild_holes_bias', (4, 5, 6)),
    'C_20ms_stress35_15cm': (4, 'stairs_holes_bias', (4, 5, 6)),
}
POOL = dict(layer=12, type='AvgPool2d', kernel_size=[2, 1], stride=1)


@contextmanager
def exclusive(path):
    fd = os.open(path, os.O_RDONLY)
    try:
        fcntl.flock(fd, fcntl.LOCK_EX)
        yield
    finally:
        os.close(fd)


def provenance():
    marker_path = WEIGHTS / 'completed.json'
    marker = json.loads(marker_path.read_text())
    digest, manifest_digest = paper.sha256(CHECKPOINT), paper.sha256(MANIFEST)
    if (digest != PIN or marker['checkpoint_sha256'] != PIN
            or marker['training_manifest'] != MANIFEST.name
            or marker['manifest_sha256'] != manifest_digest):
        raise ValueError('v8d checkpoint or manifest hash mismatch')
    files = [
        Path(__file__).resolve(), Path(paper.__file__), marker_path, paper.COMMAND, paper.POSE, paper.NORM,
        *(HERE / name for name in ('eval_v8_step2_and_stairs.py', 'cmdcfg_policy.py', 'cmdcfg_v2.py',
                                   'cmdcfg_v3.py', 'eval_v7_cfg_ab.py', 'substep_delay.py',
                                   'validate_flat_d435_r30.py', 'collect_head_narrow_stairs.py',
                                   'camera.json')),
        *(paper.ROOT / name for name in ('eval/student_adapter.py', 'src/policy.py',
                                         'src/reference_control.py', 'src/coherent_velocity_guidance.py',
                                         'reference/teacher_recording_v2/recording_sensors.py',
                                         'reference/teacher_screening/screen_teachers.py')),
        paper.record_paths('flat'), paper.record_paths('stairs'),
    ]
    return dict(checkpoint=str(CHECKPOINT), checkpoint_sha256=digest, weights='ema',
                manifest=str(MANIFEST), manifest_sha256=manifest_digest, depth_pool=POOL,
                files={str(path): paper.sha256(path) for path in files})


def worker(args):
    import isaacgym  # must precede torch and all simulator-dependent imports
    import torch

    import cmdcfg_policy
    from cmdcfg_v3 import CommandCFGDenoiserV2, TwoPassCmdCFGv3, load_cmdcfg_v3_policy
    from coherent_velocity_guidance import coherent_update

    config = STAIR_CONFIGS[args.config]
    if args.depth == 'mild_holes_bias':
        from eval_v8_step2_and_stairs import patch_modules
        patch_modules()  # Registers the historical mild corruption in eval_v7_cfg_ab.

    def load(checkpoint, normalizer, device, manifest):
        model, diffusion, info = load_cmdcfg_v3_policy(checkpoint, normalizer, device, manifest)
        if info['checkpoint_sha256'] != PIN:
            raise ValueError('v8d checkpoint SHA-256 mismatch')
        pool = model.depth[POOL['layer']]
        if (not isinstance(model, CommandCFGDenoiserV2) or not isinstance(pool, torch.nn.AvgPool2d)
                or tuple(pool.kernel_size) != (2, 1) or pool.stride not in (1, (1, 1))
                or pool.padding not in (0, (0, 0)) or pool.ceil_mode
                or pool.divisor_override is not None):
            raise ValueError('Unexpected v8d depth pooling architecture')
        return model, diffusion, info

    class CoherentSampler(TwoPassCmdCFGv3):
        def __init__(self, *sampler_args):
            super().__init__(*sampler_args)
            # Install the v8d CG method on the paper harness's local sampler subclass.
            self.classifier_guided = self.coherent_guided

        def coherent_guided(self, diffusion, obs, action, state, command, normalizer):
            # The recorder wraps each tick in inference_mode. Use ordinary tensors for
            # the differentiable action path and the historical rigid-twist update.
            with torch.inference_mode(False), torch.enable_grad():
                obs = {key: value.clone() for key, value in obs.items() if key != 'command_valid'}
                obs['command_valid'] = None
                if args.mode == 'stairs':
                    depth = obs['depth']
                    obs['depth'] = torch.where(obs['depth_valid'] > .5, depth, torch.ones_like(depth))
                action = action.detach().clone().requires_grad_(True)
                state = state.detach().clone()
                features = self.model.encode_depth(obs)
                high = self.high.expand_as(action[..., 0])
                middle = self.middle.expand_as(high)
                a0, s0, _ = self.model(obs, action, state, high, high, depth_condition=features)
                s0, _ = coherent_update(s0, normalizer, command, config.guidance_scale)
                action = diffusion.ddim_step(action, a0, high, middle)
                state = diffusion.ddim_step(state, s0, high, middle)
                a0, s0, _ = self.model(obs, action, state, middle, middle, depth_condition=features)
                return a0.detach(), s0.detach()

    # The historical harness reserves the identifier 'v8' for its command-CFG adapter.
    harness_config = paper.Config('v8', config.cfg_mode, config.cfg_scale,
                                  config.guidance_mode, config.guidance_scale)
    sampler = CoherentSampler if config.guidance_scale else TwoPassCmdCFGv3
    paper.disk_check()
    if paper.sha256(CHECKPOINT) != PIN:
        raise ValueError('v8d checkpoint SHA-256 mismatch before loading')
    with ExitStack() as stack:
        stack.enter_context(exclusive(HERE))
        temp = stack.enter_context(tempfile.TemporaryDirectory(prefix='.v8d-paper-sim-', dir=HERE))
        stack.enter_context(patch.object(paper, 'model_files', return_value=(CHECKPOINT, MANIFEST)))
        stack.enter_context(patch.object(paper, 'PINS', {'v8': PIN}))
        stack.enter_context(patch.object(cmdcfg_policy, 'TwoPassCmdCFG', sampler))
        stack.enter_context(patch.object(cmdcfg_policy, 'load_cmdcfg_policy', load))
        result = paper.run_batch(args, harness_config, Path(temp))
        result.update(options=vars(config), checkpoint_sha256=PIN, weights='ema', depth_pool=POOL)
        if args.mode == 'stairs':
            for row in result['episodes'].values():
                row['long_stair_pass'] = long_stair_pass(row)
        paper.disk_check()
        paper.save_json(args.output, result)


def latency(rows):
    samples = sorted(value for row in rows for value in row['plan_ms'])
    if not samples:
        return dict(n=0, mean=None, median=None, p95=None)

    def percentile(q):
        index = (len(samples) - 1) * q
        lo, hi = math.floor(index), math.ceil(index)
        return samples[lo] + (index - lo) * (samples[hi] - samples[lo])

    return dict(n=len(samples), mean=paper.mean(samples), median=percentile(.5), p95=percentile(.95))


def suite_a_summary(runs):
    summary = {}
    scores = {}
    for name in CONFIGS:
        by_seed = [paper.rows_for(runs, name, seed) for seed in paper.SEEDS]
        rows = [row for block in by_seed for row in block.values()]
        scores[name] = paper.screen_rank(rows)
        summary[name] = paper.aggregate(runs, name, paper.SEEDS)
        summary[name].update(
            latency_ms=latency(rows),
            rise_time_s=paper.summarize([row['rise_time_s'] for row in rows]),
            profile_latency_ms={profile: latency([block[profile] for block in by_seed])
                                for profile in paper.PROFILES},
        )
    order = sorted(scores, key=lambda name: scores[name]['order_key'])
    return summary, dict(selection_rule=paper.SCREEN_RULE, order=order, winner=order[0], scores=scores)


def long_stair_pass(row):
    return row['survival_rate'] == 1 and row['dz_m'] >= .80


def validate_batch(result, config, seed, terrain, delay, depth, cases):
    names = set(cases) if terrain == 'flat' else {f'stairs_L{level}' for level in cases}
    if (set(result['episodes']) != names or result['seed'] != seed or result['mode'] != terrain
            or result['depth'] != depth or result['options'] != vars(STAIR_CONFIGS[config])
            or result['checkpoint_sha256'] != PIN or result['weights'] != 'ema'
            or result['depth_pool'] != POOL or result['policy_hz'] != 50 or result['physics_hz'] != 500
            or result['delay_requested_ms'] != 5 * delay or result['delay_applied_ms'] != 5 * delay + delay % 2):
        raise ValueError('Worker returned a batch that does not match its requested protocol')
    if terrain == 'stairs' and any(row.get('long_stair_pass') != long_stair_pass(row)
                                  for row in result['episodes'].values()):
        raise ValueError('Worker returned an inconsistent long-stair pass')


def worker_command(config, seed, terrain, delay, depth, cases, output):
    return [
        sys.executable, '-B', '-u', str(Path(__file__).resolve()), 'worker',
        '--terrain', terrain, '--config', config, '--seed', str(seed),
        '--num-envs', str(len(cases)), '--delay-substeps', str(delay), '--depth', depth,
        '--seconds', '10', '--vx', '0.45', '--profiles' if terrain == 'flat' else '--levels',
        ','.join(map(str, cases)), '--output', str(output),
    ]


def run_jobs(output, state, jobs):
    if set(state['runs']) - set(jobs):
        raise ValueError('Resume contains unexpected batches')
    for key, job in jobs.items():
        if key in state['runs']:
            validate_batch(state['runs'][key], *job)
            continue
        for attempt in (1, 2):
            paper.disk_check()
            print(f'START {key} attempt {attempt}', flush=True)
            began = time.monotonic()
            log_tail = ''
            try:
                with tempfile.TemporaryDirectory(prefix='.v8d-paper-batch-', dir=HERE) as temp:
                    receipt = Path(temp) / 'batch.json'
                    command = worker_command(*job, receipt)
                    print(shlex.join(command), flush=True)
                    with (Path(temp) / 'worker.log').open('w+') as log:
                        try:
                            finished = subprocess.run(command, cwd=HERE, stdout=log, stderr=subprocess.STDOUT,
                                                      timeout=480)
                        finally:
                            log.seek(0, 2)
                            log.seek(max(0, log.tell() - 10000))
                            log_tail = log.read()
                    if finished.returncode:
                        raise RuntimeError(f'Worker exited with status {finished.returncode}')
                    result = json.loads(receipt.read_text())
                    validate_batch(result, *job)
                    result['elapsed_s'] = time.monotonic() - began
            except (OSError, ValueError, RuntimeError, subprocess.TimeoutExpired) as exc:
                failure = dict(attempt=attempt, error=str(exc), worker_log_tail=log_tail)
                state['failures'].setdefault(key, []).append(failure)
                paper.save_json(output, state)
                print(f'FAILED {key} {exc}\n{log_tail}', flush=True)
                if attempt == 2:
                    raise
                continue
            state['runs'][key] = result
            paper.save_json(output, state)
            print(f'DONE {key} {result["elapsed_s"]:.1f}s ({len(state["runs"])}/{len(jobs)})', flush=True)
            break


def run_suite(args):
    disk_before = paper.disk_check()
    stamp = provenance()
    configs = tuple(CONFIGS) if args.command == 'suite-a' else args.configs
    protocol = dict(seconds=10, policy_hz=50, physics_hz=500, rate_rad_per_tick=paper.RATE,
                    arm_clamp_rad=paper.ARM, stop_speed_threshold_m_s=paper.STOP_SPEED,
                    command=str(paper.COMMAND), noise='shift', ddim_t=[99, 49], invalid_normalized_depth=1.,
                    depth_valid_rule='depth_valid > 0', w_move=paper.W_MOVE, w_stop=paper.W_STOP)
    if args.command == 'suite-a':
        protocol.update(delay_requested_ms=20, delay_applied_ms=20, delay_substeps=4, depth='clean',
                        num_envs=3, batch_profiles=[list(batch) for batch in paper.PROFILE_BATCHES])
        jobs = {f'{name}/{seed}/{index}': (name, seed, 'flat', 4, 'clean', profiles)
                for name in configs for seed in paper.SEEDS
                for index, profiles in enumerate(paper.PROFILE_BATCHES, 1)}
    else:
        group_configs = {
            group: [name for name in configs if name in (STAIR_B_CONFIGS if depth == 'clean' else STAIR_C_CONFIGS)]
            for group, (_, depth, _) in STAIR_GROUPS.items()
        }
        protocol.update(vx=.45, pass_rule='full survival and dz_m >= 0.80', groups={
            group: dict(delay_requested_ms=5 * delay, delay_applied_ms=5 * delay + delay % 2,
                        depth=depth, levels=list(levels), num_envs=len(levels), configs=group_configs[group])
            for group, (delay, depth, levels) in STAIR_GROUPS.items()
        })
        jobs = {f'{group}/{name}/{seed}': (name, seed, 'stairs', delay, depth, levels)
                for group, (delay, depth, levels) in STAIR_GROUPS.items()
                for name in group_configs[group] for seed in paper.SEEDS}
    header = dict(suite=args.command, protocol=protocol, provenance=stamp, seeds=list(paper.SEEDS),
                  configs={name: vars(STAIR_CONFIGS[name]) for name in configs})
    if args.output.exists():
        state = json.loads(args.output.read_text())
        if any(state.get(key) != value for key, value in header.items()):
            raise ValueError('Resume requires identical suite, protocol and source provenance')
    else:
        state = dict(header, runs={}, failures={}, complete=False, disk_free_before_bytes=disk_before)
        paper.save_json(args.output, state)
    run_jobs(args.output, state, jobs)
    if args.command == 'suite-a':
        state['summary'], state['ranking'] = suite_a_summary(state['runs'])
    else:
        from eval_v8_step2_and_stairs import aggregate_stairs
        state['summary'] = {
            group: {name: aggregate_stairs(state['runs'], name, paper.SEEDS, levels, group)
                    for name in group_configs[group]}
            for group, (_, _, levels) in STAIR_GROUPS.items()
        }
    if provenance() != stamp or set(state['runs']) != set(jobs):
        raise ValueError('Suite inputs changed or batches are missing')
    state.update(complete=True, disk_free_after_bytes=paper.disk_check())
    paper.save_json(args.output, state)
    print(f'SAVED {args.output}', flush=True)


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    modes = parser.add_subparsers(dest='command', required=True)
    suite_a = modes.add_parser('suite-a', help='Evaluate the eight flat configs at 20 ms')
    suite_a.add_argument('--num-envs', type=int, choices=(3,), default=3)
    suite_a.add_argument('--output', type=Path, default=HERE / 'v8d_cmdcfg_suiteA.json')
    suite_bc = modes.add_parser('suite-bc', help='Evaluate clean, mild and stress stairs')
    suite_bc.add_argument('--configs', type=lambda value: tuple(value.split(',')), default=STAIR_B_CONFIGS)
    suite_bc.add_argument('--num-envs', type=int, choices=(4,), default=4,
                          help='Maximum environments per batch. Suite C uses three.')
    suite_bc.add_argument('--output', type=Path, default=HERE / 'v8d_cmdcfg_suiteBC.json')
    batch = modes.add_parser('worker', help='Run and atomically save one Isaac Gym batch')
    batch.add_argument('--terrain', dest='mode', choices=('flat', 'stairs'), required=True)
    batch.add_argument('--config', choices=STAIR_CONFIGS, required=True)
    batch.add_argument('--seed', type=int, choices=paper.SEEDS, required=True)
    batch.add_argument('--num-envs', type=int, choices=range(1, 5), required=True)
    batch.add_argument('--delay-substeps', type=int, choices=range(6), default=4)
    batch.add_argument('--depth', choices=('clean', 'mild_holes_bias', 'stairs_holes_bias'), default='clean')
    batch.add_argument('--seconds', type=float, default=10.)
    batch.add_argument('--vx', type=float, default=.45)
    batch.add_argument('--profiles', type=lambda value: value.split(','))
    batch.add_argument('--levels', type=lambda value: list(map(int, value.split(','))))
    batch.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    args.output = args.output.resolve()
    if args.command == 'suite-bc' and (
            len(set(args.configs)) != len(args.configs) or set(args.configs) - set(STAIR_B_CONFIGS)):
        parser.error('--configs must contain distinct Suite B config names')
    if args.command == 'worker':
        cases = args.profiles if args.mode == 'flat' else args.levels
        allowed = paper.PROFILES if args.mode == 'flat' else range(10)
        if cases is None or len(cases) != args.num_envs or len(set(cases)) != len(cases) or (
                not all(case in allowed for case in cases)):
            parser.error('--num-envs must match the number of distinct, valid profiles or levels')
        if (args.mode == 'flat' and args.levels is not None
                or args.mode == 'stairs' and args.profiles is not None):
            parser.error('Use --profiles for flat or --levels for stairs')
        if (not math.isfinite(args.seconds) or args.seconds <= 0 or not math.isfinite(args.vx)
                or abs(args.seconds / paper.CONTROL_DT - round(args.seconds / paper.CONTROL_DT)) > 1e-8):
            parser.error('Use positive seconds divisible by 0.02 and a finite stair command')
    return args


if __name__ == '__main__':
    args = parse_args()
    if args.command == 'worker':
        worker(args)
    else:
        with exclusive(Path(paper.__file__)):
            run_suite(args)
