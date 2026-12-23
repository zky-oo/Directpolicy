"""Run stairs_v9_cmdcfg EMA in the exact 50 Hz paper harness (Suites B20, C, A, B15)."""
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
WEIGHTS = HERE / 'stairs_v9b_cmdcfg_weights'
CHECKPOINT = WEIGHTS / 'student_final.pt'
MANIFEST = WEIGHTS / 'training_manifest.json'
MARKER = json.loads((WEIGHTS / 'completed.json').read_text())
PIN = MARKER['checkpoint_sha256']
POOL = dict(layer=12, type='AvgPool2d', kernel_size=[2, 1], stride=1)

CONFIGS = {
    'v9b_off': paper.Config('v8d'),
    'v9b_step2_s1.1': paper.Config('v8d', 'cfg_step2', 1.1),
    'v9b_step2_s1.2': paper.Config('v8d', 'cfg_step2', 1.2),
    'v9b_step2_s1.3': paper.Config('v8d', 'cfg_step2', 1.3),
}

SUITE_SPECS = {
    'B20': ('stairs', ('B_20ms_clean',)),
    'C': ('stairs', ('C_20ms_mild15_8cm', 'C_20ms_stress35_15cm')),
    'B15': ('stairs', ('B_15ms_clean',)),
    'A': ('flat', ('A_20ms_flat',)),
}

STAIR_GROUPS = {
    'B_15ms_clean': (3, 'clean', (4, 5, 6, 7)),
    'B_20ms_clean': (4, 'clean', (4, 5, 6, 7)),
    'C_20ms_mild15_8cm': (4, 'mild_holes_bias', (4, 5, 6)),
    'C_20ms_stress35_15cm': (4, 'stairs_holes_bias', (4, 5, 6)),
}


@contextmanager
def exclusive(path):
    fd = os.open(path, os.O_RDONLY)
    try:
        fcntl.flock(fd, fcntl.LOCK_EX)
        yield
    finally:
        os.close(fd)


def long_stair_pass(row):
    return row['survival_rate'] == 1 and row['dz_m'] >= .80


def latency(rows):
    samples = sorted(value for row in rows for value in row['plan_ms'])
    if not samples:
        return dict(n=0, mean=None, median=None, p95=None)

    def percentile(q):
        index = (len(samples) - 1) * q
        lo, hi = math.floor(index), math.ceil(index)
        return samples[lo] + (index - lo) * (samples[hi] - samples[lo])

    return dict(n=len(samples), mean=paper.mean(samples), median=percentile(.5), p95=percentile(.95))


def worker(args):
    import isaacgym  # must precede torch
    import torch

    import cmdcfg_policy
    from cmdcfg_v3 import CommandCFGDenoiserV2, TwoPassCmdCFGv3, load_cmdcfg_v3_policy

    config = CONFIGS[args.config]
    if args.depth == 'mild_holes_bias':
        from eval_v8_step2_and_stairs import patch_modules
        patch_modules()

    def load(checkpoint, normalizer, device, manifest):
        model, diffusion, info = load_cmdcfg_v3_policy(checkpoint, normalizer, device, manifest)
        if info['checkpoint_sha256'] != PIN:
            raise ValueError('v9b checkpoint SHA-256 mismatch')
        pool = model.depth[POOL['layer']]
        if not isinstance(model, CommandCFGDenoiserV2) or not isinstance(pool, torch.nn.AvgPool2d):
            raise ValueError('Unexpected v9b depth pooling architecture')
        return model, diffusion, info

    harness_config = paper.Config('v8', config.cfg_mode, config.cfg_scale,
                                  config.guidance_mode, config.guidance_scale)
    paper.disk_check()
    if paper.sha256(CHECKPOINT) != PIN:
        raise ValueError('v9b checkpoint SHA-256 mismatch before loading')
    with ExitStack() as stack:
        stack.enter_context(exclusive(HERE))
        temp = stack.enter_context(tempfile.TemporaryDirectory(prefix='.v9b-paper-sim-', dir=HERE))
        stack.enter_context(patch.object(paper, 'model_files', return_value=(CHECKPOINT, MANIFEST)))
        stack.enter_context(patch.object(paper, 'PINS', {'v8': PIN}))
        stack.enter_context(patch.object(cmdcfg_policy, 'TwoPassCmdCFG', TwoPassCmdCFGv3))
        stack.enter_context(patch.object(cmdcfg_policy, 'load_cmdcfg_policy', load))
        result = paper.run_batch(args, harness_config, Path(temp))
        result.update(options=vars(config), checkpoint_sha256=PIN, weights='ema', depth_pool=POOL)
        if args.mode == 'stairs':
            for row in result['episodes'].values():
                row['long_stair_pass'] = long_stair_pass(row)
        paper.disk_check()
        paper.save_json(args.output, result)


def worker_command(config, seed, terrain, delay, depth, cases, output):
    return [
        sys.executable, '-B', '-u', str(Path(__file__).resolve()), 'worker',
        '--terrain', terrain, '--config', config, '--seed', str(seed),
        '--num-envs', str(len(cases)), '--delay-substeps', str(delay), '--depth', depth,
        '--seconds', '10', '--vx', '0.45', '--profiles' if terrain == 'flat' else '--levels',
        ','.join(map(str, cases)), '--output', str(output),
    ]


def validate_batch(result, config, seed, terrain, delay, depth, cases):
    names = set(cases) if terrain == 'flat' else {f'stairs_L{level}' for level in cases}
    if (set(result['episodes']) != names or result['seed'] != seed or result['mode'] != terrain
            or result['depth'] != depth or result['options'] != vars(CONFIGS[config])
            or result['checkpoint_sha256'] != PIN or result['weights'] != 'ema'
            or result['policy_hz'] != 50 or result['physics_hz'] != 500
            or result['delay_requested_ms'] != 5 * delay or result['delay_applied_ms'] != 5 * delay + delay % 2):
        raise ValueError('Worker batch protocol mismatch')


def run_suite(args):
    paper.disk_check()
    output = args.output
    if output.exists():
        state = json.loads(output.read_text())
        if state.get('checkpoint_sha256') != PIN:
            raise ValueError('Existing summary JSON has different checkpoint_sha256')
    else:
        state = dict(
            checkpoint=str(CHECKPOINT), checkpoint_sha256=PIN,
            manifest=str(MANIFEST), manifest_sha256=paper.sha256(MANIFEST),
            weights='ema', depth_pool=POOL, runs={}, summary={},
        )
        paper.save_json(output, state)

    configs = tuple(args.configs.split(',')) if args.configs else {
        'B20': ('v9b_off', 'v9b_step2_s1.1', 'v9b_step2_s1.2', 'v9b_step2_s1.3'),
        'C': ('v9b_off', 'v9b_step2_s1.2', 'v9b_step2_s1.3'),
        'A': ('v9b_off', 'v9b_step2_s1.2', 'v9b_step2_s1.3'),
        'B15': ('v9b_off', 'v9b_step2_s1.2'),
    }[args.suite]

    mode, groups = SUITE_SPECS[args.suite]
    jobs = {}
    if mode == 'flat':
        for name in configs:
            for seed in paper.SEEDS:
                for idx, profiles in enumerate(paper.PROFILE_BATCHES, 1):
                    jobs[f'{name}/{seed}/{idx}'] = (name, seed, 'flat', 4, 'clean', profiles)
    else:
        for group in groups:
            delay, depth, levels = STAIR_GROUPS[group]
            for name in configs:
                for seed in paper.SEEDS:
                    jobs[f'{group}/{name}/{seed}'] = (name, seed, 'stairs', delay, depth, levels)

    for key, job in jobs.items():
        if key in state['runs']:
            validate_batch(state['runs'][key], *job)
            continue
        for attempt in (1, 2):
            paper.disk_check()
            print(f'START {key} attempt {attempt}', flush=True)
            t0 = time.monotonic()
            with tempfile.TemporaryDirectory(prefix='.v9b-paper-batch-', dir=HERE) as temp:
                receipt = Path(temp) / 'batch.json'
                cmd = worker_command(*job, receipt)
                with (Path(temp) / 'worker.log').open('w+') as log:
                    proc = subprocess.run(cmd, cwd=HERE, stdout=log, stderr=subprocess.STDOUT, timeout=480)
                    if proc.returncode:
                        log.seek(0)
                        tail = log.read()[-4000:]
                        print(f'FAIL {key} attempt {attempt} rc={proc.returncode}\n{tail}', flush=True)
                        if attempt == 2:
                            raise RuntimeError(f'{key} failed twice')
                        continue
                result = json.loads(receipt.read_text())
                validate_batch(result, *job)
                state['runs'][key] = result
                paper.save_json(output, state)
                print(f'DONE {key} {time.monotonic() - t0:.1f}s', flush=True)
                break

    if mode == 'flat':
        flat_sum = {}
        scores = {}
        for name in configs:
            by_seed = [paper.rows_for(state['runs'], name, seed) for seed in paper.SEEDS]
            rows = [row for block in by_seed for row in block.values()]
            scores[name] = paper.screen_rank(rows)
            flat_sum[name] = paper.aggregate(state['runs'], name, paper.SEEDS)
            flat_sum[name].update(
                latency_ms=latency(rows),
                rise_time_s=paper.summarize([row['rise_time_s'] for row in rows]),
            )
        state['summary']['A_20ms_flat'] = dict(configs=flat_sum, scores=scores)
    else:
        from eval_v8_step2_and_stairs import aggregate_stairs
        for group in groups:
            _, _, levels = STAIR_GROUPS[group]
            state['summary'][group] = {
                name: aggregate_stairs(state['runs'], name, paper.SEEDS, levels, group)
                for name in configs
            }
    paper.save_json(output, state)

    # Print crisp summary
    if mode == 'flat':
        print('\n=== SUITE A (20ms Flat) SUMMARY ===')
        for name, row in state['summary']['A_20ms_flat']['configs'].items():
            sc = state['summary']['A_20ms_flat']['scores'][name]
            ov = row['overall']
            print(f"  {name:15s}: surv={sc['survivors']}/18 cost={sc['mean_cost']:.5f} "
                  f"vx_rmse={ov['vx_rmse_m_s']['mean']:.3f} yaw_rmse={ov['yaw_rmse_rad_s']['mean']:.3f} "
                  f"rise={row['rise_time_s']['mean']:.3f}s stop={ov['stop_speed_m_s']['mean']:.3f} "
                  f"lat={row['latency_ms']['median']:.2f}ms guard={sc['guarded_episodes']}/18")
    else:
        for group in groups:
            print(f'\n=== {group} SUMMARY ===')
            _, _, levels = STAIR_GROUPS[group]
            n_tot = len(levels) * len(paper.SEEDS)
            for name in configs:
                agg = state['summary'][group][name]
                # Count passes & failures directly
                passes = survs = 0; dzs = []; dxs = []; fails = []
                for seed in paper.SEEDS:
                    for en, ep in sorted(state['runs'][f'{group}/{name}/{seed}']['episodes'].items()):
                        dzs.append(ep['dz_m']); dxs.append(ep['dx_m'])
                        if ep['survival_rate'] == 1: survs += 1
                        if ep['long_stair_pass']: passes += 1
                        else: fails.append(f"s{seed}/{en}(t={ep['survival_s']:.1f}s,dz={ep['dz_m']:+.2f},dx={ep['dx_m']:+.2f},{ep['termination_reason']})")
                print(f"  {name:15s}: pass={passes:2d}/{n_tot} ({passes/n_tot*100:5.1f}%) surv={survs:2d}/{n_tot} "
                      f"mean_dz={sum(dzs)/len(dzs):+.3f}m mean_dx={sum(dxs)/len(dxs):+.3f}m "
                      f"p50={agg['plan_ms']['median']:.2f}ms" if 'plan_ms' in agg else
                      f"  {name:15s}: pass={passes:2d}/{n_tot} ({passes/n_tot*100:5.1f}%) surv={survs:2d}/{n_tot} "
                      f"mean_dz={sum(dzs)/len(dzs):+.3f}m mean_dx={sum(dxs)/len(dxs):+.3f}m")
                for f in fails:
                    print(f"    FAIL: {f}")


def parse_args():
    p = argparse.ArgumentParser(description=__doc__)
    sub = p.add_subparsers(dest='command', required=True)
    evalp = sub.add_parser('eval')
    evalp.add_argument('--suite', choices=tuple(SUITE_SPECS), required=True)
    evalp.add_argument('--configs', default='')
    evalp.add_argument('--output', type=Path, default=HERE / 'v9b_cmdcfg_eval_summary.json')

    batch = sub.add_parser('worker')
    batch.add_argument('--terrain', dest='mode', choices=('flat', 'stairs'), required=True)
    batch.add_argument('--config', choices=CONFIGS, required=True)
    batch.add_argument('--seed', type=int, choices=paper.SEEDS, required=True)
    batch.add_argument('--num-envs', type=int, choices=range(1, 5), required=True)
    batch.add_argument('--delay-substeps', type=int, choices=range(6), default=4)
    batch.add_argument('--depth', choices=('clean', 'mild_holes_bias', 'stairs_holes_bias'), default='clean')
    batch.add_argument('--seconds', type=float, default=10.)
    batch.add_argument('--vx', type=float, default=.45)
    batch.add_argument('--profiles', type=lambda v: v.split(','))
    batch.add_argument('--levels', type=lambda v: list(map(int, v.split(','))))
    batch.add_argument('--output', type=Path, required=True)
    return p.parse_args()


if __name__ == '__main__':
    args = parse_args()
    if args.command == 'worker':
        worker(args)
    else:
        with exclusive(Path(paper.__file__)):
            run_suite(args)
