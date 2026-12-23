"""Replay the Stage 6A flat stall and clean-stairs cases in Isaac Gym."""
import argparse
import fcntl
import json
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile

from eval_v8c_closed_loop import flat_summary, stairs_summary

HERE = Path(__file__).resolve().parent
WEIGHTS = HERE / 'stairs_v8d_cmdcfg_weights'
OUTPUT = WEIGHTS / 'closed_loop_regression.json'
VARIANTS = {'off': ('off', 1.), 'cfg_step2_s1.2': ('cfg_step2', 1.2), 'cfg_step2_s1.3': ('cfg_step2', 1.3)}
SEEDS = (501, 502, 503)
LEVELS = [4, 5, 6, 7]
SECOND_FLAT_BATCH = ['fwd_0.35', 'walk_turn_left', 'walk_turn_right']


def worker(args):
    import isaacgym
    import cmdcfg_policy
    import eval_v8_cmdcfg_paper as paper
    from cmdcfg_v3 import TwoPassCmdCFGv3, load_cmdcfg_v3_policy
    from eval_stairs_v8d_cmdcfg import finished_weights

    checkpoint, manifest, pin = finished_weights()
    assert tuple(SECOND_FLAT_BATCH) == paper.PROFILE_BATCHES[1]
    assert args.num_envs == (len(SECOND_FLAT_BATCH) if args.terrain == 'flat' else len(LEVELS)) <= 4
    model_files = paper.model_files
    # The existing evaluator uses 'v8' to select its Command CFG adapter.
    paper.model_files = lambda name: (checkpoint, manifest) if name == 'v8' else model_files(name)
    paper.PINS = {**paper.PINS, 'v8': pin}
    cmdcfg_policy.TwoPassCmdCFG = TwoPassCmdCFGv3
    cmdcfg_policy.load_cmdcfg_policy = load_cmdcfg_v3_policy
    config = paper.Config('v8', *VARIANTS[args.variant])
    setup = argparse.Namespace(
        mode=args.terrain, seed=args.seed, delay_substeps=4 if args.terrain == 'flat' else 3,
        depth='clean', seconds=10., profiles=SECOND_FLAT_BATCH, levels=LEVELS, vx=.45,
    )
    result = paper.run_batch(setup, config, args.output.parent / 'simulation')
    result['options']['model'] = 'v8d'
    result['checkpoint_sha256'] = pin
    paper.save_json(args.output, result)


def save(data):
    pending = OUTPUT.with_suffix('.pending')
    pending.write_text(json.dumps(data, indent=2, allow_nan=False) + '\n')
    pending.replace(OUTPUT)


def suite():
    pin = json.loads((WEIGHTS / 'completed.json').read_text())['checkpoint_sha256']
    if OUTPUT.exists():
        data = json.loads(OUTPUT.read_text())
        if data['checkpoint_sha256'] != pin:
            raise ValueError('Stale closed-loop results')
    else:
        data = dict(checkpoint_sha256=pin, seeds=SEEDS, levels=LEVELS, variants=VARIANTS,
                    flat_profiles=SECOND_FLAT_BATCH, seconds=10., runs={}, complete=False)
    for variant in VARIANTS:
        for terrain in ('flat', 'stairs'):
            for seed in SEEDS:
                key = f'{terrain}/{variant}/{seed}'
                if key in data['runs']:
                    continue
                if shutil.disk_usage(HERE).free < 6 * 1024**3:
                    raise RuntimeError('Less than 6 GiB free on /var/tmp')
                with tempfile.TemporaryDirectory(prefix='.stage6a-v8d-sim-', dir=WEIGHTS) as tmp:
                    output = Path(tmp) / 'batch.json'
                    command = [sys.executable, '-u', str(Path(__file__).resolve()), 'worker',
                               '--terrain', terrain, '--variant', variant, '--seed', str(seed),
                               '--num-envs', str(len(SECOND_FLAT_BATCH) if terrain == 'flat' else len(LEVELS)),
                               '--output', str(output)]
                    print('START', key, ' '.join(command), flush=True)
                    log = Path(tmp) / 'worker.log'
                    with log.open('w') as stream:
                        proc = subprocess.run(command, stdout=stream, stderr=subprocess.STDOUT, timeout=480)
                    if proc.returncode:
                        raise RuntimeError(f'{key} failed ({proc.returncode})\n{log.read_text()[-8000:]}')
                    result = json.loads(output.read_text())
                    assert result['policy_hz'] == 50 and result['checkpoint_sha256'] == pin
                    assert result['delay_requested_ms'] == (20 if terrain == 'flat' else 15)
                    assert result['delay_applied_ms'] == (20 if terrain == 'flat' else 16)
                    assert len(result['episodes']) == (len(SECOND_FLAT_BATCH) if terrain == 'flat' else len(LEVELS))
                    data['runs'][key] = result
                    save(data)
                print('DONE', key, flush=True)
    summaries, flat_checks, stairs_checks = {}, {}, {}
    for variant in VARIANTS:
        flat = flat_summary([data['runs'][f'flat/{variant}/{seed}'] for seed in SEEDS])
        stairs = stairs_summary([data['runs'][f'stairs/{variant}/{seed}'] for seed in SEEDS])
        summaries[variant] = dict(flat=flat, stairs=stairs)
        forward = flat['fwd_0.35']
        flat_checks[variant] = dict(
            mean_vx=forward['mean_vx'] is not None and forward['mean_vx'] >= .25,
            all_seeds_reach_0_25=forward['seeds_at_or_above_0_25'] == len(SEEDS),
            walk_turn_left_survival=flat['walk_turn_left']['full_survivors'] == len(SEEDS),
            walk_turn_right_survival=flat['walk_turn_right']['full_survivors'] == len(SEEDS),
        )
        stairs_checks[variant] = dict(passes=stairs['passes'] >= 8, mean_dz=stairs['mean_dz'] >= .85)
    flat_step2_passing = [variant for variant in VARIANTS if variant != 'off' and all(flat_checks[variant].values())]
    stairs_step2_passing = [variant for variant in VARIANTS if variant != 'off' and all(stairs_checks[variant].values())]
    flat_passed = all(flat_checks['off'].values()) and bool(flat_step2_passing)
    stairs_passed = all(stairs_checks['off'].values()) and bool(stairs_step2_passing)
    passed = flat_passed and stairs_passed
    data.update(summary=summaries, complete=True, passed=passed, status='PASS' if passed else 'GATE_FAILED',
                checks=dict(flat=flat_checks, stairs=stairs_checks, flat_passed=flat_passed, stairs_passed=stairs_passed,
                            flat_step2_passing=flat_step2_passing, stairs_step2_passing=stairs_step2_passing),
                thresholds=dict(fwd_mean_vx_m_s=.25, fwd_each_seed_vx_m_s=.25, walk_turn_survivors=3,
                                stairs_passes=8, stairs_mean_dz_m=.85, stairs_episode_dz_m=.8))
    save(data)
    print(json.dumps(dict(status=data['status'], passed=passed, checks=data['checks'], summary=summaries)), flush=True)
    return 0 if passed else 2


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('command', choices=('suite', 'worker'))
    parser.add_argument('--terrain', choices=('flat', 'stairs'))
    parser.add_argument('--variant', choices=VARIANTS)
    parser.add_argument('--num-envs', type=int, choices=(3, 4))
    parser.add_argument('--seed', type=int, choices=SEEDS)
    parser.add_argument('--output', type=Path)
    args = parser.parse_args()
    if args.command == 'worker':
        worker(args)
    else:
        # Coordinate with the existing evaluator's suite without changing its source.
        with (HERE / 'eval_v8_cmdcfg_paper.py').open('rb') as lock:
            fcntl.flock(lock, fcntl.LOCK_EX)
            raise SystemExit(suite())
