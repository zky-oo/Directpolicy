"""Replay the Stage 6A flat stall and clean-stairs cases in Isaac Gym."""
import argparse
import json
from pathlib import Path
import shutil
import statistics
import subprocess
import sys
import tempfile

HERE = Path(__file__).resolve().parent
WEIGHTS = HERE / 'stairs_v8c_cmdcfg_weights'
OUTPUT = WEIGHTS / 'closed_loop_regression.json'
VARIANTS = {'off': ('off', 1.), 'cfg_step2_s1.3': ('cfg_step2', 1.3), 'cfg_both_s1.3': ('cfg_both', 1.3)}
SEEDS = (501, 502, 503)
LEVELS = [4, 5, 6, 7]
SECOND_FLAT_BATCH = ['fwd_0.35', 'walk_turn_left', 'walk_turn_right']
STAIR_SUITE = 'B_15ms_clean'


def worker(args):
    import isaacgym
    import cmdcfg_policy
    import eval_v8_cmdcfg_paper as paper
    from cmdcfg_v2 import TwoPassCmdCFGv2
    from eval_stairs_v8c_cmdcfg import finished_weights

    checkpoint, manifest, pin = finished_weights()
    assert tuple(SECOND_FLAT_BATCH) == paper.PROFILE_BATCHES[1]
    assert args.num_envs == (len(SECOND_FLAT_BATCH) if args.terrain == 'flat' else len(LEVELS)) <= 4
    model_files = paper.model_files
    # The existing evaluator uses 'v8' to select its Command CFG adapter.
    paper.model_files = lambda name: (checkpoint, manifest) if name == 'v8' else model_files(name)
    paper.PINS = {**paper.PINS, 'v8': pin}
    cmdcfg_policy.TwoPassCmdCFG = TwoPassCmdCFGv2
    config = paper.Config('v8', *VARIANTS[args.variant])
    setup = argparse.Namespace(
        mode=args.terrain, seed=args.seed, delay_substeps=4 if args.terrain == 'flat' else 3,
        depth='clean', seconds=10., profiles=SECOND_FLAT_BATCH, levels=LEVELS, vx=.45,
    )
    result = paper.run_batch(setup, config, args.output.parent / 'simulation')
    result['options']['model'] = 'v8c'
    result['checkpoint_sha256'] = pin
    paper.save_json(args.output, result)


def save(data):
    pending = OUTPUT.with_suffix('.pending')
    pending.write_text(json.dumps(data, indent=2, allow_nan=False) + '\n')
    pending.replace(OUTPUT)


def flat_summary(rows):
    report = {}
    for profile in SECOND_FLAT_BATCH:
        values = [row['episodes'][profile] for row in rows]
        speed = [v['vx_actual_mean'] for v in values]
        report[profile] = dict(
            speed_by_seed=speed, mean_vx=statistics.mean(x for x in speed if x is not None)
            if any(x is not None for x in speed) else None,
            vx_rise_s_by_seed=[v['vx_rise_time_s'] for v in values],
            yaw_actual_mean_by_seed=[v['yaw_actual_mean'] for v in values],
            stop_speed_by_seed=[v['stop_speed_m_s'] for v in values],
            seeds_at_or_above_0_25=sum(x is not None and x >= .25 for x in speed),
            full_survivors=sum(v['survival_rate'] for v in values), episodes=len(values),
            hard_guards_by_seed=[v['hard_guard_count'] for v in values],
        )
    return report


def stairs_summary(rows):
    values = [row['episodes'][f'stairs_L{level}'] for row in rows for level in LEVELS]
    return dict(
        passes=sum(v['survival_rate'] == 1 and v['dz_m'] >= .8 for v in values), episodes=len(values),
        full_survivors=sum(v['survival_rate'] for v in values), mean_dz=statistics.mean(v['dz_m'] for v in values),
        mean_dx=statistics.mean(v['dx_m'] for v in values),
        per_seed_per_level_dz=[[row['episodes'][f'stairs_L{level}']['dz_m'] for level in LEVELS] for row in rows],
    )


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
                with tempfile.TemporaryDirectory(prefix='.stage6a-v8c-sim-', dir=HERE) as tmp:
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
    historical_a = json.loads((HERE / 'v8_cmdcfg_suiteA.json').read_text())['runs']
    historical_ext = json.loads((HERE / 'v8_cmdcfg_suiteA_ext.json').read_text())['runs']
    historical_b = json.loads((HERE / 'v8_cmdcfg_suiteBC.json').read_text())['runs']
    summaries = {}
    for label, history in {
        'v6_off': 'v6_s1.0', 'v8_off': 'v8_s1.0', 'v8_cfg_step2_s1.3': 'v8_step2_s1.3',
        'v8_cfg_both_s1.3': 'v8_both_s1.3',
    }.items():
        flat = [({**historical_a, **historical_ext})[f'{history}/{seed}/2'] for seed in SEEDS]
        stairs = [historical_b[f'{STAIR_SUITE}/{history}/{seed}'] for seed in SEEDS]
        summaries[label] = dict(flat=flat_summary(flat), stairs=stairs_summary(stairs))
    for variant in VARIANTS:
        flat = [data['runs'][f'flat/{variant}/{seed}'] for seed in SEEDS]
        stairs = [data['runs'][f'stairs/{variant}/{seed}'] for seed in SEEDS]
        summaries[f'v8c_{variant}'] = dict(flat=flat_summary(flat), stairs=stairs_summary(stairs))
    flat_checks = {}
    for variant in VARIANTS:
        flat = summaries[f'v8c_{variant}']['flat']
        forward = flat['fwd_0.35']
        flat_checks[variant] = dict(
            mean_vx=forward['mean_vx'] is not None and forward['mean_vx'] >= .28,
            all_seeds_reach_0_25=forward['seeds_at_or_above_0_25'] == len(SEEDS),
            walk_turn_left_survival=flat['walk_turn_left']['full_survivors'] == len(SEEDS),
            walk_turn_right_survival=flat['walk_turn_right']['full_survivors'] == len(SEEDS),
        )
    stairs = summaries['v8c_cfg_step2_s1.3']['stairs']
    stairs_checks = dict(passes=stairs['passes'] >= 8, mean_dz=stairs['mean_dz'] >= .85)
    passed = (all(all(flat_checks[variant].values()) for variant in ('off', 'cfg_step2_s1.3'))
              and all(stairs_checks.values()))
    data.update(summary=summaries, complete=True, passed=passed,
                checks=dict(flat=flat_checks, stairs_cfg_step2_s1_3=stairs_checks),
                thresholds=dict(fwd_mean_vx_m_s=.28, fwd_each_seed_vx_m_s=.25, walk_turn_survivors=3,
                                stairs_passes=8, stairs_mean_dz_m=.85, stairs_episode_dz_m=.8))
    save(data)
    print(json.dumps(dict(passed=passed, checks=data['checks'], summary=summaries)), flush=True)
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
        raise SystemExit(suite())
