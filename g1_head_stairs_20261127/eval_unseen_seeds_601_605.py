"""Locked 20 ms simulation evaluation on seeds 601–605."""
import json
import math
from pathlib import Path
import signal
import statistics
import subprocess
import sys
import tempfile
import time
from types import SimpleNamespace
from unittest.mock import patch

import eval_v8_cmdcfg_paper as paper
import eval_v8d_paper_full as v8d
import eval_v9_paper_full as v9
import eval_v9b_paper_full as v9b

HERE = Path(__file__).resolve().parent
OUTPUT = HERE / 'ablation_unseen_seeds_601_605_summary.json'
SEEDS = (601, 602, 603, 604, 605)
DELAY = 4
BASE, V9_OFF, V9, V9B_OFF, V9B = (
    'v8d_step2_s1.3', 'v9_off', 'v9_step2_s1.2', 'v9b_off', 'v9b_step2_s1.3',
)
MODULES = {BASE: v8d, V9_OFF: v9, V9: v9, V9B_OFF: v9b, V9B: v9b}
PINS = {
    v8d: 'f1b03cf84d354bd4592411ce842fe4b1cfb453d839f54641953ef710a8fd3ab1',
    v9: '0096e11ec0e9c078c14f5eb95002b3307e281a7f160a9bd0bf1ea6278924c248',
    v9b: '17dbd758fc13589870e3f0b8d55936da3a385b7168b2099ffdeb5417a357a56c',
}
ALL = tuple(MODULES)
CLEAN, STRESS, MILD, FLAT = (
    'B_20ms_clean', 'C_20ms_stress35_15cm', 'C_20ms_mild15_8cm', 'A_20ms_flat',
)
SUITES = {
    CLEAN: ('clean', ((4, 5, 6, 7),), ALL),
    STRESS: ('stairs_holes_bias', ((4, 5, 6),), ALL),
    MILD: ('mild_holes_bias', ((4, 5, 6),), (V9, V9B_OFF, V9B)),
    FLAT: ('clean', tuple(paper.PROFILE_BATCHES), (BASE, V9, V9B_OFF, V9B)),
}
PAIRS = ((V9B, V9B_OFF), (V9, BASE), (V9B, BASE), (V9, V9_OFF))


def jobs():
    for suite, (depth, groups, configs) in SUITES.items():
        for seed in SEEDS:
            for index, cases in enumerate(groups, 1):
                for config in configs:
                    key = f'{suite}/{seed}/{index}/{config}'
                    yield key, (suite, config, seed, depth, cases)


def provenance():
    result = {}
    for mod, expected in PINS.items():
        marker = json.loads((mod.WEIGHTS / 'completed.json').read_text())
        digest = paper.sha256(mod.MANIFEST)
        if (mod.PIN != expected or marker['checkpoint_sha256'] != expected
                or paper.sha256(mod.CHECKPOINT) != expected
                or marker['manifest_sha256'] != digest):
            raise ValueError(f'Checkpoint or manifest pin mismatch for {mod.WEIGHTS}')
        result[mod.WEIGHTS.name] = dict(checkpoint=str(mod.CHECKPOINT), sha256=expected,
                                       manifest_sha256=digest, weights='ema')
    sources = [__file__, paper.__file__, v8d.__file__, v9.__file__, v9b.__file__,
               HERE / 'cmdcfg_v3.py', HERE / 'eval_v8_step2_and_stairs.py']
    return dict(checkpoints=result, source_sha256={Path(p).name: paper.sha256(p) for p in sources})


def worker(job, receipt):
    suite, config, seed, depth, cases = job
    mode = 'flat' if suite == FLAT else 'stairs'
    args = SimpleNamespace(mode=mode, config=config, seed=seed, depth=depth, num_envs=len(cases),
                           delay_substeps=DELAY, seconds=10., vx=.45, output=receipt,
                           profiles=cases if mode == 'flat' else None,
                           levels=cases if mode == 'stairs' else None)
    mod = MODULES[config]
    # Keep all worker-generated simulator scratch under the parent-owned directory.
    def scratch_dir(*args, **kwargs):
        kwargs['dir'] = receipt.parent
        return tempfile.TemporaryDirectory(*args, **kwargs)
    with patch.object(mod, 'tempfile', SimpleNamespace(TemporaryDirectory=scratch_dir)):
        mod.worker(args)


def validate(result, job):
    suite, config, seed, depth, cases = job
    mod = MODULES[config]
    mod.validate_batch(result, config, seed, 'flat' if suite == FLAT else 'stairs',
                       DELAY, depth, cases)
    if suite != FLAT:
        for row in result['episodes'].values():
            digest = row['terrain_geometry_sha256']
            if (len(digest) != 64 or any(c not in '0123456789abcdef' for c in digest)
                    or row['long_stair_pass'] != mod.long_stair_pass(row)):
                raise ValueError(f'Invalid terrain hash or stair pass in {job}')


def wilson(k, n):
    z = statistics.NormalDist().inv_cdf(.975)
    p = k / n
    denom = 1 + z*z/n
    center = (p + z*z/(2*n)) / denom
    radius = z*math.sqrt(p*(1-p)/n + z*z/(4*n*n)) / denom
    return [0. if k == 0 else center-radius, 1. if k == n else center+radius]


def stair_summary(rows):
    n = len(rows)
    k = sum(row['long_stair_pass'] for row in rows)
    survived = sum(row['survival_rate'] == 1 for row in rows)
    return dict(passes=k, episodes=n, pass_rate=k/n, wilson_95_ci=wilson(k, n),
                survivals=survived, survival_rate=survived/n,
                mean_dz_m=statistics.mean(row['dz_m'] for row in rows),
                std_dz_m=statistics.stdev(row['dz_m'] for row in rows),
                mean_dx_m=statistics.mean(row['dx_m'] for row in rows))


def flat_summary(rows):
    score = paper.screen_rank(rows)
    metrics = paper.overall(rows)
    return dict(episodes=len(rows), **{key: score[key] for key in
                ('survivors', 'mean_cost', 'tracking_cost', 'stop_cost')},
                **{key: metrics[key] for key in ('vx_rmse_m_s', 'yaw_rmse_rad_s', 'stop_speed_m_s')},
                rise_time_s=paper.mean([row['rise_time_s'] for row in rows]),
                hard_guard_count_mean=metrics['hard_guard_count'])


def paired(left, right):
    if not left or not right:
        return dict(status='not_evaluated', matched_episodes=0, wins=None, losses=None, ties=None,
                    both_pass=None, both_fail=None, mcnemar_p=None)
    if left.keys() != right.keys():
        raise ValueError('Paired configurations have different episode keys')
    wins = losses = both_pass = both_fail = 0
    for key, a in left.items():
        b = right[key]
        if a['terrain_geometry_sha256'] != b['terrain_geometry_sha256']:
            raise ValueError(f'Terrain geometry mismatch for {key}')
        a_pass, b_pass = a['long_stair_pass'], b['long_stair_pass']
        wins += a_pass and not b_pass
        losses += b_pass and not a_pass
        both_pass += a_pass and b_pass
        both_fail += not a_pass and not b_pass
    discordant = wins + losses
    p = min(1., 2 * sum(math.comb(discordant, k) for k in range(min(wins, losses)+1))
            / 2**discordant)
    return dict(status='verified', matched_episodes=len(left), wins=wins, losses=losses,
                ties=both_pass+both_fail, both_pass=both_pass, both_fail=both_fail,
                mcnemar_p=p)


def summarize(runs):
    episodes = {suite: {config: {} for config in spec[2]} for suite, spec in SUITES.items()}
    for key, (suite, config, seed, _, _) in jobs():
        for name, row in runs[key]['episodes'].items():
            case = name if suite == FLAT else row['level']
            rows = episodes[suite][config]
            match_key = (suite, seed, case)
            if match_key in rows:
                raise ValueError(f'Duplicate episode {match_key}')
            rows[match_key] = row
    summary = {}
    for suite, (_, groups, _) in SUITES.items():
        summary[suite] = {}
        for config, rows in episodes[suite].items():
            if len(rows) != len(SEEDS) * sum(map(len, groups)):
                raise ValueError(f'Incorrect episode count for {suite}/{config}')
            aggregate = flat_summary if suite == FLAT else stair_summary
            summary[suite][config] = aggregate(list(rows.values()))
    matches = {suite: {} for suite in (CLEAN, STRESS, MILD, 'pooled_stairs')}
    for a, b in PAIRS:
        name = f'{a} vs {b}'
        pooled_a, pooled_b = {}, {}
        included = []
        for suite in (CLEAN, STRESS, MILD):
            left, right = (episodes[suite].get(config, {}) for config in (a, b))
            matches[suite][name] = paired(left, right)
            if left and right:
                included.append(suite)
                pooled_a.update(left)
                pooled_b.update(right)
        matches['pooled_stairs'][name] = dict(paired(pooled_a, pooled_b), suites=included)
    summary['matched_pairs'] = matches
    return summary


def print_tables(summary):
    for suite in (CLEAN, STRESS, MILD, FLAT):
        print(f'\n{suite}')
        rows = summary[suite]
        keys = tuple(next(iter(rows.values())))
        print('config\t' + '\t'.join(keys))
        for config, row in rows.items():
            print(config + '\t' + '\t'.join(json.dumps(row[key]) for key in keys))
    for suite, rows in summary['matched_pairs'].items():
        print(f'\nMatched stair pass: {suite}')
        print('comparison\tmatched\twins\tlosses\tties\tMcNemar p')
        for comparison, row in rows.items():
            print(comparison + '\t' + '\t'.join(str(row[key]) for key in
                  ('matched_episodes', 'wins', 'losses', 'ties', 'mcnemar_p')))


def gpu_idle():
    apps = subprocess.check_output(
        ['nvidia-smi', '--query-compute-apps=pid', '--format=csv,noheader,nounits'], text=True)
    if apps.strip():
        raise RuntimeError(f'GPU has active compute processes: {apps.strip()}')


def run():
    planned = dict(jobs())
    if len(planned) != 105:
        raise ValueError('Expected 105 locked batches')
    for suite in (CLEAN, STRESS, MILD):
        depth, (cases,), _ = SUITES[suite]
        if any(mod.STAIR_GROUPS[suite] != (DELAY, depth, cases) for mod in PINS):
            raise ValueError(f'Paper stair protocol mismatch for {suite}')
    disk_before = paper.disk_check()
    stamp = provenance()
    header = dict(seeds=list(SEEDS), delay_substeps=DELAY, delay_applied_ms=20, seconds=10,
                  stair_vx_m_s=.45, stair_pass_rule='full survival and dz_m >= 0.80',
                  std_dz_definition='sample standard deviation', flat_cost_rule=paper.SCREEN_RULE,
                  suites=json.loads(json.dumps(SUITES)), provenance=stamp, total_batches=len(planned))
    if OUTPUT.exists():
        state = json.loads(OUTPUT.read_text())
        if any(state.get(key) != value for key, value in header.items()):
            raise ValueError('Resume requires identical protocol and provenance')
    else:
        state = dict(header, runs={}, complete=False, disk_free_before_bytes=disk_before)
        paper.save_json(OUTPUT, state)
    runs = state['runs']
    if not runs.keys() <= planned.keys() or (state['complete'] and runs.keys() != planned.keys()):
        raise ValueError('Unexpected saved batch keys')
    for key, result in runs.items():
        validate(result, planned[key])
    print(f'Verified {len(runs)}/{len(planned)} checkpointed batches', flush=True)
    if not state['complete']:
        with tempfile.TemporaryDirectory(prefix='.unseen-601-605-', dir=HERE) as temp:
            scratch = Path(temp)
            receipt = scratch / 'batch.json'
            log_path = scratch / 'worker.log'
            for key, job in planned.items():
                if key in runs:
                    continue
                paper.disk_check()
                gpu_idle()
                print(f'START {len(runs)+1}/{len(planned)} {key}', flush=True)
                t0 = time.monotonic()
                command = [sys.executable, '-Bu', __file__, '--worker', key, str(receipt)]
                with log_path.open('w') as log:
                    try:
                        subprocess.run(command, cwd=HERE, stdout=log, stderr=subprocess.STDOUT,
                                       timeout=480, check=True)
                    except (subprocess.TimeoutExpired, subprocess.CalledProcessError):
                        print(log_path.read_text(errors='replace')[-12000:], flush=True)
                        raise
                result = json.loads(receipt.read_text())
                validate(result, job)
                runs[key] = result
                paper.disk_check()
                paper.save_json(OUTPUT, state)
                receipt.unlink()
                log_path.unlink()
                print(f'DONE {len(runs)}/{len(planned)} {key} {time.monotonic()-t0:.1f}s', flush=True)
        if provenance() != stamp or runs.keys() != planned.keys():
            raise ValueError('Evaluation provenance changed or batches are missing')
        state.update(summary=summarize(runs), complete=True, disk_free_after_bytes=paper.disk_check())
        paper.save_json(OUTPUT, state)
    if summarize(runs) != state['summary']:
        raise ValueError('Saved summary does not match the verified episodes')
    print_tables(state['summary'])
    print(f'\nVERIFIED complete=true {OUTPUT}', flush=True)


def interrupted(signum, frame):
    raise KeyboardInterrupt(f'Signal {signum}')


if __name__ == '__main__':
    if len(sys.argv) == 4 and sys.argv[1] == '--worker':
        worker(dict(jobs())[sys.argv[2]], Path(sys.argv[3]))
    elif len(sys.argv) == 1:
        signal.signal(signal.SIGTERM, interrupted)
        with v9b.exclusive(Path(paper.__file__)):
            run()
    else:
        raise SystemExit('Run without arguments to evaluate or resume.')
