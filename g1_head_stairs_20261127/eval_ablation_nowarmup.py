"""Run the original offline gates and the matched second flat batch."""
import argparse
import fcntl
import json
from pathlib import Path
import statistics
import subprocess
import sys
import tempfile
from unittest.mock import patch

from eval_v8c_closed_loop import flat_summary

HERE = Path(__file__).resolve().parent
WEIGHTS = HERE / 'stairs_v8d_nowarmup_weights'
OUTPUT = HERE / 'ablation_nowarmup_summary.json'
VARIANTS = ('off', 'cfg_step2_s1.3')
SEEDS = (501, 502, 503)
PROFILES = ['fwd_0.35', 'walk_turn_left', 'walk_turn_right']


def finished_weights():
    from checkpoint_io import file_sha256

    marker = json.loads((WEIGHTS / 'completed.json').read_text())
    assert (marker['optimizer_steps'], marker['phase1_steps'], marker['phase2_steps']) == (2400, 0, 2400)
    checkpoint, manifest = WEIGHTS / 'student_final.pt', WEIGHTS / 'training_manifest.json'
    for path, key in ((checkpoint, 'checkpoint_sha256'), (manifest, 'manifest_sha256')):
        assert file_sha256(path) == marker[key]
    return checkpoint, manifest, marker['checkpoint_sha256']


def worker(variant, seed, output):
    import isaacgym
    import eval_stairs_v8d_cmdcfg as gates
    import eval_v8d_closed_loop as closed
    import eval_v8_cmdcfg_paper as paper

    def save(path, result):
        result['options']['model'] = 'v8d_nowarmup'
        original_save(path, result)

    original_save = paper.save_json
    with patch.object(gates, 'finished_weights', finished_weights), patch.object(paper, 'save_json', save):
        closed.worker(argparse.Namespace(terrain='flat', seed=seed, variant=variant,
                                         num_envs=len(PROFILES), output=output))


def historical_forward():
    comparison = {}
    for name in ('v8c', 'v8d'):
        path = HERE / f'stairs_{name}_cmdcfg_weights/closed_loop_regression.json'
        old = json.loads(path.read_text())
        for mode in VARIANTS:
            key = f'v8c_{mode}' if name == 'v8c' else mode
            metric = old['summary'][key]['flat']['fwd_0.35']
            rmses = [old['runs'][f'flat/{mode}/{seed}']['episodes']['fwd_0.35']['vx_rmse_m_s']
                     for seed in SEEDS]
            valid = [value for value in rmses if value is not None]
            comparison[f'{name}/{mode}'] = dict(source=str(path), mean_vx=metric['mean_vx'],
                                               active_vx_rmse_by_seed=rmses,
                                               active_vx_rmse=statistics.mean(valid) if valid else None)
    return comparison


def suite():
    import eval_stairs_v8d_cmdcfg as gates

    if OUTPUT.exists():
        raise FileExistsError(OUTPUT)
    checkpoint, manifest, pin = finished_weights()
    protocol = json.loads(manifest.read_text())
    offline = {}

    def capture(path, data):
        offline['gate4' if path == gates.GATE else 'gate4b'] = data

    with patch.object(gates, 'finished_weights', finished_weights), patch.object(gates, 'save_json', capture):
        gates.check_disk(HERE)
        gates.knee_lift()
        gates.standing_breakaway()
    gate4, gate4b = offline['gate4'], offline['gate4b']
    gate4b.update(zero_vs_null=gate4['zero_conditioned_vs_null_action_max_abs'],
                  null_error=gate4['null_command_max_abs'])
    runs, summaries = {}, {}
    for variant in VARIANTS:
        batches = []
        for seed in SEEDS:
            gates.check_disk(HERE)
            with tempfile.TemporaryDirectory(prefix='.nowarmup-sim-', dir=HERE) as tmp:
                receipt = Path(tmp) / 'batch.json'
                subprocess.run([sys.executable, '-B', '-u', __file__, variant, str(seed), str(receipt)],
                               check=True, timeout=480)
                result = json.loads(receipt.read_text())
                assert result['seed'] == seed and result['depth'] == 'clean'
                assert result['policy_hz'] == 50 and result['checkpoint_sha256'] == pin
                assert result['delay_requested_ms'] == result['delay_applied_ms'] == 20
                assert set(result['episodes']) == set(PROFILES)
                runs[f'{variant}/{seed}'] = result
                batches.append(result)
        summaries[variant] = flat_summary(batches)
        for profile in PROFILES:
            rmse = [result['episodes'][profile]['vx_rmse_m_s'] for result in batches]
            valid = [value for value in rmse if value is not None]
            summaries[variant][profile].update(active_vx_rmse_by_seed=rmse,
                                               active_vx_rmse=statistics.mean(valid) if valid else None)
    for gate in (gate4, gate4b):
        gate['checkpoint_sha256'] = gate.pop('v8d_sha256')
    gate4b['breakaway_l2_rad']['v8d_nowarmup_off'] = gate4b['breakaway_l2_rad'].pop('v8d_off')
    gate4b['actions_by_seed_rad']['v8d_nowarmup'] = gate4b['actions_by_seed_rad'].pop('v8d')
    for key in ('cosine_v8d_cond_minus_null_vs_v6_breakaway', 'v8d_cond_minus_null_legs_rad'):
        gate4b[key.replace('v8d', 'nowarmup')] = gate4b.pop(key)
    result = dict(complete=True, checkpoint=str(checkpoint), checkpoint_sha256=pin,
                  evaluator_sha256=gates.file_sha256(__file__), **offline,
                  initialization_parity=protocol['initialization_max_abs'], standing_probe=protocol['standing_probe'],
                  closed_loop=dict(seeds=SEEDS, profiles=PROFILES, seconds=10., delay_substeps=4,
                                   runs=runs, flat_summary=summaries, historical_forward=historical_forward()))
    gates.check_disk(HERE)
    with OUTPUT.open('x') as stream:
        json.dump(result, stream, indent=2, allow_nan=False)
        stream.write('\n')


if __name__ == '__main__':
    if len(sys.argv) == 4:
        worker(sys.argv[1], int(sys.argv[2]), Path(sys.argv[3]))
    else:
        with (HERE / 'eval_v8_cmdcfg_paper.py').open('rb') as lock:
            fcntl.flock(lock, fcntl.LOCK_EX)
            suite()
