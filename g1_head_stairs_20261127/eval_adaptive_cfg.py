"""Calibrate and evaluate final-step command CFG from the delivered depth mask."""
import argparse
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
from unittest.mock import patch

import eval_v9b_paper_full as original

HERE = Path(__file__).resolve().parent
OUTPUT = HERE / 'ablation_adaptive_cfg_summary.json'
PROBE = HERE / 'ablation_adaptive_cfg_sensor_probe.json'
NAME = 'v9b_step2_adapt'


def worker():
    import isaacgym
    import torch
    import cmdcfg_v3
    from fit_head_stairs_v7 import FOV

    args = original.parse_args()
    probing = os.environ.get('G1_ADAPTIVE_SENSOR_PROBE') == '1'
    if probing:
        assert args.config == 'v9b_step2_s1.2'
    else:
        assert args.config == NAME
        thresholds = json.loads(PROBE.read_text())['calibration']
        lo, hi = thresholds['v_lo'], thresholds['v_hi']
        assert 0 <= lo < hi <= 1
    observations = []
    scales = []

    class AdaptiveTwoPassCmdCFGv3(cmdcfg_v3.TwoPassCmdCFGv3):
        def denoise(self, obs, noise_action, noise_state):
            latest = obs['depth_valid'][:, -1, 0]
            v = latest[..., FOV[0], FOV[1]].float().flatten(1).mean(dim=-1)
            observations.append(v.detach())
            if not probing:
                assert self.mode == 'cfg_step2' and self.guide_second and not self.guide_first
                self.adaptive_scale = (1.0 + 0.3 * (hi - v) / (hi - lo)).clamp(1.0, 1.3)[:, None, None]
                scales.append(self.adaptive_scale.detach().flatten())
            return super().denoise(obs, noise_action, noise_state)

        def _guided(self, obs, features, action, state, t):
            if probing:
                return super()._guided(obs, features, action, state, t)
            times = torch.cat((t, t))
            a, s, _ = self.model(obs, torch.cat((action, action)), torch.cat((state, state)),
                                 times, times, depth_condition=features)
            ac, au = a.chunk(2)
            sc, su = s.chunk(2)
            return au + self.adaptive_scale * (ac - au), su + self.adaptive_scale * (sc - su)

    save_json = original.paper.save_json

    def capture(path, result):
        if not observations:
            raise RuntimeError('No delivered depth masks sampled')
        result['depth_valid_samples'] = torch.cat(observations).cpu().tolist()
        if not probing:
            result['adaptive_scale_samples'] = torch.cat(scales).cpu().tolist()
        save_json(path, result)

    with patch.object(cmdcfg_v3, 'TwoPassCmdCFGv3', AdaptiveTwoPassCmdCFGv3):
        with patch.object(original.paper, 'save_json', capture):
            original.worker(args)


def stats(values):
    if not values:
        raise ValueError('Empty depth or scale sample')
    return dict(n=len(values), mean=original.paper.mean(values), min=min(values), max=max(values))


def probe():
    if PROBE.exists():
        return json.loads(PROBE.read_text())
    regimes, samples, jobs = {}, {}, {}
    for group in ('B_20ms_clean', 'C_20ms_mild15_8cm', 'C_20ms_stress35_15cm'):
        delay, depth, _ = original.STAIR_GROUPS[group]
        cases = (4, 5, 6)
        readings = []
        for seed in original.paper.SEEDS:
            original.paper.disk_check()
            with tempfile.TemporaryDirectory(prefix='.adaptive-probe-', dir=HERE) as tmp:
                receipt = Path(tmp) / 'batch.json'
                command = original.worker_command('v9b_step2_s1.2', seed, 'stairs', delay, depth, cases, receipt)
                command[3] = __file__
                command[command.index('--seconds') + 1] = '2'
                print(f'PROBE {depth}/{seed}', flush=True)
                subprocess.run(command, env=dict(os.environ, G1_ADAPTIVE_SENSOR_PROBE='1'),
                               check=True, timeout=480)
                result = json.loads(receipt.read_text())
                original.validate_batch(result, 'v9b_step2_s1.2', seed, 'stairs', delay, depth, cases)
                values = result['depth_valid_samples']
                readings.extend(values)
                jobs[f'{depth}/{seed}'] = stats(values)
        samples[depth] = readings
        regimes[depth] = stats(readings)
    clean = regimes['clean']['mean']
    mild = regimes['mild_holes_bias']['mean']
    severe = regimes['stairs_holes_bias']['mean']
    if not 0 <= severe < mild < clean <= 1:
        raise ValueError(f'Physical validity means are out of order: {regimes}')
    result = dict(checkpoint_sha256=original.PIN, seconds=2, levels=[4, 5, 6],
                  seeds=original.paper.SEEDS, active_fov_rows=[6, 48], active_fov_cols=[10, 86],
                  sampling='latest delivered frame at each student replan, including frame reuse',
                  per_run=jobs, regimes=regimes,
                  calibration=dict(v_lo=severe, v_hi=(clean + mild) / 2,
                                   rule='severe mean and midpoint of clean and mild means'))
    original.paper.save_json(PROBE, result)
    print(json.dumps(result), flush=True)
    return result


def suite():
    if OUTPUT.exists():
        raise FileExistsError(OUTPUT)
    calibration = probe()
    assert calibration['checkpoint_sha256'] == original.PIN
    with tempfile.TemporaryDirectory(prefix='.adaptive-suite-', dir=HERE) as tmp:
        work = Path(tmp) / 'summary.json'

        def command(*args):
            result = original_command(*args)
            result[3] = __file__
            return result

        original_command = original.worker_command
        with patch.object(original, 'worker_command', command):
            for name in ('B15', 'B20', 'C', 'A'):
                original.run_suite(argparse.Namespace(output=work, suite=name, configs=NAME))
        state = json.loads(work.read_text())
        state['sensor_probe'] = calibration
        for group in (*original.STAIR_GROUPS, 'A_20ms_flat'):
            flat = group == 'A_20ms_flat'
            batches = [run for key, run in state['runs'].items()
                       if key.startswith(NAME + '/' if flat else group + '/')]
            expected = len(original.paper.SEEDS) * (len(original.paper.PROFILE_BATCHES) if flat else 1)
            assert len(batches) == expected
            summary = state['summary'][group]
            summary['depth_valid'] = stats([v for run in batches for v in run['depth_valid_samples']])
            summary['adaptive_scale'] = stats([s for run in batches for s in run['adaptive_scale_samples']])
            lo, hi = calibration['calibration']['v_lo'], calibration['calibration']['v_hi']
            for run in batches:
                assert len(run['depth_valid_samples']) == len(run['adaptive_scale_samples'])
                for v, s in zip(run['depth_valid_samples'], run['adaptive_scale_samples']):
                    assert abs(s - min(1.3, max(1., 1. + .3 * (hi - v) / (hi - lo)))) < 2e-7
            if not flat:
                rows = [row for run in batches for row in run['episodes'].values()]
                summary[NAME].update(passes=sum(row['long_stair_pass'] for row in rows), episodes=len(rows),
                                     full_survivors=sum(row['survival_rate'] for row in rows),
                                     mean_dz_m=original.paper.mean([row['dz_m'] for row in rows]),
                                     mean_dx_m=original.paper.mean([row['dx_m'] for row in rows]))
        state.update(complete=True, adaptive_name=NAME,
                     scale_rule='clamp(1.0 + 0.3 * (v_hi - v) / (v_hi - v_lo), 1.0, 1.3)',
                     scale_application='final DDIM step t=49')
        original.paper.disk_check()
        original.paper.save_json(OUTPUT, state)


if __name__ == '__main__':
    original.CONFIGS[NAME] = original.paper.Config('v8d', 'cfg_step2', 1.3)
    if sys.argv[1:] and sys.argv[1] == 'worker':
        worker()
    else:
        with original.exclusive(Path(original.paper.__file__)):
            suite()
