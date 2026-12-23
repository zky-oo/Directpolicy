"""Closed-loop evaluator for cfg_step2, gentle cfg_both, and 3-seed long stairs (Suites B/C)."""
import argparse
import hashlib
import json
import math
import shutil
import subprocess
import sys
import tempfile
import time
from argparse import Namespace
from pathlib import Path

import isaacgym
import numpy as np
import torch

HERE = Path(__file__).resolve().parent
ROOT = Path('/var/tmp/g1_reference_continuity_20261121')
NORM = Path('/var/tmp/g1_hardware_dp_20261123/normalizer.json')


def patch_modules():
    import cmdcfg_policy
    import eval_v7_cfg_ab
    from policy import HORIZON

    if 'mild_holes_bias' not in eval_v7_cfg_ab.CORRUPTION:
        eval_v7_cfg_ab.CORRUPTION['mild_holes_bias'] = dict(
            holes=0.15, bias_m=0.08, dy_px=0, noise_sigma=0.015
        )

    class TwoPassCmdCFGWithStep2(torch.nn.Module):
        """DDIM t=99 -> t=49 supporting off, cfg_step1, cfg_step2, and cfg_both."""
        def __init__(self, model, diffusion, mode='off', scale=1.0):
            super().__init__()
            if mode not in ('off', 'cfg_step1', 'cfg_step2', 'cfg_both') or not math.isfinite(scale) or scale < 0:
                raise ValueError(f'Invalid command CFG mode or scale: {mode}, {scale}')
            if diffusion.num_steps != 100 or diffusion.alpha_bar[99].item() != 0.0:
                raise ValueError('Command CFG requires the 100-step zero-SNR schedule')
            self.model, self.mode, self.scale = model, mode, float(scale)
            self.register_buffer('high', torch.full((1, HORIZON), 99, dtype=torch.long))
            self.register_buffer('middle', torch.full((1, HORIZON), 49, dtype=torch.long))
            alpha = diffusion.alpha_bar[49].item()
            self.clean_scale = alpha ** 0.5
            self.noise_scale = (1.0 - alpha) ** 0.5

        def _paired(self, obs):
            paired = {key: torch.cat((obs[key], obs[key])) for key in (
                'state', 'base_velocity_valid', 'command', 'upper_reference', 'depth_age')}
            paired['command_valid'] = torch.cat((
                torch.ones_like(obs['base_velocity_valid'], dtype=torch.bool),
                torch.zeros_like(obs['base_velocity_valid'], dtype=torch.bool),
            ))
            return paired

        def _guided(self, obs_pair, feat_pair, action, state, t):
            a, s, _ = self.model(obs_pair, torch.cat((action, action)), torch.cat((state, state)),
                                 t, t, depth_condition=feat_pair)
            ac, au = a.chunk(2)
            sc, su = s.chunk(2)
            return au + self.scale * (ac - au), su + self.scale * (sc - su)

        def denoise(self, obs, noise_action, noise_state):
            features = self.model.encode_depth(obs)
            high = self.high.expand_as(noise_action[..., 0])
            middle = self.middle.expand_as(high)
            paired = None
            pair_features = None

            if self.mode in ('off', 'cfg_step2'):
                a, s, _ = self.model(obs, noise_action, noise_state, high, high, depth_condition=features)
            else:
                paired = self._paired(obs)
                pair_features = torch.cat((features, features))
                a, s = self._guided(paired, pair_features, noise_action, noise_state, torch.cat((high, high)))

            action = a * self.clean_scale + noise_action * self.noise_scale
            state = s * self.clean_scale + noise_state * self.noise_scale

            if self.mode in ('cfg_both', 'cfg_step2'):
                if paired is None:
                    paired = self._paired(obs)
                    pair_features = torch.cat((features, features))
                return self._guided(paired, pair_features, action, state, torch.cat((middle, middle)))

            a, s, _ = self.model(obs, action, state, middle, middle, depth_condition=features)
            return a, s

    cmdcfg_policy.TwoPassCmdCFG = TwoPassCmdCFGWithStep2
    return TwoPassCmdCFGWithStep2


def disk_check(min_gib=6.0):
    free = shutil.disk_usage('/var/tmp').free
    if free < min_gib * (1024 ** 3):
        raise RuntimeError(f'/var/tmp low disk space: {free / 1024**3:.2f} GiB')
    return free


def save_json(path, data):
    path = Path(path)
    with tempfile.NamedTemporaryFile(mode='w', dir=path.parent, prefix=f'.{path.name}.',
                                     suffix='.tmp', delete=False) as f:
        tmp = Path(f.name)
        json.dump(data, f, indent=2, allow_nan=False)
        f.write('\n')
        f.flush()
    tmp.replace(path)


SCREEN_CONFIGS = {
    'v8_step2_s1.3': ('v8', 'cfg_step2', 1.3),
    'v8_step2_s1.5': ('v8', 'cfg_step2', 1.5),
    'v8_step2_s1.8': ('v8', 'cfg_step2', 1.8),
    'v8_step2_s2.2': ('v8', 'cfg_step2', 2.2),
    'v8_both_s1.3':  ('v8', 'cfg_both',  1.3),
    'v8_both_s1.5':  ('v8', 'cfg_both',  1.5),
}

ALL_CONFIGS = {
    **SCREEN_CONFIGS,
    'teacher':       ('teacher', 'off', 1.0),
    'v6_s1.0':       ('v6',      'off', 1.0),
    'v8_s1.0':       ('v8',      'off', 1.0),
    'v8_step1_s1.5': ('v8', 'cfg_step1', 1.5),
    'v8_step1_s2.0': ('v8', 'cfg_step1', 2.0),
    'v8_step1_s2.5': ('v8', 'cfg_step1', 2.5),
    'v8_step1_s3.0': ('v8', 'cfg_step1', 3.0),
    'v8_both_s2.0':  ('v8', 'cfg_both',  2.0),
    'v8_cg_coh_0.5': ('v8', 'off',       1.0, 'coherent', 0.5),
}


def resolve_cfg(name):
    import eval_v8_cmdcfg_paper as ep
    spec = ALL_CONFIGS[name]
    if len(spec) == 3:
        m, cm, cs = spec
        return ep.Config(m, cm, cs, 'standard', 0.0)
    m, cm, cs, gm, gs = spec
    return ep.Config(m, cm, cs, gm, gs)


def cmd_self_test():
    TwoPassStep2 = patch_modules()
    from cmdcfg_policy import load_cmdcfg_policy, with_command_valid
    from policy import ACTION_DIM, CONTINUOUS_DIM, HORIZON
    import h5py, glob

    ckpt = HERE / 'stairs_v8_cmdcfg_weights/student_final.pt'
    man = HERE / 'stairs_v8_cmdcfg_weights/training_manifest.json'
    model, diff, _ = load_cmdcfg_policy(ckpt, NORM, 'cuda:0', man)
    norm = json.loads(NORM.read_text())['fields']
    pose = np.asarray(json.loads((ROOT / 'reference_pose.json').read_text())['pose_rad'], np.float32)

    s_off = TwoPassStep2(model, diff, 'off', 1.0).to('cuda:0').eval()
    s_st2_1 = TwoPassStep2(model, diff, 'cfg_step2', 1.0).to('cuda:0').eval()
    s_st2_2 = TwoPassStep2(model, diff, 'cfg_step2', 2.0).to('cuda:0').eval()

    # 1. Random fixture + real dataset window from flat_turn_dly_71101
    h5p = sorted(glob.glob(str(HERE / 'flat_turn_dly_71101/*.h5')))[0]
    with h5py.File(h5p, 'r') as f:
        st_raw = f['state'][190:200]
        cm_raw = f['command'][190:200, :3]
        vv_raw = f['base_lin_vel_valid'][190:200]
        di = f['depth_selected_indices'][199]
        da = f['depth_selected_age'][199]
        dep = f['depth'][di].astype(np.float32) * 1e-3
        msk = f['depth_valid'][di].astype(np.float32)

    st_n = (st_raw - np.asarray(norm['state']['mean'], np.float32)) / np.asarray(norm['state']['std'], np.float32)
    cm_n = (cm_raw - np.asarray(norm['command']['mean'], np.float32)[:3]) / np.asarray(norm['command']['std'], np.float32)[:3]
    ref = np.zeros((10, 15), np.float32)
    ref[:, :14] = pose; ref[:, 14] = 1.0
    d_n = np.where(msk > 0.5, (dep - 1.05) / 0.95, 1.0).astype(np.float32)

    real_obs = dict(
        state=torch.from_numpy(st_n)[None].cuda(),
        base_velocity_valid=torch.from_numpy(vv_raw.astype(np.float32))[None].cuda(),
        command=torch.from_numpy(cm_n)[None].cuda(),
        upper_reference=torch.from_numpy(ref)[None].cuda(),
        depth=torch.from_numpy(d_n[:, None])[None].cuda(),
        depth_valid=torch.from_numpy(msk[:, None])[None].cuda(),
        depth_age=torch.from_numpy(da.astype(np.float32))[None].cuda(),
        command_valid=torch.ones((1, 10), dtype=torch.bool, device='cuda:0'),
    )
    gen = torch.Generator(device='cuda:0').manual_seed(12345)
    za = torch.randn((1, HORIZON, ACTION_DIM), device='cuda:0', generator=gen)
    zs = torch.randn((1, HORIZON, CONTINUOUS_DIM), device='cuda:0', generator=gen)

    with torch.no_grad():
        a_off, st_off = s_off.denoise(real_obs, za, zs)
        a_1, st_1 = s_st2_1.denoise(real_obs, za, zs)
        err_1 = float(torch.max(torch.abs(a_off - a_1)).item())

        # Independent two-branch reference for cfg_step2, s=2.0
        feat = model.encode_depth(real_obs)
        high = torch.full((1, HORIZON), 99, dtype=torch.long, device='cuda:0')
        mid = torch.full((1, HORIZON), 49, dtype=torch.long, device='cuda:0')
        a_h, s_h, _ = model(real_obs, za, zs, high, high, depth_condition=feat)
        a49 = a_h * s_st2_2.clean_scale + za * s_st2_2.noise_scale
        s49 = s_h * s_st2_2.clean_scale + zs * s_st2_2.noise_scale
        ac, sc, _ = model(with_command_valid(real_obs, True), a49, s49, mid, mid, depth_condition=feat)
        au, su, _ = model(with_command_valid(real_obs, False), a49, s49, mid, mid, depth_condition=feat)
        a_ref2 = au + 2.0 * (ac - au)
        s_ref2 = su + 2.0 * (sc - su)
        a_2, st_2 = s_st2_2.denoise(real_obs, za, zs)
        err_2 = float(max(torch.max(torch.abs(a_ref2 - a_2)).item(), torch.max(torch.abs(s_ref2 - st_2)).item()))

        # Also test random fixture
        rnd_obs = {
            'state': torch.randn((1, 10, 114), device='cuda:0', generator=gen),
            'base_velocity_valid': torch.zeros((1, 10), device='cuda:0'),
            'command': torch.randn((1, 10, 3), device='cuda:0', generator=gen),
            'upper_reference': real_obs['upper_reference'],
            'depth': torch.randn((1, 4, 1, 54, 96), device='cuda:0', generator=gen),
            'depth_valid': (torch.rand((1, 4, 1, 54, 96), device='cuda:0', generator=gen) > 0.3).float(),
            'depth_age': real_obs['depth_age'],
            'command_valid': torch.ones((1, 10), dtype=torch.bool, device='cuda:0'),
        }
        a_r0, _ = s_off.denoise(rnd_obs, za, zs)
        a_r1, _ = s_st2_1.denoise(rnd_obs, za, zs)
        err_rnd = float(torch.max(torch.abs(a_r0 - a_r1)).item())

    print(json.dumps(dict(
        event='self_test_passed',
        real_step2_s1_vs_off_max_err=err_1,
        real_step2_s2_vs_twobranch_max_err=err_2,
        random_step2_s1_vs_off_max_err=err_rnd,
    ), indent=2))
    assert err_1 < 1e-5 and err_2 < 1e-5 and err_rnd < 1e-5


def cmd_worker(args):
    patch_modules()
    import eval_v8_cmdcfg_paper as ep
    cfg = resolve_cfg(args.config)
    ns = Namespace(
        mode=args.run_mode,
        seed=args.seed,
        delay_substeps=args.delay_substeps,
        depth=args.depth,
        seconds=args.seconds,
        profiles=args.profiles.split(',') if args.profiles else None,
        levels=list(map(int, args.levels.split(','))) if args.levels else None,
        vx=args.vx,
    )
    disk_check()
    with tempfile.TemporaryDirectory(prefix='v8-step2-ep-', dir=HERE) as tmp:
        res = ep.run_batch(ns, cfg, Path(tmp))
    save_json(args.output, res)


def invoke_worker(run_mode, config_name, seed, delay_substeps, depth, seconds, profiles=None, levels=None, vx=0.45):
    disk_check()
    with tempfile.TemporaryDirectory(prefix='v8-step2-run-', dir=HERE) as tmp:
        out = Path(tmp) / 'batch.json'
        log = Path(tmp) / 'batch.log'
        cmd = [
            sys.executable, '-B', str(Path(__file__)), 'worker',
            '--run-mode', run_mode, '--config', config_name,
            '--seed', str(seed), '--delay-substeps', str(delay_substeps),
            '--depth', depth, '--seconds', str(seconds), '--vx', str(vx),
            '--output', str(out),
        ]
        if profiles:
            cmd += ['--profiles', ','.join(profiles)]
        if levels:
            cmd += ['--levels', ','.join(map(str, levels))]
        t0 = time.monotonic()
        with log.open('w+') as f:
            st = subprocess.run(cmd, stdout=f, stderr=subprocess.STDOUT, timeout=480)
        if st.returncode != 0:
            raise RuntimeError(f'Worker failed {config_name}/{seed}: rc={st.returncode}\n' + log.read_text()[-4000:])
        res = json.loads(out.read_text())
        res['elapsed_s'] = time.monotonic() - t0
        return res


def run_flat_suite(out_path, config_names, seeds):
    import eval_v8_cmdcfg_paper as ep
    if out_path.exists():
        state = json.loads(out_path.read_text())
    else:
        state = dict(complete=False, runs={}, configs={}, seeds=list(seeds))
    for cname in config_names:
        state['configs'][cname] = list(ALL_CONFIGS[cname])
        for seed in seeds:
            for bi, profiles in enumerate(ep.PROFILE_BATCHES, start=1):
                key = f'{cname}/{seed}/{bi}'
                if key in state['runs']:
                    continue
                print(f'START {key}', flush=True)
                res = invoke_worker('flat', cname, seed, 4, 'clean', 10.0, profiles=profiles)
                state['runs'][key] = res
                save_json(out_path, state)
                print(f'DONE {key} ({res["elapsed_s"]:.1f}s)', flush=True)
    state['summary'] = {c: ep.aggregate(state['runs'], c, seeds) for c in config_names}
    state['complete'] = True
    state['disk_free_bytes'] = disk_check()
    save_json(out_path, state)
    print(f'SAVED {out_path}', flush=True)


def aggregate_stairs(runs, cname, seeds, levels, tag):
    eps = []
    for s in seeds:
        key = f'{tag}/{cname}/{s}'
        if key not in runs:
            continue
        r = runs[key]
        for lv in levels:
            eps.append(r['episodes'][f'stairs_L{lv}'])
    if not eps:
        return None
    dz = [e['dz_m'] for e in eps]
    dx = [e['dx_m'] for e in eps]
    surv = [e['survival_rate'] for e in eps]
    passed = [int(e['survival_rate'] == 1 and e['dz_m'] >= 0.8) for e in eps]
    vxs = [e['vx_actual_mean'] for e in eps if e.get('vx_actual_mean') is not None]
    guards = [e['hard_guard_count'] for e in eps]
    pms = [e['plan_ms_mean'] for e in eps if e.get('plan_ms_mean') is not None]
    return dict(
        n=len(eps),
        pass_count=sum(passed),
        pass_rate=sum(passed) / len(eps),
        survival_rate=sum(surv) / len(eps),
        dz_mean=float(np.mean(dz)),
        dz_std=float(np.std(dz, ddof=1)) if len(dz) > 1 else 0.0,
        dx_mean=float(np.mean(dx)),
        vx_mean=float(np.mean(vxs)) if vxs else None,
        guards_mean=float(np.mean(guards)),
        plan_ms_mean=float(np.mean(pms)) if pms else None,
        per_level={f'L{lv}': [round(e['dz_m'], 3) for e in eps if e['profile'] == f'stairs_L{lv}'] for lv in levels},
    )


def run_stairs_suites(out_path, best_step2_list, best_both, best_cfg_single):
    seeds = (501, 502, 503)
    if out_path.exists():
        state = json.loads(out_path.read_text())
    else:
        state = dict(complete=False, runs={}, meta=dict(best_step2=best_step2_list, best_both=best_both, best_cfg=best_cfg_single))

    jobs = []
    # Suite B - 15ms (delay=3), L4..L7
    b15_cfgs = ['teacher', 'v6_s1.0', 'v8_s1.0', *best_step2_list, best_both, 'v8_cg_coh_0.5']
    for c in b15_cfgs:
        for s in seeds:
            jobs.append(('B_15ms_clean', c, s, 3, 'clean', [4, 5, 6, 7]))
    # Suite B - 20ms (delay=4), L4..L7
    b20_cfgs = ['teacher', 'v6_s1.0', 'v8_s1.0', best_step2_list[0], best_both, 'v8_cg_coh_0.5']
    for c in b20_cfgs:
        for s in seeds:
            jobs.append(('B_20ms_clean', c, s, 4, 'clean', [4, 5, 6, 7]))
    # Suite C - 20ms (delay=4), L4..L6: mild (15% + 8cm) and severe (35% + 15cm)
    c_cfgs = ['v6_s1.0', 'v8_s1.0', best_cfg_single]
    for c in c_cfgs:
        for s in seeds:
            jobs.append(('C_20ms_mild15_8cm', c, s, 4, 'mild_holes_bias', [4, 5, 6]))
            jobs.append(('C_20ms_stress35_15cm', c, s, 4, 'stairs_holes_bias', [4, 5, 6]))

    for tag, cname, seed, dly, depth, levels in jobs:
        key = f'{tag}/{cname}/{seed}'
        if key in state['runs']:
            continue
        print(f'START {key}', flush=True)
        res = invoke_worker('stairs', cname, seed, dly, depth, 10.0, levels=levels, vx=0.45)
        state['runs'][key] = res
        save_json(out_path, state)
        print(f'DONE {key} ({res["elapsed_s"]:.1f}s)', flush=True)

    summary = {}
    for tag, cfgs, levels in [
        ('B_15ms_clean', b15_cfgs, [4, 5, 6, 7]),
        ('B_20ms_clean', b20_cfgs, [4, 5, 6, 7]),
        ('C_20ms_mild15_8cm', c_cfgs, [4, 5, 6]),
        ('C_20ms_stress35_15cm', c_cfgs, [4, 5, 6]),
    ]:
        summary[tag] = {c: aggregate_stairs(state['runs'], c, seeds, levels, tag) for c in cfgs}
    state['summary'] = summary
    state['complete'] = True
    state['disk_free_bytes'] = disk_check()
    save_json(out_path, state)
    print(f'SAVED {out_path}', flush=True)


def main():
    p = argparse.ArgumentParser()
    p.add_argument('mode', choices=('self-test', 'worker', 'step1-screen', 'expand-flat', 'stairs-suites'))
    p.add_argument('--run-mode', choices=('flat', 'stairs'))
    p.add_argument('--config', default='v8_step2_s1.5')
    p.add_argument('--seed', type=int, default=501)
    p.add_argument('--delay-substeps', type=int, default=4)
    p.add_argument('--depth', default='clean')
    p.add_argument('--seconds', type=float, default=10.0)
    p.add_argument('--profiles')
    p.add_argument('--levels')
    p.add_argument('--vx', type=float, default=0.45)
    p.add_argument('--configs')
    p.add_argument('--best-step2')
    p.add_argument('--best-both')
    p.add_argument('--best-cfg')
    p.add_argument('--output', type=Path)
    args = p.parse_args()

    if args.mode == 'self-test':
        cmd_self_test()
    elif args.mode == 'worker':
        cmd_worker(args)
    elif args.mode == 'step1-screen':
        run_flat_suite(args.output or (HERE / 'v8_cmdcfg_step2_screen.json'),
                       list(SCREEN_CONFIGS), (501,))
    elif args.mode == 'expand-flat':
        run_flat_suite(args.output or (HERE / 'v8_cmdcfg_suiteA_ext.json'),
                       args.configs.split(','), (501, 502, 503))
    elif args.mode == 'stairs-suites':
        run_stairs_suites(args.output or (HERE / 'v8_cmdcfg_suiteBC.json'),
                          args.best_step2.split(','), args.best_both, args.best_cfg)


if __name__ == '__main__':
    main()
