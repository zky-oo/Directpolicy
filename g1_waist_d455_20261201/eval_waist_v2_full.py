"""Full clean-camera acceptance of the pinned waist D455 v2 EMA."""
import argparse
import ast
import inspect
import json
from pathlib import Path
import statistics
import subprocess
import sys
import tempfile
from types import SimpleNamespace

import eval_v8_cmdcfg_paper as paper

HERE = Path(__file__).resolve().parent
WEIGHTS = HERE / 'waist_v2_cmdcfg_weights'
SUMMARY = HERE / 'waist_v2_eval_summary.json'
SEEDS = (501, 502, 503)
LEVELS = (4, 5, 6, 7)
PIN = '75d8c9e671e4ba567e27a69226619f513dd75714e4c572db1ddb728940ba3639'
VARIANTS = {'off': ('off', 1.), **{
    f'cfg_step2_s{s:.1f}': ('cfg_step2', s) for s in (1.1, 1.2, 1.3)
}}


def checkpoint():
    from fit_waist_v1_cmdcfg import disk_check, file_sha256

    disk_check()
    marker = json.loads((WEIGHTS / 'completed.json').read_text())
    model = WEIGHTS / 'student_final.pt'
    manifest = WEIGHTS / 'training_manifest.json'
    if (marker['optimizer_steps'] != 3000 or marker['checkpoint_sha256'] != PIN or file_sha256(model) != marker['checkpoint_sha256']
            or file_sha256(manifest) != marker['manifest_sha256']):
        raise ValueError('Waist v2 completion marker or digest mismatch')
    return model, manifest, marker['checkpoint_sha256']


def waist_batch_runner(noisy):
    import isaacgym
    import numpy as np
    import yaml
    from waist_camera import CAMERA, CAMERA_POSE_SHA, D455_FOV_54x96, HFOV, mask_d455, patch_d455_depth_bank

    # Load only the two camera-independent helpers. The original module loads the head
    # calibration at import, so executing the helpers separately avoids that side effect.
    helper_path = paper.HERE / 'validate_flat_d435_r30.py'
    helpers = [node for node in ast.parse(helper_path.read_text()).body
               if isinstance(node, ast.FunctionDef) and node.name in ('body_motion', 'replace_once')]
    helper_scope = {'np': np}
    exec(compile(ast.Module(body=helpers, type_ignores=[]), str(helper_path), 'exec'), helper_scope)
    replace_once = helper_scope['replace_once']

    def patch_depth_bank(profile, stream_ids):
        assert profile == ('d455' if noisy else 'clean')
        bank = patch_d455_depth_bank()
        initialize = bank.__init__
        resize = bank.resize_raw

        def clean_init(self, count, seed, rectangular_occlusion=False):
            assert len(stream_ids) == count <= 4
            initialize(self, count, seed, augment=False)
            if noisy:
                self._noise_scale.fill(.004)
                self._drop_prob.fill(.005)

        def d455_resize(raw):
            values, valid = resize(raw)
            return values, valid & D455_FOV_54x96

        bank.__init__ = clean_init
        bank.resize_raw = staticmethod(d455_resize)

    mask_frames = 0

    def sim_mask(raw):
        nonlocal mask_frames
        mask_frames += 1
        return mask_d455(raw, baseline_m=.095)

    source = inspect.getsource(paper.run_batch)
    for old, new in (
        ('    import validate_flat_d435_r30 as flat\n', ''),
        ('    from eval_v7_cfg_ab import patch_depth_bank\n', ''),
        ('BOARD_CAMERA', 'WAIST_CAMERA'),
        ('MASK_D435', 'MASK_D455'),
        ('WAIST_CAMERA=flat.CAMERA', 'WAIST_CAMERA=CAMERA'),
        ("    params['poses']=poses", "    params['poses']=poses\n"
         "    params['props']=replace(params['props'],horizontal_fov=WAIST_CAMERA['expected_horizontal_fov_deg'])"),
        ('MASK_D455=flat.MASK_D455', 'MASK_D455=sim_mask'),
    ):
        if old in ('BOARD_CAMERA', 'MASK_D435'):
            expected = {'BOARD_CAMERA': 4, 'MASK_D435': 3}[old]
            if source.count(old) != expected:
                raise ValueError(f'Unexpected evaluator references to {old}')
            source = source.replace(old, new)
        else:
            source = replace_once(source, old, new)
    if noisy:
        source = replace_once(source, '"pose_randomization={\'enable\':False}"', '"pose_randomization={\'enable\':True,\'translation_min\':[0.]*3,\'translation_max\':[0.]*3,\'rotation_min_deg\':[-1.]*3,\'rotation_max_deg\':[1.]*3}"')
    scope = dict(vars(paper), CAMERA=CAMERA, sim_mask=sim_mask, patch_depth_bank=patch_depth_bank,
                 flat=SimpleNamespace(body_motion=helper_scope['body_motion'], replace_once=replace_once))
    exec(compile(source, str(paper.HERE / 'eval_v8_cmdcfg_paper.py'), 'exec'), scope)
    camera = dict(camera_pose_sha256=CAMERA_POSE_SHA, camera=CAMERA, d455_fov_mask=True,
                  d455_fov_pixels=int(D455_FOV_54x96.sum()), disparity_baseline_m=.095,
                  horizontal_fov_deg=HFOV, ref_locked=True, depth_noise=noisy, relative_noise=.004 if noisy else 0.,
                  random_dropout=.005 if noisy else 0., rotation_jitter_deg=1. if noisy else 0.)

    def run(args, config, output):
        result = scope['run_batch'](args, config, output)
        resolved = yaml.safe_load((output / 'resolved_config.yaml').read_text())
        params = resolved['camera']['terms']['warp_depth']['params']
        pose = params['poses']['front_depth']
        assert (pose['camera_body_link'], pose['camera_offset'], pose['camera_rotation']) == (
            CAMERA['body_link'], CAMERA['xyz_m'], CAMERA['rpy_deg'])
        assert params['props']['horizontal_fov'] == HFOV
        assert (params['ray_cast_height'], params['ray_cast_width']) == (135, 240)
        assert params['pose_randomization']['enable'] == noisy and not params['fov_randomization']['enable']
        assert mask_frames > 0
        result['camera'] = dict(camera, masked_capture_ticks=mask_frames, simulator_pose_verified=True)
        return result

    return run, scope


def worker(args):
    import isaacgym
    import cmdcfg_policy
    from cmdcfg_v3 import TwoPassCmdCFGv3, load_cmdcfg_v3_policy

    model, manifest, pin = checkpoint()
    runner, scope = waist_batch_runner(args.noisy)
    scope.update(COMMAND=HERE / 'forward_stand_command.json', PINS={'v8': pin},
                 model_files=lambda name: (model, manifest))
    cmdcfg_policy.TwoPassCmdCFG = TwoPassCmdCFGv3
    cmdcfg_policy.load_cmdcfg_policy = load_cmdcfg_v3_policy
    profiles = paper.PROFILE_BATCHES[args.batch] if args.terrain == 'flat' else ()
    if len(profiles or LEVELS) != args.num_envs or args.num_envs > 4:
        raise ValueError('Unexpected environment count')
    setup = argparse.Namespace(mode=args.terrain, seed=args.seed, delay_substeps=args.delay,
                               depth='d455' if args.noisy else 'clean', seconds=10., profiles=profiles, levels=LEVELS, vx=.45)
    result = runner(setup, paper.Config('v8', *VARIANTS[args.variant]), args.output.parent / 'simulation')
    result['options']['model'] = 'waist_v2_cmdcfg'
    result['checkpoint_sha256'] = pin
    assert (result['policy_hz'], result['physics_hz'], result['delay_applied_ms']) == (50, 500, {3: 16, 4: 20}[args.delay])
    assert result['camera']['masked_capture_ticks'] >= max(r['depth_frames'] for r in result['episodes'].values())
    assert len(result['episodes']) == args.num_envs
    for row in result['episodes'].values():
        row.pop('plan_ms', None)
        if args.terrain == 'stairs':
            row['stair_criterion'] = bool(row['survival_s'] >= 10. and row['dz_m'] >= .80)
    paper.save_json(args.output, result)


def offline(output):
    import isaacgym
    import h5py
    import numpy as np
    import torch
    from torch.utils.data import default_collate

    from checkpoint_io import file_sha256, load_policy
    from cmdcfg_policy import TwoPassCmdCFG, with_command_valid
    from cmdcfg_v3 import TwoPassCmdCFGv3, load_cmdcfg_v3_policy
    from eval_stairs_v8c_cmdcfg import max_difference, probe
    from fit_waist_v1_cmdcfg import NORM, ROOT
    from fit_head_stairs_v8_cmdcfg import noise
    from probe_standing_v8d import SEEDS as PROBE_SEEDS, breakaway_norms, breakaway_vectors, standing_actions
    from waist_training_common import enforce_d455, stair_phases, windows

    checkpoint_path, manifest, pin = checkpoint()
    norm = json.loads(NORM.read_text())
    stats = norm['fields']
    model, diffusion, _ = load_cmdcfg_v3_policy(checkpoint_path, NORM, 'cuda', manifest)
    collection_path = WEIGHTS / 'collection_manifest.json'
    if file_sha256(collection_path) != json.loads(manifest.read_text())['collection_sha256']:
        raise ValueError('Collection manifest digest mismatch')
    collection = json.loads(collection_path.read_text())['episodes']
    validation = [r for r in collection if r['split'] == 'val']
    flat_row = next(r for r in validation if r['source_group'] == 'flat_clean'
                    and Path(r['path']).name == 'episode_000.h5')
    stair_row = next(r for r in validation if r['terrain'] == 'stairs_up' and r['terrain_level'] == 6)

    def make_windows(row):
        if file_sha256(row['path']) != row['sha256']:
            raise ValueError(f"Episode changed: {row['path']}")
        return windows([row], 'val', norm, ROOT / 'upper_reference.h5')

    flat = make_windows(flat_row)
    stairs = make_windows(stair_row)
    flat_ticks, stair_ticks = flat.dataset.anchors[0], stairs.dataset.anchors[0]
    with h5py.File(flat_row['path'], 'r') as f:
        commands = f['command'][:, :3]
        onset = int(np.flatnonzero(np.any(commands != 0., axis=1))[0])
        standing_index = int(np.flatnonzero(flat_ticks == onset - 20)[0])
        assert np.all(commands[onset - 29:onset - 19] == 0.)
        walk = np.flatnonzero((flat_ticks >= onset + 32) & (commands[flat_ticks, 0] > 0))
    with h5py.File(stair_row['path'], 'r') as f:
        approach = np.flatnonzero(np.asarray(list(stair_phases(f, stair_ticks))) == 'step1_approach')
    flat_idx = walk[np.linspace(0, len(walk) - 1, 8, dtype=int)]
    stair_idx = approach[np.linspace(0, len(approach) - 1, 8, dtype=int)]

    def obs(data, indices):
        values = {key: value.cuda() for key, value in
                  default_collate([data[int(i)]['obs'] for i in indices]).items()}
        enforce_d455(values)
        return values

    stand = obs(flat, [standing_index])
    fixture = stand, flat_row['path'], [
        noise(1, 'cuda', torch.Generator(device='cuda').manual_seed(seed)) for seed in PROBE_SEEDS]
    v6_path = paper.model_files('v6')[0]
    assert file_sha256(v6_path) == paper.PINS['v6']
    v6, v6_diffusion, _ = load_policy(v6_path, NORM, 'cuda', v6_path.parent / 'training_manifest.json')
    by_variant = {}
    reference = standing_actions(v6, v6_diffusion, fixture, stats)
    measured = standing_actions(model, diffusion, fixture, stats, include_null=True)
    norms = breakaway_norms(measured)
    response = measured['off'][.35].mean(axis=0) - measured['null'][.35].mean(axis=0)
    target = breakaway_vectors(reference)[.35]
    denom = float(np.linalg.norm(response) * np.linalg.norm(target))
    cosine = float(np.dot(response, target) / denom) if denom else None
    checks = dict(breakaway_035=norms['0.35'] >= .08, breakaway_050=norms['0.5'] >= .12,
                  cond_minus_null_cosine=cosine is not None and cosine > .50)
    flat_obs = obs(flat, flat_idx)
    stair_obs = obs(stairs, stair_idx)
    inputs = dict(flat=flat_obs, waist_stairs=dict(flat_obs, **{
        key: stair_obs[key] for key in ('depth', 'depth_valid')
    }))
    draws = noise(8, 'cuda', torch.Generator(device='cuda').manual_seed(72120))
    off = TwoPassCmdCFGv3(model, diffusion).cuda().eval()
    parity = {}
    with torch.inference_mode():
        for name, (mode, scale) in VARIANTS.items():
            sampler = TwoPassCmdCFGv3(model, diffusion, mode, scale).cuda().eval()
            by_variant[name] = probe(sampler, inputs, draws, stats, False)
        for mode in ('cfg_step1', 'cfg_step2', 'cfg_both'):
            unit = TwoPassCmdCFGv3(model, diffusion, mode, 1.).cuda().eval()
            parity[mode] = {scene: max_difference(unit.denoise(o, *draws), off.denoise(o, *draws))
                            for scene, o in inputs.items()}
        explicit = TwoPassCmdCFG(model, diffusion).cuda().eval()
        null_errors = {}
        for scene, o in inputs.items():
            null = with_command_valid(o, False)
            other = dict(null, command=null['command'] + 17.)
            null_errors[scene] = max_difference(explicit.denoise(null, *draws), explicit.denoise(other, *draws))
    result = dict(checkpoint_sha256=pin, gate4b=dict(
        passed=all(checks.values()), checks=checks, breakaway_l2_rad=norms, cosine=cosine,
        cosine_reference='v6 at 0.35 m/s on the same held-out waist-D455 fixture',
        reference_breakaway_l2_rad=breakaway_norms(reference), standing_tick=onset-20,
        standing_episode=flat_row['path'], seeds=PROBE_SEEDS),
        null_independence=max(null_errors.values()), null_independence_by_scene=null_errors,
        scale_one_parity=max(value for scene in parity.values() for value in scene.values()),
        scale_one_parity_by_scene=parity, visual_sensitivity=dict(
            measurement='paired depth and mask substitution; flat state, command and depth age held fixed',
            flat_episode=flat_row['path'], stair_episode=stair_row['path'], stair_level=6,
            flat_ticks=flat_ticks[flat_idx].tolist(), stair_ticks=stair_ticks[stair_idx].tolist(),
            results=by_variant))
    paper.save_json(output, result)


def suite():
    from hashlib import sha256

    protocol = dict(seeds=SEEDS, unseen_seeds=(601, 602, 603), levels=LEVELS,
                    flat_profiles=list(paper.PROFILES), variants=VARIANTS, seconds=10.,
                    requested_delays_ms=(15, 20), applied_delays_ms=(16, 20),
                    stair_pass_dz_m=.80, ref_locked=True, stair_vx_m_s=.45,
                    d455=dict(baseline_m=.095, relative_noise=.004, dropout=.005, rotation_jitter_deg=1.),
                    camera_pose_sha256=sha256((HERE / 'camera_waist_d455.json').read_bytes()).hexdigest())
    protocol = json.loads(json.dumps(protocol))
    logs = HERE / 'step5_logs'
    data = dict(checkpoint_sha256=PIN, protocol=protocol, runs={}, results={}, complete=False)
    if SUMMARY.exists():
        data = json.loads(SUMMARY.read_text())
        if data['checkpoint_sha256'] != PIN or data['protocol'] != protocol:
            raise ValueError('Existing acceptance data have different provenance')
    data['offline'] = json.loads((logs / 'offline.json').read_text())
    assert data['offline']['checkpoint_sha256'] == PIN

    def evaluate(name, variants, seeds, delay, *, flat=False, noisy=False):
        for variant in variants:
            rows = []
            for seed in seeds:
                for batch in ((0, 1) if flat else (0,)):
                    key = f'{name}/{variant}/{seed}/{batch}'
                    if key not in data['runs']:
                        paper.disk_check()
                        print('START', key, flush=True)
                        with tempfile.TemporaryDirectory(prefix='waist_v2_eval_', dir=logs) as directory:
                            output = Path(directory) / 'result.json'
                            command = [
                                sys.executable, '-u', str(Path(__file__).resolve()), 'worker',
                                '--terrain', 'flat' if flat else 'stairs',
                                '--variant', variant, '--seed', str(seed), '--delay', str(delay),
                                '--batch', str(batch), '--num-envs', '3' if flat else '4',
                                '--output', str(output),
                            ]
                            if noisy:
                                command.append('--noisy')
                            with (logs / (key.replace('/', '_') + '.log')).open('w') as stream:
                                subprocess.run(command, stdout=stream, stderr=subprocess.STDOUT,
                                               timeout=600, check=True)
                            result = json.loads(output.read_text())
                        assert result['checkpoint_sha256'] == PIN
                        assert result['camera']['camera_pose_sha256'] == protocol['camera_pose_sha256']
                        data['runs'][key] = result
                        paper.save_json(SUMMARY, data)
                        print('DONE', key, flush=True)
                    rows.extend(data['runs'][key]['episodes'].values())
            assert len(rows) == (18 if flat else 12)
            passes = sum(row['survival_rate'] if flat else row['stair_criterion'] for row in rows)
            data['results'].setdefault(name, {})[variant] = dict(
                **paper.screen_rank(rows), **paper.overall(rows), episodes=len(rows),
                passes=passes, pass_rate=passes / len(rows),
                mean_dz_m=statistics.mean(row['dz_m'] for row in rows))
            paper.save_json(SUMMARY, data)

    evaluate('A', VARIANTS, SEEDS, 4, flat=True)
    evaluate('B-15ms', VARIANTS, SEEDS, 3)
    evaluate('B-20ms', VARIANTS, SEEDS, 4)
    results = data['results']
    best = min((name for name in VARIANTS if name != 'off'), key=lambda name: (
        -results['B-20ms'][name]['passes'], -results['B-20ms'][name]['mean_dz_m'],
        results['A'][name]['mean_cost']))
    data.update(s_best=VARIANTS[best][1], best_cfg=best)
    pair = ('off', best)
    evaluate('B-20ms-d455', pair, SEEDS, 4, noisy=True)
    evaluate('unseen-B-20ms', pair, protocol['unseen_seeds'], 4)
    evaluate('unseen-B-20ms-d455', pair, protocol['unseen_seeds'], 4, noisy=True)

    offline_result = data['offline']
    checks = dict(gate4b=offline_result['gate4b']['passed'],
                  null_independence=offline_result['null_independence'] == 0.,
                  scale_one_parity=offline_result['scale_one_parity'] <= 1e-5)
    for name in pair:
        row = results['A'][name]
        checks.update({f'A/{name}/survival': row['passes'] == 18,
                       f'A/{name}/mean_cost': row['mean_cost'] < .16,
                       f'A/{name}/stop': row['stop_speed_m_s'] is not None and row['stop_speed_m_s'] < .015})
    by_candidate = {}
    for name in pair:
        candidate = {}
        for group in ('B-20ms', 'B-20ms-d455', 'unseen-B-20ms', 'unseen-B-20ms-d455'):
            row = results[group][name]
            unseen = group.startswith('unseen-')
            candidate[f'{group}/passes'] = row['passes'] >= (9 if unseen else 10)
            if not unseen:
                candidate[f'{group}/mean_dz'] = row['mean_dz_m'] >= 1.15
        by_candidate[name] = candidate
    winner = next((name for name in (best, 'off') if all(by_candidate[name].values())), None)
    data.update(complete=True, passed=all(checks.values()) and winner is not None,
                acceptance=dict(shared_checks=checks, stair_checks=by_candidate, winner=winner),
                free_bytes=paper.disk_check())
    paper.save_json(SUMMARY, data)
    print(json.dumps(dict(passed=data['passed'], best_cfg=best, acceptance=data['acceptance'])), flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('command', choices=('suite', 'worker', 'offline'))
    parser.add_argument('--terrain', choices=('flat', 'stairs'))
    parser.add_argument('--variant', choices=VARIANTS)
    parser.add_argument('--seed', type=int, choices=(*SEEDS, 601, 602, 603))
    parser.add_argument('--batch', type=int, choices=(0, 1), default=0)
    parser.add_argument('--delay', type=int, choices=(3, 4), default=4)
    parser.add_argument('--noisy', action='store_true')
    parser.add_argument('--num-envs', type=int, choices=(3, 4))
    parser.add_argument('--output', type=Path)
    args = parser.parse_args()
    if args.command == 'suite':
        suite()
    elif args.command == 'offline':
        offline(args.output)
    else:
        worker(args)
