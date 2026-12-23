"""Wave 2 single-environment evaluator using the pinned native waist transport."""
import argparse
import ast
import bisect
import hashlib
import inspect
import json
import os
from pathlib import Path
import random
import shutil
import sys
import tempfile
import types
from unittest.mock import patch

ROOT = Path(__file__).resolve().parent
BASE = ROOT.parent.parent
PM = ROOT.parent / 'plan_b_pointmap'
D455 = BASE / 'g1_waist_d455_20261201'
WEIGHTS = {
    'waist_v1': (D455 / 'waist_v1_cmdcfg_weights', 'ab20d6ee3d893161a5a65b5c82a9355cb259f3a72ba2ea3b419fc3c47ae3a43a'),
    'waist_v2': (D455 / 'waist_v2_cmdcfg_weights', '75d8c9e671e4ba567e27a69226619f513dd75714e4c572db1ddb728940ba3639'),
    'pm3d_v1': (PM / 'weights_sparse', 'cf7cf36296e387d72d6260ede510c5cd7027c003abc3f76951b69312eb5b8832'),
    'pm3d_r2': (PM / 'weights_sparse_dagger_r2', '300d9d71e501c4ecfbadc03b48df402c40823dda1b883fa2415ffa941a6a3156'),
    'pm3d_v3b_hscan': (PM / 'weights_sparse_v3b_hscan', 'df3c79d1476c0a9e0cdc8a28de1a7a5877d484cc7471e3906b87a94fe34a29b3'),
}
BASELINES = ('waist_std_zero', 'waist_sep_nowarm', 'waist_shared_null_token', 'waist_det_reg')
CAMERA_PIN = 'fb381e39c33ad2e49c3dfbd42a040d7ea69e463d73513be78e0abe7adfcf955e'
PROBE_DISTANCES = (.4, .25, .15)
PROBE_SEEDS = (1000, 1001, 1002, 1003)
EPS = 1e-7


def guard():
    for path, gib in (('/', 1), (BASE, 10)):
        if shutil.disk_usage(path).free < gib * 2**30:
            raise RuntimeError('Disk reserve reached on ' + str(path))


guard()
sys.path.insert(0, str(PM))
import isaacgym  # Must precede torch.
import numpy as np
import torch
import warp as wp
import cmdcfg_policy
import eval_waist_pm3d_sparse_dagger_r1 as sparse
from cmdcfg_v3 import TwoPassCmdCFGv3, load_cmdcfg_v3_policy
from pointmap_cmdcfg import TwoPassPointMapCmdCFG, load_pointmap_cmdcfg_policy
from pointmap_cmdcfg_v3 import TwoPassPointMapCmdCFGv3, load_pointmap_cmdcfg_v3_policy
from waist_camera import CAMERA_POSE_SHA
import policy as pol

waist, paper = sparse.waist, sparse.paper
foothold, suite_r = sparse.foothold, sparse.hr25_eval
DT = paper.CONTROL_DT
assert CAMERA_POSE_SHA == CAMERA_PIN


def configure_fp32(seed):
    torch.backends.cudnn.enabled = False
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cuda.enable_flash_sdp(False)
    torch.backends.cuda.enable_mem_efficient_sdp(False)
    torch.backends.cuda.enable_math_sdp(True)
    if hasattr(torch.backends.cuda, 'enable_cudnn_sdp'):
        torch.backends.cuda.enable_cudnn_sdp(False)
    if hasattr(torch.backends, 'mha'):
        torch.backends.mha.set_fastpath_enabled(False)
    torch.use_deterministic_algorithms(True)
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


@wp.kernel
def ground_depth(mesh: wp.uint64, points: wp.array(dtype=wp.vec3), out: wp.array(dtype=float)):
    i = wp.tid()
    t = float(0)
    u = float(0)
    v = float(0)
    sign = float(0)
    normal = wp.vec3()
    face = int(0)
    out[i] = 999.
    if wp.mesh_query_ray(mesh, points[i], wp.vec3(0., 0., -1.), 2.5, t, u, v, sign, normal, face):
        out[i] = t


def reference_helpers(filename, names, namespace):
    path = paper.HERE / filename
    tree = ast.parse(path.read_text())
    tree.body = [node for node in tree.body if getattr(node, 'name', '') in names]
    exec(compile(tree, str(path), 'exec'), namespace)


ref = types.ModuleType('wave1_reference')
ref.__dict__.update(BRANCHES={'Keep-Masked': 1}, ground_depth=ground_depth)
reference_helpers('eval_late_reveal_v9b.py', ['Pilot', 'replace_once'], vars(ref))
rep = ref.replace_once


def model_files(tag):
    if tag in WEIGHTS:
        weights, expected = WEIGHTS[tag]
    elif tag in BASELINES:
        weights, expected = ROOT / 'models' / tag, None
    else:
        raise ValueError('Unknown policy ' + tag)
    return weights / 'student_final.pt', weights / 'training_manifest.json', expected


def load_model(tag, checkpoint, normalizer, device, manifest):
    if tag in BASELINES:
        from baseline_models import load_baseline
        loader = load_baseline
    elif tag == 'pm3d_v3b_hscan':
        loader = load_pointmap_cmdcfg_v3_policy
    elif tag.startswith('pm3d'):
        loader = load_pointmap_cmdcfg_policy
    else:
        loader = load_cmdcfg_v3_policy
    return loader(checkpoint, normalizer, device, manifest)


def load_tag(tag):
    checkpoint, manifest, expected = model_files(tag)
    model, diffusion, info = load_model(tag, checkpoint, paper.NORM, 'cuda:0', manifest)
    if expected is not None and info['checkpoint_sha256'] != expected:
        raise ValueError('Checkpoint SHA mismatch for ' + tag)
    return model, diffusion, info


def model_dimensions(model):
    per_frame = (int(model.pointmap_encoder.spatial_pos_embed.shape[2])
                 if hasattr(model, 'pointmap_encoder') else 1)
    return dict(parameter_count=sum(p.numel() for p in model.parameters()),
                visual_token_count=per_frame * pol.DEPTH_HISTORY,
                visual_tokens_per_frame=per_frame, visual_frames=pol.DEPTH_HISTORY,
                history_window_length=int(getattr(model, 'history_window', pol.HISTORY)))


def build_sampler(tag, model, diffusion, mode, scale):
    if tag in BASELINES:
        from baseline_models import sampler_for
        sampler = sampler_for(model, diffusion, mode, scale)
    else:
        factory = (TwoPassPointMapCmdCFGv3 if tag == 'pm3d_v3b_hscan' else
                   TwoPassPointMapCmdCFG if tag.startswith('pm3d') else TwoPassCmdCFGv3)
        sampler = factory(model, diffusion, mode, scale)
    return sampler.to('cuda:0').eval()


def channel_sample(native, obs, noise_action, noise_state, visual, s_vis):
    """Change only the second denoise pass and zero full visual memory tokens."""
    model = native.model
    sparse_visual = 'pointmap' in obs
    obs = {key: value for key, value in obs.items() if key != 'command_valid'}
    if sparse_visual:
        features = model.encode_pointmap(obs)
        condition = 'pm_condition'
    else:
        obs = dict(obs, depth=torch.where(obs['depth_valid'] > .5, obs['depth'], 1.))
        features = model.encode_depth(obs)
        condition = 'depth_condition'
    high = native.high.expand_as(noise_action[..., 0])
    a0, s0, _ = model(obs, noise_action, noise_state, high, high, **{condition: features})
    action = a0 * native.clean_scale + noise_action * native.noise_scale
    state = s0 * native.clean_scale + noise_state * native.noise_scale
    middle = native.middle.expand_as(high)
    count = 2 if visual == 'drop' else 3
    obs_keys = ['state', 'base_velocity_valid', 'command', 'upper_reference']
    if not sparse_visual:
        obs_keys.append('depth_age')
    paired = {key: torch.cat([obs[key]] * count) for key in obs_keys}
    valid = torch.ones_like(obs['base_velocity_valid'], dtype=torch.bool)
    paired['command_valid'] = torch.cat([valid] + [torch.zeros_like(valid)] * (count - 1))
    token_count = features.shape[1]
    batch = len(valid)

    def drop_memory(_module, inputs):
        target, memory = inputs
        memory = memory.clone()
        memory[-batch:, -token_count:] = 0.
        return target, memory

    # At this point the visual slice includes age and position embedding. This
    # avoids feeding a normalized image of zeros through the learned encoder.
    hook = model.transformer.register_forward_pre_hook(drop_memory)
    try:
        t = torch.cat([middle] * count)
        a, s, _ = model(paired, torch.cat([action] * count), torch.cat([state] * count),
                        t, t, **{condition: torch.cat([features] * count)})
    finally:
        hook.remove()

    def compose(prediction):
        branches = prediction.chunk(count)
        full, both = branches[0], branches[-1]
        if visual == 'drop':
            return both + native.scale * (full - both)
        vis_only = branches[1]
        return both + s_vis * (vis_only - both) + native.scale * (full - vis_only)

    return compose(a), compose(s)


def noise_draws(generator, count=1):
    return tuple(torch.randn(count, pol.HORIZON, dim, device='cuda:0', generator=generator)
                 for dim in (pol.ACTION_DIM, pol.CONTINUOUS_DIM))


def standing_fixture():
    """Select the same archived validation frame as eval_waist_v2_full.offline."""
    import h5py
    from torch.utils.data import default_collate
    from fit_waist_v1_cmdcfg import ROOT as TRAIN_ROOT
    from waist_training_common import enforce_d455, windows

    norm = json.loads(paper.NORM.read_text())
    weights = WEIGHTS['waist_v2'][0]
    manifest = json.loads((weights / 'training_manifest.json').read_text())
    collection_path = weights / 'collection_manifest.json'
    assert paper.sha256(collection_path) == manifest['collection_sha256']
    collection = json.loads(collection_path.read_text())['episodes']
    row = next(r for r in collection if r['split'] == 'val' and r['source_group'] == 'flat_clean'
               and Path(r['path']).name == 'episode_000.h5')
    assert paper.sha256(row['path']) == row['sha256']
    data = windows([row], 'val', norm, TRAIN_ROOT / 'upper_reference.h5')
    with h5py.File(row['path'], 'r') as episode:
        cmd = episode['command'][:, :3]
        onset = int(np.flatnonzero(np.any(cmd != 0., axis=1))[0])
    tick = onset - 20
    index = int(np.flatnonzero(data.dataset.anchors[0] == tick)[0])
    obs = {key: value.cuda() for key, value in default_collate([data[index]['obs']]).items()}
    enforce_d455(obs)
    return obs, norm['fields'], dict(standing_tick=tick, fixture_sha256=row['sha256'], fixture=row['path'])


def float_tensors(stats, key):
    return tuple(torch.as_tensor(stats[key][stat], dtype=torch.float32, device='cuda:0')
                 for stat in ('mean', 'std'))


@torch.inference_mode()
def standing_breakaway(tag, scale, model, diffusion):
    obs, stats, fixture = standing_fixture()
    sampler = build_sampler(tag, model, diffusion, 'off' if scale == 1. else 'cfg_step2', scale)
    command_mean, command_std = (value[:3] for value in float_tensors(stats, 'command'))
    action_mean, action_std = float_tensors(stats, 'action')
    seeds = PROBE_SEEDS[:1] if tag == 'waist_det_reg' else PROBE_SEEDS
    draws = [noise_draws(torch.Generator(device='cuda:0').manual_seed(seed)) for seed in seeds]
    means = []
    for speed in (0., .35):
        command = (command_mean.new_tensor([speed, 0., 0.]) - command_mean) / command_std
        case = dict(obs, command=command.expand_as(obs['command']).contiguous())
        outputs = torch.stack([sampler.denoise(case, *draw)[0][0, 0] for draw in draws])
        means.append((outputs * action_std + action_mean)[:, :12].mean(dim=0))
    fixture['noise_seeds'] = list(PROBE_SEEDS[:len(draws)])
    return float((means[1] - means[0]).norm()), fixture


def split_candidate(values, minimum_gap):
    """Describe exploratory two-group separation with at least four draws per group."""
    ordered = np.sort(np.asarray(values, dtype=np.float64))
    gaps = np.diff(ordered)
    split = 4 + int(np.argmax(gaps[3:-3]))
    left, right = ordered[:split], ordered[split:]
    gap = float(gaps[split - 1])
    within = float(np.sqrt((left.var() + right.var()) / 2))
    return dict(flag=bool(gap >= minimum_gap and gap >= 2 * within), gap=gap,
                group_sizes=[len(left), len(right)], group_means=[float(left.mean()), float(right.mean())],
                pooled_within_group_std=within, minimum_gap=minimum_gap)


def dispersion(chunks, fk):
    k, length = chunks.shape[:2]
    assert k == 16
    legs = chunks[..., :12].astype(np.float64)
    i, j = np.triu_indices(k, k=1)
    pairwise = legs[i] - legs[j]
    std = legs.std(axis=0)
    result = dict(leg_joint_std_rad=std.tolist(), leg_joint_std_mean_rad=float(std.mean()),
                  mean_pairwise_l2_rad=float(np.linalg.norm(pairwise.reshape(len(i), -1), axis=1).mean()),
                  mean_pairwise_l2_per_horizon_rad=np.linalg.norm(pairwise, axis=-1).mean(axis=0).tolist())
    q = chunks.reshape(k * length, -1)
    kinematics = fk.compute(q, np.zeros_like(q))
    result['feet'] = {}
    for side, knee in (('left', 3), ('right', 9)):
        sole, _ = fk.point(kinematics, side + '_ankle_roll_link', fk.sole_offsets[side])
        sole = sole.reshape(k, length, 3)
        clearance = sole[..., 2].max(axis=1) - sole[..., 2].min(axis=1)
        landing = sole[:, -1, 0]
        knee_max = chunks[..., knee].max(axis=1)
        result['feet'][side] = dict(
            peak_to_trough_z_m=clearance.tolist(), terminal_x_m=landing.tolist(),
            knee_peak_rad=knee_max.tolist(),
            clearance_split=split_candidate(clearance, .02),
            terminal_x_split=split_candidate(landing, .02),
            knee_split=split_candidate(knee_max, .04))
    return result


class NativeBMetrics(foothold.FootholdMetrics):
    """Measure footsteps on native B geometry while preserving the native spawn."""

    def prepare(self, trial, terrain, sim, feet, initial):
        self.terrain = terrain
        mesh = terrain.terrain
        self.scale, self.border = mesh._horizontal_scale, mesh._border_size
        self.grid, self.vertical = mesh.height_field_raw, mesh._vertical_scale
        self.geometry = [dict(x_first_riser_m=trial.edge, x_spawn_m=float(initial[0, 0]),
                              y_spawn_m=float(initial[0, 1]), lead_in_m=trial.edge - float(initial[0, 0]))]
        self.riser = trial.tread - trial.floor
        if self.riser <= .035:
            raise RuntimeError('Invalid native B initial tread height')
        self.verify_links(sim, feet)

    def episode(self, eid, row, arrays, usable):
        super().episode(eid, row, arrays, usable)
        row.update(suite_r.one_step_per_stair_metrics(self.terrain, self.geometry[eid],
                                                      arrays, usable, riser=self.riser))


class Trial(ref.Pilot):
    def __init__(self, spec, model):
        super().__init__('Keep-Masked', .25)
        self.spec, self.model = spec, model
        self.flat = spec['kind'] in ('flat', 'standing')
        self.sparse = model.startswith('pm3d')
        self.r = spec.get('protocol') == 'R'
        self.refresh = spec.get('refresh_ticks', 1)
        self.commit = spec.get('commit_ticks', 1)
        self.blend_shifts = []
        self.refresh_schedule = []
        self.depth_refresh_ticks = []
        self.selection = None
        self.first_actions_q = []
        self.last_dense_indices = None
        self.distances = {}
        self.size = None
        self.bmetrics = None
        self.standing_value = None
        self.standing_info = None
        self.peer = None
        if spec.get('also_det_reg'):
            peer_model, peer_diffusion, info = load_tag('waist_det_reg')
            self.peer = build_sampler('waist_det_reg', peer_model, peer_diffusion, 'off', 1.)
            self.peer_sha = info['checkpoint_sha256']
        self.probe_gap = None

    def setup_geometry(self, terrain, sim, feet, initial):
        self.geometry(terrain.terrain, initial)
        if not self.r:
            self.bmetrics = NativeBMetrics()
            self.bmetrics.reference = np.asarray(json.loads(paper.POSE.read_text())['pose_rad'], dtype=np.float32)
            self.bmetrics.prepare(self, terrain, sim, feet, initial)

    def observe(self, tick, toes, force, q, root, fk, bank, when):
        self.tick = tick
        if tick % 50 == 0:
            guard()
        if self.spec.get('trace_sanity') and tick < 50:
            self.first_actions_q.append(q[0].copy().tolist())
        if self.refresh > 1 and tick % self.refresh == 0:
            self.refresh_schedule.append(tick)
            if not self.sparse:
                self.refresh_dense(bank, when)
        toe_x = toes[..., 0].max(axis=1) + .005
        toe_z = toes[..., 2].min(axis=1) - .005
        self.support_ticks.append((toe_x >= self.edge + .02) & (toe_x <= self.edge + .31)
                                  & (abs(toe_z - self.tread) <= .035) & (force.reshape(2, 2)[:, 1] > 8.))
        if self.spec['kind'] == 'multimodality':
            self.probe_gap = self.edge - float(toe_x.max())
            self.probe_root_x = float(root[0, 0])
            self.fk = fk

    def refresh_dense(self, bank, now):
        selected = bank.select(0, now)
        indices = tuple(int(i) for i in selected[0])
        if any(i < 0 for i in indices) and self.last_dense_indices is not None:
            records = bank.data[0]
            upto = bisect.bisect_right(records['depth_available_time'], now + EPS)
            assert upto >= 4
            recent = np.arange(upto - 4, upto, dtype=np.int32)
            captured = np.asarray(records['depth_time'])[recent]
            assert np.all(captured <= now + EPS)
            ages = (now - captured).astype(np.float32)
            selected = recent, ages, float(ages[-1])
            indices = tuple(int(i) for i in recent)
        if all(i >= 0 for i in indices) and indices != self.last_dense_indices:
            self.depth_refresh_ticks.append(self.tick)
            self.last_dense_indices = indices
        self.selection = selected

    def select_view(self, bank, view, eid, now):
        if self.sparse or self.refresh == 1:
            return bank.select(eid, now)
        assert self.selection is not None
        return self.selection

    def before(self, adapter):
        adapter.replan_frames = self.commit

    def on_plan(self, adapter, obs):
        self.plan_starts.append(self.tick)
        if self.spec['kind'] != 'multimodality' or self.probe_gap is None:
            return
        requested = [distance for distance in PROBE_DISTANCES
                     if self.probe_gap <= distance and str(distance) not in self.distances]
        if not requested:
            return
        generator = torch.Generator(device='cuda:0').manual_seed(self.spec['seed'] * 1009 + self.tick)
        draws = noise_draws(generator, count=16)
        expanded = {key: value.expand((16,) + value.shape[1:]).contiguous() for key, value in obs.items()}
        mean, std = float_tensors(adapter.stats, 'action')
        raw = adapter.sampler.denoise(expanded, *draws)[0]
        source = self.spec['model']
        pairs = {source: dispersion((raw * std + mean).cpu().numpy(), self.fk)}
        if self.peer is not None:
            direct = self.peer.denoise(obs, *(value[:1] for value in draws))[0]
            identical = (direct * std + mean).cpu().numpy()
            pairs['waist_det_reg'] = dispersion(np.repeat(identical, 16, axis=0), self.fk)
        for threshold in requested:
            self.distances[str(threshold)] = dict(tick=self.tick, observed_gap_m=self.probe_gap,
                                                 root_x_m=self.probe_root_x, K=16, **pairs)

    def save_metrics(self, eid, row, arrays, usable, motion, start):
        if self.bmetrics is not None:
            self.bmetrics.episode(eid, row, arrays, usable)
        if self.spec['kind'] == 'standing':
            horizon = motion[start:min(start + 10, usable), 0]
            row['initial_forward_speed_m_s'] = float(horizon.mean()) if len(horizon) else None

    def instrument_final(self, source, mode):
        if mode == 'flat':
            return rep(source, '                teacher = None',
                       '                TR.tick = step\n'
                       '                if step % 50 == 0:\n'
                       '                    TR.guard()\n'
                       '                teacher = None')
        source = rep(source, '    goal_reached = np.zeros(n, dtype=bool)',
                     '    TR.setup_geometry(terrain,sim,feet,initial)\n'
                     '    goal_reached = np.zeros(n, dtype=bool)')
        source = rep(source, '                teacher = None', '''                ankle_pos=npcopy(sim._rigid_body_pos[:,feet])
                ankle_rot=quaternion_matrix(npcopy(sim._rigid_body_rot[:,feet]))
                toe=ankle_pos[:,:,None]+np.einsum('nfij,kj->nfki',ankle_rot,TR.toe_centers)
                TR.observe(step,toe[0],force4[0],q,root,fk,bank,when)
                teacher = None''')
        if not self.r:
            source = rep(source, 'foot_sole_pos=footpos,',
                         'sole_world=root[:,None,:3]+rotate(R[:,None],footpos),foot_sole_pos=footpos,')
        return source

    guard = staticmethod(guard)


def instrument(source, dense_r):
    source = rep(source, '            current = action[:, :4].clone()', '''            current = action.clone()
            shift = 0 if self.previous_plan_time is None else int(round((self.now - self.previous_plan_time) / CONTROL_DT))''')
    source = rep(source, '            if self.previous_plan_time is not None and abs(self.now - self.previous_plan_time - CONTROL_DT) < 1e-5:',
                 '            if 1 <= shift <= self.previous_plan.shape[1] - 3:')
    source = rep(source, '                current[:, :3] = current[:, :3].lerp(self.previous_plan[:, 1:], weight[:, None, None])',
                 '                current[:, :3] = current[:, :3].lerp(self.previous_plan[:, shift:shift+3], weight[:, None, None])\n'
                 '                TR.blend_shifts.append((TR.tick, shift))')
    # Advance the same native rolling noise sequence on every ready tick across commitment arms.
    start = source.index('            fresh =', source.index('        def plan('))
    end = source.index('            obs =', start)
    source = source[:start] + source[end:]
    init = '            self.guided_replans = 0'
    source = rep(source, init, init + '''

        def advance_noise(self):
            fresh = pol.HORIZON if self.noise is None else 1
            tail = tuple(torch.randn((1, fresh, dim), device=self.device, generator=self.generator)
                         for dim in (pol.ACTION_DIM, pol.CONTINUOUS_DIM))
            self.noise = tail if self.noise is None else tuple(
                torch.cat((prior[:, 1:], new), dim=1) for prior, new in zip(self.noise, tail))
''')
    source = rep(source, '                            return bank.select(i, now)',
                 '                            return TR.select_view(bank, self, i, now)')
    source = rep(source, '                    action = adapter.step(',
                 '                    TR.before(adapter)\n'
                 '                    if adapter.ready:\n'
                 '                        adapter.advance_noise()\n'
                 '                    action = adapter.step(')
    source = rep(source, '            start = time.perf_counter()\n            obs =',
                 '            start = time.perf_counter()\n            if self.noise is None:\n'
                 '                self.advance_noise()\n            obs =')
    source = rep(source, '            if config.guidance_scale:',
                 '            TR.on_plan(self, obs)\n            if config.guidance_scale:')
    source = rep(source, '                assert len(durations) == ad.replans == ad.student_steps',
                 '                assert len(durations) == ad.replans == len(TR.plan_starts) <= ad.student_steps')
    source = rep(source, '            self.rows[names[eid]] = row',
                 '            TR.save_metrics(eid,row,a,usable,motion,start)\n'
                 '            self.rows[names[eid]] = row')
    source = rep(source, '        sys.argv = argv', '        source = TR.instrument_final(source, args.mode)\n        sys.argv = argv')
    source = rep(source, "            __name__='__main__',", "            TR=TR, __name__='__main__',")
    if dense_r:
        source = foothold.patch_batch(source)
    return source


def run_simulation(spec, stage):
    model = spec['model']
    tr = Trial(spec, model)
    protocol = spec.get('protocol', 'B_clean')
    delay = spec.get('delay_ms', 20)
    assert delay in (20, 30, 40)
    scale = spec.get('s_cmd', 1.)
    visual = spec.get('visual', 'shared')
    commit = spec.get('commit_ticks', 1)
    assert tr.refresh in (1, 5, 10, 25) and commit in (1, 10)
    seconds = 14. if tr.r else 10.
    if 'sanity_seconds' in spec:
        assert spec.get('trace_sanity') and not tr.flat
        seconds = float(spec['sanity_seconds'])
    noisy = protocol == 'B_d455'
    mode = 'off' if scale == 1. else 'cfg_step2'
    assert visual in ('shared', 'drop', 'channels')
    assert scale == 1. or model != 'waist_det_reg'
    assert visual == 'shared' or mode == 'cfg_step2'
    assert protocol in ('B_clean', 'B_d455', 'R')
    configure_fp32(spec['seed'])
    checkpoint, manifest, expected = model_files(model)
    pin = expected or paper.sha256(checkpoint)
    info = {}

    def loader(path, normalizer, device, manifest_path):
        mdl, diff, model_info = load_model(model, path, normalizer, device, manifest_path)
        if mdl.__class__.__name__.startswith('DataParallel'):
            raise RuntimeError('Expected a single GPU')
        info.update(model_info)
        tr.size = model_dimensions(mdl)
        if spec['kind'] == 'standing':
            tr.standing_value, tr.standing_info = standing_breakaway(model, scale, mdl, diff)
        return mdl, diff, model_info

    class HarnessSampler(torch.nn.Module):
        def __init__(self, mdl, diff, cfg_mode, cfg_scale):
            super().__init__()
            self.native = build_sampler(model, mdl, diff, cfg_mode, cfg_scale)

        def denoise(self, obs, noise_action, noise_state):
            if visual == 'shared':
                return self.native.denoise(obs, noise_action, noise_state)
            return channel_sample(self.native, obs, noise_action, noise_state, visual, spec.get('s_vis'))

    native_source = inspect.getsource
    def source(fn):
        return instrument(native_source(fn), tr.r and not tr.sparse) if fn is paper.run_batch else native_source(fn)

    paper.TR = tr
    paper.ROOT = paper.ROOT.resolve()
    paper.disk_check = guard
    sparse.disk = guard
    apply_zero = tr.r and tr.sparse
    if spec.get('det_z0') is not None:
        apply_zero = spec['det_z0']
        assert not apply_zero or tr.sparse
    setup = argparse.Namespace(
        mode='flat' if tr.flat else 'stairs', seed=spec['seed'], delay_substeps=delay // 5,
        depth='d455' if noisy else 'clean', seconds=seconds,
        profiles=(spec.get('profile', 'fwd_0.35'),) if tr.flat else (), levels=(spec.get('level', 5),),
        vx=spec.get('vx_m_s', .45))
    native_update = sparse.OnlineSparsePointMaps.update

    def update(online, eid, record, when):
        previous = online.last_latest[eid]
        take = tr.tick % tr.refresh == 0
        # Pass no raw image off-grid. Native update still observes and re-aligns
        # held map keyframes, using odometry updated before this callback.
        native_update(online, eid, record if take else None, when)
        latest = online.last_latest[eid]
        if latest > previous:
            assert take and record['depth_available_time'][latest] <= when + EPS
            tr.depth_refresh_ticks.append(tr.tick)

    online = sparse.OnlineSparsePointMaps(1) if tr.sparse else None
    with patch.object(inspect, 'getsource', source), \
            patch.object(cmdcfg_policy, 'load_cmdcfg_policy', loader), \
            patch.object(cmdcfg_policy, 'TwoPassCmdCFG', HarnessSampler), \
            patch.object(sparse.OnlineSparsePointMaps, 'update', update):
        if tr.sparse:
            suite_name = 'A' if tr.flat else protocol.replace('_', '-') if protocol == 'B_d455' else 'R' if tr.r else 'B'
            runner, scope = sparse.patched_pointmap_runner(suite_name, online, det_z0=apply_zero)
        else:
            runner, scope = waist.waist_batch_runner(noisy)
        scope.update(COMMAND=D455 / 'forward_stand_command.json', PINS={'v8': pin},
                     model_files=lambda name: (checkpoint, manifest), disk_check=guard)
        if tr.r:
            metrics = suite_r.make_suite_r_metrics()
            metrics.reference = np.asarray(json.loads(paper.POSE.read_text())['pose_rad'], dtype=np.float32)
            scope.update(METRICS=metrics, STAND_TICKS=foothold.STAND_TICKS,
                         UPHILL_CONFIG=suite_r.suite_r_config)
        result = runner(setup, paper.Config('v8', mode, scale), stage / 'simulation')

    assert info['checkpoint_sha256'] == pin and tr.size is not None
    assert result['physics_hz'] == 500 and result['policy_hz'] == 50 and result['delay_applied_ms'] == delay
    assert result['camera']['simulator_pose_verified'] and result['camera']['camera_pose_sha256'] == CAMERA_PIN
    row = next(iter(result['episodes'].values()))
    row.pop('plan_ms', None)
    row.update(tr.size)
    if tr.flat:
        row.update(paper.screen_rank([row]), survived=bool(row['survival_rate']))
        if spec['kind'] == 'standing':
            row['breakaway_l2_rad'] = tr.standing_value
    else:
        support = np.asarray(tr.support_ticks, dtype=bool).reshape(-1, 2)[:round(row['survival_s'] / DT)]
        hits = np.flatnonzero((support[1:] & support[:-1]).any(axis=1))
        row.update(first_tread_loaded_support=bool(len(hits)),
                   first_tread_support_tick=int(hits[0]) if len(hits) else None,
                   full_stair_ascent_pass=bool(row['survival_rate'] == 1 and row['dz_m'] >= .80),
                   mean_dz_m=row['dz_m'], mean_vx_m_s=row['vx_actual_mean'])
        row['stair_criterion'] = row['full_stair_ascent_pass']
        if tr.r:
            assert abs(row['lead_in_m'] - 2.) < .001
        if spec['kind'] == 'multimodality':
            row['distances'] = {str(distance): tr.distances.get(str(distance)) for distance in PROBE_DISTANCES}
    if tr.sparse:
        assert online.pose_matches == online.capture_updates and not any(online.pose_unavailable)
        assert online.capture_updates == [len(tr.depth_refresh_ticks)]
        if apply_zero:
            assert scope['ONLINE_ADAPTERS'][0].zero_denoise_calls == len(tr.plan_starts)
    assert all(tick % tr.refresh == 0 for tick in tr.depth_refresh_ticks)
    gaps = np.diff(tr.plan_starts)
    assert np.all(gaps == tr.commit) and all(shift == tr.commit for _, shift in tr.blend_shifts)
    audit = dict(gpu=int(os.environ['CUDA_VISIBLE_DEVICES']), checkpoint_sha256=info['checkpoint_sha256'],
                 normalizer_sha256=info['normalizer_sha256'], manifest_sha256=info['manifest_sha256'],
                 terrain_geometry_sha256=row['terrain_geometry_sha256'], camera=result['camera'],
                 geometry=None if tr.flat else dict(edge=tr.edge, tread=tr.tread, floor=tr.floor,
                                                    lead_in_m=row['lead_in_m']),
                 inference_backend='FP32 ATen / math SDPA', seconds=seconds, det_z0=bool(apply_zero),
                 windows=result['windows'], actuator_delay_ms=result['delay_applied_ms'],
                 observed_refresh_ticks=tr.depth_refresh_ticks if tr.refresh > 1 else None,
                 refresh_schedule_ticks=tr.refresh_schedule if tr.refresh > 1 else None,
                 freeze_point=('Raw causal depth admission before point-map keyframe insertion; '
                               'odometry, map realignment, proprioception and replanning live at 50 Hz'
                               if tr.sparse else 'Causal dense depth indices, masks and visual ages held at adapter selection')
                 if tr.refresh > 1 else None,
                 first_plan_tick=tr.plan_starts[0] if tr.plan_starts else None,
                 plan_stride_ticks=commit,
                 blend_shifts=len(tr.blend_shifts),
                 standing_fixture=tr.standing_info)
    if spec.get('trace_sanity'):
        audit['pretrigger_q_rad'] = tr.first_actions_q
        audit['plan_starts'] = tr.plan_starts
    if tr.peer is not None:
        audit['det_reg_checkpoint_sha256'] = tr.peer_sha
        audit['multimodality_geometry'] = ('First observed policy tick at or inside leading-toe distance. '
                                           'Foot z range and terminal x are target-joint forward kinematics '
                                           'relative to pelvis over the 20-tick unexecuted chunk.')
    return dict(spec=spec, metrics=row, audit=audit)


@torch.inference_mode()
def sanity():
    from baseline_models import make_model, sampler_for
    configure_fp32(601)
    obs, _, fixture = standing_fixture()
    model, diffusion, info = load_tag('waist_v2')
    native = build_sampler('waist_v2', model, diffusion, 'cfg_step2', 1.2)
    draws = noise_draws(torch.Generator(device='cuda:0').manual_seed(72120))
    shared = native.denoise(obs, *draws)
    channels = channel_sample(native, obs, *draws, 'channels', 1.)
    parity = max(float((a - b).abs().max()) for a, b in zip(shared, channels))
    assert parity < 1e-5, parity
    joint = channel_sample(native, obs, *draws, 'drop', 1.2)
    joint_channels = channel_sample(native, obs, *draws, 'channels', 1.2)
    joint_parity = max(float((a - b).abs().max()) for a, b in zip(joint, joint_channels))
    assert joint_parity < 1e-5, joint_parity
    assert float((joint[0] - shared[0]).abs().max()) > 1e-6
    reg_model = make_model('waist_det_reg', model.model_config).cuda().eval()
    reg = sampler_for(reg_model, diffusion, 'off', 1.).cuda().eval()
    generator = torch.Generator(device='cuda:0').manual_seed(60123)
    predictions = torch.stack([reg.denoise(obs, *noise_draws(generator))[0] for _ in range(16)])
    difference = float((predictions - predictions[:1]).abs().max())
    assert difference == 0.
    assert not torch.backends.cuda.matmul.allow_tf32 and not torch.backends.cudnn.allow_tf32
    assert torch.backends.cuda.math_sdp_enabled() and not torch.backends.cuda.flash_sdp_enabled()
    guard()
    return dict(passed=True, channel_shared_max_abs=parity, channel_joint_max_abs=joint_parity,
                det_reg_max_abs=difference, fixture=fixture, checkpoint_sha256=info['checkpoint_sha256'],
                disk_free_bytes={'root': shutil.disk_usage('/').free, 'data': shutil.disk_usage(BASE).free},
                disk_min_bytes={'root': 2**30, 'data': 10 * 2**30}, gpu=int(os.environ['CUDA_VISIBLE_DEVICES']))


def main():
    parser = argparse.ArgumentParser()
    selector = parser.add_mutually_exclusive_group(required=True)
    selector.add_argument('--job', type=Path)
    selector.add_argument('--sanity', action='store_true')
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    if args.sanity:
        result = sanity()
    else:
        spec = json.loads(args.job.read_text())
        stage_root = ROOT / 'stage'
        stage_root.mkdir(exist_ok=True)
        with tempfile.TemporaryDirectory(prefix='eval-', dir=stage_root) as stage:
            result = run_simulation(spec, Path(stage))
    guard()
    paper.save_json(args.output, result)


if __name__ == '__main__':
    main()
