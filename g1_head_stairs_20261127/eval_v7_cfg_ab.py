"""Paired 50 Hz evaluation of v6, v7, and two visual CFG schedules."""
import argparse
import hashlib
import json
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import time

import isaacgym  # must precede torch
import numpy as np
import torch
from scipy.ndimage import gaussian_filter

import eval_delay_gate as stairs
import policy as pol
import validate_flat_d435_r30 as flat
from collect_head_narrow_stairs import patch_clean_depth_bank, replace_once
from reference_control import ReferenceControl
from student_adapter import StudentAdapter
from substep_delay import install_substep_delay

HERE = Path(__file__).resolve().parent
ROOT = Path('/var/tmp/g1_reference_continuity_20261121')
NORM = Path('/var/tmp/g1_hardware_dp_20261123/normalizer.json')
COMMAND = HERE / 'forward_stand_command.json'
ADAPTER = Path(sys.modules[StudentAdapter.__module__].__file__).resolve()
assert hasattr(StudentAdapter, 'plan'), f'Wrong adapter: {StudentAdapter}'
assert ADAPTER == ROOT / 'eval/student_adapter.py', ADAPTER

DT = .02
SEED = 1110
W_MOVE, W_STOP = .75, .25
MODELS = {
    'v6': ('stairs_v6_weights', 'training_manifest.json'),
    'v7': ('stairs_v7_cfg_weights', 'checkpoint_manifest.json'),
}
CONFIGS = {
    'v6_s1.0': ('v6', 1., 'off'),
    'v7_s1.0': ('v7', 1., 'off'),
    'v7_s1.3_both': ('v7', 1.3, 'cfg_both'),
    'v7_s1.5_both': ('v7', 1.5, 'cfg_both'),
    'v7_s1.8_both': ('v7', 1.8, 'cfg_both'),
    'v7_best_step1': ('v7', 1.5, 'cfg_step1'),
    'v7_s1.3_step1': ('v7', 1.3, 'cfg_step1'),
    'v7_s1.8_step1': ('v7', 1.8, 'cfg_step1'),
}
CORE = tuple(CONFIGS)[:6]
FLAT_PROFILES = {
    'fwd_0.50': (.50, 0., 0.),
    'inplace_left': (0., 0., .30),
    'inplace_right': (0., 0., -.30),
    'walk_turn_left': (.50, 0., .30),
    'walk_turn_right': (.50, 0., -.30),
}
FOV = np.s_[6:48, 10:86]
FOV_SHAPE = (42, 76)
CORRUPTION = {
    'clean': dict(holes=0., bias_m=0., dy_px=0, noise_sigma=None),
    'stairs_stress': dict(holes=.35, bias_m=.15, dy_px=1, noise_sigma=.015),
    'stairs_holes_bias': dict(holes=.35, bias_m=.15, dy_px=0, noise_sigma=0.),
    'flat_holes_bias': dict(holes=.35, bias_m=.10, dy_px=0, noise_sigma=0.),
}


def sha256(path):
    with path.open('rb') as f:
        return hashlib.file_digest(f, 'sha256').hexdigest() if hasattr(hashlib, 'file_digest') else _hash_stream(f)


def _hash_stream(f):
    digest = hashlib.sha256()
    for chunk in iter(lambda: f.read(1024 * 1024), b''):
        digest.update(chunk)
    return digest.hexdigest()


def flags(name):
    model, scale, schedule = CONFIGS[name]
    directory, manifest = MODELS[model]
    return HERE / directory, manifest, scale, schedule


class FlexStudentCFG(ReferenceControl, StudentAdapter):
    def __init__(self, *args, cfg_scale, cfg_schedule, blend, **kwargs):
        super().__init__(*args, **kwargs)
        self.cfg_scale = cfg_scale
        self.cfg_schedule = cfg_schedule
        self.blend = blend
        self._za = self._zs = None
        assert self.model.attention == pol.TEMPORAL_ATTENTION
        assert self.diffusion.num_steps == 100
        self.feat_null = None

    def observation(self, bank, now):
        obs = super().observation(bank, now)
        if obs is not None:
            obs['depth'] = torch.where(obs['depth_valid'] > 0, obs['depth'], 1.0)
        return obs

    @torch.no_grad()
    def denoise(self, obs, action, state):
        b, horizon = action.shape[:2]
        feat_cond = self.model.encode_depth(obs)
        guided = self.cfg_scale != 1.
        if guided and self.feat_null is None:
            self.feat_null = self.model.encode_depth({
                'depth': torch.ones_like(obs['depth'][:1]),
                'depth_valid': torch.zeros_like(obs['depth_valid'][:1]),
            })
        if guided:
            feat_pair = torch.cat((feat_cond, self.feat_null.expand_as(feat_cond)), dim=0)
            obs_pair = {
                key: torch.cat((obs[key], obs[key]), dim=0)
                for key in ('state', 'base_velocity_valid', 'command', 'upper_reference', 'depth_age')
            }
        high = torch.full((b, horizon), 99, device=action.device, dtype=torch.long)
        middle = torch.full_like(high, 49)
        for stage, t in enumerate((high, middle)):
            if guided and (stage == 0 or self.cfg_schedule == 'cfg_both'):
                t_pair = torch.cat((t, t), dim=0)
                a_pair, s_pair, _ = self.model(obs_pair, torch.cat((action, action)), torch.cat((state, state)),
                                               t_pair, t_pair, depth_condition=feat_pair)
                a_c, a_u = a_pair.chunk(2)
                s_c, s_u = s_pair.chunk(2)
                a0 = a_u + self.cfg_scale * (a_c - a_u)
                s0 = s_u + self.cfg_scale * (s_c - s_u)
            else:
                a0, s0, _ = self.model(obs, action, state, t, t, depth_condition=feat_cond)
            if stage == 0:
                action = self.diffusion.ddim_step(action, a0, high, middle)
                state = self.diffusion.ddim_step(state, s0, high, middle)
        return a0, s0

    @torch.no_grad()
    def plan(self, obs, command, anchor_delta, diagnostic):
        b = obs['state'].shape[0]
        fresh = pol.HORIZON if self._za is None else 1
        za = torch.randn((b, fresh, pol.ACTION_DIM), device=self.device, generator=self.generator)
        zs = torch.randn((b, fresh, pol.CONTINUOUS_DIM), device=self.device, generator=self.generator)
        self._za = za if self._za is None else torch.cat((self._za[:, 1:], za), dim=1)
        self._zs = zs if self._zs is None else torch.cat((self._zs[:, 1:], zs), dim=1)
        predicted, _ = self.denoise(obs, self._za, self._zs)
        current = predicted[:, :4].clone()
        if self.previous_plan_time is not None and abs(self.now - self.previous_plan_time - DT) < 1e-5:
            delta = np.max(np.abs(command - self.previous_command), axis=1)
            weight = np.where(np.max(np.abs(command), axis=1) >= .01, W_MOVE, W_STOP)
            continuity = np.clip(1. - delta / .1, 0., 1.) if self.blend == 'flat' else delta == 0.
            prior = torch.as_tensor((1. - weight) * continuity, dtype=current.dtype, device=self.device)
            current[:, :3] = current[:, :3].lerp(self.previous_plan[:, 1:], prior[:, None, None])
        self.previous_plan, self.previous_command, self.previous_plan_time = current, command.copy(), self.now
        diagnostic['raw_prediction_costs'] = [0.]
        return current, None


def make_adapter(name, seed, pose, blend, bundle=None):
    weights, manifest, scale, schedule = flags(name)
    ad = FlexStudentCFG(NORM, weights / 'student_final.pt', weights / manifest,
                        count=1, device='cuda:0', seed=seed, ddim_steps=2,
                        default_upper_reference=pose, policy_bundle=bundle,
                        cfg_scale=scale, cfg_schedule=schedule, blend=blend)
    return ad


def blob_mask(field, fraction):
    count = round(field.size * fraction)
    mask = np.zeros(field.size, dtype=bool)
    if count:
        mask[np.argpartition(field.ravel(), -count)[-count:]] = True
    return mask.reshape(field.shape)


def patch_depth_bank(profile, stream_ids):
    """Preserve causal timing and resize while replacing invalid pixel values."""
    import recording_sensors
    patch_clean_depth_bank()
    bank = recording_sensors.DepthBank
    original_init = bank.__init__
    spec = CORRUPTION[profile]

    def initialize(self, count, seed, rectangular_occlusion=True):
        original_init(self, count, seed, rectangular_occlusion=False)
        assert len(stream_ids) == count
        self.streams = [np.random.default_rng(np.random.SeedSequence([seed, tag, 817])) for tag in stream_ids]
        self.blobs = [None] * count
        # Retain the reference clean point dropout and relative-noise ranges.
        self._noise_scale = [rng.uniform(.008, .025) for rng in self.streams]
        self._drop_prob = [rng.uniform(.01, .03) for rng in self.streams]

    def add(self, raw, when, position, quaternion, fov_rad, live):
        depth, geometry = self.resize_raw(raw)
        for eid in np.flatnonzero(live):
            rng = self.streams[eid]
            z, valid = depth[eid], geometry[eid].copy()
            if spec['dy_px']:
                z = np.roll(z, spec['dy_px'], axis=0)
                valid = np.roll(valid, spec['dy_px'], axis=0)
                valid[:spec['dy_px']] = False
            initial = int((~valid).sum())
            noisy = z + spec['bias_m']
            sigma = self._noise_scale[eid] if spec['noise_sigma'] is None else spec['noise_sigma']
            if sigma:
                noisy = noisy + rng.normal(size=z.shape).astype(np.float32) * sigma * np.abs(z)
            range_ok = np.isfinite(noisy) & (noisy > .1) & (noisy < 2.)
            range_lost = int((valid & ~range_ok).sum())
            valid &= range_ok
            point_lost = holes_lost = 0
            if profile == 'clean':
                keep = rng.random(z.shape) >= self._drop_prob[eid]
                point_lost = int((valid & ~keep).sum())
                valid &= keep
            else:
                innovation = gaussian_filter(rng.standard_normal(FOV_SHAPE), sigma=2.5, mode='reflect')
                old = self.blobs[eid]
                field = innovation if old is None else .90 * old + np.sqrt(1. - .90**2) * innovation
                self.blobs[eid] = field
                holes = blob_mask(field, spec['holes'])
                holes_lost = int((valid[FOV] & holes).sum())
                valid[FOV] &= ~holes
            losses = [initial, range_lost, point_lost, holes_lost, int(valid.sum())]
            assert sum(losses) == z.size
            filled = np.where(valid, noisy, 2.0)
            focal = 48. / np.tan(float(fov_rad[eid]) / 2)
            height, width = raw.shape[-2:]
            cx = (width / 2 + .5) * 96 / width - .5
            cy = (height / 2 + .5) * 54 / height - .5 + spec['dy_px']
            values = dict(
                depth=np.rint(np.clip(filled, .1, 2.) * 1000).astype(np.uint16),
                depth_valid=valid.astype(np.uint8), depth_time=float(when), depth_available_time=float(when + 1 / 30),
                depth_camera_pos_w=np.asarray(position[eid], np.float32),
                depth_camera_quat_xyzw=np.asarray(quaternion[eid], np.float32),
                depth_intrinsics=np.array([[focal, 0, cx], [0, focal, cy], [0, 0, 1]], np.float32),
                depth_reason_fraction=np.asarray(losses, np.float32) / z.size,
                depth_geometry_valid_ratio=float(geometry[eid].mean()),
                depth_native_geometry_fraction=np.array([
                    np.mean(raw[eid] <= .1), np.mean((raw[eid] >= 2.) & (raw[eid] < 999.)),
                    np.mean((raw[eid] >= 999.) | ~np.isfinite(raw[eid])),
                    np.mean(np.isfinite(raw[eid]) & (raw[eid] > .1) & (raw[eid] < 2.)),
                ], np.float32),
                ratio=float(valid.mean()),
            )
            assert np.all(values['depth'][~valid] == 2000)
            for key, value in values.items():
                self.data[eid][key].append(value)

    bank.__init__, bank.add = initialize, add


def depth_summary(data):
    return dict(depth_frames=len(data['ratio']), mean_valid=float(np.mean(data['ratio'])),
                mean_blob_removed_image_fraction=float(np.mean(np.asarray(data['depth_reason_fraction'])[:, 3])),
                invalid_fill_m=2.0)


def synchronized_plan_latency(adapter):
    ms = np.asarray(adapter.latencies[12:], dtype=np.float64) * 1000.
    if not len(ms):
        return None
    return dict(n=len(ms), p50_ms=float(np.median(ms)), p95_ms=float(np.percentile(ms, 95)),
                p99_ms=float(np.percentile(ms, 99)), worst_ms=float(ms.max()))


def first_time(flags):
    indices = np.flatnonzero(flags)
    return round(float(indices[0]) * DT, 2) if len(indices) else None


def guards(a, raw, active=0):
    _, unstable = flat.body_motion(a)
    bad = np.asarray(a['native_termination'], bool)
    error = np.abs(raw - a['joint_pos'])
    unstable |= ~np.isfinite(error).all(axis=1)
    gap = np.zeros(len(error), dtype=bool)
    gap[active:] = np.any(error[active:] > .8, axis=1)
    tilt_s, native_s, gap_s = first_time(unstable), first_time(bad), first_time(gap)
    return dict(triggered=any(t is not None for t in (tilt_s, native_s, gap_s)),
                tilt_or_nonfinite_s=tilt_s, native_termination_s=native_s, raw_gap_s=gap_s,
                first_raw_gap_joint=int(error[round(gap_s/DT)].argmax()) if gap_s is not None else None,
                max_raw_gap_rad=float(error[active:].max()) if active < len(error) else None)


class StairsHarness(stairs.StairsDelayHarness):
    def __init__(self, cfg, cases, name):
        self.cfg, self.cases, self.n = cfg, cases, len(cases)
        self.pose = np.asarray(json.loads((ROOT / 'reference_pose.json').read_text())['pose_rad'], np.float32)
        self.first_response = [None] * self.n
        self.adapters = []
        self.raw = np.zeros((self.n, 29), dtype=np.float32)
        self.rows = []
        bundle = None
        for _, _, _, level in cases:
            ad = make_adapter(name, cfg.seed + 370 + level - 4, self.pose, 'stairs', bundle)
            bundle = (ad.model, ad.diffusion, ad.info)
            self.adapters.append(ad)

    def save(self, eid, level, a, depth_data, info):
        _, vx, _, _ = self.cases[eid]
        pos = a['post_root_pos'] - a['root_pos'][0]
        survival = round(len(pos) * DT, 2)
        native = info['termination_reason'] == 'native_termination'
        passed = not native and survival >= self.cfg.seconds - .5 and (pos[-1, 2] >= .50 or pos[:, 2].max() >= .70)
        active = self.first_response[eid] or len(pos)
        guard = guards(a, a['raw_student_target'], active)
        self.rows.append(dict(
            level=level, vx=vx, delay_substeps=self.cfg.delay_substeps, survival_s=survival,
            dx_m=float(pos[-1, 0]), dy_m=float(pos[-1, 1]), dz_m=float(pos[-1, 2]),
            max_z_m=float(pos[:, 2].max()), guard=guard, stair_criterion=bool(passed),
            depth=depth_summary(depth_data), latency=synchronized_plan_latency(self.adapters[eid]),
            max_knee_rad=float(a['joint_pos'][:, [3, 9]].max()),
            measured_arm_max_dev_rad=float(np.abs(a['joint_pos'][:, 15:29] - self.pose).max()),
        ))
        return dict(success=bool(passed), frames=len(pos), bytes=0, depth_frames=0)


def run_stairs(args):
    levels = args.levels
    assert 1 <= len(levels) <= 4 and len(set(levels)) == len(levels), levels
    assert shutil.disk_usage('/var/tmp').free >= 6 * 2**30
    cases = [(W_MOVE, args.vx, 0, level) for level in levels]
    cfg = argparse.Namespace(root=ROOT, output=args.output, seed=args.seed, seconds=10.,
                             delay_substeps=args.delay, blind=False)
    recorder = ROOT / 'reference/teacher_recording_v2/record_episodes.py'
    sys.path.insert(0, str(recorder.parent))
    install_substep_delay(args.delay, audit_recording=True)
    patch_depth_bank(args.depth, [level - 4 for level in levels])
    harness = StairsHarness(cfg, cases, args.config)
    # Reuse the reference control and recorder substitutions, adding only raw-target audit.
    stage = stairs.HERE / 'eval_delay_gate.py'
    source = stage.read_text()
    source = replace_once(source, '            new_tgt = np.clip(raw, self.low, self.high)',
                          '            self.raw[i] = raw\n            new_tgt = np.clip(raw, self.low, self.high)')
    start = source.index('    source = recorder.read_text()', source.index('def main():'))
    stop = source.index('    if cfg.output.exists():', start)
    wiring = source[start:stop]
    wiring = replace_once(wiring, '    sys.argv = [', '''    source = replace_once(
        source, '                    action=target,action_mean=target,',
        '                    raw_student_target=STAIRS_GATE.raw.copy(),\u005cn'
        '                    action=target,action_mean=target,')
    sys.argv = [''')
    wiring = replace_once(wiring, "'--min-free-gib', '5'", "'--min-free-gib', '6'")
    # Rebind the existing actions function with the extra audit assignment.
    lo = source.index('    def actions(', source.index('class StairsDelayHarness:'))
    hi = source.index('    def save(', lo)
    from textwrap import dedent
    namespace = dict(vars(stairs))
    exec(compile(dedent(source[lo:hi]), str(stage), 'exec'), namespace)
    harness.actions = namespace['actions'].__get__(harness)
    exec(compile(dedent(wiring), str(stage), 'exec'),
         dict(vars(stairs), cfg=cfg, cases=cases, recorder=recorder, harness=harness))
    return harness.rows


class FlatReplay(flat.Replay):
    def __init__(self, cfg, schedule, stand_q):
        self.schedule = schedule
        self.profiles = cfg.profiles
        self.legacy_angle_guard = self.wait_for_command = self.teacher_baseline = False
        self.use_velocity = False
        self.settled_entry_frames = 55
        self.stand_q = stand_q
        self.pose = np.asarray(json.loads((ROOT / 'reference_pose.json').read_text())['pose_rad'], np.float32)
        n = len(self.profiles)
        self.applied = [0] * n
        self.activated = [None] * n
        self.first_response = [None] * n
        self.initial_hip_ankle_velocity = [None] * n
        self.initial_targets = np.repeat(stand_q[None, :], n, axis=0)
        self.sent = self.initial_targets.copy()
        self.raw = self.sent.copy()
        self.signs = np.ones(29, dtype=np.float32)
        self.rows = []
        self.adapters = []
        bundle = None
        for profile in self.profiles:
            index = tuple(FLAT_PROFILES).index(profile)
            ad = make_adapter(cfg.config, cfg.seed + 370 + index, self.pose, 'flat', bundle)
            bundle = (ad.model, ad.diffusion, ad.info)
            self.adapters.append(ad)

    def save(self, path, a, depth_data, info):
        i = int(path.stem.rsplit('_', 1)[-1])
        begin = self.activated[i]
        motion, unstable = flat.body_motion(a)
        n = len(motion)
        command = self.schedule[:, i, :3]
        stop = int(np.flatnonzero(np.any(command != 0., axis=1))[-1]) + 1
        failures = np.flatnonzero(unstable | np.asarray(a['native_termination'], bool))
        usable = int(failures[0]) if len(failures) else n
        survived = begin is not None and usable == len(self.schedule)
        segments = flat.score_command_tracking(command, motion, usable)
        yaw = next((s['signed_fraction'] for s in segments if s['axis'] == 'wz'), None)
        forward = (command[:usable, 0] > .25)
        measured = motion[:usable][np.any(command[:usable] != 0., axis=1)] / DT
        drift = np.median(np.abs(measured), axis=0) if len(measured) else np.full(3, np.inf)
        inactive_ok = bool((drift[~np.any(command, axis=0)] < .15).all())
        stop_v = stop_yaw = None
        if survived and n >= stop + 60:
            stop_v = float(np.median(np.linalg.norm(motion[-25:, :2] / DT, axis=1)))
            stop_yaw = float(np.median(np.abs(motion[-25:, 2] / DT)))
        passed = bool(survived and all(s['passed'] for s in segments) and inactive_ok
                      and stop_v is not None and stop_v < .15 and stop_yaw < .15)
        active = begin if begin is not None else n
        guard = guards(a, a['raw_student_target'], active)
        knee = a['joint_pos'][active:, [3, 9]]
        if not len(knee):
            knee = a['joint_pos'][:, [3, 9]]
        self.rows.append(dict(
            profile=self.profiles[i], cmd_vx=FLAT_PROFILES[self.profiles[i]][0],
            cmd_yaw=FLAT_PROFILES[self.profiles[i]][2],
            vx_actual_mean=float(np.mean(motion[:usable, 0][forward]) / DT) if forward.any() else (float(measured[:, 0].mean()) if len(measured) and not np.any(command[:, 0]) else None),
            stop_v=stop_v, stop_yaw_rad_s=stop_yaw, yaw_ratio=yaw,
            max_knee_rad=float(knee.max()), max_knee_by_leg_rad=knee.max(axis=0).tolist(),
            guard=guard, qualified=passed, survived=survived, survival_s=round(n * DT, 2),
            inactive_axes_pass=inactive_ok, command_segments=segments,
            depth=depth_summary(depth_data), latency=synchronized_plan_latency(self.adapters[i]),
        ))
        return dict(success=passed, frames=n, bytes=0, depth_frames=0)


def run_flat(args):
    args.root = ROOT
    profiles = args.profiles
    assert 1 <= len(profiles) <= 4 and len(set(profiles)) == len(profiles)
    command = json.loads(COMMAND.read_text())
    stand = np.asarray(command['stand_q'], np.float32)
    pose = np.asarray(json.loads((ROOT / 'reference_pose.json').read_text())['pose_rad'], np.float32)
    stand[15:29] = pose
    envelope_source = np.asarray(command['cmd'], np.float32)[:, 0]
    envelope = np.maximum(envelope_source, 0.) / envelope_source.max()
    start = round(command['on_seconds'] / DT)
    schedule = np.zeros((round(flat.HORIZON / DT), len(profiles), 5), np.float32)
    schedule[start:start + len(envelope), :, :3] = envelope[:, None, None] * np.array(
        [FLAT_PROFILES[p] for p in profiles], np.float32)
    schedule[:, :, 3] = np.all(schedule[:, :, :3] == 0., axis=2)
    replay = FlatReplay(args, schedule, stand)
    recorder = ROOT / 'reference/teacher_flat_collection/record_flat_episodes.py'
    sys.path.insert(0, str(recorder.parent.parent / 'teacher_recording_v2'))
    sys.path.insert(0, str(recorder.parent))
    install_substep_delay(args.delay, audit_recording=True)
    patch_depth_bank(args.depth, [tuple(FLAT_PROFILES).index(p) for p in profiles])

    # Reuse the flat validation recorder edits and add the variable batch size.
    wiring = (HERE / 'validate_flat_d435_r30.py').read_text()
    start = wiring.index('    source = recorder.read_text()', wiring.index('def main():'))
    wiring = wiring[start:wiring.index("\n\nif __name__", start)]
    wiring = replace_once(wiring, '    sys.argv = [', '''    source = replace_once(source, '    args.num_envs = ENVIRONMENTS',
                          '    args.num_envs = len(REPLAY.profiles)')
    source = replace_once(source, '    args=ap.parse_args();',
                         "    ap.add_argument('--num-envs',type=int,required=True)\u005cn    args=ap.parse_args();")
    source = replace_once(source, '    args.num_envs = len(REPLAY.profiles)',
                         '    assert args.num_envs == len(REPLAY.profiles) <= 4')
    source = replace_once(source, '    sim.dof_pos[:] = torch.as_tensor(REPLAY.stand_q)',
                          '    sim.robot_root_states[:, 3:7] = torch.tensor([0., 0., 0., 1.])\u005cn'
                          '    sim.robot_root_states[:, 7:13] = 0.\u005cn'
                          '    sim.set_actor_root_state_tensor_robots()\u005cn'
                          '    sim.dof_pos[:] = torch.as_tensor(REPLAY.stand_q)')
    sys.argv = [''')
    wiring = replace_once(wiring, "'--friction-dynamic', cfg.friction_dynamic, '--min-free-gib', '9'",
                          "'--friction-dynamic', '1.0', '--min-free-gib', '6', '--num-envs', str(len(replay.profiles))")
    wiring = replace_once(wiring, "'--friction-static', cfg.friction_static", "'--friction-static', '1.2'")
    wiring = replace_once(wiring, '"            receipt=REPLAY.save(path,a,info)"',
                          '"            receipt=REPLAY.save(path,a,bank.data[eid],info)"')
    from textwrap import dedent
    namespace = dict(vars(flat))
    base = (HERE / 'validate_flat_d435_r30.py').read_text()
    lo = base.index('    def actions(', base.index('class Replay:'))
    hi = base.index('    def save(', lo)
    actions = dedent(base[lo:hi])
    actions = replace_once(actions, '    if tick<self.settled_entry_frames:',
                           '    if tick<self.settled_entry_frames:\n        teacher = torch.as_tensor(\n'
                           '            (self.initial_targets - defaults) / scales, dtype=teacher.dtype)')
    actions = replace_once(actions, '        self.raw[i] = raw * self.signs',
                           '        raw[15:29] = np.clip(raw[15:29], self.pose - .20, self.pose + .20)\n'
                           '        self.raw[i] = raw * self.signs')
    actions = replace_once(actions,
        '        limited = np.clip(target, previous-.30, previous+.30)\n'
        '        sent = np.clip(np.clip(limited, center-self.effort/self.kp, center+self.effort/self.kp),\n'
        '                       self.low, self.high)',
        '        sent = previous\n'
        '        for _ in range(10):\n'
        '            limited = np.clip(target, sent - .030, sent + .030)\n'
        '            sent = np.clip(np.clip(limited, center - self.effort/self.kp, center + self.effort/self.kp),\n'
        '                           self.low, self.high)')
    exec(compile(actions, str(HERE / 'validate_flat_d435_r30.py'), 'exec'), namespace)
    replay.actions = namespace['actions'].__get__(replay)
    exec(compile('def _invoke():\n' + wiring + '\n_invoke()\n',
                 str(HERE / 'validate_flat_d435_r30.py'), 'exec'),
         dict(namespace, cfg=args, recorder=recorder, replay=replay, schedule=schedule))
    return replay.rows


def verify_models():
    pose = np.asarray(json.loads((ROOT / 'reference_pose.json').read_text())['pose_rad'], np.float32)
    verified = {}
    for name in CORE[:2]:
        weights, manifest, _, _ = flags(name)
        marker = json.loads((weights / 'completed.json').read_text())
        checkpoint_hash = sha256(weights / 'student_final.pt')
        manifest_hash = sha256(weights / manifest)
        assert marker['checkpoint_sha256'] == checkpoint_hash
        if 'checkpoint_manifest' in marker:
            assert marker['checkpoint_manifest'] == manifest
            assert marker['manifest_sha256'] == manifest_hash
        adapter = make_adapter(name, SEED, pose, 'stairs')
        assert adapter.info['checkpoint_sha256'] == checkpoint_hash
        assert adapter.replan_frames == 1
        verified[name.split('_')[0]] = dict(
            checkpoint=str(weights / 'student_final.pt'), checkpoint_sha256=checkpoint_hash,
            manifest=str(weights / manifest), manifest_sha256=manifest_hash,
            adapter=str(ADAPTER), replan_frames=adapter.replan_frames,
            ddims=[99, 49], alpha_bar_49=float(adapter.diffusion.alpha_bar[49]),
            depth_feature_shape=[1, pol.DEPTH_HISTORY, adapter.model.position.shape[-1]],
        )
        del adapter
    return verified


def run_offline(name):
    import h5py

    pose = np.asarray(json.loads((ROOT / 'reference_pose.json').read_text())['pose_rad'], np.float32)
    ad = make_adapter(name, SEED, pose, 'flat')
    flat_path = HERE / 'flat_clean_62001/episode_000.h5'
    stair_path = HERE / 'stairs_dly25_72101/episode_000.h5'
    real_path = HERE / 'real_wooden_stairs_probe.npz'
    # Left knee peaks at 127 and 160 bound one steady, straight walking stride.
    phases = 127 + (np.arange(8) * (160 - 127) // 8)
    stair_tick = 173  # first left step lift, measured knee 1.29 rad and rising
    noise_seed = 727701
    hole_seed = 727702

    def history(f, ticks):
        ids = f['depth_selected_indices'][ticks]
        assert (ids >= 0).all()
        depth, mask = f['depth'][:], f['depth_valid'][:]
        return depth[ids].astype(np.float32) / 1000., mask[ids] >= .5, ids.tolist()

    with h5py.File(flat_path) as f:
        idx = phases[:, None] - np.arange(9, -1, -1)[None, :]
        state = f['state'][:][idx].copy()
        state[..., 61:64] = 0.
        command = f['command'][:][idx, :3]
        assert np.allclose(command[..., 0], .45) and np.all(command[..., 1:] == 0.)
        reference = np.ones((8, 10, 15), np.float32)
        reference[..., :14] = pose
        flat_depth, flat_mask, flat_ids = history(f, phases)
        age = f['depth_selected_age'][phases]
    with h5py.File(stair_path) as f:
        stair_depth, stair_mask, stair_ids = history(f, [stair_tick])
        stair_record = dict(
            step=stair_tick, time_s=float(f['time'][stair_tick]),
            left_knee_rad=float(f['joint_pos'][stair_tick, 3]),
            left_knee_target_rad=float(f['action'][stair_tick, 3]),
            left_foot_sole_z_pelvis_m=float(f['foot_sole_pos'][stair_tick, 0, 2]),
            level=int(f.attrs['terrain_level']), source_delay_substeps=int(f.attrs['delay_substeps']),
        )

    def broadcast(x):
        return np.broadcast_to(x, (8, pol.DEPTH_HISTORY, 54, 96)).copy()

    with np.load(real_path) as probe:
        real_depth = broadcast(probe['real_d'])
        real_mask = broadcast(probe['real_mh'] >= .5)
        probe_alt_valid = float((probe['real_ms'] >= .5).mean())
    rng = np.random.default_rng(hole_seed)
    field = gaussian_filter(rng.standard_normal(FOV_SHAPE), sigma=2.5, mode='reflect')
    visual = {'flat': (flat_depth, flat_mask, 0., 0.)}
    for label, frac, bias in (
        ('sim_clean', 0., 0.), ('sim_holes30', .30, 0.), ('sim_holes45', .45, 0.),
        ('sim_bias15', 0., .15), ('sim_bias20', 0., .20), ('sim_holes35_bias15', .35, .15),
    ):
        visual[label] = (broadcast(stair_depth), broadcast(stair_mask), frac, bias)
    visual['wood_native'] = (real_depth, real_mask, 0., 0.)
    visual['wood_closer30'] = (real_depth, real_mask, 0., -.30)

    def norm(key, array):
        stats = ad.stats[key]
        width = array.shape[-1]
        return (array - np.asarray(stats['mean'][:width], np.float32)) / np.asarray(stats['std'][:width], np.float32)

    def tensor(x):
        return torch.as_tensor(np.ascontiguousarray(x), device=ad.device)

    obs = dict(state=tensor(norm('state', state)), command=tensor(norm('command', command)),
               base_velocity_valid=tensor(np.zeros((8, 10), dtype=bool)),
               upper_reference=tensor(reference), depth_age=tensor(age))
    generator = torch.Generator(device=ad.device).manual_seed(noise_seed)
    za = torch.randn((8, pol.HORIZON, pol.ACTION_DIM), device=ad.device, generator=generator)
    zs = torch.randn((8, pol.HORIZON, pol.CONTINUOUS_DIM), device=ad.device, generator=generator)
    mean, std = [np.asarray(ad.stats['action'][key], np.float32) for key in ('mean', 'std')]

    def summarize(knee):
        peaks = knee.max(axis=1)
        dominant = peaks.max(axis=1)
        return dict(kn_mean=float(dominant.mean()), kn_max=float(dominant.max()),
                    max_leg_diff=float(np.abs(peaks[:, 0] - peaks[:, 1]).max()),
                    max_instantaneous_leg_diff=float(np.abs(knee[..., 0] - knee[..., 1]).max()),
                    kn_per_phase=dominant.tolist(), kn_by_leg_per_phase=peaks.tolist())

    results = {}
    for label, (depth, mask, holes, bias) in visual.items():
        mask = mask.copy()
        depth = (depth + bias).clip(.1, 2.)
        if holes:
            mask[..., 6:48, 10:86] &= ~blob_mask(field, holes)
        filled = np.where(mask, depth, 2.0)
        assert np.all(filled[~mask] == 2.)
        normalized = np.where(mask, (filled - 1.05) / .95, np.float32(1.0))
        a0, _ = ad.denoise(dict(obs, depth=tensor(normalized[:, :, None]),
                                depth_valid=tensor(mask.astype(np.float32)[:, :, None])), za, zs)
        predicted = a0.cpu().numpy() * std + mean
        knees = predicted[..., [3, 9]]
        measures = dict(horizon_20=summarize(knees), horizon_4=summarize(knees[:, :4]),
                        first_action=summarize(knees[:, :1]))
        for kind, series in measures.items():
            delta = np.asarray(series['kn_per_phase']) - np.asarray(
                results['flat']['metrics'][kind]['kn_per_phase'] if label != 'flat' else series['kn_per_phase'])
            series.update(d_kn=float(delta.mean()), d_kn_max=float(delta.max()), d_kn_per_phase=delta.tolist())
        results[label] = dict(holes_fraction_fov=holes, bias_m=bias, valid_fraction=float(mask.mean()),
                              metrics=measures)
    return dict(
        flat_source=str(flat_path), flat_frames=phases.tolist(), flat_depth_frames=flat_ids,
        stair_source=str(stair_path), stair_frame=stair_record, stair_depth_frames=stair_ids[0],
        real_source=str(real_path), real_mask='real_mh >= 0.5', real_ms_valid_fraction=probe_alt_valid,
        noise_seed=noise_seed, hole_seed=hole_seed,
        perturbation='clip valid biased depths to [0.1,2.0]; invalid pixels always 2.0m',
        results=results,
    )


def suite():
    result_path = HERE / 'v7_cfg_ab_results.json'
    source = Path(__file__).resolve()
    assert shutil.disk_usage('/var/tmp').free >= 6 * 2**30

    def write_result():
        pending = result_path.with_suffix('.json.pending')
        pending.write_text(json.dumps(data, indent=2, allow_nan=False) + '\n')
        pending.replace(result_path)

    if result_path.exists():
        data = json.loads(result_path.read_text())
        assert data['evaluator_sha256'] == sha256(source), 'Existing results belong to another evaluator'
    else:
        data = dict(
            complete=False, evaluator_sha256=sha256(source), base_seed=SEED,
            normalizer=str(NORM), normalizer_sha256=sha256(NORM),
            camera_sha256=sha256(HERE / 'camera.json'), reference_sha256=sha256(ROOT / 'reference_pose.json'),
            sources={str(path.relative_to(path.parent)): sha256(path) for path in (
                HERE / 'eval_delay_gate.py', HERE / 'validate_flat_d435_r30.py', HERE / 'substep_delay.py',
                ADAPTER, ROOT / 'src/policy.py', ROOT / 'reference/teacher_recording_v2/record_episodes.py',
                ROOT / 'reference/teacher_flat_collection/record_flat_episodes.py',
            )},
            control=dict(policy_hz=50, physics_substep_ms=5, simulated_limiter_ticks_per_action=10,
                         limiter_tick_hz=500, rate_limit_rad_per_tick=.03, arm_clamp_rad=.20,
                         torque_limit=True, shifted_noise=True, ddim_steps=[99, 49], w_move=W_MOVE, w_stop=W_STOP),
            corruption=dict(profiles=CORRUPTION, active_fov_rows=[6,47], active_fov_columns=[10,85],
                            hole_temporal_ar=.90, hole_gaussian_sigma_px=2.5, invalid_depth_m=2.0,
                            bias_policy='values outside (0.1, 2.0) are invalid', depth_capture_hz=30,
                            depth_availability_delay_s=1/30),
            flat_schedule=dict(source=str(COMMAND), horizon_s=flat.HORIZON, stand_entry_frames=55,
                               profiles=FLAT_PROFILES),
            seeds=dict(ddim='base+370+level-4 or base+370+profile ordinal',
                       depth='SeedSequence([base+9000, level-4 or profile ordinal, 817])'),
            configs={key: dict(model=v[0], scale=v[1], schedule=v[2]) for key, v in CONFIGS.items()},
            run_records={}, gates={}, failures={},
        )

    def child(key, task, *args, expect_output=False):
        if key in data['run_records']:
            return data['run_records'][key]['payload']
        free = shutil.disk_usage('/var/tmp').free
        if free < 6 * 2**30:
            raise RuntimeError(f'Disk reserve reached before {key}: {free} bytes')
        started = time.monotonic()
        print('START', key, flush=True)
        with tempfile.TemporaryDirectory(prefix='.stage3-eval-', dir=HERE) as tmp:
            argv = [sys.executable, '-u', str(source), task, *map(str, args)]
            if expect_output:
                argv.extend(['--output', str(Path(tmp) / 'metrics')])
            run = subprocess.run(argv, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                                 text=True, cwd=HERE, timeout=240)
            lines = run.stdout.splitlines()
            prefix = 'STAGE3_RESULT '
            result_lines = [line[len(prefix):] for line in lines if line.startswith(prefix)]
            if run.returncode or len(result_lines) != 1:
                data['failures'][key] = dict(returncode=run.returncode, last_lines=lines[-55:])
                write_result()
                raise RuntimeError(f'{key} returned {run.returncode}\n' + '\n'.join(lines[-55:]))
            payload = json.loads(result_lines[0])
        data['failures'].pop(key, None)
        seconds = round(time.monotonic() - started, 2)
        data['run_records'][key] = dict(payload=payload, wall_seconds=seconds, free_bytes_before=free)
        write_result()
        print('DONE', key, seconds, flush=True)
        return payload

    def stair_run(gate, point, name, vx, delay, depth, levels):
        key = f'{gate}/{point}/{name}'
        rows = child(key, 'stairs', '--config', name, '--levels', *levels, '--vx', vx,
                     '--delay', delay, '--depth', depth, expect_output=True)
        assert [row['level'] for row in rows] == list(levels)
        target = data['gates'].setdefault(gate, {}).setdefault(point, {})
        target[name] = dict(levels=rows, mean_dz_m=float(np.mean([r['dz_m'] for r in rows])))
        write_result()

    def flat_run(name, depth):
        profiles = list(FLAT_PROFILES)
        rows = []
        for index, batch in enumerate((profiles[:3], profiles[3:])):
            rows.extend(child(f'gate3/{depth}/{name}/batch{index + 1}', 'flat', '--config', name,
                              '--profiles', *batch, '--delay', 4, '--depth', depth, expect_output=True))
        assert [row['profile'] for row in rows] == profiles
        data['gates'].setdefault('gate3', {}).setdefault(depth, {})[name] = rows
        write_result()

    def primary(name):
        for delay in (3, 5):
            stair_run('gate1', f'd{delay}_vx045', name, .45, delay, 'clean', (4, 5, 6, 7))
        stair_run('gate2', 'd4_full_stress', name, .40, 4, 'stairs_stress', (4, 5, 6))
        for depth in ('clean', 'flat_holes_bias'):
            flat_run(name, depth)

    def score(name):
        g = data['gates']
        clean = [r for p in ('d3_vx045', 'd5_vx045') for r in g['gate1'][p][name]['levels']]
        stress = g['gate2']['d4_full_stress'][name]['levels']
        flat_rows = [r for p in ('clean', 'flat_holes_bias') for r in g['gate3'][p][name]]
        hard_guards = sum(r['guard']['native_termination_s'] is not None or
                          r['guard']['tilt_or_nonfinite_s'] is not None for r in clean + stress + flat_rows)
        return (-hard_guards, sum(r['qualified'] for r in flat_rows),
                sum(r['stair_criterion'] for r in stress), sum(r['stair_criterion'] for r in clean),
                float(np.mean([r['dz_m'] for r in stress])),
                float(np.mean([r['dz_m'] for r in clean])))

    data['checkpoints'] = child('verify', 'verify')
    for name in CORE:
        primary(name)
        data['gates'].setdefault('gate4', {})[name] = child(f'gate4/{name}', 'offline', '--config', name)
        write_result()

    guided = list(CORE[2:])
    both = max(CORE[2:5], key=score)
    reference = 'v7_s1.5_both'
    selected_extra = None
    best_score, ref_score = score(both), score(reference)
    if both != reference and (best_score[:4] > ref_score[:4] or best_score[4] >= ref_score[4] + .10):
        selected_extra = both.replace('_both', '_step1')
        primary(selected_extra)
        data['gates']['gate4'][selected_extra] = child(f'gate4/{selected_extra}', 'offline',
                                                      '--config', selected_extra)
        guided.append(selected_extra)

    ranked = sorted(guided, key=score, reverse=True)
    data['selection'] = dict(
        ranking=ranked, scores={name: score(name) for name in [*CORE[:2], *ranked]},
        score_columns=['negative_hard_guards', 'flat_qualified_count', 'stress_stair_criterion_count',
                       'clean_stair_criterion_count', 'stress_mean_dz_m', 'clean_mean_dz_m'],
        other_step1_trigger='best both-step scale outranks 1.5 on first four metrics or gains >=0.10m stress mean dz',
        additional_step1=selected_extra, top2=ranked[:2], best_cfg=ranked[0],
    )
    write_result()
    for name in (*CORE[:2], *ranked[:2]):
        stair_run('gate1', 'd5_vx035', name, .35, 5, 'clean', (4, 5, 6, 7))
    for name in ('v7_s1.0', ranked[0]):
        stair_run('gate2', 'd5_holes_bias', name, .40, 5, 'stairs_holes_bias', (4, 5, 6))
    data['complete'] = True
    data['final_var_tmp_free_bytes'] = shutil.disk_usage('/var/tmp').free
    write_result()
    print('COMPLETE', result_path, 'records', len(data['run_records']), flush=True)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('task', choices=('stairs', 'flat', 'verify', 'offline', 'suite'))
    p.add_argument('--config', choices=CONFIGS)
    p.add_argument('--output', type=Path)
    p.add_argument('--levels', type=int, nargs='+')
    p.add_argument('--profiles', nargs='+', choices=FLAT_PROFILES)
    p.add_argument('--vx', type=float)
    p.add_argument('--delay', type=int, choices=(3, 4, 5))
    p.add_argument('--depth', choices=CORRUPTION)
    p.add_argument('--seed', type=int, default=SEED)
    args = p.parse_args()
    if args.task == 'verify':
        payload = verify_models()
    elif args.task == 'suite':
        return suite()
    elif args.task == 'offline':
        payload = run_offline(args.config)
    elif args.task == 'stairs':
        payload = run_stairs(args)
    else:
        payload = run_flat(args)
    print('STAGE3_RESULT ' + json.dumps(payload, allow_nan=False), flush=True)


if __name__ == '__main__':
    main()
