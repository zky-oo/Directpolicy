"""Closed-loop G1 head-D435i paper evaluator. See --help for single batches and Suite A."""
import argparse
from collections import deque
from dataclasses import dataclass
import fcntl
import json
import math
import os
from pathlib import Path
import shutil
import statistics
import subprocess
import sys
import tempfile
import time
import traceback

HERE = Path(__file__).resolve().parent
ROOT = Path('/var/tmp/g1_reference_continuity_20261121')
NORM = Path('/var/tmp/g1_hardware_dp_20261123/normalizer.json')
COMMAND = HERE / 'forward_stand_command.json'
POSE = ROOT / 'reference_pose.json'
CONTROL_DT, PHYSICS_DT = .020, .002
W_MOVE, W_STOP = .75, .25
RATE, ARM, STOP_SPEED = .030, .20, .15
SEEDS = (501, 502, 503)
PROFILES = {
    'fwd_0.50': (.50, 0., 0.),
    'inplace_left': (0., 0., .30),
    'inplace_right': (0., 0., -.30),
    'fwd_0.35': (.35, 0., 0.),
    'walk_turn_left': (.50, 0., .30),
    'walk_turn_right': (.50, 0., -.30),
}
PROFILE_BATCHES = [tuple(PROFILES)[:3], tuple(PROFILES)[3:]]
PINS = {
    'v6': '6973e28738621499f2475d4fb7ea0aa88238c1f4796355f7360219ff51248017',
    'v8': 'b6fab949a56601fda7b751d8f03ca8ed1a04b07fb0d566f05cff05feb34a55cc',
}


@dataclass(frozen=True)
class Config:
    model: str
    cfg_mode: str = 'off'
    cfg_scale: float = 1.
    guidance_mode: str = 'standard'
    guidance_scale: float = 0.


BASELINES = {
    'teacher': Config('teacher'),
    'v6_s1.0': Config('v6'),
    'v8_s1.0': Config('v8'),
    **{f'v8_step1_s{s}': Config('v8', 'cfg_step1', s) for s in (1.5, 2., 2.5, 3.)},
    'v8_both_s2.0': Config('v8', 'cfg_both', 2.),
}
SCREEN = {
    f'v8_cg_{short}_{s}': Config('v8', guidance_mode=mode, guidance_scale=s)
    for short, mode in (('std', 'standard'), ('coh', 'coherent')) for s in (.5, 1.)
}
METRICS = (
    'vx_actual_mean', 'vx_rmse_m_s', 'vx_ratio', 'yaw_actual_mean', 'yaw_ratio', 'yaw_rmse_rad_s',
    'rise_time_s', 'vx_rise_time_s', 'yaw_rise_time_s', 'stop_speed_m_s', 'stop_time_s',
    'stop_first_below_s', 'stop_yaw_abs_mean_rad_s', 'survival_rate', 'survival_s',
    'hard_guard_count', 'max_knee_rad', 'plan_ms_mean', 'plan_ms_p95',
)
SCREEN_RULE = (
    'Lexicographically maximize physical survivors, then minimize episodes with any hard guard, '
    'then minimize the equal-weight mean of normalized active-axis tracking RMSE and settled stop cost, '
    'then minimize total hard-guard ticks. Exact ties follow screen order. Tracking uses active-axis '
    'RMSE divided by target magnitude, then averages axes per episode and episodes equally. Missing '
    'tracking receives 2. Stop cost averages settled planar speed and absolute yaw rate, each divided '
    'by 0.15, and assigns 2 to each missing stop metric.'
)


def sha256(path):
    import hashlib
    digest = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b''):
            digest.update(chunk)
    return digest.hexdigest()


def model_files(model):
    directory = HERE / ('stairs_v6_weights' if model == 'v6' else 'stairs_v8_cmdcfg_weights')
    return directory / 'student_final.pt', directory / 'training_manifest.json'


def verify_pins():
    verified = {}
    for model, expected in PINS.items():
        checkpoint, manifest = model_files(model)
        marker = json.loads((checkpoint.parent / 'completed.json').read_text())
        actual, manifest_hash = sha256(checkpoint), sha256(manifest)
        if actual != expected or marker['checkpoint_sha256'] != expected:
            raise ValueError(f'{model} checkpoint hash mismatch')
        marker_manifest = marker.get('training_manifest', marker.get('checkpoint_manifest', manifest.name))
        if marker_manifest != manifest.name or marker.get('manifest_sha256', manifest_hash) != manifest_hash:
            raise ValueError(f'{model} manifest mismatch')
        verified[model] = dict(checkpoint=str(checkpoint), checkpoint_sha256=actual,
                               manifest=str(manifest), manifest_sha256=manifest_hash)
    return verified


def record_paths(mode):
    reference = ROOT / 'reference'
    folder, name = (('teacher_flat_collection', 'record_flat_episodes.py') if mode == 'flat'
                    else ('teacher_recording_v2', 'record_episodes.py'))
    return reference / folder / name


def save_json(path, data):
    path = Path(path)
    with tempfile.NamedTemporaryFile(mode='w', dir=path.parent, prefix=f'.{path.name}.',
                                     suffix='.tmp', delete=False) as stream:
        temporary = Path(stream.name)
        try:
            json.dump(data, stream, indent=2, allow_nan=False)
            stream.write('\n')
            stream.flush()
            os.fsync(stream.fileno())
            os.replace(temporary, path)
        finally:
            temporary.unlink(missing_ok=True)


def disk_check():
    free = shutil.disk_usage('/var/tmp').free
    if free < 6 * 2**30:
        raise RuntimeError(f'/var/tmp disk reserve reached: {free} bytes available')
    return free


def run_batch(args, config, output):
    import isaacgym  # must precede torch
    import numpy as np
    import torch

    import policy as pol
    import validate_flat_d435_r30 as flat
    from cmdcfg_policy import TwoPassCmdCFG, load_cmdcfg_policy, with_command_valid
    from coherent_velocity_guidance import coherent_update
    from eval_v7_cfg_ab import patch_depth_bank
    from reference_control import ReferenceControl
    from student_adapter import StudentAdapter
    from holosoma.managers.action.terms.joint_control import JointPositionActionTerm
    from substep_delay import audit_delayed_targets

    adapter_path = Path(sys.modules[StudentAdapter.__module__].__file__).resolve()
    assert hasattr(StudentAdapter, 'plan') and adapter_path == ROOT / 'eval/student_adapter.py'

    class GuidedCmdCFG(TwoPassCmdCFG):
        def classifier_guided(self, diffusion, obs, action, state, command, normalizer):
            features = self.model.encode_depth(obs)
            high = self.high.expand_as(action[..., 0])
            middle = self.middle.expand_as(high)
            a0, s0, _ = self.model(obs, action, state, high, high, depth_condition=features)
            with torch.inference_mode(False), torch.enable_grad():
                if config.guidance_mode == 'coherent':
                    s0, _ = coherent_update(s0, normalizer, command, config.guidance_scale)
                else:
                    leaf = s0.detach().clone().float().requires_grad_(True)
                    physical_cmd = command.detach().clone().float()
                    mean, std = (torch.tensor(normalizer[key], device=leaf.device, dtype=torch.float32)
                                 for key in ('mean', 'std'))
                    contacts = leaf.new_zeros((*leaf.shape[:-1], 4))
                    cost = pol.velocity_cost(pol.full_state(leaf, contacts), physical_cmd, mean, std)
                    gradient, = torch.autograd.grad(cost, leaf)
                    if not torch.isfinite(gradient).all():
                        raise RuntimeError('Nonfinite velocity-cost guidance gradient')
                    s0 = (leaf - config.guidance_scale * gradient).detach()
            action = diffusion.ddim_step(action, a0, high, middle)
            state = diffusion.ddim_step(state, s0, high, middle)
            a0, s0, _ = self.model(obs, action, state, middle, middle, depth_condition=features)
            return a0, s0

    class FlexCmdCFGStudent(ReferenceControl, StudentAdapter):
        def __init__(self, seed, pose, bundle):
            checkpoint, manifest = model_files(config.model)
            if bundle is None and config.model == 'v8':
                bundle = load_cmdcfg_policy(checkpoint, NORM, 'cuda:0', manifest)
            super().__init__(NORM, checkpoint, manifest, count=1, device='cuda:0', seed=seed,
                             ddim_steps=2, default_upper_reference=pose, policy_bundle=bundle)
            assert self.replan_frames == 1 and self.info['checkpoint_sha256'] == PINS[config.model]
            assert self.model.attention == pol.TEMPORAL_ATTENTION
            self.sampler = GuidedCmdCFG(self.model, self.diffusion, config.cfg_mode,
                                        config.cfg_scale).to(self.device).eval()
            self.noise = None
            self.plan_ms = []
            self.guided_replans = 0

        def plan(self, obs, command, anchor_delta, diagnostic):
            torch.cuda.synchronize(self.device)
            start = time.perf_counter()
            fresh = pol.HORIZON if self.noise is None else 1
            tail = tuple(torch.randn((1, fresh, dim), device=self.device, generator=self.generator)
                         for dim in (pol.ACTION_DIM, pol.CONTINUOUS_DIM))
            self.noise = tail if self.noise is None else tuple(
                torch.cat((prior[:, 1:], new), dim=1) for prior, new in zip(self.noise, tail))
            obs = dict(obs, depth=torch.where(obs['depth_valid'] > 0, obs['depth'], 1.))
            if config.model == 'v8':
                obs = with_command_valid(obs, True)
            if config.guidance_scale:
                physical_command = torch.as_tensor(command, device=self.device)
                action, state = self.sampler.classifier_guided(self.diffusion, obs, *self.noise, physical_command,
                                                               self.stats['future_state'])
                self.guided_replans += 1
            else:
                action, state = self.sampler.denoise(obs, *self.noise)
            if not torch.isfinite(action).all() or not torch.isfinite(state).all():
                raise RuntimeError('Nonfinite DDIM trajectory')
            current = action[:, :4].clone()
            if self.previous_plan_time is not None and abs(self.now - self.previous_plan_time - CONTROL_DT) < 1e-5:
                delta = np.abs(command - self.previous_command).max(axis=1)
                moving = np.abs(command).max(axis=1) >= .01
                continuity = np.clip(1. - delta / .1, 0., 1.) if args.mode == 'flat' else delta == 0.
                weight = torch.as_tensor(np.where(moving, 1.-W_MOVE, 1.-W_STOP) * continuity,
                                         dtype=current.dtype, device=self.device)
                current[:, :3] = current[:, :3].lerp(self.previous_plan[:, 1:], weight[:, None, None])
            self.previous_plan = current
            self.previous_plan_time = self.now
            self.previous_command = command.copy()
            diagnostic.update(raw_prediction_costs=[])
            torch.cuda.synchronize(self.device)
            self.plan_ms.append((time.perf_counter() - start) * 1000.)
            return current, None

    torch.set_num_threads(2)
    recording = json.loads(COMMAND.read_text())
    stand = np.asarray(recording['stand_q'], np.float32)
    pose = np.asarray(json.loads(POSE.read_text())['pose_rad'], np.float32)
    stand[15:] = pose
    names = args.profiles if args.mode == 'flat' else [f'stairs_L{level}' for level in args.levels]
    targets = np.array([PROFILES[name] for name in names] if args.mode == 'flat'
                       else [(args.vx, 0., 0.) for _ in names], np.float32)
    stream_ids = [tuple(PROFILES).index(name) for name in names] if args.mode == 'flat' else args.levels
    n = len(names)
    steps = round(args.seconds / CONTROL_DT)
    schedule = np.zeros((steps, n, 5), np.float32)
    if args.mode == 'flat':
        start = round(recording['on_seconds'] / CONTROL_DT)
        vx = np.asarray(recording['cmd'], np.float32)[:, 0]
        envelope = np.maximum(vx, 0.) / vx.max()
        release = start + len(envelope)
        if release + 25 > steps:
            raise ValueError('The flat replay requires the full envelope and 0.5 s settled stop')
        schedule[start:release, :, :3] = envelope[:, None, None] * targets[None]
        plateau = start + np.flatnonzero(envelope == 1.)
    else:
        start, release = 0, steps
        schedule[:, :, :3] = targets
        plateau = np.arange(min(steps, 50), steps)
    schedule[:, :, 3] = np.all(schedule[:, :, :3] == 0., axis=2)
    delay_ticks = (5 * args.delay_substeps + 1) // 2
    substeps = round(CONTROL_DT / PHYSICS_DT)

    class Harness:
        def __init__(self):
            self.adapters = []
            self.first_response = [None] * n
            self.rows = {}
            self.raw = np.repeat(stand[None], n, axis=0)
            bundle = None
            if config.model != 'teacher':
                for tag in stream_ids:
                    adapter = FlexCmdCFGStudent(args.seed + 370 + tag, pose, bundle)
                    bundle = (adapter.model, adapter.diffusion, dict(adapter.info))
                    self.adapters.append(adapter)

        def configure(self, term, limits):
            self.lower = torch.as_tensor(limits[:, 0] + .025, device=term.env.device)
            self.upper = torch.as_tensor(limits[:, 1] - .025, device=term.env.device)
            reference = torch.as_tensor(pose, device=term.env.device)
            self.lower[15:] = torch.maximum(self.lower[15:], reference - ARM)
            self.upper[15:] = torch.minimum(self.upper[15:], reference + ARM)
            self.standing = torch.as_tensor(stand, device=term.env.device).expand(n, -1).clone()
            self.sent = self.standing.clone()
            self.delay_line = deque([self.standing] * delay_ticks)
            term.delayed_target_substep = term.dof_pos_substep.clone()
            assert term.env.robot_config.control.clip_torques
            assert term.dof_pos_substep.shape[1] == substeps
            assert not getattr(term.env, '_randomize_ctrl_delay', False)

        def actions(self, tick, teacher, state, bank, when, defaults, scales, live):
            desired = np.repeat(stand[None], n, axis=0)
            for i in np.flatnonzero(live):
                if config.model == 'teacher':
                    raw = defaults[i] + teacher[i].numpy() * scales
                    ready = True
                else:
                    class DepthView:
                        data = [bank.data[i]]
                        def select(self, _, now):
                            return bank.select(i, now)
                    command = schedule[tick, i:i+1, :3].copy()
                    if args.mode == 'stairs' and (self.first_response[i] is None or
                            (tick - self.first_response[i]) * CONTROL_DT <= .4):
                        command[:] = 0.
                    adapter = self.adapters[i]
                    action = adapter.step(state[i:i+1], np.array([False]), DepthView(),
                                          when, defaults[i:i+1], scales, command)
                    raw = defaults[i] + action.numpy()[0] * scales
                    ready = adapter.ready
                if ready and self.first_response[i] is None:
                    self.first_response[i] = tick
                first = self.first_response[i]
                alpha = min(1., (tick - first) * CONTROL_DT / .4) if first is not None else 0.
                desired[i] = stand + alpha * (raw - stand)
            desired[:, 15:] = np.clip(desired[:, 15:], pose - ARM, pose + ARM)
            self.raw[:] = desired
            return torch.as_tensor((desired - defaults) / scales, dtype=torch.float32)

        def save(self, eid, a, depth, info):
            motion, tilt = flat.body_motion(a)
            motion /= CONTROL_DT
            count = len(motion)
            native = a['native_termination'].astype(bool)
            fault = tilt | native | ~np.isfinite(a['joint_pos']).all(axis=1)
            first_fault = np.flatnonzero(fault)
            usable = int(first_fault[0]) if len(first_fault) else count
            survival = usable == steps and info['termination_reason'] != 'native_termination'
            raw_gap = np.abs(a['raw_target'] - a['joint_pos'])
            first = self.first_response[eid]
            raw_guard = (raw_gap > .8).any(axis=1) & (np.arange(count) >= (count if first is None else first))
            hard_guard = fault | raw_guard | ~np.isfinite(raw_gap).all(axis=1)
            applied = a['physics_q_target_applied'].reshape(-1, 29)
            rate = float(np.abs(np.diff(np.vstack((stand, applied)), axis=0)).max())
            arm = float(np.abs(applied[:, 15:] - pose).max())
            assert rate <= RATE + 1e-6 and arm <= ARM + 1e-6, (rate, arm)
            depth_values, masks = np.asarray(depth['depth']), np.asarray(depth['depth_valid'])
            assert np.all(depth_values[masks == 0] == 2000)
            positions = a['post_root_pos'] - a['root_pos'][0]
            row = dict(profile=names[eid], target_vx=float(targets[eid, 0]), target_yaw=float(targets[eid, 2]),
                       frames=count, survival_s=usable * CONTROL_DT, survival_rate=int(survival),
                       hard_guard_count=int(hard_guard.sum()), raw_gap_guard_count=int(raw_guard.sum()),
                       tilt_guard_count=int(tilt.sum()), native_termination_count=int(native.sum()),
                       termination_reason=info['termination_reason'], max_knee_rad=float(a['joint_pos'][:, [3, 9]].max()),
                       max_applied_target_delta_rad=rate, max_applied_arm_delta_rad=arm,
                       torque_saturated_fraction=info['actual_torque_saturation_fraction'],
                       depth_frames=len(depth_values), depth_valid_mean=float(np.mean(depth['ratio'])),
                       first_response_s=None if first is None else first * CONTROL_DT,
                       tracking_frames=int((plateau < usable).sum()), dx_m=float(positions[-1, 0]),
                       dy_m=float(positions[-1, 1]), dz_m=float(positions[-1, 2]),
                       max_z_m=float(positions[:, 2].max()), teacher_checkpoint_sha256=info['checkpoint_sha256'],
                       terrain_geometry_sha256=info['terrain_geometry_sha256'])
            if args.mode == 'stairs':
                row.update(level=args.levels[eid], stair_criterion=bool(
                    survival and (row['dz_m'] >= .50 or row['max_z_m'] >= .70)))
            ages = {}
            for axis, i, error_name in (('vx', 0, 'vx_rmse_m_s'), ('yaw', 2, 'yaw_rmse_rad_s')):
                target = targets[eid, i]
                window = motion[plateau[plateau < usable], i]
                if len(window):
                    actual = float(window.mean())
                    row.update({f'{axis}_actual_mean': actual, error_name: float(np.sqrt(np.mean((window - target)**2))),
                                f'{axis}_ratio': actual / float(target) if target else None})
                else:
                    row.update({f'{axis}_actual_mean': None, error_name: None, f'{axis}_ratio': None})
                hits = (np.flatnonzero(motion[start:min(release, usable), i] * np.sign(target) >= .8 * abs(target))
                        if target else [])
                ages[axis] = (int(hits[0]) + 1) * CONTROL_DT if len(hits) else None
                row[f'{axis}_rise_time_s'] = ages[axis]
            active_rises = [ages[axis] for axis, i in (('vx', 0), ('yaw', 2)) if targets[eid, i] != 0]
            row['rise_time_s'] = max(active_rises) if active_rises and None not in active_rises else None
            speed = np.linalg.norm(motion[release:usable, :2], axis=1)
            below = np.flatnonzero(speed < STOP_SPEED)
            above = np.flatnonzero(speed >= STOP_SPEED)
            stays = int(above[-1]) + 1 if len(above) else 0
            settled = survival and release <= steps - 25
            row.update(stop_speed_m_s=float(speed[-25:].mean()) if settled else None,
                       stop_yaw_abs_mean_rad_s=float(np.abs(motion[steps - 25:steps, 2]).mean()) if settled else None,
                       stop_time_s=(stays + 1) * CONTROL_DT if settled and stays < len(speed) else None,
                       stop_first_below_s=(int(below[0]) + 1) * CONTROL_DT if len(below) else None)
            durations = self.adapters[eid].plan_ms if self.adapters else []
            if self.adapters:
                ad = self.adapters[eid]
                assert len(durations) == ad.replans == ad.student_steps
                assert ad.guided_replans == (ad.replans if config.guidance_scale else 0)
            row.update(plan_ms=durations, plan_ms_mean=float(np.mean(durations)) if durations else None,
                       plan_ms_p95=float(np.percentile(durations, 95)) if durations else None,
                       replans=len(durations), guidance_updates=len(durations) if config.guidance_scale else 0)
            self.rows[names[eid]] = row
            return dict(success=survival, frames=count, bytes=0, depth_frames=len(depth_values))

    harness = Harness()
    original_process = JointPositionActionTerm.process_actions
    original_apply = JointPositionActionTerm.apply_actions

    def process(term, actions):
        original_process(term, actions)
        if hasattr(term, 'delayed_target_substep'):
            term.paper_desired = term.env.default_dof_pos + term._actions_after_delay * term.action_scales

    def apply(term):
        if hasattr(term, 'paper_desired'):
            harness.delay_line.append(term.paper_desired)
            delayed = harness.delay_line.popleft()
            desired = torch.clamp(delayed, harness.lower, harness.upper)
            harness.sent.add_(torch.clamp(desired - harness.sent, -RATE, RATE))
            term._actions_after_delay.copy_((harness.sent - term.env.default_dof_pos) / term.action_scales)
            term.delayed_target_substep[:, term._substep_idx] = harness.sent
        original_apply(term)

    JointPositionActionTerm.process_actions = process
    JointPositionActionTerm.apply_actions = apply

    recorder = record_paths(args.mode)
    sys.path.insert(0, str(ROOT / 'reference/teacher_recording_v2'))
    sys.path.insert(0, str(recorder.parent))
    patch_depth_bank(args.depth, stream_ids)
    source = audit_delayed_targets(recorder.read_text(), args.delay_substeps)
    patch = flat.replace_once
    source = patch(source, '    cfg=core.add_clean_camera(core.configure(ckpt,args))',
                   '    cfg=core.add_clean_camera(core.configure(ckpt,args))\n'
                   '    engine=replace(cfg.simulator.config.sim,fps=500,control_decimation=10)\n'
                   '    cfg=replace(cfg,simulator=replace(cfg.simulator,config=replace(cfg.simulator.config,sim=engine)))')
    source = patch(source, '    term,=env.action_manager._term_instances.values()',
                   '    term,=env.action_manager._term_instances.values()\n'
                   '    assert [sim.dof_names[i] for i in (4,10)] == ["left_ankle_pitch_joint","right_ankle_pitch_joint"]\n'
                   '    term.p_gains[[4,10]] = 45.\n'
                   '    assert abs(env.dt - .02) < 1e-6 and abs(env.sim_dt - .002) < 1e-6')
    camera_anchor = "    camera_term=cfg.camera.terms['warp_depth'];params=dict(camera_term.params)"
    source = patch(source, camera_anchor, camera_anchor + """
    poses=dict(params['poses'])
    poses['front_depth']=replace(poses['front_depth'],camera_body_link=BOARD_CAMERA['body_link'],
        camera_offset=BOARD_CAMERA['xyz_m'],camera_rotation=BOARD_CAMERA['rpy_deg'])
    params['poses']=poses""")
    source = patch(source, """pose_randomization={'enable':True,'translation_min':[-.01]*3,'translation_max':[.01]*3,
                                      'rotation_min_deg':[-2.]*3,'rotation_max_deg':[2.]*3}""",
                   "pose_randomization={'enable':False}")
    source = patch(source, "fov_randomization={'enable':True,'min_fov_deg':96.41,'max_fov_deg':106.41}",
                   "fov_randomization={'enable':False}")
    source = patch(source, 'bank.add(npcopy(camera.depth_buffer[:,0]),',
                   'bank.add(MASK_D435(npcopy(camera.depth_buffer[:,0])),')
    source = patch(source, '    effort_limits = npcopy(env.torque_limits)',
                   '    effort_limits = npcopy(env.torque_limits)\n'
                   '    HARNESS.configure(term, limits)\n'
                   '    last_target[:] = STAND')
    source = patch(source, "physics_array_layout='control_time,substep4,joint29'",
                   "physics_array_layout='control_time,substep10,joint29'")
    source = patch(source, '                last_target=target.copy()',
                   '                last_target=npcopy(HARNESS.sent)')
    actor_start = source.index('                actions=[]')
    actor_end = source.index('                action=torch.cat(actions,dim=1);', actor_start)
    actor_block = source[actor_start:actor_end]
    substitute = ('                teacher = None\n'
                  '                if TEACHER:\n'
                  + ''.join('    ' + line for line in actor_block.splitlines(keepends=True))
                  + '                    teacher = torch.cat(actions, dim=1)\n')
    source = source[:actor_start] + substitute + source[actor_end:]
    source = patch(source, '                action=torch.cat(actions,dim=1);raw=npcopy(action);target=defaults+np.clip(raw,-100,100)*scales',
                   '                action=HARNESS.actions(step,teacher,state114,bank,when,defaults,scales,was_live)\n'
                   '                raw=npcopy(action);target=defaults+np.clip(raw,-100,100)*scales')
    source = patch(source, '                    action=target,action_mean=target,',
                   '                    raw_target=HARNESS.raw.copy(),action=target,action_mean=target,')
    spawn = '''    env.reset_all()
    sim.robot_root_states[:, 3:7] = torch.tensor([0., 0., 0., 1.])
    sim.robot_root_states[:, 7:13] = 0.
    sim.set_actor_root_state_tensor_robots()
    sim.dof_pos[:] = torch.as_tensor(STAND)
    sim.dof_vel[:] = 0.
    sim.set_dof_state_tensor_robots()
    env._compute_observations();obs=env.obs_buf_dict'''
    argv = [str(recorder), '--repo', str(ROOT), '--output', str(output), '--split', 'test',
            '--seed', str(args.seed), '--min-free-gib', '6', '--num-envs', str(n),
            '--friction-static', '1.2', '--friction-dynamic', '1.0']
    if args.mode == 'flat':
        source = patch(source, '    args=ap.parse_args();',
                       "    ap.add_argument('--num-envs',type=int,required=True)\n    args=ap.parse_args();")
        source = patch(source, '    args.num_envs = ENVIRONMENTS', '    assert args.num_envs == len(NAMES) <= 4')
        source = patch(source, '    args.seconds = SECONDS', '    args.seconds = SECONDS_PAPER')
        source = patch(source, 'abs(float(env.sim_dt)-.005)', 'abs(float(env.sim_dt)-.002)')
        source = patch(source, '    schedule = command_schedule(args.seed)', '    schedule = SCHEDULE')
        source = patch(source, '    env.reset_all();env._compute_observations();obs=env.obs_buf_dict', spawn)
        source = patch(source, '        obs = original_compute(**kwargs)',
                       '        env.ref_upper_dof_pos.copy_(torch.as_tensor(REFERENCE))\n'
                       '        obs = original_compute(**kwargs)')
        source = patch(source, '            receipt=save_episode(path,a,bank.data[eid],info)',
                       '            receipt=HARNESS.save(eid,a,bank.data[eid],info)')
    else:
        source = patch(source, '    obs=env.reset_all();commands();env._compute_observations();obs=env.obs_buf_dict',
                       spawn.replace('    env._compute_observations()', '    commands();env._compute_observations()'))
        source = patch(source, '            receipts.append(save_episode(path,a,bank.data[eid],info))',
                       '            receipts.append(HARNESS.save(eid,a,bank.data[eid],info))')
        source = patch(source, "    assert len(levels)==n and all(0<=v<10 for v in levels)",
                       "    assert len(levels)==len(set(levels))==n<=4 and all(0<=v<10 for v in levels)")
        source = patch(source, "        env.command_manager.commands[:,4]=1.  # native moving flag",
                       "        env.command_manager.commands[:,4]=1.  # native moving flag\n"
                       "        env.ref_upper_dof_pos.copy_(torch.as_tensor(REFERENCE))")
        argv += ['--terrain', 'stairs_up', '--levels', ','.join(map(str, args.levels)),
                 '--seconds', str(args.seconds), '--vx', str(args.vx)]
    previous_argv = sys.argv
    try:
        sys.argv = argv
        exec(compile(source, str(recorder), 'exec'), dict(
            __name__='__main__', __file__=str(recorder), HARNESS=harness, BOARD_CAMERA=flat.CAMERA,
            STAND=stand, REFERENCE=pose, MASK_D435=flat.MASK_D435, SCHEDULE=schedule,
            NAMES=names, SECONDS_PAPER=args.seconds, TEACHER=config.model == 'teacher'))
    finally:
        sys.argv = previous_argv
    assert set(harness.rows) == set(names)
    return dict(episodes=harness.rows, seed=args.seed, mode=args.mode, options=vars(config),
                physics_hz=500, policy_hz=50, delay_substeps=args.delay_substeps,
                delay_requested_ms=args.delay_substeps * 5, delay_physics_ticks=delay_ticks,
                delay_applied_ms=delay_ticks * 2, depth=args.depth, adapter=str(adapter_path),
                windows=dict(command_on_s=start * CONTROL_DT, release_s=release * CONTROL_DT,
                             steady_first_s=None if not len(plateau) else int(plateau[0]) * CONTROL_DT,
                             steady_last_sample_end_s=None if not len(plateau) else (int(plateau[-1]) + 1) * CONTROL_DT,
                             settled_s=[(steps - 25) * CONTROL_DT, steps * CONTROL_DT] if args.mode == 'flat' else None))


def summarize(values):
    observed = [value for value in values if value is not None]
    return dict(mean=statistics.mean(observed) if observed else None,
                std=statistics.stdev(observed) if len(observed) > 1 else None,
                n=len(observed), total=len(values))


def mean(values):
    observed = [value for value in values if value is not None]
    return statistics.mean(observed) if observed else None


def tracking_score(row):
    ratios = [row[key] / abs(row[axis]) if row[key] is not None else 2.
              for key, axis in (('vx_rmse_m_s', 'target_vx'), ('yaw_rmse_rad_s', 'target_yaw'))
              if row[axis] != 0]
    return statistics.mean(ratios)


def overall(rows):
    fields = ('stop_speed_m_s', 'stop_time_s', 'stop_yaw_abs_mean_rad_s',
              'survival_rate', 'hard_guard_count', 'max_knee_rad', 'plan_ms_mean', 'plan_ms_p95')
    result = {key: mean([row[key] for row in rows]) for key in fields}
    result.update(
        vx_rmse_m_s=mean([row['vx_rmse_m_s'] for row in rows if row['target_vx']]),
        yaw_rmse_rad_s=mean([row['yaw_rmse_rad_s'] for row in rows if row['target_yaw']]),
        normalized_tracking_rmse=statistics.mean(map(tracking_score, rows)),
    )
    return result


def screen_rank(rows):
    n = len(rows)
    survivors = sum(row['survival_rate'] for row in rows)
    guarded_episodes = sum(bool(row['hard_guard_count']) for row in rows)
    guard_ticks = sum(row['hard_guard_count'] for row in rows)
    tracking = statistics.mean(map(tracking_score, rows))
    stop = sum((row[key] / .15 if row[key] is not None else 2.)
               for row in rows for key in ('stop_speed_m_s', 'stop_yaw_abs_mean_rad_s')) / (2*n)
    score = (tracking + stop) / 2
    return dict(survivors=survivors, guarded_episodes=guarded_episodes, guard_ticks=guard_ticks,
                tracking_cost=tracking, stop_cost=stop, mean_cost=score,
                order_key=[-survivors, guarded_episodes, score, guard_ticks])


def rows_for(runs, name, seed):
    return {profile: row for batch in (1, 2)
            for profile, row in runs[f'{name}/{seed}/{batch}']['episodes'].items()}


def aggregate(runs, name, seeds):
    blocks = [rows_for(runs, name, seed) for seed in seeds]
    by_profile = {profile: {metric: summarize([block[profile][metric] for block in blocks])
                            for metric in METRICS} for profile in PROFILES}
    joint = [overall(list(block.values())) for block in blocks]
    return dict(profiles=by_profile,
                overall={metric: summarize([entry[metric] for entry in joint]) for metric in joint[0]})


def cfg_diagnostics(full):
    baseline = full['v8_s1.0']
    result = {}
    for profile in ('overall', *PROFILES):
        vals = baseline['overall'] if profile == 'overall' else baseline['profiles'][profile]
        comparisons = {}
        for metric in ('vx_rmse_m_s', 'yaw_rmse_rad_s', 'normalized_tracking_rmse', 'stop_speed_m_s'):
            if metric not in vals or vals[metric]['mean'] in (None, 0.):
                continue
            if profile != 'overall' and ((metric == 'vx_rmse_m_s' and not PROFILES[profile][0])
                                         or (metric == 'yaw_rmse_rad_s' and not PROFILES[profile][2])):
                continue
            reference = vals[metric]['mean']
            comparisons[metric] = {}
            estimates = []
            for name in BASELINES:
                if name.startswith(('v8_step1', 'v8_both')):
                    entry = full[name]['overall'] if profile == 'overall' else full[name]['profiles'][profile]
                    value = entry[metric]['mean']
                    delta = (reference - value) / reference * 100. if value is not None else None
                    comparisons[metric][name] = dict(relative_reduction_pct=delta, available_seeds=entry[metric]['n'],
                                                    label=('missing' if delta is None else 'under_2_percent'
                                                           if abs(delta) < 2 else 'improved' if delta > 0 else 'worse'))
                    if name.startswith('v8_step1'):
                        estimates.append(value)
            comparisons[metric]['step1_monotonic_nondecreasing_improvement'] = (
                all(value is not None for value in estimates)
                and all(b <= a for a, b in zip([reference] + estimates, estimates)))
        result[profile] = comparisons
    return result


def provenance():
    from glob import glob
    sources = [Path(__file__), HERE / 'eval_v7_cfg_ab.py', HERE / 'cmdcfg_policy.py',
               HERE / 'validate_flat_d435_r30.py', HERE / 'collect_head_narrow_stairs.py',
               HERE / 'substep_delay.py', HERE / 'camera.json', COMMAND, NORM, POSE,
               ROOT / 'eval/student_adapter.py', ROOT / 'src/policy.py',
               ROOT / 'src/reference_control.py', ROOT / 'src/coherent_velocity_guidance.py',
               record_paths('flat'), record_paths('stairs'),
               ROOT / 'reference/teacher_recording_v2/recording_sensors.py',
               ROOT / 'reference/teacher_screening/screen_teachers.py']
    teachers = glob(str(ROOT / 'rpl_training/data/models/stairs_up/*/model_74998.pt'))
    if len(teachers) != 1:
        raise ValueError('Expected exactly one frozen Teacher checkpoint')
    sources.extend(map(Path, teachers))
    return dict(models=verify_pins(), files={str(p): sha256(p) for p in sources})


def suite_a(output):
    disk_check()
    stamp = provenance()
    if output.exists():
        state = json.loads(output.read_text())
        if state['provenance'] != stamp:
            raise RuntimeError('Resume requires the same checkpoint and harness provenance')
    else:
        state = dict(complete=False, failures={}, provenance=stamp, runs={}, seeds=SEEDS,
                     configs={name: vars(config) for name, config in {**SCREEN, **BASELINES}.items()},
                     protocol=dict(batch_profiles=PROFILE_BATCHES, seconds=10., delay_substeps=4,
                                   action_delay_ms=20, control_hz=50, limiter_hz=500, rate_rad_per_tick=RATE,
                                   arm_clamp_rad=ARM, physics_torque_clamp='native joint effort limit',
                                   w_move=W_MOVE, w_stop=W_STOP, noise='shift', ddim_t=[99, 49],
                                   depth_profile='clean', invalid_fill_m=2.,
                                   stream_seed='student: seed + 370 + profile index; depth: paired v7 streams',
                                   survival='full horizon without native termination, tilt guard or nonfinite state',
                                   hard_guard_count='50 Hz ticks with native termination, invalid state, pelvis tilt '
                                                    'or a post-entry raw target-measured joint gap >0.8 rad',
                                   stand_entry='causal sensor warm-up begins at spawn; 0.4 s ramp at policy readiness',
                                   steady='exact full-command plateau preceding the release taper; valid prefix only',
                                   rise='first 80% signed hit, measured at 50 Hz sample end; both axes for walk-turn',
                                   stop='final 0.5 s mean; first <0.15 m/s sustained through end of episode',
                                   aggregation='per-profile and per-seed overall summaries, then sample SD across seeds, '
                                               'with available/total count for censored values. Overall tracking RMSE '
                                               'uses only profiles commanding the respective axis'))
        save_json(output, state)

    def ensure(name, seed):
        for batch, profiles in enumerate(PROFILE_BATCHES, start=1):
            key = f'{name}/{seed}/{batch}'
            if key in state['runs']:
                continue
            command = [sys.executable, '-B', str(Path(__file__)), 'flat', '--config', name,
                       '--seed', str(seed), '--delay-substeps', '4', '--profiles', ','.join(profiles)]
            for attempt in range(2):
                try:
                    disk_check()
                    with tempfile.TemporaryDirectory(prefix='v8-paper-transport-', dir=HERE) as temp:
                        receipt = Path(temp) / 'batch.json'
                        log = Path(temp) / 'batch.log'
                        print(f'START {key} attempt {attempt + 1}', flush=True)
                        started = time.monotonic()
                        with log.open('w+') as stream:
                            status = subprocess.run(command + ['--output', str(receipt)],
                                                    stdout=stream, stderr=subprocess.STDOUT, timeout=480)
                        if status.returncode:
                            raise RuntimeError(f'returncode {status.returncode}\n' + log.read_text()[-8000:])
                        result = json.loads(receipt.read_text())
                        if set(result['episodes']) != set(profiles):
                            raise ValueError(f'Missing profiles for {key}')
                        result['elapsed_s'] = time.monotonic() - started
                        state['runs'][key] = result
                        state['failures'].pop(key, None)
                        save_json(output, state)
                        print(f'DONE {key} {result["elapsed_s"]:.1f}s', flush=True)
                    break
                except (OSError, ValueError, RuntimeError, subprocess.TimeoutExpired) as exc:
                    state['failures'][key] = dict(error=str(exc), attempt=attempt + 1)
                    save_json(output, state)
                    print(f'FAILED {key} {exc}', flush=True)
            else:
                raise RuntimeError(f'Batch failed twice: {key}')

    for name in SCREEN:
        ensure(name, 501)
    ranks = {name: screen_rank(list(rows_for(state['runs'], name, 501).values())) for name in SCREEN}
    winner = min(ranks, key=lambda name: ranks[name]['order_key'])
    state['cg_screen'] = dict(selection_rule=SCREEN_RULE, winner=winner, seed=501,
                              scores=ranks, results={name: aggregate(state['runs'], name, (501,)) for name in SCREEN})
    state['configs']['v8_best_cg'] = state['configs'][winner]
    state['derived_from'] = {'v8_best_cg': {'source_config': winner, 'reuse_seed': 501}}
    save_json(output, state)
    print(f'CG_WINNER {winner} {json.dumps(ranks[winner])}', flush=True)

    for name in BASELINES:
        for seed in SEEDS:
            ensure(name, seed)
    for seed in SEEDS[1:]:
        ensure(winner, seed)
    full = {name: aggregate(state['runs'], name, SEEDS) for name in BASELINES}
    full['v8_best_cg'] = aggregate(state['runs'], winner, SEEDS)
    state['full'] = full
    state['cfg_diagnostics'] = cfg_diagnostics(full)
    state['disk_free_bytes'] = disk_check()
    if provenance() != stamp:
        raise ValueError('Input provenance changed during the sweep')
    state['complete'] = len(state['runs']) == 60 and len(full) == 9 and not state['failures']
    if not state['complete']:
        raise ValueError('Incomplete Suite A')
    save_json(output, state)
    print('SUITE_A_COMPLETE', flush=True)


def cli():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('mode', choices=('flat', 'stairs', 'suite-a'))
    parser.add_argument('--config', default='v8_s1.0', choices=tuple({**BASELINES, **SCREEN}) + ('v8', 'v8_best_cg'))
    parser.add_argument('--teacher-baseline', action='store_true', help='Use the frozen RL Teacher')
    parser.add_argument('--cfg-mode', choices=('off', 'cfg_step1', 'cfg_both'))
    parser.add_argument('--cfg-scale', type=float)
    parser.add_argument('--guidance-mode', choices=('standard', 'coherent'))
    parser.add_argument('--guidance-scale', type=float)
    parser.add_argument('--seed', type=int, default=501)
    parser.add_argument('--delay-substeps', '--delay', type=int, choices=range(6), default=4,
                        help='5 ms delay units; odd values round up to the next 2 ms limiter tick')
    parser.add_argument('--depth', choices=('clean', 'stairs_stress', 'stairs_holes_bias', 'flat_holes_bias'),
                        default='clean')
    parser.add_argument('--seconds', type=float, default=10.)
    parser.add_argument('--profiles', type=lambda value: value.split(','), help='Comma-separated flat profile labels')
    parser.add_argument('--levels', type=lambda value: list(map(int, value.split(','))), default=[4, 5, 6],
                        help='Comma-separated distinct stair levels 0–9, maximum four')
    parser.add_argument('--num-envs', type=int, help='Validate the number of profiles or levels')
    parser.add_argument('--vx', type=float, default=.50, help='Constant forward speed for stairs')
    parser.add_argument('--output', type=Path, help='Output JSON path')
    args = parser.parse_args()
    if args.mode == 'suite-a':
        output = (args.output or HERE / 'v8_cmdcfg_suiteA.json').resolve()
        with Path(__file__).open('rb') as lock:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            suite_a(output)
        return

    if not math.isfinite(args.seconds) or args.seconds <= 0 or abs(args.seconds / CONTROL_DT -
            round(args.seconds / CONTROL_DT)) > 1e-8 or not math.isfinite(args.vx):
        parser.error('Use a positive duration divisible by 20 ms and a finite stair speed')
    if args.mode == 'flat':
        args.profiles = args.profiles or list(PROFILE_BATCHES[0])
        cases = args.profiles
        if not all(profile in PROFILES for profile in cases):
            parser.error(f'Unknown flat profile. Choose from {", ".join(PROFILES)}')
    else:
        cases = args.levels
        if not all(0 <= level <= 9 for level in cases):
            parser.error('Stairs levels must be in [0, 9]')
    if not 1 <= len(cases) <= 4 or len(set(cases)) != len(cases):
        parser.error('Use 1–4 distinct profiles or terrain levels')
    if args.num_envs is not None and args.num_envs != len(cases):
        parser.error('--num-envs must match the number of profiles or terrain levels')

    if args.teacher_baseline:
        base = BASELINES['teacher']
    elif args.config == 'v8':
        base = BASELINES['v8_s1.0']
    elif args.config == 'v8_best_cg':
        previous = json.loads((HERE / 'v8_cmdcfg_suiteA.json').read_text())
        base = SCREEN[previous['cg_screen']['winner']]
    else:
        base = {**BASELINES, **SCREEN}[args.config]
    config = Config(base.model, args.cfg_mode or base.cfg_mode,
                    args.cfg_scale if args.cfg_scale is not None else base.cfg_scale,
                    args.guidance_mode or base.guidance_mode,
                    args.guidance_scale if args.guidance_scale is not None else base.guidance_scale)
    if (not all(math.isfinite(value) and value >= 0 for value in (config.cfg_scale, config.guidance_scale))
            or (config.cfg_mode == 'off' and config.cfg_scale != 1.)
            or (config.model != 'v8' and (config.cfg_mode != 'off' or config.guidance_scale))
            or (config.guidance_scale and config.cfg_mode != 'off')):
        parser.error('CG requires conditional-only v8 and nonzero CFG requires a v8 CFG schedule')

    disk_check()
    lock_fd = os.open(HERE, os.O_RDONLY)
    try:
        fcntl.flock(lock_fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
        with tempfile.TemporaryDirectory(prefix='v8-paper-episodes-', dir=HERE) as temporary:
            result = run_batch(args, config, Path(temporary))
            if args.output is not None:
                save_json(args.output.resolve(), result)
            else:
                print(json.dumps(result, allow_nan=False), flush=True)
    finally:
        os.close(lock_fd)


if __name__ == '__main__':
    try:
        cli()
    except Exception:
        traceback.print_exc()
        raise SystemExit(1)
