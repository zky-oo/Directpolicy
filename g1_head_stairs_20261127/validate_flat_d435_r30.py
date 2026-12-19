"""Validate signed body velocity on the native G1 flat simulator."""
import argparse
import hashlib
import json
from pathlib import Path

CAMERA=json.loads((Path(__file__).resolve().parent/'camera.json').read_text())
import sys

import isaacgym
import numpy as np
import torch

from reference_control import ReferenceControl
from student_adapter import StudentAdapter


PERIOD = .02

FOCAL_101 = 0.5 * 240.0 / np.tan(np.deg2rad(101.41) * 0.5)
_yy, _xx = np.mgrid[0:135, 0:240].astype(np.float32)
_dx = 242.5078 + (_xx - 120.0) * (245.9981 / FOCAL_101)
_dy = 136.1216 + (_yy - 67.5) * (245.9981 / FOCAL_101)
D435_IN_BOUNDS = (_dx >= 0.0) & (_dx < 480.0) & (_dy >= 0.0) & (_dy < 270.0)
def MASK_D435(raw):
    m = raw.copy()
    m[:, ~D435_IN_BOUNDS] = 0.0
    return m

HORIZON = 8.5
PROFILES = tuple(f'straight_seed{i}' for i in range(4))
DIRECTION_PROFILES = ('forward', 'reverse', 'turn_left', 'turn_right')
MIN_COMMAND_FRACTION = .5
MAX_STOP_SPEED = .15  # m/s
MAX_STOP_YAW_RATE = .15  # rad/s


def replace_once(source, old, new):
    if source.count(old) != 1:
        raise ValueError(f'Unexpected recorder source near {old.splitlines()[0]}')
    return source.replace(old, new, 1)


class Student(ReferenceControl, StudentAdapter):
    without_upper_reference = False

    def observation(self, bank, now):
        values = super().observation(bank, now)
        if values is not None and self.without_upper_reference:
            values['upper_reference'] = torch.zeros_like(values['upper_reference'])
        return values

    def plan(self, obs, command, anchor_delta, diagnostic):
        if self.single_plan:
            sample, buffer = StudentAdapter.plan(self, obs, command, anchor_delta, diagnostic)
            return sample[:, :4], buffer
        if not self.continuous:
            return super().plan(obs, command, anchor_delta, diagnostic)
        sample, buffer = StudentAdapter.plan(self, obs, command, anchor_delta, diagnostic)
        current = sample[:, :4].clone()
        if self.previous_plan_time is not None and abs(self.now - self.previous_plan_time - PERIOD) < 1e-5:
            delta = np.abs(command - self.previous_command).max(axis=-1)
            previous_weight = np.clip(1. - delta / .1, 0., 1.) * .75
            weight = torch.as_tensor(previous_weight, device=self.device)
            current[:, :3] = current[:, :3].lerp(self.previous_plan[:, 1:], weight[:, None, None])
        self.previous_plan = current
        self.previous_plan_time = self.now
        self.previous_command = command.copy()
        return current, buffer


def schedule_for(command, start_s, command_suite=False):
    values = np.asarray(command, np.float32)
    start = round(start_s / PERIOD)
    schedule = np.zeros((round(HORIZON / PERIOD), len(PROFILES), 5), np.float32)
    if start < 0 or start + len(values) > len(schedule) or not np.isfinite(values).all():
        raise ValueError('Command is outside the replay horizon or contains nonfinite values')
    schedule[start:start + len(values), :, :3] = values[:, None, :]
    if command_suite:
        peak = values[:, 0].max(initial=0.)
        if peak <= 0.:
            raise ValueError('--command-suite needs a forward command as the profile template')
        envelope = np.maximum(values[:, 0], 0.) / peak
        schedule[start:start + len(values), :, :3] = envelope[:, None, None] * np.array(
            [[peak, 0., 0.], [-.15, 0., 0.], [0., 0., .30], [0., 0., -.30]], np.float32)
    if not np.any(schedule[:, :, :3]):
        raise ValueError('Replay needs a nonzero movement command')
    schedule[:, :, 3] = np.all(schedule[:, :, :3] == 0., axis=2)
    return schedule


def body_motion(a):
    before, after = (np.asarray(a[name], dtype=np.float64) for name in ('root_rot', 'post_root_rot'))

    def heading(q):
        x, y, z, w = q.T
        return np.arctan2(2*(w*z + x*y), 1 - 2*(y*y + z*z))

    yaw = heading(before)
    delta_yaw = (heading(after) - yaw + np.pi) % (2*np.pi) - np.pi
    mid = yaw + .5*delta_yaw
    dx, dy = (a['post_root_pos'][:, :2] - a['root_pos'][:, :2]).T
    c, s = np.cos(mid), np.sin(mid)
    delta = np.column_stack((c*dx + s*dy, -s*dx + c*dy, delta_yaw))
    # Check the same pelvis tilt as Diffusion, on both sides of the physics step.
    unstable = (
        (2*np.square(before[:, :2]).sum(axis=1) > .25)
        | (2*np.square(after[:, :2]).sum(axis=1) > .25)
        | ~np.isfinite(delta).all(axis=1)
        | ~np.isfinite(before).all(axis=1)
        | ~np.isfinite(after).all(axis=1)
    )
    return delta, unstable


def score_command_tracking(command, displacement, usable_end):
    segments = []
    for axis, name in enumerate(('vx', 'vy', 'wz')):
        sign = np.sign(command[:, axis])
        changes = np.flatnonzero(np.diff(np.r_[0., sign, 0.]))
        for lo, hi in zip(changes[:-1], changes[1:]):
            if sign[lo] == 0.:
                continue
            requested = float(command[lo:hi, axis].sum()*PERIOD)
            actual = float(displacement[lo:min(hi, usable_end), axis].sum())
            fraction = actual / requested
            segments.append(dict(axis=name, start_s=lo*PERIOD, stop_s=hi*PERIOD,
                                 requested_integral=requested, actual_integral=actual,
                                 signed_fraction=fraction,
                                 passed=bool(hi <= usable_end and fraction >= MIN_COMMAND_FRACTION)))
    return segments


class Replay:
    def __init__(self, cfg, weights, schedule, seed, stand_q):
        pose = json.loads((cfg.root/'reference_pose.json').read_text())['pose_rad']
        self.adapters = []
        self.applied = [0] * len(PROFILES)
        self.schedule = schedule
        self.profiles = DIRECTION_PROFILES if cfg.command_suite else PROFILES
        self.legacy_angle_guard = cfg.legacy_angle_guard
        self.wait_for_command = cfg.wait_for_command
        self.activated = [None] * len(PROFILES)
        self.teacher_baseline = cfg.teacher_baseline
        self.stand_q = stand_q
        self.settled_entry_frames = getattr(cfg,'settled_entry_frames',0)
        self.initial_targets = np.repeat(stand_q[None,:],len(PROFILES),axis=0)
        self.initial_hip_ankle_velocity = [None]*len(PROFILES)
        self.first_response = [None] * len(PROFILES)
        self.sent = np.repeat(stand_q[None, :], len(PROFILES), axis=0)
        self.raw = self.sent.copy()
        self.legacy_waist = cfg.legacy_waist
        self.signs = np.ones(29, dtype=np.float32)
        if self.legacy_waist:
            self.signs[12:15] = -1.
        self.use_velocity = cfg.estimate_velocity
        self.starts = [int(np.flatnonzero(np.any(schedule[:, i, :3]!=0., axis=1))[0]) for i in range(len(PROFILES))]
        self.pin = hashlib.sha256((weights/'student_final.pt').read_bytes()).hexdigest()
        bundle = None
        for i in range(len(PROFILES)):
            adapter = Student(cfg.normalizer, weights/'student_final.pt',
                              weights/'training_manifest.json', count=1, device='cuda:0',
                              seed=seed + 370 + i, ddim_steps=2, policy_bundle=bundle,
                              default_upper_reference=np.asarray(pose, np.float32))
            if adapter.info['checkpoint_sha256'] != self.pin:
                raise RuntimeError('Unexpected checkpoint in simulator')
            bundle = (adapter.model, adapter.diffusion, dict(adapter.info))
            adapter.single_plan = cfg.single_plan
            adapter.continuous = cfg.continuous
            adapter.without_upper_reference = getattr(cfg,'without_upper_reference',False)
            self.adapters.append(adapter)

    def actions(self, tick, teacher, state, valid, bank, when, defaults, scales, command, live):
        action = teacher.clone()
        if tick<self.settled_entry_frames:
            self.raw[:]=defaults+teacher.numpy()*scales
            return action
        if self.settled_entry_frames and tick==self.settled_entry_frames:
            self.initial_targets[:]=state[:,67:96]
            self.sent[:]=self.initial_targets
            self.initial_hip_ankle_velocity=np.abs(state[:,[30,33,36,39]]).max(axis=1).tolist()
        if True:
            # SDK-space samples -> policy space, including the kinematic features
            # that the onboard code recomputes from signed encoders.
            state = state.copy()
            state[:, :29] *= self.signs
            state[:, 29:58] *= self.signs
            state[:, 67:96] *= self.signs
            kin = self.fk.compute(state[:, :29], state[:, 29:58])
            feet = [self.fk.point(kin, s+'_ankle_roll_link', self.fk.sole_offsets[s]) for s in ('left','right')]
            state[:, 96:102] = np.concatenate([x[0] for x in feet],axis=1)
            state[:, 102:108] = np.concatenate([x[1] for x in feet],axis=1)
            state[:, 108:114] = np.concatenate([kin[0][s+'_wrist_yaw_link'] for s in ('left','right')],axis=1)
        for i in np.flatnonzero(live):
            class View:
                data = [bank.data[i]]

                def select(self, _, now):
                    return bank.select(i, now)

            observed = state[i:i+1].copy()
            available = valid[i:i+1] if self.use_velocity else np.array([False])
            if not self.use_velocity:
                observed[:, 61:64] = 0.
            planned = self.adapters[i].step(observed, available, View(), when,
                                            defaults[i:i+1], scales, command[i:i+1, :3])
            raw = defaults[i] + planned.numpy()[0] * scales
            if self.teacher_baseline:
                raw = defaults[i] + teacher[i].numpy() * scales
            self.raw[i] = raw * self.signs
            if self.adapters[i].ready and self.first_response[i] is None:
                self.first_response[i] = tick
            if (self.activated[i] is None and self.adapters[i].ready and
                    (not self.wait_for_command or np.any(command[i, :3] != 0))):
                self.activated[i] = tick
            first = self.activated[i]
            alpha = np.clip((tick-first)*PERIOD/.4, 0., 1.) if first is not None else 0.
            origin = self.initial_targets[i] * self.signs
            target = np.clip(origin + alpha*(raw-origin), self.low, self.high)
            measured, dq = observed[0, :29], observed[0, 29:58]
            center = measured + self.kd*dq/self.kp
            previous = self.sent[i] * self.signs
            limited = np.clip(target, previous-.30, previous+.30)
            sent = np.clip(np.clip(limited, center-self.effort/self.kp, center+self.effort/self.kp),
                           self.low, self.high)
            sent = sent * self.signs
            self.sent[i] = sent
            action[i] = torch.as_tensor((sent-defaults[i])/scales, dtype=action.dtype)
            self.applied[i] += 1
        return action

    def save(self, path, a, info):
        i = int(path.stem.rsplit('_', 1)[-1])
        error = np.abs(a['raw_student_target']-a['joint_pos'])
        command = self.schedule[:, i, :3]
        start = self.starts[i]
        moving = np.any(command != 0., axis=1)
        stop = int(np.flatnonzero(moving)[-1]) + 1
        active = self.activated[i]
        first = self.first_response[i]
        guards = np.flatnonzero(error[active:].max(axis=1) > .8) + active if active is not None else []
        first_guard = int(guards[0]) if len(guards) else None
        displacement, unstable = body_motion(a)
        unstable |= ~np.isfinite(error).all(axis=1)
        failures = np.flatnonzero(unstable | np.asarray(a['native_termination'], dtype=bool))
        usable_end = int(failures[0]) if len(failures) else len(error)
        if self.legacy_angle_guard and first_guard is not None:
            usable_end = min(usable_end, first_guard)
        survived = active is not None and usable_end == len(self.schedule)
        segments = score_command_tracking(command, displacement, usable_end)
        end = min(usable_end, stop)
        dx = float(a['post_root_pos'][end-1, 0]-a['root_pos'][start, 0]) if end > start else 0.
        settled_speed = settled_yaw_rate = None
        if survived and len(error) >= stop+60:
            final_velocity = displacement[-25:] / PERIOD
            settled_speed = float(np.median(np.linalg.norm(final_velocity[:, :2], axis=1)))
            settled_yaw_rate = float(np.median(np.abs(final_velocity[:, 2])))
        moving_observed = moving[:usable_end]
        measured = displacement[:usable_end][moving_observed] / PERIOD
        rmse = None
        inactive_axes_ok = False
        if len(measured):
            expected = command[:usable_end][moving_observed]
            rmse = np.sqrt(np.mean((measured-expected)**2, axis=0)).tolist()
            inactive = ~np.any(command, axis=0)
            drift = np.median(np.abs(measured), axis=0)
            limits = np.array([MAX_STOP_SPEED, MAX_STOP_SPEED, MAX_STOP_YAW_RATE])
            inactive_axes_ok = bool(np.all(drift[inactive] < limits[inactive]))
        passed = bool(survived and all(segment['passed'] for segment in segments) and inactive_axes_ok
                      and settled_speed is not None and settled_speed < MAX_STOP_SPEED
                      and settled_yaw_rate < MAX_STOP_YAW_RATE)
        data=dict(
            qualified=passed, settled_entry_frames=self.settled_entry_frames,
            max_hip_ankle_speed_at_entry_rad_s=self.initial_hip_ankle_velocity[i],
            final_stop_speed_m_s=settled_speed, final_stop_yaw_rate_rad_s=settled_yaw_rate,
            tracking_rmse_vx_vy_wz=rmse, command_segments=segments, inactive_axes_pass=inactive_axes_ok,
            checkpoint_sha256=self.pin,
            profile=self.profiles[i], teacher_baseline=self.teacher_baseline, legacy_waist=self.legacy_waist, wait_for_command=self.wait_for_command,
            single_plan=self.adapters[i].single_plan,
            command_start_s=start*PERIOD, command_stop_s=stop*PERIOD,
            activated_s=active*PERIOD if active is not None else None,
            first_guard_s=first_guard*PERIOD if first_guard is not None else None,
            first_guard_joint=int(error[first_guard].argmax()) if first_guard is not None else None,
            legacy_angle_guard=self.legacy_angle_guard,
            first_instability_s=float(failures[0]*PERIOD) if len(failures) else None,
            max_raw_error_when_active_rad=float(error[active:].max()) if active is not None else None,
            max_shadow_error_before_activation_rad=float(error[first:active].max())
                if first is not None and active is not None and first<active else None,
            stopped_before_motion=usable_end <= start,
            passed_guard_through_motion=active is not None and usable_end>=stop,
            passed_full_replay=survived,
            dx_world_before_guard_m=dx, requested_motion_integral_m=float(PERIOD*command[:, 0].sum()),
            native_steps=len(error), native_termination=bool(a['native_termination'][-1]),
        )
        print('REPLAY_RESULT '+json.dumps(data), flush=True)
        return dict(success=passed, frames=len(error),
                    bytes=0, depth_frames=0)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('root', type=Path)
    parser.add_argument('normalizer', type=Path)
    parser.add_argument('weights', type=Path)
    parser.add_argument('command', type=Path)
    parser.add_argument('output', type=Path)
    parser.add_argument('--seed', type=int, default=1110)
    parser.add_argument('--friction-static', default='1.2')
    parser.add_argument('--friction-dynamic', default='1.0')
    parser.add_argument('--brake', action='store_true')
    parser.add_argument('--stand-before-motion', action='store_true')
    parser.add_argument('--estimate-velocity', action='store_true')
    parser.add_argument('--continuous', action='store_true')
    parser.add_argument('--wait-for-command', action='store_true')
    parser.add_argument('--single-plan', action='store_true')
    parser.add_argument('--without-upper-reference', action='store_true')
    parser.add_argument('--command-suite', action='store_true', help='Replay forward, reverse and both turns in parallel')
    parser.add_argument('--legacy-angle-guard', action='store_true', help='Terminate on the retired 0.8 rad target-gap threshold')
    parser.add_argument('--legacy-waist', action='store_true')
    parser.add_argument('--teacher-baseline',action='store_true')
    parser.add_argument('--settled-entry-frames',type=int,default=0)
    parser.add_argument('--command-start-s',type=float)
    parser.add_argument('--forward-scale',type=float,default=1.)
    cfg = parser.parse_args()
    command = json.loads(cfg.command.read_text())
    track=np.asarray(command['cmd'],np.float32)
    track[:,0]*=cfg.forward_scale
    start_s = command['on_seconds'] if cfg.command_start_s is None else cfg.command_start_s
    schedule = schedule_for(track, start_s, cfg.command_suite)
    stand_q = np.asarray(command['stand_q'], np.float32)
    replay = Replay(cfg, cfg.weights, schedule, cfg.seed, stand_q)
    recorder = cfg.root/'reference/teacher_flat_collection/record_flat_episodes.py'
    sys.path.insert(0, str(recorder.parent))
    source = recorder.read_text()
    pose_setup = "    camera_term=cfg.camera.terms['warp_depth'];params=dict(camera_term.params)"
    surveyed_camera = """
    poses=dict(params['poses'])
    poses['front_depth']=replace(poses['front_depth'],camera_body_link=BOARD_CAMERA['body_link'],
        camera_offset=BOARD_CAMERA['xyz_m'],camera_rotation=BOARD_CAMERA['rpy_deg'])
    params['poses']=poses
"""
    source=replace_once(source,pose_setup,pose_setup+surveyed_camera)
    source=replace_once(source,
        "                  fov_randomization={'enable':True,'min_fov_deg':96.41,'max_fov_deg':106.41})",
        "                  fov_randomization={'enable':False})")
    source=replace_once(source,
        "    bank=DepthBank(n,args.seed+9000, rectangular_occlusion=True)",
        "    bank=DepthBank(n,args.seed+9000, rectangular_occlusion=False)")
    source=replace_once(source,
        "        bank.add(npcopy(camera.depth_buffer[:,0]),when,npcopy(camera._global_pos[:,0]),",
        "        bank.add(MASK_D435(npcopy(camera.depth_buffer[:,0])),when,npcopy(camera._global_pos[:,0]),")


    source = replace_once(source, '    term,=env.action_manager._term_instances.values()', 
                          "    term,=env.action_manager._term_instances.values()\n"
                          "    assert [sim.dof_names[i] for i in (4,10)] == ['left_ankle_pitch_joint','right_ankle_pitch_joint']\n"
                          "    term.p_gains[[4,10]] = 45.")
    source = replace_once(source, '    env.reset_all();env._compute_observations();obs=env.obs_buf_dict',
                          '    env.reset_all()\n'
                          '    sim.dof_pos[:] = torch.as_tensor(REPLAY.stand_q)\n'
                          '    sim.dof_vel[:] = 0\n'
                          '    sim.set_dof_state_tensor_robots()\n'
                          '    env._compute_observations();obs=env.obs_buf_dict')
    source = replace_once(source, '    effort_limits = npcopy(env.torque_limits)', 
                          '    effort_limits = npcopy(env.torque_limits)\n'
                          '    REPLAY.low, REPLAY.high = limits[:,0]+.025, limits[:,1]-.025\n'
                          '    REPLAY.fk = fk\n'
                          '    REPLAY.kp, REPLAY.kd, REPLAY.effort = kp, kd, effort_limits\n'
                          '    last_target[:] = REPLAY.stand_q')
    source = replace_once(source, '                    action=target,action_mean=target,',
                          '                    raw_student_target=REPLAY.raw.copy(),\n'
                          '                    action=target,action_mean=target,')
    source = replace_once(source, '    args.seconds = SECONDS', '    args.seconds = REPLAY_SECONDS')
    source = replace_once(source, '    schedule = command_schedule(args.seed)', '    schedule = REPLAY_SCHEDULE')
    source = replace_once(source, '        obs = original_compute(**kwargs)',
                          '        env.ref_upper_dof_pos.copy_(torch.as_tensor(REFERENCE, device=env.ref_upper_dof_pos.device))\n'
                          '        obs = original_compute(**kwargs)')
    source = replace_once(source, '                action=torch.cat(actions,dim=1);raw=npcopy(action);target=defaults+np.clip(raw,-100,100)*scales',
                          '                action=REPLAY.actions(step,torch.cat(actions,dim=1),state114,velocity_valid,bank,when,defaults,scales,schedule[step],was_live)\n'
                          '                raw=npcopy(action);target=defaults+np.clip(raw,-100,100)*scales')
    source = replace_once(source, "            receipt=save_episode(path,a,bank.data[eid],info)",
                          "            receipt=REPLAY.save(path,a,info)")
    sys.argv = [str(recorder), '--repo', str(cfg.root), '--output', str(cfg.output),
                '--split', 'test', '--seed', str(cfg.seed), '--friction-static', cfg.friction_static,
                '--friction-dynamic', cfg.friction_dynamic, '--min-free-gib', '9']
    ref = json.loads((cfg.root/'reference_pose.json').read_text())['pose_rad']
    exec(compile(source, str(recorder), 'exec'),
         dict(__name__='__main__', __file__=str(recorder), REPLAY=replay,
              REPLAY_SECONDS=HORIZON, REPLAY_SCHEDULE=schedule, REFERENCE=ref, BOARD_CAMERA=CAMERA, MASK_D435=MASK_D435))


if __name__ == '__main__':
    main()
