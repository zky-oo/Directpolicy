"""Collect On-Policy Windowed Teacher-Recovery DAgger trajectories for waist_pm3d_sparse with Actuator Stiffness & Delay DR."""
import isaacgym  # must precede torch
import argparse
import bisect
from collections import deque
import inspect
import json
import math
import os
from pathlib import Path
import shutil
import sys

import h5py
import numpy as np
import torch

PLAN_B_DIR = Path(__file__).resolve().parent
HERE = PLAN_B_DIR.parent
for p in (str(PLAN_B_DIR), str(HERE)):
    if p not in sys.path:
        sys.path.insert(0, p)

from checkpoint_io import file_sha256
from collect_waist_flat_clean import patch_clean_depth_metadata, replace_once
from eval_foothold_suite import FootholdMetrics, STAND_TICKS, height, uphill_config
from eval_waist_hm_h4_hr25 import one_step_per_stair_metrics, suite_r_config
from pointmap_cmdcfg import TwoPassPointMapCmdCFG, load_pointmap_cmdcfg_policy
from pointmap_sparse import SparsePointMapTracker
from teacher_recording_v2.recording_math import quaternion_matrix, rotate
from waist_camera import CAMERA, CAMERA_POSE_SHA, mask_d455, patch_d455_depth_bank

ROOT = Path('/var/tmp/g1_reference_continuity_20261121')
NORM = Path('/var/tmp/g1_hardware_dp_20261123/normalizer.json')
DEFAULT_CKPT = PLAN_B_DIR / 'weights_sparse_dagger_r2/student_final.pt'
DEFAULT_MANIFEST = DEFAULT_CKPT.parent / 'training_manifest.json'
EXPECTED_SHA = '300d9d71e501c4ecfbadc03b48df402c40823dda1b883fa2415ffa941a6a3156'


def disk_guard():
    data_free = shutil.disk_usage('/data/g1_stairs_work').free / 2**30
    root_free = shutil.disk_usage('/').free / 2**30
    if data_free < 10.0:
        raise RuntimeError('Data disk reserve reached: {:.2f} GiB free'.format(data_free))
    if root_free < 1.0:
        raise RuntimeError('Root / disk reserve reached: {:.2f} GiB free'.format(root_free))
    return data_free


def install_substep_delay_dr(k_substeps):
    k = int(k_substeps)
    if not 0 <= k <= 6:
        raise ValueError('delay_substeps must be in [0, 6], got {}'.format(k))
    from holosoma.managers.action.terms.joint_control import JointPositionActionTerm

    orig_process = getattr(JointPositionActionTerm, '_orig_process_actions', JointPositionActionTerm.process_actions)
    orig_apply = getattr(JointPositionActionTerm, '_orig_apply_actions', JointPositionActionTerm.apply_actions)
    JointPositionActionTerm._orig_process_actions = orig_process
    JointPositionActionTerm._orig_apply_actions = orig_apply

    def delayed_process(self, actions):
        orig_process(self, actions)
        self._substep_target = self._actions_after_delay.clone()
        if not hasattr(self, '_substep_delay_line'):
            self._substep_delay_line = deque([self._substep_target] * max(k, 1))
            self.delayed_target_substep = self.dof_pos_substep.clone()

    def delayed_apply(self):
        if hasattr(self, '_substep_delay_line'):
            if k > 0:
                self._substep_delay_line.append(self._substep_target)
                self._actions_after_delay.copy_(self._substep_delay_line.popleft())
            self.delayed_target_substep[:, self._substep_idx] = (
                self.env.default_dof_pos + self._actions_after_delay * self.action_scales
            )
        orig_apply(self)

    JointPositionActionTerm.process_actions = delayed_process
    JointPositionActionTerm.apply_actions = delayed_apply


class OnlineSparsePointMaps:
    def __init__(self, count):
        self.trackers = [SparsePointMapTracker(dt=0.02) for _ in range(count)]
        self.pose_history = [{} for _ in range(count)]
        self.maps = [np.zeros((4, 4, 54, 96), dtype=np.float32) for _ in range(count)]
        self.ages = [np.zeros(4, dtype=np.float32) for _ in range(count)]
        self.last_latest = [-1] * count

    def record_pose(self, eid, tick, root_rot, joint_pos, sole_pos_b, sole_vel_b):
        hist = self.pose_history[eid]
        hist[tick] = self.trackers[eid].record_pose(sole_pos_b, sole_vel_b, root_rot, joint_pos)
        if len(hist) > 200:
            del hist[next(iter(hist))]

    def update(self, eid, record, when):
        tracker = self.trackers[eid]
        if record is not None:
            capture_times = record['depth_time']
            latest = bisect.bisect_right(record['depth_available_time'], when + 1e-7) - 1
            if latest > self.last_latest[eid]:
                captured = float(capture_times[latest])
                cap_tick = int(round(captured / 0.02))
                pose = self.pose_history[eid].get(cap_tick)
                if pose is None or abs(captured - cap_tick * 0.02) > 1e-6 or captured > when + 1e-7:
                    raise RuntimeError('Missing causal capture pose: env={} tick={} time={}'.format(
                        eid, cap_tick, captured))
                tracker.add_depth(
                    captured,
                    np.asarray(record['depth'][latest], dtype=np.float32) * 0.001,
                    record['depth_valid'][latest],
                    record['depth_intrinsics'][latest],
                    pose,
                )
                self.last_latest[eid] = latest
        self.maps[eid], self.ages[eid] = tracker.observe(when)


def one_step_audit(cohort, metrics, terrain, eid, arrays, st_exec):
    root = arrays['root_pos']
    rotations = quaternion_matrix(arrays['root_rot'])
    sole = root[:, None, :] + rotate(rotations[:, None], arrays['foot_sole_pos'])
    dz = float(arrays['post_root_pos'][-1, 2] - root[0, 2])
    peak_dz_m = float(np.max(arrays['post_root_pos'][:, 2] - root[0, 2]))
    if metrics is not None:
        geometry = metrics.geometry[eid]
        overall = one_step_per_stair_metrics(
            metrics.terrain, geometry, dict(arrays, sole_world=sole), len(root)
        )
        force = arrays['foot_net_contact_force'][:len(root)]
        z_spawn = float(height(metrics.terrain, [(geometry['x_spawn_m'], geometry['y_spawn_m'])])[0])
        gnd = height(metrics.terrain, sole[..., :2])
        contact = np.linalg.norm(force, axis=-1) > 10.0
        riser_x = geometry['x_first_riser_m']
        landings = []
        for f in range(2):
            c = contact[:, f]
            padded = np.concatenate(([False], c, [False]))
            starts = np.flatnonzero(~padded[:-1] & padded[1:])
            ends = np.flatnonzero(padded[:-1] & ~padded[1:])
            for s, e in zip(starts, ends):
                if e - s < 3 or s < STAND_TICKS:
                    continue
                sx = float(np.median(sole[s:e, f, 0]))
                if sx >= riser_x - 0.04:
                    gz = float(np.median(gnd[s:e, f]))
                    step_idx = int(round((gz - z_spawn) / 0.15))
                    if step_idx >= 1:
                        landings.append((int(s), f, step_idx))
        landings.sort(key=lambda item: item[0])
        t_one, t_tot = 0, 0
        if len(landings) >= 2:
            max_idx = max(item[2] for item in landings)
            climb = []
            for item in landings:
                climb.append(item)
                if item[2] == max_idx:
                    break
            for i in range(len(climb) - 1):
                s_next = climb[i + 1][0]
                if not st_exec[min(s_next, len(st_exec) - 1)]:
                    t_tot += 1
                    if climb[i + 1][2] - climb[i][2] == 1:
                        t_one += 1
        t_ratio = (t_one / t_tot) if t_tot > 0 else None
        return dz, peak_dz_m, overall['one_step_per_stair_ratio'], t_ratio, overall['total_climb_transitions']

    force = arrays['foot_net_contact_force'][:len(root)]
    contact = np.linalg.norm(force, axis=-1) > 10.0
    z0 = float(np.median(sole[:20, :, 2]))
    lands = []
    for f in range(2):
        c = np.concatenate(([False], contact[:, f], [False]))
        starts = np.flatnonzero(~c[:-1] & c[1:])
        ends = np.flatnonzero(c[:-1] & ~c[1:])
        for s, e in zip(starts, ends):
            if e - s >= 3 and s >= 25:
                lands.append((int(s), f, float(np.median(sole[s:e, f, 2])) - z0))
    lands.sort()
    if len(lands) < 3:
        return dz, peak_dz_m, None, None, 0
    zs = np.array([l[2] for l in lands])
    pos = np.diff(zs)
    pos = pos[pos > 0.06]
    if len(pos) < 2:
        return dz, peak_dz_m, None, None, 0
    riser = float(np.median(pos))
    lvl = np.round(zs / riser).astype(int)
    top = int(lvl.max())
    first = np.flatnonzero(lvl >= 1)
    if len(first) == 0 or top < 3:
        return dz, peak_dz_m, None, None, 0
    i0, i1 = max(int(first[0]) - 1, 0), int(np.flatnonzero(lvl == top)[0])
    d = np.diff(lvl[i0:i1 + 1])
    overall_r = float((d == 1).sum() / len(d)) if len(d) else None
    t_one, t_tot = 0, 0
    for idx_i, delta_lvl in enumerate(d):
        s_next = lands[i0 + idx_i + 1][0]
        if not st_exec[min(s_next, len(st_exec) - 1)]:
            t_tot += 1
            if delta_lvl == 1:
                t_one += 1
    t_ratio = (t_one / t_tot) if t_tot > 0 else None
    return dz, peak_dz_m, overall_r, t_ratio, int(len(d))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('cohort', choices=('far',))
    p.add_argument('seed', type=int)
    p.add_argument('--vx', type=float, default=0.50)
    p.add_argument('--delay-substeps', type=int, default=4)
    p.add_argument('--lead-in', type=float, default=2.20)
    p.add_argument('--levels', default='4,5,6,7,5,4,7,6')
    p.add_argument('--seconds', type=float, default=None)
    p.add_argument('--goal-distance', type=float, default=8.0)
    p.add_argument('--static', type=float, default=1.0)
    p.add_argument('--dynamic', type=float, default=0.82)
    p.add_argument('--kp-min', type=float, default=0.95)
    p.add_argument('--kp-max', type=float, default=1.04)
    p.add_argument('--kd-min', type=float, default=0.95)
    p.add_argument('--kd-max', type=float, default=1.06)
    p.add_argument('--split', choices=('train', 'val'), default='train')
    p.add_argument('--cfg-scale', type=float, default=1.25)
    p.add_argument('--det-z0', dest='det_z0', action='store_true', default=True)
    p.add_argument('--no-det-z0', dest='det_z0', action='store_false')
    args = p.parse_args()
    if args.seconds is None:
        args.seconds = 13.0 if args.cohort == 'std' else (15.0 if args.cohort == 'r1527' and args.vx == .45 else 14.0)
    assert args.det_z0 and args.cfg_scale == 1.25 and args.seconds == 14.0 and args.vx == .50
    assert 94001 <= args.seed <= 94012 and 2.10 <= args.lead_in <= 2.35
    assert args.delay_substeps in (4, 5)
    assert 0.92 <= args.static <= 1.12 and 0.76 <= args.dynamic <= 0.92
    assert 0.95 <= args.kp_min <= args.kp_max <= 1.04
    assert 0.95 <= args.kd_min <= args.kd_max <= 1.06

    torch.set_num_threads(2)
    disk_guard()
    assert file_sha256(DEFAULT_CKPT) == EXPECTED_SHA
    levels = [int(x) for x in args.levels.split(',')]
    n = len(levels)
    install_substep_delay_dr(args.delay_substeps)

    import cmdcfg_student_adapter
    import policy as pol
    cmdcfg_student_adapter.load_cmdcfg_policy = load_pointmap_cmdcfg_policy
    cmdcfg_student_adapter.TwoPassCmdCFG = TwoPassPointMapCmdCFG
    online = OnlineSparsePointMaps(n)
    ref = np.asarray(json.loads((ROOT / 'reference_pose.json').read_text())['pose_rad'], dtype=np.float32)

    class BatchedPM3DDAggerStudent(cmdcfg_student_adapter.CommandCFGStudent):
        def __init__(self, count, rng_seed):
            super().__init__(
                NORM, DEFAULT_CKPT, DEFAULT_MANIFEST,
                count=count, device='cuda:0', seed=rng_seed + 999,
                cfg_mode='cfg_step2', cfg_scale=float(args.cfg_scale),
                default_upper_reference=ref,
            )
            self.zero_denoise_calls = 0
            self.plan_calls = 0  # StudentAdapter.step increments self.replans after each plan.
            self.sampler = TwoPassPointMapCmdCFG(
                self.model, self.diffusion, 'cfg_step2', float(args.cfg_scale)
            ).to(self.device).eval()

        @torch.no_grad()
        def plan(self, obs, command, anchor_delta, diagnostic):
            self.plan_calls += 1
            action_shape = (self.count, pol.HORIZON, pol.ACTION_DIM)
            state_shape = (self.count, pol.HORIZON, pol.CONTINUOUS_DIM)
            if args.det_z0:
                za = torch.zeros(action_shape, device=self.device)
                zs = torch.zeros(state_shape, device=self.device)
                self.zero_denoise_calls += 1
            else:
                za = torch.randn(action_shape, device=self.device, generator=self.generator)
                zs = torch.randn(state_shape, device=self.device, generator=self.generator)
            obs = {k: obs[k] for k in ('state', 'base_velocity_valid', 'command', 'upper_reference')}
            obs['pointmap'] = torch.as_tensor(np.stack(online.maps), device=self.device)
            obs['depth_age'] = torch.as_tensor(np.stack(online.ages), device=self.device)
            action, state = self.sampler.denoise(obs, za, zs)
            if not torch.isfinite(action).all() or not torch.isfinite(state).all():
                raise RuntimeError('Nonfinite DAgger student trajectory')
            diagnostic['raw_prediction_costs'] = []
            return action, None

    student = BatchedPM3DDAggerStudent(n, args.seed)
    assert student.model.history_window == 4
    dagger_rng = np.random.default_rng(args.seed + 31337)
    dr_rng = np.random.default_rng(args.seed + 777)

    kp_scale = np.ones((n, 29), dtype=np.float32)
    kd_scale = np.ones((n, 29), dtype=np.float32)
    for gains, low, high in ((kp_scale, args.kp_min, args.kp_max), (kd_scale, args.kd_min, args.kd_max)):
        odd = gains[1::2, :12]
        lo, hi = np.float32(low), np.float32(high)
        if float(lo) < low:
            lo = np.nextafter(lo, np.float32(np.inf))
        if float(hi) > high:
            hi = np.nextafter(hi, np.float32(-np.inf))
        odd[:] = np.clip(dr_rng.uniform(low, high, size=odd.shape), lo, hi)
        assert (gains[::2] == 1).all() and (gains[:, 12:] == 1).all()
        assert (odd.astype(float) >= low).all() and (odd.astype(float) <= high).all()

    schedule = np.zeros((round(args.seconds / 0.02), n, 5), np.float32)
    onset = STAND_TICKS if args.cohort in ('r1527', 'far') else 0
    schedule[:onset, :, 3] = 1.0
    schedule[onset:, :, 0] = args.vx

    metrics = None
    if args.cohort in ('r1527', 'far'):
        scan = inspect.getsource(FootholdMetrics)
        scan = replace_once(scan, 'riser - 2.2', 'riser - self.target')
        scan = replace_once(scan, '2.0 <= riser - spawn_x <= 2.4',
                            'abs(riser - spawn_x - self.target) < 0.001')
        scope = dict(np=np, height=height)
        exec(compile(scan, 'eval_foothold_suite.py', 'exec'), scope)
        metrics = scope['FootholdMetrics']()
        metrics.target = args.lead_in
        metrics.reference = ref

    recorder = ROOT / 'reference/teacher_recording_v2/record_episodes.py'
    sys.path.insert(0, str(recorder.parent))
    patch_d455_depth_bank()
    import recording_io

    def validate_dagger_episode(path):
        with h5py.File(path, 'r') as f:
            T = int(f.attrs['length'])
            Td = len(f['depth'])
            for key, shape in [('state', (T, 114)), ('command', (T, 5)), ('action', (T, 29)),
                               ('executed_action', (T, 29)), ('student_executed', (T,)),
                               ('far_approach_handoff_valid', (T,)), ('dagger_handoff_valid', (T,)), ('body_pos', (T, 30, 3)),
                               ('body_rot', (T, 30, 4)), ('foot_contact', (T, 4)),
                               ('foot_sole_pos', (T, 2, 3)), ('foot_sole_rot', (T, 2, 6)),
                               ('depth', (Td, 54, 96)), ('depth_valid', (Td, 54, 96))]:
                assert f[key].shape == shape, (key, f[key].shape, shape)
            assert f['depth'].dtype == np.uint16
            invalid = f['depth_valid'][:] == 0
            assert np.all(f['depth'][:][invalid] == 2000)
            assert np.all(f['dagger_handoff_valid'][:] <= f['train_window_valid'][:])
            assert f.attrs['camera_pose_sha256'] == CAMERA_POSE_SHA
            assert np.all(np.diff(f['time'][:]) > 0) and np.all(np.diff(f['depth_time'][:]) > 0)
            dx = f.attrs['x_first_riser_m'] - f['root_pos'][:, 0]
            expected = f['dagger_handoff_valid'][:].astype(bool) & (dx >= .65) & (dx <= 2.20)
            assert np.array_equal(f['far_approach_handoff_valid'][:], expected)
            return dict(
                lead_in_m=float(f.attrs['lead_in_m']),
                targeted_handoff_tick=int(f.attrs['targeted_handoff_tick']),
                targeted_handoff_dx_m=float(f.attrs['targeted_handoff_dx_m']),
                targeted_handoff_duration=int(f.attrs['targeted_handoff_duration']),
                teacher_far_ticks=int(f.attrs['teacher_far_ticks']),
                teacher_far_hits=int(f.attrs['teacher_far_hits']),
                teacher_far_false_lift_rate=float(f.attrs['teacher_far_false_lift_rate']),
                far_approach_handoff_windows=int(expected.sum()),
                source_group=str(f.attrs['source_group']), env_id=int(f.attrs['env_id']),
                teacher_mean_leg_diff=float(f.attrs['teacher_mean_leg_diff']),
                teacher_knee_diff=float(f.attrs['teacher_knee_diff']),
                swing_riser_scuff_count=int(f.attrs['swing_riser_scuff_count']) if metrics is not None else None,
                stance_tread_edge_violation_rate=float(f.attrs['stance_tread_edge_violation_rate']) if metrics is not None else None,
                late_train_windows=int(f.attrs['late_train_windows']), late_handoff_windows=int(f.attrs['late_handoff_windows']),
                path=str(path), frames=T, depth_frames=Td, bytes=Path(path).stat().st_size,
                success=bool(f.attrs['success']),
                terrain_level=int(f.attrs['terrain_level']), dz_m=float(f.attrs['dz_m']), peak_dz_m=float(f.attrs['peak_dz_m']),
                one_step_per_stair_ratio=float(f.attrs.get('one_step_per_stair_ratio', -1.0)),
                teacher_one_step_ratio=float(f.attrs.get('teacher_one_step_ratio', -1.0)),
                train_windows=int(f['train_window_valid'][:].sum()),
                handoff_windows=int(f['dagger_handoff_valid'][:].sum()),
                student_executed_fraction=float(f['student_executed'][:].mean()),
                kp_scale_mean=float(np.mean(kp_scale[int(f.attrs['env_id']), :12])),
                kd_scale_mean=float(np.mean(kd_scale[int(f.attrs['env_id']), :12])),
                delay_substeps=int(args.delay_substeps),
                split=str(f.attrs['split']), terrain_seed=int(f.attrs['terrain_seed']),
            )

    recording_io.validate_episode = validate_dagger_episode

    source = recorder.read_text()
    source = replace_once(source, '    cfg=core.add_clean_camera(core.configure(ckpt,args))',
        '    cfg=CONFIGURE(core.add_clean_camera(core.configure(ckpt,args)), replace)')
    source = replace_once(source, """    def commands():
        env.command_manager.commands.zero_();env.command_manager.commands[:,0]=args.vx
        env.command_manager.commands[:,4]=1.  # native moving flag""",
        """    def commands(step=0):
        env.command_manager.commands.zero_()
        env.command_manager.commands[:, :3]=torch.as_tensor(COMMANDS[step, :, :3])
        env.command_manager.commands[:, 4]=torch.as_tensor(1.-COMMANDS[step, :, 3])""")
    source = replace_once(source, '                commands();root=', '                commands(step);root=')
    source = replace_once(source, '    from rpl_training.terms.observation import ref_upper_dof_pos',
        '    if METRICS is not None: METRICS.verify_links(sim, feet)\n'
        '    from rpl_training.terms.observation import ref_upper_dof_pos')
    old_cam = (
        "                  pose_randomization={'enable':True,'translation_min':[-.01]*3,'translation_max':[.01]*3,\n"
        "                                      'rotation_min_deg':[-2.]*3,'rotation_max_deg':[2.]*3},\n"
        "                  fov_randomization={'enable':True,'min_fov_deg':96.41,'max_fov_deg':106.41})"
    )
    new_cam = (
        "                  pose_randomization={'enable':True,'translation_min':[-.010]*3,'translation_max':[.010]*3,\n"
        "                                      'rotation_min_deg':[-1.5]*3,'rotation_max_deg':[1.5]*3},\n"
        "                  fov_randomization={'enable':False})\n"
        "    poses=dict(params['poses'])\n"
        "    poses['front_depth']=replace(poses['front_depth'],camera_body_link=CAMERA['body_link'],\n"
        "        camera_offset=CAMERA['xyz_m'],camera_rotation=CAMERA['rpy_deg'])\n"
        "    params['poses']=poses"
    )
    source = replace_once(source, old_cam, new_cam)
    source = replace_once(
        source,
        '    term,=env.action_manager._term_instances.values()',
        "    term,=env.action_manager._term_instances.values()\n"
        "    assert [sim.dof_names[i] for i in (4,10)] == ['left_ankle_pitch_joint','right_ankle_pitch_joint']\n"
        "    term.p_gains[[4,10]] = 45.",
    )
    source = replace_once(
        source,
        '    assert np.allclose(npcopy(term._kp_scale),1) and np.allclose(npcopy(term._kd_scale),1)',
        '    if term._kp_scale.shape[0] == 1:\n'
        '        term._kp_scale = term._kp_scale.expand(n, -1).clone()\n'
        '    if term._kd_scale.shape[0] == 1:\n'
        '        term._kd_scale = term._kd_scale.expand(n, -1).clone()\n'
        '    term._kp_scale.copy_(torch.as_tensor(KP_SCALE_ALL, dtype=term._kp_scale.dtype, device=term._kp_scale.device))\n'
        '    term._kd_scale.copy_(torch.as_tensor(KD_SCALE_ALL, dtype=term._kd_scale.dtype, device=term._kd_scale.device))',
    )
    source = replace_once(
        source,
        '    obs=env.reset_all();commands();env._compute_observations();obs=env.obs_buf_dict',
        '    _orig_compute=env._compute_observations\n'
        '    def _locked_compute(*a,**kw):\n'
        '        env.ref_upper_dof_pos.copy_(torch.as_tensor(REFERENCE,device=env.ref_upper_dof_pos.device))\n'
        '        commands(min(tick[0]+1,steps-1) if active[0] else 0)\n'
        '        return _orig_compute(*a,**kw)\n'
        '    env._compute_observations=_locked_compute\n'
        '    obs=env.reset_all()\n'
        '    if METRICS is not None:\n'
        '        METRICS.spawn(terrain,sim)\n'
        '        sim.robot_root_states[:,3:7]=torch.tensor([0.,0.,0.,1.])\n'
        '        sim.robot_root_states[:,7:13]=0.\n'
        '        sim.set_actor_root_state_tensor_robots()\n'
        '    sim.dof_pos[:,15:29]=torch.as_tensor(REFERENCE,device=sim.dof_pos.device)\n'
        '    sim.dof_vel[:,15:29]=0\n'
        '    sim.set_dof_state_tensor_robots()\n'
        '    commands();env._compute_observations();obs=env.obs_buf_dict\n'
        "    _dagger_mode=['teacher']*n\n"
        '    _dagger_rem=[0]*n\n'
        '    _targeted_at=[-1]*n\n'
        '    _targeted_dx=[None]*n\n'
        '    _targeted_duration=[0]*n',
    )
    source = replace_once(
        source,
        "    bank=DepthBank(n,args.seed+9000, rectangular_occlusion=args.terrain!='stepping_stones_columns')",
        '    bank=DepthBank(n,args.seed+9000, rectangular_occlusion=False)\n'
        '    student_bank=DepthBank(n,args.seed+19000, augment=False)\n'
        '    baseline_m=np.random.default_rng(args.seed+455).uniform(.085,.110,n)\n'
        '    student_noise_rng=np.random.default_rng(args.seed+17001)',
    )
    source = replace_once(
        source,
        '        bank.add(npcopy(camera.depth_buffer[:,0]),when,npcopy(camera._global_pos[:,0]),',
        '        raw_depth=npcopy(camera.depth_buffer[:,0])\n'
        '        student_depth=MASK_D455(raw_depth, baseline_m=.095)\n'
        '        student_depth += (student_noise_rng.normal(size=student_depth.shape).astype(np.float32) * \n'
        '            student_noise_rng.uniform(.003,.005,n)[:,None,None] * (student_depth>.1))\n'
        '        student_bank.add(student_depth,when,npcopy(camera._global_pos[:,0]),\n'
        '                         npcopy(camera._global_quat[:,0]),fov,live)\n'
        '        bank.add(MASK_D455(raw_depth, baseline_m=baseline_m),when,npcopy(camera._global_pos[:,0]),',
    )
    source = replace_once(
        source,
        "                  rpl_commit='1ca0250ba3745381cfbfb2b72ebcf55e995076da',holosoma_commit='91647eed1ba82db3b242cd1057035ab76b63c5c0')",
        '                  camera_pose_sha256=CAMERA_POSE_SHA, d455_fov_mask=True, ref_locked=True,\n'
        '                  dagger_recovery=True, dagger_cfg_mode=DAGGER_CFG_MODE, dagger_cfg_scale=DAGGER_CFG_SCALE,\n'
        '                  dagger_student_baseline_m=.095, dagger_student_depth_noise_std_m=[.003,.005], dagger_student_checkpoint_sha256=STUDENT_SHA,\n'
        '                  capture_recipe=CAPTURE_RECIPE, delay_substeps=DELAY_SUBSTEPS, action_delay_s=DELAY_SUBSTEPS*0.005,\n'
        "                  applied_target_semantics='physics_q_target_applied is the delayed absolute PD target rad',\n"
        "                  rpl_commit='1ca0250ba3745381cfbfb2b72ebcf55e995076da',holosoma_commit='91647eed1ba82db3b242cd1057035ab76b63c5c0')",
    )
    old_step_block = '''                action=torch.cat(actions,dim=1);raw=npcopy(action);target=defaults+np.clip(raw,-100,100)*scales
                commands5=np.tile([args.vx,0.,0.,0.,0.],(n,1)).astype(np.float32)'''
    new_step_block = '''                action=torch.cat(actions,dim=1);raw=npcopy(action);target=defaults+np.clip(raw,-100,100)*scales
                if step % 50 == 0:
                    DISK_GUARD()
                for _eid in np.flatnonzero(was_live):
                    ONLINE.record_pose(_eid, step, root[_eid,3:7], q[_eid], footpos[_eid], footvel[_eid])
                    ONLINE.update(_eid, student_bank.data[_eid], when)
                commands5=COMMANDS[step]
                _vel_false=np.zeros(n,dtype=bool)
                _st_raw=DAGGER_STUDENT.step(state114,_vel_false,student_bank,when,defaults,scales,commands5[:,:3]).numpy()
                _st_target=defaults+np.clip(_st_raw,-100,100)*scales
                _st_target[:,15:]=np.clip(_st_target[:,15:],REFERENCE[None,:]-0.15,REFERENCE[None,:]+0.15)
                _st_target=np.clip(_st_target,limits[:,0],limits[:,1])
                _st_target=np.clip(_st_target,q-0.78,q+0.78)
                _st_raw_clamped=np.clip((_st_target-defaults)/scales,-100,100).astype(np.float32)
                _base_h=npcopy(terrain.base_heights).reshape(-1)
                _tilt_deg=np.degrees(np.arccos(np.clip(-gravity[:,2],-1.0,1.0)))
                _use_student=np.zeros(n,dtype=bool)
                for _eid in range(n):
                    if not was_live[_eid]:
                        continue
                    if step < 20 or not DAGGER_STUDENT.ready:
                        _dagger_mode[_eid]='teacher'
                        _use_student[_eid]=False
                    else:
                        unsafe = _base_h[_eid]<0.56 or _tilt_deg[_eid]>14.0
                        dx = METRICS.geometry[_eid]['x_first_riser_m'] - float(root[_eid,0])
                        if (_targeted_at[_eid] < 0 and _dagger_mode[_eid]=='student'
                                and 0.65 <= dx <= 1.85):
                            _targeted_at[_eid]=step
                            _targeted_dx[_eid]=dx
                            _dagger_mode[_eid]='teacher'
                            _targeted_duration[_eid]=int(DAGGER_RNG.integers(45,66))
                            _dagger_rem[_eid]=_targeted_duration[_eid]
                        elif unsafe and (_dagger_mode[_eid]=='student' or _dagger_rem[_eid]<=0):
                            _dagger_mode[_eid]='teacher'
                            _dagger_rem[_eid]=int(DAGGER_RNG.integers(65,86))
                        elif (_targeted_at[_eid] < 0 and _dagger_mode[_eid]=='student'
                              and dx > 1.85):
                            _dagger_rem[_eid]=max(_dagger_rem[_eid],1)
                        elif _dagger_rem[_eid]<=0:
                            if _dagger_mode[_eid]=='teacher':
                                _dagger_mode[_eid]='student'
                                _dagger_rem[_eid]=int(DAGGER_RNG.integers(60,116))
                            else:
                                _dagger_mode[_eid]='teacher'
                                _dagger_rem[_eid]=int(DAGGER_RNG.integers(65,86))
                        _use_student[_eid]=(_dagger_mode[_eid]=='student')
                        _dagger_rem[_eid]-=1
                _exec_target=np.where(_use_student[:,None],_st_target,target)
                _exec_raw=np.where(_use_student[:,None],_st_raw_clamped,raw)
                _exec_action_tensor=torch.as_tensor(_exec_raw,dtype=action.dtype,device=action.device)'''
    source = replace_once(source, old_step_block, new_step_block)
    source = replace_once(
        source,
        '                    friction_static=np.full(n,args.friction_static,np.float32),friction_dynamic=np.full(n,args.friction_dynamic,np.float32))',
        '                    friction_static=np.full(n,args.friction_static,np.float32),friction_dynamic=np.full(n,args.friction_dynamic,np.float32),\n'
        '                    executed_action=_exec_target.astype(np.float32),student_executed=_use_student.astype(np.uint8))',
    )
    source = replace_once(source, "                obs,reward,_,_=env.step({'actions':action})", "                obs,reward,_,_=env.step({'actions':_exec_action_tensor})")
    source = replace_once(source, '                last_target=target.copy()', '                last_target=_exec_target.copy()')
    source = replace_once(
        source,
        "        post['physics_tau_applied'] = npcopy(term.torques_substep)",
        "        post['physics_tau_applied'] = npcopy(term.torques_substep)\n"
        "        post['physics_q_target_applied'] = npcopy(term.delayed_target_substep)",
    )
    source = replace_once(
        source,
        "for key in ['physics_q_pre','physics_dq_pre','physics_tau_applied']:",
        "for key in ['physics_q_pre','physics_dq_pre','physics_tau_applied','physics_q_target_applied']:",
    )
    old_qual = '''            task=bool(live[eid] and length==steps and goal_reached[eid])
            success=bool(task and maximum[eid]<=math.radians(10))
            unclipped = kp*(a['action'][:,None,:]-a['physics_q_pre'])-kd*a['physics_dq_pre']
            expected_tau = np.clip(unclipped,-effort_limits,effort_limits)
            assert np.allclose(expected_tau,a['physics_tau_applied'],atol=5e-4), 'Native applied torque mismatch'
            a['physics_tau_saturated'] = (np.abs(unclipped)>effort_limits).astype(np.uint8)
            framevalid=(a['depth_selected_indices']>=0).all(1)&(a['joint_limit_excess_physics']<=math.radians(10))
            a['valid']=framevalid.astype(np.uint8)
            window=framevalid.copy();window[:9]=False;window[max(0,length-20):]=False
            if not success:window[:]=False
            a['train_window_valid']=window.astype(np.uint8)'''
    new_qual = '''            DISK_GUARD()
            task=bool(live[eid] and length==steps and goal_reached[eid])
            unclipped = (kp*KP_SCALE_ALL[eid])*(a['physics_q_target_applied']-a['physics_q_pre'])-(kd*KD_SCALE_ALL[eid])*a['physics_dq_pre']
            expected_tau = np.clip(unclipped,-effort_limits,effort_limits)
            assert np.allclose(expected_tau,a['physics_tau_applied'],atol=5e-4), 'Native applied torque mismatch'
            a['physics_tau_saturated'] = (np.abs(unclipped)>effort_limits).astype(np.uint8)
            framevalid=(a['depth_selected_indices']>=0).all(1)&(a['joint_limit_excess_physics']<=math.radians(10))&(a['native_termination']==0)
            a['valid']=framevalid.astype(np.uint8)
            st_exec=a['student_executed'].astype(bool)
            window=np.zeros(length,dtype=bool)
            for _t in range(9,max(9,length-20)):
                if framevalid[_t:_t+21].all() and (not st_exec[_t:_t+20].any()):
                    window[_t]=True
            handoff=np.zeros(length,dtype=bool)
            for _t in range(9,max(9,length-20)):
                if window[_t] and st_exec[max(0,_t-15):_t].any():
                    handoff[_t]=True
            dz_m, peak_dz_m, overall_1s, t_1s, n_trans = ONE_STEP_AUDIT(COHORT, METRICS, terrain, eid, a, st_exec)
            assert DAGGER_STUDENT.plan_calls == DAGGER_STUDENT.replans > 0
            assert DAGGER_STUDENT.zero_denoise_calls == (DAGGER_STUDENT.replans if DET_Z0 else 0)
            tmask = (~st_exec) & framevalid
            diff = np.abs(a['action'][tmask, :12] - a['joint_pos'][tmask, :12])
            leg_diff = float(diff.mean()) if len(diff) else None
            knee_diff = float(diff[:, [3, 9]].mean()) if len(diff) else None
            scuffs = edge_rate = None
            if METRICS is not None:
                sole = a['root_pos'][:, None, :] + rotate(quaternion_matrix(a['root_rot'])[:, None], a['foot_sole_pos'])
                row = dict(survival_s=length*dt, dz_m=dz_m)
                METRICS.episode(eid, row, dict(a, sole_world=sole), length)
                scuffs = row['swing_riser_scuff_count']
                edge_rate = row['stance_tread_edge_violation_rate']
            dx = METRICS.geometry[eid]['x_first_riser_m'] - a['root_pos'][:,0]
            far = (dx >= 0.65) & (dx <= 2.20)
            far_handoff = handoff & far
            teacher_far = (~st_exec) & far
            knee_high = np.rad2deg(a['joint_pos'][:,[3,9]].max(axis=1)) > 70.0
            clearance = sole[...,2] - TERRAIN_HEIGHT(METRICS.terrain, sole[...,:2])
            foot_high = clearance.max(axis=1) > 0.14
            suite_far = (dx >= .65) & (dx <= 2.)
            assert int((suite_far & (knee_high | foot_high)).sum()) == row['far_approach_hits']['combined']
            n_far = int(teacher_far.sum())
            hits = int((teacher_far & (knee_high | foot_high)).sum())
            rate = hits / n_far if n_far else None
            start = _targeted_at[eid]
            duration = _targeted_duration[eid]
            targeted = (start > 0 and start + duration <= length and st_exec[start-1]
                        and not st_exec[start:start+duration].any())
            checks = dict(targeted_handoff=bool(targeted),
                          far_approach_handoff_windows=int(far_handoff.sum()) >= 8,
                          teacher_far_false_lift_rate=rate is not None and rate <= .06,
                          train_windows=int(window.sum()) >= 60, handoff_windows=int(handoff.sum()) >= 15,
                          dz_m=dz_m >= (1.35 if COHORT == 'r1527' else 1.15),
                          teacher_one_step_ratio=t_1s is not None and t_1s >= 0.85,
                          one_step_per_stair_ratio=overall_1s is not None and overall_1s >= 0.80)
            if METRICS is not None:
                checks.update(swing_riser_scuff_count=scuffs <= 2,
                              stance_tread_edge_violation_rate=edge_rate is not None and edge_rate <= 0.25)
            kept = all(checks.values())
            audit = dict(env_id=eid, cohort=COHORT, terrain_seed=args.seed, terrain_level=levels[eid],
                         lead_in_m=METRICS.geometry[eid]['lead_in_m'],
                         targeted_handoff_tick=start, targeted_handoff_dx_m=_targeted_dx[eid],
                         targeted_handoff_duration=duration, teacher_far_ticks=n_far, teacher_far_hits=hits,
                         teacher_far_false_lift_rate=rate, far_approach_handoff_windows=int(far_handoff.sum()),
                         kept=kept, rejected_by=[k for k, ok in checks.items() if not ok],
                         train_windows=int(window.sum()), handoff_windows=int(handoff.sum()),
                         late_train_windows=int(window[500:801].sum()), late_handoff_windows=int(handoff[500:801].sum()),
                         dz_m=dz_m, peak_dz_m=peak_dz_m, teacher_one_step_ratio=t_1s, one_step_per_stair_ratio=overall_1s,
                         teacher_mean_leg_diff=leg_diff, teacher_knee_diff=knee_diff,
                         swing_riser_scuff_count=scuffs, stance_tread_edge_violation_rate=edge_rate,
                         kp_scale_mean=float(KP_SCALE_ALL[eid,:12].mean()),
                         delay_substeps=DELAY_SUBSTEPS, det_z0=DET_Z0, replans=DAGGER_STUDENT.replans,
                         zero_denoise_calls=DAGGER_STUDENT.zero_denoise_calls,
                         recorded_ticks=length, teacher_valid_ticks=int(tmask.sum()))
            AUDITS.append(audit)
            print('DAGGER_AUDIT', json.dumps(audit, allow_nan=False), flush=True)
            success = kept
            if not kept:
                window[:]=False
                handoff[:]=False
                far_handoff[:]=False
            a['far_approach_handoff_valid']=far_handoff.astype(np.uint8)
            a['train_window_valid']=window.astype(np.uint8)
            a['dagger_handoff_valid']=handoff.astype(np.uint8)'''
    source = replace_once(source, old_qual, new_qual)
    source = patch_clean_depth_metadata(source)
    source = replace_once(source, 'info=dict(metadata,episode_id',
                          'info=dict(metadata,**EXTRA_METADATA(eid, dz_m, overall_1s, t_1s, n_trans, audit),stereo_baseline_m=float(baseline_m[eid]),episode_id')
    source = replace_once(
        source,
        '            receipts.append(save_episode(path,a,bank.data[eid],info))',
        '            if kept:\n'
        '                receipts.append(save_episode(path,a,bank.data[eid],info))',
    )
    source = replace_once(
        source,
        "ckpt_path=next((args.repo/'rpl_training/data/models'/args.terrain).glob('*/model_74998.pt'))",
        "ckpt_path=args.repo/'rpl_training/data/models/stairs_up/20261016_222329/model_74998.pt'",
    )

    def configure(cfg, replace):
        if args.cohort == 'r1527':
            return suite_r_config(cfg, replace)
        if args.cohort == 'far':
            return uphill_config(cfg, replace)
        return cfg

    def extra_metadata(eid, dz_m, overall_1s, t_1s, n_trans, audit):
        row = dict(
            source_group='pm3d_dagger_far_r25',
            env_id=int(eid),
            dz_m=float(dz_m), peak_dz_m=audit["peak_dz_m"],
            one_step_per_stair_ratio=float(-1.0 if overall_1s is None else overall_1s),
            teacher_one_step_ratio=float(-1.0 if t_1s is None else t_1s),
            climb_transitions=int(n_trans),
            kp_scale_legs=kp_scale[eid, :12].tolist(),
            kd_scale_legs=kd_scale[eid, :12].tolist(),
            height_zero='lower_heading_frame_sole',
        )
        for key in ('targeted_handoff_tick','targeted_handoff_dx_m','targeted_handoff_duration',
                    'teacher_far_ticks','teacher_far_hits','teacher_far_false_lift_rate','swing_riser_scuff_count', 'stance_tread_edge_violation_rate', 'teacher_mean_leg_diff',
                    'teacher_knee_diff', 'kp_scale_mean', 'zero_denoise_calls', 'replans', 'det_z0',
                    'teacher_valid_ticks', 'late_train_windows', 'late_handoff_windows'):
            row[key] = audit[key]
        if metrics is not None:
            row.update(metrics.geometry[eid])
        return row

    audits = []
    source = replace_once(source, "        result=dict(terrain=args.terrain,episodes=n,", 
                          "        result=dict(audits=AUDITS,terrain=args.terrain,episodes=n,")
    out_dir = PLAN_B_DIR / 'pm3d_dagger_far_r25' / ('%s_%d' % (args.cohort, args.seed))
    out_dir.parent.mkdir(parents=True, exist_ok=True)
    if out_dir.exists():
        raise FileExistsError(out_dir)

    sys.argv = [
        str(recorder),
        '--repo', str(ROOT),
        '--output', str(out_dir),
        '--terrain', 'stairs_up',
        '--num-envs', str(n),
        '--levels', args.levels,
        '--seconds', str(args.seconds),
        '--vx', str(args.vx),
        '--goal-distance', str(args.goal_distance),
        '--seed', str(args.seed),
        '--split', args.split,
        '--friction-static', str(args.static),
        '--friction-dynamic', str(args.dynamic),
        '--min-free-gib', '10.0',
    ]
    exec(
        compile(source, str(recorder), 'exec'),
        dict(
            __name__='__main__',
            __file__=str(recorder),
            CAMERA=CAMERA,
            CAMERA_POSE_SHA=CAMERA_POSE_SHA,
            MASK_D455=mask_d455,
            REFERENCE=ref,
            DAGGER_STUDENT=student,
            DAGGER_RNG=dagger_rng,
            DET_Z0=args.det_z0,
            AUDITS=audits,
            DAGGER_CFG_MODE='cfg_step2',
            DAGGER_CFG_SCALE=float(args.cfg_scale),
            STUDENT_SHA=EXPECTED_SHA,
            CAPTURE_RECIPE='waist_pm3d_sparse_dagger_r25',
            DELAY_SUBSTEPS=int(args.delay_substeps),
            KP_SCALE_ALL=kp_scale,
            KD_SCALE_ALL=kd_scale,
            ONLINE=online,
            COMMANDS=schedule,
            METRICS=metrics,
            TERRAIN_HEIGHT=height,
            COHORT=args.cohort,
            ONE_STEP_AUDIT=one_step_audit,
            DISK_GUARD=disk_guard,
            CONFIGURE=configure,
            EXTRA_METADATA=extra_metadata,
        ),
    )


if __name__ == '__main__':
    main()

