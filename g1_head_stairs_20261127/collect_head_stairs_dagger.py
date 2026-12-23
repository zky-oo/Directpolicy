"""Collect On-Policy Windowed Teacher-Recovery DAgger trajectories on stairs_up under substep delay."""
import argparse
import hashlib
import json
from pathlib import Path
import shutil
import sys

import isaacgym  # must precede torch
import numpy as np
import torch

from substep_delay import install_substep_delay

HERE = Path(__file__).resolve().parent
ROOT = Path('/var/tmp/g1_reference_continuity_20261121')
NORM = Path('/var/tmp/g1_hardware_dp_20261123/normalizer.json')
CAMERA_JSON = HERE / 'camera.json'
CAMERA = json.loads(CAMERA_JSON.read_text())
DEFAULT_CKPT = HERE / 'stairs_v8d_cmdcfg_weights' / 'student_final.pt'
DEFAULT_MANIFEST = HERE / 'stairs_v8d_cmdcfg_weights' / 'training_manifest.json'
ARM_CLAMP = 0.15
FOV_SLICE = np.s_[6:48, 10:86]


def replace_once(text, old, new):
    count = text.count(old)
    if count != 1:
        raise ValueError(f'Expected 1 occurrence of {old!r}, found {count}')
    return text.replace(old, new, 1)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('root', type=Path)
    p.add_argument('output', type=Path)
    p.add_argument('seed', type=int)
    p.add_argument('--levels', default='4,5,6,7')
    p.add_argument('--seconds', type=float, default=13.0)
    p.add_argument('--vx', type=float, default=0.45)
    p.add_argument('--goal-distance', type=float, default=2.5)
    p.add_argument('--split', choices=('train', 'val'), default='train')
    p.add_argument('--static', type=float, default=1.1)
    p.add_argument('--dynamic', type=float, default=0.9)
    p.add_argument('--delay-substeps', type=int, default=4)
    p.add_argument('--cfg-mode', choices=('off', 'cfg_step2'), default='cfg_step2')
    p.add_argument('--cfg-scale', type=float, default=1.3)
    p.add_argument('--student-depth-noise', type=int, choices=(0, 1, 2), default=0)
    p.add_argument('--checkpoint', type=Path, default=DEFAULT_CKPT)
    p.add_argument('--manifest', type=Path, default=DEFAULT_MANIFEST)
    p.add_argument('--push', action='store_true')
    args = p.parse_args()

    levels = [int(x) for x in args.levels.split(',')]
    if not 1 <= len(levels) <= 4 or len(set(levels)) != len(levels):
        raise ValueError(f'Need 1..4 distinct stair levels, got {levels}')
    if shutil.disk_usage('/var/tmp').free < 7 * 1024 ** 3:
        raise RuntimeError('Less than 7 GiB free on /var/tmp')

    install_substep_delay(args.delay_substeps, audit_recording=True)

    import cmdcfg_policy
    import cmdcfg_student_adapter
    import policy as pol
    from cmdcfg_v3 import TwoPassCmdCFGv3, load_cmdcfg_v3_policy
    cmdcfg_policy.load_cmdcfg_policy = load_cmdcfg_v3_policy
    cmdcfg_student_adapter.load_cmdcfg_policy = load_cmdcfg_v3_policy
    cmdcfg_student_adapter.TwoPassCmdCFG = TwoPassCmdCFGv3
    from collect_head_flat_clean import mask_d435, patch_clean_depth_bank, patch_clean_depth_metadata

    ref = np.asarray(json.loads((args.root / 'reference_pose.json').read_text())['pose_rad'], dtype=np.float32)

    class BatchedDAggerStudent(cmdcfg_student_adapter.CommandCFGStudent):
        def __init__(self, count, noise_flag, rng_seed):
            self._noise_level = int(noise_flag)
            self._noise_rng = np.random.default_rng(rng_seed + 17001)
            self._latent_noise = None
            super().__init__(
                NORM, args.checkpoint, args.manifest,
                count=count, device='cuda:0', seed=rng_seed + 999,
                cfg_mode=args.cfg_mode, cfg_scale=float(args.cfg_scale),
                default_upper_reference=ref,
            )
            self.sampler = TwoPassCmdCFGv3(self.model, self.diffusion, args.cfg_mode, float(args.cfg_scale)).to(self.device).eval()

        def observation(self, bank, now):
            values = super().observation(bank, now)
            if values is None or self._noise_level == 0:
                return values
            hole_frac = 0.25 if self._noise_level >= 2 else 0.10
            bias_m = 0.10 if self._noise_level >= 2 else 0.05
            depth = values['depth'].clone()
            mask = values['depth_valid'].clone()
            b = depth.shape[0]
            hole_geom = np.zeros((b, 54, 96), dtype=bool)
            for i in range(b):
                flat_fov = hole_geom[i][FOV_SLICE].reshape(-1)
                n_drop = max(1, int(round(hole_frac * flat_fov.size)))
                drop_idx = self._noise_rng.choice(flat_fov.size, size=n_drop, replace=False)
                flat_fov[drop_idx] = True
            h_t = torch.from_numpy(hole_geom).to(device=mask.device)[:, None, None]
            mask = torch.where(h_t, torch.zeros_like(mask), mask)
            depth = torch.clamp(depth + (bias_m / 0.95), -1.0, 1.0)
            depth = torch.where(mask > 0.5, depth, torch.ones_like(depth))
            values = dict(values, depth=depth, depth_valid=mask)
            return values

        def plan(self, obs, command, anchor_delta, diagnostic):
            fresh = pol.HORIZON if self._latent_noise is None else 1
            tail = tuple(torch.randn((self.count, fresh, dim), device=self.device, generator=self.generator)
                         for dim in (pol.ACTION_DIM, pol.CONTINUOUS_DIM))
            self._latent_noise = tail if self._latent_noise is None else tuple(
                torch.cat((prior[:, 1:], new), dim=1) for prior, new in zip(self._latent_noise, tail))
            obs = dict(obs, depth=torch.where(obs['depth_valid'] > 0.5, obs['depth'], 1.0))
            action, state = self.sampler.denoise(obs, *self._latent_noise)
            if not torch.isfinite(action).all() or not torch.isfinite(state).all():
                raise RuntimeError('Nonfinite DAgger student trajectory')
            diagnostic['raw_prediction_costs'] = []
            return action, None

    student = BatchedDAggerStudent(len(levels), args.student_depth_noise, args.seed)
    dagger_rng = np.random.default_rng(args.seed + 31337)

    recorder = args.root / 'reference/teacher_recording_v2/record_episodes.py'
    sys.path.insert(0, str(recorder.parent))
    patch_clean_depth_bank()
    import recording_io
    def validate_dagger_episode(path):
        import h5py
        with h5py.File(path, 'r') as f:
            T = int(f.attrs['length']); Td = len(f['depth'])
            for key, shape in [('state', (T, 114)), ('command', (T, 5)), ('action', (T, 29)),
                               ('executed_action', (T, 29)), ('student_executed', (T,)),
                               ('dagger_handoff_valid', (T,)), ('body_pos', (T, 30, 3)),
                               ('body_rot', (T, 30, 4)), ('foot_contact', (T, 4)),
                               ('foot_sole_pos', (T, 2, 3)), ('foot_sole_rot', (T, 2, 6)),
                               ('depth', (Td, 54, 96)), ('depth_valid', (Td, 54, 96))]:
                assert f[key].shape == shape, (key, f[key].shape, shape)
            assert f['depth'].dtype == np.uint16
            assert np.all(np.diff(f['time'][:]) > 0) and np.all(np.diff(f['depth_time'][:]) > 0)
            idx = f['depth_selected_indices'][:]; tm = f['time'][:]
            for j in range(4):
                v = idx[:, j] >= 0
                assert np.all(f['depth_available_time'][:][idx[v, j]] <= tm[v] + 1e-6)
            assert np.allclose(f['action'][:], f['q_target'][:])
            assert np.array_equal(f['foot_contact'][:], (f['foot_contact_force4'][:] > 10).astype(np.uint8))
            assert np.array_equal(f['state'][:, 67:96][1:], f['executed_action'][:-1])
            st = f['student_executed'][:].astype(bool)
            assert np.array_equal(f['executed_action'][~st], f['action'][~st])
            assert len(f['depth_valid']) == Td and np.all(f['depth'][:] > 0)
            assert f['physics_tau_applied'].shape == (T, 4, 29)
            assert np.allclose(f['depth_reason_fraction'][:].sum(1), 1, atol=1e-6)
            assert np.allclose(f['depth_reason_fraction'][:, -1], f['depth_valid'][:].mean((1, 2)), atol=1e-6)
            limits = np.asarray(json.loads(f.attrs['hard_joint_limits']))
            target = f['action'][:]
            target_excess = np.maximum(limits[:, 0] - target, target - limits[:, 1]).clip(0)
            result = dict(path=str(path), frames=T, depth_frames=Td, success=bool(f.attrs['success']),
                          terrain_level=int(f.attrs['terrain_level']), distance_m=float(f.attrs['distance_m']),
                          joint_limit_excess_deg=float(np.rad2deg(f.attrs['joint_limit_excess_rad'])),
                          push_count=sum(bool(e['applied']) for e in json.loads(f.attrs['push_events'])),
                          train_windows=int(f['train_window_valid'][:].sum()),
                          handoff_windows=int(f['dagger_handoff_valid'][:].sum()),
                          student_executed_fraction=float(st.mean()),
                          bytes=Path(path).stat().st_size,
                          estimated_velocity_valid_fraction=float(f['base_lin_vel_valid'][:].mean()),
                          depth_valid_fraction=float(f['depth_valid'][:].mean()),
                          positive_contact_fraction=float(f['foot_contact'][:].mean()),
                          split=str(f.attrs['split']), terrain_seed=int(f.attrs['terrain_seed']),
                          terrain_geometry_sha256=str(f.attrs['terrain_geometry_sha256']),
                          route_goal_reached=bool(f.attrs['route_goal_reached']),
                          actual_torque_saturation_fraction=float(f.attrs['actual_torque_saturation_fraction']),
                          pd_target_max_excess_deg=float(np.rad2deg(target_excess.max())),
                          depth_reason_fraction=f['depth_reason_fraction'][:].mean(0).tolist())
            assert result['positive_contact_fraction'] > 0, 'No measured foot contact labels'
            return result
    recording_io.validate_episode = validate_dagger_episode

    source = recorder.read_text()
    old_cam = (
        "                  pose_randomization={'enable':True,'translation_min':[-.01]*3,'translation_max':[.01]*3,\n"
        "                                      'rotation_min_deg':[-2.]*3,'rotation_max_deg':[2.]*3},\n"
        "                  fov_randomization={'enable':True,'min_fov_deg':96.41,'max_fov_deg':106.41})"
    )
    new_cam = (
        "                  pose_randomization={'enable':True,'translation_min':[-.015]*3,'translation_max':[.015]*3,\n"
        "                                      'rotation_min_deg':[-2.5]*3,'rotation_max_deg':[2.5]*3},\n"
        "                  fov_randomization={'enable':False})\n"
        "    poses=dict(params['poses'])\n"
        "    poses['front_depth']=replace(poses['front_depth'],camera_body_link=BOARD_POSE['body_link'],\n"
        "        camera_offset=BOARD_POSE['xyz_m'],camera_rotation=BOARD_POSE['rpy_deg'])\n"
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
        '    obs=env.reset_all();commands();env._compute_observations();obs=env.obs_buf_dict',
        "    _orig_compute=env._compute_observations\n"
        "    def _locked_compute(*a,**kw):\n"
        "        env.ref_upper_dof_pos.copy_(torch.as_tensor(REFERENCE,device=env.ref_upper_dof_pos.device))\n"
        "        return _orig_compute(*a,**kw)\n"
        "    env._compute_observations=_locked_compute\n"
        "    obs=env.reset_all()\n"
        "    sim.dof_pos[:,15:29]=torch.as_tensor(REFERENCE,device=sim.dof_pos.device)\n"
        "    sim.dof_vel[:,15:29]=0\n"
        "    sim.set_dof_state_tensor_robots()\n"
        "    commands();env._compute_observations();obs=env.obs_buf_dict\n"
        "    _dagger_mode=['teacher']*n\n"
        "    _dagger_rem=[20]*n",
    )
    source = replace_once(
        source,
        "    bank=DepthBank(n,args.seed+9000, rectangular_occlusion=args.terrain!='stepping_stones_columns')",
        "    bank=DepthBank(n,args.seed+9000, rectangular_occlusion=False)",
    )
    source = replace_once(
        source,
        '        bank.add(npcopy(camera.depth_buffer[:,0]),when,npcopy(camera._global_pos[:,0]),',
        '        bank.add(MASK_D435(npcopy(camera.depth_buffer[:,0])),when,npcopy(camera._global_pos[:,0]),',
    )
    source = replace_once(
        source,
        "                  rpl_commit='1ca0250ba3745381cfbfb2b72ebcf55e995076da',holosoma_commit='91647eed1ba82db3b242cd1057035ab76b63c5c0')",
        "                  camera_pose_sha256=BOARD_POSE_SHA, d435_fov_mask=True, ref_locked=True,\n"
        "                  dagger_recovery=True, dagger_cfg_mode=DAGGER_CFG_MODE, dagger_cfg_scale=DAGGER_CFG_SCALE,\n"
        "                  dagger_student_depth_noise=DAGGER_NOISE,\n"
        "                  capture_recipe='head_47p6_d435fov_stairs_dagger_v9',\n"
        "                  rpl_commit='1ca0250ba3745381cfbfb2b72ebcf55e995076da',holosoma_commit='91647eed1ba82db3b242cd1057035ab76b63c5c0')",
    )
    # Hook DAgger execution cleanly after Teacher target & frame dict are built
    old_step_block = """                action=torch.cat(actions,dim=1);raw=npcopy(action);target=defaults+np.clip(raw,-100,100)*scales
                commands5=np.tile([args.vx,0.,0.,0.,0.],(n,1)).astype(np.float32)"""
    new_step_block = """                action=torch.cat(actions,dim=1);raw=npcopy(action);target=defaults+np.clip(raw,-100,100)*scales
                commands5=np.tile([args.vx,0.,0.,0.,0.],(n,1)).astype(np.float32)
                _vel_false=np.zeros(n,dtype=bool)
                _st_raw=DAGGER_STUDENT.step(state114,_vel_false,bank,when,defaults,scales,commands5[:,:3]).numpy()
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
                        if _dagger_mode[_eid]=='student' and (_base_h[_eid]<0.55 or _tilt_deg[_eid]>16.0):
                            _dagger_mode[_eid]='teacher'
                            _dagger_rem[_eid]=75
                        elif _dagger_rem[_eid]<=0:
                            if _dagger_mode[_eid]=='teacher':
                                _dagger_mode[_eid]='student'
                                _dagger_rem[_eid]=int(DAGGER_RNG.integers(45,91))
                            else:
                                _dagger_mode[_eid]='teacher'
                                _dagger_rem[_eid]=75
                        _use_student[_eid]=(_dagger_mode[_eid]=='student')
                        _dagger_rem[_eid]-=1
                _exec_target=np.where(_use_student[:,None],_st_target,target)
                _exec_raw=np.where(_use_student[:,None],_st_raw_clamped,raw)
                _exec_action_tensor=torch.as_tensor(_exec_raw,dtype=action.dtype,device=action.device)"""
    source = replace_once(source, old_step_block, new_step_block)
    source = replace_once(
        source,
        "                    friction_static=np.full(n,args.friction_static,np.float32),friction_dynamic=np.full(n,args.friction_dynamic,np.float32))",
        "                    friction_static=np.full(n,args.friction_static,np.float32),friction_dynamic=np.full(n,args.friction_dynamic,np.float32),\n"
        "                    executed_action=_exec_target.astype(np.float32),student_executed=_use_student.astype(np.uint8))",
    )
    source = replace_once(source, "                obs,reward,_,_=env.step({'actions':action})", "                obs,reward,_,_=env.step({'actions':_exec_action_tensor})")
    source = replace_once(source, "                last_target=target.copy()", "                last_target=_exec_target.copy()")

    # Update qualification & train_window_valid / dagger_handoff_valid logic
    old_qual = """            task=bool(live[eid] and length==steps and goal_reached[eid])
            success=bool(task and maximum[eid]<=math.radians(10))
            unclipped = kp*(a['physics_q_target_applied']-a['physics_q_pre'])-kd*a['physics_dq_pre']
            expected_tau = np.clip(unclipped,-effort_limits,effort_limits)
            assert np.allclose(expected_tau,a['physics_tau_applied'],atol=5e-4), 'Native applied torque mismatch'
            a['physics_tau_saturated'] = (np.abs(unclipped)>effort_limits).astype(np.uint8)
            framevalid=(a['depth_selected_indices']>=0).all(1)&(a['joint_limit_excess_physics']<=math.radians(10))
            a['valid']=framevalid.astype(np.uint8)
            window=framevalid.copy();window[:9]=False;window[max(0,length-20):]=False
            if not success:window[:]=False
            a['train_window_valid']=window.astype(np.uint8)"""
    new_qual = """            task=bool(live[eid] and length==steps and goal_reached[eid])
            unclipped = kp*(a['physics_q_target_applied']-a['physics_q_pre'])-kd*a['physics_dq_pre']
            expected_tau = np.clip(unclipped,-effort_limits,effort_limits)
            assert np.allclose(expected_tau,a['physics_tau_applied'],atol=5e-4), 'Native applied torque mismatch'
            a['physics_tau_saturated'] = (np.abs(unclipped)>effort_limits).astype(np.uint8)
            framevalid=(a['depth_selected_indices']>=0).all(1)&(a['joint_limit_excess_physics']<=math.radians(10))&(a['native_termination']==0)
            a['valid']=framevalid.astype(np.uint8)
            window=np.zeros(length,dtype=bool)
            st_exec=a['student_executed'].astype(bool)
            for _t in range(9,max(9,length-20)):
                if framevalid[_t:_t+20].all() and (not st_exec[_t:_t+20].any()):
                    window[_t]=True
            handoff=np.zeros(length,dtype=bool)
            for _t in range(9,max(9,length-20)):
                if window[_t] and st_exec[max(0,_t-15):_t].any():
                    handoff[_t]=True
            _z_arr=a['root_pos'][:,2]
            _kn_arr=np.maximum(a['joint_pos'][:,3],a['joint_pos'][:,9])
            _has_lift=bool(((_kn_arr>1.25)|((_z_arr-_z_arr[0])>0.05)).any())
            success=bool(int(window.sum())>=60 and int(handoff.sum())>=15 and _has_lift)
            if not success:
                window[:]=False
                handoff[:]=False
            a['train_window_valid']=window.astype(np.uint8)
            a['dagger_handoff_valid']=handoff.astype(np.uint8)"""
    source = replace_once(source, old_qual, new_qual)

    source = patch_clean_depth_metadata(source)

    sys.argv = [
        str(recorder),
        '--repo', str(args.root),
        '--output', str(args.output),
        '--terrain', 'stairs_up',
        '--num-envs', str(len(levels)),
        '--levels', args.levels,
        '--seconds', str(args.seconds),
        '--vx', str(args.vx),
        '--goal-distance', str(args.goal_distance),
        '--seed', str(args.seed),
        '--split', args.split,
        '--friction-static', str(args.static),
        '--friction-dynamic', str(args.dynamic),
        '--min-free-gib', '7',
    ] + (['--push'] if args.push else [])
    exec(
        compile(source, str(recorder), 'exec'),
        dict(
            __name__='__main__',
            __file__=str(recorder),
            BOARD_POSE=CAMERA,
            BOARD_POSE_SHA=hashlib.sha256(CAMERA_JSON.read_bytes()).hexdigest(),
            MASK_D435=mask_d435,
            REFERENCE=ref,
            DAGGER_STUDENT=student,
            DAGGER_RNG=dagger_rng,
            DAGGER_CFG_MODE=args.cfg_mode,
            DAGGER_CFG_SCALE=float(args.cfg_scale),
            DAGGER_NOISE=int(args.student_depth_noise),
        ),
    )


if __name__ == '__main__':
    main()
