"""Collect On-Policy Windowed Teacher-Recovery DAgger trajectories on stairs_up under substep delay."""
import argparse
import json
from pathlib import Path
import inspect

import sys

import isaacgym  # must precede torch
import numpy as np
import torch

from checkpoint_io import file_sha256
from waist_camera import CAMERA, CAMERA_POSE_SHA, mask_d455, patch_d455_depth_bank
from collect_waist_flat_clean import patch_clean_depth_metadata
from substep_delay import install_substep_delay
from eval_waist_hm import OnlineHeightmaps, paper, waist
from eval_foothold_suite import FootholdMetrics, STAND_TICKS, height, uphill_config
from heightmap_cmdcfg import TwoPassHeightmapCmdCFG, load_heightmap_cmdcfg_policy
from step4_support import space

HERE = Path(__file__).resolve().parent
ROOT = Path('/var/tmp/g1_reference_continuity_20261121')
NORM = Path('/var/tmp/g1_hardware_dp_20261123/normalizer.json')
DEFAULT_CKPT = HERE / 'waist_hm_v1b_weights/student_final.pt'
DEFAULT_MANIFEST = DEFAULT_CKPT.parent / 'training_manifest.json'
EXPECTED_SHA = '156eb50b1cd9521b37671bc4c639cebb38184af364bff7fff30fc963ef404671'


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
    p.add_argument('--cfg-scale', type=float, default=1.2)
    p.add_argument('--num-envs', type=int, default=4)
    p.add_argument('--checkpoint', type=Path, default=DEFAULT_CKPT)
    p.add_argument('--manifest', type=Path, default=DEFAULT_MANIFEST)
    p.add_argument('--push', action='store_true')
    args = p.parse_args()

    torch.set_num_threads(2)
    seed = args.seed
    if seed in range(86001, 86005):
        group, batch = 'hm_dagger_far', seed - 86001
    elif seed in range(86101, 86105):
        group, batch = 'hm_dagger_std', seed - 86101
    elif seed in range(86201, 86203):
        group, batch = 'hm_dagger_flat', seed - 86201
    else:
        p.error('Unexpected Step 4A training seed')
    flat, far = group == 'hm_dagger_flat', group == 'hm_dagger_far'
    profiles = paper.PROFILE_BATCHES[batch] if flat else ()
    args.num_envs = 3 if flat else 4
    levels = [0] * 3 if flat else [4, 5, 6, 7]
    args.levels = ','.join(map(str, levels))
    args.seconds = 10. if flat else 14. if far else 13.
    args.vx = .50 if far else .45
    args.delay_substeps = 4 if flat else (4, 5, 3, 4)[batch]
    args.goal_distance = 8. if far else 2.5
    if args.split != 'train' or args.cfg_mode != 'cfg_step2' or args.cfg_scale != 1.2 or args.push:
        p.error('Step 4A requires train, cfg_step2_s1.2, and no pushes')
    stagger = [(45 + 5 * (eid % 2)) if (flat or far) and (eid + batch) % 2 == 0
               else None for eid in range(args.num_envs)]
    if flat:
        recording = json.loads((waist.HERE / 'forward_stand_command.json').read_text())
        stand = np.asarray(recording['stand_q'], np.float32)
        envelope = np.maximum(np.asarray(recording['cmd'], np.float32)[:, 0], 0.)
        envelope /= envelope.max()
        onset = round(recording['on_seconds'] / .02)
        schedule = np.zeros((500, 3, 5), np.float32)
        schedule[onset:onset + len(envelope), :, :3] = (
            envelope[:, None, None] * np.asarray([paper.PROFILES[name] for name in profiles])[None])
        schedule[:, :, 3] = np.all(schedule[:, :, :3] == 0., axis=2)
    else:
        stand = None
        schedule = np.zeros((round(args.seconds / .02), 4, 5), np.float32)
        onset = STAND_TICKS if far else 0
        schedule[:onset, :, 3] = 1.
        schedule[onset:, :, 0] = args.vx
    if args.output.resolve().parent != HERE or args.output.name != '{}_{}'.format(group, seed):
        p.error('Output must be an isolated waist DAgger batch directory')
    if args.root.resolve() != ROOT or file_sha256(args.checkpoint) != EXPECTED_SHA:
        p.error('Unexpected reference root or waist v1 EMA hash')
    space(192 * 2**20)
    install_substep_delay(args.delay_substeps, audit_recording=True)

    import cmdcfg_student_adapter
    import policy as pol
    cmdcfg_student_adapter.load_cmdcfg_policy = load_heightmap_cmdcfg_policy
    cmdcfg_student_adapter.TwoPassCmdCFG = TwoPassHeightmapCmdCFG
    online = OnlineHeightmaps(args.num_envs)

    ref = np.asarray(json.loads((args.root / 'reference_pose.json').read_text())['pose_rad'], dtype=np.float32)

    class BatchedDAggerStudent(cmdcfg_student_adapter.CommandCFGStudent):
        def __init__(self, count, rng_seed):
            self._latent_noise = None
            super().__init__(
                NORM, args.checkpoint, args.manifest,
                count=count, device='cuda:0', seed=rng_seed + 999,
                cfg_mode=args.cfg_mode, cfg_scale=float(args.cfg_scale),
                default_upper_reference=ref,
            )
            self.sampler = TwoPassHeightmapCmdCFG(self.model, self.diffusion, args.cfg_mode, float(args.cfg_scale)).to(self.device).eval()

        def plan(self, obs, command, anchor_delta, diagnostic):
            fresh = pol.HORIZON if self._latent_noise is None else 1
            tail = tuple(torch.randn((self.count, fresh, dim), device=self.device, generator=self.generator)
                         for dim in (pol.ACTION_DIM, pol.CONTINUOUS_DIM))
            self._latent_noise = tail if self._latent_noise is None else tuple(
                torch.cat((prior[:, 1:], new), dim=1) for prior, new in zip(self._latent_noise, tail))
            obs = {key: obs[key] for key in
                   ('state', 'base_velocity_valid', 'command', 'upper_reference')}
            obs['heightmap'] = torch.as_tensor(np.stack(online.maps), device=self.device)
            action, state = self.sampler.denoise(obs, *self._latent_noise)
            if not torch.isfinite(action).all() or not torch.isfinite(state).all():
                raise RuntimeError('Nonfinite DAgger student trajectory')
            diagnostic['raw_prediction_costs'] = []
            return action, None

    student = BatchedDAggerStudent(len(levels), args.seed)
    dagger_rng = np.random.default_rng(args.seed + 31337)
    metrics = None
    if far:
        scan = inspect.getsource(FootholdMetrics)
        scan = replace_once(scan, 'riser - 2.2', 'riser - self.target')
        scan = replace_once(scan, '2.0 <= riser - spawn_x <= 2.4',
                            'abs(riser - spawn_x - self.target) < 0.001')
        scope = dict(np=np, height=height)
        exec(compile(scan, 'eval_foothold_suite.py', 'exec'), scope)
        metrics = scope['FootholdMetrics']()
        metrics.target = (1.80, 2.00, 2.25, 2.50)[batch]
    if flat:
        stand[15:] = ref

    recorder = args.root / 'reference/teacher_recording_v2/record_episodes.py'
    sys.path.insert(0, str(recorder.parent))
    patch_d455_depth_bank()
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
            invalid = f['depth_valid'][:] == 0
            assert np.all(f['depth'][:][invalid] == 2000)
            assert np.all(f['dagger_handoff_valid'][:] <= f['train_window_valid'][:])
            assert f.attrs['camera_pose_sha256'] == CAMERA_POSE_SHA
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
    source = replace_once(source, '    cfg=core.add_clean_camera(core.configure(ckpt,args))',
        '    cfg=CONFIGURE(core.add_clean_camera(core.configure(ckpt,args)), replace)')
    source = replace_once(source, """    def commands():
        env.command_manager.commands.zero_();env.command_manager.commands[:,0]=args.vx
        env.command_manager.commands[:,4]=1.  # native moving flag""",
        """    def commands(step=0):
        env.command_manager.commands.zero_()
        env.command_manager.commands[:, :3]=torch.as_tensor(COMMANDS[step, :, :3])
        env.command_manager.commands[:, 4]=torch.as_tensor(1.-COMMANDS[step, :, 3])""")
    source = replace_once(source, "                commands();root=", "                commands(step);root=")
    if flat:
        source = replace_once(source, '    terrain.refresh_env_origins()',
                              '    # Flat setup keeps native plane origins.')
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
        '    obs=env.reset_all();commands();env._compute_observations();obs=env.obs_buf_dict',
        "    _orig_compute=env._compute_observations\n"
        "    def _locked_compute(*a,**kw):\n"
        "        env.ref_upper_dof_pos.copy_(torch.as_tensor(REFERENCE,device=env.ref_upper_dof_pos.device))\n"
        "        commands(min(tick[0]+1,steps-1) if active[0] else 0)\n"
        "        return _orig_compute(*a,**kw)\n"
        "    env._compute_observations=_locked_compute\n"
        "    obs=env.reset_all()\n"
        "    if METRICS is not None:\n"
        "        METRICS.spawn(terrain,sim)\n"
        "    if METRICS is not None or FLAT:\n"
        "        sim.robot_root_states[:,3:7]=torch.tensor([0.,0.,0.,1.])\n"
        "        sim.robot_root_states[:,7:13]=0.\n"
        "        sim.set_actor_root_state_tensor_robots()\n"
        "    if FLAT:\n"
        "        sim.dof_pos[:]=torch.as_tensor(STAND)\n"
        "        sim.dof_vel[:]=0.\n"
        "    sim.dof_pos[:,15:29]=torch.as_tensor(REFERENCE,device=sim.dof_pos.device)\n"
        "    sim.dof_vel[:,15:29]=0\n"
        "    sim.set_dof_state_tensor_robots()\n"
        "    commands();env._compute_observations();obs=env.obs_buf_dict\n"
        "    _dagger_mode=['teacher']*n\n"
        "    _dagger_rem=[20]*n\n"
        "    _stagger_pending=[start is not None for start in STAGGER]",
    )
    source = replace_once(
        source,
        "    bank=DepthBank(n,args.seed+9000, rectangular_occlusion=args.terrain!='stepping_stones_columns')",
        "    bank=DepthBank(n,args.seed+9000, rectangular_occlusion=False)\n"
        "    student_bank=DepthBank(n,args.seed+19000, augment=False)\n"
        "    baseline_m=np.random.default_rng(args.seed+455).uniform(.085,.110,n)\n"
        "    student_noise_rng=np.random.default_rng(args.seed+17001)",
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
        "                  camera_pose_sha256=CAMERA_POSE_SHA, d455_fov_mask=True, ref_locked=True,\n"
        "                  dagger_recovery=True, dagger_cfg_mode=DAGGER_CFG_MODE, dagger_cfg_scale=DAGGER_CFG_SCALE,\n"
        "                  dagger_student_baseline_m=.095, dagger_student_depth_noise_std_m=[.003,.005], dagger_student_checkpoint_sha256=STUDENT_SHA,\n"
        "                  capture_recipe='waist_d455_clean_stairs_dagger_r1',\n"
        "                  rpl_commit='1ca0250ba3745381cfbfb2b72ebcf55e995076da',holosoma_commit='91647eed1ba82db3b242cd1057035ab76b63c5c0')",
    )
    # Hook DAgger execution cleanly after Teacher target & frame dict are built
    old_step_block = """                action=torch.cat(actions,dim=1);raw=npcopy(action);target=defaults+np.clip(raw,-100,100)*scales
                commands5=np.tile([args.vx,0.,0.,0.,0.],(n,1)).astype(np.float32)"""
    new_step_block = """                action=torch.cat(actions,dim=1);raw=npcopy(action);target=defaults+np.clip(raw,-100,100)*scales
                commands5=np.tile([args.vx,0.,0.,0.,0.],(n,1)).astype(np.float32)
                if step % 50 == 0:
                    DISK_GUARD()
                for _eid in np.flatnonzero(was_live):
                    _stamp=int(student_bank.select(_eid,when)[0][-1])
                    ONLINE.update(_eid,student_bank.data[_eid],_stamp,root[_eid,3:7],
                                  q[_eid],footpos[_eid],footvel[_eid])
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
                        if _dagger_mode[_eid]=='student' and (_base_h[_eid]<0.55 or _tilt_deg[_eid]>16.0):
                            _dagger_mode[_eid]='teacher'
                            _dagger_rem[_eid]=75
                            _stagger_pending[_eid]=False
                        elif _dagger_rem[_eid]<=0:
                            if _dagger_mode[_eid]=='teacher':
                                _dagger_mode[_eid]='student'
                                _dagger_rem[_eid]=(max(1, STAGGER[_eid]-step) if _stagger_pending[_eid]
                                                   else int(DAGGER_RNG.integers(45,91)))
                            else:
                                _dagger_mode[_eid]='teacher'
                                _dagger_rem[_eid]=75
                                _stagger_pending[_eid]=False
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
    new_qual = """            DISK_GUARD()
            task=bool(live[eid] and length==steps and goal_reached[eid])
            unclipped = kp*(a['physics_q_target_applied']-a['physics_q_pre'])-kd*a['physics_dq_pre']
            expected_tau = np.clip(unclipped,-effort_limits,effort_limits)
            assert np.allclose(expected_tau,a['physics_tau_applied'],atol=5e-4), 'Native applied torque mismatch'
            a['physics_tau_saturated'] = (np.abs(unclipped)>effort_limits).astype(np.uint8)
            framevalid=(a['depth_selected_indices']>=0).all(1)&(a['joint_limit_excess_physics']<=math.radians(10))&(a['native_termination']==0)
            a['valid']=framevalid.astype(np.uint8)
            window=np.zeros(length,dtype=bool)
            st_exec=a['student_executed'].astype(bool)
            for _t in range(9,max(9,length-20)):
                if framevalid[_t:_t+21].all() and (not st_exec[_t:_t+20].any()):
                    window[_t]=True
            handoff=np.zeros(length,dtype=bool)
            for _t in range(9,max(9,length-20)):
                if window[_t] and st_exec[max(0,_t-15):_t].any():
                    handoff[_t]=True
            _z_arr=a['root_pos'][:,2]
            _kn_arr=np.maximum(a['joint_pos'][:,3],a['joint_pos'][:,9])
            _has_lift=bool(((_kn_arr>1.25)|((_z_arr-_z_arr[0])>0.05)).any())
            success=bool(int(window.sum())>=60 and int(handoff.sum())>=15 and (FLAT or _has_lift))
            if not success:
                window[:]=False
                handoff[:]=False
            a['train_window_valid']=window.astype(np.uint8)
            a['dagger_handoff_valid']=handoff.astype(np.uint8)"""
    source = replace_once(source, old_qual, new_qual)

    source = patch_clean_depth_metadata(source)
    if flat:
        source = replace_once(source, 'terrain_type=args.terrain,', "terrain_type='flat',")
    source = replace_once(source, 'info=dict(metadata,episode_id',
                          'info=dict(metadata,**EXTRA_METADATA(eid),stereo_baseline_m=float(baseline_m[eid]),episode_id')
    source = replace_once(
        source,
        "ckpt_path=next((args.repo/'rpl_training/data/models'/args.terrain).glob('*/model_74998.pt'))",
        "ckpt_path=args.repo/'rpl_training/data/models/stairs_up/20261016_222329/model_74998.pt'",
    )

    def configure(cfg, replace):
        if far:
            return uphill_config(cfg, replace)
        if flat:
            from holosoma.config_types.terrain import MeshType
            plane = replace(cfg.terrain.terrain_term, mesh_type=MeshType.PLANE, curriculum=False,
                            terrain_config={}, max_init_terrain_level=0)
            return replace(cfg, terrain=replace(cfg.terrain, terrain_term=plane))
        return cfg

    def extra_metadata(eid):
        row = dict(source_group=group, height_zero='lower_heading_frame_sole',
                   stagger_takeover_tick=stagger[eid] if stagger[eid] is not None else -1)
        if far:
            row.update(metrics.geometry[eid])
        if flat:
            row['profile'] = profiles[eid]
        return row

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
        '--min-free-gib', '6.5',
    ] + (['--push'] if args.push else [])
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
            DAGGER_CFG_MODE=args.cfg_mode,
            DAGGER_CFG_SCALE=float(args.cfg_scale),
            STUDENT_SHA=EXPECTED_SHA,
            ONLINE=online, STAGGER=stagger, COMMANDS=schedule, FLAT=flat, STAND=stand,
            METRICS=metrics, DISK_GUARD=space, CONFIGURE=configure,
            EXTRA_METADATA=extra_metadata,
        ),
    )


if __name__ == '__main__':
    main()
