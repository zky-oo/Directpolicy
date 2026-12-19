"""Native recorder hooks for student-only rollouts and compact metrics."""
import importlib.util
import hashlib
import math
from pathlib import Path
import sys

import numpy as np
import torch

from student_adapter import StudentAdapter
from runtime_contract import write_json
from b0_6_push_consistency import assert_push_flags, assert_push_schedule
from b0_6_summary_metrics import forward_geometry
from b4_contacts import contact_centroids, contact_kinematics, tread_profiles


class EvaluationBridge:
    def __init__(self, normalizer, checkpoint, manifest, rows, output, options,
                 terrain=None, terrain_config=None, approach_auditor=None, expected_pushes=None,
                 expected_push_schedule=None, require_push_flags=False, frames_dump_dir=None,
                 dump_contacts=False, trace_replay=False, forbidden_geometry=None):
        self.rows = rows
        self.output = Path(output)
        self.terrain, self.terrain_config = terrain, terrain_config
        self.auditor, self.expected_pushes = None, expected_pushes or {}
        self.expected_push_schedule = expected_push_schedule
        self.require_push_flags = require_push_flags
        self.frames_dump_dir = None if frames_dump_dir is None else Path(frames_dump_dir)
        self.dump_contacts = bool(dump_contacts)
        self.contact_centroids = contact_centroids
        self.forbidden_geometry = None if forbidden_geometry is None else set(forbidden_geometry)
        self.trace = [[] for _ in rows] if trace_replay else None
        if approach_auditor is not None:
            spec = importlib.util.spec_from_file_location('student_approach_metrics', approach_auditor)
            self.auditor = importlib.util.module_from_spec(spec)
            sys.modules[spec.name] = self.auditor
            spec.loader.exec_module(self.auditor)
        self.adapters = []
        bundle = None
        for eid in range(len(rows)):
            adapter = StudentAdapter(normalizer, checkpoint, manifest, count=1,
                                     seed=options['seed']+eid, policy_bundle=bundle,
                                     guidance_mode=options.get('guidance_mode', 'standard'),
                                     **{key: options[key] for key in ('device', 'guidance_scale', 'ddim_steps', 'rolling', 'allow_legacy')})
            if bundle is None:
                bundle = adapter.model, adapter.diffusion, dict(adapter.info)
            self.adapters.append(adapter)

    def step(self, state, valid, bank, now, defaults, scales, command, live):
        actions = []
        for eid, adapter in enumerate(self.adapters):
            if not live[eid]:
                actions.append(torch.zeros(1, 29))
                continue
            class BankView:
                data = [bank.data[eid]]
                def select(self, index, when):
                    return bank.select(eid, when)
            trace = hashlib.sha256() if self.trace is not None else None
            if trace is not None:
                for value in (now, state[eid], valid[eid], command[eid]):
                    trace.update(np.asarray(value).tobytes())
                def observe(values):
                    for value in values.values():
                        trace.update(np.asarray(value).tobytes())
                adapter.observation_observer = observe
            action = adapter.step(state[eid:eid+1], valid[eid:eid+1], BankView(), now,
                                  defaults[eid:eid+1], scales, command[eid:eid+1])
            if trace is not None:
                self.trace[eid].append((trace.hexdigest(), hashlib.sha256(action.numpy().tobytes()).hexdigest()))
                adapter.observation_observer = None
            actions.append(action)
        return torch.cat(actions)

    def save_episode(self, path, arrays, depth, info):
        eid = int(Path(path).stem.rsplit('_', 1)[1])
        frozen = self.rows[eid]
        forbidden_geometry = getattr(self, 'forbidden_geometry', None)
        for key, actual in [('terrain_seed', info['terrain_seed']), ('terrain_level', info['terrain_level']),
                            ('terrain_geometry_sha256', info['terrain_geometry_sha256']),
                            ('friction_static', info['friction_static']), ('friction_dynamic', info['friction_dynamic'])]:
            if key == 'terrain_geometry_sha256' and forbidden_geometry is not None:
                if actual in forbidden_geometry:
                    raise ValueError('Development geometry overlaps a frozen scene')
            elif frozen[key] != actual:
                raise ValueError('Recreated scene differs from frozen manifest: '+key)
        scheduled = [{'step': p['step'], 'delta_v': p['delta_v']} for p in info['push_events']]
        if frozen['episode_id'] in self.expected_pushes and scheduled != self.expected_pushes[frozen['episode_id']]:
            raise ValueError('Push schedule differs from frozen scene')
        if frozen['terrain'] == 'stepping_stones_columns' and scheduled:
            raise ValueError('Stepping stones must have zero pushes')
        expected_push_schedule = getattr(self, 'expected_push_schedule', None)
        if expected_push_schedule is not None and frozen['episode_id'] in expected_push_schedule:
            # 按 episode 门控: 教师配对表未收录的 episode 不做断言, 也不致命
            # (配置侧由 build_teacher_push_map.py 的一次性键集合校验 + 逐 case 全覆盖校验兜底)。
            expected = expected_push_schedule[frozen['episode_id']]
            assert_push_schedule(frozen['episode_id'], scheduled, expected)
            if self.require_push_flags:
                assert_push_flags(frozen['episode_id'], info['push_events'])
        adapter = self.adapters[eid]
        diag = adapter.diagnostics()
        dt = float(info['control_dt'])
        yaw = self._heading(arrays['root_rot'])
        after_yaw = self._heading(arrays['post_root_rot'])
        yaw_delta = (after_yaw-yaw+np.pi) % (2*np.pi)-np.pi
        mid = yaw+.5*yaw_delta
        dx, dy = ((arrays['post_root_pos'][:, :2]-arrays['root_pos'][:, :2])/dt).T
        velocity = np.column_stack((np.cos(mid)*dx+np.sin(mid)*dy, -np.sin(mid)*dx+np.cos(mid)*dy, yaw_delta/dt))
        command = arrays['command'][:, :3]
        rmse = np.sqrt(np.mean((velocity-command)**2, axis=0)).tolist()
        jerk = np.diff(arrays['action'], n=3, axis=0)/dt**3
        row = dict(episode_id=frozen['episode_id'], split=frozen['split'], terrain=frozen['terrain'],
                   terrain_level=frozen['terrain_level'], friction_static=frozen['friction_static'],
                   friction_dynamic=frozen['friction_dynamic'], frames=int(info['length']), status='completed',
                   success=int(info['success']), survived_20s=info['length']==1000 and info['termination_reason']=='recording_horizon',
                   actual_joint_limit_excess_deg=math.degrees(info['joint_limit_excess_rad']),
                   reached_goal=bool(info['route_goal_reached']), termination_reason=info['termination_reason'],
                   tracking_rmse=rmse, pd_target_jerk_rms_rad_s3=float(np.sqrt(np.mean(jerk**2))) if len(jerk) else None,
                   torque_saturation_fraction=info['actual_torque_saturation_fraction'],
                   flat_command_tracking=info.get('flat_command_tracking', []),
                   push_events=info['push_events'], checkpoint_format=diag['format'],
                   checkpoint_sha256=diag['checkpoint_sha256'], teacher_action_steps=0,
                   history_initialization='sensor_hold', controller=diag)
        forward_speed, forward_distance, lateral_offset = forward_geometry(
            arrays['root_pos'], arrays['root_rot'], dt)
        row['forward_speed_last_1s_mps'] = forward_speed
        row['total_forward_distance_m'] = forward_distance
        row['lateral_offset_max_abs_m'] = lateral_offset
        # 同定义量: 世界 x 位移, 与教师 dist（post root x - x0）同口径, 可记比值。
        row['distance_m'] = float(info.get('distance_m', arrays['post_root_pos'][-1, 0] - arrays['root_pos'][0, 0]))
        row['terrain_seed'] = int(info['terrain_seed'])
        row['terrain_geometry_sha256'] = info['terrain_geometry_sha256']
        row['joint_limit_pass'] = bool(row['actual_joint_limit_excess_deg'] <= 10.)
        row['goal_distance_m'] = float(info.get('goal_distance_m', 0.))
        if getattr(self, 'trace', None) is not None:
            np.savez_compressed(Path(path).with_suffix('.replay.npz'), trace=np.asarray(self.trace[eid], dtype='S64'))
        # vx_rmse: 与教师同估计量（体前向速度对命令 vx 的均方根）, 供 ④ 判据的比例项。
        v_truth = np.asarray(arrays.get('base_lin_vel_truth_analysis', velocity), dtype=float)[:, 0]
        vx_command = float(command[0, 0])
        row['vx_rmse'] = float(np.sqrt(np.mean((v_truth-vx_command)**2))) if len(v_truth) else None
        row['vx_rmse_native'] = float(info['vx_rmse']) if 'vx_rmse' in info else None
        row['vx_command_mps'] = vx_command
        if getattr(self, 'frames_dump_dir', None) is not None:
            self.frames_dump_dir.mkdir(parents=True, exist_ok=True)
            frames = dict(
                root_pos=np.asarray(arrays['root_pos']),
                post_root_pos=np.asarray(arrays['post_root_pos']),
                root_rot=np.asarray(arrays['root_rot']),
                q_target=np.asarray(arrays['q_target']) if 'q_target' in arrays else np.zeros(0),
                action=np.asarray(arrays['action']),
                command=np.asarray(arrays['command']),
                post_base_height=np.asarray(arrays['post_base_height'], dtype=float),
                base_lin_vel_truth_analysis=np.asarray(
                    arrays['base_lin_vel_truth_analysis'], dtype=float))
            if self.dump_contacts:
                frames.update(self.foot_contact_arrays(arrays, info, self.terrain, dt))
            np.savez_compressed(self.frames_dump_dir/(frozen['episode_id']+'.frames.npz'), **frames)
        row['rmse_by_command'] = []
        for target in np.unique(command, axis=0):
            selected = (command == target).all(axis=1)
            row['rmse_by_command'].append({'command': target.tolist(), 'frames': int(selected.sum()),
                                           'rmse': np.sqrt(np.mean((velocity[selected]-target)**2, axis=0)).tolist()})
        if self.auditor is not None:
            class ArrayEpisode(dict):
                attrs = info
            view = ArrayEpisode(arrays)
            view.update({key: np.asarray(value) for key, value in depth.items()})
            mesh = self.auditor.convert_to_wp_mesh(self.terrain.mesh.vertices, self.terrain.mesh.faces, 'cpu')
            transition = self.auditor.measure(view, self.terrain_config, self.terrain, mesh)
            first = transition['entry_step']
            transition['entered'] = first is not None
            transition['root_position_at_entry'] = arrays['root_pos'][first].tolist() if first is not None else None
            row['transition'] = transition
        write_json(Path(path).with_suffix('.metrics.json'), row)
        # Preserve the native recorder's small summary interface without HDF5.
        return dict(path=str(Path(path).with_suffix('.metrics.json')), bytes=0,
                    frames=len(arrays['state']), depth_frames=len(depth['depth']),
                    success=bool(row['success']), episode_id=row['episode_id'],
                    terrain_geometry_sha256=info['terrain_geometry_sha256'])

    @staticmethod
    def foot_contact_arrays(arrays, info, terrain, dt):
        # World-frame ankle_roll foot state from the recorder's measured arrays.
        # foot_pos: ankle_roll link-origin position (m, world).
        # foot_vel: ankle_roll link-origin linear velocity (m/s, world).
        # foot_contact: net contact force magnitude per foot (N, world), i.e.
        #   ||sim.contact_forces[:, foot]|| from IsaacGym's net-contact tensor.
        #   No threshold is baked in; a binary can use a documented cutoff
        #   (the teacher contact4 gate is 10 N normal load).
        names = list(info['body_names'])
        feet = [names.index(side+'_ankle_roll_link') for side in ('left', 'right')]
        missing = [key for key in ('body_pos', 'body_lin_vel', 'foot_net_contact_force')
                   if key not in arrays]
        if missing:
            raise ValueError('Contact dump requires recorder arrays: '+', '.join(missing))
        foot_pos = np.asarray(arrays['body_pos'], dtype=float)[:, feet, :]
        foot_vel = np.asarray(arrays['body_lin_vel'], dtype=float)[:, feet, :]
        net_force = np.asarray(arrays['foot_net_contact_force'], dtype=float)
        foot_contact = np.linalg.norm(net_force, axis=-1).astype(np.float32)
        from recording_math import quaternion_matrix
        if terrain is None:
            raise ValueError('Terrain mesh is required for contact diagnostics')
        rotation = quaternion_matrix(np.asarray(arrays['body_rot'])[:, feet])
        contact = contact_kinematics(foot_pos, rotation, arrays['contact_center_native'], arrays['contact_load_native'], dt)
        offsets, heights, margin, confirmed = tread_profiles(terrain, contact['contact_point_world'])
        displacement = contact['contact_point_displacement_world']
        planar = confirmed & (np.abs(displacement[..., 2]) <= .01)
        tangential = np.where(planar, np.linalg.norm(displacement[..., :2], axis=-1), np.nan)
        return dict(foot_pos=foot_pos, foot_vel=foot_vel, foot_contact=foot_contact,
                    control_dt=dt, **contact, terrain_ray_x_offsets=offsets, terrain_ray_height_world=heights,
                    forward_tread_edge_margin_x=margin, tread_surface_confirmed=confirmed,
                    horizontal_contact_displacement_on_tread=tangential, projected_gravity=arrays['projected_gravity'])

    @staticmethod
    def _heading(quaternion):
        x, y, z, w = quaternion.T
        return np.arctan2(2*(w*z+x*y), 1-2*(y*y+z*z))
