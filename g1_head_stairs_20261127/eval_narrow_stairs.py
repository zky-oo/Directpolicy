"""Closed-loop TRUE SINGLE-MESH evaluation on unseen narrow 3-step wooden-like staircases."""
import argparse
import hashlib
import json
from pathlib import Path
import shutil
import sys

import isaacgym  # must precede torch
import numpy as np
import torch
import torch.nn.functional as functional

from reference_control import ReferenceControl
from student_adapter import StudentAdapter

HERE = Path(__file__).resolve().parent
CAMERA = json.loads((HERE / 'camera.json').read_text())
DT = 0.02


def replace_once(source, old, new):
    if source.count(old) != 1:
        raise ValueError(f'Unexpected recorder source near {old.splitlines()[0]}')
    return source.replace(old, new, 1)


def patch_single_mesh_narrow_stairs(seed):
    from holosoma.simulator.shared.terrain import Terrain

    rng = np.random.default_rng(seed + 777111)
    orig_add = Terrain.add_terrain_to_map

    def single_narrow_3step(self, terrain, difficulty: float) -> None:
        terrain.height_field_raw[:] = 0
        hs = float(terrain.horizontal_scale)
        vs = float(terrain.vertical_scale)
        nx, ny = terrain.height_field_raw.shape
        x_m = (np.arange(nx, dtype=np.float32) + 0.5) * hs
        y_m = (np.arange(ny, dtype=np.float32) + 0.5) * hs
        x_spawn = 0.5 * nx * hs
        y_spawn = 0.5 * ny * hs

        n_steps = 3
        step_h = float(rng.uniform(0.15, 0.20))
        step_w = float(rng.uniform(0.30, 0.40))
        stair_w = float(rng.uniform(0.65, 0.95))
        approach = float(rng.uniform(1.00, 1.25))
        top_len = 1.60

        x_start = x_spawn + approach
        x_top_start = x_start + (n_steps - 1) * step_w
        x_top_end = min(nx * hs - 0.10, x_top_start + top_len)
        z_m = np.zeros(nx, dtype=np.float32)
        for k in range(1, n_steps):
            z_m[(x_m >= x_start + (k - 1) * step_w) & (x_m < x_start + k * step_w)] = k * step_h
        z_m[(x_m >= x_top_start) & (x_m <= x_top_end)] = n_steps * step_h

        y_mask = (y_m >= y_spawn - 0.5 * stair_w) & (y_m <= y_spawn + 0.5 * stair_w)
        terrain.height_field_raw[:, y_mask] = np.rint(z_m / vs).astype(np.int16)[:, None]
        terrain.expected_top_z = float(n_steps * step_h)
        terrain.stair_spec = (step_h, step_w, stair_w, approach)

    def track_add(self, terrain, row: int, col: int) -> None:
        if not hasattr(self, '_expected_top_z'):
            self._expected_top_z = np.zeros((self._num_rows, self._num_cols), dtype=np.float32)
            self._stair_specs = {}
        orig_add(self, terrain, row, col)
        self._expected_top_z[row, col] = float(getattr(terrain, 'expected_top_z', 0.0))
        self._stair_specs[(row, col)] = getattr(terrain, 'stair_spec', None)

    Terrain._stairs_up_terrain_func = single_narrow_3step
    Terrain.add_terrain_to_map = track_add

    import recording_sensors
    DepthBank = recording_sensors.DepthBank
    orig_init = DepthBank.__init__

    def eval_init(self, count, s, rectangular_occlusion=True):
        orig_init(self, count, s, rectangular_occlusion=False)
        self._noise_scale = np.full(count, 0.018, dtype=np.float32)
        self._drop_prob = np.full(count, 0.02, dtype=np.float32)

    @staticmethod
    def eval_resize_raw(raw):
        values = torch.as_tensor(raw, dtype=torch.float32)[:, None]
        source_valid = torch.isfinite(values) & (values > .1) & (values < 2.)
        clean = torch.nan_to_num(values, nan=2., posinf=2., neginf=.1).clamp(.1, 2.)
        if raw.shape[-2:] == (54, 96):
            return clean[:, 0].numpy(), source_valid[:, 0].numpy()
        resized = functional.interpolate(clean, size=(54, 96), mode='bicubic', align_corners=False, antialias=True)
        support = functional.interpolate(source_valid.float(), size=(54, 96), mode='area')
        valid = (support >= .5) & (resized > .1) & (resized < 2.)
        return resized[:, 0].clamp(.1, 2.).numpy(), valid[:, 0].numpy()

    def eval_add(self, raw, when, position, quaternion, fov_rad, live):
        resized, geometry_valid = self.resize_raw(raw)
        for eid in np.flatnonzero(live):
            z = resized[eid]
            valid = geometry_valid[eid].copy()
            losses = [int((~valid).sum())]
            noisy = z + self.rng.normal(size=z.shape).astype(np.float32) * self._noise_scale[eid] * np.abs(z)
            noisy_valid = (noisy > .1) & (noisy < 2.)
            losses.append(int((valid & ~noisy_valid).sum()))
            valid &= noisy_valid
            keep = self.rng.random(z.shape) >= self._drop_prob[eid]
            losses.append(int((valid & ~keep).sum()))
            valid &= keep
            losses.append(0)
            losses.append(int(valid.sum()))
            assert sum(losses) == z.size
            filled = np.where(valid, noisy, self.last[eid])
            self.last[eid] = filled
            focal = 48. / np.tan(float(fov_rad[eid]) / 2)
            source_height, source_width = raw.shape[-2:]
            principal_x = (source_width / 2 + .5) * 96 / source_width - .5
            principal_y = (source_height / 2 + .5) * 54 / source_height - .5
            values = dict(
                depth=np.rint(np.clip(filled, .1, 2.) * 1000).astype(np.uint16),
                depth_valid=valid.astype(np.uint8),
                depth_time=float(when),
                depth_available_time=float(when + 1 / 30),
                depth_camera_pos_w=np.asarray(position[eid], np.float32),
                depth_camera_quat_xyzw=np.asarray(quaternion[eid], np.float32),
                depth_intrinsics=np.array([[focal, 0, principal_x], [0, focal, principal_y], [0, 0, 1]], np.float32),
                depth_reason_fraction=np.asarray(losses, np.float32) / z.size,
                depth_geometry_valid_ratio=float(geometry_valid[eid].mean()),
                depth_native_geometry_fraction=np.asarray([0, 0, 0, 1], np.float32),
                ratio=float(valid.mean()),
            )
            for key, value in values.items():
                self.data[eid][key].append(value)

    DepthBank.__init__ = eval_init
    DepthBank.resize_raw = eval_resize_raw
    DepthBank.add = eval_add


class Student(ReferenceControl, StudentAdapter):
    def __init__(self, *args, overlap_weight=0.75, **kwargs):
        self.overlap_weight = overlap_weight
        super().__init__(*args, **kwargs)

    def plan(self, obs, command, anchor_delta, diagnostic):
        sample, buffer = StudentAdapter.plan(self, obs, command, anchor_delta, diagnostic)
        current = sample[:, :4].clone()
        if self.previous_plan_time is not None and abs(self.now - self.previous_plan_time - DT) < 1e-5:
            unchanged = torch.as_tensor((command == self.previous_command).all(axis=-1), device=self.device)
            combined = self.previous_plan[:, 1:].lerp(current[:, :3], 1.0 - self.overlap_weight)
            current[:, :3] = torch.where(unchanged[:, None, None], combined, current[:, :3])
        self.previous_plan = current
        self.previous_command = command.copy()
        self.previous_plan_time = self.now
        return current, buffer


class NarrowEval:
    def __init__(self, cfg, levels):
        self.cfg = cfg
        self.levels = levels
        self.n = len(levels)
        self.adapters = []
        self.first_response = [None] * self.n
        self.low = self.high = self.fk = self.kp = self.kd = self.effort = None
        self.sent = self.raw = self.initial_q = None
        self.pose = np.asarray(json.loads((cfg.root / 'reference_pose.json').read_text())['pose_rad'], np.float32)
        f_sim = 0.5 * 240.0 / np.tan(np.deg2rad(101.41) * 0.5)
        yy, xx = np.mgrid[0:135, 0:240].astype(np.float32)
        dx = 242.5078 + (xx - 120.0) * (245.9981 / f_sim)
        dy = 136.1216 + (yy - 67.5) * (245.9981 / f_sim)
        self.d435_mask = (dx >= 0.0) & (dx < 480.0) & (dy >= 0.0) & (dy < 270.0)
        self.pin = hashlib.sha256((cfg.weights / 'student_final.pt').read_bytes()).hexdigest()
        bundle = None
        for i in range(self.n):
            adapter = Student(
                cfg.normalizer, cfg.weights / 'student_final.pt',
                cfg.weights / 'training_manifest.json', count=1, device='cuda:0',
                seed=cfg.seed + 370 + i, ddim_steps=2, policy_bundle=bundle,
                default_upper_reference=self.pose, overlap_weight=cfg.overlap_weight,
            )
            if adapter.info['checkpoint_sha256'] != self.pin:
                raise RuntimeError('Unexpected checkpoint')
            bundle = (adapter.model, adapter.diffusion, dict(adapter.info))
            self.adapters.append(adapter)

    def configure(self, low, high, fk, kp, kd, effort, defaults0):
        self.low, self.high, self.fk, self.kp, self.kd, self.effort = low, high, fk, kp, kd, effort
        self.initial_q = np.repeat(defaults0[None, :], self.n, axis=0)
        self.sent = self.initial_q.copy()
        self.raw = self.initial_q.copy()

    def filter_depth(self, raw_depth):
        out = raw_depth.copy()
        if self.cfg.blind:
            out[:, :] = 1.50
        out[:, ~self.d435_mask] = 0.0
        return out

    def actions(self, tick, teacher, state, valid, bank, when, defaults, scales, command, live):
        action = teacher.clone()
        for i in np.flatnonzero(live):
            class View:
                data = [bank.data[i]]
                def select(self, _, now):
                    return bank.select(i, now)
            observed = state[i:i + 1].copy()
            observed[:, 61:64] = 0.0
            cmd_i = command[i:i + 1, :3].copy()
            planned = self.adapters[i].step(observed, np.array([False]), View(), when, defaults[i:i + 1], scales, cmd_i)
            raw = defaults[i] + planned.numpy()[0] * scales
            raw[15:29] = np.clip(raw[15:29], self.pose - 0.20, self.pose + 0.20)
            self.raw[i] = raw
            target = np.clip(raw, self.low, self.high)
            measured, dq = observed[0, :29], observed[0, 29:58]
            limited = np.clip(target, self.sent[i] - 0.30, self.sent[i] + 0.30)
            center = measured + self.kd * dq / self.kp
            sent = np.clip(np.clip(limited, center - self.effort / self.kp, center + self.effort / self.kp), self.low, self.high)
            self.sent[i] = sent
            action[i] = torch.as_tensor((sent - defaults[i]) / scales, dtype=action.dtype)
        return action

    def save(self, eid, level, a, depth_data, info, terrain_obj):
        rp = a['post_root_pos']
        dx = float(rp[-1, 0] - a['root_pos'][0, 0])
        dz = float(rp[-1, 2] - a['root_pos'][0, 2])
        dy = float(rp[-1, 1] - a['root_pos'][0, 1])
        exp_top = float(terrain_obj._expected_top_z[level, int(eid // 10)])
        spec = terrain_obj._stair_specs.get((level, int(eid // 10)))
        term = bool(a['native_termination'][-1])
        climbed = (not term) and (dz >= max(0.42, 0.70 * exp_top)) and (abs(dy) <= 0.45)
        row = dict(
            env=eid, level=level, blind=self.cfg.blind, vx=self.cfg.vx, overlap=self.cfg.overlap_weight,
            survived_s=round(len(rp) * DT, 2), terminated=term, climbed=climbed,
            dx_m=round(dx, 3), dz_m=round(dz, 3), dy_m=round(dy, 3), exp_top_z=round(exp_top, 3),
            spec=[round(x, 3) for x in spec] if spec else None,
            max_lknee=round(float(a['joint_pos'][:, 3].max()), 3),
            max_rknee=round(float(a['joint_pos'][:, 9].max()), 3),
        )
        print('NARROW_RESULT ' + json.dumps(row), flush=True)
        return dict(success=climbed, frames=len(rp), bytes=0, depth_frames=0)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('root', type=Path)
    p.add_argument('normalizer', type=Path)
    p.add_argument('weights', type=Path)
    p.add_argument('output', type=Path)
    p.add_argument('--levels', default='1,2,3,4')
    p.add_argument('--seconds', type=float, default=9.0)
    p.add_argument('--vx', type=float, default=0.40)
    p.add_argument('--overlap-weight', type=float, default=0.75)
    p.add_argument('--seed', type=int, default=1110)
    p.add_argument('--blind', action='store_true')
    cfg = p.parse_args()
    if cfg.output.exists():
        shutil.rmtree(cfg.output)
    levels = [int(x) for x in cfg.levels.split(',')]

    recorder = cfg.root / 'reference/teacher_recording_v2/record_episodes.py'
    sys.path.insert(0, str(recorder.parent))
    patch_single_mesh_narrow_stairs(cfg.seed)
    evaluator = NarrowEval(cfg, levels)
    source = recorder.read_text()
    old_cam = (
        "                  pose_randomization={'enable':True,'translation_min':[-.01]*3,'translation_max':[.01]*3,\n"
        "                                      'rotation_min_deg':[-2.]*3,'rotation_max_deg':[2.]*3},\n"
        "                  fov_randomization={'enable':True,'min_fov_deg':96.41,'max_fov_deg':106.41})"
    )
    new_cam = (
        "                  pose_randomization={'enable':False},\n"
        "                  fov_randomization={'enable':False})\n"
        "    poses=dict(params['poses'])\n"
        "    poses['front_depth']=replace(poses['front_depth'],camera_body_link=BOARD_CAMERA['body_link'],\n"
        "        camera_offset=BOARD_CAMERA['xyz_m'],camera_rotation=BOARD_CAMERA['rpy_deg'])\n"
        "    params['poses']=poses"
    )
    source = replace_once(source, old_cam, new_cam)
    source = replace_once(
        source,
        '    term,=env.action_manager._term_instances.values()',
        "    term,=env.action_manager._term_instances.values()\n"
        "    term.p_gains[[4,10]] = 45.",
    )
    source = replace_once(
        source,
        '    effort_limits = npcopy(env.torque_limits)',
        '    effort_limits = npcopy(env.torque_limits)\n'
        '    NARROW_EVAL.configure(limits[:, 0] + .025, limits[:, 1] - .025, fk, kp, kd, effort_limits, defaults[0])',
    )
    source = replace_once(
        source,
        '    obs=env.reset_all();commands();env._compute_observations();obs=env.obs_buf_dict',
        '    obs=env.reset_all()\n'
        '    sim.dof_pos[:, 15:29] = torch.as_tensor(NARROW_EVAL.pose)\n'
        '    sim.dof_vel[:, 15:29] = 0\n'
        '    sim.set_dof_state_tensor_robots()\n'
        '    commands();env._compute_observations();obs=env.obs_buf_dict',
    )
    source = replace_once(
        source,
        "    bank=DepthBank(n,args.seed+9000, rectangular_occlusion=args.terrain!='stepping_stones_columns')",
        '    bank=DepthBank(n,args.seed+9000, rectangular_occlusion=False)',
    )
    source = replace_once(
        source,
        '        bank.add(npcopy(camera.depth_buffer[:,0]),when,npcopy(camera._global_pos[:,0]),',
        '        bank.add(NARROW_EVAL.filter_depth(npcopy(camera.depth_buffer[:,0])),when,npcopy(camera._global_pos[:,0]),',
    )
    source = replace_once(
        source,
        '                action=torch.cat(actions,dim=1);raw=npcopy(action);target=defaults+np.clip(raw,-100,100)*scales',
        '                action=NARROW_EVAL.actions(step,torch.cat(actions,dim=1),state114,velocity_valid,bank,when,defaults,scales,np.broadcast_to(np.array([EVAL_VX,0.,0.],np.float32),(n,3)).copy(),was_live)\n'
        '                raw=npcopy(action);target=defaults+np.clip(raw,-100,100)*scales',
    )
    source = replace_once(
        source,
        '            receipts.append(save_episode(path,a,bank.data[eid],info))',
        '            receipts.append(NARROW_EVAL.save(eid,levels[eid],a,bank.data[eid],info,terrain.terrain))',
    )
    sys.argv = [
        str(recorder), '--repo', str(cfg.root), '--output', str(cfg.output),
        '--terrain', 'stairs_up', '--num-envs', str(len(levels)), '--levels', cfg.levels,
        '--seconds', str(cfg.seconds), '--vx', '0.5', '--seed', str(cfg.seed), '--split', 'test', '--min-free-gib', '5',
    ]
    exec(
        compile(source, str(recorder), 'exec'),
        dict(__name__='__main__', __file__=str(recorder), NARROW_EVAL=evaluator, BOARD_CAMERA=CAMERA, EVAL_VX=cfg.vx),
    )


if __name__ == '__main__':
    main()
