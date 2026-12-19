"""Collect arm-reference-locked dual-mesh narrow finite-step stairs under head camera + D435i mask."""
import argparse
import hashlib
import json
from pathlib import Path
import sys

import isaacgym  # must precede torch
import numpy as np
import torch
import torch.nn.functional as functional
import trimesh

HERE = Path(__file__).resolve().parent
CAMERA_JSON = HERE / 'camera.json'
CAMERA = json.loads(CAMERA_JSON.read_text())

FOCAL_101 = 0.5 * 240.0 / np.tan(np.deg2rad(101.41) * 0.5)
_yy, _xx = np.mgrid[0:135, 0:240].astype(np.float32)
_dx = 242.5078 + (_xx - 120.0) * (245.9981 / FOCAL_101)
_dy = 136.1216 + (_yy - 67.5) * (245.9981 / FOCAL_101)
D435_IN_BOUNDS = (_dx >= 0.0) & (_dx < 480.0) & (_dy >= 0.0) & (_dy < 270.0)


def mask_d435(raw_depth):
    masked = raw_depth.copy()
    masked[:, ~D435_IN_BOUNDS] = 0.0
    return masked


def patch_clean_depth_bank():
    import recording_sensors
    DepthBank = recording_sensors.DepthBank
    orig_init = DepthBank.__init__

    def clean_init(self, count, s, rectangular_occlusion=True):
        orig_init(self, count, s, rectangular_occlusion=False)
        self._noise_scale = self.rng.uniform(0.008, 0.025, size=count).astype(np.float32)
        self._drop_prob = self.rng.uniform(0.01, 0.03, size=count).astype(np.float32)

    @staticmethod
    def clean_resize_raw(raw):
        values = torch.as_tensor(raw, dtype=torch.float32)[:, None]
        source_valid = torch.isfinite(values) & (values > .1) & (values < 2.)
        clean = torch.nan_to_num(values, nan=2., posinf=2., neginf=.1).clamp(.1, 2.)
        if raw.shape[-2:] == (54, 96):
            return clean[:, 0].numpy(), source_valid[:, 0].numpy()
        resized = functional.interpolate(clean, size=(54, 96), mode='bicubic', align_corners=False, antialias=True)
        support = functional.interpolate(source_valid.float(), size=(54, 96), mode='area')
        valid = (support >= .5) & (resized > .1) & (resized < 2.)
        return resized[:, 0].clamp(.1, 2.).numpy(), valid[:, 0].numpy()

    def clean_add(self, raw, when, position, quaternion, fov_rad, live):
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
                depth_native_geometry_fraction=np.asarray([
                    np.mean(raw[eid] <= .1),
                    np.mean((raw[eid] >= 2.) & (raw[eid] < 999.)),
                    np.mean((raw[eid] >= 999.) | ~np.isfinite(raw[eid])),
                    np.mean(np.isfinite(raw[eid]) & (raw[eid] > .1) & (raw[eid] < 2.)),
                ], np.float32),
                ratio=float(valid.mean()),
            )
            for key, value in values.items():
                self.data[eid][key].append(value)

    DepthBank.__init__ = clean_init
    DepthBank.resize_raw = clean_resize_raw
    DepthBank.add = clean_add


def patch_terrain(seed):
    from holosoma.simulator.shared.terrain import Terrain
    from holosoma.utils import terrain_utils

    terrain_rng = np.random.default_rng(seed + 424242)
    orig_init_config = Terrain._initialize_terrain_config
    orig_add_to_map = Terrain.add_terrain_to_map

    def narrow_stairs_up_terrain_func(self, terrain, difficulty: float) -> None:
        terrain.height_field_raw[:] = 0
        hs = float(terrain.horizontal_scale)
        vs = float(terrain.vertical_scale)
        nx, ny = terrain.height_field_raw.shape
        x_m = (np.arange(nx, dtype=np.float32) + 0.5) * hs
        y_m = (np.arange(ny, dtype=np.float32) + 0.5) * hs

        x_spawn = 0.5 * nx * hs
        y_spawn = 0.5 * ny * hs

        n_steps = int(terrain_rng.choice([2, 3, 3, 3, 4]))
        step_h = float(terrain_rng.uniform(0.13, 0.20))
        step_w = float(terrain_rng.uniform(0.28, 0.42))
        if terrain_rng.random() < 0.70:
            stair_w = float(terrain_rng.uniform(0.55, 1.15))
        else:
            stair_w = float(terrain_rng.uniform(1.15, 2.50))
        approach = float(terrain_rng.uniform(0.75, 1.35))
        y_center = y_spawn + float(terrain_rng.uniform(-0.10, 0.10))
        if terrain_rng.random() < 0.50:
            top_len_vis = float(terrain_rng.uniform(0.35, 0.75))
        else:
            top_len_vis = float(terrain_rng.uniform(0.75, 1.35))

        x_start = x_spawn + approach
        x_top_start = x_start + (n_steps - 1) * step_w
        x_top_end_phys = min(nx * hs - 0.05, x_spawn + 3.85)
        x_top_end_vis = min(nx * hs - 0.10, x_top_start + top_len_vis)

        z_phys = np.zeros(nx, dtype=np.float32)
        z_vis = np.zeros(nx, dtype=np.float32)
        for k in range(1, n_steps):
            xk0 = x_start + (k - 1) * step_w
            xk1 = x_start + k * step_w
            z_phys[(x_m >= xk0) & (x_m < xk1)] = k * step_h
            z_vis[(x_m >= xk0) & (x_m < xk1)] = k * step_h
        z_phys[(x_m >= x_top_start) & (x_m <= x_top_end_phys)] = n_steps * step_h
        z_vis[(x_m >= x_top_start) & (x_m <= x_top_end_vis)] = n_steps * step_h

        terrain.height_field_raw[:, :] = np.rint(z_phys / vs).astype(np.int16)[:, None]
        vis = np.zeros_like(terrain.height_field_raw)
        y_lo = y_center - 0.5 * stair_w
        y_hi = y_center + 0.5 * stair_w
        y_mask = (y_m >= y_lo) & (y_m <= y_hi)
        vis[:, y_mask] = np.rint(z_vis / vs).astype(np.int16)[:, None]
        terrain.visual_height_field_raw = vis
        terrain.expected_top_z = float(n_steps * step_h)

    def dual_add_terrain_to_map(self, terrain, row: int, col: int) -> None:
        if not hasattr(self, '_visual_height_field_raw') or self._visual_height_field_raw.shape != self._height_field_raw.shape:
            self._visual_height_field_raw = np.zeros_like(self._height_field_raw)
            self._expected_top_z = np.zeros((self._num_rows, self._num_cols), dtype=np.float32)
        orig_add_to_map(self, terrain, row, col)
        start_x = self._border + row * (self._length_per_env_pixels + self._spacing_pixels)
        end_x = start_x + self._length_per_env_pixels
        start_y = self._border + col * (self._width_per_env_pixels + self._spacing_pixels)
        end_y = start_y + self._width_per_env_pixels
        vis = getattr(terrain, 'visual_height_field_raw', terrain.height_field_raw)
        self._visual_height_field_raw[start_x:end_x, start_y:end_y] = vis
        self._expected_top_z[row, col] = float(getattr(terrain, 'expected_top_z', 0.0))

    def dual_init_config(self):
        mesh = orig_init_config(self)
        vis_vertices, vis_triangles, _, _ = terrain_utils.convert_heightfield_to_trimesh(
            self._visual_height_field_raw, self._horizontal_scale, self._vertical_scale, self._slope_threshold
        )
        vis_mesh = trimesh.Trimesh(vertices=vis_vertices, faces=vis_triangles)
        vis_mesh.vertices[..., :2] -= self._border_size
        self.visual_mesh = vis_mesh
        return mesh

    Terrain._stairs_up_terrain_func = narrow_stairs_up_terrain_func
    Terrain.add_terrain_to_map = dual_add_terrain_to_map
    Terrain._initialize_terrain_config = dual_init_config


def replace_once(source, old, new):
    if source.count(old) != 1:
        raise ValueError(f'Unexpected recorder source near {old.splitlines()[0]}')
    return source.replace(old, new, 1)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('root', type=Path)
    p.add_argument('output', type=Path)
    p.add_argument('seed', type=int)
    p.add_argument('--levels', default='1,2,3,4,5,6,7,8')
    p.add_argument('--seconds', type=float, default=10.0)
    p.add_argument('--vx', type=float, default=0.40)
    p.add_argument('--goal-distance', type=float, default=2.5)
    p.add_argument('--corridor-half-width', type=float, default=1.35)
    p.add_argument('--split', choices=('train', 'val'), required=True)
    p.add_argument('--static', type=float, default=1.1)
    p.add_argument('--dynamic', type=float, default=0.9)
    args = p.parse_args()

    levels = [int(x) for x in args.levels.split(',')]
    recorder = args.root / 'reference/teacher_recording_v2/record_episodes.py'
    sys.path.insert(0, str(recorder.parent))
    patch_terrain(args.seed)
    patch_clean_depth_bank()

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
        "mesh=this.env.terrain_manager.get_state('locomotion_terrain').terrain.mesh",
        "t_obj=this.env.terrain_manager.get_state('locomotion_terrain').terrain;mesh=getattr(t_obj,'visual_mesh',t_obj.mesh)",
    )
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
        "    commands();env._compute_observations();obs=env.obs_buf_dict",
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
        "                  camera_pose_sha256=BOARD_POSE_SHA, d435_fov_mask=True, narrow_stairs=True, dual_mesh=True, ref_locked=True,\n"
        "                  capture_recipe='head_47p6_d435fov_narrow_stairs_ref_v2',\n"
        "                  rpl_commit='1ca0250ba3745381cfbfb2b72ebcf55e995076da',holosoma_commit='91647eed1ba82db3b242cd1057035ab76b63c5c0')",
    )
    source = replace_once(
        source,
        '            task=bool(live[eid] and length==steps and goal_reached[eid])',
        "            exp_top = float(terrain.terrain._expected_top_z[levels[eid], int(eid // 10)])\n"
        "            climbed = float(a['root_pos'][-1, 2] - a['root_pos'][0, 2]) >= 0.70 * exp_top\n"
        "            in_lane = abs(float(a['root_pos'][-1, 1] - a['root_pos'][0, 1])) <= args.corridor_half_width\n"
        "            task=bool(live[eid] and length==steps and goal_reached[eid] and climbed and in_lane)",
    )

    ref = json.loads((args.root / 'reference_pose.json').read_text())['pose_rad']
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
        '--corridor-half-width', str(args.corridor_half_width),
        '--seed', str(args.seed),
        '--split', args.split,
        '--friction-static', str(args.static),
        '--friction-dynamic', str(args.dynamic),
        '--min-free-gib', '5',
    ]
    exec(
        compile(source, str(recorder), 'exec'),
        dict(
            __name__='__main__',
            __file__=str(recorder),
            BOARD_POSE=CAMERA,
            BOARD_POSE_SHA=hashlib.sha256(CAMERA_JSON.read_bytes()).hexdigest(),
            MASK_D435=mask_d435,
            REFERENCE=ref,
        ),
    )


if __name__ == '__main__':
    main()
