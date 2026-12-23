"""Collect arm-locked head-camera 3-step wooden-like single-mesh stairs Teacher episodes under 10-20ms delay."""
import argparse
import hashlib
import json
import sys
from pathlib import Path

import isaacgym  # must precede torch
import numpy as np

from collect_head_narrow_stairs import mask_d435, patch_clean_depth_bank, replace_once
from substep_delay import install_substep_delay, strip_torque_assert

HERE = Path(__file__).resolve().parent
CAMERA_JSON = HERE / 'camera.json'
CAMERA = json.loads(CAMERA_JSON.read_text())


def patch_wood_single_mesh(seed):
    from holosoma.simulator.shared.terrain import Terrain

    rng = np.random.default_rng(seed + 535353)
    orig_add = Terrain.add_terrain_to_map

    def wood_3step_terrain(self, terrain, difficulty: float) -> None:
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
        stair_w = float(rng.uniform(1.00, 1.40))
        approach = float(rng.uniform(0.80, 1.15))
        top_len = float(rng.uniform(1.40, 2.00))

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

    def track_add(self, terrain, row: int, col: int) -> None:
        if not hasattr(self, '_expected_top_z'):
            self._expected_top_z = np.zeros((self._num_rows, self._num_cols), dtype=np.float32)
        orig_add(self, terrain, row, col)
        self._expected_top_z[row, col] = float(getattr(terrain, 'expected_top_z', 0.0))

    Terrain._stairs_up_terrain_func = wood_3step_terrain
    Terrain.add_terrain_to_map = track_add


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('root', type=Path)
    p.add_argument('output', type=Path)
    p.add_argument('seed', type=int)
    p.add_argument('--levels', default='1,2,3,4')
    p.add_argument('--seconds', type=float, default=11.0)
    p.add_argument('--vx', type=float, default=0.40)
    p.add_argument('--goal-distance', type=float, default=2.2)
    p.add_argument('--corridor-half-width', type=float, default=1.35)
    p.add_argument('--split', choices=('train', 'val'), required=True)
    p.add_argument('--static', type=float, default=1.1)
    p.add_argument('--dynamic', type=float, default=0.9)
    p.add_argument('--delay-substeps', type=int, default=2)
    args = p.parse_args()

    levels = [int(x) for x in args.levels.split(',')]
    if len(set(levels)) != len(levels):
        raise ValueError(f'Distinct levels required to prevent spawn collisions: {levels}')

    install_substep_delay(args.delay_substeps)
    recorder = args.root / 'reference/teacher_recording_v2/record_episodes.py'
    sys.path.insert(0, str(recorder.parent))
    patch_wood_single_mesh(args.seed)
    patch_clean_depth_bank()

    source = strip_torque_assert(recorder.read_text())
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
        "    sim.robot_root_states[:, 3:7] = torch.tensor([0., 0., 0., 1.])\n"
        "    sim.robot_root_states[:, 7:13] = 0.\n"
        "    sim.set_actor_root_state_tensor_robots()\n"
        "    sim.dof_pos[:, :15] = env.default_dof_pos[:, :15]\n"
        "    sim.dof_pos[:, 15:29] = torch.as_tensor(REFERENCE, device=sim.dof_pos.device)\n"
        "    sim.dof_vel[:, :] = 0.\n"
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
        f"                  camera_pose_sha256=BOARD_POSE_SHA, d435_fov_mask=True, wood_stairs=True, ref_locked=True, delay_substeps={int(args.delay_substeps)},\n"
        "                  capture_recipe='head_47p6_d435fov_wood_delayed_v1',\n"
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
        '--repo', str(args.root), '--output', str(args.output),
        '--terrain', 'stairs_up', '--num-envs', str(len(levels)),
        '--levels', args.levels, '--seconds', str(args.seconds), '--vx', str(args.vx),
        '--goal-distance', str(args.goal_distance), '--corridor-half-width', str(args.corridor_half_width),
        '--seed', str(args.seed), '--split', args.split,
        '--friction-static', str(args.static), '--friction-dynamic', str(args.dynamic), '--min-free-gib', '5',
    ]
    exec(
        compile(source, str(recorder), 'exec'),
        dict(
            __name__='__main__', __file__=str(recorder),
            BOARD_POSE=CAMERA, BOARD_POSE_SHA=hashlib.sha256(CAMERA_JSON.read_bytes()).hexdigest(),
            MASK_D435=mask_d435, REFERENCE=ref,
        ),
    )


if __name__ == '__main__':
    main()
