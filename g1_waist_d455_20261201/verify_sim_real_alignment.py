"""Render the nominal standing D455 frame and replay a real frame if present."""
from dataclasses import replace
import json
import math
import os
from pathlib import Path
import shutil
import sys
from types import SimpleNamespace
import xml.etree.ElementTree as ET

import isaacgym  # before torch
import numpy as np
import torch

from waist_camera import (CAMERA, CAMERA_POSE_SHA, D455_FOV_54x96, D455_IN_BOUNDS,
                          FOCAL_101, HFOV, mask_d455, patch_d455_depth_bank)

HERE = Path(__file__).resolve().parent
REPO = Path('/var/tmp/g1_reference_continuity_20261121')


def bounds(mask):
    y, x = np.nonzero(mask)
    return dict(x=[int(x.min()), int(x.max())], y=[int(y.min()), int(y.max())],
                pixels=int(x.size)) if x.size else None


def render():
    import warp as wp
    wp.config.kernel_cache_dir = os.environ.get('WARP_CACHE_DIR', str(HERE / 'cache/warp'))
    sys.path.extend([str(REPO), str(REPO / 'reference/teacher_screening')])
    import screen_teachers as core
    from holosoma.config_types.terrain import MeshType
    from holosoma.managers.camera.terms.warp_depth import WarpDepthCamera
    from holosoma.utils.rotations import quat_apply
    from holosoma.utils.sim_utils import setup_simulation_environment
    from rpl_training.config_values.camera import _g1_dynamic_meshes

    args = SimpleNamespace(repo=REPO, terrain='stairs_up', num_envs=1, seed=1,
                           seconds=1., friction_static=1., friction_dynamic=1., vx=0.)
    checkpoint = next((REPO / 'rpl_training/data/models/stairs_up').glob('*/model_74998.pt'))
    cfg = core.add_clean_camera(core.configure(torch.load(checkpoint, map_location='cpu', weights_only=True), args))
    plane = replace(cfg.terrain.terrain_term, mesh_type=MeshType.PLANE, curriculum=False,
                    terrain_config={}, max_init_terrain_level=0)
    term = cfg.camera.terms['warp_depth']
    params = dict(term.params)
    pose = replace(params['poses']['front_depth'], camera_body_link=CAMERA['body_link'],
                   camera_offset=CAMERA['xyz_m'], camera_rotation=CAMERA['rpy_deg'])
    params.update(poses={'front_depth': pose}, ray_cast_width=240, ray_cast_height=135,
                  props=replace(params['props'], width=240, height=135, horizontal_fov=HFOV),
                  dynamic_meshes=dict(_g1_dynamic_meshes))
    cfg = replace(cfg, terrain=replace(cfg.terrain, terrain_term=plane),
                  camera=replace(cfg.camera, terms={'warp_depth': replace(term, params=params)}))
    # CPU Warp launches directly, using the same ray kernels as the recorder.
    WarpDepthCamera._build_render_graph = lambda self: None
    env, _, _ = setup_simulation_environment(cfg, 'cpu')
    sim = env.simulator
    joints = env.default_dof_pos.clone()
    for side in ('left', 'right'):
        for name, angle in [('hip_pitch', -.10), ('knee', .30), ('ankle_pitch', -.20)]:
            joints[0, sim.dof_names.index(f'{side}_{name}_joint')] = angle
    for axis in ('yaw', 'roll', 'pitch'):
        joints[0, sim.dof_names.index(f'waist_{axis}_joint')] = 0.

    root = sim.robot_root_states.clone()
    root[:, 2] = 1.2
    root[:, 3:] = 0.
    root[:, 6] = 1.

    def place():
        sim.set_actor_root_state_tensor_robots(robot_root_states=root)
        sim.dof_pos[:] = joints
        sim.dof_vel.zero_()
        sim.set_dof_state_tensor_robots()
        sim.simulate_at_each_physics_step()
        sim.refresh_sim_tensors()

    place()
    # Seat the nominal posture on the ground using the actual URDF sole spheres.
    from holosoma.utils.module_utils import get_holosoma_root
    asset = cfg.robot.asset
    urdf = Path(asset.asset_root.replace('@holosoma', get_holosoma_root())) / asset.urdf_file
    robot = ET.parse(urdf).getroot()

    def lowest_sole():
        heights = []
        for side in ('left', 'right'):
            name = f'{side}_ankle_roll_link'
            index = sim.body_names.index(name)
            for collision in robot.findall(f"./link[@name='{name}']/collision"):
                radius = float(collision.find('geometry/sphere').attrib['radius'])
                center = torch.tensor([[float(v) for v in collision.find('origin').attrib['xyz'].split()]])
                point = quat_apply(sim._rigid_body_rot[:, index], center, w_last=True) + sim._rigid_body_pos[:, index]
                heights.append(float(point[0, 2]) - radius)
        return min(heights)

    # Translate the measured rigid pose to sole contact for a static snapshot.
    # This keeps PhysX contact impulses out of the nominal camera alignment.
    ground_shift = -lowest_sole()
    joint_error = float((sim.dof_pos - joints).abs().max())
    if joint_error > .005:
        raise RuntimeError(f'Standing joint error: {joint_error:.6f} rad')

    camera = env.camera_manager.get_state('warp_depth')
    camera.step()
    camera._global_pos[..., 2] += ground_shift
    camera._dyna_body_pos[..., 2] += ground_shift
    camera.capture()
    wp.synchronize()
    raw = camera.depth_buffer[0, 0].cpu().numpy().copy()
    position = camera._global_pos[0, 0].cpu().numpy().copy()
    quaternion = camera._global_quat[0, 0].cpu().numpy().copy()

    bank = patch_d455_depth_bank()(1, 1, augment=False)
    masked = mask_d455(raw[None], baseline_m=.095)
    bank.add(masked, 0., position[None], quaternion[None], np.array([math.radians(HFOV)]), [True])
    row = bank.data[0]
    depth = row['depth'][0].astype(np.float32) / 1000.
    valid = row['depth_valid'][0].astype(bool)
    assert raw.shape == (135, 240) and depth.shape == valid.shape == (54, 96)
    assert valid.any() and not (valid & ~D455_FOV_54x96).any() and (depth[~valid] == 2.).all()

    # Backproject raw axial depth and identify floor returns in the simulator world.
    yy, xx = np.mgrid[:135, :240]
    rays = np.stack(((xx - 120.) / FOCAL_101, (yy - 67.5) / FOCAL_101, np.ones_like(xx)), axis=-1)
    ray_world = quat_apply(torch.from_numpy(quaternion).expand(rays.size // 3, 4),
                           torch.from_numpy(rays.reshape(-1, 3)).float(), w_last=True).numpy().reshape(rays.shape)
    xyz = position + ray_world * raw[..., None]
    floor = np.isfinite(raw) & (masked[0] > .1) & (raw < 2.) & (np.abs(xyz[..., 2]) < .003)
    mid = floor & (np.abs(xyz[..., 1] - position[1]) <= .03) & (xyz[..., 0] > position[0])
    forward = xyz[..., 0] - position[0]
    if not mid.any() or not floor.any():
        raise RuntimeError('No valid floor points near the forward centreline')
    forward_axis = quat_apply(torch.from_numpy(quaternion)[None], torch.tensor([[0., 0., 1.]]),
                              w_last=True)[0].numpy()
    stats = dict(camera_pose_sha256=CAMERA_POSE_SHA, camera_world_pos=position.tolist(),
                 camera_world_quat_xyzw=quaternion.tolist(), camera_height_m=float(position[2]),
                 optical_pitch_down_deg=float(np.rad2deg(np.arcsin(-forward_axis[2]))),
                 near_ground_axial_min_m=float(raw[floor].min()),
                 near_ground_axial_center_m=float(raw[mid].min()),
                 centerline_ground_blind_zone_m=float(forward[mid].min()),
                 static_sole_clearance_m=0.0, max_joint_error_rad=joint_error,
                 fov_active=bounds(D455_FOV_54x96), valid=bounds(valid),
                 floor_pixel_count=int(floor.sum()))
    np.savez_compressed(HERE / 'sim_standing_frame.npz', depth=depth, valid=valid,
                        depth_mm=row['depth'][0], raw_240x135=raw, masked_240x135=masked[0],
                        camera_world_pos=position, camera_world_quat_xyzw=quaternion,
                        camera_pose_sha256=CAMERA_POSE_SHA, fov_active=D455_FOV_54x96,
                        intrinsics_54x96=row['depth_intrinsics'][0],
                        default_joint_pos=joints[0].numpy(), joint_names=np.asarray(sim.dof_names),
                        metrics_json=json.dumps(stats))
    print('SIM ' + json.dumps(stats), flush=True)
    return depth, valid


def compare(path, sim, sim_valid):
    from runtime_camera import Camera
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt

    with np.load(path, allow_pickle=False) as frame:
        depth_mm = np.ascontiguousarray(frame['depth_mm'], dtype='<u2')
        height, width = (int(frame[k].item()) for k in ('height', 'width'))
        fx, fy, cx, cy = (float(frame[k].item()) for k in ('fx', 'fy', 'cx', 'cy'))
    if depth_mm.shape != (height, width) or (height, width) != (270, 480):
        raise ValueError(f'Unexpected flipped D455 frame shape: {depth_mm.shape}')
    camera = Camera(CAMERA)
    camera.on_info(SimpleNamespace(width=width, height=height, k=[fx, 0., cx, 0., fy, cy, 0., 0., 1.]))
    stamp = SimpleNamespace(sec=1, nanosec=0)
    image = SimpleNamespace(width=width, height=height, header=SimpleNamespace(stamp=stamp),
                            encoding='16UC1', is_bigendian=False, data=depth_mm.tobytes(), step=width * 2)
    camera.on_image(image, 1_000_000_000)
    if not camera.frames:
        raise RuntimeError(camera.error)
    _, real, real_valid, _ = camera.frames[-1]
    overlap = sim_valid & real_valid
    union = sim_valid | real_valid
    error = real[overlap] - sim[overlap]
    metrics = dict(real_valid=bounds(real_valid), joint_valid_pixels=int(overlap.sum()),
                   sim_valid_fraction=float(sim_valid.mean()), real_valid_fraction=float(real_valid.mean()),
                   mask_iou=float(overlap.sum() / union.sum()))
    if error.size:
        metrics.update(bias_m=float(np.mean(error)), mae_m=float(np.mean(np.abs(error))),
                       median_abs_m=float(np.median(np.abs(error))), rmse_m=float(np.sqrt(np.mean(error**2))))
    print('SIM_REAL ' + json.dumps(metrics), flush=True)

    fig, axes = plt.subplots(1, 3, figsize=(11, 3.6), constrained_layout=True)
    for ax, depth, valid, title in zip(axes[:2], (sim, real), (sim_valid, real_valid), ('Simulation', 'D455 runtime')):
        art = ax.imshow(np.where(valid, depth, np.nan), vmin=.1, vmax=2., cmap='viridis')
        ax.set_title(title)
    fig.colorbar(art, ax=list(axes[:2]), label='Axial depth (m)', shrink=.8)
    span = max(.05, float(np.percentile(np.abs(error), 95))) if error.size else .05
    delta = axes[2].imshow(np.where(overlap, real - sim, np.nan), vmin=-span, vmax=span, cmap='coolwarm')
    axes[2].set_title('D455 − simulation')
    fig.colorbar(delta, ax=axes[2], label='Depth difference (m)', shrink=.8)
    for ax in axes:
        ax.set_axis_off()
    fig.savefig(HERE / 'sim_real_waist_alignment.png', dpi=150)
    plt.close(fig)


if __name__ == '__main__':
    if shutil.disk_usage(HERE).free < 6 * 2**30:
        raise RuntimeError('Free-space reserve reached')
    sim, sim_valid = render()
    real = HERE / 'real_waist_d455_flipped.npz'
    if real.is_file():
        compare(real, sim, sim_valid)
    else:
        print(f'REAL_FRAME_PENDING {real}', flush=True)
