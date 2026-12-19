"""Replay stored camera/body poses with native Warp kernels, without a policy."""
import argparse
import json
from pathlib import Path

import h5py
import numpy as np
from scipy.spatial.transform import Rotation
import torch
import trimesh
import warp as wp

from recording_math import URDFFK, quaternion_matrix, rotate
from recording_sensors import DepthBank, DEPTH_REASON_NAMES
from holosoma.managers.camera.terms.warp_kernels import depth_range_dynamic_per_env_fov_kernel
from rpl_training.config_values.camera import _g1_dynamic_meshes


class PoseRenderer:
    def __init__(self, repo):
        self.meshes = []
        self.body_names = []
        asset_root = repo/'thirdparty/holosoma/src/holosoma/holosoma/data/robots/g1/meshes'
        for mesh_name, body_name in _g1_dynamic_meshes['body_meshes'].items():
            mesh = trimesh.load(asset_root/mesh_name)
            self.meshes.append(self.make_mesh(mesh.vertices, mesh.faces))
            self.body_names.append(body_name)
        self.ids = wp.array([mesh.id for mesh in self.meshes], dtype=wp.uint64, device='cuda:0')

    @staticmethod
    def make_mesh(vertices, faces):
        points = wp.array(np.asarray(vertices, np.float32), dtype=wp.vec3, device='cuda:0')
        indices = wp.array(np.asarray(faces, np.int32).reshape(-1), dtype=wp.int32, device='cuda:0')
        return wp.Mesh(points=points, indices=indices)

    def render(self, terrain, body_positions, body_quats, camera_position, camera_quat, intrinsic, width=96, height=54):
        K = np.eye(4, dtype=np.float32)
        K[:3, :3] = intrinsic
        K[0] *= width/96
        K[1] *= height/54
        K[3, 3] = 1
        inverse = torch.linalg.inv(torch.tensor(K, device='cuda:0'))[None,None].reshape(1,1,16).contiguous()
        positions = torch.tensor(body_positions[None], dtype=torch.float32, device='cuda:0')
        quaternions = torch.tensor(body_quats[None], dtype=torch.float32, device='cuda:0')
        cp = torch.tensor(camera_position[None,None], dtype=torch.float32, device='cuda:0')
        cq = torch.tensor(camera_quat[None,None], dtype=torch.float32, device='cuda:0')
        pixels = torch.empty(1,1,height,width, dtype=torch.float32, device='cuda:0')
        wp.launch(depth_range_dynamic_per_env_fov_kernel, dim=(1,1,width,height), inputs=[
            terrain.id, self.ids, wp.from_torch(positions, dtype=wp.vec3),
            wp.from_torch(quaternions, dtype=wp.quat), wp.from_torch(cp, dtype=wp.vec3),
            wp.from_torch(cq, dtype=wp.quat), wp.from_torch(inverse), 2.5,
            wp.from_torch(pixels), width//2, height//2, True, len(self.body_names),
        ], device='cuda:0')
        wp.synchronize_device('cuda:0')
        return pixels[0,0].cpu().numpy()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--repo', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    renderer = PoseRenderer(args.repo)
    results = {}
    for terrain_name in ['stairs_up','stairs_down','slopes','stepping_stones_columns']:
        case = args.repo/'teacher_recording/pilot_20261107_v1'/(terrain_name+'_low_seed010')
        mesh = np.load(case/'preview_terrain.npz')
        terrain = renderer.make_mesh(mesh['vertices'], mesh['faces'])
        with h5py.File(case/'episode_004.h5', 'r') as f:
            names = json.loads(f.attrs['joint_names'])
            bodies = json.loads(f.attrs['body_names'])
            fk = URDFFK(args.repo/'thirdparty/holosoma/src/holosoma/holosoma/data/robots/g1/g1_29dof_rev_1_0.urdf', names)
            q, dq = f['joint_pos'][:], f['joint_vel'][:]
            kin = fk.compute(q, dq)
            root_R = quaternion_matrix(f['root_rot'][:])
            root_pos = f['root_pos'][:]
            body_positions, body_quats = [], []
            for name in renderer.body_names:
                if name in bodies:
                    body_positions.append(f['body_pos'][:, bodies.index(name)])
                    body_quats.append(f['body_rot'][:, bodies.index(name)])
                else:
                    body_positions.append(root_pos+rotate(root_R, kin[0][name]))
                    body_quats.append(Rotation.from_matrix(root_R@kin[1][name]).as_quat())
            body_positions = np.stack(body_positions, axis=1)
            body_quats = np.stack(body_quats, axis=1)
            dt = float(f.attrs['control_dt'])
            low = DepthBank(20, 9010)
            # Preserve the original rectangle RNG stream and remove its loss
            # analytically from the disjoint budget for a matched ablation.
            reason_totals = np.zeros(5)
            raw_totals = np.zeros(4)
            agreement = []
            without_rectangle = []
            pair_errors = []
            pair_masks = []
            pair_frames = set(np.linspace(0,len(f['depth'])-1,20).astype(int))
            for frame, when in enumerate(f['depth_time'][:]):
                control_index = int(round(float(when)/dt))
                raw = renderer.render(terrain, body_positions[control_index], body_quats[control_index],
                                      f['depth_camera_pos_w'][frame], f['depth_camera_quat_xyzw'][frame], f['depth_intrinsics'][frame])
                bank_raw = np.ones((20,54,96), np.float32)
                bank_raw[4] = raw
                focal = float(f['depth_intrinsics'][frame,0,0])
                fov = np.full(20,2*np.arctan(48/focal))
                low.add(bank_raw,float(when),np.zeros((20,3)),np.tile([0,0,0,1.],(20,1)),fov,np.ones(20,bool))
                data = low.data[4]
                budget = data['depth_reason_fraction'][-1]
                reason_totals += budget
                raw_totals += data['depth_native_geometry_fraction'][-1]
                agreement.append(float(np.mean(data['depth_valid'][-1] == f['depth_valid'][frame])))
                without_rectangle.append(float(budget[-1]+budget[3]))
                if frame in pair_frames:
                    high = renderer.render(terrain, body_positions[control_index], body_quats[control_index],
                                           f['depth_camera_pos_w'][frame],f['depth_camera_quat_xyzw'][frame],f['depth_intrinsics'][frame],240,135)
                    resized, valid_high = DepthBank.resize_raw(high[None])
                    valid_low = np.isfinite(raw)&(raw>.1)&(raw<2.)
                    common = valid_low&valid_high[0]
                    pair_errors.extend((resized[0][common]-raw[common]).tolist())
                    union = (valid_low|valid_high[0]).sum()
                    pair_masks.append(float(common.sum()/max(1,union)))
                for storage in low.data:
                    for key in storage:
                        storage[key].clear()
            count = len(f['depth'])
            errors = np.asarray(pair_errors)
            result = dict(
                source=str(case/'episode_004.h5'), frames=count, policies_evaluated=0,
                original_valid_ratio=float(f['depth_valid'][:].mean()),
                replay_mask_agreement=float(np.mean(agreement)),
                invalidity_budget=dict(zip(DEPTH_REASON_NAMES,(reason_totals/count).tolist())),
                native_geometry_budget=dict(zip(['near','beyond2m','no_hit','in_range'],(raw_totals/count).tolist())),
                matched_valid_ratio_without_rectangle=float(np.mean(without_rectangle)),
                highres_geometry_comparison=dict(paired_frames=20,common_valid_pixels=len(errors),
                    mae_mm=float(np.abs(errors).mean()*1000),rmse_mm=float(np.sqrt(np.mean(errors**2))*1000),
                    mask_iou=float(np.mean(pair_masks))),
            )
            results[terrain_name] = result
            (args.output/'depth_diagnosis.json').write_text(json.dumps(results,indent=2))
            print(terrain_name,json.dumps(result),flush=True)


if __name__ == '__main__':
    main()
