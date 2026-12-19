"""Record realized PD and actual terrain triangles for downstairs cases 5 and 6."""
from __future__ import annotations

import numpy as np

import diag_run3d_pd as pd
from diag_run3c_lateral_push import foot_collision_spheres, foot_candidate_kinematics


class HarshObserver(pd.Observer):
    def __init__(self, env, active_step, device, steps, env_ids, torch):
        super().__init__(env, active_step, device, steps, env_ids, torch)
        from holosoma.utils.module_utils import get_holosoma_root
        from pathlib import Path

        assert self.env_ids == [5, 6]
        self.pose = torch.empty((2, steps * 10, 2, 13), device=device)
        self.foot_force_xyz = torch.empty((2, steps * 10, 2, 3), device=device)
        self.root_pose_before = torch.empty((2, steps * 10, 13), device=device)
        asset = self.sim.robot_config.asset
        self.urdf = Path(asset.asset_root.replace("@holosoma", get_holosoma_root())) / asset.urdf_file
        self.feet = [int(i) for i in env.feet_indices.tolist()]
        self.foot_names = [self.sim.body_names[i] for i in self.feet]
        self.centers, self.radii = foot_collision_spheres(self.urdf, self.foot_names)
        self.terrain = env.terrain_manager.get_state("locomotion_terrain")._terrain
        self.foot_com = []
        for eid in self.env_ids:
            props = self.sim.gym.get_actor_rigid_body_properties(self.sim.envs[eid], self.sim.robot_handles[eid])
            self.foot_com.append([[props[i].com.x, props[i].com.y, props[i].com.z] for i in self.feet])
        self.foot_com = np.asarray(self.foot_com, dtype=np.float32)
        self.mesh_triangles = {}

        original_physics = self.sim.simulate_at_each_physics_step

        def observe_physics():
            result = original_physics()
            index = self.step[0]
            if index >= 0:
                self.sim.gym.refresh_rigid_body_state_tensor(self.sim.sim)
                sub = self.term._substep_idx - 1
                foot = env.feet_indices
                self.pose[:, index * 10 + sub] = self.sim._rigid_body_state_reshaped[self.env_tensor[:, None], foot]
                self.foot_force_xyz[:, index * 10 + sub] = self.sim.contact_forces[self.env_tensor[:, None], foot]
            return result

        self.sim.simulate_at_each_physics_step = observe_physics

    def on_compute(self, compute, kwargs):
        if self.step[0] >= 0:
            sub = self.term._substep_idx
            self.root_pose_before[:, self.step[0] * 10 + sub] = self.sim.robot_root_states[self.env_tensor]
            if self.step[0] == sub == 0:
                world_xy = self.sim.robot_root_states[self.env_tensor, :2].detach().cpu().numpy()
                mesh = self.env.terrain_manager.get_state("locomotion_terrain").mesh
                vertices, faces = np.asarray(mesh.vertices), np.asarray(mesh.faces)
                for eid, (x, y) in zip(self.env_ids, world_xy):
                    near = ((vertices[:, 0] >= x + .40) & (vertices[:, 0] <= x + 1.70)
                            & (vertices[:, 1] >= y - 1.40) & (vertices[:, 1] <= y + 1.40))
                    indices = faces[near[faces].any(axis=1)]
                    assert indices.shape[0] > 0
                    self.mesh_triangles[f"local_solver_mesh_triangles_env{eid}"] = vertices[indices].astype(np.float32)
        return super().on_compute(compute, kwargs)

    def extra_arrays(self):
        pose = self.pose.detach().cpu().numpy().reshape(2, 1000, 10, 2, 13)
        pos, vel, cell, hf = foot_candidate_kinematics(pose, self.centers, self.radii, self.foot_com, self.terrain)
        return dict(
            foot_rigid_state=pose, foot_force_xyz=self.foot_force_xyz.detach().cpu().numpy(),
            sphere_candidate_world_xyz=pos, sphere_candidate_world_vxyz=vel, sphere_candidate_heightfield_cell=cell,
            sphere_candidate_heightfield_neighbors_m=hf, sphere_centers_link_m=self.centers, sphere_radii_m=self.radii,
            com_link_m=self.foot_com, root_pose_before_substep=self.root_pose_before.detach().cpu().numpy(),
            **self.mesh_triangles,
        )

    def extra_info(self):
        import hashlib

        return {
            "urdf_path": str(self.urdf),
            "urdf_sha256": hashlib.sha256(self.urdf.read_bytes()).hexdigest(),
            "feet": self.foot_names,
            "mesh": "actual terrain-manager world mesh triangles around the first edge, bounded around initial root xy",
            "heightfield": "unshifted raw heightfield stencil, not the slope-corrected solver mesh",
            "foot_state": "post-physics pose and COM velocity; sphere lower poles are contact candidates",
            "root_before_substep": "native root tensor sampled before torque evaluation, no additional root refresh",
        }


if __name__ == "__main__":
    pd.Observer = HarshObserver
    pd.main()
