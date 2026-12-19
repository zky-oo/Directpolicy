"""Small paired IsaacGym probe for explicit position PD at 200 and 500 Hz."""

import argparse
import csv
from dataclasses import replace
import json
from pathlib import Path

import eval_multiskill_dp as base  # imports IsaacGym before Torch
import numpy as np
import torch


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--hz', type=int, choices=(200, 500), required=True)
    ap.add_argument('--out', type=Path, required=True)
    ap.add_argument('--check-light-payload', action='store_true')
    args = ap.parse_args()
    probe = argparse.Namespace(repo=base.REPO, terrain='stairs_up', num_envs=3, seed=20261215,
                               seconds=0.54, vx=0.0, friction_static=0.8, friction_dynamic=0.8)
    ckpt = torch.load(base.TEACHER_REF, map_location='cpu', weights_only=True)
    cfg = base.core.configure(ckpt, probe)
    from holosoma.config_types.terrain import MeshType
    from holosoma.utils.sim_utils import setup_simulation_environment, setup_simulator_imports

    tt = replace(cfg.terrain.terrain_term, mesh_type=MeshType.PLANE, curriculum=False,
                 terrain_config={}, max_init_terrain_level=0)
    sim_cfg = replace(cfg.simulator.config.sim, fps=args.hz, control_decimation=args.hz // 50)
    cfg = replace(cfg, terrain=replace(cfg.terrain, terrain_term=tt),
                  simulator=replace(cfg.simulator, config=replace(cfg.simulator.config, sim=sim_cfg)))

    setup_simulator_imports(cfg)
    from holosoma.simulator.isaacgym.isaacgym import IsaacGym

    original_parse = IsaacGym._parse_sim_params
    original_setup = IsaacGym.setup

    def parse(this):
        params = original_parse(this)
        params.use_gpu_pipeline = False
        params.physx.use_gpu = True
        return params

    def setup(this):
        this.sim_device = 'cuda:0'
        original_setup(this)
        this.sim_device = 'cpu'

    IsaacGym._parse_sim_params = parse
    IsaacGym.setup = setup
    env, _, _ = setup_simulation_environment(cfg, 'cpu')
    sim = env.simulator
    term, = env.action_manager._term_instances.values()
    assert abs(float(env.sim_dt) - 1 / args.hz) < 1e-6
    assert abs(float(env.dt) - 0.02) < 1e-6
    assert not env._randomize_ctrl_delay and not term._randomize_torque_rfi
    assert torch.all(term._kp_scale == 1.0) and torch.all(term._kd_scale == 1.0)
    assert env.robot_config.control.control_type == 'P' and env.robot_config.control.clip_torques

    for eptr, actor in zip(sim.envs, sim.robot_handles):
        props = sim.gym.get_actor_rigid_shape_properties(eptr, actor)
        for prop in props:
            prop.friction = probe.friction_static
        sim.gym.set_actor_rigid_shape_properties(eptr, actor, props)

    env.set_is_evaluating()
    env.command_manager.commands.zero_()
    env.reset_all()
    pitch_indices = [sim.dof_names.index(side + '_ankle_pitch_joint') for side in ('left', 'right')]
    roll_indices = [sim.dof_names.index(side + '_ankle_roll_joint') for side in ('left', 'right')]
    term.p_gains[pitch_indices] = 45.0
    feet = [sim._body_list.index(side + '_ankle_roll_link') for side in ('left', 'right')]
    stand = json.loads(base.STAND_JSON.read_text())['stand_q']
    stand[15:] = json.loads(base.REF_POSE_JSON.read_text())['pose_rad']
    stand = torch.as_tensor(stand, dtype=sim.dof_pos.dtype, device=sim.dof_pos.device)

    sim.robot_root_states[:, :3] = torch.tensor([[0.0, 0.0, 0.77], [3.0, 0.0, 2.55], [6.0, 0.0, 2.55]])
    sim.robot_root_states[:, 3:7] = torch.tensor([0.0, 0.0, 0.0, 1.0])
    sim.robot_root_states[:, 7:13] = 0.0
    sim.set_actor_root_state_tensor_robots()
    sim.dof_pos[:] = stand
    sim.dof_vel.zero_()
    sim.dof_vel[1, roll_indices] = torch.tensor([3.0, -3.0])
    sim.set_dof_state_tensor_robots()
    sim.refresh_sim_tensors()

    if args.check_light_payload:
        from onboard_r2 import apply_light_perturbation

        before = sim.massmatrix.clone()
        report = apply_light_perturbation(sim, term)
        sim.gym.refresh_mass_matrix_tensors(sim.sim)
        change = (sim.massmatrix - before).abs().max().item()
        if change <= 1e-6:
            raise AssertionError('G1 articulation mass matrix did not respond to the torso payload')
        report['max_massmatrix_entry_change'] = change
        print('light payload:', json.dumps(report))

    traces = []
    scenarios = ('ground_stand', 'airborne_roll_velocity', 'airborne_roll_target_pulse')
    for substep in range(round(probe.seconds * args.hz)):
        t = substep / args.hz
        target = stand.repeat(3, 1)
        if 0.10 <= t < 0.16:
            target[2, roll_indices] += torch.tensor([0.12, -0.12])
        if substep % (args.hz // 50) == 0:
            term.process_actions((target - env.default_dof_pos) / term.action_scales)
        q = sim.dof_pos[:, roll_indices].clone()
        dq = sim.dof_vel[:, roll_indices].clone()
        term.apply_actions()
        tau = term.torques[:, roll_indices].clone()
        sim.simulate_at_each_physics_step()
        sim.refresh_sim_tensors()
        force = sim.contact_forces[:, feet].norm(dim=-1)
        for eid, scenario in enumerate(scenarios):
            for side, joint in enumerate(roll_indices):
                traces.append(dict(hz=args.hz, scenario=scenario, step=substep, time_s=t,
                                   side=('left', 'right')[side], target_rad=target[eid, joint].item(),
                                   q_rad=q[eid, side].item(), dq_rad_s=dq[eid, side].item(),
                                   torque_nm=tau[eid, side].item(), limit_nm=env.torque_limits[joint].item(),
                                   post_foot_force_n=force[eid, side].item()))

    print('roll parameters:', [(sim.dof_names[j], term.p_gains[j].item(), term.d_gains[j].item(),
                                env.torque_limits[j].item()) for j in roll_indices])
    print('physics dt:', env.sim_dt, 'policy dt:', env.dt)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open('w') as handle:
        writer = csv.DictWriter(handle, fieldnames=list(traces[0]))
        writer.writeheader()
        writer.writerows(traces)


if __name__ == '__main__':
    main()
