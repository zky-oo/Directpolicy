"""Observe native teacher rollouts at 200 Hz and record selected RGB videos.

Uses the frozen screening runner without changing its weights or default physics.
Diagnostic variants are explicitly named and never replace acceptance results.
"""
from __future__ import annotations

import argparse
from dataclasses import replace
import hashlib
import json
from pathlib import Path
import subprocess
import sys
import types

import screen_teachers as screening  # imports IsaacGym before torch
from isaacgym import gymapi
import numpy as np
import torch


def main():
    parser = argparse.ArgumentParser(add_help=False, allow_abbrev=False)
    parser.add_argument('--observe-envs', required=True)
    parser.add_argument('--video-envs', default='')
    parser.add_argument('--terrain-envs', default='', help='Export local original mesh for separate trajectory rendering')
    parser.add_argument('--variant', choices=['native', 'ankle_target_clamp', 'solver_8_2',
                                             'dt_0025', 'dt_0025_solver82'], default='native')
    diagnostic_args, remaining = parser.parse_known_args()
    observed = [int(x) for x in diagnostic_args.observe_envs.split(',')]
    video_ids = [int(x) for x in diagnostic_args.video_envs.split(',') if x]
    terrain_ids = [int(x) for x in diagnostic_args.terrain_envs.split(',') if x]
    assert set(video_ids) <= set(observed)
    output = Path(remaining[remaining.index('--output') + 1]).resolve()
    output.mkdir(parents=True, exist_ok=True)
    if (output / 'summary.json').exists():
        raise RuntimeError('Refusing to overwrite a completed diagnostic run')
    variant = diagnostic_args.variant
    records = {k: [] for k in ['q', 'dq', 'tau', 'target_raw', 'target_effective',
                               'root', 'foot_contact', 'foot_pose']}
    writers = {}
    cameras = {}
    metadata = {}
    all_stats = {}
    counters = {'physics': 0, 'control': 0, 'video_frames': 0}
    active = [False]

    # Request a native graphics context while bypassing the automatic episode
    # recorder. Custom cameras below are observational and use no random draws.
    from holosoma.utils.simulator_config import SimulatorType, set_simulator_type_enum
    set_simulator_type_enum(SimulatorType.ISAACGYM)
    import holosoma.simulator.isaacgym.isaacgym as isaac_backend
    class GraphicsContextOnly:
        def __init__(self, *args, **kwargs): pass
        def setup_recording(self): pass
        def register_hooks(self, *args): pass
        def cleanup(self): pass
    if video_ids:
        isaac_backend.IsaacGymVideoRecorder = GraphicsContextOnly
    original_configure = screening.configure
    def configure(ckpt, args):
        cfg = original_configure(ckpt, args)
        if video_ids:
            cfg = replace(cfg, logger=replace(cfg.logger, video=replace(
                cfg.logger.video, enabled=True, upload_to_wandb=False)))
        if variant in ['solver_8_2', 'dt_0025_solver82']:
            init = cfg.simulator
            cfg = replace(cfg, simulator=replace(init, config=replace(
                init.config, sim=replace(init.config.sim, physx=replace(
                    init.config.sim.physx, num_position_iterations=8,
                    num_velocity_iterations=2)))))
        if variant in ['dt_0025', 'dt_0025_solver82']:
            init = cfg.simulator
            cfg = replace(cfg, simulator=replace(init, config=replace(
                init.config, sim=replace(init.config.sim, fps=400, control_decimation=8))))
        return cfg
    screening.configure = configure

    import holosoma.utils.sim_utils as sim_utils
    original_setup = sim_utils.setup_simulation_environment
    def setup(cfg, *args, **kwargs):
        result = original_setup(cfg, *args, **kwargs)
        env, device, _ = result
        sim = env.simulator
        selected = torch.tensor(observed, device=device, dtype=torch.long)
        feet = [sim.body_names.index(side + '_ankle_roll_link') for side in ['left', 'right']]
        term, = env.action_manager._term_instances.values()
        limits = sim.hard_dof_pos_limits
        all_stats.update(max=torch.zeros(env.num_envs, device=device),
                         joint=torch.zeros(env.num_envs, device=device, dtype=torch.long),
                         time=torch.zeros(env.num_envs, device=device),
                         steps=torch.zeros(env.num_envs, device=device, dtype=torch.long),
                         live=torch.ones(env.num_envs, device=device, dtype=torch.bool))
        defaults = env.default_dof_pos
        scale = term.action_scales
        ankle_mask = torch.tensor(['ankle_' in name for name in sim.dof_names], device=device)
        def effective_target(raw):
            if variant != 'ankle_target_clamp':
                return raw
            clipped = torch.minimum(torch.maximum(raw, limits[:, 0]), limits[:, 1])
            return torch.where(ankle_mask, clipped, raw)
        original_compute = term._compute_torques
        if variant == 'ankle_target_clamp':
            def clamped_compute(this, actions):
                target = effective_target(defaults + actions * scale)
                return original_compute((target - defaults) / scale)
            term._compute_torques = types.MethodType(clamped_compute, term)
        def values(tensor):
            return tensor.detach().cpu().numpy().tolist()
        metadata.update(variant=variant, observed_envs=observed, video_envs=video_ids,
                        physics_dt_s=float(env.sim_dt), control_dt_s=float(env.dt),
                        joint_names=list(sim.dof_names), body_names=list(sim.body_names),
                        hard_limits=values(limits), default_q=values(defaults[0]),
                        action_scales=values(scale), p_gains=values(term.p_gains),
                        d_gains=values(term.d_gains), torque_limits=values(env.torque_limits),
                        target_clamp_joints=[n for n in sim.dof_names if 'ankle_' in n] if variant == 'ankle_target_clamp' else [],
                        feet_body_indices=feet, video_fps=25,
                        video_scope=('instrumented native RGB rerun' if video_ids else 'RGB disabled; optional separate kinematic rendering'),
                        diagnostic_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest())
        original_physics = sim.simulate_at_each_physics_step
        def physics(this):
            original_physics()
            if not active[0]:
                return
            if counters['physics'] == 0 and terrain_ids:
                state = env.terrain_manager.get_state('locomotion_terrain')
                vertices = np.asarray(state.terrain.mesh.vertices)
                faces = np.asarray(state.terrain.mesh.faces)
                roots = this.robot_root_states.detach().cpu().numpy()
                for eid in terrain_ids:
                    center = roots[eid, :3]
                    inside = ((vertices[:, 0] >= center[0]-3) & (vertices[:, 0] <= center[0]+13)
                              & (np.abs(vertices[:, 1]-center[1]) <= 5))
                    kept_faces = faces[inside[faces].all(axis=1)]
                    used, inverse = np.unique(kept_faces.reshape(-1), return_inverse=True)
                    np.savez_compressed(output / ('terrain_env_%02d.npz' % eid),
                                        vertices=vertices[used], faces=inverse.reshape(-1, 3),
                                        world_origin=center)
            # Refresh observation tensors only; do not advance or reset physics.
            this.gym.refresh_actor_root_state_tensor(this.sim)
            this.gym.refresh_rigid_body_state_tensor(this.sim)
            this.gym.refresh_net_contact_force_tensor(this.sim)
            all_excess = torch.maximum(limits[:, 0]-this.dof_pos,
                                       this.dof_pos-limits[:, 1]).clamp_min(0)
            current_excess, current_joint = all_excess.max(dim=1)
            new_peak = all_stats['live'] & (current_excess > all_stats['max'])
            all_stats['max'][new_peak] = current_excess[new_peak]
            all_stats['joint'][new_peak] = current_joint[new_peak]
            all_stats['time'][new_peak] = (counters['physics']+1)*float(env.sim_dt)
            all_stats['steps'] += all_stats['live'].long()
            raw = defaults + term._actions_after_delay * scale
            effective = effective_target(raw)
            for key, tensor in [('q', this.dof_pos), ('dq', this.dof_vel),
                                ('tau', term.torques), ('target_raw', raw),
                                ('target_effective', effective), ('root', this.robot_root_states),
                                ('foot_contact', this.contact_forces[:, feet]),
                                ('foot_pose', this._rigid_body_state_reshaped[:, feet, :7])]:
                records[key].append(tensor[selected].clone())
            counters['physics'] += 1
        sim.simulate_at_each_physics_step = types.MethodType(physics, sim)
        if video_ids:
            props = gymapi.CameraProperties()
            props.width, props.height, props.horizontal_fov = 640, 360, 65.
            for eid in video_ids:
                handles = [sim.gym.create_camera_sensor(sim.envs[eid], props) for _ in range(2)]
                assert min(handles) >= 0, 'Native video camera creation failed'
                cameras[eid] = handles
                path = output / ('env_%02d_%s.mp4' % (eid, variant))
                writers[eid] = subprocess.Popen([
                    'ffmpeg', '-hide_banner', '-loglevel', 'error', '-y',
                    '-f', 'rawvideo', '-pix_fmt', 'rgb24', '-s', '1280x360', '-r', '25',
                    '-i', '-', '-an', '-c:v', 'libx264', '-preset', 'fast', '-crf', '23',
                    '-pix_fmt', 'yuv420p', '-movflags', '+faststart', str(path)], stdin=subprocess.PIPE)
        original_check = env._check_termination
        def check(this):
            original_check()
            if not active[0]:
                return
            all_stats['live'] &= ~this.reset_buf.bool()
            control = counters['control']
            if video_ids and control % 2 == 0:
                import cv2
                root = sim.robot_root_states.detach().cpu().numpy()
                for eid, handles in cameras.items():
                    xyz = root[eid, :3]
                    target = gymapi.Vec3(float(xyz[0]), float(xyz[1]), float(xyz[2] - .2))
                    for handle, offset in zip(handles, [(-1.0, -2.5, 1.0), (-2.5, .5, 1.0)]):
                        position = gymapi.Vec3(*[float(v) for v in xyz + np.array(offset)])
                        sim.gym.set_camera_location(handle, sim.envs[eid], position, target)
                sim.gym.fetch_results(sim.sim, True)
                sim.gym.step_graphics(sim.sim)
                sim.gym.render_all_camera_sensors(sim.sim)
                for eid, handles in cameras.items():
                    frames = []
                    for handle in handles:
                        image = sim.gym.get_camera_image(sim.sim, sim.envs[eid], handle, gymapi.IMAGE_COLOR)
                        frames.append(np.asarray(image, dtype=np.uint8).reshape(360, 640, 4)[:, :, :3].copy())
                    frame = np.concatenate(frames, axis=1)
                    q = sim.dof_pos[eid]
                    excess = torch.maximum(limits[:, 0] - q, q - limits[:, 1]).clamp_min(0)
                    j = int(excess.argmax())
                    text = '%s %s env=%d t=%.2fs  max_excess=%.2fdeg %s' % (
                        remaining[remaining.index('--terrain')+1], variant, eid,
                        (control+1)*float(env.dt), float(excess[j])*180/np.pi, sim.dof_names[j])
                    cv2.rectangle(frame, (0, 0), (1280, 32), (15, 15, 15), -1)
                    cv2.putText(frame, text, (8, 22), cv2.FONT_HERSHEY_SIMPLEX, .48,
                                (255, 220, 100), 1, cv2.LINE_AA)
                    writers[eid].stdin.write(np.ascontiguousarray(frame).tobytes())
                counters['video_frames'] += 1
            counters['control'] += 1
        env._check_termination = types.MethodType(check, env)
        original_step = env.step
        step_calls = [0]
        def step(this, *step_args, **step_kwargs):
            # reset_all() performs one zero-action settling step before the
            # screening clock starts. Exclude it from diagnostic timestamps.
            active[0] = step_calls[0] > 0
            value = original_step(*step_args, **step_kwargs)
            step_calls[0] += 1
            return value
        env.step = types.MethodType(step, env)
        return result
    sim_utils.setup_simulation_environment = setup
    sys.argv = [sys.argv[0]] + remaining
    completed = False
    try:
        screening.main()
        completed = True
    finally:
        encoder_status = {}
        for eid, writer in writers.items():
            writer.stdin.close()
            encoder_status[str(eid)] = writer.wait(timeout=30)
        if records['q']:
            arrays = {k: torch.stack(v).cpu().numpy() for k, v in records.items()}
            arrays['time'] = (np.arange(len(records['q'])) + 1) * metadata['physics_dt_s']
            np.savez_compressed(output / 'physics_diagnostics.npz', **arrays)
        metadata.update(completed=completed, counters=counters, encoder_status=encoder_status,
                        sampling='post-physics q/dq/contact/root with pre-physics applied PD torque; no reset before capture')
        if all_stats:
            metadata['all_env_physics_statistics'] = {
                key: value.detach().cpu().numpy().tolist() for key, value in all_stats.items() if key != 'live'}
        (output / 'diagnostic_metadata.json').write_text(json.dumps(metadata, indent=2, allow_nan=False))
    if any(encoder_status.values()):
        raise RuntimeError('Video encoding failed: ' + str(encoder_status))


if __name__ == '__main__':
    main()
