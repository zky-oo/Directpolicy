"""Benchmark WarpDepthCamera + CPU PhysX tensor readout scaling on 1x RTX 3090 (N=4,16,32,48,64)."""
from __future__ import annotations

import argparse
from dataclasses import replace
import json
import math
from pathlib import Path
import subprocess
import sys
import time
import types

import isaacgym  # must precede torch
import numpy as np
import torch


def run_worker(args: argparse.Namespace) -> None:
    for p in (
        '/data/g1_stairs_work/g1_waist_d455_20261201',
        '/data/g1_stairs_work/ref_runtime/reference/teacher_screening',
        '/data/g1_stairs_work/ref_runtime/reference/teacher_recording_v2',
        '/data/g1_stairs_work/ref_runtime',
        '/data/g1_stairs_work/ref_runtime/thirdparty/holosoma/src/holosoma',
    ):
        if p not in sys.path:
            sys.path.insert(0, p)

    import screen_teachers as core
    from waist_camera import CAMERA, CAMERA_POSE_SHA, HFOV, mask_d455, patch_d455_depth_bank
    from substep_delay import install_substep_delay
    from recording_math import URDFFK
    from recording_sensors import Contacts
    import warp as wp
    from holosoma.utils.sim_utils import setup_simulation_environment, setup_simulator_imports

    install_substep_delay(4, audit_recording=False)
    patch_d455_depth_bank()
    from recording_sensors import DepthBank

    ckpt_path = Path('/data/g1_stairs_work/multiskill_20261206/teachers/accepted/stairs_up.pt')
    ckpt = torch.load(ckpt_path, map_location='cpu', weights_only=True)
    ns = argparse.Namespace(
        repo=Path('/data/g1_stairs_work/ref_runtime'),
        terrain='stairs_up',
        num_envs=args.num_envs,
        seed=20261206,
        seconds=args.steps * 0.02,
        vx=0.45,
        friction_static=1.0,
        friction_dynamic=1.0,
    )
    cfg = core.add_clean_camera(core.configure(ckpt, ns))
    from rpl_training.config_values.camera import _g1_dynamic_meshes
    camera_term = cfg.camera.terms['warp_depth']
    params = dict(camera_term.params)
    poses = dict(params['poses'])
    poses['front_depth'] = replace(
        poses['front_depth'],
        camera_body_link=CAMERA['body_link'],
        camera_offset=CAMERA['xyz_m'],
        camera_rotation=CAMERA['rpy_deg'],
    )
    params.update(
        poses=poses,
        dynamic_meshes=dict(_g1_dynamic_meshes),
        ray_cast_width=240,
        ray_cast_height=135,
        pose_randomization={
            'enable': True,
            'translation_min': [-0.010] * 3,
            'translation_max': [0.010] * 3,
            'rotation_min_deg': [-1.5] * 3,
            'rotation_max_deg': [1.5] * 3,
        },
        fov_randomization={'enable': False},
    )
    cfg = replace(cfg, camera=replace(cfg.camera, terms={'warp_depth': replace(camera_term, params=params)}))
    setup_simulator_imports(cfg)
    from holosoma.agents.modules.module_utils import setup_ppo_actor_module
    from holosoma.managers.camera.terms.warp_depth import WarpDepthCamera
    from holosoma.simulator.isaacgym.isaacgym import IsaacGym
    from holosoma.utils.rotations import quat_apply, quat_mul

    camera_init = WarpDepthCamera.__init__
    camera_setup = WarpDepthCamera.setup

    class CameraEnvProxy:
        device = 'cuda:0'

        def __init__(self, env):
            self.real = env

        def __getattr__(self, key):
            return getattr(self.real, key)

    def gpu_camera_init(this, config, env):
        camera_init(this, config, CameraEnvProxy(env))

    def gpu_camera_setup(this):
        camera_setup(this)
        mesh = this.env.terrain_manager.get_state('locomotion_terrain').terrain.mesh
        points = wp.array(np.asarray(mesh.vertices, dtype=np.float32), dtype=wp.vec3, device='cuda:0')
        indices = wp.array(np.asarray(mesh.faces, dtype=np.int32).reshape(-1), dtype=wp.int32, device='cuda:0')
        this._terrain_wp_mesh = wp.Mesh(points=points, indices=indices)
        this._terrain_mesh_id = this._terrain_wp_mesh.id

    def gpu_camera_step(this):
        sim = this.env.simulator
        positions = sim._rigid_body_pos.to('cuda:0')
        quaternions = sim._rigid_body_rot.to('cuda:0')
        for s, index in enumerate(this._body_indices):
            this._global_pos[:, s] = quat_apply(quaternions[:, index], this._local_pos_list[s], w_last=True) + positions[:, index]
            local = quat_mul(this._local_quat_list[s], this._frame_quat, w_last=True)
            this._global_quat[:, s] = quat_mul(quaternions[:, index], local, w_last=True)
        if this._use_dynamic_meshes:
            this._dyna_body_pos[:] = positions[:, this._dyna_body_idx_tensor]
            this._dyna_body_quat[:] = quaternions[:, this._dyna_body_idx_tensor]

    WarpDepthCamera.__init__ = gpu_camera_init
    WarpDepthCamera.setup = gpu_camera_setup
    WarpDepthCamera.step = gpu_camera_step

    parse_original = IsaacGym._parse_sim_params
    setup_original = IsaacGym.setup

    def parse(this):
        p = parse_original(this)
        p.use_gpu_pipeline = False
        p.physx.use_gpu = True
        return p

    def setup(this):
        this.sim_device = 'cuda:0'
        setup_original(this)
        this.sim_device = 'cpu'

    IsaacGym._parse_sim_params = parse
    IsaacGym.setup = setup

    t0 = time.time()
    env, _, _ = setup_simulation_environment(cfg, 'cpu')
    torch.cuda.init()
    torch.cuda.reset_peak_memory_stats(0)
    t_setup = time.time() - t0
    sim = env.simulator
    term, = env.action_manager._term_instances.values()
    term.p_gains[[4, 10]] = 45.0

    terrain = env.terrain_manager.get_state('locomotion_terrain')
    n = args.num_envs
    terrain._terrain_levels[:] = torch.tensor([2 + (i % 7) for i in range(n)])
    terrain._terrain_types[:] = torch.arange(n) % max(1, cfg.terrain.terrain_term.num_cols)
    terrain.refresh_env_origins()

    env.set_is_evaluating()
    env.command_manager.commands.zero_()
    env.command_manager.commands[:, 0] = 0.45
    env.command_manager.commands[:, 4] = 1.0
    env.reset_all()
    env._compute_observations()
    obs = env.obs_buf_dict

    actors = {}
    actor_cfg = {}
    for key, dim in (('lower_body', 15), ('upper_body', 14)):
        acfg = getattr(cfg.algo.config.module_dict, 'actor_' + key)
        actor_cfg[key] = acfg
        histories = {k: cfg.observation.groups[k].history_length for k in acfg.input_dim}
        actor = setup_ppo_actor_module(env.observation_manager.get_obs_dims(), acfg, dim, 0.8 if dim == 15 else 0.6, 'cpu', histories)
        actor.load_state_dict(ckpt['actor_model_state_dict'][key], strict=True)
        actors[key] = actor.eval()

    camera = env.camera_manager.get_state('warp_depth')
    fk = URDFFK('/data/g1_stairs_work/ref_runtime/thirdparty/holosoma/src/holosoma/holosoma/data/robots/g1/g1_29dof_rev_1_0.urdf', sim.dof_names)
    contacts = Contacts(sim, fk)
    bank = DepthBank(n, 20261206 + 9000, rectangular_occlusion=False)
    baseline_m = np.full(n, 0.095, dtype=np.float32)
    live = np.ones(n, dtype=bool)
    phase = [0]
    tick = [0]

    def capture(when):
        camera.step()
        torch.cuda.synchronize()
        camera.capture()
        wp.synchronize_device('cuda:0')
        fov = np.full(n, math.radians(HFOV))
        raw = camera.depth_buffer[:, 0].detach().cpu().numpy().copy()
        masked = mask_d455(raw, baseline_m=baseline_m)
        bank.add(masked, when, camera._global_pos[:, 0].detach().cpu().numpy().copy(), camera._global_quat[:, 0].detach().cpu().numpy().copy(), fov, live)

    def render_manager(this):
        this.camera_rendered = False
        camera.camera_rendered = False
        phase[0] += 30
        if phase[0] >= 50:
            phase[0] -= 50
            capture((tick[0] + 1) * 0.02)

    env.camera_manager.render_cameras = types.MethodType(render_manager, env.camera_manager)
    capture(0.0)

    t1 = time.time()
    with torch.inference_mode():
        for step in range(args.steps):
            tick[0] = step
            env.command_manager.commands.zero_()
            env.command_manager.commands[:, 0] = 0.45
            env.command_manager.commands[:, 4] = 1.0
            acts = []
            for key in ('lower_body', 'upper_body'):
                packed = torch.cat([obs[k] for k in actor_cfg[key].input_dim], dim=1)
                acts.append(actors[key].act_inference({'actor_obs': packed}))
            action = torch.cat(acts, dim=1)
            obs, _, _, _ = env.step({'actions': action})
            _ = contacts.read()
    t_roll = time.time() - t1

    valids = np.array([np.mean(bank.data[i]['depth_valid']) for i in range(n)])
    depths = np.concatenate([np.asarray(bank.data[i]['depth']) for i in range(n)], axis=0)
    v_masks = np.concatenate([np.asarray(bank.data[i]['depth_valid']) for i in range(n)], axis=0)
    fill_ok = bool(np.all(depths[v_masks == 0] == 2000))
    nvsmi = subprocess.check_output(['nvidia-smi', '-i', '0', '--query-gpu=memory.used', '--format=csv,noheader,nounits'], text=True).strip()
    res = {
        'gpu0_nvsmi_used_mib': int(nvsmi),
        'num_envs': n,
        'steps': args.steps,
        'setup_s': round(t_setup, 2),
        'rollout_s': round(t_roll, 2),
        'steps_per_s': round(args.steps / t_roll, 2),
        'env_steps_per_s': round((n * args.steps) / t_roll, 1),
        'peak_torch_mib': round(torch.cuda.max_memory_allocated(0) / (1024 ** 2), 1),
        'depth_valid_mean': round(float(valids.mean()), 4),
        'fill_2000_ok': fill_ok,
        'camera_sha': CAMERA_POSE_SHA,
    }
    print(json.dumps(res))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument('--worker', action='store_true')
    ap.add_argument('--num-envs', type=int, default=16)
    ap.add_argument('--steps', type=int, default=200)
    ap.add_argument('--sizes', default='4,16,32,48,64')
    args = ap.parse_args()
    if args.worker:
        run_worker(args)
        return
    results = []
    for s in [int(x) for x in args.sizes.split(',')]:
        cmd = [sys.executable, __file__, '--worker', '--num-envs', str(s), '--steps', str(args.steps)]
        p = subprocess.run(cmd, capture_output=True, text=True)
        if p.returncode != 0:
            results.append({'num_envs': s, 'error': p.stderr[-400:]})
        else:
            line = [ln for ln in p.stdout.splitlines() if ln.strip().startswith('{')][-1]
            results.append(json.loads(line))
        print(json.dumps(results[-1]), flush=True)
    Path('/data/g1_stairs_work/multiskill_20261206/evals/depth_scale_bench.json').write_text(json.dumps(results, indent=2))


if __name__ == '__main__':
    main()
