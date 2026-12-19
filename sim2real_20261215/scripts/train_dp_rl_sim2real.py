"""Two-stage Privileged-Critic Diffusion-RL post-training for PointMapCommandCFGDenoiser.

Stage 1 (warmup): Freeze DirectPolicy Actor, train small (<500K params) 3-layer MLP PrivilegedCritic
on Holosoma's native privileged observations (critic_state_obs + noise-free height_scan + delay)
and native env rewards until Explained Variance > 0.85 and Value Loss stabilizes.

Stage 2 (rl): Unfreeze Actor with differentiable 2-step DDIM-PPO, 4-step chunk KL anchor to the
frozen r4 reference policy, offline BC + null-command anchor, and adaptive KL early-stop.
All privileged critic weights are excluded from exported Actor checkpoints (zero deployment cost).
"""
from __future__ import annotations

import argparse
from collections import deque
import copy
from dataclasses import replace
import json
import math
import os
from pathlib import Path
import sys
import time
import types

for _p in (
    '/data/g1_stairs_work/multiskill_20261206/scripts',
    '/data/g1_stairs_work/g1_waist_heightmap_20261201/plan_b_pointmap',
    '/data/g1_stairs_work/g1_waist_heightmap_20261201',
    '/data/g1_stairs_work/g1_waist_d455_20261201',
    '/data/g1_stairs_work/g1_reference_continuity_20261121/src',
    '/data/g1_stairs_work/g1_reference_continuity_20261121/train',
    '/data/g1_stairs_work/g1_reference_continuity_20261121/eval',
    '/data/g1_stairs_work/g1_head_stairs_20261127',
    '/data/g1_stairs_work/ref_runtime/reference/teacher_screening',
    '/data/g1_stairs_work/ref_runtime/reference/teacher_recording_v2',
    '/data/g1_stairs_work/ref_runtime/reference',
    '/data/g1_stairs_work/ref_runtime',
    '/data/g1_stairs_work/ref_runtime/thirdparty/holosoma/src/holosoma',
):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import screen_teachers as core  # noqa: E402 - IsaacGym must precede torch
import numpy as np
import torch
import torch.distributed as dist
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader

from collect_multiskill_depth import assign_exclusive_tiles, build_flat_schedule, build_obstacle_schedule
from eval_multiskill_dp import ARM_CLAMP_RAD, RATE_LIMIT_RAD, REF_POSE_JSON, STAND_JSON, TEACHER_REF, URDF_PATH, install_eval_delay, npcopy
from foothold_loss import FootholdLoss
from g1_noise import training_noise
from pointmap_cmdcfg import TwoPassPointMapCmdCFG, load_pointmap_cmdcfg_policy
from pointmap_student_runtime import NORM_PATH, OnlineSparsePointMaps, PointMapStudentAdapter, run_standing_probe
from policy import ACTION_DIM, CONTINUOUS_DIM, HISTORY, HORIZON, POLICY_FORMAT, UPPER_REFERENCE_DIM, losses
from recording_math import ContactVelocityEstimator, URDFFK, quaternion_matrix, rotate
from recording_sensors import Contacts
from reference_control import NEW_PLAN_WEIGHT, OVERLAP_STEPS, fuse_actions
from train_dp_ddp import FOOT_WEIGHTS, LossAdapter, MultiSkillPointMapDataset, build_pointmaps_on_gpu, check_disk, collate_pairs, gate4b, move, balanced_batch_sampler
from waist_camera import CAMERA, HFOV, mask_d455, patch_d455_depth_bank
from wave2_presets import install_wave2_terrains

DEFAULT_PROBE_H5 = Path('/data/g1_stairs_work/g1_waist_d455_20261201/flat_clean_81301/episode_000.h5')
DEFAULT_BASE_INDEX = Path('/data/g1_stairs_work/multiskill_20261206/datasets/phase2_raw/dataset_index.json')
DEFAULT_EXTRA_INDEX = Path('/data/g1_stairs_work/multiskill_20261206/datasets/dagger_r5/extra_merged_r5_index.json')

MIXED_TERRAIN_GRID_PROPORTIONS = {
    'stairs_down': 0.22,
    'stairs_up': 0.18,
    'flat': 0.14,
    'low_platforms': 0.14,
    'stepping_stones_columns': 0.14,
    'slopes': 0.09,
    'gap': 0.09,
}

MIXED_TERRAIN_PROBS = dict(MIXED_TERRAIN_GRID_PROPORTIONS)

DEFAULT_SKILL_WEIGHTS = dict(MIXED_TERRAIN_GRID_PROPORTIONS)

OFFLINE_ANCHOR_SKILL_WEIGHTS = dict(DEFAULT_SKILL_WEIGHTS)


class RunningMeanStd(nn.Module):
    """Online observation normalizer with DDP synchronization."""

    def __init__(self, shape: int, eps: float = 1e-4):
        super().__init__()
        self.register_buffer('mean', torch.zeros(shape, dtype=torch.float32))
        self.register_buffer('var', torch.ones(shape, dtype=torch.float32))
        self.register_buffer('count', torch.tensor(eps, dtype=torch.float64))

    @torch.no_grad()
    def update(self, x: torch.Tensor, world_size: int = 1) -> None:
        x_f = x.detach().float()
        if world_size > 1:
            local_n = torch.tensor(float(x_f.shape[0]), device=x_f.device, dtype=torch.float64)
            local_sum = x_f.sum(dim=0, dtype=torch.float64)
            local_sq = (x_f * x_f).sum(dim=0, dtype=torch.float64)
            dist.all_reduce(local_n, op=dist.ReduceOp.SUM)
            dist.all_reduce(local_sum, op=dist.ReduceOp.SUM)
            dist.all_reduce(local_sq, op=dist.ReduceOp.SUM)
            batch_count = float(local_n.item())
            if batch_count < 1.0:
                return
            batch_mean = (local_sum / batch_count).float()
            batch_var = torch.clamp((local_sq / batch_count) - batch_mean.double().square(), min=1e-6).float()
        else:
            batch_count = float(x_f.shape[0])
            if batch_count < 1.0:
                return
            batch_mean = x_f.mean(dim=0)
            batch_var = x_f.var(dim=0, unbiased=False).clamp(min=1e-6)

        delta = batch_mean - self.mean
        tot_count = float(self.count.item()) + batch_count
        new_mean = self.mean + delta * (batch_count / tot_count)
        m_a = self.var * float(self.count.item())
        m_b = batch_var * batch_count
        m2 = m_a + m_b + delta.square() * (float(self.count.item()) * batch_count / tot_count)
        self.mean.copy_(new_mean)
        self.var.copy_((m2 / tot_count).clamp(min=1e-6))
        self.count.fill_(tot_count)

    def normalize(self, x: torch.Tensor) -> torch.Tensor:
        return torch.clamp((x.float() - self.mean) / torch.sqrt(self.var + 1e-6), -10.0, 10.0)


class PrivilegedCritic(nn.Module):
    """Small (<500K params) 3-hidden-layer MLP reading simulator privileged state + noise-free height_scan."""

    def __init__(self, in_dim: int):
        super().__init__()
        self.in_dim = int(in_dim)
        h0 = 512 if self.in_dim <= 680 else 384
        dims = (h0, 256, 128)
        self.rms = RunningMeanStd(self.in_dim)
        self.net = nn.Sequential(
            nn.Linear(self.in_dim, dims[0]),
            nn.LayerNorm(dims[0]),
            nn.ELU(),
            nn.Linear(dims[0], dims[1]),
            nn.LayerNorm(dims[1]),
            nn.ELU(),
            nn.Linear(dims[1], dims[2]),
            nn.LayerNorm(dims[2]),
            nn.ELU(),
            nn.Linear(dims[2], 1),
        )
        for m in self.net.modules():
            if isinstance(m, nn.Linear):
                nn.init.orthogonal_(m.weight, gain=math.sqrt(2.0))
                nn.init.zeros_(m.bias)
        nn.init.orthogonal_(self.net[-1].weight, gain=1.0)
        nn.init.zeros_(self.net[-1].bias)
        self.dims = dims

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(self.rms.normalize(x)).squeeze(-1)


def ddp_mean_scalar(val: float, device: torch.device, world_size: int) -> float:
    if world_size <= 1:
        return float(val)
    t = torch.tensor([float(val)], device=device, dtype=torch.float64)
    dist.all_reduce(t, op=dist.ReduceOp.SUM)
    return float((t / world_size).item())


def ddp_allreduce_grads(module: nn.Module, world_size: int) -> None:
    if world_size <= 1:
        return
    for p in module.parameters():
        if p.grad is not None:
            dist.all_reduce(p.grad, op=dist.ReduceOp.SUM)
            p.grad.div_(world_size)


def compute_explained_variance(y_pred: torch.Tensor, y_true: torch.Tensor, device: torch.device, world_size: int) -> float:
    pred = y_pred.detach().double()
    true = y_true.detach().double()
    diff = true - pred
    if world_size > 1:
        stats = torch.tensor([
            float(true.numel()),
            float(true.sum().item()),
            float((true * true).sum().item()),
            float(diff.sum().item()),
            float((diff * diff).sum().item()),
        ], device=device, dtype=torch.float64)
        dist.all_reduce(stats, op=dist.ReduceOp.SUM)
        n = max(1.0, float(stats[0].item()))
        var_y = max(0.0, float(stats[2].item()) / n - (float(stats[1].item()) / n) ** 2)
        var_d = max(0.0, float(stats[4].item()) / n - (float(stats[3].item()) / n) ** 2)
    else:
        n = max(1.0, float(true.numel()))
        var_y = max(0.0, float(true.var(unbiased=False).item()))
        var_d = max(0.0, float(diff.var(unbiased=False).item()))
    if var_y < 1e-8:
        return 0.0
    return float(1.0 - var_d / (var_y + 1e-8))


class RLPointMapEnv:
    """Locked-contract 50 Hz Holosoma rollout env with 30 Hz Warp D455 depth, causal sparse pointmaps, and privileged obs."""

    def __init__(
        self,
        *,
        num_envs: int,
        seed: int,
        local_rank: int,
        normalizer_path: Path = NORM_PATH,
        seconds: float = 14.5,
        noisy_depth: bool = True,
        friction_static: float = 1.0,
        friction_dynamic: float = 1.0,
    ):
        self.n = int(num_envs)
        self.seed = int(seed)
        self.local_rank = int(local_rank)
        self.dev_str = f'cuda:{self.local_rank}'
        self.device = torch.device(self.dev_str)
        self.seconds = float(seconds)
        self.noisy_depth = bool(noisy_depth)

        install_wave2_terrains()
        install_eval_delay()
        patch_d455_depth_bank()
        from recording_sensors import DepthBank

        ckpt_ref = torch.load(TEACHER_REF, map_location='cpu', weights_only=True)
        ns = argparse.Namespace(
            repo=Path('/data/g1_stairs_work/ref_runtime'),
            terrain='stairs_up',
            num_envs=self.n,
            seed=self.seed,
            seconds=self.seconds,
            vx=0.5,
            friction_static=friction_static,
            friction_dynamic=friction_dynamic,
        )
        cfg = core.add_clean_camera(core.configure(ckpt_ref, ns))
        tt = cfg.terrain.terrain_term
        new_tt = replace(
            tt,
            num_rows=10,
            num_cols=15,
            curriculum=True,
            spacing_size=1.0,
            gap_size_max=0.60,
            gap_depth_range=[0.4, 1.0],
            raw_base_height_terrain_mask=['gap', 'stepping_stones_columns'],
            terrain_config=dict(MIXED_TERRAIN_GRID_PROPORTIONS),
            spawn=replace(tt.spawn, xy_offset_range=0.05, xy_offset_terrain_mask=[]),
        )

        from rpl_training.config_values.camera import _g1_dynamic_meshes
        cam_term = cfg.camera.terms['warp_depth']
        params = dict(cam_term.params)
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
                'translation_min': [-0.012, -0.012, -0.015],
                'translation_max': [0.012, 0.012, 0.015],
                'rotation_min_deg': [-1.5, -2.0, -1.5],
                'rotation_max_deg': [1.5, 2.0, 1.5],
            },
            fov_randomization={'enable': False},
        )
        from rpl_training.config_values.randomization import g1_29dof_falcon_hm_randomization as base_dr
        def _wp_dr(term, **kw):
            return replace(term, params={**term.params, **kw})
        dr_setup = dict(base_dr.setup_terms)
        dr_setup['randomize_friction_startup'] = _wp_dr(dr_setup['randomize_friction_startup'], enabled=True, friction_range=[0.45, 1.15])
        dr_setup['mass_randomizer'] = _wp_dr(dr_setup['mass_randomizer'], enable_link_mass=True, link_mass_range=[0.88, 1.15], enable_base_mass=True, added_mass_range=[-0.5, 3.5], base_mass_body_name=None)
        dr_setup['randomize_base_com_startup'] = _wp_dr(dr_setup['randomize_base_com_startup'], enabled=True, base_com_range={'x': [-0.020, 0.045], 'y': [-0.030, 0.030], 'z': [-0.030, 0.040]})
        dr_setup['actuator_randomizer_state'] = _wp_dr(dr_setup['actuator_randomizer_state'], enable_pd_gain=True, kp_range=[0.88, 1.12], kd_range=[0.85, 1.15], enable_rfi_lim=True, rfi_lim_range=[0.5, 1.0])
        dr_setup['setup_torque_rfi'] = _wp_dr(dr_setup['setup_torque_rfi'], enabled=True, rfi_lim=0.04)
        dr_setup['setup_dof_pos_bias'] = _wp_dr(dr_setup['setup_dof_pos_bias'], enabled=False)
        dr_setup['push_randomizer_state'] = _wp_dr(dr_setup['push_randomizer_state'], enabled=False, push_interval_s=[6, 11], max_push_vel=[0.20, 0.20])
        dr_setup['setup_action_delay_buffers'] = _wp_dr(dr_setup['setup_action_delay_buffers'], enabled=False, ctrl_delay_step_range=[0, 0])
        dr_setup['height_measurements_xy_offset'] = _wp_dr(dr_setup['height_measurements_xy_offset'], enabled=False)
        dr_reset = {k: v for k, v in base_dr.reset_terms.items() if k not in ('randomize_dof_state', 'randomize_action_delay', 'height_measurements_xy_offset')}
        dr_step = dict(base_dr.step_terms)
        dr_cfg = replace(base_dr, setup_terms=dr_setup, reset_terms=dr_reset, step_terms=dr_step)

        rew_terms = dict(cfg.reward.terms)
        if 'penalty_stumble' in rew_terms:
            st_p = dict(rew_terms['penalty_stumble'].params)
            masks = list(st_p.get('terrain_type_mask') or [])
            for _lp in ('low_platforms', 'low_platforms_single'):
                if _lp not in masks:
                    masks.append(_lp)
            st_p['terrain_type_mask'] = masks
            rew_terms['penalty_stumble'] = replace(rew_terms['penalty_stumble'], params=st_p)

        engine = replace(cfg.simulator.config.sim, fps=500, control_decimation=10)
        cfg = replace(
            cfg,
            simulator=replace(cfg.simulator, config=replace(cfg.simulator.config, sim=engine)),
            terrain=replace(cfg.terrain, terrain_term=new_tt),
            camera=replace(cfg.camera, terms={'warp_depth': replace(cam_term, params=params)}),
            randomization=dr_cfg,
            reward=replace(cfg.reward, terms=rew_terms),
        )

        from holosoma.utils.sim_utils import setup_simulation_environment, setup_simulator_imports
        setup_simulator_imports(cfg)
        import warp as wp
        from holosoma.managers.camera.terms.warp_depth import WarpDepthCamera
        from holosoma.simulator.isaacgym.isaacgym import IsaacGym
        from holosoma.utils.rotations import quat_apply, quat_mul

        self._wp = wp
        dev_str = self.dev_str
        camera_init = WarpDepthCamera.__init__
        camera_setup = WarpDepthCamera.setup

        class CameraEnvProxy:
            device = dev_str

            def __init__(self, env):
                self.real = env

            def __getattr__(self, key):
                return getattr(self.real, key)

        def gpu_camera_init(this, config, env):
            camera_init(this, config, CameraEnvProxy(env))

        def gpu_camera_setup(this):
            camera_setup(this)
            mesh = this.env.terrain_manager.get_state('locomotion_terrain').terrain.mesh
            points = wp.array(np.asarray(mesh.vertices, dtype=np.float32), dtype=wp.vec3, device=dev_str)
            indices = wp.array(np.asarray(mesh.faces, dtype=np.int32).reshape(-1), dtype=wp.int32, device=dev_str)
            this._terrain_wp_mesh = wp.Mesh(points=points, indices=indices)
            this._terrain_mesh_id = this._terrain_wp_mesh.id

        def gpu_camera_step(this):
            sim = this.env.simulator
            positions = sim._rigid_body_pos.to(dev_str)
            quaternions = sim._rigid_body_rot.to(dev_str)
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
            this.sim_device = dev_str
            setup_original(this)
            this.sim_device = 'cpu'

        IsaacGym._parse_sim_params = parse
        IsaacGym.setup = setup

        env, _, _ = setup_simulation_environment(cfg, 'cpu')
        self.env = env
        self.sim = env.simulator
        self.term, = env.action_manager._term_instances.values()
        assert [self.sim.dof_names[i] for i in (4, 10)] == ['left_ankle_pitch_joint', 'right_ankle_pitch_joint']
        self.term.p_gains[[4, 10]] = 45.0
        self.dt = float(env.dt)
        assert abs(self.dt - 0.02) < 1e-6 and abs(float(env.sim_dt) - 0.002) < 1e-6
        self.max_ep_steps = int(round(self.seconds / self.dt))

        # Disable Holosoma's own command manager step so our schedules drive commands cleanly
        env.command_manager.step = types.MethodType(lambda this, *a, **kw: None, env.command_manager)

        # Assign envs proportionally across all 7 terrain types using terrain_type_grid
        terrain = env.terrain_manager.get_state('locomotion_terrain')
        self.terrain = terrain
        type_names = list(terrain.terrain_type_names)
        grid = np.asarray(terrain._terrain_type_grid.cpu().numpy() if hasattr(terrain, '_terrain_type_grid') else terrain.terrain.terrain_type_grid)
        cells_by_name = {name: [] for name in type_names}
        for r in range(grid.shape[0]):
            for c in range(grid.shape[1]):
                cells_by_name[type_names[int(grid[r, c])]].append((r, c))
        for _tn in MIXED_TERRAIN_PROBS:
            assert len(cells_by_name.get(_tn, [])) > 0, (
                f'Missing terrain columns for {_tn}; counts={{k: len(v) for k, v in cells_by_name.items()}}'
            )

        rng = np.random.default_rng(self.seed + 77)
        target_names = list(MIXED_TERRAIN_PROBS.keys())
        target_p = np.array([MIXED_TERRAIN_PROBS[k] for k in target_names], dtype=np.float64)
        target_p /= target_p.sum()
        self.env_terrain_name = []
        levels = np.zeros(self.n, dtype=np.int64)
        cols = np.zeros(self.n, dtype=np.int64)
        for eid in range(self.n):
            tname = target_names[int(rng.choice(len(target_names), p=target_p))]
            cands = cells_by_name.get(tname, [])
            if not cands:
                r, c = int(rng.integers(0, grid.shape[0])), int(rng.integers(0, grid.shape[1]))
                tname = type_names[int(grid[r, c])]
            else:
                if tname == 'stepping_stones_columns':
                    sub = [rc for rc in cands if 1 <= rc[0] <= 6]
                elif tname == 'flat':
                    sub = cands
                else:
                    sub = [rc for rc in cands if 2 <= rc[0] <= 8]
                pool = sub if sub else cands
                r, c = pool[eid % len(pool)] if len(pool) >= 4 else pool[int(rng.integers(0, len(pool)))]
            levels[eid] = r
            cols[eid] = c
            self.env_terrain_name.append(tname)

        terrain._terrain_levels[:] = torch.as_tensor(levels, dtype=terrain._terrain_levels.dtype)
        terrain._terrain_types[:] = torch.as_tensor(cols, dtype=terrain._terrain_types.dtype)
        terrain.refresh_env_origins()
        if getattr(terrain, '_raw_base_height_mask', None) is not None:
            raw_idxs = [type_names.index(n) for n in ('gap', 'stepping_stones_columns') if n in type_names]
            if raw_idxs:
                allowed = torch.tensor(raw_idxs, device=terrain.terrain_type_idx.device, dtype=torch.long)
                terrain._raw_base_height_mask = torch.isin(terrain.terrain_type_idx, allowed)

        # Friction randomized by DR setup_terms (friction_range=[0.45, 1.25])

        self.ref_upper = np.asarray(json.loads(REF_POSE_JSON.read_text())['pose_rad'], dtype=np.float32)
        self.stand_q = np.asarray(json.loads(STAND_JSON.read_text())['stand_q'], dtype=np.float32)
        self.stand = self.stand_q.copy()
        self.stand[15:] = self.ref_upper
        self.stand_t = torch.as_tensor(self.stand, dtype=torch.float32, device='cpu')

        self.limits = npcopy(self.sim.hard_dof_pos_limits)
        self.defaults = npcopy(env.default_dof_pos)
        if self.defaults.shape[0] == 1:
            self.defaults = np.repeat(self.defaults, self.n, axis=0)
        self.scales = npcopy(self.term.action_scales)
        self.defaults_t = torch.as_tensor(self.defaults, dtype=torch.float32, device=self.device)
        self.scales_t = torch.as_tensor(self.scales, dtype=torch.float32, device=self.device)
        self.limits_lo_t = torch.as_tensor(self.limits[:, 0] + 0.025, dtype=torch.float32, device=self.device)
        self.limits_hi_t = torch.as_tensor(self.limits[:, 1] - 0.025, dtype=torch.float32, device=self.device)
        ref_t = torch.as_tensor(self.ref_upper, dtype=torch.float32, device=self.device)
        self.arm_lo_t = torch.maximum(self.limits_lo_t[15:], ref_t - ARM_CLAMP_RAD)
        self.arm_hi_t = torch.minimum(self.limits_hi_t[15:], ref_t + ARM_CLAMP_RAD)

        # Latency curriculum: ring supports up to 28 physics ticks (56 ms @ 500 Hz), normalized by / 22.5 (45 ms)
        self.max_delay = 28
        self.curriculum_level = 0
        self.delay_curriculum = (10, 15, 15, 0.0)  # Level 0: 20-30 ms
        self.delay_ticks = torch.full((self.n,), 12, dtype=torch.long, device=self.term.env.device)
        self.delay_norm_t = torch.zeros((self.n, 1), dtype=torch.float32, device=self.device)
        self._sample_delay_ticks(np.arange(self.n, dtype=np.int64), rng=rng)

        h_lo_cpu = torch.as_tensor(self.limits[:, 0] + 0.025, dtype=torch.float32, device=self.term.env.device)
        h_hi_cpu = torch.as_tensor(self.limits[:, 1] - 0.025, dtype=torch.float32, device=self.term.env.device)
        ref_cpu = torch.as_tensor(self.ref_upper, dtype=torch.float32, device=self.term.env.device)
        h_lo_cpu[15:] = torch.maximum(h_lo_cpu[15:], ref_cpu - ARM_CLAMP_RAD)
        h_hi_cpu[15:] = torch.minimum(h_hi_cpu[15:], ref_cpu + ARM_CLAMP_RAD)
        h_standing = self.stand_t.unsqueeze(0).expand(self.n, -1).clone()
        slew_lim = torch.full((ACTION_DIM,), RATE_LIMIT_RAD, dtype=torch.float32, device=self.term.env.device)
        slew_lim[15:] = 0.014

        self.term._rl_harness = dict(
            lower=h_lo_cpu,
            upper=h_hi_cpu,
            sent=h_standing.clone(),
            ring=h_standing.unsqueeze(0).repeat(self.max_delay, 1, 1).clone(),
            ptr=0,
            delay_ticks=self.delay_ticks,
            env_idx=torch.arange(self.n, dtype=torch.long, device=self.term.env.device),
            slew_lim=slew_lim,
        )
        self._install_rl_delay()
        if local_rank == 0:
            torso_name = getattr(env.robot_config, 'torso_name', None)
            print(f"[DR_CHECK] torso_name={torso_name} | mass_randomizer={dr_setup['mass_randomizer'].params['base_mass_body_name']} added_mass={dr_setup['mass_randomizer'].params['added_mass_range']}", flush=True)

        norm = json.loads(normalizer_path.read_text())['fields']
        self.state_mean = np.asarray(norm['state']['mean'], dtype=np.float32)
        self.state_std = np.asarray(norm['state']['std'], dtype=np.float32)
        self.cmd_mean = np.asarray(norm['command']['mean'][:3], dtype=np.float32)
        self.cmd_std = np.asarray(norm['command']['std'][:3], dtype=np.float32)
        self.act_mean = np.asarray(norm['action']['mean'], dtype=np.float32)
        self.act_std = np.asarray(norm['action']['std'], dtype=np.float32)
        self.act_mean_t = torch.as_tensor(self.act_mean, dtype=torch.float32, device=self.device)
        self.act_std_t = torch.as_tensor(self.act_std, dtype=torch.float32, device=self.device)

        self.camera = env.camera_manager.get_state('warp_depth')
        self.baseline_m = np.full(self.n, 0.095, dtype=np.float32)
        self.DepthBank = DepthBank
        self.bank = DepthBank(self.n, self.seed + 19000, augment=self.noisy_depth)
        self.online = OnlineSparsePointMaps(self.n, dt=self.dt)
        self.fk = URDFFK(URDF_PATH, self.sim.dof_names)
        self.contacts = Contacts(self.sim, self.fk)
        self.estimator = ContactVelocityEstimator(self.n)

        # Suppress Holosoma auto camera cadence; we drive 30 Hz capture manually per tick
        def no_render(this):
            this.camera_rendered = False
            self.camera.camera_rendered = False
        env.camera_manager.render_cameras = types.MethodType(no_render, env.camera_manager)

        # Hook Holosoma's reset_envs_idx so auto-resets set stand pose cleanly before obs recomputation
        orig_reset_impl = env._reset_envs_idx_impl

        def wrapped_reset_impl(this, env_ids, target_states=None, target_buf=None):
            orig_reset_impl(env_ids, target_states, target_buf)
            if len(env_ids) > 0:
                ids_cpu = env_ids.to('cpu', dtype=torch.long) if torch.is_tensor(env_ids) else torch.as_tensor(env_ids, dtype=torch.long)
                self.sim.robot_root_states[ids_cpu, 3:7] = torch.tensor([0.0, 0.0, 0.0, 1.0], dtype=self.sim.robot_root_states.dtype)
                self.sim.robot_root_states[ids_cpu, 7:13] = 0.0
                self.sim.dof_pos[ids_cpu] = self.stand_t
                self.sim.dof_vel[ids_cpu] = 0.0
                self.sim.set_actor_root_state_tensor_robots()
                self.sim.set_dof_state_tensor_robots()
                self.sim.refresh_sim_tensors()

        env._reset_envs_idx_impl = types.MethodType(wrapped_reset_impl, env)

        # Privileged reward shaping caches
        self.knee_shin_indices = [
            int(self.sim.find_rigid_body_indice(name))
            for name in ('left_knee_link', 'right_knee_link')
        ]
        self.foot_sample_offsets = torch.tensor(
            [[0.0, 0.0, 0.0], [0.10, 0.0, 0.0], [-0.10, 0.0, 0.0], [0.0, 0.055, 0.0], [0.0, -0.055, 0.0]],
            dtype=torch.float32,
            device=self.env.device,
        )
        self.is_climbable_t = torch.tensor(
            [1.0 if tn in ('stairs_up', 'low_platforms', 'low_platforms_single', 'slopes') else 0.0 for tn in self.env_terrain_name],
            dtype=torch.float32,
            device=self.device,
        )
        self.is_tread_terrain_t = torch.tensor(
            [1.0 if tn in ('stairs_up', 'stairs_down', 'stepping_stones_columns', 'low_platforms', 'low_platforms_single', 'gap') else 0.0 for tn in self.env_terrain_name],
            dtype=torch.float32,
            device=self.device,
        )
        self.is_stones_t = torch.tensor(
            [1.0 if tn == 'stepping_stones_columns' else 0.0 for tn in self.env_terrain_name],
            dtype=torch.float32,
            device=self.device,
        )
        self.is_stairs_down_t = torch.tensor(
            [1.0 if tn == 'stairs_down' else 0.0 for tn in self.env_terrain_name],
            dtype=torch.float32,
            device=self.device,
        )
        self.eff_leg6_t = torch.tensor([139.0, 35.0, 35.0, 139.0, 35.0, 35.0], dtype=torch.float32, device=self.device)
        self.extra_vis_delay_range = (0.00, 0.025)
        self.odom_drift_scale = 0.0
        self.env_extra_vis_delay = np.zeros(self.n, dtype=np.float64)
        self.odom_scale_bias = np.ones(self.n, dtype=np.float64)
        self.odom_rw_vel = np.zeros((self.n, 3), dtype=np.float64)
        self.odom_prev_true_pos_o = np.zeros((self.n, 3), dtype=np.float64)
        self.odom_drifted_pos_o = np.zeros((self.n, 3), dtype=np.float64)
        self.prev_root_pos = torch.zeros((self.n, 3), dtype=torch.float32, device=self.device)
        self.prev_act_1 = torch.zeros((self.n, ACTION_DIM), dtype=torch.float32, device=self.device)
        self.prev_act_2 = torch.zeros((self.n, ACTION_DIM), dtype=torch.float32, device=self.device)
        self.last_reward_parts = {}

        # Buffers
        self.rng = np.random.default_rng(self.seed + 313)
        self.ep_schedules = np.zeros((self.n, self.max_ep_steps + 20, 5), dtype=np.float32)
        self.ep_tick = np.zeros(self.n, dtype=np.int64)
        self.ep_seed_counter = 0
        self.phase_30hz = np.zeros(self.n, dtype=np.int64)
        self.sim_time_env = np.zeros(self.n, dtype=np.float64)
        self.global_tick = 0

        self.state_hist = [deque(maxlen=HISTORY) for _ in range(self.n)]
        self.vel_valid_hist = [deque(maxlen=HISTORY) for _ in range(self.n)]
        self.cmd_hist = [deque(maxlen=HISTORY) for _ in range(self.n)]
        self.ref_hist = [deque(maxlen=HISTORY) for _ in range(self.n)]
        self.exec_steps = np.zeros(self.n, dtype=np.int64)
        self.blend_steps = np.zeros(self.n, dtype=np.int64)
        self.prev_plan = torch.zeros((self.n, OVERLAP_STEPS + 1, ACTION_DIM), dtype=torch.float32, device=self.device)
        self.prev_cmd = np.zeros((self.n, 3), dtype=np.float32)
        self.has_prev_plan = np.zeros(self.n, dtype=bool)
        self.last_target = np.repeat(self.stand[None], self.n, axis=0).astype(np.float32)

        self.obs_buf = self.reset_all_envs()
        c_dim = int(self.obs_buf['critic_state_obs'].shape[-1])
        h_dim = int(self.obs_buf['perception_obs_wo_noise'].shape[-1])
        self.critic_dim = c_dim + h_dim + 1

    def _install_rl_delay(self) -> None:
        from holosoma.managers.action.terms.joint_control import JointPositionActionTerm
        orig_process = getattr(JointPositionActionTerm, '_rl_orig_process', JointPositionActionTerm.process_actions)
        orig_apply = getattr(JointPositionActionTerm, '_rl_orig_apply', JointPositionActionTerm.apply_actions)
        JointPositionActionTerm._rl_orig_process = orig_process
        JointPositionActionTerm._rl_orig_apply = orig_apply

        def rl_process(this, actions):
            orig_process(this, actions)
            if hasattr(this, '_rl_harness'):
                this.rl_desired = this.env.default_dof_pos + this._actions_after_delay * this.action_scales

        def rl_apply(this):
            h = getattr(this, '_rl_harness', None)
            if h is not None and hasattr(this, 'rl_desired'):
                h['ptr'] = (h['ptr'] + 1) % h['ring'].shape[0]
                h['ring'][h['ptr']].copy_(this.rl_desired)
                read_idx = (h['ptr'] - h['delay_ticks']) % h['ring'].shape[0]
                delayed = h['ring'][read_idx, h['env_idx']]
                desired = torch.clamp(delayed, h['lower'], h['upper'])
                slew = h['slew_lim']
                h['sent'].add_(torch.clamp(desired - h['sent'], -slew, slew))
                this._actions_after_delay.copy_((h['sent'] - this.env.default_dof_pos) / this.action_scales)
            orig_apply(this)

        JointPositionActionTerm.process_actions = rl_process
        JointPositionActionTerm.apply_actions = rl_apply

    def set_curriculum_level(self, lvl: int) -> None:
        lvl = int(max(0, min(2, lvl)))
        if lvl == getattr(self, 'curriculum_level', -1):
            return
        self.curriculum_level = lvl
        delay_table = {
            0: (10, 16, 16, 0.00),  # 20-32 ms
            1: (10, 16, 20, 0.40),  # 60% 20-32 ms + 40% 32-40 ms
            2: (10, 17, 23, 0.50),  # 50% 20-34 ms + 50% 34-46 ms
        }
        self.set_delay_curriculum(*delay_table[lvl])
        push_v = {0: 0.0, 1: 0.20, 2: 0.30}[lvl]
        kp_r = {0: [0.88, 1.12], 1: [0.82, 1.15], 2: [0.78, 1.15]}[lvl]
        kd_r = {0: [0.85, 1.15], 1: [0.80, 1.20], 2: [0.75, 1.25]}[lvl]
        rfi_val = {0: 0.04, 1: 0.06, 2: 0.08}[lvl]
        self.extra_vis_delay_range = {0: (0.00, 0.025), 1: (0.00, 0.035), 2: (0.00, 0.045)}[lvl]
        self.odom_drift_scale = {0: 0.0, 1: 0.5, 2: 1.0}[lvl]
        rm = self.env.randomization_manager
        ps = rm.get_state('push_randomizer_state')
        if ps is not None:
            ps.configure(enabled=(lvl > 0), max_push_vel=[push_v, push_v])
            self.env._randomize_push_robots = (lvl > 0)
            self.env._max_push_vel = ps.max_push_vel.clone()
        acs = rm.get_state('actuator_randomizer_state')
        if acs is not None:
            acs.kp_range = kp_r
            acs.kd_range = kd_r
            acs.rfi_lim = rfi_val
        self.term.configure_torque_rfi(enabled=True, rfi_lim=rfi_val)

    def set_delay_curriculum(self, low_min: int, low_max: int, high_max: int, high_prob: float) -> None:
        self.delay_curriculum = (int(low_min), int(low_max), int(max(low_max, high_max)), float(high_prob))

    def _sample_delay_ticks(self, eids: np.ndarray, rng=None) -> None:
        if len(eids) == 0:
            return
        r = self.rng if rng is None else rng
        lo_min, lo_max, hi_max, hi_p = self.delay_curriculum
        sampled = np.empty(len(eids), dtype=np.int64)
        for idx in range(len(eids)):
            if hi_p > 0.0 and hi_max > lo_max and float(r.random()) < hi_p:
                sampled[idx] = int(r.integers(lo_max + 1, hi_max + 1))
            else:
                sampled[idx] = int(r.integers(lo_min, lo_max + 1))
        ids_t = torch.as_tensor(eids, dtype=torch.long, device=self.delay_ticks.device)
        vals_t = torch.as_tensor(sampled, dtype=torch.long, device=self.delay_ticks.device)
        self.delay_ticks[ids_t] = vals_t
        if hasattr(self.term, '_rl_harness'):
            self.term._rl_harness['delay_ticks'][ids_t] = vals_t
        self.delay_norm_t[torch.as_tensor(eids, dtype=torch.long, device=self.device), 0] = (
            vals_t.to(self.device, dtype=torch.float32) / 22.5
        )

    def _draw_schedule_for_env(self, eid: int) -> None:
        self.ep_seed_counter += 1
        s = self.seed * 100 + self.ep_seed_counter * 17 + eid
        tname = self.env_terrain_name[eid]
        steps = self.max_ep_steps + 20
        if tname == 'flat':
            sched = build_flat_schedule(1, steps, self.dt, s)[:, 0, :]
        else:
            if tname == 'stairs_down':
                vx_pool = [0.30, 0.38, 0.45, 0.50, 0.55]
            elif tname == 'stairs_up':
                vx_pool = [0.35, 0.42, 0.50, 0.55]
            elif tname == 'stepping_stones_columns':
                vx_pool = [0.40, 0.45, 0.50]
            else:
                vx_pool = [0.45, 0.50, 0.55]
            sched = build_obstacle_schedule(1, steps, self.dt, vx_pool, s, stand_lead_s=0.6)[:, 0, :]
        self.ep_schedules[eid] = sched

    def _reset_env_slots(self, eids: np.ndarray) -> None:
        if len(eids) == 0:
            return
        self.camera.step()
        torch.cuda.synchronize(self.device)
        self.camera.capture()
        self._wp.synchronize_device(self.dev_str)
        fov = np.full(self.n, math.radians(HFOV))
        masked = mask_d455(npcopy(self.camera.depth_buffer[:, 0]), baseline_m=self.baseline_m)

        mask_live = np.zeros(self.n, dtype=bool)
        mask_live[eids] = True
        for eid in eids:
            eid = int(eid)
            self._draw_schedule_for_env(eid)
            self.ep_tick[eid] = 0
            self.phase_30hz[eid] = 0
            self.sim_time_env[eid] = 0.0
            self.exec_steps[eid] = 0
            self.blend_steps[eid] = 0
            self.has_prev_plan[eid] = False
            self.prev_plan[eid].zero_()
            self.prev_cmd[eid] = 0.0
            self.last_target[eid] = self.stand
            self.state_hist[eid].clear()
            self.vel_valid_hist[eid].clear()
            self.cmd_hist[eid].clear()
            self.ref_hist[eid].clear()

            # Reset ContactVelocityEstimator & DepthBank.last slot eid
            self.estimator.value[eid] = 0.0
            self.bank.last[eid] = 2.0

            # Reset OnlineSparsePointMaps tracker & DepthBank slot eid
            from pointmap_sparse import SparsePointMapTracker
            self.online.trackers[eid] = SparsePointMapTracker(dt=self.dt)
            self.online.pose_history[eid].clear()
            self.online.maps[eid].fill(0.0)
            self.online.ages[eid].fill(0.0)
            self.online.last_latest[eid] = -1
            for k in self.bank.data[eid]:
                if isinstance(self.bank.data[eid][k], list):
                    self.bank.data[eid][k].clear()

            self.env_extra_vis_delay[eid] = float(self.rng.uniform(*self.extra_vis_delay_range))
            self.odom_scale_bias[eid] = 1.0 + self.odom_drift_scale * float(self.rng.uniform(-0.10, 0.25))
            self.odom_rw_vel[eid].fill(0.0)
            self.odom_prev_true_pos_o[eid].fill(0.0)
            self.odom_drifted_pos_o[eid].fill(0.0)

            # Reset delay ring slot eid
            h = self.term._rl_harness
            h['sent'][eid] = self.stand_t.to(h['sent'].device)
            h['ring'][:, eid, :] = self.stand_t.to(h['ring'].device)

        # Capture initial depth frame ONLY for reset envs
        for eid in eids:
            eid = int(eid)
            # Temporarily reset timestamp to 0 for eid
        self.bank.add(
            masked,
            0.0,
            npcopy(self.camera._global_pos[:, 0]),
            npcopy(self.camera._global_quat[:, 0]),
            fov,
            mask_live,
        )
        # Re-read root/dof states to update online pose/depth at t=0 for eids
        q = npcopy(self.sim.dof_pos)
        dq = npcopy(self.sim.dof_vel)
        root = npcopy(self.sim.robot_root_states)
        kin = self.fk.compute(q, dq)
        footpos, footvel = [], []
        for side in ('left', 'right'):
            pos, vel = self.fk.point(kin, side + '_ankle_roll_link', self.fk.sole_offsets[side])
            footpos.append(pos)
            footvel.append(vel)
        footpos = np.stack(footpos, axis=1)
        footvel = np.stack(footvel, axis=1)
        self._sample_delay_ticks(eids)
        ids_dev = torch.as_tensor(eids, dtype=torch.long, device=self.device)
        self.prev_root_pos[ids_dev] = self.sim.robot_root_states[torch.as_tensor(eids, dtype=torch.long), :3].to(self.device, dtype=torch.float32)
        self.prev_act_1[ids_dev].zero_()
        self.prev_act_2[ids_dev].zero_()
        for eid in eids:
            eid = int(eid)
            self.online.record_pose(eid, 0, root[eid, 3:7], q[eid], footpos[eid], footvel[eid])
            self.online.update(eid, self.bank.data[eid], 0.0)

    def reset_all_envs(self) -> dict:
        self.env.is_evaluating = False
        self.env.command_manager.commands.zero_()
        obs = self.env.reset_all()
        self.sim.robot_root_states[:, 3:7] = torch.tensor([0.0, 0.0, 0.0, 1.0], dtype=self.sim.robot_root_states.dtype)
        self.sim.robot_root_states[:, 7:13] = 0.0
        self.sim.dof_pos[:] = self.stand_t.unsqueeze(0).expand(self.n, -1)
        self.sim.dof_vel.zero_()
        self.sim.set_actor_root_state_tensor_robots()
        self.sim.set_dof_state_tensor_robots()
        self.sim.refresh_sim_tensors()
        self.env._pre_compute_observations_callback()
        self.env._compute_observations()
        self._reset_env_slots(np.arange(self.n, dtype=np.int64))
        return self.env.obs_buf_dict

    def get_privileged_obs(self, obs_dict: dict | None = None) -> torch.Tensor:
        d = self.obs_buf if obs_dict is None else obs_dict
        c = d['critic_state_obs'].to(self.device, dtype=torch.float32)
        h = d['perception_obs_wo_noise'].to(self.device, dtype=torch.float32).flatten(1)
        return torch.cat([c, h, self.delay_norm_t], dim=-1)

    def build_actor_obs_and_commands(self) -> tuple[dict | None, np.ndarray, np.ndarray]:
        root = npcopy(self.sim.robot_root_states)
        q = npcopy(self.sim.dof_pos)
        dq = npcopy(self.sim.dof_vel)
        R = quaternion_matrix(root[:, 3:7])
        angular = rotate(R.swapaxes(-1, -2), root[:, 10:13])
        gravity = rotate(R.swapaxes(-1, -2), np.broadcast_to([0.0, 0.0, -1.0], (self.n, 3)))
        kin = self.fk.compute(q, dq)
        _, contact_points, _ = self.contacts.read()
        velocity, velocity_valid, _ = self.estimator.update(kin, angular, contact_points)
        vel_in = np.where(velocity_valid[:, None], velocity, 0.0)
        footpos, footvel = [], []
        for side in ('left', 'right'):
            pos, vel = self.fk.point(kin, side + '_ankle_roll_link', self.fk.sole_offsets[side])
            footpos.append(pos)
            footvel.append(vel)
        footpos = np.stack(footpos, axis=1)
        footvel = np.stack(footvel, axis=1)
        hands = np.stack([kin[0][side + '_wrist_yaw_link'] for side in ('left', 'right')], axis=1)
        state114 = np.concatenate(
            [q, dq, gravity, vel_in, angular, self.last_target, footpos.reshape(self.n, 6), footvel.reshape(self.n, 6), hands.reshape(self.n, 6)],
            axis=1,
        ).astype(np.float32)

        idx_t = np.minimum(self.ep_tick, self.max_ep_steps + 10)
        cmd5 = self.ep_schedules[np.arange(self.n), idx_t]
        cmd_in = cmd5[:, :3].copy()
        for eid in range(self.n):
            if self.env_terrain_name[eid] != 'flat' and self.blend_steps[eid] <= 20:
                cmd_in[eid] = 0.0
            tick_i = int(self.ep_tick[eid])
            self.online.record_pose(eid, tick_i, root[eid, 3:7], q[eid], footpos[eid], footvel[eid])
            if self.odom_drift_scale > 0.0 and tick_i in self.online.pose_history[eid]:
                tp = self.online.pose_history[eid][tick_i]
                true_p = tp[0]
                dpos = true_p - self.odom_prev_true_pos_o[eid]
                self.odom_prev_true_pos_o[eid] = true_p.copy()
                dpos[0] *= self.odom_scale_bias[eid]
                dpos[1] *= self.odom_scale_bias[eid]
                sc = self.odom_drift_scale
                sig = np.array([0.015 * sc, 0.015 * sc, 0.025 * sc], dtype=np.float64)
                self.odom_rw_vel[eid] = 0.96 * self.odom_rw_vel[eid] + math.sqrt(1.0 - 0.96 * 0.96) * sig * self.rng.standard_normal(3)
                dpos_step = dpos + self.odom_rw_vel[eid] * self.dt
                if self.env_terrain_name[eid] == 'stairs_down' and abs(float(root[eid, 9])) > 0.5 and self.rng.random() < 0.05:
                    dpos_step[0] += 0.15 * sc * self.dt
                    dpos_step[2] -= 0.12 * sc * self.dt
                self.odom_drifted_pos_o[eid] += dpos_step
                dp_t = self.odom_drifted_pos_o[eid].copy()
                self.online.trackers[eid].pos_o[:] = dp_t
                self.online.pose_history[eid][tick_i] = (dp_t, tp[1], tp[2], tp[3], tp[4])
            self.online.update(eid, self.bank.data[eid], self.sim_time_env[eid])
            s_row = state114[eid].copy()
            s_row[61:64] = 0.0
            self.state_hist[eid].append(s_row)
            self.vel_valid_hist[eid].append(False)
            self.cmd_hist[eid].append(cmd_in[eid].copy())
            self.ref_hist[eid].append(np.pad(self.ref_upper, (0, 1), constant_values=1.0))

        ready_mask = np.array([len(self.state_hist[eid]) >= HISTORY for eid in range(self.n)], dtype=bool)
        if not np.all(ready_mask):
            # Build obs only if all are ready? Wait: if asynchronous resets happen, SOME envs may be ready while 1 env just reset!
            pass
        if not np.any(ready_mask):
            return None, cmd_in, ready_mask

        # Pad incomplete history slots (only happens on ticks 0..8 after reset; masked by ready_mask)
        s_batch = np.zeros((self.n, HISTORY, 114), dtype=np.float32)
        v_batch = np.zeros((self.n, HISTORY), dtype=bool)
        c_batch = np.zeros((self.n, HISTORY, 3), dtype=np.float32)
        r_batch = np.zeros((self.n, HISTORY, 15), dtype=np.float32)
        for eid in range(self.n):
            sh = list(self.state_hist[eid])
            vh = list(self.vel_valid_hist[eid])
            ch = list(self.cmd_hist[eid])
            rh = list(self.ref_hist[eid])
            while len(sh) < HISTORY:
                sh.insert(0, sh[0])
                vh.insert(0, vh[0])
                ch.insert(0, ch[0])
                rh.insert(0, rh[0])
            s_batch[eid] = np.stack(sh, axis=0)
            v_batch[eid] = np.stack(vh, axis=0)
            c_batch[eid] = np.stack(ch, axis=0)
            r_batch[eid] = np.stack(rh, axis=0)

        obs = {
            'state': torch.as_tensor((s_batch - self.state_mean) / self.state_std, dtype=torch.float32, device=self.device),
            'base_velocity_valid': torch.as_tensor(v_batch, dtype=torch.bool, device=self.device),
            'command': torch.as_tensor((c_batch - self.cmd_mean) / self.cmd_std, dtype=torch.float32, device=self.device),
            'upper_reference': torch.as_tensor(r_batch, dtype=torch.float32, device=self.device),
            'pointmap': torch.as_tensor(np.stack(self.online.maps, axis=0), dtype=torch.float32, device=self.device),
            'depth_age': torch.as_tensor(np.stack(self.online.ages, axis=0), dtype=torch.float32, device=self.device),
        }
        return obs, cmd_in, ready_mask

    def step_physics(
        self,
        chunk_norm: torch.Tensor | None,
        sample_a0_norm: torch.Tensor | None,
        cmd_in: np.ndarray,
        ready_mask: np.ndarray,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor | None]:
        """Convert 4-step chunk_norm [N, 4, 29] with sampled step-0 into physical targets, step sim, return rewards/dones/final_priv."""
        # Apply overlap fusion on ready envs with continuous steps & unchanged cmd
        raw_exec = np.zeros((self.n, ACTION_DIM), dtype=np.float32)
        target_t = self.stand_t.to(self.device).unsqueeze(0).expand(self.n, -1).clone()
        target_np = np.repeat(self.stand[None], self.n, axis=0).astype(np.float32)
        if chunk_norm is not None and sample_a0_norm is not None and np.any(ready_mask):
            # Bug 1 fix: NO fuse_actions during RL rollout; execute act_a0 directly for clean MDP attribution
            for eid in range(self.n):
                if ready_mask[eid]:
                    self.blend_steps[eid] += 1

            pred_target = sample_a0_norm.float() * self.act_std_t + self.act_mean_t
            alpha_np = np.where(ready_mask, np.minimum(1.0, (self.blend_steps - 1) * self.dt / 0.4), 0.0).astype(np.float32)
            alpha_t = torch.as_tensor(alpha_np, dtype=torch.float32, device=self.device).unsqueeze(-1)
            stand_dev = self.stand_t.to(self.device).unsqueeze(0).expand(self.n, -1)
            target = stand_dev + alpha_t * (pred_target - stand_dev)
            target[:, 15:] = torch.clamp(target[:, 15:], self.arm_lo_t, self.arm_hi_t)
            target = torch.clamp(target, self.limits_lo_t, self.limits_hi_t)
            ready_t = torch.as_tensor(ready_mask, dtype=torch.bool, device=self.device).unsqueeze(-1)
            target_t = torch.where(ready_t, target, target_t)
            norm_exec = torch.clamp((target_t - self.defaults_t) / self.scales_t, -100.0, 100.0)
            norm_exec = torch.where(ready_t, norm_exec, torch.zeros_like(norm_exec))
            raw_exec = norm_exec.detach().cpu().numpy().astype(np.float32)
            target_np = target_t.detach().cpu().numpy().astype(np.float32)

        # Write exact commands into Holosoma BEFORE env.step so native rewards/obs see them
        cmds_t = torch.zeros((self.n, 9), dtype=torch.float32, device=self.env.command_manager.commands.device)
        cmds_t[:, :3] = torch.as_tensor(cmd_in, dtype=cmds_t.dtype, device=cmds_t.device)
        cmds_t[:, 4] = (torch.as_tensor(np.abs(cmd_in).sum(axis=1) > 0.05, dtype=cmds_t.dtype, device=cmds_t.device))
        self.env.command_manager.commands.copy_(cmds_t)

        self.obs_buf, rew, reset_buf, extras = self.env.step({'actions': torch.as_tensor(raw_exec, dtype=torch.float32)})
        self.last_target = target_np
        self.ep_tick += 1
        self.sim_time_env += self.dt
        self.global_tick += 1

        # Trigger 30 Hz camera capture AFTER physics step so new depth is ready at next tick
        self.phase_30hz += 30
        cap_mask = self.phase_30hz >= round(1.0 / self.dt)
        if np.any(cap_mask):
            self.camera.step()
            torch.cuda.synchronize(self.device)
            self.camera.capture()
            self._wp.synchronize_device(self.dev_str)
            fov = np.full(self.n, math.radians(HFOV))
            masked = mask_d455(npcopy(self.camera.depth_buffer[:, 0]), baseline_m=self.baseline_m)
            # Note: since all envs step together at 50 Hz, cap_mask turns true simultaneously unless offset by reset
            cam_pos = npcopy(self.camera._global_pos[:, 0])
            cam_quat = npcopy(self.camera._global_quat[:, 0])
            cap_eids = np.flatnonzero(cap_mask)
            self.bank.add(masked, 0.0, cam_pos, cam_quat, fov, cap_mask)
            for eid in cap_eids:
                eid = int(eid)
                self.phase_30hz[eid] -= round(1.0 / self.dt)
                tk = round(float(self.sim_time_env[eid]), 4)
                d = self.bank.data[eid]
                delta = float(d['depth_available_time'][-1]) - float(d['depth_time'][-1])
                d['depth_time'][-1] = tk
                d['depth_available_time'][-1] = tk + delta + self.env_extra_vis_delay[eid]

        dones = (reset_buf > 0).to(self.device)
        raw_timeouts = extras.get('time_outs', torch.zeros(self.n, dtype=torch.bool, device=reset_buf.device))
        timeouts = raw_timeouts.to(self.device, dtype=torch.bool)
        alive = (~dones).float()

        # --- Modular Privileged Reward Shaping (all scaled by self.dt, zero obs rewrite) ---
        root_now = self.sim.robot_root_states[:, :3].to(self.device, dtype=torch.float32)
        quat_now = self.sim.robot_root_states[:, 3:7].to(self.device, dtype=torch.float32)
        cmd_t = torch.as_tensor(cmd_in, dtype=torch.float32, device=self.device)
        cmd_xy_norm = torch.norm(cmd_t[:, :2], dim=-1)
        moving = (cmd_xy_norm > 0.05).float()

        # 1. Forward progress along commanded heading + climb progress + fall barrier
        droot = root_now - self.prev_root_pos
        vx_w = droot[:, 0] / self.dt
        vy_w = droot[:, 1] / self.dt
        vz_w = droot[:, 2] / self.dt
        qx, qy, qz, qw = quat_now[:, 0], quat_now[:, 1], quat_now[:, 2], quat_now[:, 3]
        yaw = torch.atan2(2.0 * (qw * qz + qx * qy), 1.0 - 2.0 * (qy * qy + qz * qz))
        cy, sy = torch.cos(yaw), torch.sin(yaw)
        cmd_ux = cmd_t[:, 0] / torch.clamp(cmd_xy_norm, min=1e-4)
        cmd_uy = cmd_t[:, 1] / torch.clamp(cmd_xy_norm, min=1e-4)
        dir_wx = cy * cmd_ux - sy * cmd_uy
        dir_wy = sy * cmd_ux + cy * cmd_uy
        proj_v = vx_w * dir_wx + vy_w * dir_wy
        vel_err = (proj_v - cmd_xy_norm).square()
        capped_proj_v = torch.minimum(torch.clamp(proj_v, -0.5, 0.9), cmd_xy_norm)
        r_vel_track = 2.0 * moving * torch.exp(-vel_err / 0.08)
        r_overspeed = -2.5 * moving * torch.relu(proj_v - cmd_xy_norm - 0.06).square()
        r_prog = alive * (
            2.2 * moving * capped_proj_v
            + 1.5 * self.is_climbable_t * (cmd_t[:, 0] > 0.05).float() * torch.clamp(vz_w, -0.2, 0.35)
            + r_vel_track
            + r_overspeed
        )
        r_fall = (-120.0 * self.is_stones_t - 100.0 * (1.0 - self.is_stones_t)) * (dones & (~timeouts)).float()

        # 2. Zero riser/shin scuffing: horizontal foot impact & knee/shin contact
        cforces = self.sim.contact_forces.to(self.device, dtype=torch.float32)
        feet_idx_dev = self.env.feet_indices.to(self.device, dtype=torch.long)
        f_cf = cforces[:, feet_idx_dev, :]  # [N, 2, 3]
        f_xy = torch.norm(f_cf[..., :2], dim=-1)
        f_z = torch.abs(f_cf[..., 2])
        scuff = torch.relu(f_xy - 0.35 * f_z - 15.0) / 100.0
        pen_foot_scuff = -2.5 * torch.clamp(scuff, 0.0, 3.0).sum(dim=-1)
        shin_cf = cforces[:, self.knee_shin_indices, :]  # [N, 2, 3]
        shin_norm = torch.norm(shin_cf, dim=-1)
        pen_shin = -4.0 * torch.clamp(torch.relu(shin_norm - 5.0) / 100.0, 0.0, 3.0).sum(dim=-1)
        r_riser = pen_foot_scuff + pen_shin

        # 3. Stance-foot tread-center safety margin (terrain height span under 5-pt sole footprint)
        stance_mask = (f_z > 10.0).float()  # [N, 2]
        foot_pos_cpu = self.sim._rigid_body_pos[:, self.env.feet_indices, :].to(self.env.device, dtype=torch.float32)  # [N, 2, 3]
        foot_rot_cpu = self.sim._rigid_body_rot[:, self.env.feet_indices, :].to(self.env.device, dtype=torch.float32)  # [N, 2, 4]
        fqx, fqy, fqz, fqw = foot_rot_cpu[..., 0], foot_rot_cpu[..., 1], foot_rot_cpu[..., 2], foot_rot_cpu[..., 3]
        fyaw = torch.atan2(2.0 * (fqw * fqz + fqx * fqy), 1.0 - 2.0 * (fqy * fqy + fqz * fqz))
        fcy, fsy = torch.cos(fyaw), torch.sin(fyaw)  # [N, 2]
        off_x = self.foot_sample_offsets[:, 0].view(1, 1, 5)
        off_y = self.foot_sample_offsets[:, 1].view(1, 1, 5)
        pts_w = torch.zeros((self.n, 2, 5, 3), dtype=torch.float32, device=self.env.device)
        pts_w[..., 0] = foot_pos_cpu[..., 0:1] + fcy.unsqueeze(-1) * off_x - fsy.unsqueeze(-1) * off_y
        pts_w[..., 1] = foot_pos_cpu[..., 1:2] + fsy.unsqueeze(-1) * off_x + fcy.unsqueeze(-1) * off_y
        pts_w[..., 2] = foot_pos_cpu[..., 2:3]
        th_flat = self.env._get_terrain_heights_at_points_world(pts_w.view(self.n, 10, 3)).view(self.n, 2, 5).to(self.device)
        h_span = th_flat.max(dim=-1).values - th_flat.min(dim=-1).values  # [N, 2]
        safe_center = (h_span < 0.025).float() * stance_mask
        edge_over = torch.clamp((h_span - 0.030) / 0.12, 0.0, 1.0) * stance_mask
        r_tread_stones = 6.0 * safe_center.mean(dim=-1) - 4.5 * edge_over.sum(dim=-1)
        r_tread_other = 3.0 * safe_center.mean(dim=-1) - 2.0 * edge_over.sum(dim=-1)
        r_tread = alive * self.is_tread_terrain_t * (
            self.is_stones_t * r_tread_stones + (1.0 - self.is_stones_t) * r_tread_other
        )

        # 4. Flat / far-from-stairs pointless high-lift penalty
        h_scan = self.obs_buf['perception_obs_wo_noise'].to(self.device, dtype=torch.float32).flatten(1)
        local_rough = h_scan.max(dim=1).values - h_scan.min(dim=1).values
        is_locally_flat = (local_rough < 0.035).float()
        feet_h = self.terrain.feet_heights.to(self.device, dtype=torch.float32)  # [N, 2]
        q_dev = self.sim.dof_pos.to(self.device, dtype=torch.float32)
        q_knees = q_dev[:, [3, 9]]
        r_flat_high = alive * is_locally_flat * (
            -8.0 * torch.relu(feet_h - 0.14).square().sum(dim=-1)
            - 1.5 * torch.relu(q_knees - 1.00).square().sum(dim=-1)
        )

        # 5. Action smoothness jerk & G1 Passive joint-velocity barrier (|dq| > 18 rad/s)
        act_t = torch.as_tensor(raw_exec, dtype=torch.float32, device=self.device)
        jerk = act_t - 2.0 * self.prev_act_1 + self.prev_act_2
        r_jerk = alive * (
            -0.05 * jerk[:, :15].square().sum(dim=-1)
            - 0.015 * jerk[:, 15:].square().sum(dim=-1)
        )
        dq_abs = torch.abs(self.sim.dof_vel.to(self.device, dtype=torch.float32))
        max_dq_per_env = dq_abs.max(dim=-1).values
        r_dq = alive * (
            -0.25 * torch.relu(dq_abs - 15.5).square().sum(dim=-1)
            - 1.5 * (max_dq_per_env > 17.8).float()
        )
        r_hw = r_jerk + r_dq

        # 6. Sim2Real downstairs & hardware safety rewards
        sin_fp = torch.clamp(2.0 * (fqw * fqy - fqz * fqx), -1.0, 1.0).to(self.device)
        foot_pitch = torch.asin(sin_fp)  # [N, 2]
        r_foot_pitch = alive * (-1.5 * (torch.relu(torch.abs(foot_pitch) - 0.21).square() * stance_mask).sum(dim=-1))

        r_down_safety = alive * self.is_stairs_down_t * (
            -1.2 * torch.relu(q_knees - 1.85).square().sum(dim=-1)
            - 1.0 * torch.relu(-vz_w - 0.75).square()
        )

        tau_leg = self.term.torques[:, [3, 4, 5, 9, 10, 11]].to(self.device, dtype=torch.float32)
        tau_ratio = torch.abs(tau_leg) / self.eff_leg6_t
        r_torque_margin = alive * (-0.5 * torch.relu(tau_ratio - 0.80).square().sum(dim=-1))

        r_waist_track = alive * (-0.4 * (q_dev[:, 14] - target_t[:, 14]).square())

        self.prev_root_pos.copy_(root_now)
        self.prev_act_2.copy_(self.prev_act_1)
        self.prev_act_1.copy_(act_t)

        r_extra_total = self.dt * (
            r_prog + r_fall + r_riser + r_tread + r_flat_high + r_hw
            + r_foot_pitch + r_down_safety + r_torque_margin + r_waist_track
        )
        rew_t = rew.to(self.device, dtype=torch.float32) + r_extra_total
        self.last_reward_parts = dict(
            r_prog=float((self.dt * r_prog).mean().item()),
            r_fall=float((self.dt * r_fall).mean().item()),
            r_riser=float((self.dt * r_riser).mean().item()),
            r_tread=float((self.dt * r_tread).mean().item()),
            r_flat_high=float((self.dt * r_flat_high).mean().item()),
            r_hw=float((self.dt * r_hw).mean().item()),
            r_foot_pitch=float((self.dt * r_foot_pitch).mean().item()),
            r_down_safety=float((self.dt * r_down_safety).mean().item()),
            r_torque_margin=float((self.dt * r_torque_margin).mean().item()),
            r_waist_track=float((self.dt * r_waist_track).mean().item()),
            max_abs_dq=float(max_dq_per_env.max().item()),
            frac_dq_gt_16=float((max_dq_per_env > 16.0).float().mean().item()),
            mean_delay_ms=float(self.delay_ticks.float().mean().item() * 2.0),
        )

        final_priv = None
        if dones.any():
            d_idx = dones.nonzero(as_tuple=False).flatten().cpu().numpy()
            fo = extras.get('final_observations')
            if fo is not None:
                c = fo['critic_state_obs'][d_idx].to(self.device, dtype=torch.float32)
                h = fo['perception_obs_wo_noise'][d_idx].to(self.device, dtype=torch.float32).flatten(1)
                dn = self.delay_norm_t[torch.as_tensor(d_idx, dtype=torch.long, device=self.device)]
                final_priv = torch.cat([c, h, dn], dim=-1)
            else:
                final_priv = self.get_privileged_obs()[torch.as_tensor(d_idx, dtype=torch.long, device=self.device)]
            self._reset_env_slots(d_idx)

        return rew_t, dones, timeouts, final_priv


def check_parity_with_eval_adapter(ckpt_path: Path, dev_str: str) -> float:
    """Verify step-0 deterministic output of TwoPassPointMapCmdCFG matches eval PointMapStudentAdapter."""
    model, diff, _ = load_pointmap_cmdcfg_policy(ckpt_path, NORM_PATH, device=dev_str)
    sampler = TwoPassPointMapCmdCFG(model, diff, 'off', 1.0).to(dev_str).eval()
    b = 4
    za = torch.zeros((b, HORIZON, ACTION_DIM), device=dev_str)
    zs = torch.zeros((b, HORIZON, CONTINUOUS_DIM), device=dev_str)
    obs = dict(
        state=torch.zeros((b, HISTORY, 114), device=dev_str),
        base_velocity_valid=torch.ones((b, HISTORY), dtype=torch.bool, device=dev_str),
        command=torch.zeros((b, HISTORY, 3), device=dev_str),
        upper_reference=torch.ones((b, HISTORY, UPPER_REFERENCE_DIM + 1), device=dev_str),
        pointmap=torch.zeros((b, 4, 4, 54, 96), device=dev_str),
        depth_age=torch.zeros((b, 4), device=dev_str),
    )
    with torch.no_grad():
        a1 = sampler.denoise(obs, za, zs)[0][:, :4]
        a2 = sampler(obs['state'], obs['base_velocity_valid'], obs['command'], obs['upper_reference'], obs['pointmap'], obs['depth_age'], za, zs)
        err = float((a1 - a2).abs().max().item())
    return err


def save_rl_actor_ckpt(path: Path, ema_model, base_ckpt: dict, step: int, extra: dict) -> None:
    check_disk()
    tmp = path.with_suffix('.pending')
    torch.save(
        dict(
            format=POLICY_FORMAT,
            step=int(step),
            seed=int(extra.get('seed', 20261208)),
            diffusion=base_ckpt['diffusion'],
            model_config=base_ckpt['model_config'],
            normalizer_sha256=base_ckpt['normalizer_sha256'],
            manifest_sha256=base_ckpt.get('manifest_sha256'),
            model=ema_model.state_dict(),
            ema=ema_model.state_dict(),
            extra=extra,
        ),
        tmp,
    )
    os.replace(tmp, path)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--stage', choices=('warmup', 'rl'), required=True)
    ap.add_argument('--init-from', type=Path, required=True)
    ap.add_argument('--critic-ckpt', type=Path)
    ap.add_argument('--output', type=Path, required=True)
    ap.add_argument('--num-envs', type=int, default=48)
    ap.add_argument('--horizon', type=int, default=96)
    ap.add_argument('--episode-seconds', type=float, default=14.5)
    ap.add_argument('--min-iters', type=int, default=60)
    ap.add_argument('--max-iters', type=int, default=200)
    ap.add_argument('--ev-target', type=float, default=0.85)
    ap.add_argument('--gamma', type=float, default=0.99)
    ap.add_argument('--gae-lambda', type=float, default=0.95)
    ap.add_argument('--critic-lr', type=float, default=3e-4)
    ap.add_argument('--actor-lr', type=float, default=8.0e-7)
    ap.add_argument('--actor-lr-min', type=float, default=2.5e-7)
    ap.add_argument('--value-epochs', type=int, default=5)
    ap.add_argument('--value-mb', type=int, default=512)
    ap.add_argument('--ppo-epochs', type=int, default=2)
    ap.add_argument('--ppo-mb', type=int, default=128)
    ap.add_argument('--clip-eps', type=float, default=0.15)
    ap.add_argument('--kl-stop', type=float, default=0.05)
    ap.add_argument('--beta-kl', type=float, default=0.02)
    ap.add_argument('--beta-off', type=float, default=0.08)
    ap.add_argument('--off-batch', type=int, default=32)
    ap.add_argument('--off-every', type=int, default=1)
    ap.add_argument('--beta-arm', type=float, default=0.05)
    ap.add_argument('--lambda-bc', type=float, default=0.0)
    ap.add_argument('--ema-rate', type=float, default=0.95)
    ap.add_argument('--sigma-lower', type=float, default=0.05)
    ap.add_argument('--sigma-min', type=float, default=0.035)
    ap.add_argument('--sigma-hold-iters', type=int, default=100)
    ap.add_argument('--sigma-upper', type=float, default=0.0)
    ap.add_argument('--save-interval', type=int, default=25)
    ap.add_argument('--seed', type=int, default=20261208)
    ap.add_argument('--base-index', type=Path, default=DEFAULT_BASE_INDEX)
    ap.add_argument('--extra-index', type=Path, default=DEFAULT_EXTRA_INDEX)
    ap.add_argument('--probe-h5', type=Path, default=DEFAULT_PROBE_H5)
    ap.add_argument('--bc-batch', type=int, default=48)
    ap.add_argument('--smoke-test', action='store_true')
    args = ap.parse_args()

    check_disk()
    local_rank = int(os.environ.get('LOCAL_RANK', '0'))
    rank = int(os.environ.get('RANK', '0'))
    world_size = int(os.environ.get('WORLD_SIZE', '1'))
    torch.cuda.set_device(local_rank)
    dev_str = f'cuda:{local_rank}'
    device = torch.device(dev_str)
    if world_size > 1:
        dist.init_process_group(backend='nccl', init_method='env://')
    torch.manual_seed(args.seed + rank * 101)
    np.random.seed(args.seed + rank * 101)

    args.output.mkdir(parents=True, exist_ok=True)
    is_main = rank == 0

    # Verify sampler parity before touching simulation
    parity_err = check_parity_with_eval_adapter(args.init_from, dev_str)
    if is_main:
        print(f'[INIT] TwoPassPointMapCmdCFG forward vs denoise parity err = {parity_err:.3e}', flush=True)
    assert parity_err <= 1e-5, f'Sampler parity failed: {parity_err}'

    rl_env = RLPointMapEnv(num_envs=args.num_envs, seed=args.seed + rank * 1000, local_rank=local_rank, seconds=args.episode_seconds, noisy_depth=True)

    # Stage 0 single-branch Dc ('off', 1.0) serves as ref_sampler, warmup_sampler, and RL actor init
    base_ckpt = torch.load(args.init_from, map_location='cpu', weights_only=True)
    ref_model, diffusion, _ = load_pointmap_cmdcfg_policy(args.init_from, NORM_PATH, device=dev_str)
    ref_model.eval().requires_grad_(False)
    ref_sampler = TwoPassPointMapCmdCFG(ref_model, diffusion, 'off', 1.0).to(device).eval()
    warmup_sampler = ref_sampler

    critic = PrivilegedCritic(rl_env.critic_dim).to(device)
    critic_params = sum(p.numel() for p in critic.parameters())
    log_std_15 = torch.nn.Parameter(torch.full((15,), math.log(args.sigma_lower), device=device, dtype=torch.float32), requires_grad=False)

    if args.stage == 'rl':
        if not args.critic_ckpt or not args.critic_ckpt.is_file():
            raise FileNotFoundError(f'Missing critic warmup checkpoint: {args.critic_ckpt}')
        c_state = torch.load(args.critic_ckpt, map_location='cpu', weights_only=True)
        critic.load_state_dict(c_state['critic'], strict=True)
        actor, _, _ = load_pointmap_cmdcfg_policy(args.init_from, NORM_PATH, device=dev_str)
        actor.requires_grad_(True).train()
        ema_model = copy.deepcopy(actor).eval().requires_grad_(False)
        actor_sampler = TwoPassPointMapCmdCFG(actor, diffusion, 'off', 1.0).to(device)
        actor_opt = torch.optim.AdamW(actor.parameters(), lr=args.actor_lr, betas=(0.9, 0.999), weight_decay=1e-4)
        critic_opt = torch.optim.AdamW(critic.parameters(), lr=args.critic_lr if args.critic_lr < 2e-4 else 1e-4, weight_decay=1e-4)
    else:
        actor = None
        ema_model = None
        actor_sampler = None
        actor_opt = None
        critic_opt = torch.optim.AdamW(critic.parameters(), lr=args.critic_lr, weight_decay=1e-4)

    if world_size > 1:
        for p in critic.parameters():
            dist.broadcast(p.data, src=0)
        for b in critic.buffers():
            dist.broadcast(b.data, src=0)
        if actor is not None:
            for p in actor.parameters():
                dist.broadcast(p.data, src=0)
            dist.broadcast(log_std_15.data, src=0)

    log_std_min = math.log(0.035)
    log_std_max = math.log(0.080)
    za_fixed = torch.zeros((args.num_envs, HORIZON, ACTION_DIM), device=device, dtype=torch.float32)
    zs_fixed = torch.zeros((args.num_envs, HORIZON, CONTINUOUS_DIM), device=device, dtype=torch.float32)

    bc_iter = None
    bc_loader = None
    criterion = None
    off_iter = None
    off_loader = None
    za_off = None
    zs_off = None
    if args.stage == 'rl' and (args.beta_off > 0.0 or args.lambda_bc > 0.0):
        norm_json = json.loads(NORM_PATH.read_text())
        index_dict = json.loads(args.base_index.read_text())
        if args.extra_index and args.extra_index.is_file():
            index_dict.update(json.loads(args.extra_index.read_text()))
        train_ds = MultiSkillPointMapDataset(index_dict, 'train', norm_json)
        est_mb_per_iter = args.ppo_epochs * max(1, (args.num_envs * args.horizon) // max(1, args.ppo_mb))
        n_off_batches = max(500, args.max_iters * est_mb_per_iter + 200)
        if args.beta_off > 0.0:
            off_batches = list(balanced_batch_sampler(
                train_ds, args.off_batch, pair_ratio=0.0, num_batches=n_off_batches,
                seed=args.seed + 77, rank=rank, dagger_ratio=0.55, flat_onset_ratio=0.60,
                skill_weights=OFFLINE_ANCHOR_SKILL_WEIGHTS,
            ))
            off_loader = DataLoader(train_ds, batch_sampler=off_batches, num_workers=0, collate_fn=collate_pairs, pin_memory=False)
            off_iter = iter(off_loader)
            za_off = torch.zeros((args.off_batch, HORIZON, ACTION_DIM), device=device, dtype=torch.float32)
            zs_off = torch.zeros((args.off_batch, HORIZON, CONTINUOUS_DIM), device=device, dtype=torch.float32)
        if args.lambda_bc > 0.0:
            batches = list(balanced_batch_sampler(
                train_ds, args.bc_batch, pair_ratio=0.5, num_batches=n_off_batches,
                seed=args.seed + 55, rank=rank, dagger_ratio=0.55, flat_onset_ratio=0.65,
                skill_weights=DEFAULT_SKILL_WEIGHTS,
            ))
            bc_loader = DataLoader(train_ds, batch_sampler=batches, num_workers=0, collate_fn=collate_pairs, pin_memory=False)
            bc_iter = iter(bc_loader)
            criterion = FootholdLoss(norm_json).to(device)

    if is_main:
        print(json.dumps({
            'stage': args.stage,
            'world_size': world_size,
            'num_envs_per_gpu': args.num_envs,
            'horizon': args.horizon,
            'critic_dim': rl_env.critic_dim,
            'critic_dims': list(critic.dims),
            'critic_params': int(critic_params),
            'actor_params': int(sum(p.numel() for p in ref_model.parameters())),
            'episode_seconds': float(args.episode_seconds),
            'beta_off': float(args.beta_off),
            'off_batch': int(args.off_batch),
            'off_every': int(args.off_every),
            'terrain_counts': {k: rl_env.env_terrain_name.count(k) for k in sorted(set(rl_env.env_terrain_name))},
            'delay_curriculum_init': list(rl_env.delay_curriculum),
        }), flush=True)

    # Ep trackers
    ep_ret = torch.zeros(args.num_envs, device=device, dtype=torch.float32)
    ep_len = torch.zeros(args.num_envs, device=device, dtype=torch.long)
    ep_rew_hist = deque(maxlen=256)
    ep_len_hist = deque(maxlen=256)
    ep_fall_hist = deque(maxlen=256)

    ev_history = deque(maxlen=10)
    vloss_history = deque(maxlen=10)
    fall_roll10 = deque(maxlen=10)
    eprew_roll10 = deque(maxlen=10)
    consecutive_ev_ok = 0
    cur_lvl = 0
    lvl_cooldown = 0
    demote_streak = 0
    base_fall = None
    base_ep_rew = None
    beta_kl = float(args.beta_kl)
    t0 = time.time()

    # Check actor freeze invariant in warmup
    if args.smoke_test and args.stage == 'warmup':
        ref_snap = [p.detach().clone() for p in ref_model.parameters()]

    log_path = args.output / f'{args.stage}_log.jsonl'
    for it in range(1, args.max_iters + 1):
        it_start = time.time()
        if args.stage == 'warmup':
            rl_env.set_curriculum_level(0)
        else:
            rl_env.set_curriculum_level(cur_lvl)
            if it <= 15:
                cur_lr = args.actor_lr * (0.2 + 0.8 * (it - 1) / 14.0)
            else:
                prog = min(1.0, (it - 15) / max(1, args.max_iters - 15))
                cur_lr = args.actor_lr_min + 0.5 * (args.actor_lr - args.actor_lr_min) * (1.0 + math.cos(math.pi * prog))
            for pg in actor_opt.param_groups:
                pg['lr'] = float(cur_lr)
            if it <= args.sigma_hold_iters:
                cur_sigma = float(args.sigma_lower)
            else:
                s_prog = min(1.0, (it - args.sigma_hold_iters) / max(1, args.max_iters - args.sigma_hold_iters))
                cur_sigma = float(args.sigma_min) + 0.5 * (float(args.sigma_lower) - float(args.sigma_min)) * (1.0 + math.cos(math.pi * s_prog))
            log_std_15.data.fill_(math.log(cur_sigma))
        T, N = args.horizon, args.num_envs
        buf_priv = torch.zeros((T, N, rl_env.critic_dim), device=device, dtype=torch.float32)
        buf_rew = torch.zeros((T, N), device=device, dtype=torch.float32)
        buf_done = torch.zeros((T, N), device=device, dtype=torch.bool)
        buf_timeout = torch.zeros((T, N), device=device, dtype=torch.bool)
        buf_val = torch.zeros((T, N), device=device, dtype=torch.float32)
        buf_boot = torch.zeros((T, N), device=device, dtype=torch.float32)

        if args.stage == 'rl':
            buf_state = torch.zeros((T, N, HISTORY, 114), device=device, dtype=torch.float32)
            buf_vvalid = torch.zeros((T, N, HISTORY), device=device, dtype=torch.bool)
            buf_cmd = torch.zeros((T, N, HISTORY, 3), device=device, dtype=torch.float32)
            buf_uref = torch.zeros((T, N, HISTORY, UPPER_REFERENCE_DIM + 1), device=device, dtype=torch.float32)
            buf_pm = torch.zeros((T, N, 4, 4, 54, 96), device=device, dtype=torch.float32)
            buf_age = torch.zeros((T, N, 4), device=device, dtype=torch.float32)
            buf_act = torch.zeros((T, N, ACTION_DIM), device=device, dtype=torch.float32)
            buf_mu_old = torch.zeros((T, N, 15), device=device, dtype=torch.float32)
            buf_logp = torch.zeros((T, N), device=device, dtype=torch.float32)
            buf_ref_chunk = torch.zeros((T, N, 4, ACTION_DIM), device=device, dtype=torch.float32)
            buf_ready = torch.zeros((T, N), device=device, dtype=torch.bool)

        rew_part_acc = {}
        max_dq_seen = 0.0
        frac_dq16_acc = []
        delay_ms_acc = []
        rollout_sampler = warmup_sampler if args.stage == 'warmup' else actor_sampler
        rollout_sampler.eval()
        critic.eval()

        with torch.no_grad():
            for t in range(T):
                priv_t = rl_env.get_privileged_obs()
                val_t = critic(priv_t)
                obs_a, cmd_in, ready_mask = rl_env.build_actor_obs_and_commands()

                if obs_a is not None:
                    mu_chunk = rollout_sampler.denoise(obs_a, za_fixed, zs_fixed)[0][:, :4].float()
                    sigma_15 = torch.exp(torch.clamp(log_std_15, log_std_min, log_std_max))
                    active_mask = ready_mask & (rl_env.blend_steps > 20)
                    active_t = torch.as_tensor(active_mask, device=device, dtype=torch.bool)
                    noise_15 = torch.randn((N, 15), device=device, dtype=torch.float32) * sigma_15 * active_t.float().unsqueeze(-1)
                    act_a0 = mu_chunk[:, 0].clone()
                    act_a0[:, :15] = mu_chunk[:, 0, :15] + noise_15
                    if args.stage == 'rl':
                        ref_chunk = ref_sampler.denoise(obs_a, za_fixed, zs_fixed)[0][:, :4].float()
                        logp = -0.5 * (((act_a0[:, :15] - mu_chunk[:, 0, :15]) / sigma_15).square() + 2.0 * torch.log(sigma_15) + math.log(2.0 * math.pi)).sum(dim=-1)
                else:
                    mu_chunk = None
                    act_a0 = None
                    ref_chunk = None
                    active_mask = ready_mask
                    logp = torch.zeros(N, device=device, dtype=torch.float32)

                rew_t, dones, timeouts, final_priv = rl_env.step_physics(mu_chunk, act_a0, cmd_in, ready_mask)
                for rk in ('r_prog', 'r_fall', 'r_riser', 'r_tread', 'r_flat_high', 'r_hw', 'r_foot_pitch', 'r_down_safety', 'r_torque_margin', 'r_waist_track'):
                    rew_part_acc.setdefault(rk, []).append(rl_env.last_reward_parts[rk])
                max_dq_seen = max(max_dq_seen, rl_env.last_reward_parts['max_abs_dq'])
                frac_dq16_acc.append(rl_env.last_reward_parts['frac_dq_gt_16'])
                delay_ms_acc.append(rl_env.last_reward_parts['mean_delay_ms'])

                buf_priv[t] = priv_t
                buf_val[t] = val_t
                buf_rew[t] = rew_t
                buf_done[t] = dones
                buf_timeout[t] = timeouts
                if final_priv is not None and dones.any():
                    boot_v = critic(final_priv)
                    done_idx = dones.nonzero(as_tuple=False).flatten()
                    buf_boot[t, done_idx] = boot_v
                    # For non-timeout falls, boot is masked out by (1 - done), while timeouts bootstrap with boot_v

                if args.stage == 'rl' and obs_a is not None:
                    buf_state[t] = obs_a['state']
                    buf_vvalid[t] = obs_a['base_velocity_valid']
                    buf_cmd[t] = obs_a['command']
                    buf_uref[t] = obs_a['upper_reference']
                    buf_pm[t] = obs_a['pointmap']
                    buf_age[t] = obs_a['depth_age']
                    buf_act[t] = act_a0
                    buf_mu_old[t] = mu_chunk[:, 0, :15]
                    buf_logp[t] = logp
                    buf_ref_chunk[t] = ref_chunk
                    buf_ready[t] = torch.as_tensor(active_mask, device=device, dtype=torch.bool)

                ep_ret += rew_t
                ep_len += 1
                if dones.any():
                    d_ids = dones.nonzero(as_tuple=False).flatten().tolist()
                    for idx_d in d_ids:
                        ep_rew_hist.append(float(ep_ret[idx_d].item()))
                        ep_len_hist.append(int(ep_len[idx_d].item()))
                        ep_fall_hist.append(0.0 if bool(timeouts[idx_d].item()) else 1.0)
                        ep_ret[idx_d] = 0.0
                        ep_len[idx_d] = 0

            last_val = critic(rl_env.get_privileged_obs())

        # Compute GAE returns & advantages
        adv = torch.zeros((T, N), device=device, dtype=torch.float32)
        last_gae = torch.zeros(N, device=device, dtype=torch.float32)
        for t in reversed(range(T)):
            if t == T - 1:
                next_val = torch.where(buf_done[t], buf_boot[t], last_val)
            else:
                next_val = torch.where(buf_done[t], buf_boot[t], buf_val[t + 1])
            nonterminal = torch.where(buf_done[t] & (~buf_timeout[t]), torch.zeros_like(buf_rew[t]), torch.ones_like(buf_rew[t]))
            delta = buf_rew[t] + args.gamma * next_val * nonterminal - buf_val[t]
            last_gae = delta + args.gamma * args.gae_lambda * nonterminal * last_gae
            adv[t] = last_gae
        returns = adv + buf_val

        # Compute TRUE out-of-sample Explained Variance BEFORE updating critic
        flat_priv = buf_priv.reshape(-1, rl_env.critic_dim)
        flat_ret = returns.reshape(-1)
        flat_val = buf_val.reshape(-1)
        ev_pre = compute_explained_variance(flat_val, flat_ret, device, world_size)
        ev_history.append(ev_pre)

        # Update Critic RMS + train Critic
        critic.rms.update(flat_priv, world_size=world_size)
        critic.train()
        total_samples = flat_priv.shape[0]
        v_losses = []
        for _ in range(args.value_epochs):
            perm = torch.randperm(total_samples, device=device)
            for start in range(0, total_samples, args.value_mb):
                idx = perm[start : start + args.value_mb]
                v_pred = critic(flat_priv[idx])
                v_old = flat_val[idx]
                v_clipped = v_old + torch.clamp(v_pred - v_old, -0.2, 0.2)
                v_loss_unclipped = (v_pred - flat_ret[idx]).square()
                v_loss_clipped = (v_clipped - flat_ret[idx]).square()
                v_loss = 0.5 * torch.maximum(v_loss_unclipped, v_loss_clipped).mean()
                critic_opt.zero_grad(set_to_none=True)
                v_loss.backward()
                ddp_allreduce_grads(critic, world_size)
                nn.utils.clip_grad_norm_(critic.parameters(), 1.0)
                critic_opt.step()
                v_losses.append(float(v_loss.item()))

        mean_v_loss = ddp_mean_scalar(float(np.mean(v_losses)), device, world_size)
        vloss_history.append(mean_v_loss)
        mean_rew_step = ddp_mean_scalar(float(buf_rew.mean().item()), device, world_size)
        mean_ep_rew = float(np.mean(ep_rew_hist)) if ep_rew_hist else float(mean_rew_step * T)
        mean_ep_len = float(np.mean(ep_len_hist)) if ep_len_hist else float(T)
        fall_rate = ddp_mean_scalar(float(np.mean(ep_fall_hist)) if ep_fall_hist else 0.0, device, world_size)
        mean_ep_rew = ddp_mean_scalar(mean_ep_rew, device, world_size)
        mean_ep_len = ddp_mean_scalar(mean_ep_len, device, world_size)

        if args.stage == 'warmup':
            ev_roll = float(np.mean(ev_history))
            v_drift = (max(vloss_history) - min(vloss_history)) / max(1e-6, float(np.mean(vloss_history))) if len(vloss_history) == 10 else 1.0
            row = {
                'iter': it,
                'elapsed_s': round(time.time() - t0, 1),
                'iter_s': round(time.time() - it_start, 2),
                'ev': round(ev_pre, 4),
                'ev_roll10': round(ev_roll, 4),
                'v_loss': round(mean_v_loss, 5),
                'v_drift10': round(v_drift, 4),
                'mean_step_rew': round(mean_rew_step, 4),
                'mean_ep_rew': round(mean_ep_rew, 3),
                'mean_ep_len': round(mean_ep_len, 1),
                'fall_rate': round(fall_rate, 4),
                'mean_delay_ms': round(ddp_mean_scalar(float(np.mean(delay_ms_acc)), device, world_size), 2),
                'max_abs_dq': round(max_dq_seen, 2),
                'r_prog': round(ddp_mean_scalar(float(np.mean(rew_part_acc['r_prog'])), device, world_size), 4),
                'r_fall': round(ddp_mean_scalar(float(np.mean(rew_part_acc['r_fall'])), device, world_size), 4),
                'r_riser': round(ddp_mean_scalar(float(np.mean(rew_part_acc['r_riser'])), device, world_size), 4),
                'r_tread': round(ddp_mean_scalar(float(np.mean(rew_part_acc['r_tread'])), device, world_size), 4),
                'r_flat_high': round(ddp_mean_scalar(float(np.mean(rew_part_acc['r_flat_high'])), device, world_size), 4),
                'r_hw': round(ddp_mean_scalar(float(np.mean(rew_part_acc['r_hw'])), device, world_size), 4),
                'r_foot_pitch': round(ddp_mean_scalar(float(np.mean(rew_part_acc['r_foot_pitch'])), device, world_size), 4),
                'r_down_safety': round(ddp_mean_scalar(float(np.mean(rew_part_acc['r_down_safety'])), device, world_size), 4),
                'r_torque_margin': round(ddp_mean_scalar(float(np.mean(rew_part_acc['r_torque_margin'])), device, world_size), 4),
                'r_waist_track': round(ddp_mean_scalar(float(np.mean(rew_part_acc['r_waist_track'])), device, world_size), 4),
            }
            if is_main:
                print(json.dumps(row), flush=True)
                with log_path.open('a') as f:
                    f.write(json.dumps(row) + '\n')
                if it % 50 == 0 or it == args.max_iters:
                    torch.save({'critic': critic.state_dict(), 'iter': it, 'ev_roll10': ev_roll, 'critic_dim': rl_env.critic_dim}, args.output / f'critic_iter{it:03d}.pt')

            if it >= args.min_iters and ev_roll > args.ev_target:
                consecutive_ev_ok += 1
            else:
                consecutive_ev_ok = 0
            converged = consecutive_ev_ok >= 5
            # Broadcast stop decision from rank 0
            stop_flag = torch.tensor([1 if converged else 0], device=device, dtype=torch.int64)
            if world_size > 1:
                dist.broadcast(stop_flag, src=0)
            if int(stop_flag.item()) == 1:
                if is_main:
                    torch.save({'critic': critic.state_dict(), 'iter': it, 'ev_roll10': ev_roll, 'critic_dim': rl_env.critic_dim}, args.output / 'critic_warmup_final.pt')
                    print(f'STAGE1_CONVERGED at iter={it} ev_roll10={ev_roll:.4f} v_drift10={v_drift:.4f}', flush=True)
                break
            continue

        # ==============================================================
        # Stage 2: Joint RL update (Differentiable DDIM-PPO + KL + BC)
        # ==============================================================
        flat_ready = buf_ready.reshape(-1)
        ready_indices = flat_ready.nonzero(as_tuple=False).flatten()
        n_ready = int(ready_indices.numel())
        assert n_ready > 0, 'No ready steps in RL rollout'

        # Global normalization of advantages over active steps
        raw_adv = adv.reshape(-1)[ready_indices]
        if world_size > 1:
            st = torch.tensor([float(raw_adv.numel()), float(raw_adv.sum().item()), float((raw_adv * raw_adv).sum().item())], device=device, dtype=torch.float64)
            dist.all_reduce(st, op=dist.ReduceOp.SUM)
            cnt = max(1.0, float(st[0].item()))
            adv_m = float(st[1].item()) / cnt
            adv_s = math.sqrt(max(1e-8, float(st[2].item()) / cnt - adv_m * adv_m))
        else:
            adv_m = float(raw_adv.mean().item())
            adv_s = float(raw_adv.std(unbiased=False).item()) + 1e-8
        flat_adv = (adv.reshape(-1) - adv_m) / (adv_s + 1e-8)

        flat_state = buf_state.reshape(-1, HISTORY, 114)
        flat_vvalid = buf_vvalid.reshape(-1, HISTORY)
        flat_cmd = buf_cmd.reshape(-1, HISTORY, 3)
        flat_uref = buf_uref.reshape(-1, HISTORY, UPPER_REFERENCE_DIM + 1)
        flat_pm = buf_pm.reshape(-1, 4, 4, 54, 96)
        flat_age = buf_age.reshape(-1, 4)
        flat_act = buf_act.reshape(-1, ACTION_DIM)
        flat_mu_old = buf_mu_old.reshape(-1, 15)
        flat_logp = buf_logp.reshape(-1)
        flat_ref_chunk = buf_ref_chunk.reshape(-1, 4, ACTION_DIM)
        sigma_15_old = torch.exp(torch.clamp(log_std_15.detach(), log_std_min, log_std_max))

        actor.train()
        actor_sampler.train()
        ppo_losses, kls, k3_kls, kl_anchors, off_kls, clip_fracs, bc_losses = [], [], [], [], [], [], []
        early_stop_epoch = False

        za_mb = torch.zeros((args.ppo_mb, HORIZON, ACTION_DIM), device=device, dtype=torch.float32)
        zs_mb = torch.zeros((args.ppo_mb, HORIZON, CONTINUOUS_DIM), device=device, dtype=torch.float32)

        n_sync = n_ready
        if world_size > 1:
            n_t = torch.tensor([n_ready], device=device, dtype=torch.int64)
            dist.all_reduce(n_t, op=dist.ReduceOp.MIN)
            n_sync = int(n_t.item())
        n_steps_epoch = (n_sync // args.ppo_mb) * args.ppo_mb
        if n_steps_epoch == 0:
            n_steps_epoch = n_sync

        mb_idx = 0
        for ep_idx in range(args.ppo_epochs):
            if early_stop_epoch:
                break
            perm_r = ready_indices[torch.randperm(n_ready, device=device)[:n_steps_epoch]]
            for start in range(0, n_steps_epoch, args.ppo_mb):
                idx = perm_r[start : start + args.ppo_mb]
                m = int(idx.numel())
                if m < 8:
                    continue
                obs_mb = {
                    'state': flat_state[idx],
                    'base_velocity_valid': flat_vvalid[idx],
                    'command': flat_cmd[idx],
                    'upper_reference': flat_uref[idx],
                    'pointmap': flat_pm[idx],
                    'depth_age': flat_age[idx],
                }
                actor_opt.zero_grad(set_to_none=True)
                mu_new = actor_sampler.denoise(obs_mb, za_mb[:m], zs_mb[:m])[0][:, :4].float()
                sigma_15_cur = torch.exp(torch.clamp(log_std_15, log_std_min, log_std_max))
                logp_new = -0.5 * (((flat_act[idx, :15] - mu_new[:, 0, :15]) / sigma_15_cur).square() + 2.0 * torch.log(sigma_15_cur) + math.log(2.0 * math.pi)).sum(dim=-1)
                log_ratio = torch.clamp(logp_new - flat_logp[idx], -10.0, 10.0)
                ratio = torch.exp(log_ratio)
                mb_adv = flat_adv[idx]
                pg1 = -mb_adv * ratio
                pg2 = -mb_adv * torch.clamp(ratio, 1.0 - args.clip_eps, 1.0 + args.clip_eps)
                pg_loss = torch.maximum(pg1, pg2).mean()
                l_kl = F.mse_loss(mu_new[:, 0, :15], flat_ref_chunk[idx, 0, :15]) + 0.4 * F.mse_loss(mu_new[:, 1:, :15], flat_ref_chunk[idx, 1:, :15])
                l_arm = F.mse_loss(mu_new[:, :, 15:], flat_ref_chunk[idx, :, 15:])

                online_loss = pg_loss + beta_kl * l_kl + args.beta_arm * l_arm
                online_loss.backward()

                if args.beta_off > 0.0 and off_iter is not None and (mb_idx % max(1, args.off_every) == 0):
                    try:
                        raw_off, _, _ = next(off_iter)
                    except StopIteration:
                        off_iter = iter(off_loader)
                        raw_off, _, _ = next(off_iter)
                    batch_off = build_pointmaps_on_gpu(move(raw_off, device), augment=True)
                    obs_off = {k: v for k, v in batch_off['obs'].items() if k != 'command_valid'}
                    b_off = int(obs_off['state'].shape[0])
                    with torch.no_grad():
                        with torch.amp.autocast('cuda', dtype=torch.bfloat16):
                            ref_off = ref_sampler.denoise(obs_off, za_off[:b_off], zs_off[:b_off])[0][:, :4].float()
                    with torch.amp.autocast('cuda', dtype=torch.bfloat16):
                        mu_off = actor_sampler.denoise(obs_off, za_off[:b_off], zs_off[:b_off])[0][:, :4].float()
                    l_off = F.mse_loss(mu_off[:, :, :15], ref_off[:, :, :15]) + 2.0 * F.mse_loss(mu_off[:, :, 15:], ref_off[:, :, 15:])
                    (args.beta_off * max(1, args.off_every) * l_off).backward()
                    off_kls.append(float(l_off.item()))
                mb_idx += 1

                if args.lambda_bc > 0.0 and bc_iter is not None:
                    try:
                        raw_bc, _, _ = next(bc_iter)
                    except StopIteration:
                        bc_iter = iter(bc_loader)
                        raw_bc, _, _ = next(bc_iter)
                    batch_bc = build_pointmaps_on_gpu(move(raw_bc, device), augment=True)
                    obs_bc = batch_bc['obs']
                    obs_bc.pop('command_valid', None)
                    bc_adapter = LossAdapter(actor)
                    noise_bc = training_noise(batch_bc, diffusion)
                    with torch.cuda.amp.autocast(dtype=torch.bfloat16):
                        base_bc, _ = losses(bc_adapter, diffusion, batch_bc, noise_bc)
                        with torch.cuda.amp.autocast(enabled=False):
                            geom_bc = criterion(bc_adapter.predicted_state.float(), batch_bc['future_state'], batch_bc['height_scan'])
                        foot_bc = sum(FOOT_WEIGHTS[k] * v for k, v in geom_bc.items())
                        alpha_bc = 0.25 + 0.75 * diffusion.alpha_bar[noise_bc[1]].mean()
                    bc_loss = base_bc + alpha_bc * foot_bc
                    (args.lambda_bc * bc_loss).backward()
                else:
                    bc_loss = pg_loss.new_zeros(())
                ddp_allreduce_grads(actor, world_size)
                nn.utils.clip_grad_norm_(actor.parameters(), 1.0)
                actor_opt.step()
                with torch.no_grad():
                    for p_e, p_m in zip(ema_model.parameters(), actor.parameters()):
                        p_e.mul_(args.ema_rate).add_(p_m.data, alpha=1.0 - args.ema_rate)

                k3_kl = float(((ratio - 1.0) - log_ratio).mean().item())
                with torch.no_grad():
                    exact_kl = float((0.5 * (
                        ((mu_new[:, 0, :15] - flat_mu_old[idx]) / sigma_15_cur).square()
                        + (sigma_15_old / sigma_15_cur).square()
                        - 1.0
                        - 2.0 * torch.log(sigma_15_old / sigma_15_cur)
                    ).sum(dim=-1)).mean().item())
                cfrac = float(((ratio - 1.0).abs() > args.clip_eps).float().mean().item())
                ppo_losses.append(float(pg_loss.item()))
                kls.append(exact_kl)
                k3_kls.append(k3_kl)
                kl_anchors.append(float(l_kl.item()))
                clip_fracs.append(cfrac)
                bc_losses.append(float(bc_loss.item()))

                if ddp_mean_scalar(exact_kl, device, world_size) > args.kl_stop:
                    early_stop_epoch = True
                    break

        mean_kl = ddp_mean_scalar(float(np.mean(kls)) if kls else 0.0, device, world_size)
        # Deterministic 3-level progressive curriculum (0 -> 1 @ iter 31 -> 2 @ iter 91) with collapse guard
        fall_roll10.append(fall_rate)
        eprew_roll10.append(mean_ep_rew)
        target_lvl = 0 if it < 30 else (1 if it < 90 else 2)
        avg_fall10 = float(np.mean(fall_roll10))
        if len(fall_roll10) >= 5 and avg_fall10 >= 0.85:
            demote_streak += 1
            if demote_streak >= 3 and cur_lvl > 0:
                cur_lvl -= 1
                demote_streak = 0
        else:
            demote_streak = 0
            if cur_lvl < target_lvl:
                cur_lvl = target_lvl
        if world_size > 1:
            lvl_t = torch.tensor([cur_lvl], device=device, dtype=torch.int64)
            dist.broadcast(lvl_t, src=0)
            cur_lvl = int(lvl_t.item())

        row = {
            'iter': it,
            'elapsed_s': round(time.time() - t0, 1),
            'iter_s': round(time.time() - it_start, 2),
            'ev': round(ev_pre, 4),
            'v_loss': round(mean_v_loss, 5),
            'pg_loss': round(ddp_mean_scalar(float(np.mean(ppo_losses)), device, world_size), 5),
            'approx_kl': round(mean_kl, 5),
            'k3_kl': round(ddp_mean_scalar(float(np.mean(k3_kls)) if k3_kls else 0.0, device, world_size), 5),
            'kl_anchor': round(ddp_mean_scalar(float(np.mean(kl_anchors)), device, world_size), 5),
            'off_kl': round(ddp_mean_scalar(float(np.mean(off_kls)) if off_kls else 0.0, device, world_size), 6),
            'beta_kl': round(beta_kl, 4),
            'ppo_steps': int(len(kls)),
            'clip_frac': round(ddp_mean_scalar(float(np.mean(clip_fracs)), device, world_size), 4),
            'bc_loss': round(ddp_mean_scalar(float(np.mean(bc_losses)), device, world_size), 5),
            'mean_step_rew': round(mean_rew_step, 4),
            'mean_ep_rew': round(mean_ep_rew, 3),
            'mean_ep_len': round(mean_ep_len, 1),
            'fall_rate': round(fall_rate, 4),
            'actor_lr': round(float(actor_opt.param_groups[0]['lr']), 8),
            'curriculum_lvl': int(cur_lvl),
            'mean_sigma_15': round(float(torch.exp(torch.clamp(log_std_15, log_std_min, log_std_max)).mean().item()), 5),
            'mean_delay_ms': round(ddp_mean_scalar(float(np.mean(delay_ms_acc)), device, world_size), 2),
            'max_abs_dq': round(max_dq_seen, 2),
            'frac_dq_gt_16': round(ddp_mean_scalar(float(np.mean(frac_dq16_acc)), device, world_size), 5),
            'r_prog': round(ddp_mean_scalar(float(np.mean(rew_part_acc['r_prog'])), device, world_size), 4),
            'r_riser': round(ddp_mean_scalar(float(np.mean(rew_part_acc['r_riser'])), device, world_size), 4),
            'r_tread': round(ddp_mean_scalar(float(np.mean(rew_part_acc['r_tread'])), device, world_size), 4),
            'r_flat_high': round(ddp_mean_scalar(float(np.mean(rew_part_acc['r_flat_high'])), device, world_size), 4),
            'r_hw': round(ddp_mean_scalar(float(np.mean(rew_part_acc['r_hw'])), device, world_size), 4),
            'r_foot_pitch': round(ddp_mean_scalar(float(np.mean(rew_part_acc['r_foot_pitch'])), device, world_size), 4),
            'r_down_safety': round(ddp_mean_scalar(float(np.mean(rew_part_acc['r_down_safety'])), device, world_size), 4),
            'r_torque_margin': round(ddp_mean_scalar(float(np.mean(rew_part_acc['r_torque_margin'])), device, world_size), 4),
            'r_waist_track': round(ddp_mean_scalar(float(np.mean(rew_part_acc['r_waist_track'])), device, world_size), 4),
        }
        if is_main:
            print(json.dumps(row), flush=True)
            with log_path.open('a') as f:
                f.write(json.dumps(row) + '\n')

            if it % args.save_interval == 0 or it == args.max_iters:
                ckpt_file = args.output / f'rl_iter{it:03d}.pt'
                save_rl_actor_ckpt(ckpt_file, ema_model, base_ckpt, step=it, extra={'stage': 'rl', 'iter': it, 'seed': args.seed})
                sp = run_standing_probe(ckpt_file, args.probe_h5, device=dev_str, cfg_scale=1.0, cfg_mode='off')
                print(json.dumps({'ckpt': str(ckpt_file), 'standing_probe': sp}), flush=True)
                if it == args.max_iters:
                    save_rl_actor_ckpt(args.output / 'student_final.pt', ema_model, base_ckpt, step=it, extra={'stage': 'rl', 'iter': it, 'seed': args.seed})

        if world_size > 1:
            dist.barrier()

    if args.stage == 'warmup' and is_main and not (args.output / 'critic_warmup_final.pt').exists():
        torch.save({'critic': critic.state_dict(), 'iter': it, 'ev_roll10': float(np.mean(ev_history)), 'critic_dim': rl_env.critic_dim}, args.output / 'critic_warmup_final.pt')

    if args.smoke_test and args.stage == 'warmup':
        max_actor_diff = max(float((p1 - p2).abs().max().item()) for p1, p2 in zip(ref_snap, ref_model.parameters()))
        assert max_actor_diff == 0.0, f'Warmup modified actor weights: {max_actor_diff}'
        if is_main:
            print(f'SMOKE_WARMUP_OK max_actor_diff={max_actor_diff} ev={ev_pre:.4f}', flush=True)
    elif args.smoke_test and args.stage == 'rl' and is_main:
        print('SMOKE_RL_OK', flush=True)

    if world_size > 1:
        dist.destroy_process_group()


if __name__ == '__main__':
    main()
