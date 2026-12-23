"""Track 1B: small frozen closed-loop vyaw counterfactual (3 separate processes per terrain).

Runs on y7000p-ts inside the RPL runtime. Outputs only to /tmp/r6e_y7000p_vyaw_verify/.
Closed-loop is reported separately from offline input-sensitivity (Track 1A).
"""
from __future__ import annotations

import argparse
import copy
import hashlib
import json
import math
import sys
import time
import types
from pathlib import Path

REPO = Path('/home/zky/RPL_eval_20261024')
HOLO = REPO / 'thirdparty/holosoma/src/holosoma'
for p in (str(HOLO), str(REPO)):
    if p not in sys.path:
        sys.path.insert(0, p)

import isaacgym  # noqa: E402,F401
from isaacgym import gymapi  # noqa: E402,F401
import numpy as np  # noqa: E402
import torch  # noqa: E402

OUT = Path('/tmp/r6e_y7000p_vyaw_verify')
FRAME_DIM = 115
HIST = 5
OFF = {'vyaw': 32, 'vx': 34, 'vy': 35, 'stand': 36}


def log(*a):
    print(*a, flush=True)


def build_cfg(ckpt_path: Path, terrain: str, num_envs: int, seconds: float, seed: int,
              friction_static: float, friction_dynamic: float):
    from holosoma.config_types.experiment import ExperimentConfig
    from holosoma.config_values.logger import disabled
    from dataclasses import replace

    ckpt = torch.load(ckpt_path, map_location='cpu', weights_only=True)
    cfg = copy.deepcopy(ckpt['experiment_config'])
    cfg['training'].update(num_envs=num_envs, headless=True, seed=seed, export_onnx=False)
    cfg['robot']['motion']['motion_file'] = str(REPO / 'rpl_training/data/motions/g1/falcon_accad_all')
    cfg['termination']['terms'].pop('motion_end', None)
    cfg['simulator']['config']['sim']['max_episode_length_s'] = seconds + 0.04
    cfg['simulator']['config']['debug_viz'] = False
    cfg['simulator']['config']['bridge']['enabled'] = False
    cfg['simulator']['config']['virtual_gantry']['enabled'] = False
    terr = cfg['terrain']['terrain_term']
    terr.update(
        num_rows=10,
        num_cols=max(1, math.ceil(num_envs / 10)),
        max_init_terrain_level=9,
        curriculum=True,
        spacing_size=8.0,
        border_size=12.0,
        static_friction=friction_static,
        dynamic_friction=friction_dynamic,
        terrain_config={terrain: 1.0},
    )
    terr['spawn'].update(
        randomize_tiles=True,
        xy_offset_range=0.05,
        xy_offset_range_x_masked=[-0.05, 0.05],
        xy_offset_range_y_masked=[-0.05, 0.05],
    )
    cfg['curriculum'] = {
        'params': {'num_compute_average_epl': 1000},
        'setup_terms': {'average_episode_tracker': {
            'func': 'holosoma.managers.curriculum.terms.locomotion:AverageEpisodeLengthTracker',
            'params': {},
        }},
        'reset_terms': {}, 'step_terms': {},
    }
    cfg['randomization'] = {
        'setup_terms': {'setup_action_delay_buffers': {
            'func': 'holosoma.managers.randomization.terms.locomotion:setup_action_delay_buffers',
            'params': {'enabled': False, 'ctrl_delay_step_range': [0, 0]},
        }},
        'reset_terms': {}, 'step_terms': {},
    }
    cfg['command']['params']['ee_force_config']['enabled'] = False
    loco = cfg['command']['setup_terms']['locomotion_command']['params']
    loco.update(stand_prob=0.0, stand_prob_terrain={}, zero_fix_waist_yaw_prob=1.0,
                zero_fix_waist_roll_prob=1.0, zero_fix_waist_pitch_prob=1.0)
    ranges = loco['command_ranges']
    ranges.update(lin_vel_x=[0.45, 0.45], lin_vel_y=[0., 0.], ang_vel_yaw=[0., 0.],
                  heading=[0., 0.], base_height=[0., 0.], waist_yaw=[0., 0.],
                  waist_roll=[0., 0.], waist_pitch=[0., 0.])
    cfg['camera'] = {'terms': {}, 'image_show': False}
    cfg['sensor'] = {}
    cfg['plugin'] = {}
    result = replace(ExperimentConfig(**cfg), logger=disabled)
    return ckpt, result


def quat_yaw(q):
    # q: [..., 4] xyzw
    x, y, z, w = q[..., 0], q[..., 1], q[..., 2], q[..., 3]
    return torch.atan2(2.0 * (w * z + x * y), 1.0 - 2.0 * (y * y + z * z))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--model', required=True, choices=['gap', 'stones', 'stairs'])
    ap.add_argument('--vyaw', type=float, required=True)
    ap.add_argument('--num-envs', type=int, default=8)
    ap.add_argument('--seconds', type=float, default=8.0)
    ap.add_argument('--seed', type=int, default=61229901)
    ap.add_argument('--gs', type=float, default=1.0)
    ap.add_argument('--gd', type=float, default=0.85)
    ap.add_argument('--output-dir', type=Path, default=OUT / 'closedloop_out')
    args = ap.parse_args()

    paths = {
        'gap': OUT / 'gap.pt',
        'stones': next((REPO / 'rpl_training/data/models/stepping_stones_columns').glob('*/model_74998.pt')),
        'stairs': next((REPO / 'rpl_training/data/models/stairs_up').glob('*/model_74998.pt')),
    }
    terrains = {'gap': 'gap', 'stones': 'stepping_stones_columns', 'stairs': 'stairs_up'}
    level_map = {
        'gap': [2, 3, 4, 5, 2, 3, 4, 5],
        'stones': [1, 2, 3, 4, 1, 2, 3, 4],
        'stairs': [0, 0, 0, 0, 0, 0, 0, 0],
    }
    ckpt_path = paths[args.model]
    terrain = terrains[args.model]
    sha = hashlib.sha256(ckpt_path.read_bytes()).hexdigest()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    start_time = time.time()
    target = args.vyaw

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    ckpt, cfg = build_cfg(ckpt_path, terrain, args.num_envs, args.seconds, args.seed, args.gs, args.gd)

    from holosoma.utils.sim_utils import setup_simulation_environment
    from holosoma.agents.modules.module_utils import setup_ppo_actor_module
    from holosoma.utils.rotations import quat_rotate_inverse

    env, device, _ = setup_simulation_environment(cfg, 'cuda:0')
    sim = env.simulator
    state = env.terrain_manager.get_state('locomotion_terrain')
    n = args.num_envs
    ids = torch.arange(n, device=device)
    levels = level_map[args.model][:n]
    state._terrain_levels[:] = torch.tensor(levels, device=device)
    state._terrain_types[:] = ids // 10
    state.refresh_env_origins()
    for eptr, actor in zip(sim.envs, sim.robot_handles):
        props = sim.gym.get_actor_rigid_shape_properties(eptr, actor)
        for prop in props:
            prop.friction = 1.0
        sim.gym.set_actor_rigid_shape_properties(eptr, actor, props)

    env.set_is_evaluating()
    command = env.command_manager.commands
    # Desired per-env commands: env 0..3 fwd+vyaw, env 4..7 pure_turn.
    vx_target = torch.zeros(n, device=device)
    vy_target = torch.zeros(n, device=device)
    vyaw_target = torch.zeros(n, device=device)
    stand_target = torch.ones(n, device=device)
    role = ['fwd_vyaw'] * 4 + ['pure_turn'] * 4
    vx_target[:4] = 0.45
    vyaw_target[:] = target

    def set_command():
        command.zero_()
        command[:, 0] = vx_target
        command[:, 1] = vy_target
        command[:, 2] = vyaw_target
        command[:, 4] = stand_target

    set_command()
    env.reset_all()
    set_command()

    # Patch the locomotion command term so env.is_evaluating=True does not zero the
    # yaw-rate command every step (HeadingLocomotionCommand._update_ang_vel_from_heading
    # sets commands[:,2]=0 in eval mode) and so commands stay constant across resets.
    loco_term = env.command_manager.get_state('locomotion_command')
    patch_info = {
        'patched': 'HeadingLocomotionCommand step/reset/_resample/_update_ang_vel_from_heading set to no-op',
        'reason': 'keep constant per-env (vx, vy, vyaw, stand) command through closed-loop rollout; '
                  'otherwise eval-mode heading controller overwrites commands[:,2] with 0 each step',
        'upper_body_ref_pose_step_preserved': True,
    }
    loco_term.step = types.MethodType(lambda self: None, loco_term)
    loco_term.reset = types.MethodType(lambda self, env_ids: None, loco_term)
    loco_term._resample = types.MethodType(lambda self, env_ids: None, loco_term)
    loco_term._update_ang_vel_from_heading = types.MethodType(lambda self, env_ids=None: None, loco_term)

    env._compute_observations()
    obs = env.obs_buf_dict

    # init state hash (robot + terrain; command channels not included since perception_obs/robot state only)
    hash_tensors = {
        'robot_root_states': sim.robot_root_states.detach().cpu().numpy().astype('<f4'),
        'dof_pos': sim.dof_pos.detach().cpu().numpy().astype('<f4'),
        'dof_vel': sim.dof_vel.detach().cpu().numpy().astype('<f4'),
        'terrain_levels': state._terrain_levels.detach().cpu().numpy().astype('<i8'),
        'terrain_types': state._terrain_types.detach().cpu().numpy().astype('<i8'),
        'perception_obs': obs['perception_obs'].detach().cpu().numpy().astype('<f4'),
    }
    terr_obj = getattr(state, '_terrain', None) or getattr(state, 'terrain', None)
    if terr_obj is not None and getattr(terr_obj, 'height_field_raw', None) is not None:
        hash_tensors['terrain_height_field_raw'] = np.asarray(terr_obj.height_field_raw, dtype='<i2')
    hh = hashlib.sha256()
    hash_components = {}
    for k in sorted(hash_tensors):
        hh.update(k.encode())
        hh.update(str(hash_tensors[k].shape).encode())
        hh.update(np.ascontiguousarray(hash_tensors[k]).tobytes())
        hash_components[k] = hashlib.sha256(np.ascontiguousarray(hash_tensors[k]).tobytes()).hexdigest()
    init_state_sha256 = hh.hexdigest()

    # actors
    actors = {}
    actor_cfgs = {}
    for key, nact in [('lower_body', 15), ('upper_body', 14)]:
        acfg = getattr(cfg.algo.config.module_dict, 'actor_' + key)
        actor_cfgs[key] = acfg
        histories = {k: cfg.observation.groups[k].history_length for k in acfg.input_dim}
        m = setup_ppo_actor_module(env.observation_manager.get_obs_dims(), acfg, nact,
                                   0.8 if key == 'lower_body' else 0.6, device, histories)
        m.load_state_dict(ckpt['actor_model_state_dict'][key], strict=True)
        actors[key] = m.eval()

    def full_action(obs_dict):
        acts = []
        for key in ['lower_body', 'upper_body']:
            packed = torch.cat([obs_dict[k] for k in actor_cfgs[key].input_dim], dim=1)
            acts.append(actors[key].act_inference({'actor_obs': packed}))
        return torch.cat(acts, dim=1)

    import subprocess

    def gpu_used_mib():
        try:
            txt = subprocess.check_output(
                ['nvidia-smi', '--query-gpu=memory.used', '--format=csv,noheader,nounits'],
                timeout=10).decode().strip().splitlines()
            return float(txt[0])
        except Exception:
            return None

    dt = float(env.dt)
    steps = round(args.seconds / dt)
    mid = steps // 2
    live = np.ones(n, dtype=bool)
    death_step = np.full(n, -1, dtype=int)
    # per-env accumulators
    cnt = np.zeros((n, 3), dtype=np.float64)  # full, seg0, seg1
    sum_yaw = np.zeros((n, 3))
    sum_vx = np.zeros((n, 3))
    sum_vy = np.zeros((n, 3))
    min_h = np.full(n, np.inf)
    int_yaw = np.zeros(n)
    int_vy = np.zeros(n)
    max_action = np.zeros(n)
    init_root = sim.robot_root_states.detach().cpu().numpy().copy()
    last_root = init_root.copy()
    last_yaw = quat_yaw(sim.robot_root_states[:, 3:7]).detach().cpu().numpy().copy()
    cmd_max_abs_diff = 0.0
    obs_cmd_max_abs_diff = 0.0
    mem_samples = [gpu_used_mib()]
    intended = torch.stack([vx_target, vy_target, vyaw_target, stand_target], dim=1)
    idx_cmd = [(HIST - 1) * FRAME_DIM + OFF['vx'], (HIST - 1) * FRAME_DIM + OFF['vy'],
               (HIST - 1) * FRAME_DIM + OFF['vyaw'], (HIST - 1) * FRAME_DIM + OFF['stand']]

    # initial obs command read check
    oh = obs['actor_state_obs']
    obs_cmd_max_abs_diff = max(obs_cmd_max_abs_diff,
                               float((oh[:, idx_cmd] - intended).abs().max()))

    with torch.inference_mode():
        for step in range(steps):
            set_command()
            cmd_max_abs_diff = max(cmd_max_abs_diff, float((command[:, [0, 1, 2, 4]] - intended).abs().max()))
            action = full_action(obs)
            max_action = np.maximum(max_action, action.abs().amax(1).detach().cpu().numpy())
            obs, rew, reset, extras = env.step({'actions': action})
            root = sim.robot_root_states
            q = root[:, 3:7]
            lin_b = quat_rotate_inverse(q, root[:, 7:10], w_last=True)
            ang_b = quat_rotate_inverse(q, root[:, 10:13], w_last=True)
            height = state.base_heights.reshape(-1)
            yaw_rate = ang_b[:, 2].detach().cpu().numpy()
            vxb = lin_b[:, 0].detach().cpu().numpy()
            vyb = lin_b[:, 1].detach().cpu().numpy()
            hv = height.detach().cpu().numpy()
            root_np = root.detach().cpu().numpy()
            bad = reset.detach().cpu().numpy().astype(bool)
            yaw_now = quat_yaw(q).detach().cpu().numpy()
            for e in range(n):
                if live[e] and bad[e]:
                    death_step[e] = step
                if live[e] and not bad[e]:
                    seg = 0 if step < mid else 1
                    for s in (0, 2):
                        pass
                    cnt[e, 0] += 1
                    sum_yaw[e, 0] += yaw_rate[e]
                    sum_vx[e, 0] += vxb[e]
                    sum_vy[e, 0] += vyb[e]
                    cnt[e, 1 + seg] += 1
                    sum_yaw[e, 1 + seg] += yaw_rate[e]
                    sum_vx[e, 1 + seg] += vxb[e]
                    sum_vy[e, 1 + seg] += vyb[e]
                    min_h[e] = min(min_h[e], hv[e])
                    int_yaw[e] += yaw_rate[e] * dt
                    int_vy[e] += vyb[e] * dt
                    last_root[e] = root_np[e]
                    last_yaw[e] = yaw_now[e]
            # obs command readback on all envs (uses command channels of h=4)
            oh = obs['actor_state_obs']
            obs_cmd_max_abs_diff = max(obs_cmd_max_abs_diff,
                                       float((oh[:, idx_cmd] - intended).abs().max()))
            live &= ~bad
            if step % 50 == 0:
                mem_samples.append(gpu_used_mib())
                log(json.dumps({'model': args.model, 'vyaw': target, 'step': step, 'planned': steps,
                                'alive': int(live.sum())}))
            if not live.any():
                break

    mem_samples.append(gpu_used_mib())
    peak_mem = max([v for v in mem_samples if v is not None] or [0.0])
    rows = []
    for e in range(n):
        c_full, c_s0, c_s1 = cnt[e]
        denom = np.maximum(cnt[e], 1.0)
        mean_yaw = sum_yaw[e] / denom
        mean_vx = sum_vx[e] / denom
        mean_vy = sum_vy[e] / denom
        net_dyaw_wrapped = float(math.atan2(
            math.sin(last_yaw[e] - quat_yaw(torch.tensor(init_root[e, 3:7]).unsqueeze(0)).item()),
            math.cos(last_yaw[e] - quat_yaw(torch.tensor(init_root[e, 3:7]).unsqueeze(0)).item())))
        ratio = (float(mean_yaw[0] / target) if abs(target) > 1e-9 else None)
        ratio_s0 = (float(mean_yaw[1] / target) if abs(target) > 1e-9 else None)
        ratio_s1 = (float(mean_yaw[2] / target) if abs(target) > 1e-9 else None)
        is_neg_control = role[e] == 'pure_turn' and abs(target) < 1e-9
        rows.append({
            'env': e,
            'role': role[e],
            'is_static_negative_control': bool(is_neg_control),
            'terrain_level': int(levels[e]),
            'steps_completed': int(c_full),
            'survived': bool(death_step[e] == -1),
            'death_step': int(death_step[e]),
            'mean_body_yaw_rate_rad_s_full': float(mean_yaw[0]),
            'mean_body_yaw_rate_rad_s_seg0': float(mean_yaw[1]),
            'mean_body_yaw_rate_rad_s_seg1': float(mean_yaw[2]),
            'vyaw_tracking_ratio_full': ratio,
            'vyaw_tracking_ratio_seg0': ratio_s0,
            'vyaw_tracking_ratio_seg1': ratio_s1,
            'pass_35_full': (bool(ratio is not None and ratio >= 0.35)),
            'pass_35_seg0': (bool(ratio_s0 is not None and ratio_s0 >= 0.35)),
            'pass_35_seg1': (bool(ratio_s1 is not None and ratio_s1 >= 0.35)),
            'mean_body_vx_m_s_full': float(mean_vx[0]),
            'vx_tracking_ratio_full': (float(mean_vx[0] / 0.45) if role[e] == 'fwd_vyaw' else None),
            'mean_body_vy_m_s_full': float(mean_vy[0]),
            'actual_body_dyaw_integrated_rad': float(int_yaw[e]),
            'actual_body_dyaw_net_rad': net_dyaw_wrapped,
            'actual_body_dy_m_world': float(last_root[e, 1] - init_root[e, 1]),
            'actual_body_dy_body_integrated_m': float(int_vy[e]),
            'actual_body_dx_m_world': float(last_root[e, 0] - init_root[e, 0]),
            'min_base_height_m': float(min_h[e]) if np.isfinite(min_h[e]) else None,
            'max_abs_action': float(max_action[e]),
        })

    def agg(group):
        rs = [r for r in rows if r['role'] == group]
        if not rs:
            return {}
        def mean_of(key):
            vals = [r[key] for r in rs if r[key] is not None]
            return float(np.mean(vals)) if vals else None
        def frac(key):
            vals = [r[key] for r in rs if r[key] is not None]
            return float(np.mean(vals)) if vals else None
        return {
            'n_envs': len(rs),
            'survived_mean': mean_of('survived'),
            'survived_count': int(sum(1 for r in rs if r['survived'])),
            'steps_completed_mean': mean_of('steps_completed'),
            'mean_body_yaw_rate_rad_s_full': mean_of('mean_body_yaw_rate_rad_s_full'),
            'mean_body_yaw_rate_rad_s_seg0': mean_of('mean_body_yaw_rate_rad_s_seg0'),
            'mean_body_yaw_rate_rad_s_seg1': mean_of('mean_body_yaw_rate_rad_s_seg1'),
            'vyaw_tracking_ratio_full': mean_of('vyaw_tracking_ratio_full'),
            'vyaw_tracking_ratio_seg0': mean_of('vyaw_tracking_ratio_seg0'),
            'vyaw_tracking_ratio_seg1': mean_of('vyaw_tracking_ratio_seg1'),
            'pass_35_full_frac': frac('pass_35_full'),
            'pass_35_seg0_frac': frac('pass_35_seg0'),
            'pass_35_seg1_frac': frac('pass_35_seg1'),
            'mean_body_vx_m_s_full': mean_of('mean_body_vx_m_s_full'),
            'vx_tracking_ratio_full': mean_of('vx_tracking_ratio_full'),
            'mean_body_vy_m_s_full': mean_of('mean_body_vy_m_s_full'),
            'actual_body_dyaw_integrated_rad': mean_of('actual_body_dyaw_integrated_rad'),
            'actual_body_dyaw_net_rad': mean_of('actual_body_dyaw_net_rad'),
            'actual_body_dy_m_world': mean_of('actual_body_dy_m_world'),
            'actual_body_dy_body_integrated_m': mean_of('actual_body_dy_body_integrated_m'),
            'actual_body_dx_m_world': mean_of('actual_body_dx_m_world'),
            'min_base_height_m_min': float(min(r['min_base_height_m'] for r in rs if r['min_base_height_m'] is not None)),
            'max_abs_action_max': float(max(r['max_abs_action'] for r in rs)),
        }

    result = {
        'track': '1B_closedloop_vyaw_counterfactual',
        'model': args.model,
        'terrain': terrain,
        'checkpoint': str(ckpt_path),
        'checkpoint_sha256': sha,
        'target_vyaw_rad_s': target,
        'num_envs': n,
        'seconds': args.seconds,
        'dt': dt,
        'steps_planned': steps,
        'seed': args.seed,
        'args': {'gs': args.gs, 'gd': args.gd},
        'friction': {
            'cfg_terrain_static_friction': args.gs,
            'cfg_terrain_dynamic_friction': args.gd,
            'robot_rigid_shape_friction_override': 1.0,
            'note': 'terrain static/dynamic set on TriangleMeshParams; robot rigid shape friction=1.0 as in screen_teachers',
        },
        'terrain_requested': terrain,
        'levels': levels,
        'role_assignment': {'envs_0_3': 'fwd_vyaw (vx=0.45, vy=0, vyaw=target, stand=1)',
                            'envs_4_7': 'pure_turn (vx=0, vy=0, vyaw=target, stand=1; target=0 is static negative control)'},
        'observed_terrain': {
            'terrain_config': dict(cfg.terrain.terrain_term.terrain_config),
            'spacing_size': float(cfg.terrain.terrain_term.spacing_size),
            'raw_base_height_terrain_mask': list(cfg.terrain.terrain_term.raw_base_height_terrain_mask),
            'gap_size_max': getattr(cfg.terrain.terrain_term, 'gap_size_max', None),
            'gap_depth_range': getattr(cfg.terrain.terrain_term, 'gap_depth_range', None),
            'spawn': {k: getattr(cfg.terrain.terrain_term.spawn, k) for k in
                      ['randomize_tiles', 'xy_offset_range', 'xy_offset_range_x_masked', 'xy_offset_range_y_masked']},
            'terrain_names': state.terrain_type_names,
            'levels': levels,
        },
        'command_patch': patch_info,
        'init_state_sha256': init_state_sha256,
        'init_state_hash_components': hash_components,
        'assertions': {
            'cmd_max_abs_diff_lt_1e5': bool(cmd_max_abs_diff < 1e-5),
            'cmd_max_abs_diff': float(cmd_max_abs_diff),
            'obs_cmd_max_abs_diff': float(obs_cmd_max_abs_diff),
        },
        'aggregate': {'fwd_vyaw': agg('fwd_vyaw'), 'pure_turn': agg('pure_turn')},
        'episode_rows': rows,
        'runtime': {
            'torch': torch.__version__, 'cuda_version': torch.version.cuda,
            'gpu': torch.cuda.get_device_name(0),
            'peak_allocated_mib': torch.cuda.max_memory_allocated() / 1024 ** 2,
            'peak_reserved_mib': torch.cuda.max_memory_reserved() / 1024 ** 2,
            'peak_device_used_mib_nvidia_smi': peak_mem,
            'nvidia_smi_samples_mib': mem_samples,
            'wall_s': time.time() - start_time,
        },
    }
    out_json = args.output_dir / f'{args.model}_vyaw_{target:+.2f}.json'
    out_json.write_text(json.dumps(result, indent=2, ensure_ascii=False))
    log('RESULT_JSON', str(out_json))
    sim.gym.destroy_sim(sim.sim)


if __name__ == '__main__':
    main()
