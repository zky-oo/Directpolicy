"""Track 1A: offline same-state counterfactual teacher-input sensitivity for frozen vyaw.

Runs on y7000p-ts inside the RPL runtime. All outputs go to /tmp/r6e_y7000p_vyaw_verify/.
"""
from __future__ import annotations

import argparse
import copy
import hashlib
import json
import math
import os
import sys
import time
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


def group_slice(name):
    if name == 'all':
        return slice(0, 29)
    if name == 'lower_body':
        return slice(0, 15)
    if name == 'upper_body':
        return slice(15, 29)
    if name == 'hip_yaw':
        return [2, 8]
    raise KeyError(name)


def delta_metrics(delta, groups=('all', 'lower_body', 'upper_body', 'hip_yaw')):
    """delta: [K, 29] tensor."""
    out = {}
    for g in groups:
        sl = group_slice(g)
        d = delta[:, sl] if isinstance(sl, slice) else delta[:, sl]
        l2 = d.norm(dim=1)
        out[g] = {
            'l2_mean': float(l2.mean()),
            'l2_max': float(l2.max()),
            'l2_min': float(l2.min()),
            'linf_max': float(d.abs().max()),
            'mae_mean': float(d.abs().mean()),
        }
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--model', required=True, choices=['gap', 'stones', 'stairs'])
    ap.add_argument('--num-envs', type=int, default=4)
    ap.add_argument('--seconds', type=float, default=2.5)
    ap.add_argument('--seed', type=int, default=61229901)
    ap.add_argument('--k', type=int, default=64)
    ap.add_argument('--min-step', type=int, default=25)
    ap.add_argument('--output-dir', type=Path, default=OUT / 'offline_out')
    args = ap.parse_args()

    paths = {
        'gap': OUT / 'gap.pt',
        'stones': next((REPO / 'rpl_training/data/models/stepping_stones_columns').glob('*/model_74998.pt')),
        'stairs': next((REPO / 'rpl_training/data/models/stairs_up').glob('*/model_74998.pt')),
    }
    terrains = {'gap': 'gap', 'stones': 'stepping_stones_columns', 'stairs': 'stairs_up'}
    level_map = {'gap': [2, 3, 4, 5], 'stones': [1, 2, 3, 4], 'stairs': [0, 0, 0, 0]}
    ckpt_path = paths[args.model]
    terrain = terrains[args.model]
    sha = hashlib.sha256(ckpt_path.read_bytes()).hexdigest()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    start_time = time.time()

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    ckpt, cfg = build_cfg(ckpt_path, terrain, args.num_envs, args.seconds, args.seed, 1.0, 0.85)

    from holosoma.utils.sim_utils import setup_simulation_environment
    from holosoma.agents.modules.module_utils import setup_ppo_actor_module
    from holosoma.utils.rotations import quat_rotate_inverse

    env, device, _ = setup_simulation_environment(cfg, 'cuda:0')
    sim = env.simulator
    state = env.terrain_manager.get_state('locomotion_terrain')
    ids = torch.arange(args.num_envs, device=device)
    levels = (level_map[args.model] * ((args.num_envs + 3) // 4))[:args.num_envs]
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

    import subprocess

    def gpu_used_mib():
        try:
            txt = subprocess.check_output(
                ['nvidia-smi', '--query-gpu=memory.used', '--format=csv,noheader,nounits'],
                timeout=10).decode().strip().splitlines()
            return float(txt[0])
        except Exception:
            return None

    mem_samples = [gpu_used_mib()]

    def set_command(vx=0.45, vy=0.0, vyaw=0.0, stand=1.0):
        command.zero_()
        command[:, 0] = vx
        command[:, 1] = vy
        command[:, 2] = vyaw
        command[:, 4] = stand

    set_command()
    env.reset_all()
    set_command()
    env._compute_observations()
    obs = env.obs_buf_dict

    # --- layout verification against the real runtime env ---
    layout_check = {}
    st = obs['actor_state_obs']
    for name, off in OFF.items():
        i = (HIST - 1) * FRAME_DIM + off
        col = {'vyaw': 2, 'vx': 0, 'vy': 1, 'stand': 4}[name]
        d = (st[:, i] - command[:, col]).abs().max().item()
        layout_check[name] = {'idx': i, 'max_abs_diff_vs_command': d,
                              'obs': st[:, i].detach().cpu().tolist(),
                              'cmd': command[:, col].detach().cpu().tolist()}
    # perturb current command vyaw and recompute obs: check readback delta
    set_command(vx=0.45, vy=0.0, vyaw=0.30, stand=1.0)
    env._compute_observations()
    st_p = env.obs_buf_dict['actor_state_obs']
    idx_vyaw = (HIST - 1) * FRAME_DIM + OFF['vyaw']
    idx_vx = (HIST - 1) * FRAME_DIM + OFF['vx']
    layout_check['env_cmd_perturb_vyaw_plus0.30'] = {
        'idx': idx_vyaw,
        'delta_obs': (st_p[:, idx_vyaw] - st[:, idx_vyaw]).detach().cpu().tolist(),
        'expected': 0.30,
        'max_abs_err': float(((st_p[:, idx_vyaw] - st[:, idx_vyaw]) - 0.30).abs().max()),
        'vx_delta_max_abs': float((st_p[:, idx_vx] - st[:, idx_vx]).abs().max()),
    }
    # direct snapshot tensor perturb/readback
    snap_tmp = st.clone()
    snap_tmp[:, idx_vyaw] += 0.30
    layout_check['tensor_perturb_readback'] = {
        'max_abs_err': float(((snap_tmp[:, idx_vyaw] - st[:, idx_vyaw]) - 0.30).abs().max())
    }
    # verify h ordering: last frame == current command; older frames remain previous command values
    layout_check['frame_order'] = {
        'vyaw_by_frame': [float(st_p[0, h * FRAME_DIM + OFF['vyaw']]) for h in range(HIST)],
        'vx_by_frame': [float(st_p[0, h * FRAME_DIM + OFF['vx']]) for h in range(HIST)],
        'stand_by_frame': [float(st_p[0, h * FRAME_DIM + OFF['stand']]) for h in range(HIST)],
    }
    # restore command / recompute; history will flush during rollout
    set_command()
    env._compute_observations()
    obs = env.obs_buf_dict

    # --- load actors ---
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

    # --- rollout and snapshot collection ---
    dt = float(env.dt)
    steps = round(args.seconds / dt)
    live = np.ones(args.num_envs, dtype=bool)
    snaps_state, snaps_perc, snaps_meta = [], [], []
    terminated_step = np.full(args.num_envs, -1, dtype=int)
    with torch.inference_mode():
        for step in range(steps):
            set_command()
            action = full_action(obs)
            obs, rew, reset, extras = env.step({'actions': action})
            bad = reset.detach().cpu().numpy().astype(bool)
            for e in np.flatnonzero(live & bad):
                terminated_step[e] = step
            live &= ~bad
            if step >= args.min_step and len(snaps_state) < args.k:
                for e in np.flatnonzero(live):
                    if len(snaps_state) >= args.k:
                        break
                    snaps_state.append(obs['actor_state_obs'][e].detach().cpu().clone())
                    snaps_perc.append(obs['perception_obs'][e].detach().cpu().clone())
                    snaps_meta.append({'env': int(e), 'step': int(step)})
            if step % 25 == 0:
                mem_samples.append(gpu_used_mib())
                log(json.dumps({'model': args.model, 'step': step, 'planned': steps,
                                'alive': int(live.sum()), 'snaps': len(snaps_state)}))
            if not live.any():
                break

    k_actual = len(snaps_state)
    state_batch = torch.stack(snaps_state).to(device) if k_actual else torch.zeros(0, 575, device=device)
    perc_batch = torch.stack(snaps_perc).to(device) if k_actual else torch.zeros(0, 160, device=device)

    # --- offline frozen-actor counterfactuals ---
    def set_channels(base, ch, value, frames=range(HIST)):
        out = base.clone()
        for h in frames:
            out[:, h * FRAME_DIM + OFF[ch]] = value
        return out

    def eval_state(state_in, perc_in):
        # build obs dict matching actor_cfgs input_dim
        res = {}
        for key in ['lower_body', 'upper_body']:
            packed = torch.cat([state_in if k == 'actor_state_obs' else perc_in for k in actor_cfgs[key].input_dim], dim=1)
            res[key] = actors[key].act_inference({'actor_obs': packed})
        return torch.cat([res['lower_body'], res['upper_body']], dim=1)

    metrics = {}
    with torch.inference_mode():
        a0 = eval_state(state_batch, perc_batch)
        # baseline equivalence: real env obs state baseline through actor vs single-frame? baseline is a0
        conditions = {}
        # full-history vyaw sweep
        for v in [0.30, 0.20, 0.0, -0.20, -0.30]:
            conditions[f'vyaw_full_{v:+.2f}'] = (set_channels(state_batch, 'vyaw', v), perc_batch)
        # single-frame h=4 vyaw: h=0..3 fixed 0.0, h=4 set
        for v in [0.30, 0.0, -0.30]:
            s = set_channels(state_batch, 'vyaw', 0.0, frames=range(0, HIST - 1))
            s = set_channels(s, 'vyaw', v, frames=[HIST - 1])
            conditions[f'vyaw_h4_{v:+.2f}'] = (s, perc_batch)
        # vx positive control at vx0=0.45 and vx0=0.0 (full history)
        for vx0 in [0.45, 0.0]:
            for dvx in [0.20, 0.0, -0.20]:
                s = set_channels(state_batch, 'vx', vx0 + dvx)
                conditions[f'vx_{vx0:.2f}_{vx0 + dvx:.2f}'] = (s, perc_batch)
        # vy negative control (full history)
        for v in [0.20, 0.0, -0.20]:
            conditions[f'vy_full_{v:+.2f}'] = (set_channels(state_batch, 'vy', v), perc_batch)

        acts = {}
        for cname, (s_in, p_in) in conditions.items():
            acts[cname] = eval_state(s_in, p_in)
            delta = acts[cname] - a0
            metrics[cname] = {
                'command_value': cname,
                'delta_vs_baseline': delta_metrics(delta),
            }
        # pair & antisymmetry metrics
        def pair_metrics(a_pos, a_neg, label):
            d_all = a_pos - a_neg
            u = a_pos - a0
            v = -(a_neg - a0)
            un = u.flatten(1).norm(dim=1)
            vn = v.flatten(1).norm(dim=1)
            cos_per = (u * v).flatten(1).sum(1) / (un * vn).clamp_min(1e-12)
            cos_global = float((u * v).sum() / ((u.norm() * v.norm()).clamp_min(1e-12)))
            metrics[f'pair_{label}'] = {
                'plus_minus_l2': delta_metrics(d_all),
                'antisym_cos_per_sample': {
                    'mean': float(cos_per.mean()), 'min': float(cos_per.min()), 'max': float(cos_per.max())
                },
                'antisym_cos_global': cos_global,
                'plus_norm_mean_all': float(un.mean()),
                'minus_norm_mean_all': float(vn.mean()),
            }

        pair_metrics(acts['vyaw_full_+0.30'], acts['vyaw_full_-0.30'], 'vyaw_full_0.30')
        pair_metrics(acts['vyaw_full_+0.20'], acts['vyaw_full_-0.20'], 'vyaw_full_0.20')
        pair_metrics(acts['vyaw_h4_+0.30'], acts['vyaw_h4_-0.30'], 'vyaw_h4_0.30')
        pair_metrics(acts['vx_0.45_0.65'], acts['vx_0.45_0.25'], 'vx_0.45_pm0.20')
        pair_metrics(acts['vy_full_+0.20'], acts['vy_full_-0.20'], 'vy_full_0.20')

        # relative sensitivity ||da(vyaw=±0.30)|| / ||da(vx=±0.20)|| (all 29 joints)
        denom = 0.5 * (acts['vx_0.45_0.65'] - a0).norm(dim=1).mean() + 0.5 * (acts['vx_0.45_0.25'] - a0).norm(dim=1).mean()
        num_plus = (acts['vyaw_full_+0.30'] - a0).norm(dim=1).mean()
        num_minus = (acts['vyaw_full_-0.30'] - a0).norm(dim=1).mean()
        num_mean = 0.5 * (num_plus + num_minus)
        metrics['relative_sensitivity'] = {
            'numerator_vyaw_pm0.30_mean_l2': float(num_mean),
            'numerator_vyaw_plus0.30_mean_l2': float(num_plus),
            'numerator_vyaw_minus0.30_mean_l2': float(num_minus),
            'denominator_vx_pm0.20_mean_l2': float(denom),
            'ratio_sym': float(num_mean / denom) if denom > 0 else None,
            'ratio_plus': float(num_plus / denom) if denom > 0 else None,
            'ratio_minus': float(num_minus / denom) if denom > 0 else None,
        }

        # first linear layer column norms at h=4 (reference only)
        col_norms = {}
        for key in ['lower_body', 'upper_body']:
            m = actors[key]
            am = m.actor_module
            lin = am.module[0]
            enc_prefix = getattr(am, 'encoder_output_dim', 0) if getattr(am, 'encoder', None) is not None else 0
            per_h = {}
            for h in range(HIST):
                per_h[f'h{h}'] = {}
                for ch, off in OFF.items():
                    col = enc_prefix + h * FRAME_DIM + off
                    per_h[f'h{h}'][ch] = {
                        'col_index': int(col),
                        'l2_norm': float(lin.weight[:, col].norm()),
                    }
            col_norms[key] = {'encoder_output_dim': int(enc_prefix), 'first_linear_in': int(lin.in_features),
                              'columns': per_h}

    # Peak memory / env info
    mem_samples.append(gpu_used_mib())
    peak_device_used_mib = max([v for v in mem_samples if v is not None] or [0.0])
    gpu_name = torch.cuda.get_device_name(0)
    result = {
        'track': '1A_offline_counterfactual',
        'model': args.model,
        'terrain': terrain,
        'checkpoint': str(ckpt_path),
        'checkpoint_sha256': sha,
        'levels': levels,
        'num_envs': args.num_envs,
        'seconds': args.seconds,
        'dt': dt,
        'steps': steps,
        'seed': args.seed,
        'friction_static': 1.0,
        'friction_dynamic': 0.85,
        'observed_terrain': {
            'terrain_config': dict(cfg.terrain.terrain_term.terrain_config),
            'spacing_size': float(cfg.terrain.terrain_term.spacing_size),
            'raw_base_height_terrain_mask': list(cfg.terrain.terrain_term.raw_base_height_terrain_mask),
            'gap_size_max': getattr(cfg.terrain.terrain_term, 'gap_size_max', None),
            'gap_depth_range': getattr(cfg.terrain.terrain_term, 'gap_depth_range', None),
            'spawn': {k: getattr(cfg.terrain.terrain_term.spawn, k) for k in
                      ['randomize_tiles', 'xy_offset_range', 'xy_offset_range_x_masked', 'xy_offset_range_y_masked']},
            'levels': levels,
            'terrain_names': state.terrain_type_names,
        },
        'dof_names': list(sim.dof_names),
        'hip_yaw_indices': [i for i, n in enumerate(sim.dof_names) if 'hip_yaw' in n],
        'observation_layout': {
            'frame_dim': FRAME_DIM, 'history_time_major': True,
            'offsets': OFF, 'h4_indices': {k: (HIST - 1) * FRAME_DIM + v for k, v in OFF.items()},
        },
        'layout_check': layout_check,
        'snapshot': {
            'k_requested': args.k, 'k_collected': k_actual,
            'min_step': args.min_step,
            'envs': sorted(set(m['env'] for m in snaps_meta)),
            'steps': sorted(set(m['step'] for m in snaps_meta)),
            'terminated_step_per_env': terminated_step.tolist(),
            'meta_head': snaps_meta[:8],
        },
        'metrics': metrics,
        'first_linear_column_norms_h4_ref_only': col_norms,
        'runtime': {
            'torch': torch.__version__,
            'cuda_version': torch.version.cuda,
            'gpu': gpu_name,
            'cuda_device': torch.cuda.get_device_name(0),
            'device_used': str(device),
            'peak_allocated_mib': torch.cuda.max_memory_allocated() / 1024 ** 2,
            'peak_reserved_mib': torch.cuda.max_memory_reserved() / 1024 ** 2,
            'peak_device_used_mib_nvidia_smi': peak_device_used_mib,
            'nvidia_smi_samples_mib': mem_samples,
            'wall_s': time.time() - start_time,
        },
    }
    out_json = args.output_dir / f'{args.model}_offline.json'
    out_json.write_text(json.dumps(result, indent=2, ensure_ascii=False))
    log('RESULT_JSON', str(out_json))
    sim.gym.destroy_sim(sim.sim)


if __name__ == '__main__':
    main()
