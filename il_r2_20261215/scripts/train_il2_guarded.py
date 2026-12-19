"""Guarded small EMA-initialized action-chunk IL trial from verified online recovery windows."""
from __future__ import annotations

import argparse
import copy
from dataclasses import dataclass
import json
import math
from pathlib import Path
import sys
import time

import numpy as np

from collect_il2_windows import (
    ACTION_ATOL_RAD, BASELINE_SHA256, CONTROL_DT, HORIZON, JOINT_VELOCITY, LOAD_JOINTS,
    MAX_OBS_ABS_DQ_RAD_S, NORMALIZER_SHA256, OBSERVATION_SPEC, PHYSICS_DT, SATURATION_SUBSTEPS,
    STUDENT_PREVIOUS_TARGET, SUBSTEPS, TEACHER_SHA256, digest_observations, sha256_file, teacher_label,
)

SOURCE = Path('/data/g1_stairs_work')
BASELINE = SOURCE / 'multiskill_20261206/dp_final_r5_distill/student_final.pt'
NORMALIZER = SOURCE / 'g1_hardware_dp_20261123/normalizer.json'
STANDING_PROBE = SOURCE / 'g1_waist_d455_20261201/flat_clean_81301/episode_000.h5'
TERRAIN_WEIGHTS = {
    'flat': 0.18, 'stepping_stones_columns': 0.22, 'low_platforms': 0.18,
    'stairs_up': 0.12, 'stairs_down': 0.12, 'gap': 0.09, 'slopes': 0.09,
}

# Explicit split seed whitelists matching collect_il2_online.py
TRAIN_SEEDS = frozenset(range(61215011, 61215019))
VALIDATION_SEEDS = frozenset(range(61215031, 61215035))
ANCHOR_SEEDS = frozenset(range(61215051, 61215059))
SPLIT_SEED_WHITELIST = {
    'train': TRAIN_SEEDS,
    'validation': VALIDATION_SEEDS,
    'anchor': ANCHOR_SEEDS,
}

MIN_ANCHOR_DISTINCT_FRAMES_PER_TERRAIN = 64
MIN_ANCHOR_TRAJECTORIES_PER_TERRAIN = 8
MIN_FLAT_ZERO_CMD_FRAMES = 8
MIN_FLAT_MOVING_CMD_FRAMES = 8


@dataclass
class Episode:
    metadata: dict
    observation: dict
    target: np.ndarray | None
    online_tick_eid: np.ndarray | None = None


def load_archive(path: Path, state_mean: np.ndarray, state_std: np.ndarray) -> Episode:
    with np.load(path, allow_pickle=False) as data:
        meta = json.loads(str(data['metadata']))
        anchor = path.name == 'anchor.npz'
        schema = 'il2_online_anchor_v1' if anchor else 'il2_online_recovery_v3'
        source = 'student_sampler' if anchor else 'student_sampler_at_first_teacher_tick'
        if meta['schema'] != schema or meta['observation_source'] != source:
            raise ValueError(f'Wrong observation source or format in {path}')
        if meta['baseline_sha256'] != BASELINE_SHA256 or meta['normalizer_sha256'] != NORMALIZER_SHA256:
            raise ValueError(f'Mismatched R5 or normalizer in {path}')
        obs = {key: data[key] for key in OBSERVATION_SPEC}
        count = len(obs['state'])
        for key, (shape, dtype) in OBSERVATION_SPEC.items():
            value = obs[key]
            if value.shape != (count, *shape) or value.dtype != dtype or not np.isfinite(value).all():
                raise ValueError(f'Malformed observation {key} in {path}')
        if not count or digest_observations(obs) != meta['observation_sha256']:
            raise ValueError(f'Observation checksum mismatch in {path}')
        if anchor:
            tick_eid = np.asarray(data['online_tick_eid'])
            if tick_eid.shape != (count, 2) or tick_eid.dtype != np.int32:
                raise ValueError(f'Incomplete or malformed anchor clock in {path}')
            return Episode(meta, obs, None, tick_eid.copy())
        if (meta['sample_category'] != 'failure_recovery'
                or (meta['baseline_row']['passed'] and meta['baseline_row']['survived'])):
            raise ValueError(f'Maintenance cases cannot enter the failure-recovery dataset: {path}')
        if (not meta['terminal_row']['passed'] or not meta['terminal_row']['survived'] or meta['reset_ticks']
                or meta['terminal_row']['final_progress_from_origin_m'] < 4.0
                or meta['terminal_row']['max_lateral_from_initial_m'] > 3.5
                or meta['branch_prefix_sha256'] != meta['diagnostic_prefix_sha256']
                or meta['teacher_sha256'] != TEACHER_SHA256 or meta['control_dt'] != CONTROL_DT
                or meta['physics_dt'] != PHYSICS_DT):
            raise ValueError(f'Unverified recovery in {path}')
        if meta['label_source'] != 'stateless_hard_and_arm_clip_verified_against_500hz_delay_queue_before_slew':
            raise ValueError(f'Unexpected teacher label source: {path}')
        ticks, labels = data['teacher_tick'], data['teacher_pre_slew_label_rad']
        if len(ticks) != HORIZON or count != 1 or len(data['observation_tick']) != 1:
            raise ValueError(f'Incomplete recovery clock in {path}')
        offset = data['observation_tick'] - ticks[0]
        if (not np.array_equal(ticks, ticks[0] + np.arange(len(ticks)))
                or offset[0] != 0
                or labels.shape != (len(ticks), 29) or not np.isfinite(labels).all()):
            raise ValueError(f'Incomplete action horizon in {path}')
        delay = meta['delay_physics_ticks']
        expected = (ticks[:, None] * SUBSTEPS + np.arange(SUBSTEPS) - delay) // SUBSTEPS
        if not np.array_equal(data['applied_source_tick'], expected):
            raise ValueError(f'Invalid queue clock in {path}')
        raw, clipped = teacher_label(data['teacher_raw_action'], data['action_default_rad'], data['action_scale'],
                                     data['position_lower_rad'], data['position_upper_rad'])
        delayed = data['teacher_actual_delayed_clamped_rad']
        if (delayed.shape != (len(ticks), SUBSTEPS, 29)
                or not np.allclose(raw, data['teacher_raw_target_rad'], atol=ACTION_ATOL_RAD, rtol=0.0)
                or not np.allclose(raw, data['teacher_queue_target_rad'], atol=ACTION_ATOL_RAD, rtol=0.0)
                or not np.array_equal(labels, clipped)
                or not np.allclose(delayed, labels[:, None, :], atol=ACTION_ATOL_RAD, rtol=0.0)):
            raise ValueError(f'Invalid stateless clip or actual queued teacher targets in {path}')
        dq_histories = data['student_observed_dq_history_rad_s']
        dq_mean, dq_std = state_mean[JOINT_VELOCITY], state_std[JOINT_VELOCITY]
        if (dq_histories.shape != (len(ticks), 10, 29) or not np.isfinite(dq_histories).all()
                or not np.allclose(dq_histories[offset], obs['state'][:, :, JOINT_VELOCITY] * dq_std + dq_mean,
                                   atol=1.0e-5, rtol=0.0)):
            raise ValueError(f'Invalid student joint-velocity history in {path}')
        last_target = data['student_previous_target_history_rad']
        observed_target = (obs['state'][0, :, STUDENT_PREVIOUS_TARGET] * state_std[STUDENT_PREVIOUS_TARGET]
                           + state_mean[STUDENT_PREVIOUS_TARGET])
        if (last_target.shape != (10, 29) or not np.allclose(observed_target, last_target, atol=ACTION_ATOL_RAD, rtol=0.0)
                or (last_target < data['position_lower_rad'] - ACTION_ATOL_RAD).any()
                or (last_target > data['position_upper_rad'] + ACTION_ATOL_RAD).any()):
            raise ValueError(f'Invalid student pre-handover target history in {path}')
        tau = data['signed_effort_ratio']
        through_tail = len(ticks) * SUBSTEPS + delay
        if tau.shape != (meta['teacher_episode_ticks'], SUBSTEPS, len(LOAD_JOINTS)):
            raise ValueError(f'Invalid effort telemetry shape in {path}')
        flat = tau.reshape(-1, len(LOAD_JOINTS))
        if len(flat) < through_tail or not np.isfinite(flat).all():
            raise ValueError(f'Incomplete effort telemetry through queue drain in {path}')
        window = np.lib.stride_tricks.sliding_window_view(
            np.abs(flat[:through_tail]) >= 0.95, SATURATION_SUBSTEPS, axis=0
        )
        report = meta['window_audit']
        if (window.all(axis=-1).any() or max(report['max_four_tick_knee_extension_rad']) >= 1.2
                or (np.abs(dq_histories) > MAX_OBS_ABS_DQ_RAD_S).any() or 'rejection' in report):
            raise ValueError(f'Unsafe recovery trajectory in {path}')
        target = labels[None]
    return Episode(meta, obs, target)


def load_normalizer_stats(normalizer_path: Path = NORMALIZER) -> dict:
    if sha256_file(normalizer_path) != NORMALIZER_SHA256:
        raise ValueError('Unexpected R5 normalizer')
    fields = json.loads(normalizer_path.read_text())['fields']
    return {
        'state_mean': np.asarray(fields['state']['mean'], dtype=np.float32),
        'state_std': np.asarray(fields['state']['std'], dtype=np.float32),
        'cmd_mean': np.asarray(fields['command']['mean'], dtype=np.float32)[:3],
        'cmd_std': np.asarray(fields['command']['std'], dtype=np.float32)[:3],
        'act_mean': np.asarray(fields['action']['mean'], dtype=np.float32),
        'act_std': np.asarray(fields['action']['std'], dtype=np.float32),
    }


def validate_panel_splits(groups: dict) -> None:
    """Enforce exact split seed whitelists and cross-split mutual exclusion."""
    seeds = {'train': set(), 'validation': set(), 'anchor': set()}
    for split_name, episodes in groups.items():
        if split_name not in SPLIT_SEED_WHITELIST:
            raise ValueError(f'Unknown split {split_name}')
        allowed = SPLIT_SEED_WHITELIST[split_name]
        for ep in episodes:
            meta = ep.metadata
            meta_split = meta.get('split')
            seed = int(meta['seed'])
            if meta_split != split_name:
                raise ValueError(f'Split mismatch: expected {split_name}, got {meta_split}')
            if seed not in allowed:
                raise ValueError(f'Seed {seed} is outside whitelist for split {split_name}')
            seeds[split_name].add(seed)
    if seeds['train'] & seeds['validation'] or (seeds['train'] | seeds['validation']) & seeds['anchor']:
        raise ValueError('Overlapping terrain seeds across IL splits')


def load_panel(root: Path, normalizer_path: Path = NORMALIZER) -> dict:
    stats = load_normalizer_stats(normalizer_path)
    state_mean, state_std = stats['state_mean'], stats['state_std']
    groups = {'train': [], 'validation': [], 'anchor': []}
    ids = set()
    versions = set()
    for path in sorted(root.rglob('recovery_e*.npz')) + sorted(root.rglob('anchor.npz')):
        if not (path.parent / 'il2_manifest.json').is_file() or not (path.parent / 'result.json').is_file():
            raise ValueError(f'Incomplete collection case in {path.parent}')
        ep = load_archive(path, state_mean, state_std)
        meta = ep.metadata
        split_name = meta.get('split')
        if split_name not in SPLIT_SEED_WHITELIST:
            raise ValueError(f'Invalid split {split_name} in {path}')
        if int(meta['seed']) not in SPLIT_SEED_WHITELIST[split_name]:
            raise ValueError(f'Seed {meta["seed"]} not whitelisted for {split_name} in {path}')
        versions.add((meta['harness_source_sha256'], meta['hook_evaluator_sha256'], meta['collection_hook_sha256'],
                      meta['onboard']))
        if ep.target is None:
            key = ('anchor', meta['terrain'], meta['seed'], meta['delay_physics_ticks'])
        else:
            key = (meta['terrain'], meta['seed'], meta['env'])
        if key in ids or (ep.target is None) != (split_name == 'anchor'):
            raise ValueError(f'Invalid split or repeated episode in {path}')
        ids.add(key)
        groups[split_name].append(ep)
    if len(versions) != 1:
        raise ValueError('Inconsistent simulation harness versions or no samples')
    validate_panel_splits(groups)
    return groups


def audit_anchor_coverage(anchor_episodes: list[Episode], cmd_mean: np.ndarray, cmd_std: np.ndarray) -> dict:
    """Verify per-terrain anchor diversity: >=64 distinct (seed,env,tick), >=8 distinct (seed,env), flat standing+moving."""
    by_terrain: dict[str, list[Episode]] = {}
    for ep in anchor_episodes:
        by_terrain.setdefault(ep.metadata['terrain'], []).append(ep)

    if set(by_terrain) != set(TERRAIN_WEIGHTS):
        raise ValueError(f'Incomplete online multi-terrain anchor coverage: {sorted(by_terrain)}')

    coverage = {}
    for terrain in sorted(TERRAIN_WEIGHTS):
        triples = set()
        trajectories = set()
        flat_zero_triples = set()
        flat_moving_triples = set()
        for ep in by_terrain[terrain]:
            if ep.online_tick_eid is None or len(ep.online_tick_eid) != len(ep.observation['state']):
                raise ValueError(f'Missing online_tick_eid clock for anchor {terrain} seed={ep.metadata["seed"]}')
            seed = int(ep.metadata['seed'])
            cmd_raw = (ep.observation['command'][:, -1, :] * cmd_std + cmd_mean) if terrain == 'flat' else None
            for idx_row, (tick_val, eid_val) in enumerate(ep.online_tick_eid):
                t_i, e_i = int(tick_val), int(eid_val)
                triple = (seed, e_i, t_i)
                triples.add(triple)
                trajectories.add((seed, e_i))
                if cmd_raw is not None:
                    c_row = cmd_raw[idx_row]
                    if np.abs(c_row).max() < 1.0e-3:
                        flat_zero_triples.add(triple)
                    elif np.linalg.norm(c_row) > 0.05:
                        flat_moving_triples.add(triple)

        if len(triples) < MIN_ANCHOR_DISTINCT_FRAMES_PER_TERRAIN:
            raise ValueError(
                f'Anchor terrain {terrain} has {len(triples)} distinct (seed,env,tick) < {MIN_ANCHOR_DISTINCT_FRAMES_PER_TERRAIN}'
            )
        if len(trajectories) < MIN_ANCHOR_TRAJECTORIES_PER_TERRAIN:
            raise ValueError(
                f'Anchor terrain {terrain} has {len(trajectories)} distinct (seed,env) < {MIN_ANCHOR_TRAJECTORIES_PER_TERRAIN}'
            )
        entry = {
            'distinct_frames': len(triples),
            'distinct_trajectories': len(trajectories),
        }
        if terrain == 'flat':
            flat_zero = len(flat_zero_triples)
            flat_moving = len(flat_moving_triples)
            if flat_zero < MIN_FLAT_ZERO_CMD_FRAMES or flat_moving < MIN_FLAT_MOVING_CMD_FRAMES:
                raise ValueError(
                    f'Anchor flat coverage requires distinct standing>={MIN_FLAT_ZERO_CMD_FRAMES} and moving>={MIN_FLAT_MOVING_CMD_FRAMES}, '
                    f'got zero={flat_zero}, moving={flat_moving}'
                )
            entry['zero_cmd_frames'] = flat_zero
            entry['moving_cmd_frames'] = flat_moving
        coverage[terrain] = entry
    return coverage


def report_panel(groups: dict) -> dict:
    def summarize(episodes):
        terrains = sorted({ep.metadata['terrain'] for ep in episodes})
        return dict(episodes=len(episodes), seeds=sorted({ep.metadata['seed'] for ep in episodes}),
                    terrains={t: sum(ep.metadata['terrain'] == t for ep in episodes) for t in terrains},
                    windows=sum(len(ep.observation['state']) for ep in episodes))
    return {split: summarize(episodes) for split, episodes in groups.items()}


def enforce_panel(report: dict, groups: dict | None = None,
                  cmd_mean: np.ndarray | None = None, cmd_std: np.ndarray | None = None) -> dict | None:
    if report['train']['episodes'] < 16 or len(report['train']['seeds']) < 4:
        raise ValueError('Need 16 qualified training episodes from at least four seeds for this trial')
    if report['validation']['episodes'] < 8 or len(report['validation']['seeds']) < 2:
        raise ValueError('Need eight qualified offline validation episodes from at least two held-out seeds')
    for group in ('train', 'validation'):
        if set(report[group]['terrains']) != {'stairs_up', 'stairs_down'}:
            raise ValueError(f'Missing ascent or descent in the {group} panel')
    if set(report['anchor']['terrains']) != set(TERRAIN_WEIGHTS):
        raise ValueError('Incomplete online multi-terrain anchor coverage')
    if groups is not None:
        validate_panel_splits(groups)
        if cmd_mean is None or cmd_std is None:
            raise ValueError('cmd_mean and cmd_std required for anchor coverage audit')
        return audit_anchor_coverage(groups['anchor'], cmd_mean, cmd_std)
    return None


def build_recovery_schedule(
    train_episodes: list[Episode],
    batch_recovery: int,
    max_steps: int,
    max_repeats: int,
    min_steps: int,
    rng: np.random.Generator,
) -> tuple[list[list[tuple[Episode, int]]], dict]:
    """Build terrain-balanced recovery batches capped by per-sample repeat budget."""
    if batch_recovery < 2 or batch_recovery % 2 != 0:
        raise ValueError(f'batch_recovery must be even and >= 2 for 50/50 terrain balance, got {batch_recovery}')
    if max_repeats < 1 or max_steps < 1 or min_steps < 1:
        raise ValueError('max_repeats, max_steps, and min_steps must be positive')

    by_terrain: dict[str, list[Episode]] = {'stairs_down': [], 'stairs_up': []}
    for ep in train_episodes:
        t = ep.metadata['terrain']
        if t not in by_terrain:
            raise ValueError(f'Unexpected recovery terrain {t}')
        if len(ep.observation['state']) != 1:
            raise ValueError('Guarded recovery schedule expects 1 offset=0 frame per recovery episode')
        by_terrain[t].append(ep)

    if not by_terrain['stairs_down'] or not by_terrain['stairs_up']:
        raise ValueError('Both stairs_down and stairs_up recovery episodes are required')

    half = batch_recovery // 2
    min_terrain_n = min(len(v) for v in by_terrain.values())
    per_terrain_budget = max_repeats * min_terrain_n
    max_feasible_steps = (2 * per_terrain_budget) // batch_recovery
    effective_steps = min(max_steps, max_feasible_steps)
    if effective_steps < min_steps:
        raise ValueError(
            f'Insufficient balanced recovery budget: effective_steps={effective_steps} < min_steps={min_steps} '
            f'(min_terrain_n={min_terrain_n}, max_repeats={max_repeats}, batch_recovery={batch_recovery})'
        )

    per_terrain_needed = effective_steps * half
    draws_by_terrain: dict[str, list[Episode]] = {}
    counts: dict[int, int] = {}
    for t_name, eps in by_terrain.items():
        n_eps = len(eps)
        q, rem = divmod(per_terrain_needed, n_eps)
        seq: list[Episode] = []
        for _ in range(q):
            perm = rng.permutation(n_eps)
            seq.extend(eps[int(idx)] for idx in perm)
        if rem > 0:
            perm = rng.permutation(n_eps)[:rem]
            seq.extend(eps[int(idx)] for idx in perm)
        order = rng.permutation(len(seq))
        seq = [seq[int(idx)] for idx in order]
        draws_by_terrain[t_name] = seq
        for ep in seq:
            counts[id(ep)] = counts.get(id(ep), 0) + 1

    max_obs_repeats = max(counts.values())
    min_obs_repeats = min(counts.values())
    if max_obs_repeats > max_repeats:
        raise AssertionError(f'Internal error: max_obs_repeats {max_obs_repeats} > max_repeats {max_repeats}')

    schedule: list[list[tuple[Episode, int]]] = []
    for step_idx in range(effective_steps):
        sl = slice(step_idx * half, (step_idx + 1) * half)
        batch = [(ep, 0) for ep in draws_by_terrain['stairs_down'][sl]]
        batch.extend((ep, 0) for ep in draws_by_terrain['stairs_up'][sl])
        perm = rng.permutation(len(batch))
        schedule.append([batch[int(idx)] for idx in perm])

    stats = {
        'requested_max_steps': int(max_steps),
        'max_feasible_steps': int(max_feasible_steps),
        'effective_steps': int(effective_steps),
        'max_repeats_budget': int(max_repeats),
        'batch_recovery': int(batch_recovery),
        'min_terrain_episodes': int(min_terrain_n),
        'counts_by_terrain': {k: len(v) for k, v in by_terrain.items()},
        'draws_by_terrain': {k: len(v) for k, v in draws_by_terrain.items()},
        'sample_repeat_min': int(min_obs_repeats),
        'sample_repeat_max': int(max_obs_repeats),
    }
    return schedule, stats


def compute_eval_steps(effective_steps: int) -> list[int]:
    if effective_steps < 1:
        raise ValueError('effective_steps must be >= 1')
    return sorted({max(1, round(effective_steps / 3.0)), max(1, round(2.0 * effective_steps / 3.0)), effective_steps})


def select_best_eval(current_best: dict | None, step: int, metrics: dict) -> tuple[bool, tuple[float, float]]:
    ew = metrics['episode_weighted']
    score = (float(ew['first4_rad']), float(ew['all20_leg_rad']))
    if current_best is None:
        return True, score
    prev = (float(current_best['metrics']['episode_weighted']['first4_rad']),
            float(current_best['metrics']['episode_weighted']['all20_leg_rad']))
    return score < prev, score


def sample_rows(episodes: list, size: int, rng, skill_weights: dict | None = None) -> list:
    pools = {}
    for ep in episodes:
        meta = ep.metadata
        pools.setdefault(meta['terrain'], {}).setdefault(meta['seed'], []).append(ep)
    terrains = tuple(pools)
    probabilities = None
    if skill_weights:
        probabilities = np.asarray([skill_weights[t] for t in terrains])
        probabilities /= probabilities.sum()
    out = []
    for _ in range(size):
        terrain = rng.choice(terrains, p=probabilities)
        by_seed = pools[terrain]
        group = by_seed[rng.choice(list(by_seed))]
        ep = group[int(rng.integers(len(group)))]
        out.append((ep, int(rng.integers(len(ep.observation['state'])))))
    return out


def load_runtime():
    for relative in ('multiskill_20261206/scripts', 'g1_waist_heightmap_20261201/plan_b_pointmap',
                     'g1_waist_heightmap_20261201', 'g1_waist_d455_20261201', 'g1_reference_continuity_20261121/src'):
        sys.path.insert(0, str(SOURCE / relative))
    import isaacgym  # noqa: F401; must precede torch
    import torch
    return torch


def tensor_batch(torch, device, rows: list) -> dict:
    return {key: torch.from_numpy(np.stack([ep.observation[key][i] for ep, i in rows])).to(device)
            for key in OBSERVATION_SPEC}


def infer(torch, sampler, obs: dict) -> tuple:
    from policy import ACTION_DIM, CONTINUOUS_DIM
    count = len(obs['state'])
    device = obs['state'].device
    z_act = torch.zeros((count, HORIZON, ACTION_DIM), device=device)
    z_state = torch.zeros((count, HORIZON, CONTINUOUS_DIM), device=device)
    return sampler.denoise(obs, z_act, z_state)


def offline_errors(torch, sampler, device, validation: list, mean_a, std_a) -> dict:
    rows = []
    with torch.inference_mode():
        for ep in validation:
            obs = tensor_batch(torch, device, [(ep, i) for i in range(len(ep.target))])
            action, _ = infer(torch, sampler, obs)
            error = np.abs(action.float().cpu().numpy() * std_a + mean_a - ep.target)
            leg = error[..., :12]
            rows.append(dict(terrain=ep.metadata['terrain'], seed=ep.metadata['seed'], env=ep.metadata['env'],
                             t0_rad=float(leg[:, 0].mean()), t0_switch_rad=float(leg[0, 0].mean()),
                             first4_rad=float(leg[:, :4].mean()), later16_rad=float(leg[:, 4:].mean()),
                             all20_leg_rad=float(leg.mean()), all20_full_rad=float(error.mean())))
    keys = ('t0_rad', 't0_switch_rad', 'first4_rad', 'later16_rad', 'all20_leg_rad', 'all20_full_rad')
    aggregate = {m: float(np.mean([r[m] for r in rows])) for m in keys}
    by_seed = {str(s): {m: float(np.mean([r[m] for r in rows if r['seed'] == s])) for m in keys}
               for s in sorted({r['seed'] for r in rows})}
    return dict(by_episode=rows, episode_weighted=aggregate, by_seed=by_seed)


def save_candidate(torch, path: Path, weights: dict, baseline: dict, extra: dict) -> None:
    from policy import POLICY_FORMAT
    cpu_weights = {key: value.detach().cpu() for key, value in weights.items()}
    fields = ('diffusion', 'model_config', 'normalizer_sha256', 'manifest_sha256')
    payload = {key: baseline.get(key) for key in fields}
    payload.update(format=POLICY_FORMAT, step=extra['step'], seed=extra['seed'],
                   model=cpu_weights, ema=cpu_weights, extra=extra)
    tmp = path.with_suffix('.pending')
    try:
        torch.save(payload, tmp)
        tmp.rename(path)
    finally:
        tmp.unlink(missing_ok=True)


def run_train(args, groups: dict, panel: dict, anchor_coverage: dict,
              schedule: list, schedule_stats: dict, norm_stats: dict):
    if sha256_file(BASELINE) != BASELINE_SHA256 or sha256_file(NORMALIZER) != NORMALIZER_SHA256:
        raise ValueError('Runtime R5 weights or normalizer differ from collected rollouts')
    args.output.mkdir(parents=True, exist_ok=False)
    torch = load_runtime()
    from pointmap_cmdcfg import TwoPassPointMapCmdCFG, load_pointmap_cmdcfg_policy
    from pointmap_student_runtime import run_standing_probe
    import torch.nn.functional as F

    device = torch.device('cuda:0')
    torch.manual_seed(args.seed)
    rng = np.random.default_rng(args.seed + 17)
    started = time.monotonic()
    mean_a, std_a = norm_stats['act_mean'], norm_stats['act_std']
    baseline = torch.load(BASELINE, map_location='cpu', weights_only=True)
    ref_model, diffusion, info = load_pointmap_cmdcfg_policy(BASELINE, NORMALIZER, str(device))
    if info['checkpoint_sha256'] != BASELINE_SHA256:
        raise ValueError('Wrong initialization checkpoint')
    reference = TwoPassPointMapCmdCFG(ref_model, diffusion, 'off', 1.0).to(device).eval()
    student_model = copy.deepcopy(ref_model).eval().requires_grad_(True)
    ema_model = copy.deepcopy(ref_model).eval().requires_grad_(False)
    student = TwoPassPointMapCmdCFG(student_model, diffusion, 'off', 1.0).to(device).eval()
    ema_sampler = TwoPassPointMapCmdCFG(ema_model, diffusion, 'off', 1.0).to(device).eval()
    optimizer = torch.optim.AdamW(student_model.parameters(), lr=args.lr, weight_decay=0.0)
    per_tick = torch.ones((HORIZON,), device=device)
    per_tick[:4] = 3.0
    per_tick /= per_tick.mean()

    initial_probe = run_standing_probe(BASELINE, STANDING_PROBE, 'cuda:0', 1.0, 'off')
    if not initial_probe['passed']:
        raise RuntimeError(f'Baseline standing probe failed: {initial_probe}')

    validation = groups['validation']
    effective_steps = len(schedule)
    eval_steps = set(compute_eval_steps(effective_steps))
    report = dict(
        panel=panel,
        anchor_coverage=anchor_coverage,
        schedule_stats=schedule_stats,
        eval_steps=sorted(eval_steps),
        baseline_hash=BASELINE_SHA256,
        baseline_standing=initial_probe,
        baseline_offline=offline_errors(torch, reference, device, validation, mean_a, std_a),
    )

    log_path = args.output / 'train.jsonl'
    warmup = min(20, max(1, effective_steps // 4))
    best_eval: dict | None = None
    best_weights: dict | None = None
    final_offline: dict | None = None

    for step in range(1, effective_steps + 1):
        if step <= warmup:
            factor = 0.10 + 0.90 * step / warmup
        else:
            progress = (step - warmup) / max(1, effective_steps - warmup)
            factor = 0.1 + 0.45 * (1.0 + math.cos(math.pi * progress))
        optimizer.param_groups[0]['lr'] = args.lr * factor

        rows_anchor = sample_rows(groups['anchor'], args.batch_anchor, rng, TERRAIN_WEIGHTS)
        rows_recovery = schedule[step - 1]
        obs_anchor = tensor_batch(torch, device, rows_anchor)
        obs_recovery = tensor_batch(torch, device, rows_recovery)
        targets = np.stack([ep.target[index] for ep, index in rows_recovery])
        targets = torch.from_numpy((targets - mean_a) / std_a).to(device)

        optimizer.zero_grad(set_to_none=True)
        with torch.amp.autocast('cuda', dtype=torch.bfloat16):
            with torch.no_grad():
                anchor_action, anchor_state = infer(torch, reference, obs_anchor)
            pred_action, pred_state = infer(torch, student, obs_anchor)
            anchor_loss = (3.0 * F.mse_loss(pred_action[:, :4].float(), anchor_action[:, :4].float())
                           + 0.5 * F.mse_loss(pred_action[:, 4:].float(), anchor_action[:, 4:].float())
                           + 0.25 * F.mse_loss(pred_state.float(), anchor_state.float()))
            recovery_action, _ = infer(torch, student, obs_recovery)
            per_tick_loss = (recovery_action.float() - targets).square().mean(dim=(0, 2))
            recovery_loss = (per_tick_loss * per_tick).mean()
            loss = anchor_loss + args.recovery_weight * recovery_loss

        if not torch.isfinite(loss):
            raise RuntimeError(f'Nonfinite loss at step {step}')
        loss.backward()
        grad = torch.nn.utils.clip_grad_norm_(student_model.parameters(), 1.0, error_if_nonfinite=True)
        optimizer.step()
        decay = min(0.985, (1.0 + step) / (10.0 + step))
        with torch.no_grad():
            torch._foreach_lerp_(list(ema_model.parameters()), list(student_model.parameters()), 1.0 - decay)

        if step == 1 or step % 20 == 0 or step in eval_steps:
            row = dict(step=step, lr=args.lr * factor, grad_norm=float(grad), anchor=float(anchor_loss),
                       recovery=float(recovery_loss), recovery_by_tick=per_tick_loss.detach().cpu().tolist(),
                       seconds=round(time.monotonic() - started, 1))
            line = json.dumps(row)
            print(line, flush=True)
            with log_path.open('a') as handle:
                handle.write(line + '\n')

        if step in eval_steps:
            val_metrics = offline_errors(torch, ema_sampler, device, validation, mean_a, std_a)
            improved, score = select_best_eval(best_eval, step, val_metrics)
            if improved:
                best_eval = dict(step=step, score=list(score), metrics=val_metrics)
                best_weights = {k: v.detach().cpu().clone() for k, v in ema_model.state_dict().items()}
            if step == effective_steps:
                final_offline = val_metrics
            vrow = dict(
                event='val_checkpoint',
                step=step,
                improved=improved,
                best_step=best_eval['step'],
                episode_weighted=val_metrics['episode_weighted'],
                by_seed=val_metrics['by_seed'],
            )
            vline = json.dumps(vrow)
            print(vline, flush=True)
            with log_path.open('a') as handle:
                handle.write(vline + '\n')

    assert best_eval is not None and best_weights is not None and final_offline is not None
    candidate_path = args.output / 'candidate.pt'
    extra = dict(
        stage='il_round2_guarded_full_teacher_window',
        step=int(best_eval['step']),
        effective_steps=int(effective_steps),
        seed=args.seed,
        init_checkpoint_sha256=BASELINE_SHA256,
        training_panel=panel,
        anchor_coverage=anchor_coverage,
        schedule_stats=schedule_stats,
        lr=args.lr,
        recovery_weight=args.recovery_weight,
        initial_noise='zero',
        selected_by='validation_offline_episode_weighted_first4_then_all20',
    )
    save_candidate(torch, candidate_path, best_weights, baseline, extra)
    report['selected_step'] = best_eval['step']
    report['candidate_offline'] = best_eval['metrics']
    report['final_step'] = effective_steps
    report['final_offline'] = final_offline
    report['candidate_standing'] = run_standing_probe(candidate_path, STANDING_PROBE, 'cuda:0', 1.0, 'off')
    report['candidate_hash'] = sha256_file(candidate_path)
    (args.output / 'offline.json').write_text(json.dumps(report, indent=2) + '\n')
    if not report['candidate_standing']['passed']:
        raise RuntimeError(f'Candidate is blocked by the standing probe: {report["candidate_standing"]}')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--mode', required=True, choices=('verify', 'train'))
    parser.add_argument('--records', type=Path, required=True)
    parser.add_argument('--output', type=Path)
    parser.add_argument('--steps', type=int, default=120)
    parser.add_argument('--max-repeats-per-sample', type=int, default=8)
    parser.add_argument('--min-steps', type=int, default=4)
    parser.add_argument('--batch-anchor', type=int, default=32)
    parser.add_argument('--batch-recovery', type=int, default=8)
    parser.add_argument('--lr', type=float, default=7.5e-6)
    parser.add_argument('--recovery-weight', type=float, default=0.35)
    parser.add_argument('--seed', type=int, default=61215001)
    args = parser.parse_args()

    norm_stats = load_normalizer_stats(NORMALIZER)
    groups = load_panel(args.records, NORMALIZER)
    panel = report_panel(groups)
    anchor_coverage = enforce_panel(panel, groups, norm_stats['cmd_mean'], norm_stats['cmd_std'])
    schedule_rng = np.random.default_rng(args.seed + 101)
    schedule, schedule_stats = build_recovery_schedule(
        groups['train'],
        batch_recovery=args.batch_recovery,
        max_steps=args.steps,
        max_repeats=args.max_repeats_per_sample,
        min_steps=args.min_steps,
        rng=schedule_rng,
    )
    print(json.dumps(dict(
        panel=panel,
        anchor_coverage=anchor_coverage,
        schedule_stats=schedule_stats,
        eval_steps=compute_eval_steps(len(schedule)),
    ), indent=2), flush=True)
    if args.mode == 'train':
        if args.output is None or min(args.steps, args.batch_anchor, args.batch_recovery) < 1:
            parser.error('Training requires an output directory and positive steps/batch sizes')
        run_train(args, groups, panel, anchor_coverage, schedule, schedule_stats, norm_stats)


if __name__ == '__main__':
    main()
