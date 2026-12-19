"""Small EMA-initialized action-chunk IL trial from verified online recovery windows."""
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


@dataclass
class Episode:
    metadata: dict
    observation: dict
    target: np.ndarray | None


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
            if len(data['online_tick_eid']) != count:
                raise ValueError(f'Incomplete anchor clock in {path}')
            return Episode(meta, obs, None)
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


def load_panel(root: Path) -> dict:
    if sha256_file(NORMALIZER) != NORMALIZER_SHA256:
        raise ValueError('Unexpected R5 normalizer')
    state_fields = json.loads(NORMALIZER.read_text())['fields']['state']
    state_mean, state_std = (np.asarray(state_fields[key], dtype=np.float32) for key in ('mean', 'std'))
    groups = {'train': [], 'validation': [], 'anchor': []}
    ids = set()
    versions = set()
    for path in sorted(root.rglob('recovery_e*.npz')) + sorted(root.rglob('anchor.npz')):
        if not (path.parent / 'il2_manifest.json').is_file() or not (path.parent / 'result.json').is_file():
            raise ValueError(f'Incomplete collection case in {path.parent}')
        ep = load_archive(path, state_mean, state_std)
        meta = ep.metadata
        versions.add((meta['harness_source_sha256'], meta['hook_evaluator_sha256'], meta['collection_hook_sha256'],
                      meta['onboard']))
        if ep.target is None:
            key = ('anchor', meta['terrain'], meta['seed'], meta['delay_physics_ticks'])
        else:
            key = (meta['terrain'], meta['seed'], meta['env'])
        if key in ids or (ep.target is None) != (meta['split'] == 'anchor'):
            raise ValueError(f'Invalid split or repeated episode in {path}')
        ids.add(key)
        groups[meta['split']].append(ep)
    if len(versions) != 1:
        raise ValueError('Inconsistent simulation harness versions or no samples')
    seeds = {split: {ep.metadata['seed'] for ep in episodes} for split, episodes in groups.items()}
    if seeds['train'] & seeds['validation'] or (seeds['train'] | seeds['validation']) & seeds['anchor']:
        raise ValueError('Overlapping terrain seeds across IL splits')
    return groups


def report_panel(groups: dict) -> dict:
    def summarize(episodes):
        terrains = sorted({ep.metadata['terrain'] for ep in episodes})
        return dict(episodes=len(episodes), seeds=sorted({ep.metadata['seed'] for ep in episodes}),
                    terrains={t: sum(ep.metadata['terrain'] == t for ep in episodes) for t in terrains},
                    windows=sum(len(ep.observation['state']) for ep in episodes))
    return {split: summarize(episodes) for split, episodes in groups.items()}


def enforce_panel(report: dict) -> None:
    if report['train']['episodes'] < 16 or len(report['train']['seeds']) < 4:
        raise ValueError('Need 16 qualified training episodes from at least four seeds for this trial')
    if report['validation']['episodes'] < 8 or len(report['validation']['seeds']) < 2:
        raise ValueError('Need eight qualified offline validation episodes from at least two held-out seeds')
    for group in ('train', 'validation'):
        if set(report[group]['terrains']) != {'stairs_up', 'stairs_down'}:
            raise ValueError(f'Missing ascent or descent in the {group} panel')
    if set(report['anchor']['terrains']) != set(TERRAIN_WEIGHTS):
        raise ValueError('Incomplete online multi-terrain anchor coverage')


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


def save_candidate(torch, path: Path, model, baseline: dict, extra: dict) -> None:
    from policy import POLICY_FORMAT
    weights = {key: value.detach().cpu() for key, value in model.state_dict().items()}
    fields = ('diffusion', 'model_config', 'normalizer_sha256', 'manifest_sha256')
    payload = {key: baseline.get(key) for key in fields}
    payload.update(format=POLICY_FORMAT, step=extra['step'], seed=extra['seed'], model=weights, ema=weights, extra=extra)
    tmp = path.with_suffix('.pending')
    try:
        torch.save(payload, tmp)
        tmp.rename(path)
    finally:
        tmp.unlink(missing_ok=True)


def run_train(args, groups: dict, panel: dict):
    if sha256_file(BASELINE) != BASELINE_SHA256 or sha256_file(NORMALIZER) != NORMALIZER_SHA256:
        raise ValueError('Runtime R5 weights or normalizer differ from collected rollouts')
    args.output.mkdir(parents=True, exist_ok=False)
    torch = load_runtime()
    from pointmap_cmdcfg import TwoPassPointMapCmdCFG, load_pointmap_cmdcfg_policy
    from pointmap_student_runtime import run_standing_probe
    import torch.nn.functional as F

    device = torch.device('cuda:0')
    torch.manual_seed(args.seed)
    rng = np.random.default_rng(args.seed)
    started = time.monotonic()
    fields = json.loads(NORMALIZER.read_text())['fields']['action']
    mean_a = np.asarray(fields['mean'], np.float32)
    std_a = np.asarray(fields['std'], np.float32)
    baseline = torch.load(BASELINE, map_location='cpu', weights_only=True)
    ref_model, diffusion, info = load_pointmap_cmdcfg_policy(BASELINE, NORMALIZER, str(device))
    if info['checkpoint_sha256'] != BASELINE_SHA256:
        raise ValueError('Wrong initialization checkpoint')
    reference = TwoPassPointMapCmdCFG(ref_model, diffusion, 'off', 1.0).to(device).eval()
    student_model = copy.deepcopy(ref_model).eval().requires_grad_(True)
    ema_model = copy.deepcopy(ref_model).eval().requires_grad_(False)
    student = TwoPassPointMapCmdCFG(student_model, diffusion, 'off', 1.0).to(device).eval()
    optimizer = torch.optim.AdamW(student_model.parameters(), lr=args.lr, weight_decay=0.0)
    per_tick = torch.ones((HORIZON,), device=device)
    per_tick[:4] = 3.0
    per_tick /= per_tick.mean()
    initial_probe = run_standing_probe(BASELINE, STANDING_PROBE, 'cuda:0', 1.0, 'off')
    if not initial_probe['passed']:
        raise RuntimeError(f'Baseline standing probe failed: {initial_probe}')
    validation = groups['validation']
    report = dict(panel=panel, baseline_hash=BASELINE_SHA256, baseline_standing=initial_probe,
                  baseline_offline=offline_errors(torch, reference, device, validation, mean_a, std_a))
    log_path = args.output / 'train.jsonl'
    warmup = min(20, max(1, args.steps // 4))
    for step in range(1, args.steps + 1):
        if step <= warmup:
            factor = 0.10 + 0.90 * step / warmup
        else:
            progress = (step - warmup) / max(1, args.steps - warmup)
            factor = 0.1 + 0.45 * (1.0 + math.cos(math.pi * progress))
        optimizer.param_groups[0]['lr'] = args.lr * factor
        rows_anchor = sample_rows(groups['anchor'], args.batch_anchor, rng, TERRAIN_WEIGHTS)
        rows_recovery = sample_rows(groups['train'], args.batch_recovery, rng)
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
        if step == 1 or step % 20 == 0 or step == args.steps:
            row = dict(step=step, lr=args.lr * factor, grad_norm=float(grad), anchor=float(anchor_loss),
                       recovery=float(recovery_loss), recovery_by_tick=per_tick_loss.detach().cpu().tolist(),
                       seconds=round(time.monotonic() - started, 1))
            line = json.dumps(row)
            print(line, flush=True)
            with log_path.open('a') as handle:
                handle.write(line + '\n')
    candidate = TwoPassPointMapCmdCFG(ema_model, diffusion, 'off', 1.0).to(device).eval()
    report['candidate_offline'] = offline_errors(torch, candidate, device, validation, mean_a, std_a)
    candidate_path = args.output / 'candidate.pt'
    extra = dict(stage='il_round2_full_teacher_window', step=args.steps, seed=args.seed,
                 init_checkpoint_sha256=BASELINE_SHA256, training_panel=panel, lr=args.lr,
                 recovery_weight=args.recovery_weight, initial_noise='zero')
    save_candidate(torch, candidate_path, ema_model, baseline, extra)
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
    parser.add_argument('--batch-anchor', type=int, default=32)
    parser.add_argument('--batch-recovery', type=int, default=8)
    parser.add_argument('--lr', type=float, default=7.5e-6)
    parser.add_argument('--recovery-weight', type=float, default=0.35)
    parser.add_argument('--seed', type=int, default=61215001)
    args = parser.parse_args()
    groups = load_panel(args.records)
    panel = report_panel(groups)
    print(json.dumps(panel, indent=2), flush=True)
    enforce_panel(panel)
    if args.mode == 'train':
        if args.output is None or min(args.steps, args.batch_anchor, args.batch_recovery) < 1:
            parser.error('Training requires an output directory and positive steps/batch sizes')
        run_train(args, groups, panel)


if __name__ == '__main__':
    main()
