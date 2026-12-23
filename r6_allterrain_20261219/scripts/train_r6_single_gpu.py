"""Stage C: Single-GPU Sim2Real-Hardened R6 All-Terrain Diffusion Policy trainer.

Reuses MultiSkillPointMapDataset, build_pointmaps_on_gpu, FootholdLoss, and PointMapCommandCFGDenoiser
from train_dp_ddp_r5.py (read-only). Adds:
  - Anti-lock last_target regularization (Gaussian noise + oldest-tick q blend)
  - Cache stale/blank slot 0 & slot 0/1 dropout augmentation
  - Dedicated r6_sim2real_dr sampling pool balanced with dagger_r5 + phase2_raw
  - p_uncond=0.15 matching train_dp_ddp_r5.py to preserve CFG capability
  - Rolling single-checkpoint save to minimize disk usage
"""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import copy
import json
import math
from pathlib import Path
import sys
import time

for _p in (
    '/data/g1_stairs_work/multiskill_20261206/scripts',
    '/data/g1_stairs_work/g1_waist_heightmap_20261201/plan_b_pointmap',
    '/data/g1_stairs_work/g1_waist_heightmap_20261201',
    '/data/g1_stairs_work/g1_waist_d455_20261201',
    '/data/g1_stairs_work/g1_reference_continuity_20261121/src',
    '/data/g1_stairs_work/g1_reference_continuity_20261121/train',
    '/data/g1_stairs_work/g1_reference_continuity_20261121/eval',
    '/data/g1_stairs_work/g1_head_stairs_20261127',
    '/data/g1_stairs_work/ref_runtime/reference',
):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import isaacgym  # noqa: F401
import numpy as np
import torch
from torch.utils.data import DataLoader

from foothold_loss import FootholdLoss
from g1_noise import training_noise
from pointmap_cmdcfg import PointMapCommandCFGDenoiser
from pointmap_student_runtime import run_standing_probe
from train_dp_ddp_r5 import (
    FOOT_WEIGHTS,
    NORM_PATH,
    SCHEDULE,
    LossAdapter,
    MultiSkillPointMapDataset,
    adjacent_loss_fn,
    build_pointmaps_on_gpu,
    check_disk,
    collate_pairs,
    lr_factor,
    move,
    save_ckpt,
)
from policy import Diffusion, losses


def apply_r6_augmentations(batch: dict, norm_s_mean: torch.Tensor, norm_s_std: torch.Tensor) -> None:
    """In-place anti-lock last_target regularization & cache slot 0/1 blank/stale augmentation."""
    obs = batch['obs']
    st = obs['state']  # (B, 10, 114) normalized
    B = st.shape[0]
    dev = st.device

    # 1. Anti-lock last_target regularization (dims 67:96, leg=67:79)
    # 1a. Gaussian noise on last_target (25% of samples, sigma=0.04 rad in raw space)
    m_noise = torch.rand(B, device=dev) < 0.25
    if m_noise.any():
        sigma_n = (0.04 / norm_s_std[67:96]).view(1, 1, -1)
        st[m_noise, :, 67:96] = st[m_noise, :, 67:96] + torch.randn_like(st[m_noise, :, 67:96]) * sigma_n

    # 1b. Blend oldest 5 ticks of last_target toward measured q (15% of samples)
    m_blend = torch.rand(B, device=dev) < 0.15
    if m_blend.any():
        q_raw = st[m_blend, :5, 0:29] * norm_s_std[0:29] + norm_s_mean[0:29]
        lt_raw = st[m_blend, :5, 67:96] * norm_s_std[67:96] + norm_s_mean[67:96]
        alpha = torch.rand(int(m_blend.sum().item()), 1, 1, device=dev) * 0.7
        lt_new = (1.0 - alpha) * lt_raw + alpha * q_raw
        st[m_blend, :5, 67:96] = (lt_new - norm_s_mean[67:96]) / norm_s_std[67:96]

    # 2. Cache stale/blank slot dropout (matching real walk_prev1 pointmap_sparse eviction!)
    pm = obs['pointmap']  # (B, 4, 4, 54, 96)
    ag = obs['depth_age']  # (B, 4)
    u = torch.rand(B, device=dev)
    m_s0 = u < 0.20
    m_s01 = u < 0.08
    if m_s0.any():
        pm[m_s0, 0] = 0.0
        ag[m_s0, 0] = 1.5
    if m_s01.any():
        pm[m_s01, :2] = 0.0
        ag[m_s01, :2] = 1.5


def make_r6_sampler(ds: MultiSkillPointMapDataset, batch_size: int, pair_ratio: float, num_batches: int,
                    seed: int, skill_weights: dict[str, float], r6_prob: float, r5_prob: float):
    rng = np.random.default_rng(seed)
    skills = list(skill_weights.keys())
    sw = np.array([skill_weights[s] for s in skills], dtype=np.float64)
    sw /= sw.sum()

    r6_pools = defaultdict(list)
    r5_pools = defaultdict(list)
    base_pools = defaultdict(list)
    # Build pools directly from episode source_group
    start = 0
    for row, sk, cnt in zip(ds.episodes, ds.skills, ds.counts):
        ids = np.arange(start, start + cnt, dtype=np.int64)
        sg = str(row.get('source_group', ''))
        if sg == 'r6_sim2real_dr':
            r6_pools[sk].extend(ids.tolist())
        elif str(row.get('source', '')) in ('dagger', 'flat_step_onset', 'flat_r2') or '/dagger_' in str(row.get('h5_path', '')):
            r5_pools[sk].extend(ids.tolist())
        else:
            base_pools[sk].extend(ids.tolist())
        start += cnt

    r6_pools = {k: np.asarray(v, np.int64) for k, v in r6_pools.items() if v}
    r5_pools = {k: np.asarray(v, np.int64) for k, v in r5_pools.items() if v}
    base_pools = {k: np.asarray(v, np.int64) for k, v in base_pools.items() if v}
    all_pools = {k: np.asarray(v, np.int64) for k, v in ds.skill_pools.items() if len(v)}
    pair_mask = ds.pairable

    print('R6_POOLS:', {k: len(v) for k, v in r6_pools.items()}, flush=True)
    print('R5_DAGGER_POOLS:', {k: len(v) for k, v in r5_pools.items()}, flush=True)
    print('BASE_POOLS:', {k: len(v) for k, v in base_pools.items()}, flush=True)

    for _ in range(num_batches):
        batch = []
        chosen_skills = rng.choice(skills, size=batch_size, p=sw)
        for sk in chosen_skills:
            p = rng.random()
            if sk in r6_pools and p < r6_prob:
                pool = r6_pools[sk]
            elif sk in r5_pools and p < r6_prob + r5_prob:
                pool = r5_pools[sk]
            elif sk in base_pools:
                pool = base_pools[sk]
            else:
                pool = all_pools[sk]
            idx = int(pool[int(rng.integers(0, len(pool)))])
            want_pair = bool(pair_mask[idx] and (rng.random() < pair_ratio))
            batch.append((idx, want_pair))
        yield batch


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--base-index', type=Path, required=True)
    ap.add_argument('--extra-index', type=Path, required=True)
    ap.add_argument('--r6-index', type=Path, required=True)
    ap.add_argument('--init-from', type=Path, required=True)
    ap.add_argument('--output', type=Path, required=True)
    ap.add_argument('--steps', type=int, default=2000)
    ap.add_argument('--batch-size', type=int, default=64)
    ap.add_argument('--grad-accum', type=int, default=2)
    ap.add_argument('--peak-lr', type=float, default=2.5e-5)
    ap.add_argument('--warmup', type=int, default=150)
    ap.add_argument('--ema-rate', type=float, default=0.992)
    ap.add_argument('--p-uncond', type=float, default=0.15)
    ap.add_argument('--adj-weight', type=float, default=0.5)
    ap.add_argument('--pair-ratio', type=float, default=0.5)
    ap.add_argument('--r6-prob', type=float, default=0.40)
    ap.add_argument('--r5-prob', type=float, default=0.35)
    ap.add_argument('--num-workers', type=int, default=3)
    ap.add_argument('--log-interval', type=int, default=50)
    ap.add_argument('--seed', type=int, default=20261219)
    ap.add_argument('--probe-h5', type=Path, default=Path('/data/g1_stairs_work/g1_waist_d455_20261201/flat_clean_81301/episode_000.h5'))
    args = ap.parse_args()

    check_disk()
    args.output.mkdir(parents=True, exist_ok=True)
    device = torch.device('cuda:0')
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)

    norm = json.loads(NORM_PATH.read_text())
    norm_s_mean = torch.as_tensor(norm['fields']['state']['mean'], dtype=torch.float32, device=device)
    norm_s_std = torch.as_tensor(norm['fields']['state']['std'], dtype=torch.float32, device=device)

    index = json.loads(args.base_index.read_text())
    if args.extra_index.is_file():
        index.update(json.loads(args.extra_index.read_text()))
    if args.r6_index.is_file():
        r6_dict = json.loads(args.r6_index.read_text())
        for v in r6_dict.values():
            v['source_group'] = 'r6_sim2real_dr'
        index.update(r6_dict)

    train_ds = MultiSkillPointMapDataset(index, 'train', norm)
    skill_weights = {
        'stairs_down': 0.20,
        'stepping_stones_columns': 0.18,
        'low_platforms': 0.16,
        'flat': 0.14,
        'stairs_up': 0.12,
        'gap': 0.10,
        'slopes': 0.10,
    }
    sampler = make_r6_sampler(train_ds, args.batch_size, args.pair_ratio, args.steps * args.grad_accum, args.seed, skill_weights, args.r6_prob, args.r5_prob)
    loader = DataLoader(train_ds, batch_sampler=sampler, collate_fn=collate_pairs, num_workers=args.num_workers, pin_memory=True)
    it = iter(loader)

    model = PointMapCommandCFGDenoiser(width=512, layers=6, heads=8, num_steps=100, history_window=4).to(device)
    init_ckpt = torch.load(args.init_from, map_location='cpu')
    model.load_state_dict(init_ckpt.get('ema', init_ckpt['model']), strict=True)
    ema_model = copy.deepcopy(model).eval()

    diffusion = Diffusion(device, **SCHEDULE)
    criterion = FootholdLoss(norm).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.peak_lr, weight_decay=1e-4)

    curve_path = args.output / 'loss_curve.csv'
    t0 = time.time()
    with curve_path.open('w') as cf:
        cf.write('step,lr,total,diffusion,adjacent,foothold,elapsed_s\n')
        for step in range(1, args.steps + 1):
            factor = lr_factor(step, args.warmup, args.steps, min_factor=0.08)
            lr_cur = args.peak_lr * factor
            for g in optimizer.param_groups:
                g['lr'] = lr_cur
            optimizer.zero_grad(set_to_none=True)
            totals = Counter()
            for _ in range(args.grad_accum):
                raw, indices, following = next(it)
                batch = build_pointmaps_on_gpu(move(raw, device), augment=True)
                apply_r6_augmentations(batch, norm_s_mean, norm_s_std)
                valid = torch.rand(len(batch['action']), device=device) >= args.p_uncond
                batch['obs']['command_valid'] = valid[:, None].expand_as(batch['obs']['base_velocity_valid'])
                if following is not None and indices is not None:
                    following = build_pointmaps_on_gpu(move(following, device), augment=True)
                    apply_r6_augmentations(following, norm_s_mean, norm_s_std)
                    indices = indices.to(device)
                    following['obs']['command_valid'] = valid[indices, None].expand_as(following['obs']['base_velocity_valid'])

                adapter = LossAdapter(model)
                noise = training_noise(batch, diffusion)
                with torch.autocast(device_type='cuda', dtype=torch.bfloat16):
                    base, _ = losses(adapter, diffusion, batch, noise)
                    with torch.autocast(device_type='cuda', enabled=False):
                        foot = criterion(adapter.predicted_state.float(), batch['future_state'], batch['height_scan'])
                    geom = sum(FOOT_WEIGHTS[k] * v for k, v in foot.items())
                    alpha = 0.25 + 0.75 * diffusion.alpha_bar[noise[1]].mean()
                    if following is not None and indices is not None and len(indices) > 0:
                        adj, _ = adjacent_loss_fn(adapter, diffusion, batch, indices, following)
                    else:
                        adj = base.new_zeros(())
                    total = base + args.adj_weight * adj + alpha * geom
                if not torch.isfinite(total):
                    raise RuntimeError(f'Nonfinite loss at step {step}: {total.item()}')
                (total / args.grad_accum).backward()
                totals['total'] += total.item() / args.grad_accum
                totals['diffusion'] += base.item() / args.grad_accum
                totals['adjacent'] += adj.item() / args.grad_accum
                totals['foothold'] += geom.item() / args.grad_accum

            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            with torch.no_grad():
                d = args.ema_rate
                for pe, p in zip(ema_model.parameters(), model.parameters()):
                    pe.mul_(d).add_(p, alpha=1.0 - d)
                for be, b in zip(ema_model.buffers(), model.buffers()):
                    be.copy_(b)

            if step % args.log_interval == 0 or step == 1 or step == args.steps:
                el = time.time() - t0
                line = f"{step},{lr_cur:.3e},{totals['total']:.5f},{totals['diffusion']:.5f},{totals['adjacent']:.5f},{totals['foothold']:.5f},{el:.1f}"
                cf.write(line + '\n')
                cf.flush()
                print(f'[R6] step={step}/{args.steps} lr={lr_cur:.2e} tot={totals["total"]:.4f} diff={totals["diffusion"]:.4f} adj={totals["adjacent"]:.4f} foot={totals["foothold"]:.4f} el={el:.0f}s', flush=True)

            if step % 500 == 0 and step < args.steps:
                save_ckpt(args.output / 'ema_latest.pt', ema_model, diffusion, step, {'args': {k: str(v) for k, v in vars(args).items()}})

    final_path = args.output / 'student_final.pt'
    save_ckpt(final_path, ema_model, diffusion, args.steps, {'args': {k: str(v) for k, v in vars(args).items()}})
    latest_p = args.output / 'ema_latest.pt'
    if latest_p.exists():
        latest_p.unlink()

    probe = run_standing_probe(final_path, args.probe_h5, device='cuda:0', cfg_scale=1.0, cfg_mode='off')
    (args.output / 'standing_probe.json').write_text(json.dumps(probe, indent=2) + '\n')
    print('TRAIN_R6_OK', str(final_path), 'STANDING_PROBE:', json.dumps(probe), flush=True)


if __name__ == '__main__':
    main()
