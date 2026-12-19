"""Stage 4: Hybrid 2-step inference-path aligned guidance distillation + bounded privileged-expert residual supervision."""
from __future__ import annotations

import argparse
from bisect import bisect_right
import copy
import json
import math
import os
from pathlib import Path
import sys
import time

for _p in (
    '/data/g1_stairs_work/multiskill_20261206/scripts',
    '/data/g1_stairs_work/g1_waist_heightmap_20261201/plan_b_pointmap',
    '/data/g1_stairs_work/g1_waist_heightmap_20261201',
    '/data/g1_stairs_work/g1_waist_d455_20261201',
    '/data/g1_stairs_work/g1_reference_continuity_20261121/src',
):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import isaacgym  # noqa: F401 - must precede torch
import numpy as np
import torch
import torch.distributed as dist
import torch.nn.functional as F
from torch.utils.data import DataLoader

from pointmap_cmdcfg import TwoPassPointMapCmdCFG, load_pointmap_cmdcfg_policy
from pointmap_student_runtime import NORM_PATH, run_standing_probe
from policy import ACTION_DIM, CONTINUOUS_DIM, HORIZON, POLICY_FORMAT
from train_dp_ddp_r5 import MultiSkillPointMapDataset, balanced_batch_sampler, build_pointmaps_on_gpu, check_disk, collate_pairs, move

DEFAULT_TEACHER = Path('/data/g1_stairs_work/multiskill_20261206/dp_final_r4/student_final.pt')
DEFAULT_BASE_INDEX = Path('/data/g1_stairs_work/multiskill_20261206/datasets/phase2_raw/dataset_index.json')
DEFAULT_EXTRA_INDEX = Path('/data/g1_stairs_work/multiskill_20261206/datasets/dagger_r5/extra_merged_r5_index.json')
DEFAULT_PROBE_H5 = Path('/data/g1_stairs_work/g1_waist_d455_20261201/flat_clean_81301/episode_000.h5')

STAGE4_SKILL_WEIGHTS = {
    'flat': 0.18,
    'stepping_stones_columns': 0.22,
    'low_platforms': 0.18,
    'stairs_up': 0.12,
    'stairs_down': 0.12,
    'gap': 0.09,
    'slopes': 0.09,
}


class HybridR5Dataset(MultiSkillPointMapDataset):
    def __init__(self, index, split, norm, alpha_r5=0.65, alpha_dag_stones=0.35, alpha_dag=0.0, alpha_base=0.0):
        super().__init__(index, split, norm)
        self.alpha_r5 = float(alpha_r5)
        self.alpha_dag_stones = float(alpha_dag_stones)
        self.alpha_dag = float(alpha_dag)
        self.alpha_base = float(alpha_base)

    def _load_single(self, index: int) -> dict:
        out = super()._load_single(index)
        eid = bisect_right(self.ends, index)
        row = self.episodes[eid]
        hp = str(row.get('h5_path', ''))
        src = str(row.get('source', ''))
        is_r5 = ('/dagger_r5/' in hp)
        is_dag = (src == 'dagger') or ('/dagger_' in hp)
        if is_r5:
            alpha = self.alpha_r5
        elif is_dag and row.get('terrain') == 'stepping_stones_columns':
            alpha = self.alpha_dag_stones
        elif is_dag:
            alpha = self.alpha_dag
        else:
            alpha = self.alpha_base
        out['gt_alpha'] = torch.tensor(alpha, dtype=torch.float32)
        out['is_r5'] = torch.tensor(1.0 if is_r5 else 0.0, dtype=torch.float32)
        return out


def ddp_allreduce_grads(module: torch.nn.Module, world_size: int) -> None:
    if world_size <= 1:
        return
    for p in module.parameters():
        if p.grad is not None:
            dist.all_reduce(p.grad, op=dist.ReduceOp.SUM)
            p.grad.div_(world_size)


def ddp_mean(val: float, device: torch.device, world_size: int) -> float:
    if world_size <= 1:
        return float(val)
    t = torch.tensor([float(val)], device=device, dtype=torch.float64)
    dist.all_reduce(t, op=dist.ReduceOp.SUM)
    return float((t / world_size).item())


def save_student_ckpt(path: Path, model: torch.nn.Module, base_ckpt: dict, step: int, extra: dict) -> None:
    check_disk()
    tmp = path.with_suffix('.pending')
    sd = model.state_dict()
    torch.save(
        dict(
            format=POLICY_FORMAT,
            step=int(step),
            seed=int(extra.get('seed', 20261211)),
            diffusion=base_ckpt['diffusion'],
            model_config=base_ckpt['model_config'],
            normalizer_sha256=base_ckpt['normalizer_sha256'],
            manifest_sha256=base_ckpt.get('manifest_sha256'),
            model=sd,
            ema=sd,
            extra=extra,
        ),
        tmp,
    )
    os.replace(tmp, path)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--teacher', type=Path, default=DEFAULT_TEACHER)
    ap.add_argument('--base-index', type=Path, default=DEFAULT_BASE_INDEX)
    ap.add_argument('--extra-index', type=Path, default=DEFAULT_EXTRA_INDEX)
    ap.add_argument('--probe-h5', type=Path, default=DEFAULT_PROBE_H5)
    ap.add_argument('--output', type=Path, required=True)
    ap.add_argument('--steps', type=int, default=2800)
    ap.add_argument('--batch-per-gpu', type=int, default=48)
    ap.add_argument('--lr', type=float, default=2.0e-5)
    ap.add_argument('--min-lr', type=float, default=1.5e-6)
    ap.add_argument('--warmup', type=int, default=150)
    ap.add_argument('--ema-rate', type=float, default=0.995)
    ap.add_argument('--save-interval', type=int, default=400)
    ap.add_argument('--log-interval', type=int, default=50)
    ap.add_argument('--num-workers', type=int, default=2)
    ap.add_argument('--seed', type=int, default=20261211)
    ap.add_argument('--alpha-r5', type=float, default=0.65)
    ap.add_argument('--alpha-dag-stones', type=float, default=0.35)
    ap.add_argument('--alpha-dag', type=float, default=0.0)
    ap.add_argument('--alpha-base', type=float, default=0.0)
    ap.add_argument('--delta-clip', type=float, default=0.60)
    ap.add_argument('--cf-scale', type=float, default=1.30)
    ap.add_argument('--cf-prob', type=float, default=0.28)
    ap.add_argument('--det-prob', type=float, default=0.75)
    args = ap.parse_args()

    world_size = int(os.environ.get('WORLD_SIZE', '1'))
    rank = int(os.environ.get('RANK', '0'))
    local_rank = int(os.environ.get('LOCAL_RANK', '0'))
    if world_size > 1:
        dist.init_process_group(backend='nccl', init_method='env://')
    torch.cuda.set_device(local_rank)
    dev_str = f'cuda:{local_rank}'
    device = torch.device(dev_str)
    torch.manual_seed(args.seed + rank * 37)
    np.random.seed(args.seed + rank * 37)

    is_main = rank == 0
    if is_main:
        check_disk()
        args.output.mkdir(parents=True, exist_ok=True)
    if world_size > 1:
        dist.barrier()

    norm = json.loads(NORM_PATH.read_text())
    index = json.loads(args.base_index.read_text())
    if args.extra_index and args.extra_index.is_file():
        index.update(json.loads(args.extra_index.read_text()))

    train_ds = HybridR5Dataset(
        index, 'train', norm, args.alpha_r5, args.alpha_dag_stones, args.alpha_dag, args.alpha_base
    )
    sampler = balanced_batch_sampler(
        train_ds,
        args.batch_per_gpu,
        pair_ratio=0.0,
        num_batches=args.steps + 5,
        seed=args.seed,
        rank=rank,
        dagger_ratio=0.50,
        flat_onset_ratio=0.65,
        skill_weights=STAGE4_SKILL_WEIGHTS,
        r5_pool_prob=0.45,
        r4_pool_prob=0.30,
        handoff_prob=0.45,
    )
    loader = DataLoader(train_ds, batch_sampler=sampler, collate_fn=collate_pairs, num_workers=args.num_workers, pin_memory=True)
    iterator = iter(loader)

    base_ckpt = torch.load(args.teacher, map_location='cpu', weights_only=True)
    teacher_model, diffusion, _ = load_pointmap_cmdcfg_policy(args.teacher, NORM_PATH, device=dev_str)
    teacher_model.eval().requires_grad_(False)
    teacher_sampler = TwoPassPointMapCmdCFG(teacher_model, diffusion, 'cfg_step2', 1.25).to(device).eval()
    teacher_sampler_cf = TwoPassPointMapCmdCFG(teacher_model, diffusion, 'cfg_step2', args.cf_scale).to(device).eval()

    student_model, _, _ = load_pointmap_cmdcfg_policy(args.teacher, NORM_PATH, device=dev_str)
    student_model.train().requires_grad_(True)
    if world_size > 1:
        for p in student_model.parameters():
            dist.broadcast(p.data, src=0)
    ema_model = copy.deepcopy(student_model).eval().requires_grad_(False)
    student_sampler = TwoPassPointMapCmdCFG(student_model, diffusion, 'off', 1.0).to(device).train()

    optimizer = torch.optim.AdamW(student_model.parameters(), lr=args.lr, betas=(0.9, 0.999), weight_decay=1e-4)

    mean_c = torch.as_tensor(norm['fields']['command']['mean'][:3], device=device, dtype=torch.float32)
    std_c = torch.as_tensor(norm['fields']['command']['std'][:3], device=device, dtype=torch.float32)
    vx_choices = torch.tensor([0.0, 0.35, 0.50], device=device, dtype=torch.float32)

    if is_main:
        print(json.dumps({
            'stage': 'stage4_distill_r5_v2',
            'world_size': world_size,
            'effective_batch': args.batch_per_gpu * world_size,
            'steps': args.steps,
            'train_windows': len(train_ds),
            'teacher': str(args.teacher),
            'alpha_r5': args.alpha_r5,
            'alpha_dag_stones': args.alpha_dag_stones,
            'alpha_dag': args.alpha_dag,
            'alpha_base': args.alpha_base,
            'delta_clip': args.delta_clip,
            'cf_scale': args.cf_scale,
            'cf_prob': args.cf_prob,
            'det_prob': args.det_prob,
            'ema_rate': args.ema_rate,
        }), flush=True)
        base_probe = run_standing_probe(args.teacher, args.probe_h5, device=dev_str, cfg_scale=1.0, cfg_mode='off')
        print(json.dumps({'init_off_probe': base_probe}), flush=True)

    log_path = args.output / 'distill_log.jsonl'
    t0 = time.time()
    for step in range(1, args.steps + 1):
        if step <= args.warmup:
            cur_lr = args.lr * (0.1 + 0.9 * step / max(1, args.warmup))
        else:
            prog = min(1.0, (step - args.warmup) / max(1, args.steps - args.warmup))
            cur_lr = args.min_lr + 0.5 * (args.lr - args.min_lr) * (1.0 + math.cos(math.pi * prog))
        for pg in optimizer.param_groups:
            pg['lr'] = float(cur_lr)

        raw, _, _ = next(iterator)
        batch = build_pointmaps_on_gpu(move(raw, device), augment=True)
        obs = {k: v for k, v in batch['obs'].items() if k != 'command_valid'}
        b = int(obs['state'].shape[0])

        cf_mask = torch.rand((b,), device=device) < args.cf_prob
        if cf_mask.any():
            n_cf = int(cf_mask.sum().item())
            vxs = vx_choices[torch.randint(0, len(vx_choices), (n_cf,), device=device)]
            cf_raw = torch.zeros((n_cf, 3), device=device, dtype=torch.float32)
            cf_raw[:, 0] = vxs
            cf_norm = ((cf_raw - mean_c) / std_c).unsqueeze(1).expand(-1, obs['command'].shape[1], -1)
            obs['command'] = obs['command'].clone()
            obs['command'][cf_mask] = cf_norm
            vv_mask = cf_mask.clone()
            vv_mask[cf_mask] = torch.rand((n_cf,), device=device) < 0.5
            if vv_mask.any():
                obs['base_velocity_valid'] = obs['base_velocity_valid'].clone()
                obs['base_velocity_valid'][vv_mask] = False

        is_stoch = (torch.rand((b,), device=device) >= args.det_prob)
        det_mask = is_stoch.float()[:, None, None]
        za = torch.randn((b, HORIZON, ACTION_DIM), device=device, dtype=torch.float32) * det_mask
        zs = torch.randn((b, HORIZON, CONTINUOUS_DIM), device=device, dtype=torch.float32) * det_mask

        with torch.no_grad():
            with torch.amp.autocast('cuda', dtype=torch.bfloat16):
                tgt_a, tgt_s = teacher_sampler.denoise(obs, za, zs)
                if cf_mask.any():
                    obs_cf = {k: v[cf_mask] for k, v in obs.items()}
                    cf_a, cf_s = teacher_sampler_cf.denoise(obs_cf, za[cf_mask], zs[cf_mask])
                    tgt_a = tgt_a.clone()
                    tgt_s = tgt_s.clone()
                    tgt_a[cf_mask] = cf_a
                    tgt_s[cf_mask] = cf_s
                tgt_a = tgt_a.float()
                tgt_s = tgt_s.float()

        gt_a = batch['action'].float()
        gt_s = batch['future_state'][:, :, :CONTINUOUS_DIM].float()
        alpha = batch['gt_alpha'].float().clone()
        alpha[cf_mask | is_stoch] = 0.0
        a_w = alpha[:, None, None]
        if args.delta_clip > 0.0:
            delta_a = torch.clamp(gt_a - tgt_a, -args.delta_clip, args.delta_clip)
            delta_s = torch.clamp(gt_s - tgt_s, -args.delta_clip, args.delta_clip)
        else:
            delta_a = gt_a - tgt_a
            delta_s = gt_s - tgt_s
        mix_a = tgt_a + a_w * delta_a
        mix_s = tgt_s + a_w * delta_s

        optimizer.zero_grad(set_to_none=True)
        with torch.amp.autocast('cuda', dtype=torch.bfloat16):
            pred_a, pred_s = student_sampler.denoise(obs, za, zs)
            loss_chunk = F.mse_loss(pred_a[:, :4].float(), mix_a[:, :4])
            loss_fut = F.mse_loss(pred_a[:, 4:].float(), mix_a[:, 4:])
            loss_state = F.mse_loss(pred_s.float(), mix_s)
            loss = 3.0 * loss_chunk + 0.5 * loss_fut + 0.25 * loss_state

        if not torch.isfinite(loss):
            raise RuntimeError(f'Nonfinite Stage 4 loss at rank={rank} step={step}')
        loss.backward()
        ddp_allreduce_grads(student_model, world_size)
        torch.nn.utils.clip_grad_norm_(student_model.parameters(), 1.0)
        optimizer.step()

        decay = min(args.ema_rate, (1.0 + step) / (10.0 + step))
        with torch.no_grad():
            torch._foreach_lerp_(list(ema_model.parameters()), list(student_model.parameters()), 1.0 - decay)

        with torch.no_grad():
            distill_c4 = float(F.mse_loss(pred_a[:, :4].float(), tgt_a[:, :4]).item())
            r5_mask = (~cf_mask) & (~is_stoch) & (batch['is_r5'] > 0.5)
            if r5_mask.any():
                gt_r5_c4 = float(F.mse_loss(pred_a[r5_mask, :4].float(), gt_a[r5_mask, :4]).item())
            else:
                gt_r5_c4 = -1.0

        if step == 1 or step % args.log_interval == 0 or step == args.steps:
            m_loss = ddp_mean(float(loss.item()), device, world_size)
            m_chunk = ddp_mean(float(loss_chunk.item()), device, world_size)
            m_fut = ddp_mean(float(loss_fut.item()), device, world_size)
            m_state = ddp_mean(float(loss_state.item()), device, world_size)
            m_distill = ddp_mean(distill_c4, device, world_size)
            if is_main:
                row = {
                    'step': step,
                    'elapsed_s': round(time.time() - t0, 1),
                    'lr': round(cur_lr, 8),
                    'loss': round(m_loss, 6),
                    'loss_chunk4': round(m_chunk, 6),
                    'loss_fut': round(m_fut, 6),
                    'loss_state': round(m_state, 6),
                    'distill_c4': round(m_distill, 6),
                    'gt_r5_c4': (round(gt_r5_c4, 6) if gt_r5_c4 >= 0.0 else -1.0),
                }
                print(json.dumps(row), flush=True)
                with log_path.open('a') as f:
                    f.write(json.dumps(row) + '\n')

        if step % args.save_interval == 0 or step == args.steps:
            if is_main:
                ckpt_p = args.output / f'distill_step{step:04d}.pt'
                save_student_ckpt(ckpt_p, ema_model, base_ckpt, step, {'stage': 'stage4_distill_r5_v2', 'step': step, 'seed': args.seed})
                sp = run_standing_probe(ckpt_p, args.probe_h5, device=dev_str, cfg_scale=1.0, cfg_mode='off')
                print(json.dumps({'step': step, 'ckpt': str(ckpt_p), 'standing_probe': sp}), flush=True)
                with log_path.open('a') as f:
                    f.write(json.dumps({'step': step, 'standing_probe': sp}) + '\n')
                if step == args.steps:
                    final_p = args.output / 'stage4_final.pt'
                    save_student_ckpt(final_p, ema_model, base_ckpt, step, {'stage': 'stage4_distill_r5_v2', 'step': step, 'seed': args.seed, 'standing_probe': sp})
            if world_size > 1:
                dist.barrier()

    if world_size > 1:
        dist.destroy_process_group()


if __name__ == '__main__':
    main()
