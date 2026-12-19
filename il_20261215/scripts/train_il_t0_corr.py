"""Round-1 paired IL fine-tuning & verification: t=0 pre-switch expert correction."""
from __future__ import annotations

import argparse
from bisect import bisect_right
import copy
import hashlib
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
import h5py
import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset, default_collate

from pointmap_cmdcfg import TwoPassPointMapCmdCFG, load_pointmap_cmdcfg_policy
from pointmap_sparse import select_sparse_indices
from pointmap_student_runtime import NORM_PATH, run_standing_probe
from policy import ACTION_DIM, CONTINUOUS_DIM, HORIZON, POLICY_FORMAT
from train_dp_ddp_r5 import (
    H5LRUCache,
    MultiSkillPointMapDataset,
    balanced_batch_sampler,
    build_pointmaps_on_gpu,
    check_disk,
    collate_pairs,
    move,
)
from stage4_distill_r5 import STAGE4_SKILL_WEIGHTS

DEFAULT_BASELINE = Path('/data/g1_stairs_work/multiskill_20261206/dp_final_r5_distill/student_final.pt')
DEFAULT_BASE_INDEX = Path('/data/g1_stairs_work/multiskill_20261206/datasets/phase2_raw/dataset_index.json')
DEFAULT_EXTRA_INDEX = Path('/data/g1_stairs_work/multiskill_20261206/datasets/dagger_r5/extra_merged_r5_index.json')
DEFAULT_MANIFEST = Path('/data/g1_stairs_work/il_20261215/manifests/pre_switch_splits.json')
DEFAULT_PROBE_H5 = Path('/data/g1_stairs_work/g1_waist_d455_20261201/flat_clean_81301/episode_000.h5')


def file_sha256_str(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


class FilteredMultiSkillDataset(MultiSkillPointMapDataset):
    """MultiSkillPointMapDataset excluding held-out trajectories (e.g. stairs_up_r4_d6_34402)."""

    def __init__(self, index_dict: dict, split: str, norm: dict, exclude_substr: str = 'stairs_up_r4_d6_34402'):
        filtered = {}
        excluded = 0
        for k, row in index_dict.items():
            hp = str(row.get('h5_path', ''))
            if exclude_substr and exclude_substr in hp:
                excluded += 1
                continue
            filtered[k] = row
        self.excluded_episodes = excluded
        super().__init__(filtered, split, norm)


class PreSwitchT0Dataset(Dataset):
    """Dataset of pre-switch student-executed DAgger frames with t=0 expert label only."""

    def __init__(self, records: list[dict], norm: dict):
        self.records = records
        self.norm = norm
        fields = norm['fields']
        self.mean_state = np.asarray(fields['state']['mean'], np.float32)
        self.std_state = np.asarray(fields['state']['std'], np.float32)
        self.mean_cmd = np.asarray(fields['command']['mean'], np.float32)[:3]
        self.std_cmd = np.asarray(fields['command']['std'], np.float32)[:3]
        self.mean_act = np.asarray(fields['action']['mean'], np.float32)
        self.std_act = np.asarray(fields['action']['std'], np.float32)

        self._h5 = None
        self.ep_meta = []
        self.flat_items = []
        self.pools = {
            'down_normal': [],
            'down_tail': [],
            'up_normal': [],
            'up_tail': [],
        }

        for ep_idx, rec in enumerate(records):
            hp = rec['h5_path']
            terrain = rec['terrain']
            seed = int(rec['terrain_seed'])
            ticks = np.asarray(rec['ticks'], dtype=np.int64)
            is_tail = np.asarray(rec['is_tail'], dtype=bool)
            leg_diff = np.asarray(rec['leg_max_diff'], dtype=np.float32)

            with h5py.File(hp, 'r') as f:
                root = f['root_pos'][:, :2].astype(np.float64)
                distance = np.r_[0.0, np.cumsum(np.linalg.norm(np.diff(root, axis=0), axis=1))]
                times = f['depth_time'][:].astype(np.float64)
                available = f['depth_available_time'][:].astype(np.float64)
                when = f['time'][:][ticks].astype(np.float64)
                cap_ticks = np.clip(np.rint(times / 0.02).astype(np.int64), 0, len(distance) - 1)
                latest = np.minimum(
                    np.searchsorted(available, when + 1e-7, side='right'),
                    np.searchsorted(times, when + 1e-7, side='right'),
                ) - 1
                selected = np.empty((len(latest), 4), dtype=np.int64)
                depth_dist = distance[cap_ticks]
                for idx_u in np.unique(latest):
                    selected[latest == idx_u] = select_sparse_indices(depth_dist, times, idx_u)
                # Causal check on computed keyframe indices too
                assert np.all(available[selected] <= when[:, None] + 1e-7), f"Non-causal selected in {hp}"
                ages = np.clip(when[:, None] - times[selected], 0.0, 1.5).astype(np.float32)

            self.ep_meta.append(dict(
                h5_path=hp,
                terrain=terrain,
                terrain_seed=seed,
                selected=selected,
                cap_ticks=cap_ticks,
                distance=distance,
                ages=ages,
            ))

            prefix = 'down' if terrain == 'stairs_down' else 'up'
            for local_i in range(len(ticks)):
                gidx = len(self.flat_items)
                self.flat_items.append((ep_idx, local_i, int(ticks[local_i]), bool(is_tail[local_i]), float(leg_diff[local_i])))
                pkey = f'{prefix}_{"tail" if is_tail[local_i] else "normal"}'
                self.pools[pkey].append(gidx)

        self.pools = {k: np.asarray(v, dtype=np.int64) for k, v in self.pools.items()}

    def __len__(self) -> int:
        return len(self.flat_items)

    def _get_h5(self, path: str) -> h5py.File:
        if self._h5 is None:
            self._h5 = H5LRUCache(maxsize=96)
        return self._h5.get(path)

    def __getitem__(self, index: int) -> dict:
        ep_idx, local_i, anchor, is_tail, leg_diff = self.flat_items[int(index)]
        meta = self.ep_meta[ep_idx]
        ep = self._get_h5(meta['h5_path'])

        h_sl = slice(anchor - 9, anchor + 1)
        state_raw = ep['state'][h_sl].astype(np.float32).copy()
        state_raw[:, 61:64] = 0.0
        state_hist = (state_raw - self.mean_state) / self.std_state
        cmd_hist = (ep['command'][h_sl, :3].astype(np.float32) - self.mean_cmd) / self.std_cmd
        vel_valid = np.zeros((10,), dtype=bool)
        upper_ref = np.zeros((10, 15), dtype=np.float32)
        upper_ref[:, :-1] = ep['ref_upper_dof'][h_sl].astype(np.float32)
        upper_ref[:, -1] = 1.0

        act_t0_raw = ep['action'][anchor].astype(np.float32)
        act_t0_norm = (act_t0_raw - self.mean_act) / self.std_act
        exec_t0_raw = ep['executed_action'][anchor].astype(np.float32)

        indices = meta['selected'][local_i]
        cap_ticks = meta['cap_ticks']
        distance = meta['distance']
        unique, inverse = np.unique(indices, return_inverse=True)
        u_ticks = cap_ticks[unique]
        cap_ticks_u, pose_inv = np.unique(u_ticks, return_inverse=True)
        pose_idx = pose_inv[inverse]

        raw = dict(
            depth_m=ep['depth'][unique][inverse].astype(np.float32) * 0.001,
            depth_valid=ep['depth_valid'][unique][inverse],
            depth_K=ep['depth_intrinsics'][unique][inverse].astype(np.float32),
            cap_pos=ep['root_pos'][cap_ticks_u][pose_idx].astype(np.float32),
            cap_quat=ep['root_rot'][cap_ticks_u][pose_idx].astype(np.float32),
            cap_q3=ep['joint_pos'][cap_ticks_u, 12:15][pose_idx].astype(np.float32),
            pos=ep['root_pos'][anchor].astype(np.float32),
            quat=ep['root_rot'][anchor].astype(np.float32),
            sole=ep['foot_sole_pos'][anchor].astype(np.float32),
            distance=(distance[cap_ticks[indices[-1]]] - distance[cap_ticks[indices]]).astype(np.float32),
            indices=indices.astype(np.int64),
        )
        return dict(
            obs=dict(
                state=torch.from_numpy(state_hist),
                base_velocity_valid=torch.from_numpy(vel_valid),
                command=torch.from_numpy(cmd_hist),
                upper_reference=torch.from_numpy(upper_ref),
                depth_age=torch.from_numpy(meta['ages'][local_i]),
            ),
            depth_raw={k: torch.from_numpy(np.ascontiguousarray(v)) for k, v in raw.items()},
            action_t0=torch.from_numpy(act_t0_norm),
            action_t0_raw=torch.from_numpy(act_t0_raw),
            exec_t0_raw=torch.from_numpy(exec_t0_raw),
            is_tail=torch.tensor(1 if is_tail else 0, dtype=torch.int64),
            leg_diff=torch.tensor(leg_diff, dtype=torch.float32),
            terrain_code=torch.tensor(0 if meta['terrain'] == 'stairs_down' else 1, dtype=torch.int64),
            ep_idx=torch.tensor(ep_idx, dtype=torch.int64),
            tick=torch.tensor(anchor, dtype=torch.int64),
            terrain_seed=torch.tensor(meta['terrain_seed'], dtype=torch.int64),
        )


def pre_switch_batch_sampler(
    ds: PreSwitchT0Dataset,
    batch_size: int,
    num_batches: int,
    seed: int,
    down_prob: float = 0.70,
    tail_prob: float = 0.35,
):
    rng = np.random.default_rng(seed)
    for _ in range(num_batches):
        batch = []
        for _b in range(batch_size):
            prefix = 'down' if rng.random() < down_prob else 'up'
            want_tail = rng.random() < tail_prob
            pool = ds.pools[f'{prefix}_{"tail" if want_tail else "normal"}']
            if len(pool) == 0:
                pool = ds.pools[f'{prefix}_normal']
            batch.append(int(rng.choice(pool)))
        yield batch


def save_il_ckpt(path: Path, model: torch.nn.Module, base_ckpt: dict, step: int, extra: dict) -> None:
    check_disk()
    tmp = path.with_suffix('.pending')
    sd = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
    torch.save(
        dict(
            format=POLICY_FORMAT,
            step=int(step),
            seed=int(extra.get('seed', 20261215)),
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
    tmp.replace(path)


def ema_drift_stats(ema_model: torch.nn.Module, ref_model: torch.nn.Module) -> tuple[float, float]:
    max_d = 0.0
    sq_sum = 0.0
    n_el = 0
    with torch.no_grad():
        for p_e, p_r in zip(ema_model.parameters(), ref_model.parameters()):
            d = (p_e.float() - p_r.float()).abs()
            max_d = max(max_d, float(d.max().item()))
            sq_sum += float((d * d).sum().item())
            n_el += d.numel()
    return max_d, math.sqrt(sq_sum / max(1, n_el))


def batch_checksum(obs: dict, tgt_a: torch.Tensor, za: torch.Tensor) -> str:
    h = hashlib.sha256()
    for t in (obs['state'], obs['command'], obs['pointmap'], tgt_a, za):
        h.update(t.detach().float().cpu().numpy().tobytes()[:4096])
    return h.hexdigest()[:16]


def run_smoke(args) -> None:
    device = torch.device('cuda:0')
    norm = json.loads(NORM_PATH.read_text())
    manifest = json.loads(args.manifest.read_text())

    # 1. Verify checkpoint metadata & parity
    base_sha = file_sha256_str(args.baseline)
    assert base_sha.startswith('c3864af936e3'), f"Unexpected baseline sha: {base_sha}"
    base_ckpt = torch.load(args.baseline, map_location='cpu', weights_only=True)
    assert base_ckpt['normalizer_sha256'] == file_sha256_str(NORM_PATH)

    ref_model, diffusion, _ = load_pointmap_cmdcfg_policy(args.baseline, NORM_PATH, device='cuda:0')
    ref_sampler = TwoPassPointMapCmdCFG(ref_model, diffusion, 'off', 1.0).to(device).eval()

    # 2. Verify datasets & zero leakage
    index = json.loads(args.base_index.read_text())
    if args.extra_index.is_file():
        index.update(json.loads(args.extra_index.read_text()))
    anchor_ds = FilteredMultiSkillDataset(index, 'train', norm, exclude_substr='stairs_up_r4_d6_34402')
    assert not any('34402' in str(ep.get('h5_path', '')) for ep in anchor_ds.episodes), "Leakage in anchor_ds!"
    corr_ds = PreSwitchT0Dataset(manifest['splits']['pre_switch_train'], norm)
    assert len(corr_ds) == 12527 + 3259, f"Unexpected corr_ds len={len(corr_ds)}"

    # 3. Real batch checks + autograd mask proof
    corr_sampler = pre_switch_batch_sampler(corr_ds, 16, 4, seed=args.seed + 500)
    corr_loader = DataLoader(corr_ds, batch_sampler=corr_sampler, collate_fn=default_collate, num_workers=0)
    raw_corr = next(iter(corr_loader))
    act_raw = raw_corr['action_t0_raw']
    exec_raw = raw_corr['exec_t0_raw']
    leg_diff_max = float((act_raw[:, :12] - exec_raw[:, :12]).abs().max().item())
    assert leg_diff_max > 0.01, f"action_t0 unexpectedly identical to executed_action_t0: {leg_diff_max}"
    assert not bool(raw_corr['obs']['base_velocity_valid'].any())
    assert float((raw_corr['obs']['upper_reference'][:, :, -1] - 1.0).abs().max().item()) == 0.0

    # Move & build pointmaps
    student_model, _, _ = load_pointmap_cmdcfg_policy(args.baseline, NORM_PATH, device='cuda:0')
    student_model.train().requires_grad_(True)
    student_sampler = TwoPassPointMapCmdCFG(student_model, diffusion, 'off', 1.0).to(device).train()

    batch_c = build_pointmaps_on_gpu(move(raw_corr, device), augment=True)
    obs_c = {k: v for k, v in batch_c['obs'].items() if k != 'command_valid'}
    za_c = torch.zeros((16, HORIZON, ACTION_DIM), device=device)
    zs_c = torch.zeros((16, HORIZON, CONTINUOUS_DIM), device=device)
    gt_a0 = batch_c['action_t0'].float()

    with torch.amp.autocast('cuda', dtype=torch.bfloat16):
        pred_a, pred_s = student_sampler.denoise(obs_c, za_c, zs_c)
        l_t0 = F.mse_loss(pred_a[:, 0, :].float(), gt_a0)
    ga, gs = torch.autograd.grad(l_t0, [pred_a, pred_s], allow_unused=True, retain_graph=True)
    g_step0 = float(ga[:, 0, :].abs().max().item())
    g_fut = float(ga[:, 1:, :].abs().max().item())
    g_state = 0.0 if gs is None else float(gs.abs().max().item())
    assert g_step0 > 0.0 and g_fut == 0.0 and g_state == 0.0, (g_step0, g_fut, g_state)

    student_model.zero_grad(set_to_none=True)
    l_t0.backward()
    param_grads = [float(p.grad.abs().max().item()) for p in student_model.parameters() if p.grad is not None]
    assert len(param_grads) > 0 and max(param_grads) > 0.0 and all(math.isfinite(x) for x in param_grads)

    # 4. Short 10-step smoke runs for BOTH ctrl and corr + standing_probe + paired anchor batch check
    smoke_dir = args.output
    smoke_dir.mkdir(parents=True, exist_ok=True)
    smoke_res = {}
    for variant in ('ctrl', 'corr'):
        sub = smoke_dir / variant
        sub.mkdir(parents=True, exist_ok=True)
        run_args = argparse.Namespace(
            variant=variant,
            baseline=args.baseline,
            base_index=args.base_index,
            extra_index=args.extra_index,
            manifest=args.manifest,
            probe_h5=args.probe_h5,
            output=sub,
            steps=10,
            batch_anchor=16,
            batch_corr=8,
            lr=1e-5,
            min_lr=1e-6,
            warmup=3,
            ema_rate=0.985,
            det_prob=0.80,
            w_corr_t0=0.35,
            w_corr_keep=0.15,
            down_prob=0.70,
            tail_prob=0.35,
            save_interval=10,
            log_interval=5,
            num_workers=0,
            seed=args.seed,
            is_smoke=True,
        )
        smoke_res[variant] = run_train(run_args)
        # Verify final.pt loads and passes standing_probe, then clean temp smoke checkpoints
        sp = run_standing_probe(sub / 'final.pt', args.probe_h5, device='cuda:0', cfg_scale=1.0, cfg_mode='off')
        assert sp['passed'] is True, f"Smoke standing probe failed for {variant}: {sp}"
        smoke_res[variant]['standing_probe'] = sp
        for ck in sub.glob('*.pt'):
            ck.unlink()

    assert smoke_res['ctrl']['step1_anchor_chk'] == smoke_res['corr']['step1_anchor_chk'], (
        smoke_res['ctrl']['step1_anchor_chk'], smoke_res['corr']['step1_anchor_chk']
    )

    report = dict(
        baseline_sha256=base_sha,
        anchor_episodes=len(anchor_ds.episodes),
        anchor_excluded_34402=anchor_ds.excluded_episodes,
        corr_train_frames=len(corr_ds),
        batch_leg_diff_max=round(leg_diff_max, 5),
        grad_mask_proof=dict(step0_max=g_step0, fut_steps_1_19_max=g_fut, future_state_max=g_state, max_param_grad=max(param_grads)),
        paired_step1_anchor_chk=smoke_res['ctrl']['step1_anchor_chk'],
        ctrl_smoke=smoke_res['ctrl'],
        corr_smoke=smoke_res['corr'],
    )
    (smoke_dir / 'smoke_report.json').write_text(json.dumps(report, indent=2) + '\n')
    print(json.dumps(report, indent=2))
    print('SMOKE_ALL_PASS', flush=True)


def run_train(args) -> dict:
    device = torch.device('cuda:0')
    check_disk()
    args.output.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)

    norm = json.loads(NORM_PATH.read_text())
    index = json.loads(args.base_index.read_text())
    if args.extra_index.is_file():
        index.update(json.loads(args.extra_index.read_text()))

    anchor_ds = FilteredMultiSkillDataset(index, 'train', norm, exclude_substr='stairs_up_r4_d6_34402')
    anchor_sampler = balanced_batch_sampler(
        anchor_ds,
        args.batch_anchor,
        pair_ratio=0.0,
        num_batches=args.steps + 5,
        seed=args.seed,
        rank=0,
        dagger_ratio=0.50,
        flat_onset_ratio=0.65,
        skill_weights=STAGE4_SKILL_WEIGHTS,
        r5_pool_prob=0.45,
        r4_pool_prob=0.30,
        handoff_prob=0.45,
    )
    anchor_loader = DataLoader(
        anchor_ds, batch_sampler=anchor_sampler, collate_fn=collate_pairs,
        num_workers=args.num_workers, pin_memory=True,
    )
    anchor_it = iter(anchor_loader)

    corr_it = None
    if args.variant == 'corr':
        manifest = json.loads(args.manifest.read_text())
        corr_ds = PreSwitchT0Dataset(manifest['splits']['pre_switch_train'], norm)
        corr_sampler = pre_switch_batch_sampler(
            corr_ds, args.batch_corr, args.steps + 5, seed=args.seed + 555,
            down_prob=args.down_prob, tail_prob=args.tail_prob,
        )
        corr_loader = DataLoader(
            corr_ds, batch_sampler=corr_sampler, collate_fn=default_collate,
            num_workers=args.num_workers, pin_memory=True,
        )
        corr_it = iter(corr_loader)

    base_ckpt = torch.load(args.baseline, map_location='cpu', weights_only=True)
    ref_model, diffusion, _ = load_pointmap_cmdcfg_policy(args.baseline, NORM_PATH, device='cuda:0')
    ref_model.eval().requires_grad_(False)
    ref_sampler = TwoPassPointMapCmdCFG(ref_model, diffusion, 'off', 1.0).to(device).eval()

    student_model, _, _ = load_pointmap_cmdcfg_policy(args.baseline, NORM_PATH, device='cuda:0')
    student_model.train().requires_grad_(True)
    ema_model = copy.deepcopy(student_model).eval().requires_grad_(False)
    student_sampler = TwoPassPointMapCmdCFG(student_model, diffusion, 'off', 1.0).to(device).train()

    # Explicitly disable implicit weight_decay so ctrl_anchor_only stays zero-drift on L_anchor ~= 0
    optimizer = torch.optim.AdamW(student_model.parameters(), lr=args.lr, betas=(0.9, 0.999), weight_decay=0.0)

    # Isolate CUDA RNG state for anchor stream vs corr stream so anchor batches/augments/noise are bit-identical
    with torch.cuda.device(device):
        torch.cuda.manual_seed(args.seed + 7001)
        anchor_cuda_rng = torch.cuda.get_rng_state(device)
        torch.cuda.manual_seed(args.seed + 9001)
        corr_cuda_rng = torch.cuda.get_rng_state(device)

    log_path = args.output / 'train_log.jsonl'
    if log_path.exists():
        log_path.unlink()

    init_probe = None
    if not getattr(args, 'is_smoke', False):
        init_probe = run_standing_probe(args.baseline, args.probe_h5, device='cuda:0', cfg_scale=1.0, cfg_mode='off')
        print(json.dumps({'init_probe': init_probe}), flush=True)

    step1_chk = ''
    last_row = {}
    t0 = time.time()
    for step in range(1, args.steps + 1):
        if step <= args.warmup:
            cur_lr = args.lr * (0.1 + 0.9 * step / max(1, args.warmup))
        else:
            prog = min(1.0, (step - args.warmup) / max(1, args.steps - args.warmup))
            cur_lr = args.min_lr + 0.5 * (args.lr - args.min_lr) * (1.0 + math.cos(math.pi * prog))
        for pg in optimizer.param_groups:
            pg['lr'] = float(cur_lr)

        # Anchor stream under isolated anchor CUDA RNG state
        raw_a, _, _ = next(anchor_it)
        saved_rng = torch.cuda.get_rng_state(device)
        torch.cuda.set_rng_state(anchor_cuda_rng, device)
        batch_a = build_pointmaps_on_gpu(move(raw_a, device), augment=True)
        obs_a = {k: v for k, v in batch_a['obs'].items() if k != 'command_valid'}
        ba = int(obs_a['state'].shape[0])
        is_stoch_a = torch.rand((ba,), device=device) >= args.det_prob
        det_m_a = is_stoch_a.float()[:, None, None]
        za_a = torch.randn((ba, HORIZON, ACTION_DIM), device=device, dtype=torch.float32) * det_m_a
        zs_a = torch.randn((ba, HORIZON, CONTINUOUS_DIM), device=device, dtype=torch.float32) * det_m_a
        anchor_cuda_rng = torch.cuda.get_rng_state(device)
        torch.cuda.set_rng_state(saved_rng, device)

        with torch.no_grad():
            with torch.amp.autocast('cuda', dtype=torch.bfloat16):
                tgt_a, tgt_s = ref_sampler.denoise(obs_a, za_a, zs_a)
                tgt_a = tgt_a.float()
                tgt_s = tgt_s.float()

        if step == 1:
            step1_chk = batch_checksum(obs_a, tgt_a, za_a)

        # Optional corr stream under isolated corr CUDA RNG state
        if args.variant == 'corr':
            raw_c = next(corr_it)
            saved_rng = torch.cuda.get_rng_state(device)
            torch.cuda.set_rng_state(corr_cuda_rng, device)
            batch_c = build_pointmaps_on_gpu(move(raw_c, device), augment=True)
            obs_c = {k: v for k, v in batch_c['obs'].items() if k != 'command_valid'}
            bc = int(obs_c['state'].shape[0])
            is_stoch_c = torch.rand((bc,), device=device) >= args.det_prob
            det_m_c = is_stoch_c.float()[:, None, None]
            za_c = torch.randn((bc, HORIZON, ACTION_DIM), device=device, dtype=torch.float32) * det_m_c
            zs_c = torch.randn((bc, HORIZON, CONTINUOUS_DIM), device=device, dtype=torch.float32) * det_m_c
            corr_cuda_rng = torch.cuda.get_rng_state(device)
            torch.cuda.set_rng_state(saved_rng, device)
            gt_a0_c = batch_c['action_t0'].float()
            with torch.no_grad():
                with torch.amp.autocast('cuda', dtype=torch.bfloat16):
                    ref_a_c, _ = ref_sampler.denoise(obs_c, za_c, zs_c)
                    ref_delta_c = (ref_a_c[:, 1:4, :].float() - ref_a_c[:, 0:1, :].float())

        optimizer.zero_grad(set_to_none=True)
        with torch.amp.autocast('cuda', dtype=torch.bfloat16):
            pred_a, pred_s = student_sampler.denoise(obs_a, za_a, zs_a)
            loss_chunk = F.mse_loss(pred_a[:, :4].float(), tgt_a[:, :4])
            loss_fut = F.mse_loss(pred_a[:, 4:].float(), tgt_a[:, 4:])
            loss_state = F.mse_loss(pred_s.float(), tgt_s)
            loss_anchor = 3.0 * loss_chunk + 0.5 * loss_fut + 0.25 * loss_state

            if args.variant == 'corr':
                pred_a_c, _ = student_sampler.denoise(obs_c, za_c, zs_c)
                # Strictly t=0 expert action only (no t=1..19 or future_state labels!)
                loss_corr_t0 = F.mse_loss(pred_a_c[:, 0, :].float(), gt_a0_c)
                pred_delta_c = pred_a_c[:, 1:4, :].float() - pred_a_c[:, 0:1, :].float()
                loss_corr_keep = F.mse_loss(pred_delta_c, ref_delta_c)
                loss = loss_anchor + args.w_corr_t0 * loss_corr_t0 + args.w_corr_keep * loss_corr_keep
            else:
                loss_corr_t0 = pred_a.new_zeros((), dtype=torch.float32)
                loss_corr_keep = pred_a.new_zeros((), dtype=torch.float32)
                loss = loss_anchor

        if not torch.isfinite(loss):
            raise RuntimeError(f"Nonfinite loss at step={step}")

        loss.backward()
        grad_norm = float(torch.nn.utils.clip_grad_norm_(student_model.parameters(), 1.0).item())
        optimizer.step()

        decay = min(args.ema_rate, (1.0 + step) / (10.0 + step))
        with torch.no_grad():
            torch._foreach_lerp_(list(ema_model.parameters()), list(student_model.parameters()), 1.0 - decay)

        if step == 1 or step % args.log_interval == 0 or step == args.steps:
            ema_max_d, ema_rms_d = ema_drift_stats(ema_model, ref_model)
            row = dict(
                variant=args.variant,
                step=step,
                elapsed_s=round(time.time() - t0, 1),
                lr=round(cur_lr, 8),
                loss=round(float(loss.item()), 6),
                loss_anchor=round(float(loss_anchor.item()), 6),
                loss_corr_t0=round(float(loss_corr_t0.item()), 6),
                loss_corr_keep=round(float(loss_corr_keep.item()), 6),
                grad_norm=round(grad_norm, 5),
                ema_max_diff=round(ema_max_d, 7),
                ema_rms_diff=round(ema_rms_d, 7),
                step1_anchor_chk=step1_chk if step == 1 else None,
            )
            last_row = row
            print(json.dumps(row), flush=True)
            with log_path.open('a') as f:
                f.write(json.dumps(row) + '\n')

        if step % args.save_interval == 0 or step == args.steps:
            ckpt_p = args.output / ('final.pt' if step == args.steps else f'step{step:04d}.pt')
            extra = dict(stage=f'il_round1_{args.variant}', step=step, seed=args.seed, w_corr_t0=args.w_corr_t0, w_corr_keep=args.w_corr_keep)
            save_il_ckpt(ckpt_p, ema_model, base_ckpt, step, extra)
            if not getattr(args, 'is_smoke', False):
                sp = run_standing_probe(ckpt_p, args.probe_h5, device='cuda:0', cfg_scale=1.0, cfg_mode='off')
                prow = dict(step=step, ckpt=str(ckpt_p), standing_probe=sp, blocked=(not bool(sp.get('passed'))))
                print(json.dumps(prow), flush=True)
                with log_path.open('a') as f:
                    f.write(json.dumps(prow) + '\n')
                if not sp.get('passed'):
                    (args.output / 'BLOCKED_STANDING_PROBE_FAILED').write_text(json.dumps(prow, indent=2) + '\n')
                    raise RuntimeError(f"Standing probe failed at step={step}, candidate blocked: {sp}")

    return dict(step1_anchor_chk=step1_chk, last_row=last_row)


def summarize_errors(leg_err: np.ndarray, waist_err: np.ndarray, arm_err: np.ndarray, full_err: np.ndarray,
                     jump01: np.ndarray, jump12: np.ndarray, ref_diff0: np.ndarray, ep_ids: np.ndarray,
                     seed_ids: np.ndarray) -> dict:
    leg_max = np.abs(leg_err).max(axis=1)
    res = dict(
        count=int(len(leg_err)),
        leg_mae_rad=round(float(np.abs(leg_err).mean()), 6),
        leg_rmse_rad=round(float(np.sqrt(np.mean(leg_err ** 2))), 6),
        waist_mae_rad=round(float(np.abs(waist_err).mean()), 6),
        arm_mae_rad=round(float(np.abs(arm_err).mean()), 6),
        full_mae_rad=round(float(np.abs(full_err).mean()), 6),
        frac_leg_max_gt_010=round(float((leg_max > 0.10).mean()), 5),
        p95_leg_max_rad=round(float(np.percentile(leg_max, 95)), 5),
        chunk_jump01_p50=round(float(np.median(jump01)), 5),
        chunk_jump01_p95=round(float(np.percentile(jump01, 95)), 5),
        chunk_jump12_p50=round(float(np.median(jump12)), 5),
        chunk_jump12_p95=round(float(np.percentile(jump12, 95)), 5),
        ref_t0_leg_mae_diff=round(float(np.abs(ref_diff0).mean()), 6),
    )
    ep_maes = [float(np.abs(leg_err[ep_ids == e]).mean()) for e in np.unique(ep_ids)]
    seed_maes = {str(int(s)): round(float(np.abs(leg_err[seed_ids == s]).mean()), 6) for s in np.unique(seed_ids)}
    res['ep_leg_mae_mean'] = round(float(np.mean(ep_maes)), 6)
    res['ep_leg_mae_median'] = round(float(np.median(ep_maes)), 6)
    res['by_seed_leg_mae'] = seed_maes
    return res


def run_eval_offline(args) -> None:
    device = torch.device('cuda:0')
    norm = json.loads(NORM_PATH.read_text())
    mean_act = np.asarray(norm['fields']['action']['mean'], dtype=np.float32)
    std_act = np.asarray(norm['fields']['action']['std'], dtype=np.float32)
    manifest = json.loads(args.manifest.read_text())

    ckpt_specs = []
    for item in args.ckpts:
        label, path_str = item.split('=', 1)
        cpath = Path(path_str)
        if (cpath.parent / 'BLOCKED_STANDING_PROBE_FAILED').is_file():
            raise RuntimeError(f"Refusing to evaluate blocked candidate {label}: {cpath}")
        sp_pre = run_standing_probe(cpath, args.probe_h5, device='cuda:0', cfg_scale=1.0, cfg_mode='off')
        if not sp_pre.get('passed'):
            raise RuntimeError(f"Standing probe failed for {label} ({cpath}): {sp_pre}")
        ckpt_specs.append((label, cpath, sp_pre))

    # Pre-cache frozen baseline predictions for ref_diff calculation
    models = {}
    for label, cpath, _ in ckpt_specs:
        m, diff, _ = load_pointmap_cmdcfg_policy(cpath, NORM_PATH, device='cuda:0')
        models[label] = TwoPassPointMapCmdCFG(m, diff, 'off', 1.0).to(device).eval()

    splits = {
        'val_down_official': PreSwitchT0Dataset(manifest['splits']['pre_switch_val_down_official'], norm),
        'val_up_holdout': PreSwitchT0Dataset(manifest['splits']['pre_switch_val_up_holdout'], norm),
    }

    npz_payload = {}
    results = {}
    for sname, ds in splits.items():
        loader = DataLoader(ds, batch_size=32, shuffle=False, collate_fn=default_collate, num_workers=2)
        cached_batches = []
        with torch.inference_mode():
            for raw_b in loader:
                b_gpu = build_pointmaps_on_gpu(move(raw_b, device), augment=False)
                obs = {k: v for k, v in b_gpu['obs'].items() if k != 'command_valid'}
                bs = int(obs['state'].shape[0])
                za = torch.zeros((bs, HORIZON, ACTION_DIM), device=device)
                zs = torch.zeros((bs, HORIZON, CONTINUOUS_DIM), device=device)
                cached_batches.append((
                    obs, za, zs,
                    b_gpu['action_t0_raw'].cpu().numpy(),
                    b_gpu['exec_t0_raw'].cpu().numpy(),
                    b_gpu['is_tail'].cpu().numpy().astype(bool),
                    b_gpu['leg_diff'].cpu().numpy(),
                    b_gpu['ep_idx'].cpu().numpy(),
                    b_gpu['tick'].cpu().numpy(),
                    b_gpu['terrain_seed'].cpu().numpy(),
                ))

        # Compute frozen ref predictions if available, else first model
        ref_key = 'frozen_r5' if 'frozen_r5' in models else ckpt_specs[0][0]
        ref_preds0 = []
        with torch.inference_mode():
            for obs, za, zs, *_ in cached_batches:
                pa, _ = models[ref_key].denoise(obs, za, zs)
                pa_raw = pa.float().cpu().numpy() * std_act[None, None, :] + mean_act[None, None, :]
                ref_preds0.append(pa_raw[:, 0, :12])
        ref_preds0 = np.concatenate(ref_preds0, axis=0)

        split_out = {}
        shared_saved = False
        for label, cpath, _ in ckpt_specs:
            sampler = models[label]
            preds_list, gts_list, exec_list, tail_list, ldiff_list, ep_list, tick_list, seed_list = [], [], [], [], [], [], [], []
            with torch.inference_mode():
                for obs, za, zs, act_raw, ex_raw, is_tail, ld_arr, ep_i, tk_i, sd_i in cached_batches:
                    pa, _ = sampler.denoise(obs, za, zs)
                    pa_raw = pa.float().cpu().numpy() * std_act[None, None, :] + mean_act[None, None, :]
                    preds_list.append(pa_raw[:, :4, :])
                    gts_list.append(act_raw)
                    exec_list.append(ex_raw)
                    tail_list.append(is_tail)
                    ldiff_list.append(ld_arr)
                    ep_list.append(ep_i)
                    tick_list.append(tk_i)
                    seed_list.append(sd_i)

            preds = np.concatenate(preds_list, axis=0)  # [N, 4, 29]
            gts = np.concatenate(gts_list, axis=0)      # [N, 29]
            ex_arr = np.concatenate(exec_list, axis=0)
            tail_m = np.concatenate(tail_list, axis=0)
            ld_arr_all = np.concatenate(ldiff_list, axis=0)
            ep_arr = np.concatenate(ep_list, axis=0)
            tk_arr = np.concatenate(tick_list, axis=0)
            sd_arr = np.concatenate(seed_list, axis=0)

            if not shared_saved:
                npz_payload[f'{sname}/gt_t0'] = gts.astype(np.float32)
                npz_payload[f'{sname}/exec_t0'] = ex_arr.astype(np.float32)
                npz_payload[f'{sname}/is_tail'] = tail_m.astype(np.uint8)
                npz_payload[f'{sname}/leg_diff'] = ld_arr_all.astype(np.float32)
                npz_payload[f'{sname}/ep_idx'] = ep_arr.astype(np.int32)
                npz_payload[f'{sname}/tick'] = tk_arr.astype(np.int32)
                npz_payload[f'{sname}/terrain_seed'] = sd_arr.astype(np.int32)
                shared_saved = True
            npz_payload[f'{sname}/{label}_pred4'] = preds.astype(np.float32)

            full_err = preds[:, 0, :] - gts
            leg_err = full_err[:, :12]
            waist_err = full_err[:, 12:15]
            arm_err = full_err[:, 15:29]
            jump01 = np.abs(preds[:, 1, :12] - preds[:, 0, :12]).max(axis=1)
            jump12 = np.abs(preds[:, 2, :12] - preds[:, 1, :12]).max(axis=1)
            ref_diff0 = preds[:, 0, :12] - ref_preds0

            norm_m = ~tail_m
            ex_leg_mae = float(np.abs(ex_arr[:, :12] - gts[:, :12]).mean())
            split_out[label] = dict(
                executed_vs_expert_leg_mae=round(ex_leg_mae, 6),
                overall=summarize_errors(leg_err, waist_err, arm_err, full_err, jump01, jump12, ref_diff0, ep_arr, sd_arr),
                normal=summarize_errors(leg_err[norm_m], waist_err[norm_m], arm_err[norm_m], full_err[norm_m], jump01[norm_m], jump12[norm_m], ref_diff0[norm_m], ep_arr[norm_m], sd_arr[norm_m]),
                tail=summarize_errors(leg_err[tail_m], waist_err[tail_m], arm_err[tail_m], full_err[tail_m], jump01[tail_m], jump12[tail_m], ref_diff0[tail_m], ep_arr[tail_m], sd_arr[tail_m]),
            )
        results[sname] = split_out

    results['standing_probes'] = {label: sp for label, _, sp in ckpt_specs}

    args.output.parent.mkdir(parents=True, exist_ok=True)
    npz_path = args.output.with_name('offline_preds.npz')
    np.savez_compressed(npz_path, **npz_payload)
    results['offline_preds_npz'] = str(npz_path)
    args.output.write_text(json.dumps(results, indent=2) + '\n')
    print(json.dumps(results, indent=2))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument('--mode', required=True, choices=('smoke', 'train', 'eval_offline'))
    ap.add_argument('--variant', default='corr', choices=('ctrl', 'corr'))
    ap.add_argument('--baseline', type=Path, default=DEFAULT_BASELINE)
    ap.add_argument('--base-index', type=Path, default=DEFAULT_BASE_INDEX)
    ap.add_argument('--extra-index', type=Path, default=DEFAULT_EXTRA_INDEX)
    ap.add_argument('--manifest', type=Path, default=DEFAULT_MANIFEST)
    ap.add_argument('--probe-h5', type=Path, default=DEFAULT_PROBE_H5)
    ap.add_argument('--output', type=Path, required=True)
    ap.add_argument('--ckpts', nargs='*', default=[])
    ap.add_argument('--steps', type=int, default=600)
    ap.add_argument('--batch-anchor', type=int, default=32)
    ap.add_argument('--batch-corr', type=int, default=16)
    ap.add_argument('--lr', type=float, default=1.0e-5)
    ap.add_argument('--min-lr', type=float, default=1.0e-6)
    ap.add_argument('--warmup', type=int, default=60)
    ap.add_argument('--ema-rate', type=float, default=0.985)
    ap.add_argument('--det-prob', type=float, default=0.80)
    ap.add_argument('--w-corr-t0', type=float, default=0.35)
    ap.add_argument('--w-corr-keep', type=float, default=0.15)
    ap.add_argument('--down-prob', type=float, default=0.70)
    ap.add_argument('--tail-prob', type=float, default=0.35)
    ap.add_argument('--save-interval', type=int, default=300)
    ap.add_argument('--log-interval', type=int, default=25)
    ap.add_argument('--num-workers', type=int, default=2)
    ap.add_argument('--seed', type=int, default=20261215)
    args = ap.parse_args()

    if args.mode == 'smoke':
        run_smoke(args)
    elif args.mode == 'train':
        run_train(args)
    elif args.mode == 'eval_offline':
        run_eval_offline(args)


if __name__ == '__main__':
    main()
