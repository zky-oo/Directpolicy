"""R6B Isolated Single-GPU Trainer:
- Starts from frozen R5 (dp_final_r5_distill/student_final.pt)
- Restores R5 native flat_step_onset & flat_transition (stop-go + turn) sampling
- Separates r6b_stairs_down, r6_sim2real_dr, r5_dagger, and base pools cleanly
- Fixes visible-4-tick (-4:-2) leg-only (67:79) mild last_target augmentation,
  strictly gated to steady straight walking (protecting standing, step-onset, stop-go, turning)
- Adds paired zero-speed vs positive-speed two-step zero-noise frozen-R5 output fidelity loss
  ONLY on the flat subset (no pullback on obstacle terrains)
- Keeps p_uncond=0.15 for CFG preservation and runs dual-mode (off + cfg_step2 1.25) standing probes
- Supports --dry-run-verify (0 optimizer steps) for pre-training audit
"""
from __future__ import annotations

import argparse
from bisect import bisect_right
from collections import Counter, defaultdict
import copy
import hashlib
import json
import shutil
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

import h5py
import isaacgym  # noqa: F401
import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader

from foothold_loss import FootholdLoss
from g1_noise import training_noise
from pointmap_cmdcfg import PointMapCommandCFGDenoiser, TwoPassPointMapCmdCFG
from pointmap_student_runtime import run_standing_probe
from policy import CONTINUOUS_DIM, HORIZON, ACTION_DIM, POLICY_FORMAT, Diffusion, losses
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
)


def save_r6b_ckpt(path: Path, ema_model, diffusion, step: int, seed: int, extra: dict) -> None:
    """Standalone atomic save that records the TRUE seed (avoids train_dp_ddp_r5.save_ckpt hard-coded 20261206)."""
    check_disk()
    reserved = {'format', 'step', 'seed', 'model', 'ema', 'normalizer_sha256', 'model_config', 'diffusion'}
    clean_extra = {k: v for k, v in extra.items() if k not in reserved}
    norm_sha = hashlib.sha256(NORM_PATH.read_bytes()).hexdigest()
    tmp = path.with_suffix('.pending')
    sd = ema_model.state_dict()
    torch.save(
        dict(
            format=POLICY_FORMAT,
            step=int(step),
            seed=int(seed),
            model=sd,
            ema=sd,
            normalizer_sha256=norm_sha,
            model_config=ema_model.model_config,
            diffusion=diffusion.config(),
            **clean_extra,
        ),
        tmp,
    )
    tmp.replace(path)


class R6BDataset(MultiSkillPointMapDataset):
    """Same schema as MultiSkillPointMapDataset, returning is_flat flag for paired flat fidelity loss."""

    def __init__(self, index_dict: dict, split: str, norm: dict):
        super().__init__(index_dict, split, norm)
        # Strict train-only guard
        bad_splits = {row.get('split') for row in self.episodes if row.get('split') != split}
        if bad_splits:
            raise AssertionError(f'Split leakage detected: expected {split!r}, found {bad_splits}')

    def _load_single(self, index: int) -> dict:
        out = super()._load_single(index)
        eid = bisect_right(self.ends, index)
        out['is_flat'] = torch.tensor(self.skills[eid] == 'flat', dtype=torch.bool)
        return out


def compute_steady_walk_mask(cmd_norm: torch.Tensor, norm_c_mean: torch.Tensor, norm_c_std: torch.Tensor) -> torch.Tensor:
    """True only when ALL 10 history ticks are steady straight walking (protects standing, stop-go, onset, turning)."""
    cmd_raw = cmd_norm * norm_c_std.view(1, 1, 3) + norm_c_mean.view(1, 1, 3)
    vx = cmd_raw[:, :, 0]
    vy = cmd_raw[:, :, 1]
    vyaw = cmd_raw[:, :, 2]
    dvx = (vx[:, 1:] - vx[:, :-1]).abs().amax(dim=1)
    return (
        (vx.amin(dim=1) >= 0.25)
        & (vy.abs().amax(dim=1) <= 0.05)
        & (vyaw.abs().amax(dim=1) <= 0.05)
        & (dvx < 0.03)
    )


def apply_r6b_augmentations(
    batch: dict,
    norm_s_mean: torch.Tensor,
    norm_s_std: torch.Tensor,
    norm_c_mean: torch.Tensor,
    norm_c_std: torch.Tensor,
    blend_prob: float = 0.20,
    noise_prob: float = 0.25,
    noise_sigma_rad: float = 0.025,
    slot0_drop_prob: float = 0.15,
    slot01_drop_prob: float = 0.05,
) -> dict:
    """Mild visible-4-tick (-4:-2 blend, -4: noise) LEG-ONLY (67:79) augmentation gated strictly to steady straight walking."""
    obs = batch['obs']
    st = obs['state']  # (B, 10, 114) normalized
    B = st.shape[0]
    dev = st.device

    steady = compute_steady_walk_mask(obs['command'], norm_c_mean, norm_c_std)
    stats = dict(
        batch_size=int(B),
        steady_count=int(steady.sum().item()),
        blended_count=0,
        noised_count=0,
        slot0_drop_count=0,
        slot01_drop_count=0,
    )
    if not steady.any():
        return stats

    # 1. Mild visible-4-tick q-blend on OLDEST 2 VISIBLE ticks (-4:-2 => indices 6,7) LEG dims ONLY (67:79)
    m_blend = steady & (torch.rand(B, device=dev) < blend_prob)
    if m_blend.any():
        q_leg = st[m_blend, -4:-2, 0:12] * norm_s_std[0:12] + norm_s_mean[0:12]
        lt_leg = st[m_blend, -4:-2, 67:79] * norm_s_std[67:79] + norm_s_mean[67:79]
        alpha = 0.12 + 0.18 * torch.rand(int(m_blend.sum().item()), 1, 1, device=dev)
        lt_new = (1.0 - alpha) * lt_leg + alpha * q_leg
        st[m_blend, -4:-2, 67:79] = (lt_new - norm_s_mean[67:79]) / norm_s_std[67:79]
        stats['blended_count'] = int(m_blend.sum().item())

    # 2. Mild Gaussian noise on visible 4 ticks (-4:) LEG dims ONLY (67:79)
    m_noise = steady & (torch.rand(B, device=dev) < noise_prob)
    if m_noise.any():
        sigma_n = (noise_sigma_rad / norm_s_std[67:79]).view(1, 1, -1)
        st[m_noise, -4:, 67:79] = st[m_noise, -4:, 67:79] + torch.randn_like(st[m_noise, -4:, 67:79]) * sigma_n
        stats['noised_count'] = int(m_noise.sum().item())

    # 3. Cache slot dropout ONLY on steady walking (never perturbs flat standing/onset)
    pm = obs['pointmap']
    ag = obs['depth_age']
    u = torch.rand(B, device=dev)
    m_s0 = steady & (u < slot0_drop_prob)
    m_s01 = steady & (u < slot01_drop_prob)
    if m_s0.any():
        pm[m_s0, 0] = 0.0
        ag[m_s0, 0] = 1.5
        stats['slot0_drop_count'] = int(m_s0.sum().item())
    if m_s01.any():
        pm[m_s01, :2] = 0.0
        ag[m_s01, :2] = 1.5
        stats['slot01_drop_count'] = int(m_s01.sum().item())
    return stats


def _pick_from(rng: np.random.Generator, pool: np.ndarray, pair_pool: np.ndarray, want_pair: bool, pairable: np.ndarray):
    if want_pair and len(pair_pool) > 0:
        idx = int(pair_pool[int(rng.integers(0, len(pair_pool)))])
    else:
        idx = int(pool[int(rng.integers(0, len(pool)))])
    return idx, bool(want_pair and pairable[idx])


def build_r6b_pools(ds: R6BDataset) -> dict:
    """Explicitly partition indices without mixing R6/R6B into R5 DAgger or base pools."""
    r6b_pools = defaultdict(list)
    r6b_warn_onset_pools = defaultdict(list)
    r6_pools = defaultdict(list)
    r5_dag_pools = defaultdict(list)
    r5_r5_pools = defaultdict(list)
    r5_r5_handoff_pools = defaultdict(list)
    r5_r4_pools = defaultdict(list)
    r5_handoff_pools = defaultdict(list)
    base_pools = defaultdict(list)
    idx_group = np.empty(ds.total, dtype=object)

    start = 0
    for eid, (row, sk, cnt, handoff) in enumerate(zip(ds.episodes, ds.skills, ds.counts, ds.handoff_masks)):
        ids = np.arange(start, start + cnt, dtype=np.int64)
        sg = str(row.get('source_group', ''))
        hp = str(row.get('h5_path', ''))
        src = str(row.get('source', ''))
        is_flat_step = (
            src == 'flat_step_onset'
            or sg.startswith('flat_step_onset')
            or sg.startswith('flat_lateral_turn')
            or '/flat_lateral_turn' in hp
        )
        if sg == 'r6b_stairs_down':
            r6b_pools[sk].append(ids)
            idx_group[ids] = 'r6b_stairs_down'
            with h5py.File(hp, 'r') as f:
                evs = json.loads(str(f.attrs.get('trigger_events_json', '[]')))
            t_set = set()
            for ev in evs:
                if (
                    ev.get('event_kind') == 'from_student'
                    and ev.get('prev_was_student') is True
                    and str(ev.get('reason', '')).startswith('risk_warning')
                ):
                    tt = int(ev['step'])
                    t_set.update((tt, tt + 1, tt + 2, tt + 3))
            if t_set:
                anchors_e = ds.anchors[eid]
                matched = [start + li for li, a in enumerate(anchors_e) if int(a) in t_set]
                if matched:
                    r6b_warn_onset_pools[sk].append(np.asarray(matched, dtype=np.int64))
        elif sg == 'r6_sim2real_dr':
            r6_pools[sk].append(ids)
            idx_group[ids] = 'r6_sim2real_dr'
        elif (src == 'dagger' or sg.startswith('dagger_') or '/dagger_r' in hp) and not is_flat_step:
            r5_dag_pools[sk].append(ids)
            idx_group[ids] = 'r5_dagger'
            if np.any(handoff):
                r5_handoff_pools[sk].append(ids[handoff])
            if '/dagger_r5/' in hp:
                r5_r5_pools[sk].append(ids)
                if np.any(handoff):
                    r5_r5_handoff_pools[sk].append(ids[handoff])
            elif '/dagger_r4/' in hp:
                r5_r4_pools[sk].append(ids)
        else:
            base_pools[sk].append(ids)
            idx_group[ids] = 'base'
        start += cnt

    def _cat(d):
        return {k: np.concatenate(v) for k, v in d.items() if v}

    return dict(
        r6b_pools=_cat(r6b_pools),
        r6b_warn_onset_pools={k: np.unique(np.concatenate(v)) for k, v in r6b_warn_onset_pools.items() if v},
        r6_pools=_cat(r6_pools),
        r5_dag_pools=_cat(r5_dag_pools),
        r5_r5_pools=_cat(r5_r5_pools),
        r5_r5_handoff_pools=_cat(r5_r5_handoff_pools),
        r5_r4_pools=_cat(r5_r4_pools),
        r5_handoff_pools=_cat(r5_handoff_pools),
        base_pools=_cat(base_pools),
        idx_group=idx_group,
    )


def make_r6b_batches(
    ds: R6BDataset,
    pools: dict,
    batch_size: int,
    pair_ratio: float,
    num_batches: int,
    sampler_seed: int,
    skill_weights: dict[str, float],
    flat_onset_ratio: float = 0.65,
    r6_prob: float = 0.30,
    r5_dagger_prob: float = 0.40,
    r6b_sd_share: float = 0.50,
    r6b_warn_onset_prob: float = 0.15,
):
    rng = np.random.default_rng(sampler_seed)
    skills = list(skill_weights.keys())
    sw = np.array([skill_weights[s] for s in skills], dtype=np.float64)
    sw /= sw.sum()
    pairable = ds.pairable

    def _pair(d):
        return {k: v[pairable[v]] for k, v in d.items()}

    all_p = {k: np.asarray(v, np.int64) for k, v in ds.skill_pools.items() if len(v)}
    all_pp = _pair(all_p)
    r6b_p, r6b_pp = pools['r6b_pools'], _pair(pools['r6b_pools'])
    warn_p = pools['r6b_warn_onset_pools']
    warn_pp = _pair(warn_p)
    warn_all_set = set(np.concatenate(list(warn_p.values())).tolist()) if warn_p else set()
    r6_p, r6_pp = pools['r6_pools'], _pair(pools['r6_pools'])
    dag_p, dag_pp = pools['r5_dag_pools'], _pair(pools['r5_dag_pools'])
    dr5_p, dr5_pp = pools['r5_r5_pools'], _pair(pools['r5_r5_pools'])
    dr5h_p, dr5h_pp = pools['r5_r5_handoff_pools'], _pair(pools['r5_r5_handoff_pools'])
    dr4_p, dr4_pp = pools['r5_r4_pools'], _pair(pools['r5_r4_pools'])
    dh_p, dh_pp = pools['r5_handoff_pools'], _pair(pools['r5_handoff_pools'])
    base_p, base_pp = pools['base_pools'], _pair(pools['base_pools'])

    flat_step = ds.flat_step_onset_pool
    flat_step_pp = flat_step[pairable[flat_step]] if len(flat_step) else flat_step
    flat_trans = ds.flat_transition_pool
    flat_trans_pp = flat_trans[pairable[flat_trans]] if len(flat_trans) else flat_trans
    flat_step_set = set(flat_step.tolist())
    flat_trans_set = set(flat_trans.tolist())

    # Precompute nonzero-yaw flag per index for exact audit
    nz_yaw = np.zeros(ds.total, dtype=bool)
    st_i = 0
    for anchors, (_, _, _, _, cmds), cnt in zip(ds.anchors, ds.sparse, ds.counts):
        nz_yaw[st_i:st_i + cnt] = (np.abs(cmds[anchors, 2]) > 1e-3)
        st_i += cnt

    idx_group = pools['idx_group']
    audit = dict(
        sampler_seed=int(sampler_seed),
        num_batches=int(num_batches),
        batch_size=int(batch_size),
        total_draws=0,
        skill_weights=skill_weights,
        flat_onset_ratio=float(flat_onset_ratio),
        r6_prob_nonflat=float(r6_prob),
        r5_dagger_prob_nonflat=float(r5_dagger_prob),
        r6b_sd_share_within_r6=float(r6b_sd_share),
        by_group=Counter(),
        by_skill=Counter(),
        by_skill_group=defaultdict(Counter),
        flat_step_onset_draws=0,
        flat_transition_draws=0,
        r6b_warn_onset_explicit_draws=0,
        r6b_warn_onset_total_hits=0,
        nonzero_yaw_draws=0,
        nonzero_yaw_by_skill=Counter(),
    )

    n_pairs = max(1, int(round(batch_size * pair_ratio)))
    batches = []
    for _ in range(num_batches):
        chosen_skills = rng.choice(skills, size=batch_size, p=sw)
        pair_pos = set(int(x) for x in rng.permutation(batch_size)[:n_pairs])
        batch = []
        for i, sk in enumerate(chosen_skills):
            want_pair = i in pair_pos
            if sk == 'flat' and flat_onset_ratio > 0.0 and (len(flat_step) or len(flat_trans)) and rng.random() < flat_onset_ratio:
                if len(flat_step) and (len(flat_trans) == 0 or rng.random() < 0.50):
                    idx, ok = _pick_from(rng, flat_step, flat_step_pp, want_pair, pairable)
                else:
                    idx, ok = _pick_from(rng, flat_trans, flat_trans_pp, want_pair, pairable)
            elif sk != 'flat':
                u = rng.random()
                has_r6 = (sk in r6_p) or (sk in r6b_p)
                if has_r6 and u < r6_prob:
                    if sk in r6b_p and (sk not in r6_p or rng.random() < r6b_sd_share):
                        if sk in warn_p and len(warn_p[sk]) > 0 and rng.random() < r6b_warn_onset_prob:
                            idx, ok = _pick_from(rng, warn_p[sk], warn_pp[sk], want_pair, pairable)
                            audit['r6b_warn_onset_explicit_draws'] += 1
                        else:
                            idx, ok = _pick_from(rng, r6b_p[sk], r6b_pp[sk], want_pair, pairable)
                    else:
                        idx, ok = _pick_from(rng, r6_p[sk], r6_pp[sk], want_pair, pairable)
                elif (sk in dag_p) and u < (r6_prob + r5_dagger_prob):
                    if (sk in dr5_p) and rng.random() < 0.45:
                        if (sk in dr5h_p) and rng.random() < 0.40:
                            idx, ok = _pick_from(rng, dr5h_p[sk], dr5h_pp[sk], want_pair, pairable)
                        else:
                            idx, ok = _pick_from(rng, dr5_p[sk], dr5_pp[sk], want_pair, pairable)
                    elif (sk in dr4_p) and rng.random() < 0.30:
                        idx, ok = _pick_from(rng, dr4_p[sk], dr4_pp[sk], want_pair, pairable)
                    elif (sk in dh_p) and rng.random() < 0.40:
                        idx, ok = _pick_from(rng, dh_p[sk], dh_pp[sk], want_pair, pairable)
                    else:
                        idx, ok = _pick_from(rng, dag_p[sk], dag_pp[sk], want_pair, pairable)
                elif sk in base_p:
                    idx, ok = _pick_from(rng, base_p[sk], base_pp[sk], want_pair, pairable)
                else:
                    idx, ok = _pick_from(rng, all_p[sk], all_pp[sk], want_pair, pairable)
            else:
                idx, ok = _pick_from(rng, all_p[sk], all_pp[sk], want_pair, pairable)

            grp = str(idx_group[idx])
            audit['total_draws'] += 1
            audit['by_group'][grp] += 1
            audit['by_skill'][sk] += 1
            audit['by_skill_group'][sk][grp] += 1
            if sk == 'flat':
                if idx in flat_step_set:
                    audit['flat_step_onset_draws'] += 1
                if idx in flat_trans_set:
                    audit['flat_transition_draws'] += 1
            if idx in warn_all_set:
                audit['r6b_warn_onset_total_hits'] += 1
            if nz_yaw[idx]:
                audit['nonzero_yaw_draws'] += 1
                audit['nonzero_yaw_by_skill'][sk] += 1
            batch.append((idx, ok))
        batches.append(batch)

    tot = max(1, audit['total_draws'])
    flat_tot = max(1, audit['by_skill']['flat'])
    audit_json = dict(
        sampler_seed=audit['sampler_seed'],
        num_batches=audit['num_batches'],
        batch_size=audit['batch_size'],
        total_draws=audit['total_draws'],
        pool_window_counts=dict(
            r6b_stairs_down={k: int(len(v)) for k, v in r6b_p.items()},
            r6b_warn_onset={k: int(len(v)) for k, v in warn_p.items()},
            r6b_warn_onset_pairable={k: int(len(v)) for k, v in warn_pp.items()},
            r6_sim2real_dr={k: int(len(v)) for k, v in r6_p.items()},
            r5_dagger={k: int(len(v)) for k, v in dag_p.items()},
            base={k: int(len(v)) for k, v in base_p.items()},
            flat_step_onset=int(len(flat_step)),
            flat_transition=int(len(flat_trans)),
        ),
        global_group_frac={k: round(v / tot, 4) for k, v in sorted(audit['by_group'].items())},
        global_r6_plus_r6b_frac=round((audit['by_group']['r6_sim2real_dr'] + audit['by_group']['r6b_stairs_down']) / tot, 4),
        global_skill_frac={k: round(v / tot, 4) for k, v in sorted(audit['by_skill'].items())},
        per_skill_group_frac={
            sk: {g: round(c / max(1, audit['by_skill'][sk]), 4) for g, c in sorted(gd.items())}
            for sk, gd in sorted(audit['by_skill_group'].items())
        },
        flat_step_onset_share_of_flat=round(audit['flat_step_onset_draws'] / flat_tot, 4),
        flat_transition_share_of_flat=round(audit['flat_transition_draws'] / flat_tot, 4),
        r6b_warn_onset_prob=float(r6b_warn_onset_prob),
        r6b_warn_onset_pool_size=int(len(warn_all_set)),
        r6b_warn_onset_pairable_size=int(sum(len(v) for v in warn_pp.values())),
        r6b_warn_onset_explicit_draws=int(audit['r6b_warn_onset_explicit_draws']),
        r6b_warn_onset_total_hits=int(audit['r6b_warn_onset_total_hits']),
        r6b_warn_onset_share_of_r6b_sd=round(audit['r6b_warn_onset_total_hits'] / max(1, audit['by_group']['r6b_stairs_down']), 4),
        r6b_warn_onset_share_global=round(audit['r6b_warn_onset_total_hits'] / tot, 4),
        nonzero_yaw_frac_global=round(audit['nonzero_yaw_draws'] / tot, 4),
        nonzero_yaw_frac_by_skill={
            sk: round(audit['nonzero_yaw_by_skill'][sk] / max(1, audit['by_skill'][sk]), 4)
            for sk in sorted(audit['by_skill'].keys())
        },
    )
    return batches, audit_json


def compute_flat_paired_fidelity_loss(
    r5_sampler: TwoPassPointMapCmdCFG,
    st_sampler: TwoPassPointMapCmdCFG,
    batch: dict,
    norm_c_mean: torch.Tensor,
    norm_c_std: torch.Tensor,
    max_flat: int = 16,
) -> tuple[torch.Tensor, int]:
    """Paired zero-speed vs positive-speed two-step zero-noise frozen-R5 output fidelity ONLY on flat subset."""
    is_flat = batch.get('is_flat')
    if is_flat is None or not is_flat.any():
        z = batch['action'].new_zeros(())
        return z, 0
    f_idx = torch.nonzero(is_flat, as_tuple=False).squeeze(-1)[:max_flat]
    m = int(f_idx.numel())
    dev = f_idx.device
    base_obs = {k: v[f_idx] for k, v in batch['obs'].items() if k != 'command_valid'}
    H = base_obs['command'].shape[1]

    obs_zero = dict(base_obs)
    cmd0_raw = torch.zeros((m, 3), device=dev, dtype=torch.float32)
    obs_zero['command'] = ((cmd0_raw - norm_c_mean) / norm_c_std).unsqueeze(1).expand(-1, H, -1).clone()
    obs_zero['base_velocity_valid'] = torch.zeros_like(base_obs['base_velocity_valid'], dtype=torch.bool)

    vx_choices = torch.tensor([0.35, 0.50], device=dev, dtype=torch.float32)
    vxp = vx_choices[torch.randint(0, 2, (m,), device=dev)]
    cmdp_raw = torch.zeros((m, 3), device=dev, dtype=torch.float32)
    cmdp_raw[:, 0] = vxp
    obs_pos = dict(base_obs)
    obs_pos['command'] = ((cmdp_raw - norm_c_mean) / norm_c_std).unsqueeze(1).expand(-1, H, -1).clone()
    obs_pos['base_velocity_valid'] = torch.zeros_like(base_obs['base_velocity_valid'], dtype=torch.bool)

    za = torch.zeros((m, HORIZON, ACTION_DIM), device=dev, dtype=torch.float32)
    zs = torch.zeros((m, HORIZON, CONTINUOUS_DIM), device=dev, dtype=torch.float32)

    with torch.no_grad():
        with torch.amp.autocast('cuda', dtype=torch.bfloat16):
            r5_a0, _ = r5_sampler.denoise(obs_zero, za, zs)
            r5_ap, _ = r5_sampler.denoise(obs_pos, za, zs)
        r5_a0 = r5_a0[:, :4].float()
        r5_ap = r5_ap[:, :4].float()

    with torch.amp.autocast('cuda', dtype=torch.bfloat16):
        st_a0, _ = st_sampler.denoise(obs_zero, za, zs)
        st_ap, _ = st_sampler.denoise(obs_pos, za, zs)
    st_a0 = st_a0[:, :4].float()
    st_ap = st_ap[:, :4].float()

    loss_0 = F.mse_loss(st_a0, r5_a0)
    loss_p = F.mse_loss(st_ap, r5_ap)
    loss_diff = F.mse_loss(st_ap - st_a0, r5_ap - r5_a0)
    return loss_0 + loss_p + 2.0 * loss_diff, m


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--base-index', type=Path, required=True)
    ap.add_argument('--extra-index', type=Path, required=True)
    ap.add_argument('--r6b-index', type=Path, required=True)
    ap.add_argument('--init-from', type=Path, required=True)
    ap.add_argument('--ref-ckpt', type=Path, default=None)
    ap.add_argument('--output', type=Path, required=True)
    ap.add_argument('--steps', type=int, default=400)
    ap.add_argument('--batch-size', type=int, default=64)
    ap.add_argument('--grad-accum', type=int, default=2)
    ap.add_argument('--peak-lr', type=float, default=1.0e-5)
    ap.add_argument('--warmup', type=int, default=40)
    ap.add_argument('--ema-rate', type=float, default=0.99)
    ap.add_argument('--p-uncond', type=float, default=0.15)
    ap.add_argument('--adj-weight', type=float, default=0.5)
    ap.add_argument('--fidelity-weight', type=float, default=1.0)
    ap.add_argument('--max-flat-fid', type=int, default=16)
    ap.add_argument('--pair-ratio', type=float, default=0.5)
    ap.add_argument('--flat-onset-ratio', type=float, default=0.65)
    ap.add_argument('--r6-prob', type=float, default=0.30)
    ap.add_argument('--r5-dagger-prob', type=float, default=0.40)
    ap.add_argument('--r6b-sd-share', type=float, default=0.50)
    ap.add_argument('--r6b-warn-onset-prob', type=float, default=0.15)
    ap.add_argument('--blend-prob', type=float, default=0.20)
    ap.add_argument('--noise-prob', type=float, default=0.25)
    ap.add_argument('--noise-sigma', type=float, default=0.025)
    ap.add_argument('--probe-interval', type=int, default=100)
    ap.add_argument('--num-workers', type=int, default=3)
    ap.add_argument('--log-interval', type=int, default=25)
    ap.add_argument('--seed', type=int, default=20261220)
    ap.add_argument('--probe-h5', type=Path, default=Path('/data/g1_stairs_work/g1_waist_d455_20261201/flat_clean_81301/episode_000.h5'))
    ap.add_argument('--dry-run-verify', action='store_true')
    args = ap.parse_args()

    check_disk()
    args.output.mkdir(parents=True, exist_ok=True)
    device = torch.device('cuda:0')
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    sampler_seed = args.seed + 101

    norm = json.loads(NORM_PATH.read_text())
    norm_s_mean = torch.as_tensor(norm['fields']['state']['mean'], dtype=torch.float32, device=device)
    norm_s_std = torch.as_tensor(norm['fields']['state']['std'], dtype=torch.float32, device=device)
    norm_c_mean = torch.as_tensor(norm['fields']['command']['mean'][:3], dtype=torch.float32, device=device)
    norm_c_std = torch.as_tensor(norm['fields']['command']['std'][:3], dtype=torch.float32, device=device)

    index = json.loads(args.base_index.read_text())
    if args.extra_index.is_file():
        index.update(json.loads(args.extra_index.read_text()))
    if args.r6b_index.is_file():
        index.update(json.loads(args.r6b_index.read_text()))

    # Verify probe_h5 is strictly excluded from train split
    probe_resolved = str(args.probe_h5.resolve())
    train_ds = R6BDataset(index, 'train', norm)
    for row in train_ds.episodes:
        if str(Path(row['h5_path']).resolve()) == probe_resolved:
            raise AssertionError(f'probe_h5 leaked into train split: {probe_resolved}')

    pools = build_r6b_pools(train_ds)
    skill_weights = {
        'flat': 0.18,
        'stairs_down': 0.18,
        'stepping_stones_columns': 0.18,
        'low_platforms': 0.16,
        'stairs_up': 0.10,
        'gap': 0.10,
        'slopes': 0.10,
    }
    n_audit_batches = args.steps * args.grad_accum
    batches, audit = make_r6b_batches(
        train_ds, pools, args.batch_size, args.pair_ratio, n_audit_batches, sampler_seed,
        skill_weights, args.flat_onset_ratio, args.r6_prob, args.r5_dagger_prob, args.r6b_sd_share, args.r6b_warn_onset_prob,
    )
    audit['torch_seed'] = int(args.seed)
    audit['np_seed'] = int(args.seed)
    audit['p_uncond'] = float(args.p_uncond)
    audit['probe_h5'] = probe_resolved
    audit['probe_h5_excluded_from_train'] = True
    audit['train_episodes'] = int(len(train_ds.episodes))
    audit['val_episodes_in_train_ds'] = int(sum(1 for r in train_ds.episodes if r.get('split') != 'train'))
    (args.output / 'sampling_audit.json').write_text(json.dumps(audit, indent=2) + '\n')
    print('R6B_SAMPLING_AUDIT', json.dumps(audit), flush=True)

    model = PointMapCommandCFGDenoiser(width=512, layers=6, heads=8, num_steps=100, history_window=4).to(device)
    init_ckpt = torch.load(args.init_from, map_location='cpu', weights_only=False)
    sd = init_ckpt.get('ema', init_ckpt['model'])
    model.load_state_dict(sd, strict=True)
    if args.ref_ckpt is not None:
        r5_ref = PointMapCommandCFGDenoiser(width=512, layers=6, heads=8, num_steps=100, history_window=4).to(device)
        ref_ckpt = torch.load(args.ref_ckpt, map_location='cpu', weights_only=False)
        r5_ref.load_state_dict(ref_ckpt.get('ema', ref_ckpt['model']), strict=True)
        r5_ref.eval()
        print('R5_REF_LOADED_FROM:', str(args.ref_ckpt), flush=True)
    else:
        r5_ref = copy.deepcopy(model).eval()
    for p in r5_ref.parameters():
        p.requires_grad_(False)
    ema_model = copy.deepcopy(model).eval()

    diffusion = Diffusion(device, **SCHEDULE)
    r5_sampler = TwoPassPointMapCmdCFG(r5_ref, diffusion, 'off', 1.0)
    st_sampler = TwoPassPointMapCmdCFG(model, diffusion, 'off', 1.0)
    criterion = FootholdLoss(norm).to(device)

    loader = DataLoader(train_ds, batch_sampler=batches, collate_fn=collate_pairs, num_workers=args.num_workers, pin_memory=True)
    it = iter(loader)

    if args.dry_run_verify:
        model.eval()
        # 1. Pull real batch containing both steady walk and flat/onset/turn samples
        raw_chk, _, _ = next(it)
        batch_chk = build_pointmaps_on_gpu(move(raw_chk, device), augment=False)
        st_before = batch_chk['obs']['state'].clone()
        steady = compute_steady_walk_mask(batch_chk['obs']['command'], norm_c_mean, norm_c_std)
        non_steady = ~steady

        # 1a. Verify visible-4-tick leg-only blend affects model output on steady walk, and non-steady/upper are untouched
        st_aug_batch = {
            'obs': {k: v.clone() for k, v in batch_chk['obs'].items()},
            'action': batch_chk['action'].clone(),
        }
        # Force blend_prob=1.0, noise_prob=0.0, no slot drop for deterministic check
        aug_stats = apply_r6b_augmentations(
            st_aug_batch, norm_s_mean, norm_s_std, norm_c_mean, norm_c_std,
            blend_prob=1.0, noise_prob=0.0, noise_sigma_rad=0.0, slot0_drop_prob=0.0, slot01_drop_prob=0.0,
        )
        diff_all = (st_aug_batch['obs']['state'] - st_before).abs()
        non_steady_diff = float(diff_all[non_steady].max().item()) if non_steady.any() else 0.0
        upper_diff = float(diff_all[:, :, 79:96].max().item())
        hidden_diff = float(diff_all[:, :6, :].max().item())
        vis_leg_diff = float(diff_all[steady, -4:-2, 67:79].max().item()) if steady.any() else 0.0

        model_out_diff = 0.0
        if steady.any():
            s_idx = torch.nonzero(steady, as_tuple=False).squeeze(-1)[:4]
            o1 = {k: v[s_idx] for k, v in batch_chk['obs'].items()}
            o2 = {k: v[s_idx] for k, v in st_aug_batch['obs'].items()}
            o1['command_valid'] = torch.ones_like(o1['base_velocity_valid'])
            o2['command_valid'] = torch.ones_like(o2['base_velocity_valid'])
            za = torch.zeros((len(s_idx), HORIZON, ACTION_DIM), device=device)
            zs = torch.zeros((len(s_idx), HORIZON, CONTINUOUS_DIM), device=device)
            t0 = torch.full((len(s_idx), HORIZON), 99, dtype=torch.long, device=device)
            with torch.no_grad():
                a1, _, _ = model(o1, za, zs, t0, t0)
                a2, _, _ = model(o2, za, zs, t0, t0)
            model_out_diff = float((a1 - a2).abs().max().item())

        # 2. Verify paired flat two-step zero-noise R5 fidelity loss:
        #    (a) exact init parity (loss ~ 0), (b) non-zero grad flow when student diverges slightly (r5_ref stays grad-free)
        model.train()
        model.zero_grad(set_to_none=True)
        fid_loss_init, n_flat = compute_flat_paired_fidelity_loss(
            r5_sampler, st_sampler, batch_chk, norm_c_mean, norm_c_std, max_flat=args.max_flat_fid
        )
        with torch.no_grad():
            model.action_out.bias.add_(0.05)
        model.zero_grad(set_to_none=True)
        fid_loss, _ = compute_flat_paired_fidelity_loss(
            r5_sampler, st_sampler, batch_chk, norm_c_mean, norm_c_std, max_flat=args.max_flat_fid
        )
        fid_loss.backward()
        st_grad_norm = float(torch.sqrt(sum(p.grad.detach().float().pow(2).sum() for p in model.parameters() if p.grad is not None)).item())
        r5_has_grad = any(p.grad is not None for p in r5_ref.parameters())
        with torch.no_grad():
            model.action_out.bias.sub_(0.05)
        model.zero_grad(set_to_none=True)

        # 3. Verify standalone atomic save_r6b_ckpt + true seed roundtrip + init dual-mode standing_probe
        tmp_ckpt = args.output / '_dry_run_ckpt_test.pt'
        save_r6b_ckpt(tmp_ckpt, ema_model, diffusion, 0, args.seed, {'dry_run': True, 'seed': 999999})
        meta = torch.load(tmp_ckpt, map_location='cpu', weights_only=False)
        assert int(meta['seed']) == int(args.seed), f"Seed mismatch: {meta['seed']} != {args.seed}"
        assert int(meta['step']) == 0 and 'ema' in meta and 'model' in meta
        del meta
        p_off = run_standing_probe(tmp_ckpt, args.probe_h5, device='cuda:0', cfg_scale=1.0, cfg_mode='off')
        p_cfg = run_standing_probe(tmp_ckpt, args.probe_h5, device='cuda:0', cfg_scale=1.25, cfg_mode='cfg_step2')
        tmp_ckpt.unlink()
        assert not tmp_ckpt.exists()

        # 4. Assertions
        assert non_steady.any() and non_steady_diff == 0.0, f'Non-steady check failed: count={int(non_steady.sum())}, diff={non_steady_diff}'
        assert upper_diff == 0.0, f'Upper body dims mutated: {upper_diff}'
        assert hidden_diff == 0.0, f'Hidden history ticks mutated: {hidden_diff}'
        assert steady.any() and vis_leg_diff > 1e-4 and model_out_diff > 1e-4, (steady.sum().item(), vis_leg_diff, model_out_diff)
        assert n_flat > 0 and torch.isfinite(fid_loss) and st_grad_norm > 0.0 and not r5_has_grad, (n_flat, fid_loss.item(), st_grad_norm, r5_has_grad)

        report = dict(
            passed=True,
            aug_stats=aug_stats,
            non_steady_count=int(non_steady.sum().item()),
            non_steady_max_diff=non_steady_diff,
            upper_body_max_diff=upper_diff,
            hidden_ticks_0to5_max_diff=hidden_diff,
            visible_ticks_6to7_leg_max_diff=round(vis_leg_diff, 6),
            steady_model_out_max_diff=round(model_out_diff, 6),
            flat_fidelity_n=int(n_flat),
            flat_fidelity_loss_at_init=round(float(fid_loss_init.item()), 8),
            flat_fidelity_loss_perturbed=round(float(fid_loss.item()), 8),
            student_grad_norm=round(st_grad_norm, 6),
            r5_ref_has_grad=bool(r5_has_grad),
            save_r6b_ckpt_verified_seed=int(args.seed),
            save_r6b_ckpt_tmp_deleted=True,
            init_r5_probe_off=p_off,
            init_r5_probe_cfg125=p_cfg,
        )
        (args.output / 'dry_run_verify.json').write_text(json.dumps(report, indent=2) + '\n')
        print('R6B_DRY_RUN_OK', json.dumps(report), flush=True)
        return

    optimizer = torch.optim.AdamW(model.parameters(), lr=args.peak_lr, weight_decay=1e-4)
    curve_path = args.output / 'loss_curve.csv'
    t0 = time.time()
    with curve_path.open('w') as cf:
        cf.write('step,lr,total,diffusion,adjacent,foothold,fidelity,elapsed_s\n')
        for step in range(1, args.steps + 1):
            factor = lr_factor(step, args.warmup, args.steps, min_factor=0.10)
            lr_cur = args.peak_lr * factor
            for g in optimizer.param_groups:
                g['lr'] = lr_cur
            optimizer.zero_grad(set_to_none=True)
            totals = Counter()
            for _ in range(args.grad_accum):
                raw, indices, following = next(it)
                batch = build_pointmaps_on_gpu(move(raw, device), augment=True)
                apply_r6b_augmentations(batch, norm_s_mean, norm_s_std, norm_c_mean, norm_c_std, blend_prob=args.blend_prob, noise_prob=args.noise_prob, noise_sigma_rad=args.noise_sigma)
                valid = torch.rand(len(batch['action']), device=device) >= args.p_uncond
                batch['obs']['command_valid'] = valid[:, None].expand_as(batch['obs']['base_velocity_valid'])
                if following is not None and indices is not None:
                    following = build_pointmaps_on_gpu(move(following, device), augment=True)
                    apply_r6b_augmentations(following, norm_s_mean, norm_s_std, norm_c_mean, norm_c_std, blend_prob=args.blend_prob, noise_prob=args.noise_prob, noise_sigma_rad=args.noise_sigma)
                    indices = indices.to(device)
                    following['obs']['command_valid'] = valid[indices, None].expand_as(following['obs']['base_velocity_valid'])

                adapter = LossAdapter(model)
                noise = training_noise(batch, diffusion)
                with torch.amp.autocast('cuda', dtype=torch.bfloat16):
                    base, _ = losses(adapter, diffusion, batch, noise)
                    with torch.amp.autocast('cuda', enabled=False):
                        foot = criterion(adapter.predicted_state.float(), batch['future_state'], batch['height_scan'])
                    geom = sum(FOOT_WEIGHTS[k] * v for k, v in foot.items())
                    alpha = 0.25 + 0.75 * diffusion.alpha_bar[noise[1]].mean()
                    if following is not None and indices is not None and len(indices) > 0:
                        adj, _ = adjacent_loss_fn(adapter, diffusion, batch, indices, following)
                    else:
                        adj = base.new_zeros(())
                    fid, _ = compute_flat_paired_fidelity_loss(
                        r5_sampler, st_sampler, batch, norm_c_mean, norm_c_std, max_flat=args.max_flat_fid
                    )
                    total = base + args.adj_weight * adj + alpha * geom + args.fidelity_weight * fid
                if not torch.isfinite(total):
                    raise RuntimeError(f'Nonfinite loss at step {step}: {total.item()}')
                (total / args.grad_accum).backward()
                totals['total'] += total.item() / args.grad_accum
                totals['diffusion'] += base.item() / args.grad_accum
                totals['adjacent'] += adj.item() / args.grad_accum
                totals['foothold'] += geom.item() / args.grad_accum
                totals['fidelity'] += fid.item() / args.grad_accum

            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            with torch.no_grad():
                d = min(args.ema_rate, (1.0 + step) / (10.0 + step))
                for pe, p in zip(ema_model.parameters(), model.parameters()):
                    pe.mul_(d).add_(p, alpha=1.0 - d)
                for be, b in zip(ema_model.buffers(), model.buffers()):
                    be.copy_(b)

            if step % args.log_interval == 0 or step == 1 or step == args.steps:
                el = time.time() - t0
                cf.write(f"{step},{lr_cur:.3e},{totals['total']:.5f},{totals['diffusion']:.5f},{totals['adjacent']:.5f},{totals['foothold']:.5f},{totals['fidelity']:.5f},{el:.1f}\n")
                cf.flush()
                print(f"[R6C] step={step}/{args.steps} lr={lr_cur:.2e} tot={totals['total']:.4f} diff={totals['diffusion']:.4f} adj={totals['adjacent']:.4f} foot={totals['foothold']:.4f} fid={totals['fidelity']:.5f} el={el:.0f}s", flush=True)

            if step % args.probe_interval == 0 or step == args.steps:
                is_final = (step == args.steps)
                ckpt_p = args.output / ('student_final.pt' if is_final else 'ema_latest.pt')
                save_r6b_ckpt(ckpt_p, ema_model, diffusion, step, args.seed, {'args': {k: str(v) for k, v in vars(args).items()}})
                p_off = run_standing_probe(ckpt_p, args.probe_h5, device='cuda:0', cfg_scale=1.0, cfg_mode='off')
                p_cfg = run_standing_probe(ckpt_p, args.probe_h5, device='cuda:0', cfg_scale=1.25, cfg_mode='cfg_step2')
                both_ok = bool(p_off.get('passed', False)) and bool(p_cfg.get('passed', False))
                best_p = args.output / 'best_passing.pt'
                if both_ok:
                    tmp_b = best_p.with_suffix('.pending')
                    shutil.copy2(ckpt_p, tmp_b)
                    tmp_b.replace(best_p)
                if is_final:
                    lat_p = args.output / 'ema_latest.pt'
                    if lat_p.exists():
                        lat_p.unlink()
                pr = dict(step=step, seed=int(args.seed), ckpt=str(best_p if both_ok else ckpt_p), saved_ckpt=str(ckpt_p), both_passed=both_ok, off=p_off, cfg_step2_125=p_cfg)
                with (args.output / 'dual_probes.jsonl').open('a') as pf:
                    pf.write(json.dumps(pr) + '\n')
                print('R6C_DUAL_PROBE', json.dumps(pr), flush=True)
                if not both_ok:
                    (args.output / 'early_stop_probe_failed.json').write_text(json.dumps(pr, indent=2) + '\n')
                    print('R6C_EARLY_STOP_PROBE_FAILED', json.dumps(pr), flush=True)
                    return

    print('TRAIN_R6C_OK', str(args.output / 'student_final.pt'), flush=True)


if __name__ == '__main__':
    main()
