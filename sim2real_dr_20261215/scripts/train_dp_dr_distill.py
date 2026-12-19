"""Stage 3: 2-Step DirectPolicy Distillation Fine-Tuning with Wide-DR Stairs + 5-Terrain Replay.

Initializes student from `dp_final_r5_distill/student_final.pt`, mixes new wide-DR
`stairs_down`/`stairs_up` teacher + DAgger data with the existing 5-terrain replay pool
(`phase2_raw` + `dagger_r5`) to prevent forgetting, and strictly preserves the deployed
v6_io_signature / det_z0 / cfg_mode=off / scale=1.0 / move_prev_weight=0.25 /
phase_lead_steps=0.0 / lt_fixed contract.

Uses pure-PyTorch `dr_distill_data` + `dr_keyframe_utils.select_sparse_indices_max_age`
(zero `isaacgym` imports; zero top-level `torch` imports).
"""
from __future__ import annotations

import argparse
from bisect import bisect_right
from collections import defaultdict
import copy
import hashlib
import json
import math
import os
from pathlib import Path
import shutil
import sys
import tempfile
import time
from typing import Any

import numpy as np

for _p in (
    '/data/g1_stairs_work/sim2real_dr_20261215/scripts',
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

from dr_keyframe_utils import KEYFRAME_MAX_AGE_S, select_sparse_indices_max_age

# ---------------------------------------------------------------------------
# Frozen Deployment & Runtime Contract Constants
# ---------------------------------------------------------------------------
DEFAULT_TEACHER = Path('/data/g1_stairs_work/multiskill_20261206/dp_final_r5_distill/student_final.pt')
DEFAULT_BASE_INDEX = Path('/data/g1_stairs_work/multiskill_20261206/datasets/phase2_raw/dataset_index.json')
DEFAULT_EXTRA_INDEX = Path('/data/g1_stairs_work/multiskill_20261206/datasets/dagger_r5/extra_merged_r5_index.json')
DEFAULT_NORM_PATH = Path('/data/g1_stairs_work/g1_hardware_dp_20261123/normalizer.json')
DEFAULT_CAMERA_JSON = Path('/data/g1_stairs_work/g1_waist_d455_20261201/camera_waist_d455.json')
DEFAULT_PROBE_H5 = Path('/data/g1_stairs_work/g1_waist_d455_20261201/flat_clean_81301/episode_000.h5')
DEFAULT_OUTPUT = Path('/data/g1_stairs_work/sim2real_dr_20261215/dp_finetune')

EXPECTED_NORMALIZER_SHA256 = '0d17c96c730212fbfb4ca7a0459d51adb810da87a46666eca94a5a8a3faf19d8'
EXPECTED_CAMERA_SHA256 = 'fb381e39c33ad2e49c3dfbd42a040d7ea69e463d73513be78e0abe7adfcf955e'
EXPECTED_POLICY_FORMAT = 'zkydp_joint_v2_cmd'
EXPECTED_DIFFUSION = {'schedule': 'cosine_zero_snr_v2', 'num_steps': 100}
EXPECTED_MODEL_CONFIG = {
    'width': 512,
    'layers': 6,
    'heads': 8,
    'num_steps': 100,
    'attention': 'causal_cross_v1',
    'upper_reference': True,
    'command_cfg': True,
    'command_cfg_arch': 'pointmap_3d_spatial_cfg_v1',
    'pointmap_shape': [4, 4, 54, 96],
    'history_window': 4,
}
V6_INPUTS = {
    'state': [1, 10, 114],
    'velocity_valid': [1, 10],
    'command': [1, 10, 3],
    'reference': [1, 10, 15],
    'pointmap': [1, 4, 4, 54, 96],
    'depth_age': [1, 4],
    'noise_action': [1, 20, 29],
    'noise_state': [1, 20, 204],
}
V6_OUTPUTS = {'plan': [1, 4, 29]}
V6_IO_SIGNATURE = {'inputs': V6_INPUTS, 'outputs': V6_OUTPUTS}
RUNTIME_CONTRACT = {
    'det_z0': True,
    'cfg_mode': 'off',
    'scale': 1.0,
    'move_prev_weight': 0.25,
    'phase_lead_steps': 0.0,
    'last_target': 'desired',
    'lt_fixed': True,
    'keyframe_max_age_s': list(KEYFRAME_MAX_AGE_S),
    'normalizer_sha256': EXPECTED_NORMALIZER_SHA256,
    'camera_sha256': EXPECTED_CAMERA_SHA256,
    'v6_io_signature': V6_IO_SIGNATURE,
}

DEFAULT_SKILL_WEIGHTS = {
    'stairs_up': 0.25,
    'stairs_down': 0.25,
    'flat': 0.12,
    'stepping_stones_columns': 0.12,
    'low_platforms': 0.12,
    'gap': 0.07,
    'slopes': 0.07,
}


def sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def parse_skill_weights(spec: str) -> dict[str, float]:
    if not spec.strip():
        return dict(DEFAULT_SKILL_WEIGHTS)
    if spec.strip().startswith('{'):
        raw = json.loads(spec)
        return {str(k): float(v) for k, v in raw.items()}
    out: dict[str, float] = {}
    for tok in spec.split(','):
        tok = tok.strip()
        if not tok:
            continue
        k, v = tok.split('=', 1)
        out[k.strip()] = float(v.strip())
    return out


def verify_contract_cpu(
    teacher_ckpt: Path,
    norm_path: Path = DEFAULT_NORM_PATH,
    camera_json: Path = DEFAULT_CAMERA_JSON,
) -> dict[str, Any]:
    """Verify frozen deployment contract, hashes, architecture, and CPU 2-step I/O parity."""
    import torch
    from pointmap_cmdcfg import TwoPassPointMapCmdCFG, load_pointmap_cmdcfg_policy
    from policy import ACTION_DIM, CONTINUOUS_DIM, HORIZON, POLICY_FORMAT

    assert 'isaacgym' not in sys.modules, 'isaacgym must NOT be imported during --check-contract'
    assert not torch.cuda.is_initialized(), 'CUDA must NOT be initialized during --check-contract'

    if not norm_path.is_file():
        raise FileNotFoundError(f'Normalizer not found: {norm_path}')
    if not camera_json.is_file():
        raise FileNotFoundError(f'Camera JSON not found: {camera_json}')
    if not teacher_ckpt.is_file():
        raise FileNotFoundError(f'Checkpoint not found: {teacher_ckpt}')

    norm_sha = sha256_file(norm_path)
    cam_sha = sha256_file(camera_json)
    ckpt_sha = sha256_file(teacher_ckpt)
    if norm_sha != EXPECTED_NORMALIZER_SHA256:
        raise ValueError(f'normalizer_sha256 mismatch: {norm_sha} != {EXPECTED_NORMALIZER_SHA256}')
    if cam_sha != EXPECTED_CAMERA_SHA256:
        raise ValueError(f'camera_sha256 mismatch: {cam_sha} != {EXPECTED_CAMERA_SHA256}')

    ckpt = torch.load(teacher_ckpt, map_location='cpu', weights_only=True)
    if ckpt.get('format') != EXPECTED_POLICY_FORMAT or POLICY_FORMAT != EXPECTED_POLICY_FORMAT:
        raise ValueError(f"Unexpected policy format: {ckpt.get('format')} vs {EXPECTED_POLICY_FORMAT}")
    if ckpt.get('normalizer_sha256') != EXPECTED_NORMALIZER_SHA256:
        raise ValueError(f"Checkpoint normalizer_sha256 mismatch: {ckpt.get('normalizer_sha256')}")
    if ckpt.get('diffusion') != EXPECTED_DIFFUSION:
        raise ValueError(f"Unexpected diffusion config: {ckpt.get('diffusion')} != {EXPECTED_DIFFUSION}")
    if ckpt.get('model_config') != EXPECTED_MODEL_CONFIG:
        raise ValueError(f"Unexpected model_config: {ckpt.get('model_config')} != {EXPECTED_MODEL_CONFIG}")

    if ACTION_DIM != 29 or CONTINUOUS_DIM != 204 or HORIZON != 20:
        raise ValueError(f'Unexpected policy dims: ACTION_DIM={ACTION_DIM}, CONTINUOUS_DIM={CONTINUOUS_DIM}, HORIZON={HORIZON}')

    model, diff, _ = load_pointmap_cmdcfg_policy(teacher_ckpt, norm_path, device='cpu')
    model.eval()
    sampler_off = TwoPassPointMapCmdCFG(model, diff, 'off', 1.0).eval()
    sampler_cfg1 = TwoPassPointMapCmdCFG(model, diff, 'cfg_step2', 1.0).eval()

    rng = np.random.default_rng(20261215)
    feed = {
        'state': torch.from_numpy(rng.standard_normal(V6_INPUTS['state'], dtype=np.float32) * 0.25),
        'velocity_valid': torch.zeros(V6_INPUTS['velocity_valid'], dtype=torch.float32),
        'command': torch.from_numpy(rng.standard_normal(V6_INPUTS['command'], dtype=np.float32) * 0.25),
        'reference': torch.from_numpy(rng.standard_normal(V6_INPUTS['reference'], dtype=np.float32) * 0.1),
        'pointmap': torch.from_numpy(rng.standard_normal(V6_INPUTS['pointmap'], dtype=np.float32) * 0.2),
        'depth_age': torch.zeros(V6_INPUTS['depth_age'], dtype=torch.float32),
        'noise_action': torch.zeros(V6_INPUTS['noise_action'], dtype=torch.float32),
        'noise_state': torch.zeros(V6_INPUTS['noise_state'], dtype=torch.float32),
    }

    with torch.inference_mode():
        plan_off = sampler_off(
            feed['state'],
            feed['velocity_valid'],
            feed['command'],
            feed['reference'],
            feed['pointmap'],
            feed['depth_age'],
            feed['noise_action'],
            feed['noise_state'],
        )
        plan_cfg1 = sampler_cfg1(
            feed['state'],
            feed['velocity_valid'],
            feed['command'],
            feed['reference'],
            feed['pointmap'],
            feed['depth_age'],
            feed['noise_action'],
            feed['noise_state'],
        )
        if list(plan_off.shape) != [1, 4, 29]:
            raise ValueError(f'Unexpected plan shape: {list(plan_off.shape)} != [1, 4, 29]')
        if not torch.isfinite(plan_off).all():
            raise ValueError('Non-finite values in CPU forward plan output')
        scale_one_parity = float((plan_off - plan_cfg1).abs().max().item())
        if scale_one_parity > 1e-5:
            raise ValueError(f'scale=1.0 parity violation: {scale_one_parity} > 1e-5')

        obs_base = {
            'state': feed['state'],
            'base_velocity_valid': feed['velocity_valid'].bool(),
            'command': feed['command'],
            'upper_reference': feed['reference'],
            'pointmap': feed['pointmap'],
            'depth_age': feed['depth_age'],
            'command_valid': torch.zeros((1, 10), dtype=torch.bool),
        }
        obs_mod = dict(obs_base, command=feed['command'] + 2.0)
        t_hi = torch.full((1, 20), 99, dtype=torch.long)
        p0 = model(obs_base, feed['noise_action'], feed['noise_state'], t_hi, t_hi)
        p1 = model(obs_mod, feed['noise_action'], feed['noise_state'], t_hi, t_hi)
        null_indep = max(float((x - y).abs().max().item()) for x, y in zip(p0, p1))
        if null_indep != 0.0:
            raise ValueError(f'Null-command independence violation: {null_indep} != 0.0')

    import pointmap_student_runtime as rt
    move_prev_weight = round(1.0 - float(rt.W_MOVE), 6)
    if abs(move_prev_weight - 0.25) > 1e-9:
        raise ValueError(f'Expected move_prev_weight=0.25 (1 - W_MOVE), got {move_prev_weight}')

    assert 'isaacgym' not in sys.modules, 'isaacgym leaked during --check-contract'
    assert not torch.cuda.is_initialized(), 'CUDA initialized during --check-contract'

    return {
        'passed': True,
        'cpu_only': True,
        'isaacgym_imported': 'isaacgym' in sys.modules,
        'cuda_initialized': torch.cuda.is_initialized(),
        'checkpoint_path': str(teacher_ckpt),
        'checkpoint_sha256': ckpt_sha,
        'checkpoint_step': int(ckpt.get('step', -1)),
        'format': ckpt.get('format'),
        'normalizer_sha256': norm_sha,
        'camera_sha256': cam_sha,
        'diffusion': ckpt.get('diffusion'),
        'model_config': ckpt.get('model_config'),
        'v6_io_signature': V6_IO_SIGNATURE,
        'runtime_contract': {
            **RUNTIME_CONTRACT,
            'move_prev_weight': move_prev_weight,
        },
        'cpu_forward_shape': list(plan_off.shape),
        'scale_one_parity': scale_one_parity,
        'null_independence': null_indep,
    }


def _pick_from_pool(rng: np.random.Generator, pool: np.ndarray, pair_pool: np.ndarray, want_pair: bool, pairable: np.ndarray):
    if want_pair and len(pair_pool) > 0:
        return int(pair_pool[rng.integers(len(pair_pool))]), True
    idx = int(pool[rng.integers(len(pool))])
    return idx, bool(want_pair and pairable[idx])


def load_merged_indices(
    base_index: Path | None,
    extra_index: Path | None,
    dr_indices: list[Path],
    dr_dirs: list[Path],
) -> tuple[dict[str, dict], set[str]]:
    """Load replay indices and tag new wide-DR episode keys cleanly."""
    merged: dict[str, dict] = {}
    if base_index and base_index.is_file():
        for k, row in json.loads(base_index.read_text()).items():
            row_copy = dict(row)
            row_copy['_from_dr_index'] = False
            merged[k] = row_copy
    if extra_index and extra_index.is_file():
        for k, row in json.loads(extra_index.read_text()).items():
            row_copy = dict(row)
            row_copy['_from_dr_index'] = False
            merged[k] = row_copy

    dr_keys: set[str] = set()
    for p in dr_indices:
        if not p.is_file():
            raise FileNotFoundError(f'DR dataset index not found: {p}')
        part = json.loads(p.read_text())
        for k, row in part.items():
            row_copy = dict(row)
            row_copy['_from_dr_index'] = True
            merged[k] = row_copy
            dr_keys.add(k)

    for d in dr_dirs:
        idx_p = d / 'dataset_index.json'
        if idx_p.is_file():
            part = json.loads(idx_p.read_text())
            for k, row in part.items():
                row_copy = dict(row)
                row_copy['_from_dr_index'] = True
                merged[k] = row_copy
                dr_keys.add(k)
        else:
            raise FileNotFoundError(f'Expected dataset_index.json inside DR dataset dir: {d}')

    return merged, dr_keys


def make_dr_hybrid_dataset(index: dict, split: str, norm: dict, *, alpha_dr_teacher: float = 1.0, alpha_dr_dagger: float = 1.0, alpha_replay: float = 0.0):
    import torch
    from dr_distill_data import BoundedMultiSkillPointMapDataset, is_dr_episode_row

    class DRHybridDataset(BoundedMultiSkillPointMapDataset):
        def __init__(self, idx_d: dict, sp: str, nrm: dict):
            super().__init__(idx_d, sp, nrm)
            empty = np.empty(0, dtype=np.int64)
            self.dr_pools: dict[str, np.ndarray] = {}
            self.dr_teacher_pools: dict[str, np.ndarray] = {}
            self.dr_dagger_pools: dict[str, np.ndarray] = {}
            self.replay_pools: dict[str, np.ndarray] = {}
            dr_all = defaultdict(list)
            dr_teach = defaultdict(list)
            dr_dag = defaultdict(list)
            self.window_is_dr = np.zeros(self.total, dtype=bool)
            self.window_is_dr_dagger = np.zeros(self.total, dtype=bool)
            self.window_gt_alpha = np.zeros(self.total, dtype=np.float32)
            start = 0
            for row, skill, end in zip(self.episodes, self.skills, self.ends):
                ids = np.arange(start, end, dtype=np.int64)
                src = str(row.get('source', '')).strip()
                is_dr = is_dr_episode_row(row)
                is_dag = is_dr and ((src == 'dr_dagger') or ('dagger' in src))
                if is_dr:
                    dr_all[skill].append(ids)
                    self.window_is_dr[start:end] = True
                    if is_dag:
                        dr_dag[skill].append(ids)
                        self.window_is_dr_dagger[start:end] = True
                        self.window_gt_alpha[start:end] = float(alpha_dr_dagger)
                    else:
                        dr_teach[skill].append(ids)
                        self.window_gt_alpha[start:end] = float(alpha_dr_teacher)
                else:
                    self.window_gt_alpha[start:end] = float(alpha_replay)
                start = end
            self.dr_pools = {k: np.concatenate(v) for k, v in dr_all.items()}
            self.dr_teacher_pools = {k: np.concatenate(v) for k, v in dr_teach.items()}
            self.dr_dagger_pools = {k: np.concatenate(v) for k, v in dr_dag.items()}

            # Enforce mutually exclusive pools between DR and all replay sub-pools.
            all_dr_ids = np.flatnonzero(self.window_is_dr)
            for pool_dict in (
                self.base_pools,
                self.dagger_pools,
                self.dagger_handoff_pools,
                self.dagger_r4_pools,
                self.dagger_r4_handoff_pools,
                self.dagger_r5_pools,
                self.dagger_r5_handoff_pools,
            ):
                for s_k in list(pool_dict.keys()):
                    pool_dict[s_k] = np.setdiff1d(pool_dict[s_k], all_dr_ids, assume_unique=False)
            self.flat_transition_pool = np.setdiff1d(self.flat_transition_pool, all_dr_ids, assume_unique=False)
            self.flat_step_onset_pool = np.setdiff1d(self.flat_step_onset_pool, all_dr_ids, assume_unique=False)
            for s_k, all_ids in self.skill_pools.items():
                self.replay_pools[s_k] = np.setdiff1d(all_ids, self.dr_pools.get(s_k, empty), assume_unique=False)

            for s_k in set(self.skill_pools) | set(self.dr_pools):
                dr_ids = self.dr_pools.get(s_k, empty)
                assert np.intersect1d(dr_ids, self.replay_pools.get(s_k, empty)).size == 0, s_k
                assert np.intersect1d(dr_ids, self.base_pools.get(s_k, empty)).size == 0, s_k
                assert np.intersect1d(dr_ids, self.dagger_pools.get(s_k, empty)).size == 0, s_k
            assert np.intersect1d(all_dr_ids, self.flat_transition_pool).size == 0
            assert np.intersect1d(all_dr_ids, self.flat_step_onset_pool).size == 0
            self.last_sampler_stats: dict[str, Any] = {}

        def _load_single(self, index_i: int) -> dict:
            out = super()._load_single(index_i)
            eid = bisect_right(self.ends, index_i)
            row = self.episodes[eid]
            src = str(row.get('source', '')).strip()
            is_dr = is_dr_episode_row(row)
            is_dag = is_dr and ((src == 'dr_dagger') or ('dagger' in src))
            if is_dag:
                alpha = float(alpha_dr_dagger)
            elif is_dr:
                alpha = float(alpha_dr_teacher)
            else:
                alpha = float(alpha_replay)
            out['gt_alpha'] = torch.tensor(alpha, dtype=torch.float32)
            out['is_dr'] = torch.tensor(1.0 if is_dr else 0.0, dtype=torch.float32)
            return out

    return DRHybridDataset(index, split, norm)


def run_self_test_step(teacher_ckpt: Path = DEFAULT_TEACHER, norm_path: Path = DEFAULT_NORM_PATH) -> dict[str, Any]:
    """CPU-only verification of KEYFRAME_MAX_AGE_S dataset selection + 1-step forward/backward update."""
    import h5py
    import torch
    import torch.nn.functional as F
    from torch.utils.data import DataLoader
    from dr_distill_data import build_pointmaps_on_gpu, collate_pairs
    from pointmap_cmdcfg import TwoPassPointMapCmdCFG, load_pointmap_cmdcfg_policy
    from policy import ACTION_DIM, CONTINUOUS_DIM, HORIZON

    assert 'isaacgym' not in sys.modules, 'isaacgym must NOT be imported during --self-test-step'
    assert not torch.cuda.is_initialized(), 'CUDA must NOT be initialized during --self-test-step'

    # 1. Verify walk 2s (0.5 m/s) + pause 3s at 40 ms depth ticks gives [1.48, 1.0, 0.48, 0.0]
    times = np.arange(0.0, 5.001, 0.04)
    dist = np.minimum(0.5 * times, 1.0)
    idx_sel = select_sparse_indices_max_age(dist, times, len(times) - 1, KEYFRAME_MAX_AGE_S)
    ages_pause = [round(float(times[-1] - times[i]), 4) for i in idx_sel]
    assert ages_pause == [1.48, 1.0, 0.48, 0.0], f'Unexpected pause ages: {ages_pause}'

    tmp = Path(tempfile.mkdtemp(prefix='dp_dr_selftest_'))
    try:
        # 2. Build a synthetic HDF5 with walk+pause and run DRHybridDataset + DataLoader + 1 CPU train step
        n_frames = 251  # 5.02 s @ 50 Hz
        t_ctrl = np.arange(n_frames, dtype=np.float64) * 0.02
        d_times = np.arange(0.0, 5.001, 0.04, dtype=np.float64)
        d_avail = d_times + 0.02
        n_depth = len(d_times)
        root_pos = np.zeros((n_frames, 3), dtype=np.float32)
        root_pos[:, 0] = np.minimum(0.5 * t_ctrl, 1.0)
        root_pos[:, 2] = 0.75
        root_rot = np.zeros((n_frames, 4), dtype=np.float32)
        root_rot[:, 3] = 1.0
        foot_rot = np.zeros((n_frames, 2, 6), dtype=np.float32)
        foot_rot[:, :, 0] = 1.0
        foot_rot[:, :, 4] = 1.0
        K = np.array([[50.0, 0.0, 47.5], [0.0, 50.0, 26.5], [0.0, 0.0, 1.0]], dtype=np.float32)

        h5_p = tmp / 'episode_000.h5'
        with h5py.File(h5_p, 'w') as f:
            f.attrs['lt_fixed'] = True
            f.create_dataset('time', data=t_ctrl.astype(np.float32))
            f.create_dataset('state', data=np.zeros((n_frames, 114), dtype=np.float32))
            f.create_dataset('command', data=np.full((n_frames, 5), 0.5, dtype=np.float32))
            f.create_dataset('action', data=np.zeros((n_frames, 29), dtype=np.float32))
            f.create_dataset('ref_upper_dof', data=np.zeros((n_frames, 14), dtype=np.float32))
            f.create_dataset('root_pos', data=root_pos)
            f.create_dataset('root_rot', data=root_rot)
            f.create_dataset('root_ang_vel', data=np.zeros((n_frames, 3), dtype=np.float32))
            f.create_dataset('body_pos', data=np.zeros((n_frames, 30, 3), dtype=np.float32))
            f.create_dataset('body_lin_vel', data=np.zeros((n_frames, 30, 3), dtype=np.float32))
            f.create_dataset('joint_pos', data=np.zeros((n_frames, 29), dtype=np.float32))
            f.create_dataset('foot_sole_pos', data=np.zeros((n_frames, 2, 3), dtype=np.float32))
            f.create_dataset('foot_sole_rot', data=foot_rot)
            f.create_dataset('foot_contact', data=np.ones((n_frames, 4), dtype=np.uint8))
            f.create_dataset('height_scan', data=np.zeros((n_frames, 16, 10), dtype=np.float32))
            f.create_dataset('depth', data=np.full((n_depth, 54, 96), 1200, dtype=np.uint16))
            f.create_dataset('depth_valid', data=np.ones((n_depth, 54, 96), dtype=np.uint8))
            f.create_dataset('depth_intrinsics', data=np.broadcast_to(K, (n_depth, 3, 3)).copy())
            f.create_dataset('depth_time', data=d_times)
            f.create_dataset('depth_available_time', data=d_avail)
            win = np.zeros(n_frames, dtype=np.uint8)
            win[220:230] = 1
            f.create_dataset('train_window_valid', data=win)

        norm = json.loads(norm_path.read_text())
        idx_dict = {
            'dr_mock_000': {
                'episode_id': 'dr_mock_000',
                'h5_path': str(h5_p),
                'terrain': 'stairs_down',
                'split': 'train',
                'source': 'dr_teacher',
                '_from_dr_index': True,
            }
        }
        ds = make_dr_hybrid_dataset(idx_dict, 'train', norm)
        assert len(ds) == 10
        loader = DataLoader(ds, batch_sampler=[[(len(ds) - 1, False), (len(ds) - 2, False)]], collate_fn=collate_pairs, num_workers=0)
        batch, _, _ = next(iter(loader))
        batch = build_pointmaps_on_gpu(batch, augment=False)
        max_age_in_batch = float(batch['obs']['depth_age'].max().item())
        assert max_age_in_batch <= KEYFRAME_MAX_AGE_S[0] + 1e-5, max_age_in_batch

        # 3. 1-step forward + backward + optimizer step on CPU
        student_model, diffusion, _ = load_pointmap_cmdcfg_policy(teacher_ckpt, norm_path, device='cpu')
        student_model.train().requires_grad_(True)
        sampler = TwoPassPointMapCmdCFG(student_model, diffusion, 'off', 1.0).train()
        opt = torch.optim.AdamW(student_model.parameters(), lr=1e-5)

        b = batch['action'].shape[0]
        obs = dict(batch['obs'], command_valid=torch.ones((b, 10), dtype=torch.bool))
        za = torch.zeros((b, HORIZON, ACTION_DIM), dtype=torch.float32)
        zs = torch.zeros((b, HORIZON, CONTINUOUS_DIM), dtype=torch.float32)
        gt_a = batch['action'].float()
        gt_s = batch['future_state'][:, :, :CONTINUOUS_DIM].float()

        before_w = next(student_model.parameters()).detach().clone()
        opt.zero_grad(set_to_none=True)
        pred_a, pred_s = sampler.denoise(obs, za, zs)
        loss = 3.0 * F.mse_loss(pred_a[:, :4], gt_a[:, :4]) + 0.5 * F.mse_loss(pred_a[:, 4:], gt_a[:, 4:]) + 0.25 * F.mse_loss(pred_s, gt_s)
        assert torch.isfinite(loss), f'Nonfinite CPU self-test loss: {loss}'
        loss.backward()
        opt.step()
        after_w = next(student_model.parameters()).detach()
        param_delta = float((after_w - before_w).abs().max().item())
        assert param_delta > 0.0, 'Optimizer step did not update parameters'

        out = {
            'self_test_step': 'PASS',
            'isaacgym_imported': 'isaacgym' in sys.modules,
            'cuda_initialized': torch.cuda.is_initialized(),
            'walk_pause_keyframe_ages_s': ages_pause,
            'batch_depth_age_sample': [round(float(x), 4) for x in batch['obs']['depth_age'][0].tolist()],
            'pointmap_shape': list(batch['obs']['pointmap'].shape),
            'cpu_step_loss': round(float(loss.item()), 6),
            'param_delta_max': param_delta,
        }
        print(json.dumps(out, indent=2))
        return out
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


def ddp_allreduce_grads(module, world_size: int) -> None:
    if world_size <= 1:
        return
    import torch.distributed as dist

    for p in module.parameters():
        if p.grad is not None:
            dist.all_reduce(p.grad, op=dist.ReduceOp.SUM)
            p.grad.div_(world_size)


def ddp_mean(val: float, device, world_size: int) -> float:
    if world_size <= 1:
        return float(val)
    import torch
    import torch.distributed as dist

    t = torch.tensor([float(val)], device=device, dtype=torch.float64)
    dist.all_reduce(t, op=dist.ReduceOp.SUM)
    return float((t / world_size).item())


def ddp_sum(val: float, device, world_size: int) -> float:
    if world_size <= 1:
        return float(val)
    import torch
    import torch.distributed as dist

    t = torch.tensor([float(val)], device=device, dtype=torch.float64)
    dist.all_reduce(t, op=dist.ReduceOp.SUM)
    return float(t.item())


def compute_batch_supervision_stats(is_dr, gt_alpha_pre_mask, alpha_post_mask) -> dict[str, Any]:
    """Compute actual consumed & post-mask supervised GT counts/weights for one training batch."""
    n_total = int(is_dr.numel())
    n_dr = int(is_dr.bool().sum().item())
    n_replay = n_total - n_dr
    pre_cnt = int((gt_alpha_pre_mask > 0.0).sum().item())
    post_cnt = int((alpha_post_mask > 0.0).sum().item())
    post_wsum = float(alpha_post_mask.sum().item())
    return {
        'consumed_total': n_total,
        'consumed_dr': n_dr,
        'consumed_replay': n_replay,
        'pre_mask_gt_count': pre_cnt,
        'post_mask_gt_count': post_cnt,
        'post_mask_gt_weight_sum': post_wsum,
    }


def build_arg_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--teacher', type=Path, default=DEFAULT_TEACHER, help='Anchor / initialization student checkpoint')
    ap.add_argument('--init-student', type=Path, default=None, help='Optional separate student initialization checkpoint (defaults to --teacher)')
    ap.add_argument('--base-index', type=Path, default=DEFAULT_BASE_INDEX, help='Base 5-terrain dataset_index.json')
    ap.add_argument('--extra-index', type=Path, default=DEFAULT_EXTRA_INDEX, help='R5 DAgger replay extra_merged_r5_index.json')
    ap.add_argument('--dr-index', type=Path, action='append', default=[], help='New wide-DR stairs dataset_index.json (repeatable)')
    ap.add_argument('--dr-dir', type=Path, action='append', default=[], help='Directory containing wide-DR dataset_index.json (repeatable)')
    ap.add_argument('--probe-h5', type=Path, default=DEFAULT_PROBE_H5, help='Flat H5 episode for standing_probe')
    ap.add_argument('--output', type=Path, default=DEFAULT_OUTPUT, help='Output checkpoint & log directory')
    ap.add_argument('--steps', type=int, default=2400)
    ap.add_argument('--batch-per-gpu', type=int, default=48)
    ap.add_argument('--lr', type=float, default=2.0e-5)
    ap.add_argument('--min-lr', type=float, default=1.5e-6)
    ap.add_argument('--warmup', type=int, default=150)
    ap.add_argument('--ema-rate', type=float, default=0.99)
    ap.add_argument('--save-interval', type=int, default=400)
    ap.add_argument('--log-interval', type=int, default=50)
    ap.add_argument('--num-workers', type=int, default=2)
    ap.add_argument('--seed', type=int, default=20261215)
    ap.add_argument('--skill-weights', default='', help='Optional skill weights e.g. stairs_up=0.25,stairs_down=0.25,...')
    ap.add_argument('--dr-pool-prob', type=float, default=0.85, help='Probability of drawing from new wide-DR pool on stairs_up/stairs_down')
    ap.add_argument('--dr-dagger-prob', type=float, default=0.50, help='Probability of drawing DR DAgger vs DR teacher within DR pool')
    ap.add_argument('--alpha-dr-teacher', type=float, default=1.0, help='GT mixing alpha for wide-DR teacher rollouts (1.0=pure GT)')
    ap.add_argument('--alpha-dr-dagger', type=float, default=1.0, help='GT mixing alpha for wide-DR DAgger rollouts')
    ap.add_argument('--alpha-replay', type=float, default=0.0, help='GT mixing alpha for replay pool (0.0=pure anchor distillation)')
    ap.add_argument('--delta-clip', type=float, default=0.0, help='Optional residual delta clip (0.0 disables clipping)')
    ap.add_argument('--det-prob', type=float, default=0.80, help='Fraction of deterministic z0=0 samples during 2-step distillation')
    ap.add_argument('--cf-prob', type=float, default=0.15, help='Counterfactual command augmentation probability on replay samples')
    ap.add_argument('--check-contract', action='store_true', help='CPU-only contract verification against dp_final_r5_distill/student_final.pt')
    ap.add_argument('--self-test-step', action='store_true', help='CPU-only mock dataset + 1-step forward/backward verification')
    return ap


def main() -> None:
    args = build_arg_parser().parse_args()
    if args.check_contract:
        report = verify_contract_cpu(args.teacher, DEFAULT_NORM_PATH, DEFAULT_CAMERA_JSON)
        print(json.dumps(report, indent=2))
        return
    if args.self_test_step:
        run_self_test_step(args.teacher, DEFAULT_NORM_PATH)
        return

    if not args.dr_index and not args.dr_dir:
        raise SystemExit('Specify at least one --dr-index or --dr-dir for Stage 3 DR fine-tuning (or use --check-contract / --self-test-step on CPU).')

    import torch
    import torch.distributed as dist
    import torch.nn.functional as F
    from torch.utils.data import DataLoader

    from dr_distill_data import build_pointmaps_on_gpu, check_disk, collate_pairs, move
    from pointmap_cmdcfg import TwoPassPointMapCmdCFG, load_pointmap_cmdcfg_policy
    from pointmap_student_runtime import NORM_PATH, run_standing_probe
    from policy import ACTION_DIM, CONTINUOUS_DIM, HORIZON, POLICY_FORMAT

    def dr_balanced_sampler(dataset, batch_size: int, num_batches: int, seed: int, rank: int, skill_weights: dict[str, float]):
        rng = np.random.default_rng(seed + rank * 1009)
        skills = sorted(dataset.skill_pools)
        probs = np.array([max(0.0, float(skill_weights.get(s, 0.0))) for s in skills], dtype=np.float64)
        if probs.sum() <= 0.0:
            raise ValueError(f'Invalid skill_weights for skills={skills}: {skill_weights}')
        probs /= probs.sum()

        flat_trans = dataset.flat_transition_pool
        flat_step = dataset.flat_step_onset_pool
        replay_pools = getattr(dataset, 'replay_pools', None)
        win_is_dr = getattr(dataset, 'window_is_dr', None)
        win_is_dr_dag = getattr(dataset, 'window_is_dr_dagger', None)
        win_alpha = getattr(dataset, 'window_gt_alpha', None)
        empty = np.empty(0, dtype=np.int64)

        stats = {
            'total_drawn': 0,
            'dr_drawn': 0,
            'dr_teacher_drawn': 0,
            'dr_dagger_drawn': 0,
            'replay_drawn': 0,
            'fallback_to_dr': 0,
            'fallback_to_replay': 0,
            'observed_dr_fraction': 0.0,
            'observed_replay_fraction': 0.0,
            'sampled_pre_mask_supervised_count': 0,
            'sampled_pre_mask_supervised_weight_sum': 0.0,
        }
        dataset.last_sampler_stats = stats

        for _ in range(num_batches):
            chosen = rng.choice(skills, size=batch_size, p=probs)
            batch = []
            for s in chosen:
                dr_all = dataset.dr_pools.get(s, empty)
                rep_all = replay_pools.get(s, empty) if replay_pools is not None else empty
                dag = dataset.dagger_pools.get(s, empty)
                r5 = dataset.dagger_r5_pools.get(s, empty)
                base = dataset.base_pools.get(s, empty)
                has_replay = (len(rep_all) > 0) or (len(dag) > 0) or (len(base) > 0) or (
                    s == 'flat' and (len(flat_trans) > 0 or len(flat_step) > 0)
                )

                want_dr = rng.random() < float(args.dr_pool_prob)
                if want_dr and len(dr_all) > 0:
                    dr_dag = dataset.dr_dagger_pools.get(s, empty)
                    dr_teach = dataset.dr_teacher_pools.get(s, empty)
                    if len(dr_dag) > 0 and (len(dr_teach) == 0 or rng.random() < float(args.dr_dagger_prob)):
                        pool = dr_dag
                    elif len(dr_teach) > 0:
                        pool = dr_teach
                    else:
                        pool = dr_all
                else:
                    if want_dr and len(dr_all) == 0 and has_replay:
                        stats['fallback_to_replay'] += 1
                    if s == 'flat' and (len(flat_trans) > 0 or len(flat_step) > 0) and rng.random() < 0.70:
                        if len(flat_step) > 0 and rng.random() < 0.55:
                            pool = flat_step
                        else:
                            pool = flat_trans if len(flat_trans) > 0 else (rep_all if len(rep_all) > 0 else base)
                    elif len(dag) > 0 and len(base) > 0 and rng.random() < 0.50:
                        pool = r5 if (len(r5) > 0 and rng.random() < 0.45) else dag
                    elif len(base) > 0:
                        pool = base
                    elif len(dag) > 0:
                        pool = dag
                    elif len(rep_all) > 0:
                        pool = rep_all
                    else:
                        stats['fallback_to_dr'] += 1
                        pool = dataset.skill_pools[s]
                idx, _ = _pick_from_pool(rng, pool, empty, False, dataset.pairable)
                stats['total_drawn'] += 1
                if win_is_dr is not None:
                    is_dr_i = bool(win_is_dr[idx])
                    if is_dr_i:
                        stats['dr_drawn'] += 1
                        if win_is_dr_dag is not None and bool(win_is_dr_dag[idx]):
                            stats['dr_dagger_drawn'] += 1
                        else:
                            stats['dr_teacher_drawn'] += 1
                    else:
                        stats['replay_drawn'] += 1
                if win_alpha is not None:
                    a_i = float(win_alpha[idx])
                    if a_i > 0.0:
                        stats['sampled_pre_mask_supervised_count'] += 1
                        stats['sampled_pre_mask_supervised_weight_sum'] += a_i
                batch.append((idx, False))
            tot = max(1, stats['total_drawn'])
            stats['observed_dr_fraction'] = float(stats['dr_drawn']) / tot
            stats['observed_replay_fraction'] = float(stats['replay_drawn']) / tot
            yield batch

    def save_student_ckpt(path: Path, model: torch.nn.Module, base_ckpt: dict, step: int, extra: dict) -> None:
        check_disk()
        tmp = path.with_suffix('.pending')
        sd = model.state_dict()
        torch.save(
            dict(
                format=POLICY_FORMAT,
                step=int(step),
                seed=int(args.seed),
                diffusion=base_ckpt['diffusion'],
                model_config=base_ckpt['model_config'],
                normalizer_sha256=base_ckpt['normalizer_sha256'],
                manifest_sha256=base_ckpt.get('manifest_sha256'),
                model=sd,
                ema=sd,
                extra={
                    **extra,
                    'contract': RUNTIME_CONTRACT,
                    'init_teacher_sha256': sha256_file(args.teacher),
                },
            ),
            tmp,
        )
        os.replace(tmp, path)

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

    if is_main:
        contract_report = verify_contract_cpu(args.teacher, NORM_PATH, DEFAULT_CAMERA_JSON)
        (args.output / 'contract_check.json').write_text(json.dumps(contract_report, indent=2) + '\n')
    if world_size > 1:
        dist.barrier()

    norm = json.loads(NORM_PATH.read_text())
    index, dr_keys = load_merged_indices(args.base_index, args.extra_index, args.dr_index, args.dr_dir)
    skill_weights = parse_skill_weights(args.skill_weights)

    train_ds = make_dr_hybrid_dataset(
        index,
        'train',
        norm,
        alpha_dr_teacher=args.alpha_dr_teacher,
        alpha_dr_dagger=args.alpha_dr_dagger,
        alpha_replay=args.alpha_replay,
    )
    if sum(len(v) for v in train_ds.dr_pools.values()) == 0:
        raise RuntimeError('Zero wide-DR training windows loaded from --dr-index/--dr-dir!')

    sampler = dr_balanced_sampler(train_ds, args.batch_per_gpu, args.steps + 5, args.seed, rank, skill_weights)
    loader = DataLoader(
        train_ds,
        batch_sampler=sampler,
        collate_fn=collate_pairs,
        num_workers=args.num_workers,
        pin_memory=True,
    )
    iterator = iter(loader)

    init_path = args.init_student if args.init_student is not None else args.teacher
    base_ckpt = torch.load(init_path, map_location='cpu', weights_only=True)
    anchor_model, diffusion, _ = load_pointmap_cmdcfg_policy(args.teacher, NORM_PATH, device=dev_str)
    anchor_model.eval().requires_grad_(False)
    anchor_sampler = TwoPassPointMapCmdCFG(anchor_model, diffusion, 'off', 1.0).to(device).eval()

    student_model, _, _ = load_pointmap_cmdcfg_policy(init_path, NORM_PATH, device=dev_str)
    student_model.train().requires_grad_(True)
    if world_size > 1:
        for p in student_model.parameters():
            dist.broadcast(p.data, src=0)
    ema_model = copy.deepcopy(student_model).eval().requires_grad_(False)
    student_sampler = TwoPassPointMapCmdCFG(student_model, diffusion, 'off', 1.0).to(device).train()

    optimizer = torch.optim.AdamW(student_model.parameters(), lr=args.lr, betas=(0.9, 0.999), weight_decay=1e-4)
    mean_c = torch.as_tensor(norm['fields']['command']['mean'][:3], device=device, dtype=torch.float32)
    std_c = torch.as_tensor(norm['fields']['command']['std'][:3], device=device, dtype=torch.float32)
    vx_choices = torch.tensor([0.0, 0.40, 0.50, 0.55], device=device, dtype=torch.float32)

    if is_main:
        meta = {
            'stage': 'stage3_dr_distill',
            'world_size': world_size,
            'effective_batch': args.batch_per_gpu * world_size,
            'steps': args.steps,
            'train_windows': len(train_ds),
            'dr_keys_count': len(dr_keys),
            'dr_windows_by_skill': {k: int(len(v)) for k, v in train_ds.dr_pools.items()},
            'replay_windows_by_skill': {k: int(len(v)) for k, v in train_ds.replay_pools.items()},
            'skill_weights': skill_weights,
            'teacher': str(args.teacher),
            'init_student': str(init_path),
            'dr_pool_prob': float(args.dr_pool_prob),
            'dr_dagger_prob': float(args.dr_dagger_prob),
            'alpha_dr_teacher': float(args.alpha_dr_teacher),
            'alpha_dr_dagger': float(args.alpha_dr_dagger),
            'alpha_replay': float(args.alpha_replay),
            'keyframe_max_age_s': list(KEYFRAME_MAX_AGE_S),
            'contract': RUNTIME_CONTRACT,
        }
        (args.output / 'train_config.json').write_text(json.dumps(meta, indent=2) + '\n')
        print('STAGE3_DR_DISTILL_CONFIG:', json.dumps(meta, indent=2), flush=True)

    log_path = args.output / 'train_log.jsonl'
    t0 = time.time()
    cum_stats = {
        'consumed_total': 0,
        'consumed_dr': 0,
        'consumed_replay': 0,
        'pre_mask_gt_count': 0,
        'post_mask_gt_count': 0,
        'post_mask_gt_weight_sum': 0.0,
    }
    for step in range(1, args.steps + 1):
        if step <= args.warmup:
            cur_lr = args.lr * step / max(1, args.warmup)
        else:
            progress = (step - args.warmup) / max(1, args.steps - args.warmup)
            cur_lr = args.min_lr + 0.5 * (args.lr - args.min_lr) * (1.0 + math.cos(math.pi * progress))
        for pg in optimizer.param_groups:
            pg['lr'] = cur_lr

        batch, _, _ = next(iterator)
        batch = build_pointmaps_on_gpu(move(batch, device), augment=True)
        obs = batch['obs']
        b = batch['action'].shape[0]
        is_dr = batch['is_dr'].bool()

        obs['command_valid'] = torch.ones((b, 10), device=device, dtype=torch.bool)
        cf_mask = (~is_dr) & (torch.rand((b,), device=device) < float(args.cf_prob))
        if cf_mask.any():
            n_cf = int(cf_mask.sum().item())
            cmd_new = torch.zeros((n_cf, 10, 3), device=device, dtype=torch.float32)
            vx_pick = vx_choices[torch.randint(0, len(vx_choices), (n_cf,), device=device)]
            cmd_new[:, :, 0] = vx_pick[:, None]
            obs['command'] = obs['command'].clone()
            obs['command'][cf_mask] = (cmd_new - mean_c) / std_c

        is_stoch = torch.rand((b,), device=device) >= float(args.det_prob)
        det_mask = is_stoch.float()[:, None, None]
        za = torch.randn((b, HORIZON, ACTION_DIM), device=device, dtype=torch.float32) * det_mask
        zs = torch.randn((b, HORIZON, CONTINUOUS_DIM), device=device, dtype=torch.float32) * det_mask

        with torch.no_grad():
            with torch.amp.autocast('cuda', dtype=torch.bfloat16):
                tgt_a, tgt_s = anchor_sampler.denoise(obs, za, zs)
                tgt_a = tgt_a.float()
                tgt_s = tgt_s.float()

        gt_a = batch['action'].float()
        gt_s = batch['future_state'][:, :, :CONTINUOUS_DIM].float()
        gt_alpha_pre = batch['gt_alpha'].float()
        alpha = gt_alpha_pre.clone()
        alpha[cf_mask | is_stoch] = 0.0
        batch_sup = compute_batch_supervision_stats(is_dr, gt_alpha_pre, alpha)
        cum_stats['consumed_total'] += int(round(ddp_sum(batch_sup['consumed_total'], device, world_size)))
        cum_stats['consumed_dr'] += int(round(ddp_sum(batch_sup['consumed_dr'], device, world_size)))
        cum_stats['consumed_replay'] += int(round(ddp_sum(batch_sup['consumed_replay'], device, world_size)))
        cum_stats['pre_mask_gt_count'] += int(round(ddp_sum(batch_sup['pre_mask_gt_count'], device, world_size)))
        cum_stats['post_mask_gt_count'] += int(round(ddp_sum(batch_sup['post_mask_gt_count'], device, world_size)))
        cum_stats['post_mask_gt_weight_sum'] += ddp_sum(batch_sup['post_mask_gt_weight_sum'], device, world_size)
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
            raise RuntimeError(f'Nonfinite Stage 3 DR loss at rank={rank} step={step}')
        loss.backward()
        ddp_allreduce_grads(student_model, world_size)
        torch.nn.utils.clip_grad_norm_(student_model.parameters(), 1.0)
        optimizer.step()

        decay = min(args.ema_rate, (1.0 + step) / (10.0 + step))
        with torch.no_grad():
            torch._foreach_lerp_(list(ema_model.parameters()), list(student_model.parameters()), 1.0 - decay)

        with torch.no_grad():
            replay_mask = ~is_dr
            replay_c4 = float(F.mse_loss(pred_a[replay_mask, :4].float(), tgt_a[replay_mask, :4]).item()) if replay_mask.any() else -1.0
            dr_mask = is_dr & (~is_stoch)
            dr_gt_c4 = float(F.mse_loss(pred_a[dr_mask, :4].float(), gt_a[dr_mask, :4]).item()) if dr_mask.any() else -1.0

        if step == 1 or step % args.log_interval == 0 or step == args.steps:
            m_loss = ddp_mean(float(loss.item()), device, world_size)
            m_chunk = ddp_mean(float(loss_chunk.item()), device, world_size)
            m_fut = ddp_mean(float(loss_fut.item()), device, world_size)
            m_state = ddp_mean(float(loss_state.item()), device, world_size)
            if is_main:
                row = {
                    'step': step,
                    'elapsed_s': round(time.time() - t0, 1),
                    'lr': round(cur_lr, 8),
                    'loss': round(m_loss, 6),
                    'loss_chunk4': round(m_chunk, 6),
                    'loss_fut': round(m_fut, 6),
                    'loss_state': round(m_state, 6),
                    'replay_anchor_c4': (round(replay_c4, 6) if replay_c4 >= 0.0 else -1.0),
                    'dr_gt_c4': (round(dr_gt_c4, 6) if dr_gt_c4 >= 0.0 else -1.0),
                    'sampled_dr_fraction': round(float(train_ds.last_sampler_stats.get('observed_dr_fraction', 0.0)), 4),
                    'sampled_replay_fraction': round(float(train_ds.last_sampler_stats.get('observed_replay_fraction', 0.0)), 4),
                    'sampled_pre_mask_supervised_count': int(train_ds.last_sampler_stats.get('sampled_pre_mask_supervised_count', 0)),
                    'sampled_pre_mask_supervised_weight_sum': round(float(train_ds.last_sampler_stats.get('sampled_pre_mask_supervised_weight_sum', 0.0)), 2),
                    'sampler_fallback_to_dr': int(train_ds.last_sampler_stats.get('fallback_to_dr', 0)),
                    'sampler_fallback_to_replay': int(train_ds.last_sampler_stats.get('fallback_to_replay', 0)),
                    'consumed_total': cum_stats['consumed_total'],
                    'consumed_dr': cum_stats['consumed_dr'],
                    'consumed_replay': cum_stats['consumed_replay'],
                    'consumed_dr_fraction': round(cum_stats['consumed_dr'] / max(1, cum_stats['consumed_total']), 4),
                    'consumed_pre_mask_gt_count': cum_stats['pre_mask_gt_count'],
                    'consumed_post_mask_gt_count': cum_stats['post_mask_gt_count'],
                    'consumed_post_mask_gt_weight_sum': round(cum_stats['post_mask_gt_weight_sum'], 2),
                }
                print(json.dumps(row), flush=True)
                with log_path.open('a') as f:
                    f.write(json.dumps(row) + '\n')

        if step % args.save_interval == 0 or step == args.steps:
            if is_main:
                ckpt_p = args.output / f'distill_step{step:04d}.pt'
                save_student_ckpt(ckpt_p, ema_model, base_ckpt, step, {'stage': 'stage3_dr_distill', 'step': step, 'seed': args.seed})
                sp = (
                    run_standing_probe(ckpt_p, args.probe_h5, device=dev_str, cfg_scale=1.0, cfg_mode='off')
                    if (args.probe_h5 and args.probe_h5.is_file())
                    else None
                )
                print(json.dumps({'step': step, 'ckpt': str(ckpt_p), 'standing_probe': sp}), flush=True)
                with log_path.open('a') as f:
                    f.write(json.dumps({'step': step, 'standing_probe': sp}) + '\n')
                if step == args.steps:
                    final_p = args.output / 'student_final.pt'
                    save_student_ckpt(
                        final_p,
                        ema_model,
                        base_ckpt,
                        step,
                        {'stage': 'stage3_dr_distill', 'step': step, 'seed': args.seed, 'standing_probe': sp},
                    )
            if world_size > 1:
                dist.barrier()

    if world_size > 1:
        dist.destroy_process_group()


if __name__ == '__main__':
    main()
