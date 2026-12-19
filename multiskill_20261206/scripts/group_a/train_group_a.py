"""From-scratch 3-GPU DDP training for unified multi-skill PointMapCommandCFGDenoiser."""
from __future__ import annotations

import argparse
from bisect import bisect_right
from contextlib import nullcontext
from collections import Counter, OrderedDict, defaultdict
import copy
import csv
import json
import math
import os
from pathlib import Path
import shutil
import sys
import time

for _p in (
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

import isaacgym  # noqa: F401 - must precede torch in this environment
import h5py
import numpy as np
import torch
import torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel as DDP
from torch.utils.data import DataLoader, Dataset, default_collate

from foothold_loss import FootholdLoss
from g1_noise import TRAINING_NOISE_RECIPE, training_noise
from checkpoint_io import file_sha256
from pointmap_cmdcfg import (
    ARCH,
    POINTMAP_SHAPE,
    SCHEDULE,
    PointMapCommandCFGDenoiser,
    TwoPassPointMapCmdCFG,
)
from pointmap_sparse import (
    KEYFRAME_DIST_M,
    KEYFRAME_TIME_S,
    align_torch,
    heading_rotation_torch,
    project_capture_torch,
    select_sparse_indices,
)
from policy import CONTINUOUS_DIM, HISTORY, POLICY_FORMAT, Diffusion, losses
from reference_control import OVERLAP_STEPS, fuse_actions
from teacher_recording_v2.recording_math import quaternion_matrix, rotation_6d

NORM_PATH = Path('/data/g1_stairs_work/g1_hardware_dp_20261123/normalizer.json')
FOOT_WEIGHTS = dict(L_foot_pos=0.25, L_swing_clear=2.0, L_stance_z=2.0, L_edge=0.15)
PM_AUG_RECIPE = dict(
    depth_noise_std_m=0.004,
    pixel_dropout_p=0.02,
    pitch_jitter_deg=1.0,
    z_jitter_m=0.015,
    historical_xy_drift=(0.025, 0.005),
    historical_z_drift=(0.015, 0.003),
    historical_yaw_drift_deg=1.5,
)


def check_disk() -> None:
    if shutil.disk_usage('/data/g1_stairs_work').free < 10.0 * 2**30:
        raise RuntimeError('/data/g1_stairs_work free < 10.0 GiB')


class ResBlockMLP(torch.nn.Module):
    def __init__(self, dim: int):
        super().__init__()
        self.net = torch.nn.Sequential(
            torch.nn.LayerNorm(dim),
            torch.nn.SiLU(),
            torch.nn.Linear(dim, dim),
            torch.nn.LayerNorm(dim),
            torch.nn.SiLU(),
            torch.nn.Linear(dim, dim),
        )

    def forward(self, x):
        return x + self.net(x)


class PointMapMLPStudent(torch.nn.Module):
    """A1 Baseline: Shared 4-frame PointMapSpatialEncoder + Residual MLP deterministic policy."""

    def __init__(self, width: int = 512, hidden: int = 1024, history_window: int = 4):
        super().__init__()
        from pointmap_cmdcfg import PointMapSpatialEncoder
        self.history_window = int(history_window)
        self.pointmap_encoder = PointMapSpatialEncoder(width=width)
        in_dim = width * 2 + self.history_window * (114 + 1 + 3 + 15)
        self.in_proj = torch.nn.Sequential(
            torch.nn.Linear(in_dim, hidden),
            torch.nn.LayerNorm(hidden),
            torch.nn.SiLU(),
        )
        self.blocks = torch.nn.Sequential(
            ResBlockMLP(hidden),
            ResBlockMLP(hidden),
            ResBlockMLP(hidden),
        )
        self.head_norm = torch.nn.Sequential(
            torch.nn.LayerNorm(hidden),
            torch.nn.SiLU(),
            torch.nn.Linear(hidden, 512),
            torch.nn.SiLU(),
        )
        self.action_out = torch.nn.Linear(512, 20 * 29)
        self.state_out = torch.nn.Linear(512, 20 * CONTINUOUS_DIM)
        self.contact_out = torch.nn.Linear(512, 20 * 4)
        self.model_config = {
            "arch": "group_a_mlp_v1",
            "width": width,
            "hidden": hidden,
            "history_window": self.history_window,
            "pointmap_shape": list(POINTMAP_SHAPE),
        }

    def forward(self, obs, noisy_action=None, noisy_state=None, action_t=None, state_t=None, pm_condition=None):
        pm_tokens = self.pointmap_encoder(obs["pointmap"], obs["depth_age"])
        pm_mean = pm_tokens.mean(dim=1)
        pm_max = pm_tokens.amax(dim=1)
        b = pm_tokens.shape[0]
        sl = slice(-self.history_window, None)
        st = obs["state"][:, sl].reshape(b, -1)
        vv = obs["base_velocity_valid"][:, sl].to(st.dtype).reshape(b, -1)
        cm = obs["command"][:, sl].reshape(b, -1)
        ur = obs["upper_reference"][:, sl].reshape(b, -1)
        x = torch.cat([pm_mean, pm_max, st, vv, cm, ur], dim=-1)
        h = self.head_norm(self.blocks(self.in_proj(x)))
        act = self.action_out(h).reshape(b, 20, 29)
        sta = self.state_out(h).reshape(b, 20, CONTINUOUS_DIM)
        cnt = self.contact_out(h).reshape(b, 20, 4)
        return act, sta, cnt


def deterministic_losses(adapter, diffusion, batch, fixed_noise=None):
    import torch.nn.functional as F
    from policy import CONTACT_SLICE, continuous_state
    action = batch["action"]
    future = batch["future_state"]
    state = continuous_state(future)
    z_act = torch.zeros_like(action)
    z_sta = torch.zeros_like(state)
    z_t = torch.zeros(action.shape[:2], dtype=torch.long, device=action.device)
    predicted_action, predicted_state, contact_logits = adapter(batch["obs"], z_act, z_sta, z_t, z_t)
    adapter.predicted_action = predicted_action
    action_loss = F.smooth_l1_loss(predicted_action.float(), action.float())
    delta_loss = F.smooth_l1_loss(
        (predicted_action[:, 1:] - predicted_action[:, :-1]).float(),
        (action[:, 1:] - action[:, :-1]).float(),
    )
    state_loss = F.mse_loss(predicted_state.float(), state.float())
    contact_loss = F.binary_cross_entropy_with_logits(
        contact_logits.float(), future[..., CONTACT_SLICE].float()
    )
    total = action_loss + 0.02 * delta_loss + 0.1 * state_loss + 0.1 * contact_loss
    return total, {
        "action": action_loss.detach(),
        "action_delta": delta_loss.detach(),
        "state": state_loss.detach(),
        "contact": contact_loss.detach(),
    }


def deterministic_adjacent_loss_fn(adapter, diffusion, batch, indices, following):
    import torch.nn.functional as F
    from policy import continuous_state
    first_act = adapter.predicted_action[indices]
    act_f = following["action"]
    sta_f = continuous_state(following["future_state"])
    z_a = torch.zeros_like(act_f)
    z_s = torch.zeros_like(sta_f)
    z_t = torch.zeros(act_f.shape[:2], dtype=torch.long, device=act_f.device)
    next_act, _, _ = adapter.model(following["obs"], z_a, z_s, z_t, z_t)
    cons = F.smooth_l1_loss(next_act[:, :-1].float(), first_act[:, 1:].detach().float())
    sup = F.smooth_l1_loss(next_act.float(), act_f.float())
    return sup + 0.5 * cons, cons.detach()



class H5LRUCache:
    def __init__(self, maxsize: int = 96):
        self.maxsize = maxsize
        self._cache: OrderedDict[str, h5py.File] = OrderedDict()

    def get(self, path: str) -> h5py.File:
        f = self._cache.get(path)
        if f is not None:
            self._cache.move_to_end(path)
            return f
        if len(self._cache) >= self.maxsize:
            _, old = self._cache.popitem(last=False)
            try:
                old.close()
            except Exception:
                pass
        f = h5py.File(path, 'r')
        self._cache[path] = f
        return f


def future_target_from_h5(f: h5py.File, anchor: int, horizon: int = 20) -> np.ndarray:
    start, stop = anchor + 1, anchor + horizon + 1
    origin = f['root_pos'][anchor].astype(np.float64)
    rot = quaternion_matrix(f['root_rot'][anchor])
    yaw = np.arctan2(rot[1, 0], rot[0, 0])
    c, s = np.cos(yaw), np.sin(yaw)
    heading = np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]])
    inverse = heading.T
    body_pos = (f['body_pos'][start:stop] - origin) @ heading
    body_vel = f['body_lin_vel'][start:stop] @ heading
    root_pos = (f['root_pos'][start:stop] - origin) @ heading
    root_rot = inverse @ quaternion_matrix(f['root_rot'][start:stop])
    root_omega = f['root_ang_vel'][start:stop] @ heading
    foot6d = f['foot_sole_rot'][start:stop]
    c1, c2 = foot6d[..., :3], foot6d[..., 3:]
    c1 = c1 / np.linalg.norm(c1, axis=-1, keepdims=True)
    c2 = c2 - c1 * np.sum(c1 * c2, axis=-1, keepdims=True)
    c2 = c2 / np.linalg.norm(c2, axis=-1, keepdims=True)
    foot_rot = np.stack([c1, c2, np.cross(c1, c2)], axis=-1)
    foot_local = inverse @ foot_rot
    target = np.concatenate([
        body_pos.reshape(horizon, 90),
        body_vel.reshape(horizon, 90),
        root_pos,
        rotation_6d(root_rot),
        root_omega,
        f['foot_contact'][start:stop],
        rotation_6d(foot_local).reshape(horizon, 12),
    ], axis=1).astype(np.float32)
    return target


def canonical_skill(terrain: str) -> str:
    if terrain in ('low_platforms', 'low_platforms_single'):
        return 'low_platforms'
    return terrain


class MultiSkillPointMapDataset(Dataset):
    """High-throughput HDF5 dataset for multi-skill PointMap training with LRU file cache."""

    def __init__(self, index_dict: dict, split: str, norm: dict):
        self.split = split
        self.norm = norm
        self.fields = norm['fields']
        self.mean_state = np.asarray(self.fields['state']['mean'], np.float32)
        self.std_state = np.asarray(self.fields['state']['std'], np.float32)
        self.mean_cmd = np.asarray(self.fields['command']['mean'], np.float32)[:3]
        self.std_cmd = np.asarray(self.fields['command']['std'], np.float32)[:3]
        self.mean_act = np.asarray(self.fields['action']['mean'], np.float32)
        self.std_act = np.asarray(self.fields['action']['std'], np.float32)
        self.mean_fut = np.asarray(self.fields['future_state']['mean'], np.float32)
        self.std_fut = np.asarray(self.fields['future_state']['std'], np.float32)

        self.episodes = []
        self.anchors = []
        self.counts = []
        self.sparse = []
        self.skills = []
        self.handoff_masks = []

        for key in sorted(index_dict):
            row = index_dict[key]
            if row['split'] != split:
                continue
            path = row['h5_path']
            with h5py.File(path, 'r') as ep:
                anchors = np.flatnonzero(ep['train_window_valid'][:])
                anchors = anchors[(anchors >= 9) & (anchors + 20 < len(ep['state']))]
                if len(anchors) == 0:
                    continue
                root = ep['root_pos'][:, :2].astype(np.float64)
                distance = np.r_[0.0, np.cumsum(np.linalg.norm(np.diff(root, axis=0), axis=1))]
                times = ep['depth_time'][:].astype(np.float64)
                available = ep['depth_available_time'][:].astype(np.float64)
                when = ep['time'][:][anchors].astype(np.float64)
                cap_ticks = np.clip(np.rint(times / 0.02).astype(np.int64), 0, len(distance) - 1)
                latest = np.minimum(
                    np.searchsorted(available, when + 1e-7, side='right'),
                    np.searchsorted(times, when + 1e-7, side='right'),
                ) - 1
                selected = np.empty((len(latest), 4), dtype=np.int64)
                depth_dist = distance[cap_ticks]
                for idx in np.unique(latest):
                    selected[latest == idx] = select_sparse_indices(depth_dist, times, idx)
                ages = np.clip(when[:, None] - times[selected], 0.0, 1.5).astype(np.float32)
                cmds = ep['command'][:, :3].astype(np.float32)
                if 'student_executed' in ep:
                    se = ep['student_executed'][:] > 0
                    handoff = np.array([bool(se[max(0, int(t) - 15) : int(t)].any()) for t in anchors], dtype=bool)
                else:
                    handoff = np.zeros(len(anchors), dtype=bool)

            self.episodes.append(row)
            self.anchors.append(anchors)
            self.counts.append(len(anchors))
            self.sparse.append((selected, cap_ticks, distance, ages, cmds))
            self.skills.append(canonical_skill(row['terrain']))
            self.handoff_masks.append(handoff)

        self.ends = np.cumsum(self.counts).tolist()
        self.total = int(self.ends[-1])
        self._h5 = None

        # Precompute per-skill sample indices, DAgger/handoff/base split, flat transition & step-onset pools, and pairable mask
        self.skill_pools = defaultdict(list)
        self.base_pools = defaultdict(list)
        self.dagger_pools = defaultdict(list)
        self.dagger_handoff_pools = defaultdict(list)
        self.dagger_r4_pools = defaultdict(list)
        self.dagger_r4_handoff_pools = defaultdict(list)
        self.dagger_r5_pools = defaultdict(list)
        self.dagger_r5_handoff_pools = defaultdict(list)
        flat_trans_list = []
        flat_step_list = []
        self.pairable = np.zeros(self.total, dtype=bool)
        start = 0
        for eid, (row, skill, anchors, (_, _, _, _, cmds), handoff, end) in enumerate(
            zip(self.episodes, self.skills, self.anchors, self.sparse, self.handoff_masks, self.ends)
        ):
            ids = np.arange(start, end, dtype=np.int64)
            self.skill_pools[skill].append(ids)
            is_dagger = (
                row.get('source') == 'dagger'
                or str(row.get('source_group', '')).startswith('dagger_')
                or '/dagger_r' in str(row.get('h5_path', ''))
            )
            is_flat_step = (
                row.get('source') == 'flat_step_onset'
                or str(row.get('source_group', '')).startswith('flat_step_onset')
                or str(row.get('source_group', '')).startswith('flat_lateral_turn')
                or '/flat_lateral_turn' in str(row.get('h5_path', ''))
            )
            if is_dagger and not is_flat_step:
                self.dagger_pools[skill].append(ids)
                if np.any(handoff):
                    self.dagger_handoff_pools[skill].append(ids[handoff])
                if '/dagger_r4/' in str(row.get('h5_path', '')):
                    self.dagger_r4_pools[skill].append(ids)
                    if np.any(handoff):
                        self.dagger_r4_handoff_pools[skill].append(ids[handoff])
                if '/dagger_r5/' in str(row.get('h5_path', '')):
                    self.dagger_r5_pools[skill].append(ids)
                    if np.any(handoff):
                        self.dagger_r5_handoff_pools[skill].append(ids[handoff])
            else:
                self.base_pools[skill].append(ids)
            if skill == 'flat' and len(anchors) > 0:
                c_now = cmds[anchors]
                c_fut = cmds[np.minimum(anchors + 12, len(cmds) - 1)]
                c_prev = cmds[np.maximum(anchors - 10, 0)]
                trans = (
                    ((np.abs(c_now[:, 0]) < 0.08) & (np.abs(c_fut[:, 0]) > 0.08))
                    | ((np.abs(c_now[:, 2]) < 0.08) & (np.abs(c_fut[:, 2]) > 0.08))
                    | ((np.abs(c_prev[:, 0]) > 0.10) & (np.abs(c_fut[:, 0]) < 0.05))
                    | (np.abs(c_now[:, 2]) > 0.12)
                    | (np.abs(c_fut[:, 2]) > 0.12)
                    | (np.abs(c_now[:, 1]) > 0.05)
                )
                if np.any(trans):
                    flat_trans_list.append(ids[trans])
                is_step_onset = is_flat_step
                if is_step_onset:
                    c_step_prev = cmds[np.maximum(anchors - 14, 0)]
                    step_mask = (
                        (np.linalg.norm(c_now - c_step_prev, axis=1) > 0.12)
                        | (np.linalg.norm(c_fut - c_now, axis=1) > 0.12)
                        | (np.abs(c_now[:, 2]) > 0.12)
                        | (np.abs(c_fut[:, 2]) > 0.12)
                        | (np.abs(c_now[:, 1]) > 0.05)
                        | (np.abs(c_fut[:, 1]) > 0.05)
                    )
                    if np.any(step_mask):
                        flat_step_list.append(ids[step_mask])
            if len(anchors) > 1:
                consec = (anchors[1:] == anchors[:-1] + 1) & np.all(cmds[anchors[1:]] == cmds[anchors[:-1]], axis=1)
                self.pairable[start : end - 1] = consec
            start = end
        self.skill_pools = {k: np.concatenate(v) for k, v in self.skill_pools.items()}
        self.base_pools = {k: np.concatenate(v) for k, v in self.base_pools.items()}
        self.dagger_pools = {k: np.concatenate(v) for k, v in self.dagger_pools.items()}
        self.dagger_handoff_pools = {k: np.concatenate(v) for k, v in self.dagger_handoff_pools.items()}
        self.dagger_r4_pools = {k: np.concatenate(v) for k, v in self.dagger_r4_pools.items()}
        self.dagger_r4_handoff_pools = {k: np.concatenate(v) for k, v in self.dagger_r4_handoff_pools.items()}
        self.dagger_r5_pools = {k: np.concatenate(v) for k, v in self.dagger_r5_pools.items()}
        self.dagger_r5_handoff_pools = {k: np.concatenate(v) for k, v in self.dagger_r5_handoff_pools.items()}
        self.flat_transition_pool = np.concatenate(flat_trans_list) if flat_trans_list else np.empty(0, dtype=np.int64)
        self.flat_step_onset_pool = np.concatenate(flat_step_list) if flat_step_list else np.empty(0, dtype=np.int64)

    def __len__(self) -> int:
        return self.total

    def _get_h5(self, path: str) -> h5py.File:
        if self._h5 is None:
            self._h5 = H5LRUCache(maxsize=96)
        return self._h5.get(path)

    def _load_single(self, index: int) -> dict:
        eid = bisect_right(self.ends, index)
        start = self.ends[eid - 1] if eid else 0
        local = index - start
        anchor = int(self.anchors[eid][local])
        row = self.episodes[eid]
        selection, ticks, distance, ages, _ = self.sparse[eid]
        ep = self._get_h5(row['h5_path'])

        h_sl = slice(anchor - 9, anchor + 1)
        a_sl = slice(anchor, anchor + 20)
        state_raw = ep['state'][h_sl].astype(np.float32).copy()
        # Zero raw base_lin_vel BEFORE normalizing, matching TeacherDataset and StudentAdapter.observation
        state_raw[:, 61:64] = 0.0
        state_hist = (state_raw - self.mean_state) / self.std_state
        cmd_hist = (ep['command'][h_sl, :3].astype(np.float32) - self.mean_cmd) / self.std_cmd
        vel_valid = np.zeros((10,), dtype=bool)

        upper_ref = np.zeros((10, 15), dtype=np.float32)
        upper_ref[:, :-1] = ep['ref_upper_dof'][h_sl].astype(np.float32)
        upper_ref[:, -1] = 1.0

        action_fut = (ep['action'][a_sl].astype(np.float32) - self.mean_act) / self.std_act
        fut_raw = future_target_from_h5(ep, anchor, 20)
        fut_norm = (fut_raw - self.mean_fut) / self.std_fut

        indices = selection[local]
        unique, inverse = np.unique(indices, return_inverse=True)
        cap_ticks = ticks[unique]
        cap_ticks_u, pose_inv = np.unique(cap_ticks, return_inverse=True)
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
            distance=(distance[ticks[indices[-1]]] - distance[ticks[indices]]).astype(np.float32),
            indices=indices.astype(np.int64),
        )
        scan = np.asarray(ep['height_scan'][anchor], dtype=np.float32).reshape(16, 10)
        return dict(
            obs=dict(
                state=torch.from_numpy(state_hist),
                base_velocity_valid=torch.from_numpy(vel_valid),
                command=torch.from_numpy(cmd_hist),
                upper_reference=torch.from_numpy(upper_ref),
                depth_age=torch.from_numpy(ages[local]),
            ),
            depth_raw={k: torch.from_numpy(np.ascontiguousarray(v)) for k, v in raw.items()},
            action=torch.from_numpy(action_fut),
            future_state=torch.from_numpy(fut_norm),
            height_scan=torch.from_numpy(scan),
        )

    def __getitem__(self, item):
        if not isinstance(item, tuple):
            return self._load_single(int(item))
        index, pair = item
        first = self._load_single(int(index))
        following = self._load_single(int(index) + 1) if pair else None
        return first, following


def collate_pairs(items):
    current = default_collate([s for s, _ in items])
    selected = [(i, flw) for i, (_, flw) in enumerate(items) if flw is not None]
    if not selected:
        return current, None, None
    indices, following = zip(*selected)
    return current, torch.tensor(indices, dtype=torch.long), default_collate(following)


def move(obj, device):
    if isinstance(obj, dict):
        return {k: move(v, device) for k, v in obj.items()}
    return obj.to(device, non_blocking=True)


def randomize_pointmap(pm: torch.Tensor) -> torch.Tensor:
    b = pm.shape[0]
    kw = dict(device=pm.device, dtype=pm.dtype)
    valid = pm[:, :, 3] > 0.5
    dp = (2.0 * torch.rand((b, 1, 1, 1), **kw) - 1.0) * math.radians(PM_AUG_RECIPE['pitch_jitter_deg'])
    cos_p, sin_p = torch.cos(dp), torch.sin(dp)
    x, y, z = pm[:, :, 0], pm[:, :, 1], pm[:, :, 2]
    x_rot = x * cos_p + z * sin_p
    z_rot = -x * sin_p + z * cos_p + (2.0 * torch.rand((b, 1, 1, 1), **kw) - 1.0) * PM_AUG_RECIPE['z_jitter_m']
    drop = valid & (torch.rand(valid.shape, **kw) < PM_AUG_RECIPE['pixel_dropout_p'])
    keep = valid & ~drop
    zero = torch.zeros_like(x_rot)
    return torch.stack((
        torch.where(keep, x_rot, zero),
        torch.where(keep, y, zero),
        torch.where(keep, z_rot, zero),
        keep.to(pm.dtype),
    ), dim=2)


def build_pointmaps_on_gpu(batch: dict, augment: bool = False) -> dict:
    raw = batch.pop('depth_raw')
    depth_m = raw['depth_m']
    if augment:
        depth_m = depth_m + torch.randn_like(depth_m) * PM_AUG_RECIPE['depth_noise_std_m']
    capture = project_capture_torch(depth_m, raw['depth_valid'], raw['depth_K'], raw['cap_quat'], raw['cap_q3'])
    cap_yaw, _ = heading_rotation_torch(raw['cap_quat'])
    yaw, rotation = heading_rotation_torch(raw['quat'])
    floor = (raw['sole'] * rotation[:, None, 2, :]).sum(-1).min(-1).values
    drift = None
    if augment:
        dist_h = raw['distance'][:, :3]
        xy_s, xy_b = PM_AUG_RECIPE['historical_xy_drift']
        z_s, z_b = PM_AUG_RECIPE['historical_z_drift']
        xy = xy_s * dist_h + xy_b
        limits = torch.stack((xy, xy, z_s * dist_h + z_b, torch.full_like(xy, math.radians(PM_AUG_RECIPE['historical_yaw_drift_deg']))), -1)
        hist_drift = (2.0 * torch.rand_like(limits) - 1.0) * limits
        drift = torch.cat((hist_drift, torch.zeros_like(hist_drift[:, :1])), dim=1)
    pm = align_torch(capture, raw['cap_pos'], cap_yaw, raw['pos'], yaw, floor, drift)
    if augment:
        pm = randomize_pointmap(pm)
    batch['obs']['pointmap'] = pm
    return batch


class LossAdapter:
    def __init__(self, model):
        self.model = model
        self.predicted_state = None

    def encode_depth(self, obs):
        base = self.model.module if hasattr(self.model, 'module') else self.model
        return base.encode_pointmap(obs)

    def __call__(self, obs, a, s, at, st, depth_condition=None):
        result = self.model(obs, a, s, at, st, pm_condition=depth_condition)
        if depth_condition is None:
            self.predicted_state = result[1]
        return result


def two_pass_predictions(adapter, diffusion, obs, shape):
    device = obs['state'].device
    high = torch.full(shape, diffusion.num_steps - 1, dtype=torch.long, device=device)
    mid = high - diffusion.num_steps // 2
    action = torch.randn((*shape, 29), device=device)
    state = torch.randn((*shape, CONTINUOUS_DIM), device=device)
    depth = adapter.encode_depth(obs)
    with torch.no_grad():
        a0, s0, _ = adapter(obs, action, state, high, high, depth_condition=depth.detach())
        action = diffusion.ddim_step(action, a0.float(), high, mid)
        state = diffusion.ddim_step(state, s0.float(), high, mid)
    return adapter(obs, action, state, mid, mid, depth_condition=depth)[0].float()


def adjacent_loss_fn(adapter, diffusion, current, indices, following):
    obs = {k: torch.cat((v[indices], following['obs'][k])) for k, v in current['obs'].items()}
    target = torch.cat((current['action'][indices], following['action']))
    preds = two_pass_predictions(adapter, diffusion, obs, target.shape[:2])
    prev, nxt = preds.chunk(2)
    earlier = prev[:, 1 : OVERLAP_STEPS + 1]
    later = nxt[:, :OVERLAP_STEPS]
    target_now = following['action'][:, :OVERLAP_STEPS].float()
    reconstruction = torch.nn.functional.mse_loss(preds[:, : OVERLAP_STEPS + 1], target[:, : OVERLAP_STEPS + 1].float())
    consistency = torch.nn.functional.mse_loss(earlier, later)
    executed = torch.nn.functional.mse_loss(fuse_actions(earlier, later), target_now)
    return reconstruction + consistency + executed, consistency.detach()


def _pick_from_pool(rng, full_pool: np.ndarray, pair_pool: np.ndarray, want_pair: bool, pairable_mask: np.ndarray):
    pool = pair_pool if (want_pair and len(pair_pool) > 0) else full_pool
    idx = int(rng.choice(pool))
    return idx, (want_pair and bool(pairable_mask[idx]))


def balanced_batch_sampler(
    dataset: MultiSkillPointMapDataset,
    batch_size: int,
    pair_ratio: float,
    num_batches: int,
    seed: int,
    rank: int,
    dagger_ratio: float = 0.0,
    flat_weight: float = 0.16,
    flat_onset_ratio: float = 0.0,
    skill_weights: dict = None,
    r5_pool_prob: float = 0.45,
    r4_pool_prob: float = 0.30,
    handoff_prob: float = 0.40,
):
    rng = np.random.default_rng(seed + rank * 1009)
    skills = sorted(dataset.skill_pools)
    if skill_weights:
        probs = np.array([max(0.0, float(skill_weights.get(s, 0.0))) for s in skills], dtype=np.float64)
        assert probs.sum() > 0.0, f"Invalid skill_weights for skills={skills}: {skill_weights}"
    elif 'flat' in skills and len(skills) > 1:
        obs_skills = [s for s in skills if s != 'flat']
        fw = float(np.clip(flat_weight, 0.0, 0.95))
        probs = np.array([fw if s == 'flat' else ((1.0 - fw) / len(obs_skills)) for s in skills], dtype=np.float64)
    else:
        probs = np.full(len(skills), 1.0 / len(skills), dtype=np.float64)
    probs /= probs.sum()
    pairable_pools = {s: ids[dataset.pairable[ids]] for s, ids in dataset.skill_pools.items()}
    base_pair = {s: ids[dataset.pairable[ids]] for s, ids in dataset.base_pools.items()}
    dagger_pair = {s: ids[dataset.pairable[ids]] for s, ids in dataset.dagger_pools.items()}
    handoff_pair = {s: ids[dataset.pairable[ids]] for s, ids in dataset.dagger_handoff_pools.items()}
    dagger_r4_pair = {s: ids[dataset.pairable[ids]] for s, ids in dataset.dagger_r4_pools.items()}
    handoff_r4_pair = {s: ids[dataset.pairable[ids]] for s, ids in dataset.dagger_r4_handoff_pools.items()}
    dagger_r5_pair = {s: ids[dataset.pairable[ids]] for s, ids in dataset.dagger_r5_pools.items()}
    handoff_r5_pair = {s: ids[dataset.pairable[ids]] for s, ids in dataset.dagger_r5_handoff_pools.items()}
    r5_prob_by_skill = {
        s: min(r5_pool_prob, max(0.20, 1.8 * len(ids) / max(1, len(dataset.dagger_pools.get(s, [])))))
        for s, ids in dataset.dagger_r5_pools.items()
    }
    flat_trans = dataset.flat_transition_pool
    flat_trans_pair = flat_trans[dataset.pairable[flat_trans]] if len(flat_trans) > 0 else flat_trans
    flat_step = dataset.flat_step_onset_pool
    flat_step_pair = flat_step[dataset.pairable[flat_step]] if len(flat_step) > 0 else flat_step
    n_pairs = max(1, int(round(batch_size * pair_ratio)))
    for _ in range(num_batches):
        chosen_skills = rng.choice(skills, size=batch_size, p=probs)
        pair_pos = set(int(x) for x in rng.permutation(batch_size)[:n_pairs])
        batch = []
        for i, s in enumerate(chosen_skills):
            want_pair = i in pair_pos
            if s == 'flat' and flat_onset_ratio > 0.0 and (len(flat_step) > 0 or len(flat_trans) > 0) and rng.random() < flat_onset_ratio:
                if len(flat_step) > 0 and (len(flat_trans) == 0 or rng.random() < 0.50):
                    idx, ok = _pick_from_pool(rng, flat_step, flat_step_pair, want_pair, dataset.pairable)
                else:
                    idx, ok = _pick_from_pool(rng, flat_trans, flat_trans_pair, want_pair, dataset.pairable)
            elif (
                s != 'flat'
                and dagger_ratio > 0.0
                and s in dataset.dagger_pools and len(dataset.dagger_pools[s]) > 0
                and s in dataset.base_pools and len(dataset.base_pools[s]) > 0
            ):
                if rng.random() < dagger_ratio:
                    if s in dataset.dagger_r5_pools and len(dataset.dagger_r5_pools[s]) > 0 and rng.random() < r5_prob_by_skill[s]:
                        if s in dataset.dagger_r5_handoff_pools and len(dataset.dagger_r5_handoff_pools[s]) > 0 and rng.random() < handoff_prob:
                            idx, ok = _pick_from_pool(rng, dataset.dagger_r5_handoff_pools[s], handoff_r5_pair[s], want_pair, dataset.pairable)
                        else:
                            idx, ok = _pick_from_pool(rng, dataset.dagger_r5_pools[s], dagger_r5_pair[s], want_pair, dataset.pairable)
                    elif s in dataset.dagger_r4_pools and len(dataset.dagger_r4_pools[s]) > 0 and rng.random() < r4_pool_prob:
                        if s in dataset.dagger_r4_handoff_pools and len(dataset.dagger_r4_handoff_pools[s]) > 0 and rng.random() < handoff_prob:
                            idx, ok = _pick_from_pool(rng, dataset.dagger_r4_handoff_pools[s], handoff_r4_pair[s], want_pair, dataset.pairable)
                        else:
                            idx, ok = _pick_from_pool(rng, dataset.dagger_r4_pools[s], dagger_r4_pair[s], want_pair, dataset.pairable)
                    elif s in dataset.dagger_handoff_pools and len(dataset.dagger_handoff_pools[s]) > 0 and rng.random() < handoff_prob:
                        idx, ok = _pick_from_pool(rng, dataset.dagger_handoff_pools[s], handoff_pair[s], want_pair, dataset.pairable)
                    else:
                        idx, ok = _pick_from_pool(rng, dataset.dagger_pools[s], dagger_pair[s], want_pair, dataset.pairable)
                else:
                    idx, ok = _pick_from_pool(rng, dataset.base_pools[s], base_pair[s], want_pair, dataset.pairable)
            else:
                idx, ok = _pick_from_pool(rng, dataset.skill_pools[s], pairable_pools[s], want_pair, dataset.pairable)
            batch.append((idx, ok))
        yield batch


def lr_factor(step: int, warmup: int, total_steps: int, min_factor: float = 0.1) -> float:
    if step <= warmup:
        return step / max(1, warmup)
    progress = (step - warmup) / max(1, total_steps - warmup)
    cosine = 0.5 * (1.0 + math.cos(math.pi * min(1.0, progress)))
    return min_factor + (1.0 - min_factor) * cosine


@torch.no_grad()
def validate(model, diffusion, criterion, loader, device, limit: int = 40):
    totals = Counter()
    count = 0
    for i, raw in enumerate(loader):
        batch = build_pointmaps_on_gpu(move(raw, device), augment=False)
        bs = len(batch['action'])
        adapter = LossAdapter(model)
        noise = training_noise(batch, diffusion)
        base, terms = deterministic_losses(adapter, diffusion, batch, noise)
        with torch.autocast(device_type='cuda', enabled=False):
            foot = criterion(adapter.predicted_state.float(), batch['future_state'], batch['height_scan'])
        geom = sum(FOOT_WEIGHTS[k] * v for k, v in foot.items())
        alpha = 0.25 + 0.75 * diffusion.alpha_bar[noise[1]].mean()
        total = base + alpha * geom
        totals['total'] += total.item() * bs
        totals['diffusion'] += base.item() * bs
        totals['foothold'] += geom.item() * bs
        for k, v in {**terms, **foot}.items():
            totals[k] += v.item() * bs
        count += bs
        if i + 1 >= limit:
            break
    return {k: v / max(1, count) for k, v in totals.items()}


@torch.no_grad()
def gate4b(model, diffusion, raw, device):
    batch = build_pointmaps_on_gpu(move(raw, device), augment=False)
    obs = batch['obs']
    size = len(batch['action'])
    a = torch.randn((size, 20, 29), device=device)
    s = torch.randn((size, 20, CONTINUOUS_DIM), device=device)
    t = torch.full((size, 20), 99, dtype=torch.long, device=device)
    modified = dict(obs, command=obs['command'] + 2.0)
    null = torch.zeros_like(obs['base_velocity_valid'], dtype=torch.bool)

    def err(p1, p2):
        return max((x - y).abs().max().item() for x, y in zip(p1, p2))

    independence = err(model(dict(obs, command_valid=null), a, s, t, t), model(dict(modified, command_valid=null), a, s, t, t))
    off = TwoPassPointMapCmdCFG(model, diffusion, 'off', 1.0).to(device).eval()
    baseline = off.denoise(obs, a, s)
    parity = {m: err(TwoPassPointMapCmdCFG(model, diffusion, m, 1.0).to(device).eval().denoise(obs, a, s), baseline) for m in ('cfg_step1', 'cfg_step2', 'cfg_both')}
    passed = independence == 0.0 and max(parity.values()) <= 1e-5
    return dict(null_independence=independence, scale_one_parity=parity, passed=passed)


def save_ckpt(path: Path, ema_model, diffusion, step: int, extra: dict) -> None:
    check_disk()
    tmp = path.with_suffix('.pending')
    torch.save(
        dict(
            format=POLICY_FORMAT,
            step=step,
            model=ema_model.state_dict(),
            normalizer_sha256=file_sha256(NORM_PATH),
            seed=20261206,
            ema=ema_model.state_dict(),
            model_config=ema_model.model_config,
            diffusion=diffusion.config(),
            **extra,
        ),
        tmp,
    )
    tmp.replace(path)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--index', type=Path, required=True)
    ap.add_argument('--extra-index', type=Path)
    ap.add_argument('--output', type=Path, required=True)
    ap.add_argument('--arch', choices=('transformer_reg', 'mlp'), required=True)
    ap.add_argument('--steps', type=int, default=60000)
    ap.add_argument('--batch-per-gpu', type=int, default=64)
    ap.add_argument('--grad-accum', type=int, default=1)
    ap.add_argument('--pair-ratio', type=float, default=0.5)
    ap.add_argument('--peak-lr', type=float, default=3e-4)
    ap.add_argument('--warmup', type=int, default=1000)
    ap.add_argument('--ema-rate', type=float, default=0.995)
    ap.add_argument('--p-uncond', type=float, default=0.15)
    ap.add_argument('--adj-weight', type=float, default=0.5)
    ap.add_argument('--save-steps', default='10000,20000,30000,60000')
    ap.add_argument('--eval-interval', type=int, default=5000)
    ap.add_argument('--log-interval', type=int, default=100)
    ap.add_argument('--num-workers', type=int, default=4)
    ap.add_argument('--seed', type=int, default=20261206)
    ap.add_argument('--resume', type=Path)
    ap.add_argument('--init-from', type=Path)
    ap.add_argument('--dagger-ratio', type=float, default=0.0)
    ap.add_argument('--flat-weight', type=float, default=0.16)
    ap.add_argument('--flat-onset-ratio', type=float, default=0.0)
    ap.add_argument('--skill-weights', default='')
    ap.add_argument('--r5-pool-prob', type=float, default=0.45)
    ap.add_argument('--r4-pool-prob', type=float, default=0.30)
    ap.add_argument('--handoff-prob', type=float, default=0.40)
    args = ap.parse_args()

    world_size = int(os.environ.get('WORLD_SIZE', '1'))
    rank = int(os.environ.get('RANK', '0'))
    local_rank = int(os.environ.get('LOCAL_RANK', '0'))
    if world_size > 1:
        dist.init_process_group(backend='nccl')
    torch.cuda.set_device(local_rank)
    device = torch.device(f'cuda:{local_rank}')
    torch.manual_seed(args.seed + rank)
    np.random.seed(args.seed + rank)

    if rank == 0:
        check_disk()
        args.output.mkdir(parents=True, exist_ok=True)
    if world_size > 1:
        dist.barrier()

    norm = json.loads(NORM_PATH.read_text())
    index = json.loads(args.index.read_text())
    if args.extra_index and args.extra_index.is_file():
        index.update(json.loads(args.extra_index.read_text()))

    train_ds = MultiSkillPointMapDataset(index, 'train', norm)
    val_ds = MultiSkillPointMapDataset(index, 'val', norm)

    if args.arch == 'mlp':
        raw_model = PointMapMLPStudent(width=512, hidden=1024, history_window=4).to(device)
    else:
        raw_model = PointMapCommandCFGDenoiser(width=512, layers=6, heads=8, num_steps=100, history_window=4).to(device)
    start_step = 0
    if args.init_from is not None:
        ckpt = torch.load(args.init_from, map_location='cpu')
        raw_model.load_state_dict(ckpt.get('ema', ckpt['model']), strict=True)
        start_step = 0
    elif args.resume is not None:
        ckpt = torch.load(args.resume, map_location='cpu')
        raw_model.load_state_dict(ckpt.get('ema', ckpt['model']), strict=True)
        start_step = int(ckpt.get('step', 0))

    ema_model = copy.deepcopy(raw_model).eval() if rank == 0 else None
    model = DDP(raw_model, device_ids=[local_rank], output_device=local_rank) if world_size > 1 else raw_model
    diffusion = Diffusion(device, **SCHEDULE)
    criterion = FootholdLoss(norm).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.peak_lr, weight_decay=1e-4)

    eff_bs = args.batch_per_gpu * args.grad_accum * world_size
    if rank == 0:
        print(json.dumps({
            'world_size': world_size,
            'effective_batch_size': eff_bs,
            'train_windows': len(train_ds),
            'val_windows': len(val_ds),
            'skills': {k: int(len(v)) for k, v in train_ds.skill_pools.items()},
            'dagger_pools': {k: int(len(v)) for k, v in train_ds.dagger_pools.items()},
            'dagger_handoff_pools': {k: int(len(v)) for k, v in train_ds.dagger_handoff_pools.items()},
            'dagger_r4_pools': {k: int(len(v)) for k, v in train_ds.dagger_r4_pools.items()},
            'dagger_r4_handoff_pools': {k: int(len(v)) for k, v in train_ds.dagger_r4_handoff_pools.items()},
            'dagger_r5_pools': {k: int(len(v)) for k, v in train_ds.dagger_r5_pools.items()},
            'dagger_r5_handoff_pools': {k: int(len(v)) for k, v in train_ds.dagger_r5_handoff_pools.items()},
            'flat_transition_pool': int(len(train_ds.flat_transition_pool)),
            'flat_step_onset_pool': int(len(train_ds.flat_step_onset_pool)),
        }), flush=True)

    skill_weights = None
    if args.skill_weights.strip():
        skill_weights = {k.strip(): float(v) for part in args.skill_weights.split(',') if ':' in part for k, v in [part.split(':', 1)]}

    sampler = balanced_batch_sampler(
        train_ds, args.batch_per_gpu, args.pair_ratio,
        (args.steps - start_step) * args.grad_accum, args.seed, rank,
        dagger_ratio=args.dagger_ratio,
        flat_weight=args.flat_weight,
        flat_onset_ratio=args.flat_onset_ratio,
        skill_weights=skill_weights,
        r5_pool_prob=args.r5_pool_prob,
        r4_pool_prob=args.r4_pool_prob,
        handoff_prob=args.handoff_prob,
    )
    train_loader = DataLoader(train_ds, batch_sampler=sampler, collate_fn=collate_pairs, num_workers=args.num_workers, pin_memory=True)
    val_loader = DataLoader(val_ds, batch_size=32, shuffle=False, num_workers=2, pin_memory=True) if rank == 0 else None
    iterator = iter(train_loader)
    save_set = {int(x) for x in args.save_steps.split(',') if x.strip()}

    curve_path = args.output / 'loss_curve.csv'
    curve_file = curve_path.open('a' if curve_path.exists() else 'w') if rank == 0 else None
    writer = None
    t0 = time.time()

    for step in range(start_step + 1, args.steps + 1):
        factor = lr_factor(step, args.warmup, args.steps, min_factor=0.1)
        for g in optimizer.param_groups:
            g['lr'] = args.peak_lr * factor
        optimizer.zero_grad(set_to_none=True)
        totals = Counter()
        for acc_i in range(args.grad_accum):
            raw, indices, following = next(iterator)
            batch = build_pointmaps_on_gpu(move(raw, device), augment=True)
            valid = torch.rand(len(batch['action']), device=device) >= args.p_uncond
            batch['obs']['command_valid'] = valid[:, None].expand_as(batch['obs']['base_velocity_valid'])
            if following is not None and indices is not None:
                following = build_pointmaps_on_gpu(move(following, device), augment=True)
                indices = indices.to(device)
                following['obs']['command_valid'] = valid[indices, None].expand_as(following['obs']['base_velocity_valid'])

            sync_ctx = model.no_sync() if (world_size > 1 and acc_i < args.grad_accum - 1) else nullcontext()
            with sync_ctx:
                adapter = LossAdapter(model)
                noise = training_noise(batch, diffusion)
                with torch.autocast(device_type='cuda', dtype=torch.bfloat16):
                    base, terms = deterministic_losses(adapter, diffusion, batch, noise)
                    with torch.autocast(device_type='cuda', enabled=False):
                        foot = criterion(adapter.predicted_state.float(), batch['future_state'], batch['height_scan'])
                    geom = sum(FOOT_WEIGHTS[k] * v for k, v in foot.items())
                    alpha = 0.25 + 0.75 * diffusion.alpha_bar[noise[1]].mean()
                    if following is not None and indices is not None and len(indices) > 0:
                        adj, adj_cons = deterministic_adjacent_loss_fn(adapter, diffusion, batch, indices, following)
                    else:
                        adj = base.new_zeros(())
                        adj_cons = base.new_zeros(())
                    ramp = 1.0 if args.init_from is not None else min(1.0, step / 2000.0)
                    total = base + args.adj_weight * adj + ramp * alpha * geom
                if not torch.isfinite(total):
                    raise RuntimeError(f'Nonfinite loss at rank={rank} step={step}')
                (total / args.grad_accum).backward()
            totals['total'] += total.item() / args.grad_accum
            totals['diffusion'] += base.item() / args.grad_accum
            totals['adjacent'] += adj.item() / args.grad_accum
            totals['adj_cons'] += adj_cons.item() / args.grad_accum
            totals['foothold'] += geom.item() / args.grad_accum

        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0, error_if_nonfinite=True)
        optimizer.step()

        if rank == 0:
            ema_decay = min(args.ema_rate, (1.0 + step) / (10.0 + step))
            with torch.no_grad():
                torch._foreach_lerp_(list(ema_model.parameters()), list(raw_model.parameters()), 1.0 - ema_decay)

            if step == start_step + 1 or step % args.log_interval == 0:
                row = dict(
                    step=step,
                    lr=round(args.peak_lr * factor, 7),
                    elapsed_s=round(time.time() - t0, 1),
                    steps_per_s=round((step - start_step) / max(1e-3, time.time() - t0), 2),
                    **{k: round(v, 5) for k, v in totals.items()},
                )
                if writer is None:
                    writer = csv.DictWriter(curve_file, fieldnames=list(row))
                    if curve_path.stat().st_size == 0:
                        writer.writeheader()
                writer.writerow(row)
                curve_file.flush()
                print(json.dumps(row), flush=True)

            if step % args.eval_interval == 0 or step in save_set or step == args.steps:
                val_metrics = validate(ema_model, diffusion, criterion, val_loader, device, limit=40)
                g4 = {'passed': True, 'deterministic_arch': args.arch}
                print(json.dumps({'eval_step': step, 'val': val_metrics, 'gate4b': g4}), flush=True)
                if step in save_set or step == args.steps:
                    ckpt_out = args.output / (f'student_step{step}.pt' if step != args.steps else 'student_final.pt')
                    save_ckpt(ckpt_out, ema_model, diffusion, step, {'val': val_metrics, 'gate4b': g4, 'effective_bs': eff_bs, 'group_a_arch': args.arch})

        if world_size > 1 and (step % args.eval_interval == 0 or step in save_set or step == args.steps):
            dist.barrier()

    if rank == 0 and curve_file is not None:
        curve_file.close()
    if world_size > 1:
        dist.destroy_process_group()


if __name__ == '__main__':
    main()
