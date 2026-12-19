"""Pure-PyTorch HDF5 dataset & pointmap builder for Stage 3 distillation (zero isaacgym imports)."""
from __future__ import annotations

from bisect import bisect_right
from collections import OrderedDict, defaultdict
import math
from pathlib import Path
import shutil
import sys

for _p in (
    '/data/g1_stairs_work/sim2real_dr_20261215/scripts',
    '/data/g1_stairs_work/multiskill_20261206/scripts',
    '/data/g1_stairs_work/g1_waist_heightmap_20261201/plan_b_pointmap',
    '/data/g1_stairs_work/g1_waist_heightmap_20261201',
    '/data/g1_stairs_work/g1_waist_d455_20261201',
    '/data/g1_stairs_work/ref_runtime/reference',
):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import h5py
import numpy as np
import torch
from torch.utils.data import Dataset, default_collate

from dr_keyframe_utils import (
    KEYFRAME_MAX_AGE_S,
    compute_episode_sparse_keyframes,
    select_sparse_indices_max_age,
)
from pointmap_sparse import align_torch, heading_rotation_torch, project_capture_torch
from teacher_recording_v2.recording_math import quaternion_matrix, rotation_6d

NORM_PATH = Path('/data/g1_stairs_work/g1_hardware_dp_20261123/normalizer.json')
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
    return np.concatenate([
        body_pos.reshape(horizon, 90),
        body_vel.reshape(horizon, 90),
        root_pos,
        rotation_6d(root_rot),
        root_omega,
        f['foot_contact'][start:stop],
        rotation_6d(foot_local).reshape(horizon, 12),
    ], axis=1).astype(np.float32)


def canonical_skill(terrain: str) -> str:
    if terrain in ('low_platforms', 'low_platforms_single'):
        return 'low_platforms'
    return terrain


_EXPLICIT_REPLAY_SOURCES = frozenset({
    'replay',
    'dagger',
    'teacher',
    'flat_step_onset',
    'flat_lateral_turn',
    'phase2_raw',
})


def is_dr_episode_row(row: dict) -> bool:
    """Classify DR vs replay provenance from explicit `source` and `_from_dr_index` (never path substrings)."""
    src = str(row.get('source', '')).strip()
    from_dr = row.get('_from_dr_index', None)
    src_is_dr = bool(src) and (src == 'dr' or src.startswith('dr_'))
    src_is_replay = bool(src) and (src in _EXPLICIT_REPLAY_SOURCES or src.startswith('replay_'))

    if from_dr is True and src_is_replay:
        raise ValueError(f'Conflicting source provenance: _from_dr_index=True with replay source={src!r}')
    if from_dr is False and src_is_dr:
        raise ValueError(f'Conflicting source provenance: _from_dr_index=False with DR source={src!r}')

    if from_dr is not None:
        return bool(from_dr)
    if src_is_dr:
        return True
    if src_is_replay:
        return False
    raise ValueError(f'Cannot classify DR vs replay without _from_dr_index or explicit source: {row!r}')


class BoundedMultiSkillPointMapDataset(Dataset):
    """Multi-skill HDF5 dataset using KEYFRAME_MAX_AGE_S=(1.50, 1.00, 0.50, 0.0) without isaacgym."""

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
                times = ep['depth_time'][:].astype(np.float64)
                available = ep['depth_available_time'][:].astype(np.float64)
                when_full = ep['time'][:].astype(np.float64)
                ep_dt = float(ep.attrs.get('control_dt', 0.02))
                sparse_out = compute_episode_sparse_keyframes(
                    ep['root_pos'][:],
                    when_full,
                    times,
                    available,
                    ep_dt,
                    KEYFRAME_MAX_AGE_S,
                    anchors=anchors,
                    use_online_history_buffer=True,
                )
                selected = sparse_out['selected']
                cap_ticks = sparse_out['cap_ticks']
                distance = sparse_out['distance']
                clocks = sparse_out['clocks']
                if 'sparse_keyframe_indices' in ep:
                    recorded_sel = ep['sparse_keyframe_indices'][:][anchors].astype(np.int64)
                    if not np.array_equal(selected, recorded_sel):
                        raise AssertionError(f'Keyframe ID parity mismatch in {path}')
                ages = clocks['model_depth_age_s'].astype(np.float32)
                raw_consumption_ages = clocks['consumption_age_s'].astype(np.float32)
                capture_spans = clocks['capture_span_s'].astype(np.float32)
                latest_transport_lat = clocks['latest_transport_latency_s'].astype(np.float32)
                cmds = ep['command'][:, :3].astype(np.float32)
                if 'student_executed' in ep:
                    se = ep['student_executed'][:] > 0
                    handoff = np.array([bool(se[max(0, int(t) - 15) : int(t)].any()) for t in anchors], dtype=bool)
                else:
                    handoff = np.zeros(len(anchors), dtype=bool)

            self.episodes.append(row)
            self.anchors.append(anchors)
            self.counts.append(len(anchors))
            self.sparse.append((selected, cap_ticks, distance, ages, cmds, raw_consumption_ages, capture_spans, latest_transport_lat))
            self.skills.append(canonical_skill(row['terrain']))
            self.handoff_masks.append(handoff)

        self.ends = np.cumsum(self.counts).tolist() if self.counts else []
        self.total = int(self.ends[-1]) if self.ends else 0
        self._h5 = None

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
        for row, skill, anchors, sparse_ep, handoff, end in zip(
            self.episodes, self.skills, self.anchors, self.sparse, self.handoff_masks, self.ends
        ):
            cmds = sparse_ep[4]
            ids = np.arange(start, end, dtype=np.int64)
            self.skill_pools[skill].append(ids)
            is_dr = is_dr_episode_row(row)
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
            if not is_dr:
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
                    if is_flat_step:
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
        selection, ticks, distance, ages, _, raw_consumption_ages, capture_spans, latest_transport_lat = self.sparse[eid]
        ep = self._get_h5(row['h5_path'])

        h_sl = slice(anchor - 9, anchor + 1)
        a_sl = slice(anchor, anchor + 20)
        state_raw = ep['state'][h_sl].astype(np.float32).copy()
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
            depth_clock=dict(
                consumption_age_s=torch.from_numpy(raw_consumption_ages[local]),
                capture_span_s=torch.from_numpy(capture_spans[local]),
                latest_transport_latency_s=torch.tensor(float(latest_transport_lat[local]), dtype=torch.float32),
                model_depth_age_s=torch.from_numpy(ages[local]),
            ),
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
