"""Shared batched PointMap student runtime + standing probe for Phase 3 eval & DAgger."""
from __future__ import annotations

import bisect
import json
import math
from pathlib import Path
import sys

for _p in (
    '/data/g1_stairs_work/g1_waist_heightmap_20261201/plan_b_pointmap',
    '/data/g1_stairs_work/g1_waist_heightmap_20261201',
    '/data/g1_stairs_work/g1_waist_d455_20261201',
    '/data/g1_stairs_work/g1_reference_continuity_20261121/src',
    '/data/g1_stairs_work/g1_reference_continuity_20261121/eval',
    '/data/g1_stairs_work/g1_head_stairs_20261127',
    '/data/g1_stairs_work/ref_runtime/reference',
):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import numpy as np
import torch

from pointmap_cmdcfg import TwoPassPointMapCmdCFG, load_pointmap_cmdcfg_policy
from pointmap_sparse import SparsePointMapTracker
from policy import ACTION_DIM, CONTINUOUS_DIM, HORIZON
from reference_control import ReferenceControl
from student_adapter import StudentAdapter

NORM_PATH = Path('/data/g1_stairs_work/g1_hardware_dp_20261123/normalizer.json')


class OnlineSparsePointMaps:
    def __init__(self, count: int, dt: float = 0.02):
        self.count = count
        self.trackers = [SparsePointMapTracker(dt=dt) for _ in range(count)]
        self.pose_history = [{} for _ in range(count)]
        self.maps = [np.zeros((4, 4, 54, 96), dtype=np.float32) for _ in range(count)]
        self.ages = [np.zeros(4, dtype=np.float32) for _ in range(count)]
        self.last_latest = [-1] * count

    def record_pose(self, eid: int, tick: int, root_rot, joint_pos, sole_pos_b, sole_vel_b) -> None:
        hist = self.pose_history[eid]
        hist[tick] = self.trackers[eid].record_pose(sole_pos_b, sole_vel_b, root_rot, joint_pos)
        if len(hist) > 250:
            del hist[next(iter(hist))]

    def update(self, eid: int, record: dict, when: float) -> None:
        tracker = self.trackers[eid]
        if record is not None and len(record['depth_available_time']) > 0:
            capture_times = record['depth_time']
            latest = bisect.bisect_right(record['depth_available_time'], when + 1e-7) - 1
            if latest > self.last_latest[eid]:
                captured = float(capture_times[latest])
                cap_tick = int(round(captured / 0.02))
                pose = self.pose_history[eid].get(cap_tick)
                if pose is None or abs(captured - cap_tick * 0.02) > 1e-6 or captured > when + 1e-7:
                    raise RuntimeError(f'Missing causal capture pose: env={eid} tick={cap_tick} time={captured}')
                tracker.add_depth(
                    captured,
                    np.asarray(record['depth'][latest], dtype=np.float32) * 0.001,
                    record['depth_valid'][latest],
                    record['depth_intrinsics'][latest],
                    pose,
                )
                self.last_latest[eid] = latest
        self.maps[eid], self.ages[eid] = tracker.observe(when)


class _PointMapBase(StudentAdapter):
    def __init__(
        self,
        checkpoint: Path,
        online: OnlineSparsePointMaps,
        *,
        count: int,
        device: str = 'cuda:0',
        cfg_mode: str = 'cfg_step2',
        cfg_scale: float = 1.25,
        det_z0: bool = True,
        normalizer: Path = NORM_PATH,
        seed: int = 901,
    ):
        bundle = load_pointmap_cmdcfg_policy(checkpoint, normalizer, device)
        super().__init__(normalizer, checkpoint, None, count=count, device=device, policy_bundle=bundle, seed=seed)
        self.online = online
        self.det_z0 = bool(det_z0)
        self.sampler = TwoPassPointMapCmdCFG(self.model, self.diffusion, cfg_mode, cfg_scale).to(self.device).eval()
        self.info.update(command_cfg_mode=cfg_mode, command_cfg_scale=cfg_scale, det_z0=self.det_z0)

    def observation(self, bank, now):
        obs = super().observation(bank, now)
        if obs is None:
            return None
        clean = {k: obs[k] for k in ('state', 'base_velocity_valid', 'command')}
        clean['pointmap'] = torch.as_tensor(np.stack(self.online.maps, axis=0), device=self.device)
        clean['depth_age'] = torch.as_tensor(np.stack(self.online.ages, axis=0), device=self.device)
        return clean

    @torch.no_grad()
    def plan(self, obs, command, anchor_delta, diagnostic):
        shape_a = (self.count, HORIZON, ACTION_DIM)
        shape_s = (self.count, HORIZON, CONTINUOUS_DIM)
        if self.det_z0:
            za = torch.zeros(shape_a, device=self.device)
            zs = torch.zeros(shape_s, device=self.device)
        else:
            za = torch.randn(shape_a, device=self.device, generator=self.generator)
            zs = torch.randn(shape_s, device=self.device, generator=self.generator)
        action, state = self.sampler.denoise(obs, za, zs)
        if not torch.isfinite(action).all() or not torch.isfinite(state).all():
            raise RuntimeError('Nonfinite PointMap trajectory')
        diagnostic['raw_prediction_costs'] = []
        return action, None


W_MOVE = 0.75
W_STOP = 0.25


class PointMapStudentAdapter(ReferenceControl, _PointMapBase):
    """Batched 50 Hz PointMap student matching 500 Hz paper/real-G1 temporal action fusion."""

    def __init__(self, *args, use_fusion: bool = True, **kwargs):
        super().__init__(*args, **kwargs)
        self.use_fusion = bool(use_fusion)

    def plan(self, obs, command, anchor_delta, diagnostic):
        sample, buffer = _PointMapBase.plan(self, obs, command, anchor_delta, diagnostic)
        current = sample[:, :4].clone()
        if self.use_fusion and self.previous_plan_time is not None and abs(self.now - self.previous_plan_time - 0.02) < 1e-5:
            delta = np.abs(command - self.previous_command).max(axis=1)
            moving = np.abs(command).max(axis=1) >= 0.01
            continuity = np.clip(1.0 - delta / 0.1, 0.0, 1.0)
            weight = torch.as_tensor(
                np.where(moving, 1.0 - W_MOVE, 1.0 - W_STOP) * continuity,
                dtype=current.dtype,
                device=self.device,
            )
            current[:, :3] = current[:, :3].lerp(self.previous_plan[:, 1:], weight[:, None, None])
        self.previous_plan = current
        self.previous_command = command.copy()
        self.previous_plan_time = self.now
        return current, buffer


@torch.inference_mode()
def run_standing_probe(checkpoint: Path, val_h5: Path, device: str = 'cuda:0', cfg_scale: float = 1.25, cfg_mode: str = 'cfg_step2') -> dict:
    """Offline standing command-CFG breakaway & null-independence probe on a flat validation episode."""
    import h5py
    from pointmap_sparse import align_torch, heading_rotation_torch, project_capture_torch, select_sparse_indices

    norm = json.loads(NORM_PATH.read_text())
    fields = norm['fields']
    model, diff, _ = load_pointmap_cmdcfg_policy(checkpoint, NORM_PATH, device)
    model.eval()
    mean_s = np.asarray(fields['state']['mean'], np.float32)
    std_s = np.asarray(fields['state']['std'], np.float32)
    mean_c = np.asarray(fields['command']['mean'], np.float32)[:3]
    std_c = np.asarray(fields['command']['std'], np.float32)[:3]
    mean_a = torch.as_tensor(fields['action']['mean'], device=device, dtype=torch.float32)
    std_a = torch.as_tensor(fields['action']['std'], device=device, dtype=torch.float32)

    with h5py.File(val_h5, 'r') as ep:
        cmds = ep['command'][:, :3]
        onset = int(np.flatnonzero(np.any(cmds != 0.0, axis=1))[0])
        tick = max(12, onset - 15)
        h_sl = slice(tick - 9, tick + 1)
        state_raw = ep['state'][h_sl].astype(np.float32).copy()
        state_raw[:, 61:64] = 0.0
        state_hist = (state_raw - mean_s) / std_s
        upper_ref = np.zeros((10, 15), dtype=np.float32)
        upper_ref[:, :-1] = ep['ref_upper_dof'][h_sl].astype(np.float32)
        upper_ref[:, -1] = 1.0
        root = ep['root_pos'][:, :2].astype(np.float64)
        distance = np.r_[0.0, np.cumsum(np.linalg.norm(np.diff(root, axis=0), axis=1))]
        times = ep['depth_time'][:].astype(np.float64)
        avail = ep['depth_available_time'][:].astype(np.float64)
        when = float(ep['time'][tick])
        latest = int(np.minimum(np.searchsorted(avail, when + 1e-7, 'right'), np.searchsorted(times, when + 1e-7, 'right')) - 1)
        cap_ticks = np.clip(np.rint(times / 0.02).astype(np.int64), 0, len(distance) - 1)
        sel = select_sparse_indices(distance[cap_ticks], times, latest)
        unique, inv = np.unique(sel, return_inverse=True)
        ct_u, p_inv = np.unique(cap_ticks[unique], return_inverse=True)
        p_idx = p_inv[inv]
        depth_m = torch.as_tensor(ep['depth'][unique][inv].astype(np.float32) * 0.001, device=device)[None]
        d_valid = torch.as_tensor(ep['depth_valid'][unique][inv], device=device)[None]
        d_K = torch.as_tensor(ep['depth_intrinsics'][unique][inv].astype(np.float32), device=device)[None]
        cap_pos = torch.as_tensor(ep['root_pos'][ct_u][p_idx].astype(np.float32), device=device)[None]
        cap_quat = torch.as_tensor(ep['root_rot'][ct_u][p_idx].astype(np.float32), device=device)[None]
        cap_q3 = torch.as_tensor(ep['joint_pos'][ct_u, 12:15][p_idx].astype(np.float32), device=device)[None]
        pos = torch.as_tensor(ep['root_pos'][tick].astype(np.float32), device=device)[None]
        quat = torch.as_tensor(ep['root_rot'][tick].astype(np.float32), device=device)[None]
        sole = torch.as_tensor(ep['foot_sole_pos'][tick].astype(np.float32), device=device)[None]
        ages = torch.as_tensor(np.clip(when - times[sel], 0.0, 1.5).astype(np.float32), device=device)[None]

    capture = project_capture_torch(depth_m, d_valid, d_K, cap_quat, cap_q3)
    cap_yaw, _ = heading_rotation_torch(cap_quat)
    yaw, rot = heading_rotation_torch(quat)
    floor = (sole * rot[:, None, 2, :]).sum(-1).min(-1).values
    pm = align_torch(capture, cap_pos, cap_yaw, pos, yaw, floor, None)

    base_obs = dict(
        state=torch.as_tensor(state_hist, device=device)[None],
        base_velocity_valid=torch.zeros((1, 10), dtype=torch.bool, device=device),
        upper_reference=torch.as_tensor(upper_ref, device=device)[None],
        pointmap=pm,
        depth_age=ages,
    )

    def make_cmd(vx):
        c = np.broadcast_to(np.array([[vx, 0.0, 0.0]], np.float32), (10, 3))
        cn = (c - mean_c) / std_c
        return dict(base_obs, command=torch.as_tensor(cn, device=device)[None])

    za = torch.zeros((1, HORIZON, ACTION_DIM), device=device)
    zs = torch.zeros((1, HORIZON, CONTINUOUS_DIM), device=device)
    eff_scale = 1.0 if cfg_mode == 'off' else cfg_scale
    sampler = TwoPassPointMapCmdCFG(model, diff, cfg_mode, eff_scale).to(device).eval()

    def act_vec(vx):
        a, _ = sampler.denoise(make_cmd(vx), za, zs)
        return (a[0, 0] * std_a + mean_a).cpu().numpy()

    a0, a35, a50 = act_vec(0.0), act_vec(0.35), act_vec(0.50)
    b35 = float(np.linalg.norm(a35 - a0))
    b50 = float(np.linalg.norm(a50 - a0))

    if cfg_mode == 'off':
        null_indep = None
        parity = 0.0
        passed = (b35 >= 0.08) and (b50 >= 0.12)
    else:
        # Null independence check
        t_hi = torch.full((1, 20), 99, dtype=torch.long, device=device)
        null_v = torch.zeros((1, 10), dtype=torch.bool, device=device)
        o0 = dict(make_cmd(0.0), command_valid=null_v)
        o5 = dict(make_cmd(0.50), command_valid=null_v)
        p0 = model(o0, za, zs, t_hi, t_hi)
        p5 = model(o5, za, zs, t_hi, t_hi)
        null_indep = max((x - y).abs().max().item() for x, y in zip(p0, p5))

        off = TwoPassPointMapCmdCFG(model, diff, 'off', 1.0).to(device).eval()
        s1_on = TwoPassPointMapCmdCFG(model, diff, 'cfg_step2', 1.0).to(device).eval()
        parity = float((off.denoise(make_cmd(0.35), za, zs)[0] - s1_on.denoise(make_cmd(0.35), za, zs)[0]).abs().max().item())
        passed = (b35 >= 0.08) and (b50 >= 0.12) and (null_indep == 0.0) and (parity <= 1e-5)
    return dict(passed=passed, cfg_mode=cfg_mode, breakaway_035_rad=round(b35, 4), breakaway_050_rad=round(b50, 4), null_independence=null_indep, scale_one_parity=parity)
