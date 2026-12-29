#!/usr/bin/env python3
"""Unified batched IsaacGym simulation engine for RSS 2027 Stage 2 evaluations.

Supports four auditable, deterministic, batched (num_envs=20..30) modes:
  1. w1w2      : 30 held-out geometries x 4 init seeds, 2x2 timing factorial
                 (Live30Hz/Vis200ms x Replan50Hz/Chunk200ms) + BlendOff +
                 Sparse NoReproj + Sparse OdomDrift + per-tick target-source audit.
  2. w3w4      : 60 matched simulator snapshots (20 held-out geometries x 3 phases:
                 approach, swing_init, first_tread_support) x {OrigChunk,
                 NominalReplay, Fresh50Hz} x {Undisturbed, Disturbed} -> DiD D.
  3. w6_starts : 30 unseen flat command-onset scenarios measuring exact first
                 completed step (liftoff + >=100ms touchdown, 2.0s censor) and
                 failed-start frequency across 3-seed H2 encoder variants.
  4. w6_stairs : 30 held-out geometries for 3-seed matched-aux regression (#8)
                 and shared-trajectory step-1 vs window-20 recovery (#10).

Python 3.8 compatible. Never modifies archived Stage 1 assets.
"""
from __future__ import annotations

import argparse
from collections import deque
import copy
from dataclasses import replace
import hashlib
import json
import math
import os
from pathlib import Path
import random
import sys
import tempfile
import time
import types

DATA = Path("/data/g1_stairs_work")
REF_ROOT = DATA / "g1_reference_continuity_20261121"
HEAD_DIR = DATA / "g1_head_stairs_20261127"
WAIST_DIR = DATA / "g1_waist_d455_20261201"
PM_DIR = DATA / "g1_waist_heightmap_20261201" / "plan_b_pointmap"
WAVE2_DIR = DATA / "g1_waist_heightmap_20261201" / "rss2027_waist_wave2"
for p in (
    REF_ROOT / "reference" / "teacher_screening",
    REF_ROOT / "reference" / "teacher_recording_v2",
    REF_ROOT / "src",
    REF_ROOT / "eval",
    REF_ROOT / "train",
    HEAD_DIR,
    WAIST_DIR,
    PM_DIR,
    WAVE2_DIR,
):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

import screen_teachers as core  # IsaacGym precedes torch
import isaacgym  # noqa: F401
import numpy as np
import torch
import warp as wp

from checkpoint_io import file_sha256
from cmdcfg_v3 import CommandCFGDenoiserV2, TwoPassCmdCFGv3, load_cmdcfg_v3_policy
from pointmap_cmdcfg import TwoPassPointMapCmdCFG, load_pointmap_cmdcfg_policy
from pointmap_sparse import SparsePointMapTracker
from policy import ACTION_DIM, CONTINUOUS_DIM
from recording_math import URDFFK, ContactVelocityEstimator, quaternion_matrix, rotate
from recording_sensors import Contacts, DepthBank
from waist_camera import CAMERA, CAMERA_POSE_SHA, D455_FOV_54x96, HFOV, mask_d455, patch_d455_depth_bank
import baseline_models as bm
import eval_v8_cmdcfg_paper as paper

NORM_PATH = DATA / "g1_hardware_dp_20261123" / "normalizer.json"
POSE_PATH = REF_ROOT / "reference_pose.json"
CMD_PATH = WAIST_DIR / "forward_stand_command.json"
URDF_PATH = DATA / "ref_runtime/thirdparty/holosoma/src/holosoma/holosoma/data/robots/g1/g1_29dof_rev_1_0.urdf"
WAIST_V2_CKPT = WAIST_DIR / "waist_v2_cmdcfg_weights" / "student_final.pt"
WAIST_V2_MAN = WAIST_DIR / "waist_v2_cmdcfg_weights" / "training_manifest.json"
PM3D_R2_CKPT = PM_DIR / "weights_sparse_dagger_r2" / "student_final.pt"
PM3D_R2_MAN = PM_DIR / "weights_sparse_dagger_r2" / "training_manifest.json"

DT = 0.02
PHYSICS_DT = 0.002
SUBSTEPS = 10
RATE = float(paper.RATE)
ARM = float(paper.ARM)
W_MOVE = float(paper.W_MOVE)
W_STOP = float(paper.W_STOP)
EPS = 1e-7


@wp.kernel
def ground_depth_kernel(mesh: wp.uint64, points: wp.array(dtype=wp.vec3), out: wp.array(dtype=float)):
    i = wp.tid()
    t = float(0)
    u = float(0)
    v = float(0)
    sign = float(0)
    normal = wp.vec3()
    face = int(0)
    out[i] = 999.0
    if wp.mesh_query_ray(mesh, points[i], wp.vec3(0.0, 0.0, -1.0), 3.0, t, u, v, sign, normal, face):
        out[i] = t


def npcopy(v):
    return v.detach().cpu().numpy().copy()


def digest_array(arr):
    return hashlib.sha256(np.ascontiguousarray(arr).tobytes()).hexdigest()


def set_deterministic(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False


def load_policy_any(frontend, ckpt_path=None, cfg_mode=None, cfg_scale=None, device="cuda:0", normalizer_path=None):
    """Load dense waist_v2, sparse pm3d_r2, unified R8-v3 PointMap, Wave-2, or Stage-2 W6 checkpoint."""
    norm_p = Path(normalizer_path) if normalizer_path else NORM_PATH
    stats = json.loads(norm_p.read_text())["fields"]
    if frontend == "sparse":
        ckpt = Path(ckpt_path) if ckpt_path else PM3D_R2_CKPT
        man = ckpt.parent / "training_manifest.json"
        man_arg = man if man.is_file() else None
        model, diffusion, info = load_pointmap_cmdcfg_policy(ckpt, norm_p, device, man_arg)
        mode = cfg_mode or "cfg_step2"
        scale = 1.25 if cfg_scale is None else float(cfg_scale)
        sampler = TwoPassPointMapCmdCFG(model, diffusion, mode, scale).to(device).eval()
        return dict(
            frontend="sparse",
            model=model,
            diffusion=diffusion,
            sampler=sampler,
            stats=stats,
            info=info,
            ckpt_sha256=file_sha256(ckpt),
            normalizer_sha256=file_sha256(norm_p),
            recipe=ckpt.stem,
            det_z0=True,
            cfg_mode=mode,
            cfg_scale=scale,
        )

    # Dense frontend (waist_v2, Wave-2 baselines, or Stage-2 W6 checkpoints)
    ckpt = Path(ckpt_path) if ckpt_path else WAIST_V2_CKPT
    raw = torch.load(ckpt, map_location="cpu", weights_only=True)
    fmt = raw.get("format", "")
    man = ckpt.parent / "training_manifest.json"
    if fmt == "rss_stage2_w6_v1":
        recipe = raw["recipe"]
        cfg = dict(raw["model_config"])
        cfg.pop("experiment_model", None)
        if recipe == "shared_null":
            model = bm.SharedProprioDenoiser(learned_null=True, **cfg)
        elif recipe == "zero_fill":
            model = bm.SharedProprioDenoiser(learned_null=False, **cfg)
        else:
            model = CommandCFGDenoiserV2(**cfg)
        model.load_state_dict(raw["ema"], strict=True)
        model.to(device).eval().requires_grad_(False)
        sched = raw["diffusion"] or {"schedule": bm.DIFFUSION_SCHEDULE, "num_steps": 100}
        diffusion = bm.Diffusion(torch.device(device), **sched)
        mode = "off" if cfg_mode is None else cfg_mode
        scale = 1.0 if cfg_scale is None else float(cfg_scale)
        if recipe == "det_reg_matched_aux":
            sampler = MatchedAuxDetSampler(model).to(device).eval()
        else:
            sampler = TwoPassCmdCFGv3(model, diffusion, mode, scale).to(device).eval()
        return dict(
            frontend="dense",
            model=model,
            diffusion=diffusion,
            sampler=sampler,
            stats=stats,
            info=dict(step=raw["step"], seed=raw["seed"], recipe=recipe),
            ckpt_sha256=file_sha256(ckpt),
            recipe=recipe,
            det_z0=True,
            cfg_mode=mode,
            cfg_scale=scale,
        )
    elif fmt == bm.FORMAT:
        model, diffusion, info = bm.load_baseline(ckpt, NORM_PATH, device, man)
        mode = "off" if cfg_mode is None else cfg_mode
        scale = 1.0 if cfg_scale is None else float(cfg_scale)
        sampler = bm.sampler_for(model, diffusion, mode, scale).to(device).eval()
        return dict(
            frontend="dense",
            model=model,
            diffusion=diffusion,
            sampler=sampler,
            stats=stats,
            info=info,
            ckpt_sha256=file_sha256(ckpt),
            recipe=info.get("experiment_model", "wave2_baseline"),
            det_z0=True,
            cfg_mode=mode,
            cfg_scale=scale,
        )
    else:
        model, diffusion, info = load_cmdcfg_v3_policy(ckpt, NORM_PATH, device, man)
        mode = "cfg_step2" if cfg_mode is None else cfg_mode
        scale = 1.2 if cfg_scale is None else float(cfg_scale)
        sampler = TwoPassCmdCFGv3(model, diffusion, mode, scale).to(device).eval()
        return dict(
            frontend="dense",
            model=model,
            diffusion=diffusion,
            sampler=sampler,
            stats=stats,
            info=info,
            ckpt_sha256=file_sha256(ckpt),
            recipe="waist_v2",
            det_z0=True,
            cfg_mode=mode,
            cfg_scale=scale,
        )


class MatchedAuxDetSampler(torch.nn.Module):
    """Single deterministic forward pass at (z=0, t=49) matching det_reg_matched_aux training."""
    def __init__(self, model):
        super().__init__()
        self.model = model

    def denoise(self, obs, noise_action=None, noise_state=None):
        obs = dict(obs, depth=torch.where(obs["depth_valid"] > 0.5, obs["depth"], 1.0))
        obs.pop("command_valid", None)
        B = obs["state"].shape[0]
        device = obs["state"].device
        dtype = obs["state"].dtype
        T = 20
        za = torch.zeros((B, T, ACTION_DIM), device=device, dtype=dtype)
        zs = torch.zeros((B, T, CONTINUOUS_DIM), device=device, dtype=dtype)
        t_mid = torch.full((B, T), 49, dtype=torch.long, device=device)
        action, state, _ = self.model(obs, za, zs, t_mid, t_mid)
        return action, state


class BatchedPolicyController:
    """Batched (N envs) controller supporting exact W1-W2 timing/reproj/blend audit & W3-W4 snapshots."""
    def __init__(self, bundle, count, pose, seed=901,
                 refresh_ticks=1, commit_ticks=1, blend=True,
                 sparse_reproj=True, odom_drift_m=0.0):
        self.bundle = bundle
        self.frontend = bundle["frontend"]
        self.sampler = bundle["sampler"]
        self.stats = bundle["stats"]
        self.count = count
        self.device = torch.device("cuda:0")
        self.pose = np.asarray(pose, dtype=np.float32)
        self.refresh_ticks = int(refresh_ticks)
        self.commit_ticks = int(commit_ticks)
        self.blend = bool(blend)
        self.sparse_reproj = bool(sparse_reproj)
        self.odom_drift_m = float(odom_drift_m)
        self.seed = int(seed)

        self.state_mean = np.asarray(self.stats["state"]["mean"], dtype=np.float32)
        self.state_std = np.asarray(self.stats["state"]["std"], dtype=np.float32)
        self.cmd_mean = np.asarray(self.stats["command"]["mean"], dtype=np.float32)[:3]
        self.cmd_std = np.asarray(self.stats["command"]["std"], dtype=np.float32)[:3]
        self.act_mean = np.asarray(self.stats["action"]["mean"], dtype=np.float32)
        self.act_std = np.asarray(self.stats["action"]["std"], dtype=np.float32)
        self.reset_state()

    def reset_state(self):
        self.state_hist = deque(maxlen=10)
        self.cmd_hist = deque(maxlen=10)
        self.vel_valid_hist = deque(maxlen=10)
        self.ready = False
        self.prev_plan = None          # (N, 4, 29) decoded absolute joint targets (Wait: normalized or rad? We keep normalized!)
        self.prev_plan_tick = None
        self.prev_cmd = None
        self.current_plan = None       # (N, 20, 29) normalized actions
        self.current_plan_id = -1
        self.current_plan_start_tick = -1
        self.plan_calls = 0
        self.dense_cached_sel = None
        self.dense_last_refresh_tick = -1
        self.sparse_trackers = [SparsePointMapTracker(dt=DT) for _ in range(self.count)]
        self.sparse_pose_hist = [{} for _ in range(self.count)]
        self.sparse_last_latest = [-1] * self.count
        self.sparse_cached_maps = np.zeros((self.count, 4, 4, 54, 96), dtype=np.float32)
        self.sparse_cached_ages = np.zeros((self.count, 4), dtype=np.float32)
        self.sparse_last_refresh_tick = -1
        self.drift_rng = np.random.default_rng(self.seed + 7777)
        self.audit_log = []            # per-tick audit records
        self.unintended_revisions = 0

    def snapshot_state(self):
        return copy.deepcopy(dict(
            state_hist=list(self.state_hist),
            cmd_hist=list(self.cmd_hist),
            vel_valid_hist=list(self.vel_valid_hist),
            ready=self.ready,
            prev_plan=None if self.prev_plan is None else self.prev_plan.clone(),
            prev_plan_tick=self.prev_plan_tick,
            prev_cmd=None if self.prev_cmd is None else self.prev_cmd.copy(),
            current_plan=None if self.current_plan is None else self.current_plan.clone(),
            current_plan_id=self.current_plan_id,
            current_plan_start_tick=self.current_plan_start_tick,
            plan_calls=self.plan_calls,
            dense_cached_sel=copy.deepcopy(self.dense_cached_sel),
            dense_last_refresh_tick=self.dense_last_refresh_tick,
            sparse_trackers=copy.deepcopy(self.sparse_trackers),
            sparse_pose_hist=copy.deepcopy(self.sparse_pose_hist),
            sparse_last_latest=list(self.sparse_last_latest),
            sparse_cached_maps=self.sparse_cached_maps.copy(),
            sparse_cached_ages=self.sparse_cached_ages.copy(),
            sparse_last_refresh_tick=self.sparse_last_refresh_tick,
        ))

    def restore_state(self, snap):
        s = copy.deepcopy(snap)
        self.state_hist = deque(s["state_hist"], maxlen=10)
        self.cmd_hist = deque(s["cmd_hist"], maxlen=10)
        self.vel_valid_hist = deque(s["vel_valid_hist"], maxlen=10)
        self.ready = s["ready"]
        self.prev_plan = s["prev_plan"]
        self.prev_plan_tick = s["prev_plan_tick"]
        self.prev_cmd = s["prev_cmd"]
        self.current_plan = s["current_plan"]
        self.current_plan_id = s["current_plan_id"]
        self.current_plan_start_tick = s["current_plan_start_tick"]
        self.plan_calls = s["plan_calls"]
        self.dense_cached_sel = s["dense_cached_sel"]
        self.dense_last_refresh_tick = s["dense_last_refresh_tick"]
        self.sparse_trackers = s["sparse_trackers"]
        self.sparse_pose_hist = s["sparse_pose_hist"]
        self.sparse_last_latest = s["sparse_last_latest"]
        self.sparse_cached_maps = s["sparse_cached_maps"]
        self.sparse_cached_ages = s["sparse_cached_ages"]
        self.sparse_last_refresh_tick = s["sparse_last_refresh_tick"]

    def record_sparse_pose(self, tick, root_rot, joint_pos, sole_pos_b, sole_vel_b, live):
        if self.frontend != "sparse":
            return
        for eid in range(self.count):
            if not live[eid]:
                continue
            hist = self.sparse_pose_hist[eid]
            hist[tick] = self.sparse_trackers[eid].record_pose(
                sole_pos_b[eid], sole_vel_b[eid], root_rot[eid], joint_pos[eid]
            )
            if len(hist) > 250:
                del hist[next(iter(hist))]

    def _select_dense(self, bank, tick, when):
        do_refresh = (self.refresh_ticks == 1) or (self.dense_cached_sel is None) or (tick % self.refresh_ticks == 0)
        if do_refresh:
            sels = []
            for eid in range(self.count):
                idx, ages, newest = bank.select(eid, when)
                if np.any(idx < 0):
                    rec = bank.data[eid]
                    import bisect
                    upto = bisect.bisect_right(rec["depth_available_time"], when + EPS)
                    if upto >= 4:
                        recent = np.arange(upto - 4, upto, dtype=np.int32)
                        captured = np.asarray(rec["depth_time"], dtype=np.float64)[recent]
                        ages = (when - captured).astype(np.float32)
                        idx = recent
                        newest = float(ages[-1])
                sels.append((idx, ages, newest))
            if all(not np.any(idx < 0) for idx, _, _ in sels):
                self.dense_cached_sel = sels
                self.dense_last_refresh_tick = tick
        return self.dense_cached_sel

    def _update_sparse(self, bank, tick, when, live):
        import bisect
        do_refresh = (self.refresh_ticks == 1) or (self.sparse_last_refresh_tick < 0) or (tick % self.refresh_ticks == 0)
        for eid in range(self.count):
            if not live[eid]:
                continue
            tracker = self.sparse_trackers[eid]
            if do_refresh:
                rec = bank.data[eid]
                upto = bisect.bisect_right(rec["depth_available_time"], when + EPS)
                latest = upto - 1
                if latest > self.sparse_last_latest[eid] and latest >= 0:
                    captured = float(rec["depth_time"][latest])
                    ctick = int(round(captured / DT))
                    pose = self.sparse_pose_hist[eid].get(ctick)
                    if pose is None and self.sparse_pose_hist[eid]:
                        nearest = min(self.sparse_pose_hist[eid].keys(), key=lambda k: abs(k - ctick))
                        pose = self.sparse_pose_hist[eid][nearest]
                    if pose is not None:
                        tracker.add_depth(
                            captured,
                            np.asarray(rec["depth"][latest], dtype=np.float32) * 0.001,
                            rec["depth_valid"][latest],
                            rec["depth_intrinsics"][latest],
                            pose,
                        )
                        self.sparse_last_latest[eid] = latest
            if self.sparse_reproj or do_refresh:
                # Optional controlled odometry drift sensitivity test during 200ms hold (#4).
                orig_pos, orig_yaw = None, None
                if self.odom_drift_m > 0.0 and not do_refresh and self.sparse_last_refresh_tick >= 0:
                    frac = min(1.0, float(tick - self.sparse_last_refresh_tick) / max(1, self.refresh_ticks))
                    orig_pos = tracker.pos_o.copy()
                    orig_yaw = float(tracker.yaw_o)
                    tracker.pos_o = orig_pos + np.array([self.odom_drift_m * frac, 0.5 * self.odom_drift_m * frac, 0.0], dtype=np.float64)
                    tracker.yaw_o = orig_yaw + math.radians(3.0 * frac)
                m, a = tracker.observe(when)
                if orig_pos is not None:
                    tracker.pos_o = orig_pos
                    tracker.yaw_o = orig_yaw
                self.sparse_cached_maps[eid] = m
                self.sparse_cached_ages[eid] = a
            # If not sparse_reproj and not do_refresh: keep frozen maps & ages from last refresh!
        if do_refresh:
            self.sparse_last_refresh_tick = tick
        return self.sparse_cached_maps, self.sparse_cached_ages

    def build_obs(self, bank, tick, when, live):
        if len(self.state_hist) < 10:
            return None
        state = np.stack(self.state_hist, axis=1).astype(np.float32)
        valid = np.stack(self.vel_valid_hist, axis=1).astype(bool)
        state[~valid, 61:64] = 0.0
        cmd = np.stack(self.cmd_hist, axis=1).astype(np.float32)
        upper_ref = np.broadcast_to(np.r_[self.pose, 1.0].astype(np.float32), (self.count, 10, 15)).copy()
        obs_np = dict(
            state=(state - self.state_mean) / self.state_std,
            base_velocity_valid=valid,
            command=(cmd - self.cmd_mean) / self.cmd_std,
            upper_reference=upper_ref,
        )
        if self.frontend == "dense":
            sels = self._select_dense(bank, tick, when)
            if sels is None:
                return None
            depth, mask, ages = [], [], []
            for eid, (idx, age, _) in enumerate(sels):
                rec = bank.data[eid]
                depth.append(np.asarray([rec["depth"][i] for i in idx], dtype=np.float32) / 1000.0)
                mask.append(np.asarray([rec["depth_valid"][i] for i in idx], dtype=np.float32))
                ages.append(age)
            obs_np["depth"] = ((np.asarray(depth) - 1.05) / 0.95)[:, :, None]
            obs_np["depth_valid"] = np.asarray(mask)[:, :, None]
            obs_np["depth_age"] = np.asarray(ages, dtype=np.float32)
        else:
            maps, ages = self._update_sparse(bank, tick, when, live)
            if not np.any(maps):
                return None
            obs_np["pointmap"] = maps.copy()
            obs_np["depth_age"] = ages.copy()
        return {k: torch.as_tensor(np.ascontiguousarray(v), device=self.device) for k, v in obs_np.items()}

    def decode_action_norm(self, act_norm_np):
        return act_norm_np * self.act_std + self.act_mean

    @torch.inference_mode()
    def step(self, tick, when, state114, command, bank, live,
             override_action_rad=None, override_source=None):
        """Run one 50Hz control tick across all N envs with explicit per-tick source audit."""
        self.state_hist.append(state114.astype(np.float32).copy())
        self.vel_valid_hist.append(np.zeros(self.count, dtype=bool))
        self.cmd_hist.append(command.astype(np.float32).copy())

        # Always keep sparse depth ingestion / dense refresh ticking even during override or chunk hold!
        if self.frontend == "sparse":
            self._update_sparse(bank, tick, when, live)
        elif self.refresh_ticks > 1 and (tick % self.refresh_ticks == 0):
            self._select_dense(bank, tick, when)

        if override_action_rad is not None:
            self.audit_log.append(dict(
                tick=tick, plan_id=self.current_plan_id, horizon_idx=-1,
                source=override_source or "override", blend_applied=False,
                refresh_tick=(self.sparse_last_refresh_tick if self.frontend == "sparse" else self.dense_last_refresh_tick),
            ))
            return override_action_rad.astype(np.float32), self.ready, None

        obs = self.build_obs(bank, tick, when, live)
        if obs is None:
            self.audit_log.append(dict(
                tick=tick, plan_id=-1, horizon_idx=-1, source="bootstrap_wait",
                blend_applied=False, refresh_tick=-1,
            ))
            return None, False, None

        self.ready = True
        need_replan = (
            self.current_plan is None
            or (tick - self.current_plan_start_tick) >= self.commit_ticks
        )
        blend_applied = False
        if need_replan:
            za = torch.zeros((self.count, 20, ACTION_DIM), device=self.device, dtype=torch.float32)
            zs = torch.zeros((self.count, 20, CONTINUOUS_DIM), device=self.device, dtype=torch.float32)
            plan, _ = self.sampler.denoise(obs, za, zs)  # (N, 20, 29) normalized
            plan = plan.float()
            # Eq. (1) overlap blending: only when blend=True and previous plan is 1 tick old.
            if self.blend and self.prev_plan is not None and self.prev_plan_tick == tick - 1:
                delta = np.abs(command - self.prev_cmd).max(axis=1)
                moving = np.abs(command).max(axis=1) >= 0.01
                continuity = (delta == 0.0).astype(np.float32)
                weight = torch.as_tensor(
                    np.where(moving, 1.0 - W_MOVE, 1.0 - W_STOP) * continuity,
                    dtype=plan.dtype, device=self.device,
                )
                plan[:, :3] = plan[:, :3].lerp(self.prev_plan[:, 1:4], weight[:, None, None])
                blend_applied = True
            self.prev_plan = plan[:, :4].clone()
            self.prev_plan_tick = tick
            self.prev_cmd = command.copy()
            self.current_plan = plan
            self.current_plan_id += 1
            self.current_plan_start_tick = tick
            self.plan_calls += 1
            h_idx = 0
            source = "replan_h0"
        else:
            h_idx = tick - self.current_plan_start_tick
            if not (1 <= h_idx < self.commit_ticks):
                self.unintended_revisions += 1
                raise RuntimeError("Unexpected horizon index %d inside commit=%d" % (h_idx, self.commit_ticks))
            source = "committed_h%d" % h_idx

        act_norm = self.current_plan[:, h_idx].detach().cpu().numpy()
        act_rad = self.decode_action_norm(act_norm)
        full_plan_rad = self.decode_action_norm(self.current_plan.detach().cpu().numpy()) if need_replan else None
        self.audit_log.append(dict(
            tick=tick,
            plan_id=self.current_plan_id,
            horizon_idx=h_idx,
            source=source,
            blend_applied=blend_applied,
            refresh_tick=(self.sparse_last_refresh_tick if self.frontend == "sparse" else self.dense_last_refresh_tick),
        ))
        return act_rad, True, full_plan_rad


def build_sim_env(mode, geometries, num_envs, seed, delay_substeps=4, seconds=14.0, vx=0.45):
    """Create a clean Holosoma IsaacGym env with pre-registered custom stair geometries or flat."""
    from holosoma.utils.sim_utils import setup_simulation_environment, setup_simulator_imports
    from holosoma.simulator.shared.terrain import Terrain, terrain_utils
    from holosoma.managers.action.terms.joint_control import JointPositionActionTerm
    from rpl_training.config_values.camera import _g1_dynamic_meshes

    ckpt_path = next((REF_ROOT / "rpl_training/data/models/stairs_up").glob("*/model_74998.pt"))
    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=True)
    terrain_name = "stairs_up"
    sim_args = argparse.Namespace(
        repo=REF_ROOT,
        terrain=terrain_name,
        num_envs=num_envs,
        seconds=seconds,
        seed=seed,
        levels=",".join(str(g["level"]) for g in geometries) if geometries else ",".join(["0"] * num_envs),
        vx=vx,
        friction_static=1.2,
        friction_dynamic=1.0,
    )
    cfg = core.add_clean_camera(core.configure(ckpt, sim_args))
    # 500 Hz physics / 50 Hz control matching eval_v8_cmdcfg_paper.py
    engine = replace(cfg.simulator.config.sim, fps=500, control_decimation=SUBSTEPS)
    cfg = replace(cfg, simulator=replace(cfg.simulator, config=replace(cfg.simulator.config, sim=engine)))

    # Configure terrain grid for N independent geometries (or zero-height flat trimesh so GPU Warp matches stairs)
    tt = cfg.terrain.terrain_term
    n_rows = 5 if num_envs == 30 else (4 if num_envs == 20 else 3)
    n_cols = num_envs // n_rows
    assert n_rows * n_cols == num_envs
    tt = replace(
        tt,
        num_rows=n_rows,
        num_cols=n_cols,
        curriculum=True,
        max_init_terrain_level=n_rows - 1,
        terrain_config={"stairs_up": 1.0},
    )
    cfg = replace(cfg, terrain=replace(cfg.terrain, terrain_term=tt))

    # Configure exact waist D455 camera (240x135, horizontal_fov=HFOV, dynamic_meshes)
    cam_term = cfg.camera.terms["warp_depth"]
    cparams = dict(cam_term.params)
    poses = dict(cparams["poses"])
    poses["front_depth"] = replace(
        poses["front_depth"],
        camera_body_link=CAMERA["body_link"],
        camera_offset=CAMERA["xyz_m"],
        camera_rotation=CAMERA["rpy_deg"],
    )
    cparams["poses"] = poses
    cparams["props"] = replace(
        cparams["props"],
        horizontal_fov=HFOV,
        width=240, height=135, resized_width=240, resized_height=135,
        frame_rate=30, depth_buffer_len=1, depth_delay=0, depth_delay_range=[0, 0],
    )
    cparams.update(
        dynamic_meshes=dict(_g1_dynamic_meshes),
        ray_cast_width=240,
        ray_cast_height=135,
        pose_randomization={"enable": False},
        fov_randomization={"enable": False},
        noise={"enable": False},
        resize={"enable": False},
        random_depth_occlusion={"enable": False},
    )
    cfg = replace(cfg, camera=replace(cfg.camera, terms={"warp_depth": replace(cam_term, params=cparams)}))

    setup_simulator_imports(cfg)

    # Install custom pre-registered 30/20/12 geometries (or flat zero-heightfield trimesh)
    installed_hashes = []
    orig_curr = Terrain.curriculum_terrain
    if mode == "flat":
        def populate_flat(this):
            for idx in range(num_envs):
                r = idx // n_cols
                c = idx % n_cols
                sub = terrain_utils.SubTerrain(
                    "terrain", width=160, length=160,
                    horizontal_scale=0.05, vertical_scale=0.005,
                )
                sub.height_field_raw[:] = 0
                this.add_terrain_to_map(sub, r, c)
                this._terrain_type_grid[r, c] = 0
        Terrain.curriculum_terrain = populate_flat
    else:
        def populate(this):
            nonlocal installed_hashes
            installed_hashes = []
            for idx, g in enumerate(geometries):
                r = idx // n_cols
                c = idx % n_cols
                rng_state = np.random.get_state()
                try:
                    np.random.seed(int(g["seed"]))
                    sub = terrain_utils.SubTerrain(
                        "terrain", width=160, length=160,
                        horizontal_scale=0.05, vertical_scale=0.005,
                    )
                    terrain_utils.pyramid_stairs_terrain(
                        sub,
                        step_width=float(g["step_width_m"]),
                        step_height=-float(g["step_height_m"]),
                        platform_size=float(g["platform_size_m"]),
                        random_step_height_range=tuple(g["random_step_height_range"]),
                    )
                finally:
                    np.random.set_state(rng_state)
                h = digest_array(sub.height_field_raw)
                installed_hashes.append(h)
                this.add_terrain_to_map(sub, r, c)
                this._terrain_type_grid[r, c] = 0
        Terrain.curriculum_terrain = populate

    # GPU Warp depth raycasting proxy + GPU PhysX / CPU tensor pipeline (matches record_episodes.py)
    from holosoma.managers.camera.terms.warp_depth import WarpDepthCamera
    from holosoma.utils.rotations import quat_apply, quat_mul
    from holosoma.simulator.isaacgym.isaacgym import IsaacGym

    cam_init_orig = WarpDepthCamera.__init__
    cam_setup_orig = WarpDepthCamera.setup
    cam_step_orig = WarpDepthCamera.step
    parse_orig = IsaacGym._parse_sim_params
    setup_orig = IsaacGym.setup

    class CameraEnvProxy:
        device = "cuda:0"
        def __init__(self, env_obj):
            self.real = env_obj
        def __getattr__(self, key):
            return getattr(self.real, key)

    def gpu_cam_init(this, config, env_obj):
        cam_init_orig(this, config, CameraEnvProxy(env_obj))

    def gpu_cam_setup(this):
        cam_setup_orig(this)
        mesh = this.env.terrain_manager.get_state("locomotion_terrain").terrain.mesh
        pts = wp.array(np.asarray(mesh.vertices, dtype=np.float32), dtype=wp.vec3, device="cuda:0")
        idx = wp.array(np.asarray(mesh.faces, dtype=np.int32).reshape(-1), dtype=wp.int32, device="cuda:0")
        this._terrain_wp_mesh = wp.Mesh(points=pts, indices=idx)
        this._terrain_mesh_id = this._terrain_wp_mesh.id

    def gpu_cam_step(this):
        sim_obj = this.env.simulator
        positions = sim_obj._rigid_body_pos.to("cuda:0")
        quaternions = sim_obj._rigid_body_rot.to("cuda:0")
        for s_idx, b_idx in enumerate(this._body_indices):
            this._global_pos[:, s_idx] = quat_apply(
                quaternions[:, b_idx], this._local_pos_list[s_idx], w_last=True
            ) + positions[:, b_idx]
            local = quat_mul(this._local_quat_list[s_idx], this._frame_quat, w_last=True)
            this._global_quat[:, s_idx] = quat_mul(quaternions[:, b_idx], local, w_last=True)
        if this._use_dynamic_meshes:
            this._dyna_body_pos[:] = positions[:, this._dyna_body_idx_tensor]
            this._dyna_body_quat[:] = quaternions[:, this._dyna_body_idx_tensor]

    def parse_sim(this):
        params = parse_orig(this)
        params.use_gpu_pipeline = False
        params.physx.use_gpu = True
        return params

    def setup_sim(this):
        this.sim_device = "cuda:0"
        setup_orig(this)
        this.sim_device = "cpu"

    WarpDepthCamera.__init__ = gpu_cam_init
    WarpDepthCamera.setup = gpu_cam_setup
    WarpDepthCamera.step = gpu_cam_step
    IsaacGym._parse_sim_params = parse_sim
    IsaacGym.setup = setup_sim

    try:
        env, _, _ = setup_simulation_environment(cfg, "cpu")
    finally:
        Terrain.curriculum_terrain = orig_curr
        WarpDepthCamera.__init__ = cam_init_orig
        WarpDepthCamera.setup = cam_setup_orig
        WarpDepthCamera.step = cam_step_orig
        IsaacGym._parse_sim_params = parse_orig
        IsaacGym.setup = setup_orig

    sim = env.simulator
    terrain = env.terrain_manager.get_state("locomotion_terrain")
    if mode != "flat" and len(set(installed_hashes)) != len(geometries):
        raise RuntimeError("Installed terrain hashes not pairwise distinct!")
    rows = torch.tensor([i // n_cols for i in range(num_envs)], dtype=torch.long)
    cols = torch.tensor([i % n_cols for i in range(num_envs)], dtype=torch.long)
    terrain._terrain_levels[:] = rows
    terrain._terrain_types[:] = cols
    terrain.refresh_env_origins()

    # Set exact friction
    for eid in range(num_envs):
        eptr = sim.envs[eid]
        actor = sim.robot_handles[eid]
        props = sim.gym.get_actor_rigid_shape_properties(eptr, actor)
        for prop in props:
            prop.friction = 1.2
        sim.gym.set_actor_rigid_shape_properties(eptr, actor, props)

    # Set up clean D455 depth bank
    bank_cls = patch_d455_depth_bank()
    orig_resize = bank_cls.resize_raw

    def d455_resize(raw):
        vals, val = orig_resize(raw)
        return vals, val & D455_FOV_54x96

    bank_cls.resize_raw = staticmethod(d455_resize)

    # Action delay & slew-rate harness matching eval_v8_cmdcfg_paper.py
    term, = env.action_manager._term_instances.values()
    assert [sim.dof_names[i] for i in (4, 10)] == ["left_ankle_pitch_joint", "right_ankle_pitch_joint"]
    term.p_gains[[4, 10]] = 45.0
    limits = npcopy(sim.hard_dof_pos_limits)
    defaults = npcopy(env.default_dof_pos)
    if defaults.shape[0] == 1:
        defaults = np.repeat(defaults, num_envs, axis=0)
    scales = npcopy(term.action_scales)

    rec_cmd = json.loads(CMD_PATH.read_text())
    stand = np.asarray(rec_cmd["stand_q"], dtype=np.float32)
    pose = np.asarray(json.loads(POSE_PATH.read_text())["pose_rad"], dtype=np.float32)
    stand[15:] = pose

    delay_ticks = (5 * int(delay_substeps) + 1) // 2
    lower = torch.as_tensor(limits[:, 0] + 0.025, device=env.device)
    upper = torch.as_tensor(limits[:, 1] - 0.025, device=env.device)
    ref_t = torch.as_tensor(pose, device=env.device)
    lower[15:] = torch.maximum(lower[15:], ref_t - ARM)
    upper[15:] = torch.minimum(upper[15:], ref_t + ARM)
    standing_t = torch.as_tensor(stand, device=env.device).expand(num_envs, -1).clone()

    delay_state = dict(
        lower=lower,
        upper=upper,
        standing=standing_t,
        sent=standing_t.clone(),
        delay_line=deque([standing_t.clone() for _ in range(delay_ticks)]),
    )

    orig_process = JointPositionActionTerm.process_actions
    orig_apply = JointPositionActionTerm.apply_actions

    def process(this, actions):
        orig_process(this, actions)
        this._stage2_desired = this.env.default_dof_pos + this._actions_after_delay * this.action_scales

    def apply(this):
        if hasattr(this, "_stage2_desired"):
            delay_state["delay_line"].append(this._stage2_desired.clone())
            delayed = delay_state["delay_line"].popleft()
            desired = torch.clamp(delayed, delay_state["lower"], delay_state["upper"])
            delay_state["sent"].add_(torch.clamp(desired - delay_state["sent"], -RATE, RATE))
            this._actions_after_delay.copy_((delay_state["sent"] - this.env.default_dof_pos) / this.action_scales)
        orig_apply(this)

    JointPositionActionTerm.process_actions = process
    JointPositionActionTerm.apply_actions = apply

    env.set_is_evaluating()
    fk = URDFFK(URDF_PATH, sim.dof_names)
    contacts = Contacts(sim, fk)
    estimator = ContactVelocityEstimator(num_envs)
    camera = env.camera_manager.get_state("warp_depth")
    camera.step = types.MethodType(gpu_cam_step, camera)

    def noop_render(this):
        this.camera_rendered = False
        camera.camera_rendered = False

    env.camera_manager.render_cameras = types.MethodType(noop_render, env.camera_manager)
    feet = [sim.body_names.index(s + "_ankle_roll_link") for s in ("left", "right")]

    return dict(
        env=env, sim=sim, terrain=terrain, camera=camera, term=term,
        fk=fk, contacts=contacts, estimator=estimator, feet=feet,
        defaults=defaults, scales=scales, stand=stand, pose=pose,
        delay_state=delay_state, delay_ticks=delay_ticks,
        installed_hashes=installed_hashes, bank_cls=bank_cls,
        orig_hooks=(orig_process, orig_apply, orig_resize),
    )


def probe_stair_edges(sim_ctx, initial_root):
    """Probe first riser edge, floor z, and first tread z per env using Warp raycast."""
    from holosoma.utils.warp_utils import convert_to_wp_mesh
    terrain = sim_ctx["terrain"].terrain
    mesh = convert_to_wp_mesh(terrain.mesh.vertices, terrain.mesh.faces, "cpu")
    offsets = np.arange(-0.20, 3.00, 0.005, dtype=np.float32)
    n = len(initial_root)
    edges, floors, treads = np.zeros(n), np.zeros(n), np.zeros(n)
    for eid in range(n):
        pts = np.repeat(initial_root[eid:eid + 1, :3], len(offsets), axis=0).astype(np.float32)
        pts[:, 0] += offsets
        pts[:, 2] += 1.0
        rays = wp.empty(len(pts), dtype=float, device="cpu")
        wp.launch(
            ground_depth_kernel, dim=len(pts),
            inputs=[mesh.id, wp.array(pts, dtype=wp.vec3, device="cpu"), rays],
            device="cpu",
        )
        heights = pts[:, 2] - rays.numpy()
        fl = float(np.median(heights[offsets < 0.12]))
        hits = np.flatnonzero(heights >= fl + 0.035)
        floors[eid] = fl
        if len(hits) and 8 <= hits[0] < len(heights) - 15:
            e = int(hits[0])
            edges[eid] = float(0.5 * (pts[e - 1, 0] + pts[e, 0]))
            treads[eid] = float(np.median(heights[e + 4:e + 15]))
        else:
            edges[eid] = float(initial_root[eid, 0]) + 1.0
            treads[eid] = fl + 0.12
    return edges, floors, treads


def reset_env_standing(sim_ctx, num_envs, seed):
    env, sim = sim_ctx["env"], sim_ctx["sim"]
    stand, pose = sim_ctx["stand"], sim_ctx["pose"]
    ds = sim_ctx["delay_state"]
    env.reset_all()
    sim.robot_root_states[:, 3:7] = torch.tensor([0.0, 0.0, 0.0, 1.0], device=sim.robot_root_states.device)
    sim.robot_root_states[:, 7:13] = 0.0
    sim.set_actor_root_state_tensor_robots()
    env.ref_upper_dof_pos.copy_(torch.as_tensor(pose, device=env.device))
    sim.dof_pos[:] = torch.as_tensor(stand, device=env.device)
    sim.dof_vel[:] = 0.0
    sim.set_dof_state_tensor_robots()
    env._compute_observations()
    sim.refresh_sim_tensors()
    ds["sent"].copy_(ds["standing"])
    ds["delay_line"].clear()
    for _ in range(sim_ctx["delay_ticks"]):
        ds["delay_line"].append(ds["standing"].clone())
    sim_ctx["estimator"] = ContactVelocityEstimator(num_envs)
    bank = sim_ctx["bank_cls"](num_envs, seed + 9000, rectangular_occlusion=False, augment=False)
    return bank, npcopy(sim.robot_root_states)


def capture_depth_frame(sim_ctx, bank, when, live):
    camera = sim_ctx["camera"]
    camera.step()
    torch.cuda.synchronize()
    camera.capture()
    wp.synchronize_device("cuda:0")
    raw = npcopy(camera.depth_buffer[:, 0])
    masked = mask_d455(raw, baseline_m=0.095)
    n = len(live)
    fov = np.full(n, math.radians(HFOV), dtype=np.float32)
    bank.add(
        masked, when,
        npcopy(camera._global_pos[:, 0]),
        npcopy(camera._global_quat[:, 0]),
        fov, live,
    )


def compute_state114(sim_ctx, last_target):
    sim, fk, contacts, est = sim_ctx["sim"], sim_ctx["fk"], sim_ctx["contacts"], sim_ctx["estimator"]
    root = npcopy(sim.robot_root_states)
    q = npcopy(sim.dof_pos)
    dq = npcopy(sim.dof_vel)
    n = len(root)
    R = quaternion_matrix(root[:, 3:7])
    angular = rotate(R.swapaxes(-1, -2), root[:, 10:13])
    gravity = rotate(R.swapaxes(-1, -2), np.broadcast_to([0.0, 0.0, -1.0], (n, 3)))
    kin = fk.compute(q, dq)
    force4, contact_points, _ = contacts.read()
    vel, vel_valid, _ = est.update(kin, angular, contact_points)
    vel_in = np.where(vel_valid[:, None], vel, 0.0)
    fpos, fvel = [], []
    for side in ("left", "right"):
        p, v = fk.point(kin, side + "_ankle_roll_link", fk.sole_offsets[side])
        fpos.append(p)
        fvel.append(v)
    fpos = np.stack(fpos, axis=1)
    fvel = np.stack(fvel, axis=1)
    hands = np.stack([kin[0][s + "_wrist_yaw_link"] for s in ("left", "right")], axis=1)
    state114 = np.concatenate([
        q, dq, gravity, vel_in, angular, last_target,
        fpos.reshape(n, 6), fvel.reshape(n, 6), hands.reshape(n, 6),
    ], axis=1).astype(np.float32)
    # Also compute world toe positions for first-tread support / clearance tracking
    toe_offsets = np.array([[0.12, 0.03, -0.03], [0.12, -0.03, -0.03]], dtype=np.float32)
    toes_w = []
    for side in ("left", "right"):
        link = side + "_ankle_roll_link"
        body_p = kin[0][link]      # (N, 3) body frame
        body_R = kin[1][link]      # (N, 3, 3) body frame
        # (N, 2, 3) in body frame -> world frame
        pts_b = body_p[:, None, :] + np.einsum("nij,kj->nki", body_R, toe_offsets)
        pts_w = root[:, None, :3] + np.einsum("nij,nkj->nki", R, pts_b)
        toes_w.append(pts_w)
    toes_w = np.stack(toes_w, axis=1)  # (N, 2, 2, 3)
    return state114, root, q, dq, force4, fpos, fvel, toes_w


def run_w1w2_arm(args, manifest):
    geoms = manifest["heldout_geometries"]
    n = len(geoms)
    seconds = 14.0 if args.frontend == "sparse" else 10.0
    vx = 0.45 if args.frontend == "sparse" else 0.50
    steps = int(round(seconds / DT))

    set_deterministic(args.init_seeds[0])
    bundle = load_policy_any(args.frontend, args.ckpt, args.cfg_mode, args.cfg_scale, normalizer_path=args.normalizer)
    sim_ctx = build_sim_env("stairs", geoms, n, args.init_seeds[0], delay_substeps=args.delay_substeps, seconds=seconds, vx=vx)
    env, sim = sim_ctx["env"], sim_ctx["sim"]
    defaults, scales, stand, pose = sim_ctx["defaults"], sim_ctx["scales"], sim_ctx["stand"], sim_ctx["pose"]

    all_rows = []
    per_seed_audits = []
    for init_seed in args.init_seeds:
        set_deterministic(init_seed)
        bank, initial_root = reset_env_standing(sim_ctx, n, init_seed)
        edges, floors, treads = probe_stair_edges(sim_ctx, initial_root)
        ctrl = BatchedPolicyController(
            bundle, n, pose, seed=init_seed,
            refresh_ticks=args.refresh_ticks,
            commit_ticks=args.commit_ticks,
            blend=not args.blend_off,
            sparse_reproj=not args.no_reproj,
            odom_drift_m=args.odom_drift,
        )
        live = np.ones(n, dtype=bool)
        terminated = np.zeros(n, dtype=bool)
        first_ready = None
        last_target = np.repeat(stand[None], n, axis=0)
        max_z = np.zeros(n, dtype=np.float64)
        final_z = np.zeros(n, dtype=np.float64)
        final_x = np.zeros(n, dtype=np.float64)
        support_consec = np.zeros((n, 2), dtype=int)
        first_tread_support = np.zeros(n, dtype=bool)
        first_tread_tick = np.full(n, -1, dtype=int)
        frames_survived = np.zeros(n, dtype=int)
        phase = 0

        capture_depth_frame(sim_ctx, bank, 0.0, live)
        for tick in range(steps):
            when = tick * DT
            env.command_manager.commands.zero_()
            env.command_manager.commands[:, 0] = vx
            env.command_manager.commands[:, 4] = 1.0
            env.ref_upper_dof_pos.copy_(torch.as_tensor(pose, device=env.device))

            state114, root, q, dq, force4, fpos, fvel, toes_w = compute_state114(sim_ctx, last_target)
            ctrl.record_sparse_pose(tick, root[:, 3:7], q, fpos, fvel, live)

            # Check first-tread loaded support (2 consecutive ticks matching Stage 1 worker.py)
            toe_x = toes_w[:, :, :, 0].max(axis=2) + 0.005
            toe_z = toes_w[:, :, :, 2].min(axis=2) - 0.005
            f_foot = force4.reshape(n, 2, 2)[:, :, 1]
            on_tread = (
                (toe_x >= edges[:, None] + 0.02)
                & (toe_x <= edges[:, None] + 0.31)
                & (np.abs(toe_z - treads[:, None]) <= 0.035)
                & (f_foot > 8.0)
                & live[:, None]
            )
            support_consec = np.where(on_tread, support_consec + 1, 0)
            newly_sup = (support_consec >= 2).any(axis=1) & (~first_tread_support)
            first_tread_support |= newly_sup
            first_tread_tick[newly_sup] = tick

            cmd = np.zeros((n, 3), dtype=np.float32)
            if first_ready is not None and (tick - first_ready) * DT > 0.4:
                cmd[:, 0] = vx

            act_rad, is_ready, _ = ctrl.step(tick, when, state114, cmd, bank, live)
            if is_ready and first_ready is None:
                first_ready = tick
            if act_rad is None:
                desired = np.repeat(stand[None], n, axis=0)
            else:
                alpha = min(1.0, (tick - first_ready) * DT / 0.4) if first_ready is not None else 0.0
                desired = stand[None] + alpha * (act_rad - stand[None])
            desired[:, 15:] = np.clip(desired[:, 15:], pose[None] - ARM, pose[None] + ARM)
            last_target = desired.copy()

            raw_act = torch.as_tensor((desired - defaults) / scales, dtype=torch.float32, device=env.device)
            env.step({"actions": raw_act})

            post_root = npcopy(sim.robot_root_states)
            reset_buf = npcopy(env.reset_buf).astype(bool)
            # Check tilt / native termination
            post_R = quaternion_matrix(post_root[:, 3:7])
            up_z = post_R[:, 2, 2]
            fell = reset_buf | (up_z < 0.5) | (post_root[:, 2] < floors + 0.35)
            newly_dead = live & fell
            terminated |= newly_dead
            live &= ~fell

            dz = post_root[:, 2] - initial_root[:, 2]
            dx = post_root[:, 0] - initial_root[:, 0]
            max_z = np.where(live, np.maximum(max_z, dz), max_z)
            final_z = np.where(live, dz, final_z)
            final_x = np.where(live, dx, final_x)
            frames_survived += live.astype(int)

            # 30 Hz camera capture schedule
            phase += 30
            if phase >= 50:
                phase -= 50
                next_when = (tick + 1) * DT
                if next_when < seconds - 1e-6:
                    capture_depth_frame(sim_ctx, bank, next_when, live)

        # Verify zero unintended within-chunk target revisions
        assert ctrl.unintended_revisions == 0, "Unintended within-chunk revisions!"
        committed_ticks = sum(1 for r in ctrl.audit_log if r["source"].startswith("committed_"))
        replan_ticks = sum(1 for r in ctrl.audit_log if r["source"] == "replan_h0")
        blend_ticks = sum(1 for r in ctrl.audit_log if r["blend_applied"])
        per_seed_audits.append(dict(
            init_seed=init_seed,
            first_ready_tick=first_ready,
            plan_calls=ctrl.plan_calls,
            replan_ticks=replan_ticks,
            committed_ticks=committed_ticks,
            blend_ticks=blend_ticks,
            unintended_revisions=ctrl.unintended_revisions,
            sample_audit_ticks=ctrl.audit_log[max(0, (first_ready or 0)):(first_ready or 0) + 25],
        ))

        for g_idx, g in enumerate(geoms):
            survived = bool(live[g_idx] and not terminated[g_idx])
            ascent_080 = bool(survived and final_z[g_idx] >= 0.80)
            all_rows.append(dict(
                geom_id=g["geom_id"],
                geom_name=g["name"],
                level=g["level"],
                step_width_m=g["step_width_m"],
                step_height_m=g["step_height_m"],
                terrain_sha256=sim_ctx["installed_hashes"][g_idx],
                init_seed=init_seed,
                survived=survived,
                ascent_080=ascent_080,
                first_tread_support=bool(first_tread_support[g_idx]),
                first_tread_tick=int(first_tread_tick[g_idx]),
                dz_m=round(float(final_z[g_idx]), 4),
                max_z_m=round(float(max_z[g_idx]), 4),
                dx_m=round(float(final_x[g_idx]), 4),
                frames_survived=int(frames_survived[g_idx]),
            ))
        print(
            "[W1W2 %s %s seed=%d] ascent_080=%d/%d surv=%d/%d tread1=%d/%d replans=%d" % (
                args.frontend, args.arm_name, init_seed,
                sum(r["ascent_080"] for r in all_rows[-n:]), n,
                sum(r["survived"] for r in all_rows[-n:]), n,
                sum(r["first_tread_support"] for r in all_rows[-n:]), n,
                ctrl.plan_calls,
            ),
            flush=True,
        )

    passed = sum(r["ascent_080"] for r in all_rows)
    survived_tot = sum(r["survived"] for r in all_rows)
    tread1_tot = sum(r["first_tread_support"] for r in all_rows)
    report = dict(
        schema="rss2027_stage2_w1w2.v1",
        arm_name=args.arm_name,
        frontend=args.frontend,
        checkpoint_sha256=bundle["ckpt_sha256"],
        recipe=bundle["recipe"],
        cfg_mode=bundle["cfg_mode"],
        cfg_scale=bundle["cfg_scale"],
        manifest_sha256=manifest["manifest_sha256"],
        distinct_installed_geometries=len(set(sim_ctx["installed_hashes"])),
        refresh_ticks=args.refresh_ticks,
        commit_ticks=args.commit_ticks,
        blend=not args.blend_off,
        sparse_reproj=not args.no_reproj,
        odom_drift_m=args.odom_drift,
        delay_substeps=args.delay_substeps,
        delay_ms=args.delay_substeps * 5,
        seconds=seconds,
        vx=vx,
        init_seeds=list(args.init_seeds),
        total_trials=len(all_rows),
        ascent_080_passed=passed,
        ascent_080_rate=passed / max(1, len(all_rows)),
        survived=survived_tot,
        first_tread_support=tread1_tot,
        audits=per_seed_audits,
        rows=all_rows,
    )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print("W1W2_DONE:", args.arm_name, "%d/%d (%.1f%%)" % (passed, len(all_rows), 100.0 * passed / len(all_rows)), flush=True)


def run_w3w4_branching(args, manifest):
    """60-snapshot matched branching counterfactual DiD (20 held-out geoms x 3 contact phases)."""
    geoms = manifest["heldout_geometries"][:20]
    n = len(geoms)
    seconds = 10.0 if args.frontend == "dense" else 14.0
    vx = 0.50 if args.frontend == "dense" else 0.45
    steps = int(round(seconds / DT))
    seed = 901

    set_deterministic(seed)
    bundle = load_policy_any(args.frontend, args.ckpt, args.cfg_mode, args.cfg_scale, normalizer_path=args.normalizer)
    sim_ctx = build_sim_env("stairs", geoms, n, seed, delay_substeps=args.delay_substeps, seconds=seconds, vx=vx)
    env, sim = sim_ctx["env"], sim_ctx["sim"]
    defaults, scales, stand, pose = sim_ctx["defaults"], sim_ctx["scales"], sim_ctx["stand"], sim_ctx["pose"]

    # Phase 0: Run nominal 50 Hz closed-loop trajectory and capture exact snapshots at 3 contact phases
    # (common batch tick per phase based on median phase occurrence across the 20 geometries so all 20
    #  envs branch cleanly from synchronized simulator state!).
    set_deterministic(seed)
    bank, initial_root = reset_env_standing(sim_ctx, n, seed)
    edges, floors, treads = probe_stair_edges(sim_ctx, initial_root)
    ctrl = BatchedPolicyController(bundle, n, pose, seed=seed, refresh_ticks=1, commit_ticks=1, blend=True)

    live = np.ones(n, dtype=bool)
    first_ready = None
    last_target = np.repeat(stand[None], n, axis=0)
    phase_cam = 0
    nom_actions = []       # list of (N, 29) issued rad targets
    nom_plans = []         # list of (N, 20, 29) predicted plans
    nom_toes_z = []        # list of (N, 2) min toe z
    nom_root_z = []
    per_tick_snaps = {}
    approach_ticks, swing_ticks, tread1_ticks = np.full(n, -1), np.full(n, -1), np.full(n, -1)
    support_consec = np.zeros((n, 2), dtype=int)

    capture_depth_frame(sim_ctx, bank, 0.0, live)
    for tick in range(steps):
        when = tick * DT
        env.command_manager.commands.zero_()
        env.command_manager.commands[:, 0] = vx
        env.command_manager.commands[:, 4] = 1.0
        env.ref_upper_dof_pos.copy_(torch.as_tensor(pose, device=env.device))

        state114, root, q, dq, force4, fpos, fvel, toes_w = compute_state114(sim_ctx, last_target)
        ctrl.record_sparse_pose(tick, root[:, 3:7], q, fpos, fvel, live)

        toe_x = toes_w[:, :, :, 0].max(axis=2) + 0.005
        toe_z = toes_w[:, :, :, 2].min(axis=2) - 0.005
        f_foot = force4.reshape(n, 2, 2)[:, :, 1]
        gap = edges - toe_x.max(axis=1)

        # Detect 3 contact phases per env
        if first_ready is not None:
            hit_app = (approach_ticks < 0) & live & (gap <= 0.40)
            approach_ticks[hit_app] = tick
            hit_sw = (swing_ticks < 0) & live & (approach_ticks >= 0) & ((f_foot < 5.0).any(axis=1)) & (gap <= 0.25)
            swing_ticks[hit_sw] = tick
            on_tread = (
                (toe_x >= edges[:, None] + 0.02)
                & (toe_x <= edges[:, None] + 0.31)
                & (np.abs(toe_z - treads[:, None]) <= 0.035)
                & (f_foot > 8.0)
                & live[:, None]
            )
            support_consec = np.where(on_tread, support_consec + 1, 0)
            hit_tr = (tread1_ticks < 0) & (support_consec >= 2).any(axis=1)
            tread1_ticks[hit_tr] = tick

        # Save lightweight snapshots every 10 ticks during stair climbing (ticks 80..320)
        if 80 <= tick <= 340 and tick % 5 == 0:
            per_tick_snaps[tick] = dict(
                tick=tick,
                root=sim.robot_root_states.clone(),
                dof_pos=sim.dof_pos.clone(),
                dof_vel=sim.dof_vel.clone(),
                sent=sim_ctx["delay_state"]["sent"].clone(),
                delay_line=[t.clone() for t in sim_ctx["delay_state"]["delay_line"]],
                last_target=last_target.copy(),
                phase_cam=phase_cam,
                first_ready=first_ready,
                bank_lens=[len(d["depth"]) for d in bank.data],
                ctrl_snap=ctrl.snapshot_state(),
                live=live.copy(),
            )

        cmd = np.zeros((n, 3), dtype=np.float32)
        if first_ready is not None and (tick - first_ready) * DT > 0.4:
            cmd[:, 0] = vx
        act_rad, is_ready, full_plan = ctrl.step(tick, when, state114, cmd, bank, live)
        if is_ready and first_ready is None:
            first_ready = tick
        if act_rad is None:
            desired = np.repeat(stand[None], n, axis=0)
        else:
            alpha = min(1.0, (tick - first_ready) * DT / 0.4) if first_ready is not None else 0.0
            desired = stand[None] + alpha * (act_rad - stand[None])
        desired[:, 15:] = np.clip(desired[:, 15:], pose[None] - ARM, pose[None] + ARM)
        last_target = desired.copy()

        nom_actions.append(desired.copy())
        nom_plans.append(full_plan.copy() if full_plan is not None else np.repeat(desired[:, None, :], 20, axis=1))
        nom_toes_z.append(toe_z.copy())
        nom_root_z.append(root[:, 2].copy())

        raw_act = torch.as_tensor((desired - defaults) / scales, dtype=torch.float32, device=env.device)
        env.step({"actions": raw_act})
        post_root = npcopy(sim.robot_root_states)
        post_R = quaternion_matrix(post_root[:, 3:7])
        fell = npcopy(env.reset_buf).astype(bool) | (post_R[:, 2, 2] < 0.5) | (post_root[:, 2] < floors + 0.35)
        live &= ~fell

        phase_cam += 30
        if phase_cam >= 50:
            phase_cam -= 50
            next_when = (tick + 1) * DT
            if next_when < seconds - 1e-6:
                capture_depth_frame(sim_ctx, bank, next_when, live)

    # Keep full nominal state at each snapshot tick for deterministic-prefix validation
    snap_roots = {t: s["root"].clone().cpu().numpy() for t, s in per_tick_snaps.items()}

    def pick_snap_tick(arr, fallback):
        valid = arr[arr > 0]
        target = int(np.median(valid)) if len(valid) else fallback
        avail = sorted(per_tick_snaps.keys())
        return min(avail, key=lambda t: abs(t - target))

    phase_specs = [
        ("approach", pick_snap_tick(approach_ticks, 120)),
        ("swing_init", pick_snap_tick(swing_ticks, 150)),
        ("first_tread_support", pick_snap_tick(tread1_ticks, 190)),
    ]
    used = set()
    final_phases = []
    for pname, ptick in phase_specs:
        while ptick in used and (ptick + 15) in per_tick_snaps:
            ptick += 15
        used.add(ptick)
        final_phases.append((pname, ptick))
    nom_pass_mask = live & ((nom_root_z[-1] - initial_root[:, 2]) >= 0.80)
    print("[W3W4 %s] Selected snapshot ticks: %s (nom_pass=%d/%d nom_surv=%d/%d)" % (
        args.frontend, final_phases, int(nom_pass_mask.sum()), n, int(live.sum()), n), flush=True)

    # Horizon L2 disagreement ||a_pred[h] - a_nom[h]||_2 for h=0..9 at each snapshot
    horizon_disagreement = {}
    branch_results = []
    replay_audit = []
    # Run Fresh50Hz first so (disturbed=False, Fresh50Hz) provides the exact closed-loop
    # 10-tick reference trajectory and root anchor for NominalReplay and corrective latency.
    arms = ("Fresh50Hz", "NominalReplay", "OrigChunk")
    disturbs = (False, True)

    for pname, btick in final_phases:
        ref_root_at_btick = None
        ref_fresh_10 = None       # (N, 10, 29) exact undisturbed closed-loop 50Hz actions
        ref_orig_10 = None        # (N, 10, 29) h=0 single-shot predicted chunk at btick
        ref_toes_z_10 = None      # (N, 10, 2) undisturbed min toe z during h=0..9

        for disturbed in disturbs:
            for arm in arms:
                # Run genuine 50 Hz closed-loop prefix during tick < btick so all 6 branches
                # arrive at btick stabilized, warm-started, and alive across all 3 phases.
                set_deterministic(seed)
                bbank, b_init_root = reset_env_standing(sim_ctx, n, seed)
                bctrl = BatchedPolicyController(bundle, n, pose, seed=seed, refresh_ticks=1, commit_ticks=1, blend=True)
                blive = np.ones(n, dtype=bool)
                bterminated = np.zeros(n, dtype=bool)
                bl_last = np.repeat(stand[None], n, axis=0)
                bphase_cam = 0
                bfirst_ready = None
                min_clear_err = np.full(n, 999.0)
                first_corr_tick = np.full(n, -1, dtype=int)
                prefix_pos_err_m = 0.0
                alive_at_btick = np.zeros(n, dtype=bool)
                alive_at_h10 = np.zeros(n, dtype=bool)
                alive_at_h30 = np.zeros(n, dtype=bool)
                branch_orig_10 = None
                rec_fresh_actions = []
                rec_toes_z = []

                capture_depth_frame(sim_ctx, bbank, 0.0, blive)
                for tick in range(steps):
                    when = tick * DT
                    h = tick - btick
                    env.command_manager.commands.zero_()
                    env.command_manager.commands[:, 0] = vx
                    env.command_manager.commands[:, 4] = 1.0
                    env.ref_upper_dof_pos.copy_(torch.as_tensor(pose, device=env.device))

                    # At branch point, record survival & prefix alignment vs reference anchor
                    if h == 0:
                        alive_at_btick = blive.copy()
                        cur_root = npcopy(sim.robot_root_states)
                        if ref_root_at_btick is None:
                            ref_root_at_btick = cur_root.copy()
                            prefix_pos_err_m = 0.0
                        else:
                            live_mask = alive_at_btick
                            if np.any(live_mask):
                                prefix_pos_err_m = float(
                                    np.linalg.norm(cur_root[live_mask, :3] - ref_root_at_btick[live_mask, :3], axis=1).max()
                                )

                    # Inject bounded lateral + fore-aft velocity disturbance at branch + 2 ticks (40 ms)
                    if disturbed and h == 2:
                        dv = torch.tensor([-0.22, 0.25, 0.0], dtype=sim.robot_root_states.dtype, device=sim.robot_root_states.device)
                        for eid in range(n):
                            if blive[eid]:
                                sim.robot_root_states[eid, 7:10] += dv
                        sim.set_actor_root_state_tensor_robots()
                        sim.refresh_sim_tensors()

                    state114, root, q, dq, force4, fpos, fvel, toes_w = compute_state114(sim_ctx, bl_last)
                    bctrl.record_sparse_pose(tick, root[:, 3:7], q, fpos, fvel, blive)
                    toe_z = toes_w[:, :, :, 2].min(axis=2) - 0.005
                    if 0 <= h < 10:
                        if not disturbed and arm == "Fresh50Hz":
                            rec_toes_z.append(toe_z.copy())
                        if ref_toes_z_10 is not None:
                            min_clear_err = np.minimum(min_clear_err, np.abs(toe_z - ref_toes_z_10[:, h]).max(axis=1))
                        else:
                            min_clear_err = np.minimum(min_clear_err, np.zeros(n, dtype=np.float64))

                    cmd = np.zeros((n, 3), dtype=np.float32)
                    if bfirst_ready is not None and (tick - bfirst_ready) * DT > 0.4:
                        cmd[:, 0] = vx

                    if tick < btick:
                        # Genuine 50 Hz closed-loop prefix (stabilized, identical across all 6 arms)
                        act_rad, is_ready, _ = bctrl.step(tick, when, state114, cmd, bbank, blive)
                        if is_ready and bfirst_ready is None:
                            bfirst_ready = tick
                        if act_rad is None:
                            desired = np.repeat(stand[None], n, axis=0)
                        else:
                            alpha = min(1.0, (tick - bfirst_ready) * DT / 0.4) if bfirst_ready is not None else 0.0
                            desired = stand[None] + alpha * (act_rad - stand[None])
                        desired[:, 15:] = np.clip(desired[:, 15:], pose[None] - ARM, pose[None] + ARM)
                    elif 0 <= h < 10 and arm == "OrigChunk":
                        if h == 0:
                            act_rad, is_ready, full_plan = bctrl.step(tick, when, state114, cmd, bbank, blive)
                            if full_plan is not None:
                                branch_orig_10 = full_plan[:, :10, :].copy()
                            else:
                                branch_orig_10 = np.repeat(act_rad[:, None, :], 10, axis=1)
                            branch_orig_10[:, :, 15:] = np.clip(
                                branch_orig_10[:, :, 15:], pose[None, None, :] - ARM, pose[None, None, :] + ARM
                            )
                            desired = act_rad.copy()
                            desired[:, 15:] = np.clip(desired[:, 15:], pose[None] - ARM, pose[None] + ARM)
                        else:
                            desired, _, _ = bctrl.step(
                                tick, when, state114, cmd, bbank, blive,
                                override_action_rad=branch_orig_10[:, h], override_source="orig_chunk",
                            )
                    elif 0 <= h < 10 and arm == "NominalReplay":
                        desired, _, _ = bctrl.step(
                            tick, when, state114, cmd, bbank, blive,
                            override_action_rad=ref_fresh_10[:, h], override_source="nominal_replay",
                        )
                    else:
                        act_rad, is_ready, full_plan = bctrl.step(tick, when, state114, cmd, bbank, blive)
                        if is_ready and bfirst_ready is None:
                            bfirst_ready = tick
                        desired = act_rad if act_rad is not None else bl_last.copy()
                        desired[:, 15:] = np.clip(desired[:, 15:], pose[None] - ARM, pose[None] + ARM)
                        if 0 <= h < 10 and not disturbed and arm == "Fresh50Hz":
                            rec_fresh_actions.append(desired.copy())
                            if h == 0 and full_plan is not None:
                                ref_orig_10 = full_plan[:, :10, :].copy()
                                ref_orig_10[:, :, 15:] = np.clip(
                                    ref_orig_10[:, :, 15:], pose[None, None, :] - ARM, pose[None, None, :] + ARM
                                )

                    if 0 <= h < 10 and disturbed and arm == "Fresh50Hz" and h >= 2 and ref_fresh_10 is not None:
                        diff = np.linalg.norm(desired - ref_fresh_10[:, h], axis=1)
                        hit = (first_corr_tick < 0) & blive & (diff > 0.05)
                        first_corr_tick[hit] = h - 2

                    bl_last = desired.copy()
                    raw_act = torch.as_tensor((desired - defaults) / scales, dtype=torch.float32, device=env.device)
                    env.step({"actions": raw_act})
                    post_root = npcopy(sim.robot_root_states)
                    post_R = quaternion_matrix(post_root[:, 3:7])
                    fell = npcopy(env.reset_buf).astype(bool) | (post_R[:, 2, 2] < 0.5) | (post_root[:, 2] < floors + 0.35)
                    bterminated |= blive & fell
                    blive &= ~fell

                    if h == 9:
                        alive_at_h10 = blive.copy()
                    elif h == 29:
                        alive_at_h30 = blive.copy()

                    bphase_cam += 30
                    if bphase_cam >= 50:
                        bphase_cam -= 50
                        next_when = (tick + 1) * DT
                        if next_when < seconds - 1e-6:
                            capture_depth_frame(sim_ctx, bbank, next_when, blive)

                if not disturbed and arm == "Fresh50Hz":
                    ref_fresh_10 = np.stack(rec_fresh_actions, axis=1)  # (N, 10, 29)
                    ref_toes_z_10 = np.stack(rec_toes_z, axis=1)        # (N, 10, 2)
                    if ref_orig_10 is None:
                        ref_orig_10 = ref_fresh_10.copy()
                    live_m = alive_at_btick
                    l2_by_h = [
                        float(np.linalg.norm(ref_orig_10[live_m, h_i] - ref_fresh_10[live_m, h_i], axis=1).mean())
                        if np.any(live_m) else 0.0
                        for h_i in range(10)
                    ]
                    horizon_disagreement[pname] = dict(
                        branch_tick=btick,
                        alive_at_btick=int(alive_at_btick.sum()),
                        l2_by_h=l2_by_h,
                    )

                post_root = npcopy(sim.robot_root_states)
                dz = post_root[:, 2] - b_init_root[:, 2]
                passed_mask = blive & (~bterminated) & (dz >= 0.80)
                replay_audit.append(dict(
                    phase=pname, arm=arm, disturbed=disturbed,
                    alive_at_btick=int(alive_at_btick.sum()),
                    alive_at_h10=int(alive_at_h10.sum()),
                    alive_at_h30=int(alive_at_h30.sum()),
                    prefix_max_pos_err_m=round(prefix_pos_err_m, 6),
                ))
                for g_idx, g in enumerate(geoms):
                    branch_results.append(dict(
                        phase=pname,
                        branch_tick=btick,
                        geom_id=g["geom_id"],
                        arm=arm,
                        disturbed=bool(disturbed),
                        alive_at_btick=bool(alive_at_btick[g_idx]),
                        alive_at_h10=bool(alive_at_h10[g_idx]),
                        alive_at_h30=bool(alive_at_h30[g_idx]),
                        survived=bool(blive[g_idx] and not bterminated[g_idx]),
                        ascent_080=bool(passed_mask[g_idx]),
                        dz_m=round(float(dz[g_idx]), 4),
                        clearance_err_m=round(float(min_clear_err[g_idx]), 4),
                        first_corr_latency_ticks=int(first_corr_tick[g_idx]),
                    ))
                print(
                    "[W3W4 %s phase=%s dist=%s arm=%s] alive@bt=%d/%d h10=%d/%d ascent_080=%d/%d surv=%d/%d prefix_err=%.5fm" % (
                        args.frontend, pname, int(disturbed), arm,
                        int(alive_at_btick.sum()), n, int(alive_at_h10.sum()), n,
                        int(passed_mask.sum()), n, int((blive & ~bterminated).sum()), n,
                        prefix_pos_err_m,
                    ),
                    flush=True,
                )

    report = dict(
        schema="rss2027_stage2_w3w4.v3",
        frontend=args.frontend,
        checkpoint_sha256=bundle["ckpt_sha256"],
        manifest_sha256=manifest["manifest_sha256"],
        num_geometries=n,
        nominal_pass_count=int(nom_pass_mask.sum()),
        phases=[dict(name=p, tick=t) for p, t in final_phases],
        disturbance_dv_mps=[-0.22, 0.25, 0.0],
        horizon_disagreement=horizon_disagreement,
        replay_audit=replay_audit,
        rows=branch_results,
    )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print("W3W4_DONE:", args.output, flush=True)


def run_w6_starts(args, manifest):
    """30 unseen flat command-onset scenarios measuring exact first completed step (H2)."""
    scenarios = manifest["flat_start_scenarios"]
    n = len(scenarios)
    seconds = 4.5
    steps = int(round(seconds / DT))
    seed = 86200901

    set_deterministic(seed)
    bundle = load_policy_any("dense", args.ckpt, "off", 1.0)
    sim_ctx = build_sim_env("flat", None, n, seed, delay_substeps=4, seconds=seconds, vx=0.50)
    env, sim = sim_ctx["env"], sim_ctx["sim"]
    defaults, scales, stand, pose = sim_ctx["defaults"], sim_ctx["scales"], sim_ctx["stand"], sim_ctx["pose"]

    bank, initial_root = reset_env_standing(sim_ctx, n, seed)
    ctrl = BatchedPolicyController(bundle, n, pose, seed=seed, refresh_ticks=1, commit_ticks=1, blend=True)

    live = np.ones(n, dtype=bool)
    first_ready = None
    last_target = np.repeat(stand[None], n, axis=0)
    phase = 0
    hold_ticks = np.array([s["hold_ticks"] for s in scenarios], dtype=int)
    cmd_vxs = np.array([s["cmd_vx"] for s in scenarios], dtype=np.float32)

    # First-step completion detector: after hold_tick, swing-foot liftoff (force < 5 N)
    # followed by stable touchdown lasting >= 100 ms (5 consecutive ticks > 10 N).
    lifted = np.zeros((n, 2), dtype=bool)
    land_consec = np.zeros((n, 2), dtype=int)
    first_step_tick = np.full(n, -1, dtype=int)
    false_start_pre = np.zeros(n, dtype=bool)
    start_x = np.zeros(n, dtype=np.float64)
    recorded_start_x = np.zeros(n, dtype=bool)

    capture_depth_frame(sim_ctx, bank, 0.0, live)
    for tick in range(steps):
        when = tick * DT
        cmd = np.zeros((n, 3), dtype=np.float32)
        active_cmd = tick >= hold_ticks
        cmd[active_cmd, 0] = cmd_vxs[active_cmd]
        env.command_manager.commands.zero_()
        env.command_manager.commands[:, 0] = torch.as_tensor(cmd[:, 0], device=env.device)
        env.command_manager.commands[:, 4] = torch.as_tensor(active_cmd.astype(np.float32), device=env.device)
        env.ref_upper_dof_pos.copy_(torch.as_tensor(pose, device=env.device))

        state114, root, q, dq, force4, fpos, fvel, toes_w = compute_state114(sim_ctx, last_target)
        f_foot = force4.reshape(n, 2, 2).sum(axis=2)  # (N, 2) total vertical force per foot
        R = quaternion_matrix(root[:, 3:7])
        vel_b = rotate(R.swapaxes(-1, -2), root[:, 7:10])

        # Record start x at command onset
        at_onset = (tick == hold_ticks) & (~recorded_start_x)
        start_x[at_onset] = root[at_onset, 0]
        recorded_start_x |= at_onset

        # Check false starts in 0.5 s window preceding command onset
        pre_win = (tick >= hold_ticks - 25) & (tick < hold_ticks) & live
        false_start_pre |= pre_win & (np.abs(vel_b[:, 0]) > 0.15)

        # Track first completed step within 2.0 s (100 ticks) after command onset
        in_win = (tick >= hold_ticks) & (tick <= hold_ticks + 100) & live & (first_step_tick < 0)
        for foot in (0, 1):
            is_air = f_foot[:, foot] < 5.0
            is_ground = f_foot[:, foot] > 10.0
            lifted[:, foot] |= in_win & is_air
            land_consec[:, foot] = np.where(in_win & lifted[:, foot] & is_ground, land_consec[:, foot] + 1, 0)
        prog_ok = (root[:, 0] - start_x) >= 0.05
        completed = in_win & (land_consec >= 5).any(axis=1) & prog_ok
        first_step_tick[completed] = tick

        act_rad, is_ready, _ = ctrl.step(tick, when, state114, cmd, bank, live)
        if is_ready and first_ready is None:
            first_ready = tick
        if act_rad is None:
            desired = np.repeat(stand[None], n, axis=0)
        else:
            alpha = min(1.0, (tick - first_ready) * DT / 0.4) if first_ready is not None else 0.0
            desired = stand[None] + alpha * (act_rad - stand[None])
        desired[:, 15:] = np.clip(desired[:, 15:], pose[None] - ARM, pose[None] + ARM)
        last_target = desired.copy()

        raw_act = torch.as_tensor((desired - defaults) / scales, dtype=torch.float32, device=env.device)
        env.step({"actions": raw_act})
        post_root = npcopy(sim.robot_root_states)
        post_R = quaternion_matrix(post_root[:, 3:7])
        fell = npcopy(env.reset_buf).astype(bool) | (post_R[:, 2, 2] < 0.5) | (post_root[:, 2] < 0.35)
        live &= ~fell

        phase += 30
        if phase >= 50:
            phase -= 50
            next_when = (tick + 1) * DT
            if next_when < seconds - 1e-6:
                capture_depth_frame(sim_ctx, bank, next_when, live)

    rows = []
    for i, sc in enumerate(scenarios):
        completed = bool(first_step_tick[i] >= 0 and live[i])
        dt_s = float((first_step_tick[i] - sc["hold_ticks"]) * DT) if completed else 2.0
        rows.append(dict(
            scenario_id=sc["scenario_id"],
            seed=sc["seed"],
            hold_s=sc["hold_s"],
            cmd_vx=sc["cmd_vx"],
            survived=bool(live[i]),
            completed_step=completed,
            failed_start=not completed,
            restricted_time_s=round(min(2.0, dt_s), 4),
            false_start_pre=bool(false_start_pre[i]),
        ))
    rmt = float(np.mean([r["restricted_time_s"] for r in rows]))
    fail_rate = float(np.mean([r["failed_start"] for r in rows]))
    false_rate = float(np.mean([r["false_start_pre"] for r in rows]))
    report = dict(
        schema="rss2027_stage2_w6_starts.v1",
        tag=args.arm_name,
        ckpt=str(args.ckpt),
        checkpoint_sha256=bundle["ckpt_sha256"],
        recipe=bundle["recipe"],
        cfg_mode="off",
        cfg_scale=1.0,
        n_scenarios=n,
        restricted_mean_time_s=round(rmt, 4),
        failed_start_count=sum(r["failed_start"] for r in rows),
        failed_start_rate=round(fail_rate, 4),
        false_start_rate=round(false_rate, 4),
        survived=sum(r["survived"] for r in rows),
        rows=rows,
    )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(
        "[W6_STARTS %s] rmt=%.3fs fail=%d/%d (%.1f%%) false_pre=%d/%d surv=%d/%d" % (
            args.arm_name, rmt, report["failed_start_count"], n, 100.0 * fail_rate,
            sum(r["false_start_pre"] for r in rows), n, report["survived"], n,
        ),
        flush=True,
    )


def run_w6_starts_batch(args, manifest):
    """Evaluate multiple W6 checkpoints on 30 unseen flat starts inside ONE IsaacGym lifetime."""
    scenarios = manifest["flat_start_scenarios"]
    n = len(scenarios)
    seconds = 4.5
    steps = int(round(seconds / DT))
    seed = 86200901

    set_deterministic(seed)
    sim_ctx = build_sim_env("flat", None, n, seed, delay_substeps=4, seconds=seconds, vx=0.50)
    env, sim = sim_ctx["env"], sim_ctx["sim"]
    defaults, scales, stand, pose = sim_ctx["defaults"], sim_ctx["scales"], sim_ctx["stand"], sim_ctx["pose"]

    hold_ticks = np.array([s["hold_ticks"] for s in scenarios], dtype=int)
    cmd_vxs = np.array([s["cmd_vx"] for s in scenarios], dtype=np.float32)

    out_dir = args.output
    out_dir.mkdir(parents=True, exist_ok=True)
    for spec in args.batch_specs:
        tag, ckpt_s = spec.split(":", 1)
        ckpt = Path(ckpt_s)
        dest = out_dir / ("%s.json" % tag)
        set_deterministic(seed)
        bundle = load_policy_any("dense", ckpt, "off", 1.0)
        bank, _ = reset_env_standing(sim_ctx, n, seed)
        ctrl = BatchedPolicyController(bundle, n, pose, seed=seed, refresh_ticks=1, commit_ticks=1, blend=True)

        live = np.ones(n, dtype=bool)
        first_ready = None
        last_target = np.repeat(stand[None], n, axis=0)
        phase = 0
        lifted = np.zeros((n, 2), dtype=bool)
        land_consec = np.zeros((n, 2), dtype=int)
        first_step_tick = np.full(n, -1, dtype=int)
        false_start_pre = np.zeros(n, dtype=bool)
        false_vel_consec = np.zeros(n, dtype=int)
        false_start_sustained = np.zeros(n, dtype=bool)
        hold_ref_x = np.zeros(n, dtype=np.float64)
        recorded_hold_ref_x = np.zeros(n, dtype=bool)
        start_x = np.zeros(n, dtype=np.float64)
        recorded_start_x = np.zeros(n, dtype=bool)

        capture_depth_frame(sim_ctx, bank, 0.0, live)
        for tick in range(steps):
            when = tick * DT
            cmd = np.zeros((n, 3), dtype=np.float32)
            active_cmd = tick >= hold_ticks
            cmd[active_cmd, 0] = cmd_vxs[active_cmd]
            env.command_manager.commands.zero_()
            env.command_manager.commands[:, 0] = torch.as_tensor(cmd[:, 0], device=env.device)
            env.command_manager.commands[:, 4] = torch.as_tensor(active_cmd.astype(np.float32), device=env.device)
            env.ref_upper_dof_pos.copy_(torch.as_tensor(pose, device=env.device))

            state114, root, q, dq, force4, fpos, fvel, _ = compute_state114(sim_ctx, last_target)
            f_foot = force4.reshape(n, 2, 2).sum(axis=2)
            R = quaternion_matrix(root[:, 3:7])
            vel_b = rotate(R.swapaxes(-1, -2), root[:, 7:10])

            at_pre_start = (tick == hold_ticks - 25) & (~recorded_hold_ref_x)
            hold_ref_x[at_pre_start] = root[at_pre_start, 0]
            recorded_hold_ref_x |= at_pre_start

            at_onset = (tick == hold_ticks) & (~recorded_start_x)
            start_x[at_onset] = root[at_onset, 0]
            recorded_start_x |= at_onset

            pre_win = (tick >= hold_ticks - 25) & (tick < hold_ticks) & live
            false_start_pre |= pre_win & (np.abs(vel_b[:, 0]) > 0.15)
            false_vel_consec = np.where(pre_win & (np.abs(vel_b[:, 0]) >= 0.25), false_vel_consec + 1, 0)
            false_start_sustained |= (false_vel_consec >= 5) | (pre_win & (np.abs(root[:, 0] - hold_ref_x) > 0.10))

            in_win = (tick >= hold_ticks) & (tick <= hold_ticks + 100) & live & (first_step_tick < 0)
            for foot in (0, 1):
                lifted[:, foot] |= in_win & (f_foot[:, foot] < 5.0)
                land_consec[:, foot] = np.where(in_win & lifted[:, foot] & (f_foot[:, foot] > 10.0), land_consec[:, foot] + 1, 0)
            prog_ok = (root[:, 0] - start_x) >= 0.05
            completed = in_win & (land_consec >= 5).any(axis=1) & prog_ok
            first_step_tick[completed] = tick

            act_rad, is_ready, _ = ctrl.step(tick, when, state114, cmd, bank, live)
            if is_ready and first_ready is None:
                first_ready = tick
            if act_rad is None:
                desired = np.repeat(stand[None], n, axis=0)
            else:
                alpha = min(1.0, (tick - first_ready) * DT / 0.4) if first_ready is not None else 0.0
                desired = stand[None] + alpha * (act_rad - stand[None])
            desired[:, 15:] = np.clip(desired[:, 15:], pose[None] - ARM, pose[None] + ARM)
            last_target = desired.copy()

            raw_act = torch.as_tensor((desired - defaults) / scales, dtype=torch.float32, device=env.device)
            env.step({"actions": raw_act})
            post_root = npcopy(sim.robot_root_states)
            post_R = quaternion_matrix(post_root[:, 3:7])
            fell = npcopy(env.reset_buf).astype(bool) | (post_R[:, 2, 2] < 0.5) | (post_root[:, 2] < 0.35)
            live &= ~fell

            phase += 30
            if phase >= 50:
                phase -= 50
                next_when = (tick + 1) * DT
                if next_when < seconds - 1e-6:
                    capture_depth_frame(sim_ctx, bank, next_when, live)

        rows = []
        for i, sc in enumerate(scenarios):
            completed = bool(first_step_tick[i] >= 0 and live[i])
            dt_s = float((first_step_tick[i] - sc["hold_ticks"]) * DT) if completed else 2.0
            rows.append(dict(
                scenario_id=sc["scenario_id"], seed=sc["seed"], hold_s=sc["hold_s"], cmd_vx=sc["cmd_vx"],
                survived=bool(live[i]), completed_step=completed, failed_start=not completed,
                restricted_time_s=round(min(2.0, dt_s), 4),
                false_start_pre=bool(false_start_pre[i]),
                false_start_sustained=bool(false_start_sustained[i]),
            ))
        rmt = float(np.mean([r["restricted_time_s"] for r in rows]))
        fail_rate = float(np.mean([r["failed_start"] for r in rows]))
        false_rate = float(np.mean([r["false_start_pre"] for r in rows]))
        false_sust_rate = float(np.mean([r["false_start_sustained"] for r in rows]))
        report = dict(
            schema="rss2027_stage2_w6_starts.v2", tag=tag, ckpt=str(ckpt),
            checkpoint_sha256=bundle["ckpt_sha256"], recipe=bundle["recipe"],
            cfg_mode="off", cfg_scale=1.0, n_scenarios=n,
            restricted_mean_time_s=round(rmt, 4),
            failed_start_count=sum(r["failed_start"] for r in rows),
            failed_start_rate=round(fail_rate, 4),
            false_start_rate=round(false_rate, 4),
            false_start_sustained_rate=round(false_sust_rate, 4),
            survived=sum(r["survived"] for r in rows), rows=rows,
        )
        dest.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
        print("[W6_STARTS %s] rmt=%.3fs fail=%d/%d (%.1f%%) false_sust=%d/%d false_1tick=%d/%d surv=%d/%d" % (
            tag, rmt, report["failed_start_count"], n, 100.0 * fail_rate,
            sum(r["false_start_sustained"] for r in rows), n,
            sum(r["false_start_pre"] for r in rows), n, report["survived"], n), flush=True)


def run_w6_stairs_batch(args, manifest):
    """Evaluate multiple W6 checkpoints on 30 held-out geometries inside ONE IsaacGym lifetime."""
    geoms = manifest["heldout_geometries"]
    n = len(geoms)
    seconds = 10.0
    vx = 0.50
    steps = int(round(seconds / DT))

    set_deterministic(args.init_seeds[0])
    sim_ctx = build_sim_env("stairs", geoms, n, args.init_seeds[0], delay_substeps=4, seconds=seconds, vx=vx)
    env, sim = sim_ctx["env"], sim_ctx["sim"]
    defaults, scales, stand, pose = sim_ctx["defaults"], sim_ctx["scales"], sim_ctx["stand"], sim_ctx["pose"]

    out_dir = args.output
    out_dir.mkdir(parents=True, exist_ok=True)
    for spec in args.batch_specs:
        tag, ckpt_s = spec.split(":", 1)
        ckpt = Path(ckpt_s)
        dest = out_dir / ("%s.json" % tag)
        bundle = load_policy_any("dense", ckpt, "off", 1.0)
        all_rows = []
        for init_seed in args.init_seeds:
            set_deterministic(init_seed)
            bank, initial_root = reset_env_standing(sim_ctx, n, init_seed)
            edges, floors, treads = probe_stair_edges(sim_ctx, initial_root)
            ctrl = BatchedPolicyController(bundle, n, pose, seed=init_seed, refresh_ticks=1, commit_ticks=1, blend=True)
            live = np.ones(n, dtype=bool)
            terminated = np.zeros(n, dtype=bool)
            first_ready = None
            last_target = np.repeat(stand[None], n, axis=0)
            final_z = np.zeros(n, dtype=np.float64)
            phase = 0
            capture_depth_frame(sim_ctx, bank, 0.0, live)
            for tick in range(steps):
                when = tick * DT
                env.command_manager.commands.zero_()
                env.command_manager.commands[:, 0] = vx
                env.command_manager.commands[:, 4] = 1.0
                env.ref_upper_dof_pos.copy_(torch.as_tensor(pose, device=env.device))
                state114, root, q, dq, force4, fpos, fvel, _ = compute_state114(sim_ctx, last_target)
                cmd = np.zeros((n, 3), dtype=np.float32)
                if first_ready is not None and (tick - first_ready) * DT > 0.4:
                    cmd[:, 0] = vx
                act_rad, is_ready, _ = ctrl.step(tick, when, state114, cmd, bank, live)
                if is_ready and first_ready is None:
                    first_ready = tick
                if act_rad is None:
                    desired = np.repeat(stand[None], n, axis=0)
                else:
                    alpha = min(1.0, (tick - first_ready) * DT / 0.4) if first_ready is not None else 0.0
                    desired = stand[None] + alpha * (act_rad - stand[None])
                desired[:, 15:] = np.clip(desired[:, 15:], pose[None] - ARM, pose[None] + ARM)
                last_target = desired.copy()
                raw_act = torch.as_tensor((desired - defaults) / scales, dtype=torch.float32, device=env.device)
                env.step({"actions": raw_act})
                post_root = npcopy(sim.robot_root_states)
                post_R = quaternion_matrix(post_root[:, 3:7])
                fell = npcopy(env.reset_buf).astype(bool) | (post_R[:, 2, 2] < 0.5) | (post_root[:, 2] < floors + 0.35)
                terminated |= live & fell
                live &= ~fell
                final_z = np.where(live, post_root[:, 2] - initial_root[:, 2], final_z)
                phase += 30
                if phase >= 50:
                    phase -= 50
                    next_when = (tick + 1) * DT
                    if next_when < seconds - 1e-6:
                        capture_depth_frame(sim_ctx, bank, next_when, live)
            for g_idx, g in enumerate(geoms):
                survived = bool(live[g_idx] and not terminated[g_idx])
                all_rows.append(dict(
                    geom_id=g["geom_id"], level=g["level"], init_seed=init_seed,
                    survived=survived, ascent_080=bool(survived and final_z[g_idx] >= 0.80),
                    dz_m=round(float(final_z[g_idx]), 4),
                ))
        passed = sum(r["ascent_080"] for r in all_rows)
        report = dict(
            schema="rss2027_stage2_w6_stairs.v1", tag=tag, ckpt=str(ckpt),
            checkpoint_sha256=bundle["ckpt_sha256"], recipe=bundle["recipe"],
            cfg_mode="off", cfg_scale=1.0, manifest_sha256=manifest["manifest_sha256"],
            total_trials=len(all_rows), ascent_080_passed=passed,
            ascent_080_rate=passed / max(1, len(all_rows)),
            survived=sum(r["survived"] for r in all_rows), rows=all_rows,
        )
        dest.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
        print("[W6_STAIRS %s] ascent_080=%d/%d (%.1f%%) surv=%d/%d" % (
            tag, passed, len(all_rows), 100.0 * passed / len(all_rows), report["survived"], len(all_rows)), flush=True)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--mode", required=True, choices=("w1w2", "w3w4", "w6_starts", "w6_stairs", "w6_starts_batch", "w6_stairs_batch"))
    p.add_argument("--manifest", type=Path, required=True)
    p.add_argument("--frontend", choices=("dense", "sparse"), default="dense")
    p.add_argument("--ckpt", type=Path, default=None)
    p.add_argument("--normalizer", type=Path, default=None)
    p.add_argument("--cfg-mode", default=None)
    p.add_argument("--cfg-scale", type=float, default=None)
    p.add_argument("--arm-name", default="arm")
    p.add_argument("--refresh-ticks", type=int, default=1)
    p.add_argument("--commit-ticks", type=int, default=1)
    p.add_argument("--blend-off", action="store_true")
    p.add_argument("--no-reproj", action="store_true")
    p.add_argument("--odom-drift", type=float, default=0.0)
    p.add_argument("--delay-substeps", type=int, default=4)
    p.add_argument("--init-seeds", type=int, nargs="+", default=[901, 902, 903, 904])
    p.add_argument("--batch-specs", nargs="+", default=[])
    p.add_argument("--output", type=Path, required=True)
    args = p.parse_args()

    manifest = json.loads(args.manifest.read_text())
    if args.mode in ("w1w2", "w6_stairs"):
        run_w1w2_arm(args, manifest)
    elif args.mode == "w3w4":
        run_w3w4_branching(args, manifest)
    elif args.mode == "w6_starts":
        run_w6_starts(args, manifest)
    elif args.mode == "w6_starts_batch":
        run_w6_starts_batch(args, manifest)
    elif args.mode == "w6_stairs_batch":
        run_w6_stairs_batch(args, manifest)


if __name__ == "__main__":
    main()
