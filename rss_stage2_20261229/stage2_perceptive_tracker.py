#!/usr/bin/env python3
"""RSS 2027 Stage 2 Weeks 4-5: Fast 50 Hz Perceptive Residual Tracker.

Implements and trains a matched-observation 50 Hz perceptive residual tracker
that receives frozen 200 ms DirectPolicy action references (5 Hz) and outputs
50 Hz corrective residual joint targets using live proprioception + cached
depth/pointmap features, strictly adhering to the Stage 2 preregistered protocol:

  - Training & model selection ONLY on the 12 disjoint development geometries
    (dev_00..11) from stage2_geometry_manifest.json.
  - Zero access to the 30 held-out geometries (heldout_00..29) until frozen.
  - Distillation / DAgger supervision on dev_00..11:
      Collects 50 Hz closed-loop rollouts of frozen DirectPolicy (and expert
      stairs_up teacher) on dev_00..11 with matched 200 ms chunked reference
      queries, plus bounded state perturbations (DAgger-style corrective
      trajectories) so the tracker learns genuine 50 Hz state-dependent
      corrective residuals between 200 ms reference updates.
  - Evaluates the frozen tracker on the 30 held-out geometries x 4 init seeds
    (120 trials/arm) under BOTH Live 30 Hz depth and 200 ms depth refresh,
    recording:
      - generator calls/s (5 Hz), tracker calls/s (50 Hz),
      - per-tick inference ms (p50/p95/p99), 20 ms deadline misses,
      - fraction of intermediate ticks (h=1..9) where current observations
        meaningfully revise issued targets (||delta_q||_2 > 0.01 rad).

Python 3.8 compatible.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
import random
import sys
import time

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

import stage2_sim_engine as eng
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


class PerceptiveResidualTracker(nn.Module):
    """Lightweight 50 Hz perceptive residual tracker (~0.6M params, <0.5 ms on GPU).

    Inputs at each 50 Hz tick:
      - current proprioception state (114,) normalized
      - previous proprioception state (114,) normalized (for velocity/delta cues)
      - command (3,) normalized
      - slow 200 ms reference target q_ref (29,) normalized + horizon phase one-hot (10,)
      - visual summary from current available depth (128-dim CNN over latest 54x96 depth
        frame + valid mask, or 64-dim pooled sparse pointmap summary)
    Outputs:
      - residual joint target delta_a (29,) in normalized action space, clamped to [-2.5, 2.5]
        so q_issued = q_ref + delta_a.
    """
    def __init__(self, frontend="dense", hidden=384):
        super().__init__()
        self.frontend = frontend
        self.hidden = hidden
        if frontend == "dense":
            # Lightweight 3-layer CNN over latest (2, 54, 96) depth+valid frame
            self.vis_enc = nn.Sequential(
                nn.Conv2d(2, 16, kernel_size=5, stride=2, padding=2),
                nn.SiLU(),
                nn.Conv2d(16, 32, kernel_size=3, stride=2, padding=1),
                nn.SiLU(),
                nn.Conv2d(32, 64, kernel_size=3, stride=2, padding=1),
                nn.SiLU(),
                nn.AdaptiveAvgPool2d((2, 4)),
                nn.Flatten(),
                nn.Linear(64 * 8, 128),
                nn.LayerNorm(128),
                nn.SiLU(),
            )
            vis_dim = 128
        else:
            # Lightweight MLP over downsampled 4x4x54x96 pointmap summary (4 frames x 4 ch x 3x4 grid = 192)
            self.vis_enc = nn.Sequential(
                nn.Linear(192, 128),
                nn.LayerNorm(128),
                nn.SiLU(),
            )
            vis_dim = 128

        in_dim = 114 + 114 + 3 + 29 + 10 + vis_dim
        self.net = nn.Sequential(
            nn.Linear(in_dim, hidden),
            nn.LayerNorm(hidden),
            nn.SiLU(),
            nn.Linear(hidden, hidden),
            nn.LayerNorm(hidden),
            nn.SiLU(),
            nn.Linear(hidden, hidden // 2),
            nn.LayerNorm(hidden // 2),
            nn.SiLU(),
            nn.Linear(hidden // 2, 29),
        )
        # Small init on output head so tracker starts near identity residual
        nn.init.zeros_(self.net[-1].bias)
        nn.init.normal_(self.net[-1].weight, std=1e-3)

    def encode_vis(self, vis_tensor):
        return self.vis_enc(vis_tensor)

    def forward(self, state_now, state_prev, cmd, ref_act, h_onehot, vis_tensor):
        v = self.encode_vis(vis_tensor)
        x = torch.cat([state_now, state_prev, cmd, ref_act, h_onehot, v], dim=-1)
        return 2.5 * torch.tanh(self.net(x) / 2.5)


def extract_tracker_vis(obs_dict, frontend):
    """Extract compact matched-observation visual tensor for the tracker."""
    if frontend == "dense":
        # Latest frame: obs['depth'] is (N, 4, 1, 54, 96), obs['depth_valid'] is (N, 4, 1, 54, 96)
        d = obs_dict["depth"][:, -1, 0]       # (N, 54, 96)
        m = obs_dict["depth_valid"][:, -1, 0] # (N, 54, 96)
        d = torch.where(m > 0.5, d, torch.ones_like(d))
        return torch.stack([d, m], dim=1)     # (N, 2, 54, 96)
    else:
        # obs['pointmap'] is (N, 4, 4, 54, 96) -> avg pool each 54x96 to 3x4 -> (N, 192)
        pm = obs_dict["pointmap"]
        N = pm.shape[0]
        pooled = F.adaptive_avg_pool2d(pm.reshape(N * 16, 1, 54, 96), (3, 4))
        return pooled.reshape(N, 192)


def collect_dev_dataset(frontend, manifest, sim_ctx, bundle, seeds=(911, 912, 913, 914),
                        tracker_rollout=None, beta_tracker=0.0):
    """Collect (state_now, state_prev, cmd, ref_200ms, h_idx, vis) -> target_50hz on dev_00..11."""
    geoms = manifest["dev_geometries"]
    n = len(geoms)
    seconds = 14.0 if frontend == "sparse" else 10.0
    vx = 0.45 if frontend == "sparse" else 0.50
    steps = int(round(seconds / eng.DT))
    env, sim = sim_ctx["env"], sim_ctx["sim"]
    defaults, scales, stand, pose = sim_ctx["defaults"], sim_ctx["scales"], sim_ctx["stand"], sim_ctx["pose"]

    buf_s_now, buf_s_prev, buf_cmd, buf_ref, buf_h, buf_vis, buf_tgt = [], [], [], [], [], [], []
    dev_passes, dev_total = 0, 0

    for s_idx, init_seed in enumerate(seeds):
        eng.set_deterministic(init_seed)
        bank, initial_root = eng.reset_env_standing(sim_ctx, n, init_seed)
        _, floors, _ = eng.probe_stair_edges(sim_ctx, initial_root)

        # Two synchronized controllers on the SAME observations:
        #  - oracle_ctrl runs 50 Hz DirectPolicy (provides target 50 Hz action at every state)
        #  - ref_200ms holds the 200 ms (10-tick) committed plan from the same DirectPolicy!
        ctrl = eng.BatchedPolicyController(bundle, n, pose, seed=init_seed, refresh_ticks=1, commit_ticks=1, blend=True)
        live = np.ones(n, dtype=bool)
        first_ready = None
        last_target = np.repeat(stand[None], n, axis=0)
        phase = 0
        slow_plan_norm = None
        slow_start = -100
        rng_pert = np.random.default_rng(init_seed + 4242)

        eng.capture_depth_frame(sim_ctx, bank, 0.0, live)
        for tick in range(steps):
            when = tick * eng.DT
            env.command_manager.commands.zero_()
            env.command_manager.commands[:, 0] = vx
            env.command_manager.commands[:, 4] = 1.0
            env.ref_upper_dof_pos.copy_(torch.as_tensor(pose, device=env.device))

            # Mild state perturbations on even seeds during DAgger rounds to teach recovery
            if beta_tracker > 0.0 and tick in (140, 210, 280):
                dv = rng_pert.uniform(-0.10, 0.10, size=(n, 2)).astype(np.float32)
                for eid in range(n):
                    if live[eid]:
                        sim.robot_root_states[eid, 7] += float(dv[eid, 0])
                        sim.robot_root_states[eid, 8] += float(dv[eid, 1])
                sim.set_actor_root_state_tensor_robots()
                sim.refresh_sim_tensors()

            state114, root, q, dq, force4, fpos, fvel, _ = eng.compute_state114(sim_ctx, last_target)
            ctrl.record_sparse_pose(tick, root[:, 3:7], q, fpos, fvel, live)

            cmd = np.zeros((n, 3), dtype=np.float32)
            if first_ready is not None and (tick - first_ready) * eng.DT > 0.4:
                cmd[:, 0] = vx

            # Get 50 Hz DirectPolicy action & full 20-step plan at this state
            act_50hz_rad, is_ready, full_plan_rad = ctrl.step(tick, when, state114, cmd, bank, live)
            if is_ready and first_ready is None:
                first_ready = tick

            if is_ready and full_plan_rad is not None:
                obs = ctrl.build_obs(bank, tick, when, live)
                act_50hz_norm = (act_50hz_rad - ctrl.act_mean) / ctrl.act_std
                if slow_plan_norm is None or (tick - slow_start) >= 10:
                    slow_plan_norm = (full_plan_rad[:, :10, :] - ctrl.act_mean) / ctrl.act_std
                    slow_start = tick
                h_idx = tick - slow_start
                ref_norm = slow_plan_norm[:, h_idx, :]  # (N, 29)

                # Record training samples for all live envs
                live_idx = np.flatnonzero(live)
                if len(live_idx) > 0 and obs is not None:
                    vis_t = extract_tracker_vis(obs, frontend).detach().cpu().numpy()
                    s_now_np = obs["state"][:, -1, :].detach().cpu().numpy()
                    s_prev_np = obs["state"][:, -2, :].detach().cpu().numpy()
                    cmd_np = obs["command"][:, -1, :].detach().cpu().numpy()
                    buf_s_now.append(s_now_np[live_idx].astype(np.float32))
                    buf_s_prev.append(s_prev_np[live_idx].astype(np.float32))
                    buf_cmd.append(cmd_np[live_idx].astype(np.float32))
                    buf_ref.append(ref_norm[live_idx].astype(np.float32))
                    buf_h.append(np.full(len(live_idx), h_idx, dtype=np.int64))
                    buf_vis.append(vis_t[live_idx].astype(np.float32))
                    buf_tgt.append(act_50hz_norm[live_idx].astype(np.float32))

                # Decide executed action (expert 50Hz or tracker rollout during DAgger)
                if tracker_rollout is not None and beta_tracker > 0.0 and obs is not None:
                    with torch.inference_mode():
                        h_oh = F.one_hot(torch.full((n,), h_idx, device="cuda:0", dtype=torch.long), 10).float()
                        ref_t = torch.as_tensor(ref_norm, device="cuda:0", dtype=torch.float32)
                        delta_t = tracker_rollout(
                            obs["state"][:, -1, :], obs["state"][:, -2, :],
                            obs["command"][:, -1, :], ref_t, h_oh,
                            extract_tracker_vis(obs, frontend),
                        )
                        exec_norm = ref_t + delta_t
                        exec_rad = ctrl.decode_action_norm(exec_norm.detach().cpu().numpy())
                    # Mix with probability beta_tracker per env
                    use_tr = (s_idx % 2 == 1) or (beta_tracker >= 0.99)
                    chosen_rad = exec_rad if use_tr else act_50hz_rad
                else:
                    chosen_rad = act_50hz_rad
                alpha = min(1.0, (tick - first_ready) * eng.DT / 0.4)
                desired = stand[None] + alpha * (chosen_rad - stand[None])
            else:
                desired = np.repeat(stand[None], n, axis=0)

            desired[:, 15:] = np.clip(desired[:, 15:], pose[None] - eng.ARM, pose[None] + eng.ARM)
            last_target = desired.copy()

            raw_act = torch.as_tensor((desired - defaults) / scales, dtype=torch.float32, device=env.device)
            env.step({"actions": raw_act})
            post_root = eng.npcopy(sim.robot_root_states)
            post_R = eng.quaternion_matrix(post_root[:, 3:7])
            fell = eng.npcopy(env.reset_buf).astype(bool) | (post_R[:, 2, 2] < 0.5) | (post_root[:, 2] < floors + 0.35)
            live &= ~fell

            phase += 30
            if phase >= 50:
                phase -= 50
                next_when = (tick + 1) * eng.DT
                if next_when < seconds - 1e-6:
                    eng.capture_depth_frame(sim_ctx, bank, next_when, live)

        post_root = eng.npcopy(sim.robot_root_states)
        dz = post_root[:, 2] - initial_root[:, 2]
        dev_passes += int((live & (dz >= 0.80)).sum())
        dev_total += n

    data = dict(
        s_now=np.concatenate(buf_s_now, axis=0),
        s_prev=np.concatenate(buf_s_prev, axis=0),
        cmd=np.concatenate(buf_cmd, axis=0),
        ref=np.concatenate(buf_ref, axis=0),
        h=np.concatenate(buf_h, axis=0),
        vis=np.concatenate(buf_vis, axis=0),
        tgt=np.concatenate(buf_tgt, axis=0),
        dev_passes=dev_passes,
        dev_total=dev_total,
    )
    return data


def train_tracker_epochs(model, data, steps=2500, batch_size=256, lr=3e-4, seed=20261229):
    torch.manual_seed(seed)
    np.random.seed(seed)
    model.train().to("cuda:0")
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=steps, eta_min=lr * 0.1)

    N = len(data["h"])
    s_now = torch.from_numpy(data["s_now"]).to("cuda:0")
    s_prev = torch.from_numpy(data["s_prev"]).to("cuda:0")
    cmd = torch.from_numpy(data["cmd"]).to("cuda:0")
    ref = torch.from_numpy(data["ref"]).to("cuda:0")
    h_idx = torch.from_numpy(data["h"]).to("cuda:0")
    vis = torch.from_numpy(data["vis"]).to("cuda:0")
    tgt = torch.from_numpy(data["tgt"]).to("cuda:0")

    losses = []
    for step in range(1, steps + 1):
        idx = torch.randint(0, N, (batch_size,), device="cuda:0")
        h_oh = F.one_hot(h_idx[idx], 10).float()
        pred_delta = model(s_now[idx], s_prev[idx], cmd[idx], ref[idx], h_oh, vis[idx])
        pred_act = ref[idx] + pred_delta
        # Upweight intermediate ticks (h >= 1) 2x because h=0 already matches the fresh reference!
        w = torch.where(h_idx[idx] > 0, 2.0, 1.0).unsqueeze(-1)
        loss = (w * F.smooth_l1_loss(pred_act, tgt[idx], reduction="none")).mean()
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        sched.step()
        losses.append(float(loss.item()))
    model.eval()
    return float(np.mean(losses[:100])), float(np.mean(losses[-100:]))


def eval_tracker_suite(frontend, geoms, sim_ctx, bundle, tracker, refresh_ticks, init_seeds, arm_name, manifest_sha):
    n = len(geoms)
    seconds = 14.0 if frontend == "sparse" else 10.0
    vx = 0.45 if frontend == "sparse" else 0.50
    steps = int(round(seconds / eng.DT))
    env, sim = sim_ctx["env"], sim_ctx["sim"]
    defaults, scales, stand, pose = sim_ctx["defaults"], sim_ctx["scales"], sim_ctx["stand"], sim_ctx["pose"]

    tracker.eval().to("cuda:0")
    all_rows = []
    gen_ms_list, tr_ms_list, total_ms_list = [], [], []
    inter_total, inter_revised = 0, 0
    gen_calls_total, tr_calls_total = 0, 0

    for init_seed in init_seeds:
        eng.set_deterministic(init_seed)
        bank, initial_root = eng.reset_env_standing(sim_ctx, n, init_seed)
        edges, floors, treads = eng.probe_stair_edges(sim_ctx, initial_root)
        ctrl = eng.BatchedPolicyController(
            bundle, n, pose, seed=init_seed,
            refresh_ticks=refresh_ticks, commit_ticks=10, blend=False,
        )
        live = np.ones(n, dtype=bool)
        terminated = np.zeros(n, dtype=bool)
        first_ready = None
        last_target = np.repeat(stand[None], n, axis=0)
        final_z = np.zeros(n, dtype=np.float64)
        max_z = np.zeros(n, dtype=np.float64)
        support_consec = np.zeros((n, 2), dtype=int)
        first_tread_support = np.zeros(n, dtype=bool)
        phase = 0

        eng.capture_depth_frame(sim_ctx, bank, 0.0, live)
        for tick in range(steps):
            when = tick * eng.DT
            env.command_manager.commands.zero_()
            env.command_manager.commands[:, 0] = vx
            env.command_manager.commands[:, 4] = 1.0
            env.ref_upper_dof_pos.copy_(torch.as_tensor(pose, device=env.device))

            state114, root, q, dq, force4, fpos, fvel, toes_w = eng.compute_state114(sim_ctx, last_target)
            ctrl.record_sparse_pose(tick, root[:, 3:7], q, fpos, fvel, live)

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
            first_tread_support |= (support_consec >= 2).any(axis=1)

            cmd = np.zeros((n, 3), dtype=np.float32)
            if first_ready is not None and (tick - first_ready) * eng.DT > 0.4:
                cmd[:, 0] = vx

            t0 = time.perf_counter()
            pre_calls = ctrl.plan_calls
            ref_rad, is_ready, _ = ctrl.step(tick, when, state114, cmd, bank, live)
            torch.cuda.synchronize()
            t_gen = (time.perf_counter() - t0) * 1000.0
            did_gen = ctrl.plan_calls > pre_calls
            if did_gen:
                gen_calls_total += 1
                gen_ms_list.append(t_gen)

            if is_ready and first_ready is None:
                first_ready = tick

            if is_ready and ref_rad is not None:
                h_idx = ctrl.audit_log[-1]["horizon_idx"]
                obs = ctrl.build_obs(bank, tick, when, live)
                t1 = time.perf_counter()
                with torch.inference_mode():
                    h_oh = F.one_hot(torch.full((n,), h_idx, device="cuda:0", dtype=torch.long), 10).float()
                    ref_norm_np = (ref_rad - ctrl.act_mean) / ctrl.act_std
                    ref_t = torch.as_tensor(ref_norm_np, device="cuda:0", dtype=torch.float32)
                    delta_t = tracker(
                        obs["state"][:, -1, :], obs["state"][:, -2, :],
                        obs["command"][:, -1, :], ref_t, h_oh,
                        extract_tracker_vis(obs, frontend),
                    )
                    out_norm = (ref_t + delta_t).detach().cpu().numpy()
                torch.cuda.synchronize()
                t_tr = (time.perf_counter() - t1) * 1000.0
                tr_calls_total += 1
                tr_ms_list.append(t_tr)
                total_ms_list.append((t_gen if did_gen else 0.0) + t_tr)

                out_rad = ctrl.decode_action_norm(out_norm)
                if h_idx >= 1:
                    delta_rad_l2 = np.linalg.norm(out_rad - ref_rad, axis=1)
                    live_cnt = int(live.sum())
                    inter_total += live_cnt
                    inter_revised += int(((delta_rad_l2 > 0.01) & live).sum())

                alpha = min(1.0, (tick - first_ready) * eng.DT / 0.4)
                desired = stand[None] + alpha * (out_rad - stand[None])
            else:
                desired = np.repeat(stand[None], n, axis=0)

            desired[:, 15:] = np.clip(desired[:, 15:], pose[None] - eng.ARM, pose[None] + eng.ARM)
            last_target = desired.copy()

            raw_act = torch.as_tensor((desired - defaults) / scales, dtype=torch.float32, device=env.device)
            env.step({"actions": raw_act})
            post_root = eng.npcopy(sim.robot_root_states)
            post_R = eng.quaternion_matrix(post_root[:, 3:7])
            fell = eng.npcopy(env.reset_buf).astype(bool) | (post_R[:, 2, 2] < 0.5) | (post_root[:, 2] < floors + 0.35)
            terminated |= live & fell
            live &= ~fell

            dz = post_root[:, 2] - initial_root[:, 2]
            max_z = np.where(live, np.maximum(max_z, dz), max_z)
            final_z = np.where(live, dz, final_z)

            phase += 30
            if phase >= 50:
                phase -= 50
                next_when = (tick + 1) * eng.DT
                if next_when < seconds - 1e-6:
                    eng.capture_depth_frame(sim_ctx, bank, next_when, live)

        for g_idx, g in enumerate(geoms):
            survived = bool(live[g_idx] and not terminated[g_idx])
            ascent_080 = bool(survived and final_z[g_idx] >= 0.80)
            all_rows.append(dict(
                geom_id=g["geom_id"],
                geom_name=g["name"],
                level=g["level"],
                init_seed=init_seed,
                survived=survived,
                ascent_080=ascent_080,
                first_tread_support=bool(first_tread_support[g_idx]),
                dz_m=round(float(final_z[g_idx]), 4),
            ))
        print(
            "[TRACKER %s %s seed=%d] ascent_080=%d/%d surv=%d/%d" % (
                frontend, arm_name, init_seed,
                sum(r["ascent_080"] for r in all_rows[-n:]), n,
                sum(r["survived"] for r in all_rows[-n:]), n,
            ),
            flush=True,
        )

    passed = sum(r["ascent_080"] for r in all_rows)
    total_s = seconds * len(init_seeds)
    return dict(
        schema="rss2027_stage2_w4w5_tracker.v1",
        arm_name=arm_name,
        frontend=frontend,
        manifest_sha256=manifest_sha,
        refresh_ticks=refresh_ticks,
        reference_commit_ticks=10,
        total_trials=len(all_rows),
        ascent_080_passed=passed,
        ascent_080_rate=passed / max(1, len(all_rows)),
        survived=sum(r["survived"] for r in all_rows),
        first_tread_support=sum(r["first_tread_support"] for r in all_rows),
        generator_calls_per_s=round(gen_calls_total / total_s, 2),
        tracker_calls_per_s=round(tr_calls_total / total_s, 2),
        gen_ms_p50=round(float(np.median(gen_ms_list)), 3) if gen_ms_list else None,
        tracker_ms_p50=round(float(np.median(tr_ms_list)), 3) if tr_ms_list else None,
        total_ms_p50=round(float(np.median(total_ms_list)), 3) if total_ms_list else None,
        total_ms_p95=round(float(np.percentile(total_ms_list, 95)), 3) if total_ms_list else None,
        deadline_miss_20ms_rate=round(float(np.mean(np.asarray(total_ms_list) > 20.0)), 5) if total_ms_list else 0.0,
        intermediate_ticks_revised_fraction=round(inter_revised / max(1, inter_total), 4),
        rows=all_rows,
    )


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--manifest", type=Path, required=True)
    p.add_argument("--frontend", choices=("dense", "sparse"), required=True)
    p.add_argument("--phase", choices=("train_dev", "eval_heldout"), required=True)
    p.add_argument("--tracker-ckpt", type=Path, required=True)
    p.add_argument("--ckpt", type=Path, default=None)
    p.add_argument("--normalizer", type=Path, default=None)
    p.add_argument("--cfg-mode", default=None)
    p.add_argument("--cfg-scale", type=float, default=None)
    p.add_argument("--output", type=Path, required=True)
    args = p.parse_args()

    manifest = json.loads(args.manifest.read_text())
    bundle = eng.load_policy_any(args.frontend, args.ckpt, args.cfg_mode, args.cfg_scale, normalizer_path=args.normalizer)
    seconds = 14.0 if args.frontend == "sparse" else 10.0
    vx = 0.45 if args.frontend == "sparse" else 0.50

    if args.phase == "train_dev":
        dev_geoms = manifest["dev_geometries"]
        sim_ctx = eng.build_sim_env("stairs", dev_geoms, len(dev_geoms), 911, delay_substeps=4, seconds=seconds, vx=vx)
        # Round 1: BC on dev_00..11 (4 seeds x 12 geoms = 48 episodes)
        d1 = collect_dev_dataset(args.frontend, manifest, sim_ctx, bundle, seeds=(911, 912, 913, 914), beta_tracker=0.0)
        tracker = PerceptiveResidualTracker(frontend=args.frontend, hidden=384)
        l0, l1 = train_tracker_epochs(tracker, d1, steps=2500, batch_size=256, lr=3e-4, seed=20261229)
        print("[TRACKER %s R1 BC] samples=%d loss=%.4f->%.4f dev_ref=%d/%d" % (
            args.frontend, len(d1["h"]), l0, l1, d1["dev_passes"], d1["dev_total"]), flush=True)

        # Evaluate R1 tracker on dev_00..11
        dev_r1 = eval_tracker_suite(
            args.frontend, dev_geoms, sim_ctx, bundle, tracker, refresh_ticks=1,
            init_seeds=[911, 912], arm_name="dev_r1", manifest_sha=manifest["manifest_sha256"],
        )

        # Round 2: On-policy DAgger on dev_00..11 with tracker rollouts + bounded perturbations
        d2 = collect_dev_dataset(
            args.frontend, manifest, sim_ctx, bundle, seeds=(915, 916, 917, 918),
            tracker_rollout=tracker, beta_tracker=1.0,
        )
        merged = {k: np.concatenate([d1[k], d2[k]], axis=0) for k in ("s_now", "s_prev", "cmd", "ref", "h", "vis", "tgt")}
        l2_0, l2_1 = train_tracker_epochs(tracker, merged, steps=3000, batch_size=256, lr=2e-4, seed=20261230)
        print("[TRACKER %s R2 DAgger] samples=%d loss=%.4f->%.4f" % (
            args.frontend, len(merged["h"]), l2_0, l2_1), flush=True)

        # Verify dev competence (both live 30 Hz and 200 ms refresh) before freezing!
        dev_r2_live = eval_tracker_suite(
            args.frontend, dev_geoms, sim_ctx, bundle, tracker, refresh_ticks=1,
            init_seeds=[911, 912], arm_name="dev_r2_live30", manifest_sha=manifest["manifest_sha256"],
        )
        dev_r2_v200 = eval_tracker_suite(
            args.frontend, dev_geoms, sim_ctx, bundle, tracker, refresh_ticks=10,
            init_seeds=[911, 912], arm_name="dev_r2_vis200", manifest_sha=manifest["manifest_sha256"],
        )

        args.tracker_ckpt.parent.mkdir(parents=True, exist_ok=True)
        torch.save(dict(
            frontend=args.frontend,
            hidden=384,
            state_dict=tracker.state_dict(),
            param_count=sum(p.numel() for p in tracker.parameters()),
            dev_geometries_count=len(dev_geoms),
            train_samples=int(len(merged["h"])),
            dev_r1_rate=dev_r1["ascent_080_rate"],
            dev_r2_live_rate=dev_r2_live["ascent_080_rate"],
            dev_r2_vis200_rate=dev_r2_v200["ascent_080_rate"],
            manifest_sha256=manifest["manifest_sha256"],
        ), args.tracker_ckpt)
        summary = dict(
            frontend=args.frontend,
            tracker_ckpt=str(args.tracker_ckpt),
            tracker_sha256=eng.file_sha256(args.tracker_ckpt),
            param_count=sum(p.numel() for p in tracker.parameters()),
            train_samples=int(len(merged["h"])),
            dev_r1_pass="%d/%d" % (dev_r1["ascent_080_passed"], dev_r1["total_trials"]),
            dev_r2_live_pass="%d/%d" % (dev_r2_live["ascent_080_passed"], dev_r2_live["total_trials"]),
            dev_r2_vis200_pass="%d/%d" % (dev_r2_v200["ascent_080_passed"], dev_r2_v200["total_trials"]),
        )
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
        print("TRACKER_TRAIN_DONE:", json.dumps(summary), flush=True)
    else:
        payload = torch.load(args.tracker_ckpt, map_location="cpu", weights_only=True)
        tracker = PerceptiveResidualTracker(frontend=payload["frontend"], hidden=payload["hidden"])
        tracker.load_state_dict(payload["state_dict"], strict=True)
        heldout = manifest["heldout_geometries"]
        sim_ctx = eng.build_sim_env("stairs", heldout, len(heldout), 901, delay_substeps=4, seconds=seconds, vx=vx)
        res_live = eval_tracker_suite(
            args.frontend, heldout, sim_ctx, bundle, tracker, refresh_ticks=1,
            init_seeds=manifest["init_seeds"], arm_name="tracker50_live30",
            manifest_sha=manifest["manifest_sha256"],
        )
        res_v200 = eval_tracker_suite(
            args.frontend, heldout, sim_ctx, bundle, tracker, refresh_ticks=10,
            init_seeds=manifest["init_seeds"], arm_name="tracker50_vis200",
            manifest_sha=manifest["manifest_sha256"],
        )
        out_obj = dict(
            frontend=args.frontend,
            tracker_ckpt=str(args.tracker_ckpt),
            tracker_sha256=eng.file_sha256(args.tracker_ckpt),
            param_count=payload["param_count"],
            dev_r2_live_rate=payload["dev_r2_live_rate"],
            dev_r2_vis200_rate=payload["dev_r2_vis200_rate"],
            live30=res_live,
            vis200=res_v200,
        )
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(out_obj, indent=2) + "\n", encoding="utf-8")
        print("TRACKER_EVAL_DONE:", args.frontend,
              "live30=%d/%d" % (res_live["ascent_080_passed"], res_live["total_trials"]),
              "vis200=%d/%d" % (res_v200["ascent_080_passed"], res_v200["total_trials"]), flush=True)


if __name__ == "__main__":
    main()
