#!/usr/bin/env python3
"""Ready-to-deploy Unitree G1 / Jetson Orin NX Week-7 synchronized timing & trial logger.

Drop-in utility for live physical G1 experiments to satisfy RSS 2027 Stage 2 Week 7:
  - Records synchronized CLOCK_MONOTONIC_RAW timestamps (ms) at every actuated tick:
      t_depth_capture, t_proprio_sample, t_infer_done, t_ipc_recv,
      t_cmd_accept, t_joint_response (>= 1,200 actuated ticks).
  - Computes p50 / p95 / p99 / max for each segment, 20 ms compute deadline-miss
    rate (threshold < 1%), and timely pre-contact correction rate (threshold >= 90%).
  - Records geometry-stratified physical trials (10 independent resets per staircase
    geometry, e.g., 27 cm vs 35 cm tread) with external video filename, fall-arrest
    intervention flag, completion outcome, and 2 s post-ascent stability check.
"""
from __future__ import annotations

import json
import math
from pathlib import Path
import time
import numpy as np


def now_ms():
    return time.clock_gettime_ns(time.CLOCK_MONOTONIC_RAW) * 1e-6


class G1Stage2TimingLogger:
    def __init__(self, out_dir, geometry_id, checkpoint_sha256):
        self.out_dir = Path(out_dir)
        self.out_dir.mkdir(parents=True, exist_ok=True)
        self.geometry_id = str(geometry_id)
        self.checkpoint_sha256 = str(checkpoint_sha256)
        self.ticks = []
        self.trials = []

    def log_tick(self, tick_idx, t_depth_cap_ms, t_proprio_ms, t_infer_start_ms,
                 t_infer_done_ms, t_ipc_recv_ms, t_cmd_accept_ms,
                 t_joint_resp_ms=None, target_delta_l2=0.0,
                 in_swing=False, pre_contact_deadline_ms=None):
        self.ticks.append(dict(
            tick=int(tick_idx),
            t_depth_cap_ms=float(t_depth_cap_ms),
            t_proprio_ms=float(t_proprio_ms),
            t_infer_start_ms=float(t_infer_start_ms),
            t_infer_done_ms=float(t_infer_done_ms),
            t_ipc_recv_ms=float(t_ipc_recv_ms),
            t_cmd_accept_ms=float(t_cmd_accept_ms),
            t_joint_resp_ms=None if t_joint_resp_ms is None else float(t_joint_resp_ms),
            target_delta_l2=float(target_delta_l2),
            in_swing=bool(in_swing),
            pre_contact_deadline_ms=None if pre_contact_deadline_ms is None else float(pre_contact_deadline_ms),
        ))

    def log_trial(self, trial_idx, geometry_cm, completed, post_ascent_2s_stable,
                  human_intervention, fell, video_file, notes=""):
        self.trials.append(dict(
            trial_idx=int(trial_idx),
            geometry_cm=str(geometry_cm),
            completed=bool(completed),
            post_ascent_2s_stable=bool(post_ascent_2s_stable),
            human_intervention=bool(human_intervention),
            fell=bool(fell),
            video_file=str(video_file),
            notes=str(notes),
        ))

    def summarize_and_save(self, filename="g1_hw_stage2_audit.json"):
        def stats(arr):
            if not len(arr):
                return None
            a = np.asarray(arr, dtype=np.float64)
            return dict(
                n=int(len(a)),
                p50=round(float(np.percentile(a, 50)), 3),
                p95=round(float(np.percentile(a, 95)), 3),
                p99=round(float(np.percentile(a, 99)), 3),
                max=round(float(np.max(a)), 3),
            )

        compute_ms = [r["t_infer_done_ms"] - r["t_infer_start_ms"] for r in self.ticks]
        cap_to_act_ms = [r["t_cmd_accept_ms"] - r["t_depth_cap_ms"] for r in self.ticks]
        state_to_cmd_ms = [r["t_cmd_accept_ms"] - r["t_proprio_ms"] for r in self.ticks]
        state_to_resp_ms = [
            r["t_joint_resp_ms"] - r["t_proprio_ms"]
            for r in self.ticks if r["t_joint_resp_ms"] is not None
        ]
        ipc_ms = [r["t_ipc_recv_ms"] - r["t_infer_done_ms"] for r in self.ticks]

        eligible = [
            r for r in self.ticks
            if r["in_swing"] and r["target_delta_l2"] > 0.04 and r["pre_contact_deadline_ms"] is not None
        ]
        timely = [
            r for r in eligible
            if r["t_joint_resp_ms"] is not None and r["t_joint_resp_ms"] <= r["pre_contact_deadline_ms"]
        ]
        miss_rate = float(np.mean(np.asarray(compute_ms) > 20.0)) if compute_ms else 1.0
        timely_rate = len(timely) / max(1, len(eligible))

        by_geom = {}
        for tr in self.trials:
            g = tr["geometry_cm"]
            by_geom.setdefault(g, []).append(tr)
        geom_summary = {}
        for g, rows in by_geom.items():
            geom_summary[g] = dict(
                n=len(rows),
                completed=sum(r["completed"] for r in rows),
                post_ascent_2s_stable=sum(r["post_ascent_2s_stable"] for r in rows),
                interventions=sum(r["human_intervention"] for r in rows),
                falls=sum(r["fell"] for r in rows),
                meets_8_of_10=bool(len(rows) >= 10 and sum(r["completed"] for r in rows) >= 8),
            )

        summary = dict(
            schema="rss2027_stage2_w7_physical_g1.v1",
            geometry_id=self.geometry_id,
            checkpoint_sha256=self.checkpoint_sha256,
            actuated_ticks=len(self.ticks),
            meets_1200_tick_target=len(self.ticks) >= 1200,
            segments_ms=dict(
                compute_infer=stats(compute_ms),
                ipc_transfer=stats(ipc_ms),
                state_to_cmd_accept=stats(state_to_cmd_ms),
                state_to_joint_response=stats(state_to_resp_ms),
                capture_to_cmd_accept=stats(cap_to_act_ms),
            ),
            compute_miss_20ms_rate=round(miss_rate, 5),
            compute_miss_pass=miss_rate < 0.01,
            eligible_corrections=len(eligible),
            timely_corrections=len(timely),
            timely_correction_rate=round(timely_rate, 4),
            timely_correction_pass=bool(len(eligible) > 0 and timely_rate >= 0.90),
            geometry_trials=geom_summary,
            trials=self.trials,
        )
        dest = self.out_dir / filename
        dest.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
        return dest, summary
