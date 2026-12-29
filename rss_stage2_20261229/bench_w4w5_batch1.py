#!/usr/bin/env python3
"""Exact batch=1 GPU latency benchmark for DirectPolicy generators & 50 Hz perceptive trackers.

Measures single-robot (batch=1) synchronized GPU latency (p50, p95, p99, max, 20 ms
deadline miss rate) on RTX 3090 in both FP32 eager and FP16 autocast modes so W4-W5
compute-budget numbers reflect real single-robot control rather than batched 30-env sim.

Python 3.8 compatible.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys
import time

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

import stage2_sim_engine as eng  # IsaacGym must precede torch
import numpy as np
import torch
from stage2_perceptive_tracker import PerceptiveResidualTracker


def summarize_ms(arr):
    a = np.asarray(arr, dtype=np.float64)
    return dict(
        n=int(a.size),
        mean_ms=round(float(a.mean()), 3),
        p50_ms=round(float(np.percentile(a, 50)), 3),
        p95_ms=round(float(np.percentile(a, 95)), 3),
        p99_ms=round(float(np.percentile(a, 99)), 3),
        max_ms=round(float(a.max()), 3),
        miss_20ms_rate=round(float((a > 20.0).mean()), 6),
    )


def make_dummy_obs(frontend, device):
    obs = dict(
        state=torch.zeros((1, 10, 114), dtype=torch.float32, device=device),
        base_velocity_valid=torch.zeros((1, 10), dtype=torch.bool, device=device),
        command=torch.zeros((1, 10, 3), dtype=torch.float32, device=device),
        upper_reference=torch.zeros((1, 10, 15), dtype=torch.float32, device=device),
        depth_age=torch.zeros((1, 4), dtype=torch.float32, device=device),
    )
    if frontend == "dense":
        obs["depth"] = torch.zeros((1, 4, 1, 54, 96), dtype=torch.float32, device=device)
        obs["depth_valid"] = torch.ones((1, 4, 1, 54, 96), dtype=torch.float32, device=device)
    else:
        obs["pointmap"] = torch.zeros((1, 4, 4, 54, 96), dtype=torch.float32, device=device)
    return obs


@torch.inference_mode()
def bench_fn(fn, warmup=60, iters=500):
    for _ in range(warmup):
        fn()
    torch.cuda.synchronize()
    times = []
    for _ in range(iters):
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        fn()
        torch.cuda.synchronize()
        times.append((time.perf_counter() - t0) * 1000.0)
    return times


def bench_frontend(frontend, ckpt_path, tracker_path, cfg_mode, cfg_scale, warmup, iters, normalizer_path=None):
    device = torch.device("cuda:0")
    bundle = eng.load_policy_any(frontend, ckpt_path, cfg_mode, cfg_scale, normalizer_path=normalizer_path)
    sampler = bundle["sampler"]
    obs = make_dummy_obs(frontend, device)
    za = torch.zeros((1, 20, eng.ACTION_DIM), dtype=torch.float32, device=device)
    zs = torch.zeros((1, 20, eng.CONTINUOUS_DIM), dtype=torch.float32, device=device)

    tr_ckpt = torch.load(tracker_path, map_location=device, weights_only=False)
    tracker = PerceptiveResidualTracker(frontend=frontend, hidden=int(tr_ckpt.get("hidden", 384))).to(device)
    tracker.load_state_dict(tr_ckpt["state_dict"])
    tracker.eval()
    tr_params = sum(p.numel() for p in tracker.parameters())
    gen_params = sum(p.numel() for p in bundle["model"].parameters())

    s_now = torch.zeros((1, 114), dtype=torch.float32, device=device)
    s_prev = torch.zeros((1, 114), dtype=torch.float32, device=device)
    cmd = torch.zeros((1, 3), dtype=torch.float32, device=device)
    ref_a = torch.zeros((1, 29), dtype=torch.float32, device=device)
    h_oh = torch.zeros((1, 10), dtype=torch.float32, device=device)
    h_oh[0, 0] = 1.0
    vis_t = (
        torch.zeros((1, 2, 54, 96), dtype=torch.float32, device=device)
        if frontend == "dense"
        else torch.zeros((1, 192), dtype=torch.float32, device=device)
    )

    out = dict(
        frontend=frontend,
        gpu_name=torch.cuda.get_device_name(0),
        batch_size=1,
        cfg_mode=cfg_mode,
        cfg_scale=cfg_scale,
        generator_params=int(gen_params),
        tracker_params=int(tr_params),
    )
    for prec in ("fp32", "fp16"):
        if prec == "fp32":
            gen_t = bench_fn(lambda: sampler.denoise(obs, za, zs), warmup=warmup, iters=iters)
            tr_t = bench_fn(lambda: tracker(s_now, s_prev, cmd, ref_a, h_oh, vis_t), warmup=warmup, iters=iters)
        else:
            def run_gen_fp16():
                with torch.cuda.amp.autocast(dtype=torch.float16):
                    sampler.denoise(obs, za, zs)
            def run_tr_fp16():
                with torch.cuda.amp.autocast(dtype=torch.float16):
                    tracker(s_now, s_prev, cmd, ref_a, h_oh, vis_t)
            gen_t = bench_fn(run_gen_fp16, warmup=warmup, iters=iters)
            tr_t = bench_fn(run_tr_fp16, warmup=warmup, iters=iters)

        # Steady-state 50 Hz schedule for 5 Hz generator + 50 Hz tracker:
        # 1 out of every 10 ticks runs gen + tracker; 9 out of 10 run tracker only.
        combined = []
        for i in range(len(tr_t)):
            if i % 10 == 0:
                combined.append(gen_t[i] + tr_t[i])
            else:
                combined.append(tr_t[i])

        out[prec] = dict(
            direct50_generator=summarize_ms(gen_t),
            tracker_only=summarize_ms(tr_t),
            hierarchy_5hz_gen_plus_50hz_tracker=summarize_ms(combined),
            steady_state_compute_ratio_hier_over_direct=round(
                float(np.mean(combined) / max(1e-6, np.mean(gen_t))), 4
            ),
        )
    return out


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--dense-ckpt", type=Path, default=None)
    p.add_argument("--sparse-ckpt", type=Path, required=True)
    p.add_argument("--sparse-normalizer", type=Path, default=None)
    p.add_argument("--dense-tracker", type=Path, default=None)
    p.add_argument("--sparse-tracker", type=Path, required=True)
    p.add_argument("--warmup", type=int, default=60)
    p.add_argument("--iters", type=int, default=500)
    p.add_argument("--output", type=Path, required=True)
    args = p.parse_args()

    res = dict(
        schema="rss2027_stage2_batch1_timing.v1",
        sparse_cfg_off=bench_frontend(
            "sparse", args.sparse_ckpt, args.sparse_tracker, "off", 1.0,
            args.warmup, args.iters, normalizer_path=args.sparse_normalizer,
        ),
    )
    if args.dense_ckpt is not None and args.dense_tracker is not None:
        res["dense_cfg_off"] = bench_frontend("dense", args.dense_ckpt, args.dense_tracker, "off", 1.0, args.warmup, args.iters)
        res["dense_cfg_1p2"] = bench_frontend("dense", args.dense_ckpt, args.dense_tracker, None, None, args.warmup, args.iters)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(res, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(res, indent=2), flush=True)


if __name__ == "__main__":
    main()
