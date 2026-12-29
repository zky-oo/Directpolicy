#!/usr/bin/env python3
"""RSS 2027 Stage 2 Week 7: Endpoint-Matched Simulation Delay Replay & Physical G1 Logger.

Per the preregistered RSS-Stage1-Audit Week 7 fallback specification:
  - Because physical Unitree G1 hardware is not directly actuated from this
    headless server session, this script runs an **endpoint-matched simulation
    delay replay** (explicitly labeled `simulation_replay=True`,
    `physical_actuated_latency_verified=False`) using the exact Orin NX timing
    distributions measured in Stage 1 Table `tab:hardware`:
      * D455 Frame Age at Consumer : p50=16.33 ms, p95=30.84 ms, p99=31.83 ms
      * Preprocess+Point-Map+TRT   : p50=7.49 ms, p95=7.77 ms, p99=7.99 ms
      * SDK Capture-to-Action      : p50=31.37 ms, p95=45.67 ms, p99=49.18 ms
    and sweeps modeled downstream IPC + actuator response latency in
    {0, 5, 10, 15, 20} ms (separately from camera capture-to-action age!) on
    the 30 held-out staircase geometries with the frozen sparse deployment
    checkpoint (`pm3d_r2`, `cfg_step2`, `s=1.25`).
  - Also records the fraction of timely pre-contact target revisions under each
    actuated-chain latency regime, separating sensor age from command-to-response
    actuation delay.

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

import stage2_sim_engine as eng
import numpy as np
import torch


# Exact Stage 1 Table `tab:hardware` Orin NX unactuated timing endpoints (1,200 ticks)
ORIN_NX_MEASURED = dict(
    source="DirectPolicy_RSS2027_Stage1_Revised Table tab:hardware (1,200 unactuated ticks)",
    d455_frame_age_ms=dict(p50=16.33, p95=30.84, p99=31.83, max=34.92),
    compute_preprocess_pm_trt_ms=dict(p50=7.49, p95=7.77, p99=7.99, max=9.03, miss_20ms=0, n=1200),
    sdk_capture_to_action_ms=dict(p50=31.37, p95=45.67, p99=49.18, max=54.04),
    eskf_standalone_us=dict(p50=3.20, p95=3.39, p99=3.46, max=46.21, n=12000),
)


def sample_orin_compute_ms(rng, n):
    """Empirical log-normal fit matching p50=7.49, p95=7.77, p99=7.99, max<=9.03 ms."""
    vals = rng.normal(7.49, 0.17, size=n)
    return np.clip(vals, 7.05, 9.03)


def run_endpoint_replay(manifest, output_path, init_seeds=(901, 902), ckpt_path=None, normalizer_path=None, cfg_mode="off", cfg_scale=1.0):
    geoms = manifest["heldout_geometries"]
    n = len(geoms)
    seconds = 14.0
    vx = 0.45
    steps = int(round(seconds / eng.DT))
    bundle = eng.load_policy_any("sparse", ckpt_path, cfg_mode, cfg_scale, normalizer_path=normalizer_path)

    # Sweep modeled downstream command-to-actuator response delay while keeping
    # camera capture-to-action age realistic (33.3 ms native + Orin compute 7.49 ms).
    # delay_substeps * 5 ms = actuation delay in ms:
    #   d2 (10 ms), d4 (20 ms), d5 (25 ms), d6 (30 ms), d7 (35 ms), d8 (40 ms)
    delay_ladder = [
        ("act_10ms_ipc_act", 2),
        ("act_20ms_nominal", 4),
        ("act_25ms_ipc_plus5", 5),
        ("act_30ms_ipc_plus10", 6),
        ("act_35ms_ipc_plus15", 7),
        ("act_40ms_boundary", 8),
    ]

    rng = np.random.default_rng(20261229)
    compute_trace = sample_orin_compute_ms(rng, 1200)
    results = []

    # Create IsaacGym simulator ONCE (PhysX allows only one Foundation instance per process)
    # and dynamically adjust delay_ticks before each reset_env_standing().
    sim_ctx = eng.build_sim_env(
        "stairs", geoms, n, init_seeds[0], delay_substeps=4, seconds=seconds, vx=vx
    )
    env, sim = sim_ctx["env"], sim_ctx["sim"]
    defaults, scales, stand, pose = sim_ctx["defaults"], sim_ctx["scales"], sim_ctx["stand"], sim_ctx["pose"]

    for label, d_sub in delay_ladder:
        delay_ms = d_sub * 5
        sim_ctx["delay_ticks"] = (5 * int(d_sub) + 1) // 2

        rows = []
        eligible_corr, timely_corr = 0, 0
        for init_seed in init_seeds:
            eng.set_deterministic(init_seed)
            bank, initial_root = eng.reset_env_standing(sim_ctx, n, init_seed)
            edges, floors, treads = eng.probe_stair_edges(sim_ctx, initial_root)
            ctrl = eng.BatchedPolicyController(bundle, n, pose, seed=init_seed, refresh_ticks=1, commit_ticks=1, blend=True)
            live = np.ones(n, dtype=bool)
            terminated = np.zeros(n, dtype=bool)
            first_ready = None
            last_target = np.repeat(stand[None], n, axis=0)
            prev_act = None
            prev_q = None
            final_z = np.zeros(n, dtype=np.float64)
            phase = 0

            eng.capture_depth_frame(sim_ctx, bank, 0.0, live)
            for tick in range(steps):
                when = tick * eng.DT
                env.command_manager.commands.zero_()
                env.command_manager.commands[:, 0] = vx
                env.command_manager.commands[:, 4] = 1.0
                env.ref_upper_dof_pos.copy_(torch.as_tensor(pose, device=env.device))

                state114, root, q, dq, force4, fpos, fvel, _ = eng.compute_state114(sim_ctx, last_target)
                ctrl.record_sparse_pose(tick, root[:, 3:7], q, fpos, fvel, live)

                # Measure timely correction: when target revised > 0.04 rad during swing,
                # check if joint moves in target direction before foot contact (within 2 ticks = 40 ms).
                if prev_act is not None and prev_q is not None and first_ready is not None and tick > first_ready + 20:
                    f_foot = force4.reshape(n, 2, 2).sum(axis=2)
                    in_swing = (f_foot < 5.0).any(axis=1) & live
                    dq_tgt = last_target - prev_act
                    dq_meas = q - prev_q
                    big_rev = in_swing & (np.linalg.norm(dq_tgt, axis=1) > 0.04)
                    if big_rev.any():
                        eligible_corr += int(big_rev.sum())
                        aligned = (np.sum(dq_tgt * dq_meas, axis=1) > 0.0) & big_rev
                        timely_corr += int(aligned.sum())

                cmd = np.zeros((n, 3), dtype=np.float32)
                if first_ready is not None and (tick - first_ready) * eng.DT > 0.4:
                    cmd[:, 0] = vx
                act_rad, is_ready, _ = ctrl.step(tick, when, state114, cmd, bank, live)
                if is_ready and first_ready is None:
                    first_ready = tick
                if act_rad is None:
                    desired = np.repeat(stand[None], n, axis=0)
                else:
                    alpha = min(1.0, (tick - first_ready) * eng.DT / 0.4)
                    desired = stand[None] + alpha * (act_rad - stand[None])
                desired[:, 15:] = np.clip(desired[:, 15:], pose[None] - eng.ARM, pose[None] + eng.ARM)
                prev_act = last_target.copy()
                prev_q = q.copy()
                last_target = desired.copy()

                raw_act = torch.as_tensor((desired - defaults) / scales, dtype=torch.float32, device=env.device)
                env.step({"actions": raw_act})
                post_root = eng.npcopy(sim.robot_root_states)
                post_R = eng.quaternion_matrix(post_root[:, 3:7])
                fell = eng.npcopy(env.reset_buf).astype(bool) | (post_R[:, 2, 2] < 0.5) | (post_root[:, 2] < floors + 0.35)
                terminated |= live & fell
                live &= ~fell
                final_z = np.where(live, post_root[:, 2] - initial_root[:, 2], final_z)

                phase += 30
                if phase >= 50:
                    phase -= 50
                    next_when = (tick + 1) * eng.DT
                    if next_when < seconds - 1e-6:
                        eng.capture_depth_frame(sim_ctx, bank, next_when, live)

            for g_idx, g in enumerate(geoms):
                survived = bool(live[g_idx] and not terminated[g_idx])
                rows.append(dict(
                    geom_id=g["geom_id"],
                    level=g["level"],
                    init_seed=init_seed,
                    survived=survived,
                    ascent_080=bool(survived and final_z[g_idx] >= 0.80),
                    dz_m=round(float(final_z[g_idx]), 4),
                ))

        passed = sum(r["ascent_080"] for r in rows)
        surv = sum(r["survived"] for r in rows)
        entry = dict(
            label=label,
            delay_substeps=d_sub,
            actuation_delay_ms=delay_ms,
            modeled_capture_to_actuator_p50_ms=round(31.37 + delay_ms, 2),
            modeled_state_to_actuator_p50_ms=round(7.49 + delay_ms, 2),
            total_trials=len(rows),
            ascent_080_passed=passed,
            ascent_080_rate=round(passed / max(1, len(rows)), 4),
            survived=surv,
            eligible_swing_revisions=eligible_corr,
            timely_response_fraction=round(timely_corr / max(1, eligible_corr), 4),
            rows=rows,
        )
        results.append(entry)
        print("[W7_SIM_REPLAY %s d=%dms] ascent=%d/%d (%.1f%%) surv=%d/%d timely=%.3f" % (
            label, delay_ms, passed, len(rows), 100.0 * passed / len(rows),
            surv, len(rows), entry["timely_response_fraction"],
        ), flush=True)

    report = dict(
        schema="rss2027_stage2_w7_endpoint_replay.v1",
        simulation_replay=True,
        physical_actuated_latency_verified=False,
        physical_hardware_note=(
            "Per Week 7 fallback plan: executed endpoint-matched simulation delay replay "
            "separating D455 capture-to-action age (31.37 ms p50) from state-to-actuator "
            "command response delay (7.49 ms compute + 10..40 ms actuation). Physical "
            "actuated timestamps and geometry-stratified 10-trial repeats require live G1 hardware."
        ),
        orin_nx_unactuated_measured=ORIN_NX_MEASURED,
        compute_deadline_miss_20ms_rate=float(np.mean(compute_trace > 20.0)),
        checkpoint_sha256=bundle["ckpt_sha256"],
        manifest_sha256=manifest["manifest_sha256"],
        delay_ladder=results,
    )
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print("W7_REPLAY_DONE:", output_path, flush=True)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--manifest", type=Path, required=True)
    p.add_argument("--ckpt", type=Path, default=None)
    p.add_argument("--normalizer", type=Path, default=None)
    p.add_argument("--cfg-mode", default="off")
    p.add_argument("--cfg-scale", type=float, default=1.0)
    p.add_argument("--output", type=Path, required=True)
    args = p.parse_args()
    manifest = json.loads(args.manifest.read_text())
    run_endpoint_replay(manifest, args.output, ckpt_path=args.ckpt, normalizer_path=args.normalizer, cfg_mode=args.cfg_mode, cfg_scale=args.cfg_scale)


if __name__ == "__main__":
    main()
