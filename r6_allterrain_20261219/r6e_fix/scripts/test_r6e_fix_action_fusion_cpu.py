#!/usr/bin/env python3
"""CPU-only verification suite for deployment-aligned recursive action fusion in r6e_fix.

Runs with CUDA_VISIBLE_DEVICES="" and ZERO optimizer steps. Compares directly against
unmodified ``pointmap_student_runtime.PointMapStudentAdapter.plan`` on both synthetic
edge-case batches and real paired windows from the 4,803-episode merged pool using the
frozen R6D S400 checkpoint.
"""

from __future__ import annotations

import ast
import copy
import json
import math
import sys
from pathlib import Path
from typing import Any

for _p in (
    "/data/g1_stairs_work/r6_allterrain_20261219/r6e_fix/scripts",
    "/data/g1_stairs_work/r6_allterrain_20261219/r6d/scripts",
    "/data/g1_stairs_work/multiskill_20261206/scripts",
    "/data/g1_stairs_work/g1_waist_heightmap_20261201/plan_b_pointmap",
    "/data/g1_stairs_work/g1_waist_heightmap_20261201",
    "/data/g1_stairs_work/g1_waist_d455_20261201",
    "/data/g1_stairs_work/g1_reference_continuity_20261121/src",
    "/data/g1_stairs_work/g1_reference_continuity_20261121/train",
    "/data/g1_stairs_work/g1_reference_continuity_20261121/eval",
    "/data/g1_stairs_work/g1_head_stairs_20261227",
    "/data/g1_stairs_work/ref_runtime/reference",
):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import isaacgym  # noqa: F401 - must precede torch
import h5py
import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import default_collate

import pointmap_student_runtime as pm_rt
import r6e_fix_action_fusion as af
from pointmap_cmdcfg import PointMapCommandCFGDenoiser, TwoPassPointMapCmdCFG
from policy import ACTION_DIM, CONTINUOUS_DIM, HORIZON, Diffusion
from reference_control import OVERLAP_STEPS, fuse_actions as legacy_fuse_actions
from train_dp_ddp_r5 import NORM_PATH, SCHEDULE, LossAdapter, build_pointmaps_on_gpu
from train_r6e_fix_single_gpu import R6DDataset

ROOT = Path("/data/g1_stairs_work/r6_allterrain_20261219/r6e_fix")
MERGED_INDEX = ROOT / "dataset_index_v2" / "r6e_fix_merged_index.json"
PLAN_NPZ = ROOT / "cpu_audit" / "deploy_candidate_v2" / "candidate_sampling_plan.npz"
S400_CKPT = Path("/data/g1_stairs_work/r6_allterrain_20261219/r6d/train_p10_s400_v2/student_final.pt")
OUT_JSON = ROOT / "cpu_audit" / "action_fusion_fix" / "action_fusion_cpu_audit.json"
OUT_MD = ROOT / "reports" / "ACTION_FUSION_FIX_REPORT.md"


def _run_unmodified_runtime_fusion(plans_seq: list[torch.Tensor], cmds_seq: list[np.ndarray], times_seq: list[float]) -> list[torch.Tensor]:
    """Invoke the EXACT unmodified PointMapStudentAdapter.plan logic by feeding raw 20-step plans."""
    B = plans_seq[0].shape[0]
    adapter = object.__new__(pm_rt.PointMapStudentAdapter)
    adapter.use_fusion = True
    adapter.device = torch.device("cpu")
    adapter.count = B
    adapter.previous_plan = None
    adapter.previous_command = None
    adapter.previous_plan_time = None
    adapter.now = None

    orig_base_plan = pm_rt._PointMapBase.plan
    outs = []
    try:
        for p, cmd, now in zip(plans_seq, cmds_seq, times_seq):
            adapter.now = float(now)

            def _stub(self, obs, command, anchor_delta, diagnostic, _p=p):
                return _p.clone(), None

            pm_rt._PointMapBase.plan = _stub
            cmd_np = cmd if isinstance(cmd, np.ndarray) else np.asarray(cmd, dtype=np.float32)
            fused, _ = adapter.plan({}, cmd_np, None, {})
            outs.append(fused.clone())
    finally:
        pm_rt._PointMapBase.plan = orig_base_plan
    return outs


def test_runtime_equivalence_and_boundaries() -> dict[str, Any]:
    torch.manual_seed(1234)
    results: dict[str, Any] = {}

    def check_case(name: str, cmds: list[list[float]], times: list[float], *, expect_max_err: float = 1e-6) -> dict[str, Any]:
        L = len(cmds)
        plans = [torch.randn((1, HORIZON, ACTION_DIM), dtype=torch.float32) for _ in range(L)]
        cmds_np = [np.asarray([c], dtype=np.float64) for c in cmds]
        rt_outs = _run_unmodified_runtime_fusion(plans, cmds_np, times)
        p4_list = [p[:, :4] for p in plans]
        cmd_t = [torch.tensor([c], dtype=torch.float64) for c in cmds]
        t_t = [torch.tensor([tv], dtype=torch.float64) for tv in times]
        our_fused, ws = af.fuse_recursive_chain(p4_list, cmd_t, t_t, return_weights=True)
        err = float((our_fused - rt_outs[-1]).abs().max().item())
        assert err <= expect_max_err, f"{name}: err={err} > {expect_max_err}"

        # Compare 4-tick truncation vs full runtime rollout
        p4_last4 = p4_list[-4:]
        c_last4 = cmd_t[-4:]
        t_last4 = t_t[-4:]
        our_last4, ws_last4 = af.fuse_recursive_chain(p4_last4, c_last4, t_last4, return_weights=True)
        err_last4 = float((our_last4[:, :3] - rt_outs[-1][:, :3]).abs().max().item())
        assert err_last4 <= expect_max_err, f"{name} last4: err={err_last4}"

        # Compare 2-window approx and legacy on executed [:3]
        two_fused, _ = af.fuse_recursive_chain(p4_list[-2:], cmd_t[-2:], t_t[-2:], return_weights=True)
        leg_exec = legacy_fuse_actions(p4_list[-2][:, 1:4], p4_list[-1][:, :3])
        gap_2win = float((two_fused[:, :3] - rt_outs[-1][:, :3]).abs().max().item())
        gap_legacy = float((leg_exec - rt_outs[-1][:, :3]).abs().max().item())
        return {
            "pass": True,
            "max_err_full": err,
            "max_err_4tick_exact": err_last4,
            "w_last": round(float(ws[-1][0].item()), 6),
            "gap_2win_vs_runtime": round(gap_2win, 6),
            "gap_legacy_vs_runtime": round(gap_legacy, 6),
        }

    base_t = [1.0 + 0.02 * i for i in range(10)]
    results["steady_moving_10tick"] = check_case("steady_moving", [[0.5, 0.0, 0.0]] * 10, base_t)
    results["steady_stop_10tick"] = check_case("steady_stop", [[0.0, 0.0, 0.0]] * 10, base_t)
    results["pure_yaw_turn"] = check_case("pure_yaw_turn", [[0.0, 0.0, 0.5]] * 6, base_t[:6])
    results["active_lateral"] = check_case("active_lateral", [[0.0, 0.2, 0.0]] * 6, base_t[:6])
    results["negative_vx_and_yaw"] = check_case("negative_vx", [[-0.3, 0.0, -0.02]] * 6, base_t[:6])

    # Transitions
    trans_out = {}
    for d in (0.02, 0.05, 0.09, 0.10, 0.15, 0.50):
        trans_out[f"move_to_move_d{d:.2f}"] = check_case(
            f"m2m_{d}", [[0.3, 0.0, 0.0], [0.3, 0.0, 0.0], [0.3, 0.0, 0.0], [0.3 + d, 0.0, 0.0]], base_t[:4]
        )
    trans_out["stop_to_move_d0.05"] = check_case("s2m_005", [[0.0, 0.0, 0.0]] * 3 + [[0.05, 0.0, 0.0]], base_t[:4])
    trans_out["stop_to_move_d0.10"] = check_case("s2m_010", [[0.0, 0.0, 0.0]] * 3 + [[0.10, 0.0, 0.0]], base_t[:4])
    trans_out["move_to_stop_d0.05"] = check_case("m2s_005", [[0.05, 0.0, 0.0]] * 3 + [[0.0, 0.0, 0.0]], base_t[:4])
    trans_out["move_to_stop_d0.10"] = check_case("m2s_010", [[0.10, 0.0, 0.0]] * 3 + [[0.0, 0.0, 0.0]], base_t[:4])
    assert abs(trans_out["move_to_move_d0.05"]["w_last"] - 0.125) < 1e-6
    assert trans_out["move_to_move_d0.10"]["w_last"] == 0.0
    assert abs(trans_out["stop_to_move_d0.05"]["w_last"] - 0.125) < 1e-6
    assert abs(trans_out["move_to_stop_d0.05"]["w_last"] - 0.375) < 1e-6
    assert trans_out["move_to_stop_d0.10"]["w_last"] == 0.0
    results["transitions"] = trans_out

    # Thresholds & exact native float32 parity (msg_404174e44272: ±0.01 & nextafter on all 3 axes + 512-row stress test)
    thresh_out = {}
    f32_edges = [
        ("pos_001", np.float32(0.01), 0.25),
        ("neg_001", np.float32(-0.01), 0.25),
        ("pos_below", np.nextafter(np.float32(0.01), np.float32(0.0)), 0.75),
        ("neg_below", np.nextafter(np.float32(-0.01), np.float32(0.0)), 0.75),
        ("pos_above", np.nextafter(np.float32(0.01), np.float32(1.0)), 0.25),
        ("neg_above", np.nextafter(np.float32(-0.01), np.float32(-1.0)), 0.25),
    ]
    edge_reports = {}
    for label, val, exp_w in f32_edges:
        for ax in (0, 1, 2):
            c_vec = np.zeros((1, 3), dtype=np.float32)
            c_vec[0, ax] = val
            plans = [torch.randn((1, HORIZON, ACTION_DIM), dtype=torch.float32) for _ in range(4)]
            rt_out = _run_unmodified_runtime_fusion(plans, [c_vec.copy() for _ in range(4)], base_t[:4])[-1]
            c_t = [torch.from_numpy(c_vec.copy()) for _ in range(4)]
            t_t = [torch.tensor([tv], dtype=torch.float64) for tv in base_t[:4]]
            our_out, ws = af.fuse_recursive_chain([p[:, :4] for p in plans], c_t, t_t, return_weights=True)
            err = float((our_out - rt_out).abs().max().item())
            w_got = float(ws[-1][0].item())
            assert err <= 1e-6 and abs(w_got - exp_w) < 1e-6, f"{label} ax={ax}: err={err} w={w_got} exp={exp_w}"
            edge_reports[f"{label}_ax{ax}"] = {"val_repr": repr(val), "w_old": w_got, "err": err}
    thresh_out["float32_pm001_nextafter_all_axes"] = {"pass": True, "checked_cases": len(edge_reports), "max_err": max(v["err"] for v in edge_reports.values()), "cases": edge_reports}

    for dv, exp_w in (
        (np.nextafter(np.float32(0.1), np.float32(0.0)), 0.25 * float(np.clip(np.float32(1.0) - np.nextafter(np.float32(0.1), np.float32(0.0)) / np.float32(0.1), 0.0, 1.0))),
        (np.float32(0.1), 0.0),
        (np.nextafter(np.float32(0.1), np.float32(1.0)), 0.0),
    ):
        c0 = np.array([[0.0, 0.0, 0.0]], dtype=np.float32)
        c1 = np.array([[dv, 0.0, 0.0]], dtype=np.float32)
        plans = [torch.randn((1, HORIZON, ACTION_DIM), dtype=torch.float32) for _ in range(2)]
        rt_out = _run_unmodified_runtime_fusion(plans, [c0, c1], [1.0, 1.02])[-1]
        our_out, ws = af.fuse_recursive_chain([p[:, :4] for p in plans], [torch.from_numpy(c0), torch.from_numpy(c1)], [torch.tensor([1.0], dtype=torch.float64), torch.tensor([1.02], dtype=torch.float64)], return_weights=True)
        err = float((our_out - rt_out).abs().max().item())
        w_got = float(ws[-1][0].item())
        assert err <= 1e-6 and abs(w_got - exp_w) < 1e-6, f"delta={dv!r}: err={err} w={w_got} exp={exp_w}"
        thresh_out[f"f32_delta_{dv!r}"] = {"w_old": w_got, "err": err}

    for dt_v, exp_w in ((0.02 - 5e-6, 0.25), (0.02 + 5e-6, 0.25), (0.02 - 2e-5, 0.0), (0.02 + 2e-5, 0.0), (0.04, 0.0)):
        r = check_case(f"dt_{dt_v:.6f}", [[0.3, 0.0, 0.0]] * 2, [1.0, 1.0 + dt_v])
        assert abs(r["w_last"] - exp_w) < 1e-6, f"dt={dt_v}: got {r['w_last']} != {exp_w}"
        thresh_out[f"dt_{dt_v:.6f}"] = r

    # 512-row float32 mixed stress test against unmodified PointMapStudentAdapter.plan
    rng = np.random.default_rng(20261222)
    B512 = 512
    c_prev512 = rng.uniform(-0.6, 0.6, size=(B512, 3)).astype(np.float32)
    c_curr512 = c_prev512.copy()
    # Explicitly inject steady ±0.01, nextafter below/above, pure stop, small deltas, large deltas
    c_prev512[0] = c_curr512[0] = np.array([np.float32(0.01), 0.0, 0.0], dtype=np.float32)
    c_prev512[1] = c_curr512[1] = np.array([np.float32(-0.01), 0.0, 0.0], dtype=np.float32)
    c_prev512[2] = c_curr512[2] = np.array([0.0, np.float32(0.01), 0.0], dtype=np.float32)
    c_prev512[3] = c_curr512[3] = np.array([0.0, 0.0, np.float32(-0.01)], dtype=np.float32)
    c_prev512[4] = c_curr512[4] = np.array([np.nextafter(np.float32(0.01), np.float32(0.0)), 0.0, 0.0], dtype=np.float32)
    c_prev512[5] = c_curr512[5] = np.array([np.nextafter(np.float32(-0.01), np.float32(0.0)), 0.0, 0.0], dtype=np.float32)
    c_prev512[6] = c_curr512[6] = np.array([np.nextafter(np.float32(0.01), np.float32(1.0)), 0.0, 0.0], dtype=np.float32)
    c_prev512[7] = c_curr512[7] = np.array([0.0, 0.0, 0.0], dtype=np.float32)
    c_curr512[8:200] = c_prev512[8:200] + rng.uniform(-0.095, 0.095, size=(192, 3)).astype(np.float32)
    c_curr512[200:320] = c_prev512[200:320] + rng.uniform(-0.4, 0.4, size=(120, 3)).astype(np.float32)
    c_curr512[320:400] = rng.uniform(-0.012, 0.012, size=(80, 3)).astype(np.float32)
    c_prev512[320:400] = c_curr512[320:400]
    p512 = [torch.randn((B512, HORIZON, ACTION_DIM), dtype=torch.float32) for _ in range(2)]
    rt512 = _run_unmodified_runtime_fusion(p512, [c_prev512, c_curr512], [1.0, 1.02])[-1]
    our512, ws512 = af.fuse_recursive_chain(
        [p[:, :4] for p in p512],
        [torch.from_numpy(c_prev512), torch.from_numpy(c_curr512)],
        [torch.full((B512,), 1.0, dtype=torch.float64), torch.full((B512,), 1.02, dtype=torch.float64)],
        return_weights=True,
    )
    per_row_err = (our512 - rt512).abs().amax(dim=(1, 2))
    n_gt_1e6 = int((per_row_err > 1e-6).sum().item())
    max_512 = float(per_row_err.max().item())
    assert n_gt_1e6 == 0, f"512-row float32 stress test had {n_gt_1e6} rows > 1e-6 (max={max_512})"
    assert abs(float(ws512[-1][0].item()) - 0.25) < 1e-6 and abs(float(ws512[-1][1].item()) - 0.25) < 1e-6
    assert abs(float(ws512[-1][4].item()) - 0.75) < 1e-6 and abs(float(ws512[-1][5].item()) - 0.75) < 1e-6
    thresh_out["stress_512_float32_vs_runtime"] = {"pass": True, "rows": B512, "rows_gt_1e6": n_gt_1e6, "max_err": max_512}
    results["thresholds"] = thresh_out

    # Discontinuities / resets / cold-start / cross-episode
    p4s = [torch.randn((4, 4, ACTION_DIM)) for _ in range(4)]
    cs = [torch.full((4, 3), 0.5, dtype=torch.float64) for _ in range(4)]
    ts = [torch.tensor([1.0 + 0.02 * s] * 4, dtype=torch.float64) for s in range(4)]
    # row 0: t=9 cold (invalid t-2, t-1); row 1: t=10 cold (invalid t-2); row 2: cross-episode at t; row 3: reset_break at t+1
    vmask = [
        torch.tensor([False, False, True, True]),
        torch.tensor([False, True, True, True]),
        torch.tensor([True, True, True, True]),
        torch.tensor([True, True, True, True]),
    ]
    ep_ids = [
        torch.tensor([0, 0, 1, 2]),
        torch.tensor([0, 0, 1, 2]),
        torch.tensor([0, 0, 2, 2]),
        torch.tensor([0, 0, 2, 2]),
    ]
    rbreaks = [
        torch.tensor([False, False, False, False]),
        torch.tensor([False, False, False, False]),
        torch.tensor([False, False, False, False]),
        torch.tensor([False, False, False, True]),
    ]
    fused_d, ws_d = af.fuse_recursive_chain(p4s, cs, ts, valid_mask=vmask, episode_ids=ep_ids, reset_breaks=rbreaks, return_weights=True)
    # Row 0: w_t=0, w_{t+1}=0.25 -> 2-tick fusion only
    row0_ref = af.fuse_step(p4s[3][0:1], p4s[2][0:1], torch.tensor([0.25]))
    # Row 1: w_t=0.25, w_{t+1}=0.25 -> 3-tick fusion
    row1_t = af.fuse_step(p4s[2][1:2], p4s[1][1:2], torch.tensor([0.25]))
    row1_ref = af.fuse_step(p4s[3][1:2], row1_t, torch.tensor([0.25]))
    # Row 2: cross-episode between t-1 (ep1) and t (ep2) -> w_t=0, w_{t+1}=0.25
    row2_ref = af.fuse_step(p4s[3][2:3], p4s[2][2:3], torch.tensor([0.25]))
    # Row 3: reset_break at t+1 -> w_{t+1}=0 -> untouched raw p4s[3]
    row3_ref = p4s[3][3:4]
    err_disc = max(
        float((fused_d[0:1] - row0_ref).abs().max()),
        float((fused_d[1:2] - row1_ref).abs().max()),
        float((fused_d[2:3] - row2_ref).abs().max()),
        float((fused_d[3:4] - row3_ref).abs().max()),
    )
    assert err_disc < 1e-6 and float(ws_d[2][0]) == 0.0 and float(ws_d[2][2]) == 0.0 and float(ws_d[3][3]) == 0.0
    results["discontinuities_resets_coldstart"] = {
        "pass": True,
        "max_err": err_disc,
        "w_t": [round(float(x), 4) for x in ws_d[2].tolist()],
        "w_tp1": [round(float(x), 4) for x in ws_d[3].tolist()],
    }

    # Mixed batch vs unmodified runtime
    mix_cmds = [
        [[0.5, 0.0, 0.0]] * 4,
        [[0.0, 0.0, 0.0]] * 4,
        [[0.0, 0.0, 0.4]] * 4,
        [[0.3, 0.0, 0.0], [0.3, 0.0, 0.0], [0.35, 0.0, 0.0], [0.40, 0.0, 0.0]],
        [[0.0, 0.0, 0.0], [0.0, 0.0, 0.0], [0.0, 0.0, 0.0], [0.08, 0.0, 0.0]],
        [[0.2, 0.0, 0.0], [0.2, 0.0, 0.0], [0.2, 0.0, 0.0], [0.35, 0.0, 0.0]],
    ]
    Bm = len(mix_cmds)
    mp = [torch.randn((Bm, HORIZON, ACTION_DIM)) for _ in range(4)]
    mc_t = [torch.tensor([mix_cmds[b][s] for b in range(Bm)], dtype=torch.float64) for s in range(4)]
    mc_np = [np.asarray([mix_cmds[b][s] for b in range(Bm)], dtype=np.float64) for s in range(4)]
    mt_t = [torch.full((Bm,), 2.0 + 0.02 * s, dtype=torch.float64) for s in range(4)]
    mt_f = [2.0 + 0.02 * s for s in range(4)]
    rt_mix = _run_unmodified_runtime_fusion(mp, mc_np, mt_f)[-1]
    our_mix = af.fuse_recursive_chain([x[:, :4] for x in mp], mc_t, mt_t)
    err_mix = float((our_mix - rt_mix).abs().max().item())
    assert err_mix < 1e-6
    results["mixed_batch_vs_runtime"] = {"pass": True, "batch_size": Bm, "max_err": err_mix}

    return results


def test_gradients_and_pre_aug_invariance() -> dict[str, Any]:
    class _DummyAdapter:
        def __init__(self, plans_by_key: dict[tuple, torch.Tensor]):
            self.plans = plans_by_key
            self.predicted_state = torch.tensor([42.0])

        def encode_depth(self, obs):
            return obs["marker"]

        def __call__(self, obs, a, s, at, st, depth_condition=None):
            B = a.shape[0]
            out = []
            for i in range(B):
                tag = int(obs["tag"][i].item())
                out.append(self.plans[tag])
            return torch.stack(out, dim=0), torch.zeros_like(s), None

    class _DummyDiff:
        num_steps = 100

        def ddim_step(self, x, x0, t, t_prev):
            return x0

    # Batch of 2 pairs: pair0 steady move (w_t=0.25, w_{t+1}=0.25), pair1 reset break at t+1 (w_{t+1}=0)
    torch.manual_seed(77)
    p_tm2_0 = torch.randn((HORIZON, ACTION_DIM), requires_grad=True)
    p_tm1_0 = torch.randn((HORIZON, ACTION_DIM), requires_grad=True)
    p_t_0 = torch.randn((HORIZON, ACTION_DIM), requires_grad=True)
    p_tp1_0 = torch.randn((HORIZON, ACTION_DIM), requires_grad=True)
    p_tm2_1 = torch.randn((HORIZON, ACTION_DIM), requires_grad=True)
    p_tm1_1 = torch.randn((HORIZON, ACTION_DIM), requires_grad=True)
    p_t_1 = torch.randn((HORIZON, ACTION_DIM), requires_grad=True)
    p_tp1_1 = torch.randn((HORIZON, ACTION_DIM), requires_grad=True)

    plans_map = {
        10: p_tm2_0, 11: p_tm1_0, 12: p_t_0, 13: p_tp1_0,
        20: p_tm2_1, 21: p_tm1_1, 22: p_t_1, 23: p_tp1_1,
    }
    adapter = _DummyAdapter(plans_map)

    def mk_obs(tags: list[int], cmd_noise: float = 0.0, cmd_valid: bool = True):
        B = len(tags)
        return {
            "state": torch.zeros((B, 10, 114)),
            "marker": torch.zeros((B, 1)),
            "command": torch.full((B, 10, 3), cmd_noise),
            "command_valid": torch.full((B, 10), cmd_valid, dtype=torch.bool),
            "tag": torch.tensor(tags, dtype=torch.long),
        }

    def mk_batch(tags, cmds, times, eps, rbs, valids=None, cmd_noise=0.0, cmd_valid=True):
        d = {
            "obs": mk_obs(tags, cmd_noise=cmd_noise, cmd_valid=cmd_valid),
            "action": torch.zeros((len(tags), HORIZON, ACTION_DIM)),
            "raw_cmd": torch.tensor(cmds, dtype=torch.float32),
            "raw_time": torch.tensor(times, dtype=torch.float64),
            "episode_idx": torch.tensor(eps, dtype=torch.long),
            "reset_break": torch.tensor(rbs, dtype=torch.bool),
        }
        if valids is not None:
            d["valid"] = torch.tensor(valids, dtype=torch.bool)
        return d

    def run_loss(mode: str, cmd_noise: float = 0.0, cmd_valid: bool = True):
        cur = mk_batch([12, 22], [[0.5, 0, 0], [0.5, 0, 0]], [1.04, 1.04], [0, 1], [False, False], cmd_noise=cmd_noise, cmd_valid=cmd_valid)
        fol = mk_batch([13, 23], [[0.5, 0, 0], [0.5, 0, 0]], [1.06, 1.06], [0, 1], [False, True], cmd_noise=cmd_noise, cmd_valid=cmd_valid)
        fol["hist_prev1"] = mk_batch([11, 21], [[0.5, 0, 0], [0.5, 0, 0]], [1.02, 1.02], [0, 1], [False, False], valids=[True, True], cmd_noise=cmd_noise, cmd_valid=cmd_valid)
        fol["hist_prev2"] = mk_batch([10, 20], [[0.5, 0, 0], [0.5, 0, 0]], [1.00, 1.00], [0, 1], [False, False], valids=[True, True], cmd_noise=cmd_noise, cmd_valid=cmd_valid)
        return af.compute_adjacent_loss(adapter, _DummyDiff(), cur, torch.tensor([0, 1]), fol, mode=mode, det_z0=True)

    loss_rec, d_rec = run_loss("deploy_recursive")
    loss_2w, d_2w = run_loss("deploy_two_window")
    loss_leg, d_leg = run_loss("legacy")
    loss_cfgdrop, d_cfgdrop = run_loss("deploy_recursive", cmd_noise=999.0, cmd_valid=False)

    # predicted_state untouched
    assert float(adapter.predicted_state.item()) == 42.0
    # reconstruction & consistency identical across modes
    assert abs(d_rec["reconstruction"] - d_leg["reconstruction"]) < 1e-7
    assert abs(d_rec["consistency"] - d_leg["consistency"]) < 1e-7
    # Pre-aug / pre-norm / pre-CFG-drop invariance
    invar_err = float((d_rec["exec_pred_detached"] - d_cfgdrop["exec_pred_detached"]).abs().max().item())
    assert invar_err == 0.0 and d_rec["weights_last"] == d_cfgdrop["weights_last"]

    # Analytical gradient ratio check strictly on the executed term
    for t in plans_map.values():
        t.grad = None
    exec_only = F.mse_loss(af.fuse_recursive_chain(
        [p_tm2_0[None, :4].detach(), p_tm1_0[None, :4].detach(), p_t_0[None, :4], p_tp1_0[None, :4]],
        [torch.tensor([[0.5, 0, 0]])] * 4,
        [torch.tensor([1.0 + 0.02 * s], dtype=torch.float64) for s in range(4)],
    )[:, :3], torch.zeros((1, 3, ACTION_DIM)))
    exec_only.backward()
    # pair0: w_t=0.25, w_{t+1}=0.25
    # d F_{t+1}[:, s] / d P_{t+1}[:, s] = 0.75 (s=0,1,2)
    # d F_{t+1}[:, 0] / d P_t[:, 1] = 0.25 * 0.75 = 0.1875
    # d F_{t+1}[:, 1] / d P_t[:, 2] = 0.25 * 0.75 = 0.1875
    # d F_{t+1}[:, 2] / d P_t[:, 3] = 0.25 (slot 3 unfused!)
    g_tp1_0 = p_tp1_0.grad
    g_t_0 = p_t_0.grad
    assert p_tm2_0.grad is None and p_tm1_0.grad is None
    # Verify via full compute_adjacent_loss too: hist MUST have zero grad, pair1 reset_break -> zero executed grad on p_t_1
    for t in plans_map.values():
        t.grad = None
    # Check executed-only grad for full batch (including pair1 reset_break)
    loss_rec.backward()
    assert p_tm2_0.grad is None and p_tm1_0.grad is None and p_tm2_1.grad is None and p_tm1_1.grad is None
    assert p_t_0.grad is not None and p_tp1_0.grad is not None
    assert torch.isfinite(p_t_0.grad).all() and torch.isfinite(p_tp1_0.grad).all()

    # Verify exact analytical ratio on pair0 using direct chain
    p_tm2_0.grad = p_tm1_0.grad = p_t_0.grad = p_tp1_0.grad = None
    fused0 = af.fuse_recursive_chain(
        [p_tm2_0[None, :4].detach(), p_tm1_0[None, :4].detach(), p_t_0[None, :4], p_tp1_0[None, :4]],
        [torch.tensor([[0.5, 0, 0]])] * 4,
        [torch.tensor([1.0 + 0.02 * s], dtype=torch.float64) for s in range(4)],
    )
    exec_sum = fused0[:, :3].sum()
    exec_sum.backward()
    r0 = float(p_tp1_0.grad[0, 0].item())
    r1 = float(p_t_0.grad[1, 0].item())
    r2 = float(p_t_0.grad[2, 0].item())
    r3 = float(p_t_0.grad[3, 0].item())
    assert abs(r0 - 0.75) < 1e-6 and abs(r1 - 0.1875) < 1e-6 and abs(r2 - 0.1875) < 1e-6 and abs(r3 - 0.25) < 1e-6

    # Verify reset_break=True produces EXACTLY 0 executed grad on prev
    p_t_1.grad = p_tp1_1.grad = None
    fused1 = af.fuse_recursive_chain(
        [p_tm2_1[None, :4].detach(), p_tm1_1[None, :4].detach(), p_t_1[None, :4], p_tp1_1[None, :4]],
        [torch.tensor([[0.5, 0, 0]])] * 4,
        [torch.tensor([1.0 + 0.02 * s], dtype=torch.float64) for s in range(4)],
        reset_breaks=[torch.tensor([False]), torch.tensor([False]), torch.tensor([False]), torch.tensor([True])],
    )
    fused1[:, :3].sum().backward()
    assert p_t_1.grad is None or float(p_t_1.grad.abs().max().item()) == 0.0
    assert abs(float(p_tp1_1.grad[0, 0].item()) - 1.0) < 1e-6

    return {
        "pass": True,
        "predicted_state_untouched": True,
        "pre_aug_norm_cfg_invariance_err": invar_err,
        "hist_prev1_prev2_grad_is_none": True,
        "analytical_grad_weights": {"d_Ptp1_s0": r0, "d_Pt_s1": r1, "d_Pt_s2": r2, "d_Pt_s3_unfused": r3},
        "reset_break_prev_grad_zero": True,
        "recon_consistency_match_legacy": True,
    }


def _verify_no_future_label_access() -> dict[str, Any]:
    src = Path(af.__file__).read_text()
    tree = ast.parse(src)
    for node in ast.walk(tree):
        if isinstance(node, ast.FunctionDef) and node.name == "load_causal_obs_at_tick":
            for sub in ast.walk(node):
                if isinstance(sub, ast.Subscript) and isinstance(sub.slice, ast.Constant):
                    assert sub.slice.value not in ("action", "future_state", "height_scan"), (
                        f"Forbidden subscript {sub.slice.value!r} in load_causal_obs_at_tick"
                    )
                if isinstance(sub, ast.Attribute):
                    assert sub.attr != "anchors", "Forbidden .anchors access in load_causal_obs_at_tick"
    return {"pass": True, "forbidden_keys_absent_in_load_causal_obs_at_tick": True}


def test_real_data_pairs_vs_runtime() -> dict[str, Any]:
    norm = json.loads(NORM_PATH.read_text())
    index = json.loads(MERGED_INDEX.read_text())
    plan = np.load(PLAN_NPZ)
    ds = R6DDataset(index, "train", norm, include_recursive_history=True)

    wp = plan["want_pair"]
    prim_ids = plan["primary_ids"][wp]
    ep_ids = plan["episode_idx"][wp]
    ticks = plan["anchor_tick"][wp]

    picked: dict[str, int] = {}
    ep_cache: dict[int, tuple[np.ndarray, np.ndarray, np.ndarray]] = {}
    for idx_val, e, t in zip(prim_ids.tolist(), ep_ids.tolist(), ticks.tolist()):
        if len(picked) >= 8:
            break
        if e not in ep_cache:
            with h5py.File(ds.episodes[e]["h5_path"], "r") as f:
                ep_cache[e] = (
                    f["command"][:, :3].astype(np.float32),
                    f["train_window_valid"][:].astype(bool),
                    (f["student_executed"][:] > 0) if "student_executed" in f else np.zeros(len(f["state"]), dtype=bool),
                )
        cmd, twv, se = ep_cache[e]
        if "cold_t9" not in picked and t == 9:
            picked["cold_t9"] = idx_val
        elif "cold_t10" not in picked and t == 10:
            picked["cold_t10"] = idx_val
        elif "steady_moving" not in picked and t >= 12 and np.abs(cmd[t + 1]).max() >= 0.01 and twv[t - 1] and twv[t - 2] and np.all(cmd[t - 2] == cmd[t + 1]) and np.all(cmd[t - 1] == cmd[t + 1]):
            picked["steady_moving"] = idx_val
        elif "steady_stop" not in picked and t >= 12 and np.abs(cmd[t + 1]).max() < 0.01 and np.all(cmd[t - 2] == cmd[t + 1]) and np.all(cmd[t - 1] == cmd[t + 1]):
            picked["steady_stop"] = idx_val
        elif "yaw_turn" not in picked and t >= 12 and abs(cmd[t + 1, 2]) >= 0.15:
            picked["yaw_turn"] = idx_val
        elif "trans_tm1_to_t" not in picked and t >= 12 and np.abs(cmd[t] - cmd[t - 1]).max() > 0.0:
            picked["trans_tm1_to_t"] = idx_val
        elif "trans_tm2_to_tm1" not in picked and t >= 12 and np.abs(cmd[t - 1] - cmd[t - 2]).max() > 0.0:
            picked["trans_tm2_to_tm1"] = idx_val
        elif "nonvalid_se_hist" not in picked and t >= 12 and (not twv[t - 1]) and se[t - 1]:
            picked["nonvalid_se_hist"] = idx_val

    assert len(picked) >= 6, f"Only found categories: {picked}"

    # Load frozen S400 model on CPU once (0 optimizer steps!)
    model = PointMapCommandCFGDenoiser(width=512, layers=6, heads=8, num_steps=100, history_window=4).eval()
    ckpt = torch.load(S400_CKPT, map_location="cpu", weights_only=False)
    model.load_state_dict(ckpt.get("ema", ckpt["model"]), strict=True)
    del ckpt
    diffusion = Diffusion(torch.device("cpu"), **SCHEDULE)
    adapter = LossAdapter(model)
    rt_sampler = TwoPassPointMapCmdCFG(model, diffusion, "off", 1.0).eval()

    norm_s_m = torch.as_tensor(norm["fields"]["state"]["mean"], dtype=torch.float32)
    norm_s_s = torch.as_tensor(norm["fields"]["state"]["std"], dtype=torch.float32)
    norm_c_m = torch.as_tensor(norm["fields"]["command"]["mean"][:3], dtype=torch.float32)
    norm_c_s = torch.as_tensor(norm["fields"]["command"]["std"][:3], dtype=torch.float32)

    case_reports = {}
    max_rt_err_all = 0.0
    for cname, ds_idx in sorted(picked.items()):
        first, following = ds[(int(ds_idx), True)]
        eid = int(first["episode_idx"].item())
        t = int(first["anchor_tick"].item())
        assert int(following["episode_idx"].item()) == eid and int(following["anchor_tick"].item()) == t + 1
        # Check physical tick alignment of hist_prev1/hist_prev2
        if t == 9:
            assert not bool(following["hist_prev1"]["valid"].item()) and not bool(following["hist_prev2"]["valid"].item())
        elif t == 10:
            assert bool(following["hist_prev1"]["valid"].item()) and int(following["hist_prev1"]["anchor_tick"].item()) == 9
            assert not bool(following["hist_prev2"]["valid"].item())
        else:
            assert bool(following["hist_prev1"]["valid"].item()) and int(following["hist_prev1"]["anchor_tick"].item()) == t - 1
            assert bool(following["hist_prev2"]["valid"].item()) and int(following["hist_prev2"]["anchor_tick"].item()) == t - 2
            assert int(following["hist_prev1"]["episode_idx"].item()) == eid and int(following["hist_prev2"]["episode_idx"].item()) == eid
        if cname == "nonvalid_se_hist":
            with h5py.File(ds.episodes[eid]["h5_path"], "r") as f:
                assert not bool(f["train_window_valid"][t - 1])
                assert bool(f["student_executed"][t - 1] > 0)

        cur_b = build_pointmaps_on_gpu(default_collate([first]), augment=False)
        cur_b["obs"]["command_valid"] = torch.ones_like(cur_b["obs"]["base_velocity_valid"])
        fol_raw = default_collate([following])
        idx_t = torch.tensor([0], dtype=torch.long)
        valid_t = torch.tensor([True], dtype=torch.bool)
        fol_b = af.prepare_following_batch(
            fol_raw, idx_t, valid_t, norm_s_m, norm_s_s, norm_c_m, norm_c_s,
            build_pm_fn=build_pointmaps_on_gpu, move_fn=lambda x, d: x,
            device=torch.device("cpu"), augment=False, apply_aug_fn=None,
        )

        # Compute via our training module (det_z0=True for exact comparison vs runtime)
        with torch.no_grad():
            loss_rec, d_rec = af.compute_adjacent_loss(adapter, diffusion, cur_b, idx_t, fol_b, mode="deploy_recursive", det_z0=True)
            loss_2w, d_2w = af.compute_adjacent_loss(adapter, diffusion, cur_b, idx_t, fol_b, mode="deploy_two_window", det_z0=True)
            loss_leg, d_leg = af.compute_adjacent_loss(adapter, diffusion, cur_b, idx_t, fol_b, mode="legacy", det_z0=True)

            # Run real PointMapStudentAdapter.plan sequentially on the exact same causal obs chain
            seq_obs, seq_cmds, seq_times = [], [], []
            for slot_name in ("hist_prev2", "hist_prev1"):
                sl = fol_b[slot_name]
                if bool(sl["valid"][0].item()):
                    seq_obs.append({k: v for k, v in sl["obs"].items()})
                    seq_cmds.append(sl["raw_cmd"][0].numpy().astype(np.float64))
                    seq_times.append(float(sl["raw_time"][0].item()))
            seq_obs.append({k: v for k, v in cur_b["obs"].items()})
            seq_cmds.append(cur_b["raw_cmd"][0].numpy().astype(np.float64))
            seq_times.append(float(cur_b["raw_time"][0].item()))
            seq_obs.append({k: v for k, v in fol_b["obs"].items()})
            seq_cmds.append(fol_b["raw_cmd"][0].numpy().astype(np.float64))
            seq_times.append(float(fol_b["raw_time"][0].item()))

            za = torch.zeros((1, HORIZON, ACTION_DIM))
            zs = torch.zeros((1, HORIZON, CONTINUOUS_DIM))
            raw_plans = [rt_sampler.denoise(ob, za, zs)[0].float() for ob in seq_obs]
            rt_out = _run_unmodified_runtime_fusion(raw_plans, [c[None, :] for c in seq_cmds], seq_times)[-1]

        err_rt = float((d_rec["exec_pred_detached"] - rt_out[:, :3]).abs().max().item())
        max_rt_err_all = max(max_rt_err_all, err_rt)
        assert err_rt < 1e-5, f"{cname}: real-data err_rt={err_rt}"

        gap_2w = float((d_2w["exec_pred_detached"] - rt_out[:, :3]).abs().max().item())
        gap_leg = float((d_leg["exec_pred_detached"] - rt_out[:, :3]).abs().max().item())
        case_reports[cname] = {
            "pass": True,
            "episode_idx": eid,
            "anchor_tick_t": t,
            "chain_len": len(seq_obs),
            "raw_cmd_tp1": [round(float(x), 4) for x in fol_b["raw_cmd"][0].tolist()],
            "w_last": round(float(d_rec["weights_last"][0]), 6),
            "max_err_recursive_vs_runtime": err_rt,
            "max_gap_2win_vs_runtime": round(gap_2w, 6),
            "max_gap_legacy_vs_runtime": round(gap_leg, 6),
            "exec_mse_recursive": round(d_rec["executed"], 6),
            "exec_mse_2win": round(d_2w["executed"], 6),
            "exec_mse_legacy": round(d_leg["executed"], 6),
        }

    return {
        "pass": True,
        "max_err_across_all_real_cases": max_rt_err_all,
        "cases": case_reports,
    }


def main() -> None:
    OUT_JSON.parent.mkdir(parents=True, exist_ok=True)
    OUT_MD.parent.mkdir(parents=True, exist_ok=True)

    r_ast = _verify_no_future_label_access()
    r_rt = test_runtime_equivalence_and_boundaries()
    r_grad = test_gradients_and_pre_aug_invariance()
    r_real = test_real_data_pairs_vs_runtime()

    report = {
        "status": "ACTION_FUSION_CPU_TESTS_PASSED",
        "cuda_used": False,
        "optimizer_steps": 0,
        "no_future_label_ast_check": r_ast,
        "synthetic_runtime_equivalence": r_rt,
        "gradients_and_pre_aug_invariance": r_grad,
        "real_data_s400_vs_runtime": r_real,
        "known_nuances_and_deviations": [
            "Exact 4-tick [t-2, t-1, t, t+1] recursion matches PointMapStudentAdapter.plan with ZERO approximation error because slot 3 is never fused.",
            "Native float32 command precision preserved (matching H5 / StudentAdapter.step & NumPy vector comparisons): float32(±0.01) yields moving weight 0.25; nextafter(±0.01, 0) yields stop weight 0.75; timestamps stay float64.",
            "Training uses stochastic two-pass noise (det_z0=False) matching train_dp_ddp_r5.two_pass_predictions; deterministic det_z0=True is used for exact runtime parity tests.",
            "Earlier history ticks (t-2, t-1) run under torch.no_grad(); full gradients flow into prev (t) and nxt (t+1).",
            "RNG consumption disclosure: deploy_recursive consumes extra RNG draws relative to legacy / deploy_two_window because of earlier-history (t-2, t-1) pointmap/state augmentations and stochastic two-pass DDIM noise; legacy mode preserves original RNG consumption identically.",
            "Cold-start truncation: t=9 (67 real pairs in deploy_candidate_v2 plan) drops t-2 & t-1; t=10 (71 real pairs) drops t-2 and starts at t-1=9. Non-valid student-executed history ticks (3,496 t-1 / 4,439 t-2) are loaded by exact physical tick without rolling back valid anchor indices or reading future labels.",
            "Legacy 2-window fusion (--adj-fusion-mode legacy) and 2-window deploy formula (--adj-fusion-mode deploy_two_window) are preserved strictly for reproducibility/ablation; default is deploy_recursive.",
        ],
    }
    OUT_JSON.write_text(json.dumps(report, indent=2) + "\n")

    md = [
        "# R6E-Fix Training-Side Action Fusion Fix — CPU Verification Report",
        "",
        "- Verdict: **`ACTION_FUSION_CPU_TESTS_PASSED`** (`CUDA_VISIBLE_DEVICES=\"\"`, **0 optimizer steps**, no GPU/closed-loop/real-robot run).",
        "- Default mode: `--adj-fusion-mode deploy_recursive` in `scripts/train_r6e_fix_single_gpu.py` (exact 4-tick recursion via `scripts/r6e_fix_action_fusion.py`).",
        "- Reproducibility modes: `--adj-fusion-mode legacy` (exact old `reference_control.fuse_actions`) and `--adj-fusion-mode deploy_two_window` (2-window approximation).",
        "",
        "## 1. Synthetic Runtime Equivalence & Boundaries",
        "",
        f"- Steady moving (10 ticks): err=`{r_rt['steady_moving_10tick']['max_err_4tick_exact']}`, `w_last={r_rt['steady_moving_10tick']['w_last']}`, 2-win gap=`{r_rt['steady_moving_10tick']['gap_2win_vs_runtime']}`, legacy gap=`{r_rt['steady_moving_10tick']['gap_legacy_vs_runtime']}`",
        f"- Steady stop (10 ticks): err=`{r_rt['steady_stop_10tick']['max_err_4tick_exact']}`, `w_last={r_rt['steady_stop_10tick']['w_last']}`, 2-win gap=`{r_rt['steady_stop_10tick']['gap_2win_vs_runtime']}`, legacy gap=`{r_rt['steady_stop_10tick']['gap_legacy_vs_runtime']}`",
        f"- Mixed batch (6 regimes): err=`{r_rt['mixed_batch_vs_runtime']['max_err']}`",
        f"- Discontinuities / resets / cold-start (`t=9`, `t=10`, cross-ep, `reset_break`): err=`{r_rt['discontinuities_resets_coldstart']['max_err']}`, `w_t={r_rt['discontinuities_resets_coldstart']['w_t']}`, `w_tp1={r_rt['discontinuities_resets_coldstart']['w_tp1']}`",
        f"- Float32 `±0.01` / `nextafter` (all 3 axes, 18 cases): max err=`{r_rt['thresholds']['float32_pm001_nextafter_all_axes']['max_err']}`",
        f"- 512-row float32 mixed stress batch vs unmodified runtime: rows>1e-6=`{r_rt['thresholds']['stress_512_float32_vs_runtime']['rows_gt_1e6']}`, max err=`{r_rt['thresholds']['stress_512_float32_vs_runtime']['max_err']}`",
        "",
        "## 2. Gradients & Pre-Aug / Pre-Norm / Pre-CFG-Drop Invariance",
        "",
        f"- Pre-aug/norm/CFG-drop invariance diff: **`{r_grad['pre_aug_norm_cfg_invariance_err']}`**",
        f"- `hist_prev1` / `hist_prev2` grad is `None`: **`{r_grad['hist_prev1_prev2_grad_is_none']}`**",
        f"- `reset_break=True` zero `prev` executed grad: **`{r_grad['reset_break_prev_grad_zero']}`**",
        f"- Analytical gradient weights (steady move): `{r_grad['analytical_grad_weights']}`",
        f"- `reconstruction` & `consistency` identical to legacy: **`{r_grad['recon_consistency_match_legacy']}`**",
        f"- `adapter.predicted_state` untouched: **`{r_grad['predicted_state_untouched']}`**",
        "",
        "## 3. Real-Data Paired Verification (`s400` on CPU, `det_z0=True`, `4,803` Pool)",
        "",
        f"- Max abs diff across all real regimes vs unmodified `PointMapStudentAdapter.plan`: **`{r_real['max_err_across_all_real_cases']}`**",
        "",
        "| Case | eid | t | Chain | raw_cmd[t+1] | w_last | err_rec_vs_rt | gap_2win | gap_legacy | mse_rec | mse_2win | mse_legacy |",
        "| --- | ---: | ---: | ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for cname, cr in r_real["cases"].items():
        md.append(
            f"| `{cname}` | {cr['episode_idx']} | {cr['anchor_tick_t']} | {cr['chain_len']} | `{cr['raw_cmd_tp1']}` | "
            f"{cr['w_last']} | {cr['max_err_recursive_vs_runtime']:.2e} | {cr['max_gap_2win_vs_runtime']} | {cr['max_gap_legacy_vs_runtime']} | "
            f"{cr['exec_mse_recursive']} | {cr['exec_mse_2win']} | {cr['exec_mse_legacy']} |"
        )
    md += ["", "## 4. Deviations & Nuances", ""]
    for n in report["known_nuances_and_deviations"]:
        md.append(f"- {n}")
    OUT_MD.write_text("\n".join(md) + "\n")
    print("ACTION_FUSION_CPU_TESTS_PASSED", str(OUT_JSON), str(OUT_MD), flush=True)


if __name__ == "__main__":
    main()
