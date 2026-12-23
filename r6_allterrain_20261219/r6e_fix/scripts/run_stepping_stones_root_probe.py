#!/usr/bin/env python3
"""Minimal frozen root-cause probe for stepping_stones_columns (nom_d4_20ms, seed=61224107).

Reuses eval_r6e_diag.build_diag_patched_source() read-only in memory without modifying
any formal script or dataset. Does NOT pass --seconds so eval_multiskill_dp.py preserves
its exact default 15 s (750-tick) schedule/RNG generation; breaks cleanly after tick 359.

Modes:
  (default)        Locked serial orchestrator on idle GPU 2: s400_rep1, s600_rep1, s400_rep2 + CPU analysis.
  --probe-worker   Single instrumented worker run (invoked by orchestrator via run_3090_data.sh).
  --analyze-only   CPU-only analysis from already-saved probe JSONs.
"""

from __future__ import annotations

import argparse
import fcntl
import hashlib
import json
import math
import os
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

ROOT = Path("/data/g1_stairs_work/r6_allterrain_20261219/r6e_fix")
OUT_DIR = ROOT / "reports" / "root_probe"
LOCK_PATH = ROOT / "queue" / "r6e_fix_gpu.lock"
RUN_SH = "/data/g1_stairs_work/multiskill_20261206/scripts/run_3090_data.sh"
PYTHON = "/data/g1_stairs_work/hsgym/bin/python3"
S400_CKPT = "/data/g1_stairs_work/r6_allterrain_20261219/r6d/train_p10_s400_v2/student_final.pt"
S600_CKPT = str(ROOT / "train_deploy_cand_s600" / "student_final.pt")
S400_SHA = "f01ec85b8a72c87e3f44cb671fab45231254a71e67b9d82c1bbcbb1c15e44546"
S600_SHA = "d1fdf5f8078b3934dc05608290f282fb9599d297d962e6e43c0e01284595a80e"
SEED = 61224107
CAP_TICKS = 360
FOCUS_ENVS = [4, 10, 15]
JOINT_NAMES = [
    "left_hip_pitch_joint",
    "left_hip_roll_joint",
    "left_knee_joint",
    "left_ankle_pitch_joint",
    "left_ankle_roll_joint",
    "right_hip_pitch_joint",
    "right_hip_roll_joint",
    "right_knee_joint",
    "right_ankle_pitch_joint",
    "right_ankle_roll_joint",
]


def _arr_sha(arr) -> str:
    import numpy as np
    a = np.ascontiguousarray(arr)
    return hashlib.sha256(a.tobytes()).hexdigest()


def _build_corridor_geometry(hf, hs: float, vs: float, bs: float, x0: float, y0: float):
    """Extract exact binary stone mask, signed edge distance (m), and stone boxes from heightfield."""
    import numpy as np
    from scipy.ndimage import distance_transform_edt, label

    x_lo = x0 - 1.5
    x_hi = x0 + 6.5
    y_lo = y0 - 2.5
    y_hi = y0 + 2.5
    ix0 = max(0, int(math.floor((x_lo + bs) / hs)))
    ix1 = min(hf.shape[0], int(math.ceil((x_hi + bs) / hs)) + 1)
    iy0 = max(0, int(math.floor((y_lo + bs) / hs)))
    iy1 = min(hf.shape[1], int(math.ceil((y_hi + bs) / hs)) + 1)
    z_corr = hf[ix0:ix1, iy0:iy1].astype(np.float64) * vs
    pit_z = float(np.min(z_corr))
    stone_mask = z_corr > (pit_z + 0.15)
    non_stone_max = float(np.max(z_corr[~stone_mask])) if np.any(~stone_mask) else pit_z
    stone_min = float(np.min(z_corr[stone_mask])) if np.any(stone_mask) else pit_z
    stone_max = float(np.max(z_corr[stone_mask])) if np.any(stone_mask) else pit_z

    dist_in = distance_transform_edt(stone_mask, sampling=(hs, hs))
    dist_out, nearest_idx = distance_transform_edt(~stone_mask, sampling=(hs, hs), return_indices=True)
    # Subtract half cell so boundary between inside/outside cell sits at ~0
    signed_dist = np.where(stone_mask, dist_in - 0.5 * hs, -(dist_out - 0.5 * hs))
    nearest_stone_z = z_corr[nearest_idx[0], nearest_idx[1]]

    # Connected component stone boxes within walking corridor around spawn
    lbl, ncomp = label(stone_mask)
    boxes = []
    for cid in range(1, ncomp + 1):
        xs, ys = np.nonzero(lbl == cid)
        wx0 = (ix0 + int(xs.min())) * hs - bs
        wx1 = (ix0 + int(xs.max()) + 1) * hs - bs
        wy0 = (iy0 + int(ys.min())) * hs - bs
        wy1 = (iy0 + int(ys.max()) + 1) * hs - bs
        if wx1 < x0 - 0.8 or wx0 > x0 + 4.5 or wy1 < y0 - 1.5 or wy0 > y0 + 1.5:
            continue
        vals = z_corr[xs, ys]
        boxes.append({
            "cid": int(cid),
            "dx_range": [round(wx0 - x0, 3), round(wx1 - x0, 3)],
            "dy_range": [round(wy0 - y0, 3), round(wy1 - y0, 3)],
            "z_min": round(float(vals.min()), 4),
            "z_max": round(float(vals.max()), 4),
            "cells": int(len(xs)),
        })
    boxes.sort(key=lambda b: (b["dx_range"][0], b["dy_range"][0]))

    def query(wx: float, wy: float, wz: float) -> dict:
        ix = int(np.clip(math.floor((wx + bs) / hs), 0, hf.shape[0] - 1))
        iy = int(np.clip(math.floor((wy + bs) / hs), 0, hf.shape[1] - 1))
        z_g = float(hf[ix, iy]) * vs
        ci = int(np.clip(ix - ix0, 0, z_corr.shape[0] - 1))
        cj = int(np.clip(iy - iy0, 0, z_corr.shape[1] - 1))
        on_s = bool(stone_mask[ci, cj])
        ed = float(signed_dist[ci, cj])
        nz = float(nearest_stone_z[ci, cj])
        return {
            "on_stone": on_s,
            "edge_dist_m": round(ed, 4),
            "z_ground": round(z_g, 4),
            "nearest_stone_z": round(nz, 4),
            "z_above_ground": round(wz - z_g, 4),
            "z_above_nearest_stone": round(wz - nz, 4),
        }

    meta = {
        "horizontal_scale": hs,
        "vertical_scale": vs,
        "border_size": bs,
        "pit_z": round(pit_z, 4),
        "non_stone_max_z": round(non_stone_max, 4),
        "stone_z_range": [round(stone_min, 4), round(stone_max, 4)],
        "clean_pit_stone_gap": bool((stone_min - non_stone_max) > 0.15),
        "stone_boxes_rel_spawn": boxes,
    }
    return query, meta


def _install_probe_helpers():
    import numpy as np

    def _rpy_from_quat_xyzw(q):
        x, y, z, w = float(q[0]), float(q[1]), float(q[2]), float(q[3])
        sinr_cosp = 2.0 * (w * x + y * z)
        cosr_cosp = 1.0 - 2.0 * (x * x + y * y)
        roll = math.atan2(sinr_cosp, cosr_cosp)
        sinp = 2.0 * (w * y - z * x)
        sinp = max(-1.0, min(1.0, sinp))
        pitch = math.asin(sinp)
        siny_cosp = 2.0 * (w * z + x * y)
        cosy_cosp = 1.0 - 2.0 * (y * y + z * z)
        yaw = math.atan2(siny_cosp, cosy_cosp)
        return math.degrees(roll), math.degrees(pitch), math.degrees(yaw)

    def _wrap_deg(a):
        return (a + 180.0) % 360.0 - 180.0

    def _r4(arr):
        return [round(float(x), 4) for x in arr]

    def _r3(arr):
        return [round(float(x), 3) for x in arr]

    return _rpy_from_quat_xyzw, _wrap_deg, _r4, _r3


def _run_probe_worker(args: argparse.Namespace) -> None:
    for _p in (
        "/data/g1_stairs_work/r6_allterrain_20261219/r6e/scripts",
        "/data/g1_stairs_work/r6_allterrain_20261219/r6d/scripts",
        "/data/g1_stairs_work/il_r2_20261215/scripts",
        "/data/g1_stairs_work/multiskill_20261206/scripts",
    ):
        if _p not in sys.path:
            sys.path.insert(0, _p)

    import eval_r6e_diag as diag

    # Build worker argv matching the exact formal nominal d4 20ms command (NO --seconds!)
    worker_out = OUT_DIR / "runs" / args.run_name
    worker_out.mkdir(parents=True, exist_ok=True)
    probe_json_path = OUT_DIR / f"{args.run_name}_probe.json"

    src = diag.build_diag_patched_source()

    def rep(old: str, new: str, label: str) -> None:
        nonlocal src
        cnt = src.count(old)
        assert cnt == 1, f"Probe patch {label} expected 1 match, got {cnt}"
        src = src.replace(old, new, 1)

    # 1. Extend substep callback to record per-tick clipping/diff/torque stats for focus envs
    rep(
        "    def _d_substep_cb(idx, desired, rate, sent, tau):\n"
        "        if not active[0]:\n"
        "            return\n"
        "        _des = npcopy(desired)\n"
        "        _rat = npcopy(rate)\n"
        "        _snt = npcopy(sent)\n"
        "        _sc = np.any(np.abs(_des - _rat) > 1e-5, axis=1)\n"
        "        _pc = np.any(np.abs(_rat - _snt) > 1e-5, axis=1)\n"
        "        _d_slew_cnt[live] += _sc[live].astype(np.int64)\n"
        "        _d_pd_cnt[live] += _pc[live].astype(np.int64)\n"
        "        _d_sub_cnt[live] += 1\n",
        "    _pr_sub = {}\n"
        "    _pr_jnames = _PR_JOINT_NAMES\n"
        "    _pr_jidx = [sim.dof_names.index(_jn) for _jn in _pr_jnames]\n"
        "    _pr_ka_idx = [sim.dof_names.index(_jn) for _jn in ('left_knee_joint', 'left_ankle_pitch_joint', 'left_ankle_roll_joint', 'right_knee_joint', 'right_ankle_pitch_joint', 'right_ankle_roll_joint')]\n"
        "    _pr_foot_bidx = [sim.body_names.index('left_ankle_roll_link'), sim.body_names.index('right_ankle_roll_link')]\n"
        "    def _pr_reset_sub():\n"
        "        _pr_sub['slew_hits'] = np.zeros(n, dtype=np.int32)\n"
        "        _pr_sub['pd_hits'] = np.zeros(n, dtype=np.int32)\n"
        "        _pr_sub['slew_max_all'] = np.zeros(n, dtype=np.float32)\n"
        "        _pr_sub['slew_max_ka'] = np.zeros(n, dtype=np.float32)\n"
        "        _pr_sub['pd_max_all'] = np.zeros(n, dtype=np.float32)\n"
        "        _pr_sub['pd_max_ka'] = np.zeros(n, dtype=np.float32)\n"
        "        _pr_sub['tau_max_ka'] = np.zeros(n, dtype=np.float32)\n"
        "        _pr_sub['last_rate'] = None\n"
        "        _pr_sub['last_sent'] = None\n"
        "    _pr_reset_sub()\n"
        "    def _d_substep_cb(idx, desired, rate, sent, tau):\n"
        "        if not active[0]:\n"
        "            return\n"
        "        _des = npcopy(desired)\n"
        "        _rat = npcopy(rate)\n"
        "        _snt = npcopy(sent)\n"
        "        _tau = npcopy(tau)\n"
        "        _sdiff = np.abs(_des - _rat)\n"
        "        _pdiff = np.abs(_rat - _snt)\n"
        "        _sc = np.any(_sdiff > 1e-5, axis=1)\n"
        "        _pc = np.any(_pdiff > 1e-5, axis=1)\n"
        "        _d_slew_cnt[live] += _sc[live].astype(np.int64)\n"
        "        _d_pd_cnt[live] += _pc[live].astype(np.int64)\n"
        "        _d_sub_cnt[live] += 1\n"
        "        _pr_sub['slew_hits'] += _sc.astype(np.int32)\n"
        "        _pr_sub['pd_hits'] += _pc.astype(np.int32)\n"
        "        _pr_sub['slew_max_all'] = np.maximum(_pr_sub['slew_max_all'], _sdiff.max(1))\n"
        "        _pr_sub['slew_max_ka'] = np.maximum(_pr_sub['slew_max_ka'], _sdiff[:, _pr_ka_idx].max(1))\n"
        "        _pr_sub['pd_max_all'] = np.maximum(_pr_sub['pd_max_all'], _pdiff.max(1))\n"
        "        _pr_sub['pd_max_ka'] = np.maximum(_pr_sub['pd_max_ka'], _pdiff[:, _pr_ka_idx].max(1))\n"
        "        _pr_sub['tau_max_ka'] = np.maximum(_pr_sub['tau_max_ka'], np.abs(_tau[:, _pr_ka_idx]).max(1))\n"
        "        _pr_sub['last_rate'] = _rat\n"
        "        _pr_sub['last_sent'] = _snt\n",
        "probe_substep_cb",
    )

    # 2. Capture pre-step-0 parity snapshot & corridor geometry right after capture(0.0)
    rep(
        "    capture(0.0)\n"
        "    active[0] = True\n",
        "    capture(0.0)\n"
        "    _pr_hf = getattr(terrain.terrain, 'height_field_raw', None)\n"
        "    assert _pr_hf is not None, 'height_field_raw is None'\n"
        "    _pr_hs = float(terrain.terrain.horizontal_scale)\n"
        "    _pr_vs = float(terrain.terrain.vertical_scale)\n"
        "    _pr_bs = float(terrain.terrain.border_size)\n"
        "    _pr_geom_fn = {}\n"
        "    _pr_geom_meta = {}\n"
        "    for _fe in _PR_FOCUS_ENVS:\n"
        "        _qf, _qm = _PR_BUILD_CORRIDOR(_pr_hf, _pr_hs, _pr_vs, _pr_bs, float(x0[_fe]), float(y0[_fe]))\n"
        "        _pr_geom_fn[_fe] = _qf\n"
        "        _pr_geom_meta[str(_fe)] = _qm\n"
        "    _pr_tm = getattr(env, 'termination_manager', None)\n"
        "    _pr_term_cfg = {}\n"
        "    if _pr_tm is not None:\n"
        "        for _tn, _tc in zip(_pr_tm._term_names, _pr_tm._term_cfgs):\n"
        "            _pr_term_cfg[str(_tn)] = {'is_timeout': bool(_tc.is_timeout), 'params': {str(_k): (float(_v) if isinstance(_v, (int, float)) else str(_v)) for _k, _v in dict(_tc.params).items()}}\n"
        "    _pr_t0_depth_sha = {str(_e): _PR_ARR_SHA(bank.data[_e]['depth'][-1]) for _e in range(n)}\n"
        "    _pr_t0_depth_val = {str(_e): round(float(np.mean(bank.data[_e]['depth_valid'][-1])), 4) for _e in range(n)}\n"
        "    _pr_init_snapshot = {\n"
        "        'run_name': _PR_RUN_NAME,\n"
        "        'checkpoint': str(args.checkpoint.resolve()),\n"
        "        'actual_ckpt_sha256': _r6d_sha256_file(args.checkpoint.resolve()),\n"
        "        'seed': int(args.seed),\n"
        "        'terrain': str(args.terrain),\n"
        "        'delay_substeps': int(args.delay_substeps),\n"
        "        'delay_ticks': int(delay_ticks),\n"
        "        'delay_ms': int(delay_ticks * 2),\n"
        "        'cfg_mode': str(args.cfg_mode),\n"
        "        'cfg_scale': float(1.0 if args.cfg_mode == 'off' else args.cfg_scale),\n"
        "        'noisy_depth': bool(args.noisy_depth),\n"
        "        'vx': float(args.vx),\n"
        "        'dt': float(dt),\n"
        "        'seconds_default_from_schedule': float(seconds),\n"
        "        'steps_total_schedule': int(steps),\n"
        "        'steps_executed_cap': int(_PR_CAP_TICKS),\n"
        "        'levels': [int(_lv) for _lv in levels],\n"
        "        'cols': [int(_c) for _c in cols],\n"
        "        'body_height_mode': str(getattr(terrain, '_body_height_mode', 'unknown')),\n"
        "        'termination_terms': _pr_term_cfg,\n"
        "        'joint_names_recorded': list(_pr_jnames),\n"
        "        'joint_indices_recorded': [int(_i) for _i in _pr_jidx],\n"
        "        'sole_offsets': {str(_s): [round(float(_v), 5) for _v in fk.sole_offsets[_s]] for _s in ('left', 'right')},\n"
        "        'heel_toe_local': {str(_s): [[round(float(_v), 5) for _v in _pt] for _pt in fk.heel_toe[_s]] for _s in ('left', 'right')},\n"
        "        'has_sim_contact_forces': bool(hasattr(sim, 'contact_forces') and sim.contact_forces is not None),\n"
        "        'friction_audit': {\n"
        "            'mode': _post_reset_fric['friction_injection_mode'],\n"
        "            'ground_static': float(_post_reset_fric['readback']['terrain_static_friction']),\n"
        "            'ground_dynamic': float(_post_reset_fric['readback']['terrain_dynamic_friction']),\n"
        "            'left_eq_precreate': bool(_post_reset_fric['readback']['left_readback'] == _post_create_fric['precreate_left']),\n"
        "            'right_eq_precreate': bool(_post_reset_fric['readback']['right_readback'] == _post_create_fric['precreate_right']),\n"
        "            'non_foot_max_diff': float(_post_reset_fric['readback']['non_foot_max_diff']),\n"
        "        },\n"
        "        'hashes': {\n"
        "            'initial_root_states': _PR_ARR_SHA(initial),\n"
        "            'initial_dof_pos': _PR_ARR_SHA(npcopy(sim.dof_pos)),\n"
        "            'initial_dof_vel': _PR_ARR_SHA(npcopy(sim.dof_vel)),\n"
        "            'env_origins': _PR_ARR_SHA(npcopy(terrain.env_origins)),\n"
        "            'full_schedule': _PR_ARR_SHA(schedule),\n"
        "            'height_field_raw': _PR_ARR_SHA(_pr_hf),\n"
        "            't0_depth_sha_by_env': _pr_t0_depth_sha,\n"
        "        },\n"
        "        't0_depth_valid_ratio_by_env': _pr_t0_depth_val,\n"
        "        'per_env_init': [\n"
        "            {'env': int(_e), 'level': int(levels[_e]), 'col': int(cols[_e]), 'x0': round(float(x0[_e]), 4), 'y0': round(float(y0[_e]), 4), 'z0': round(float(z0[_e]), 4)}\n"
        "            for _e in range(n)\n"
        "        ],\n"
        "        'corridor_geometry': _pr_geom_meta,\n"
        "        'cli_args': list(sys.argv),\n"
        "    }\n"
        "    _pr_focus_ticks = {str(_e): [] for _e in _PR_FOCUS_ENVS}\n"
        "    _pr_all16_ticks = []\n"
        "    _pr_rpy_fn, _pr_wrap_fn, _pr_r4, _pr_r3 = _PR_HELPERS()\n"
        "    active[0] = True\n",
        "probe_init_snapshot",
    )

    # 3. Reset substep accumulators right before env.step and record pre/post data right after
    rep(
        "                raw_exec = np.clip((target - defaults) / scales, -100, 100).astype(np.float32)\n"
        "                env.step({'actions': torch.as_tensor(raw_exec, dtype=torch.float32)})\n",
        "                _pr_pre_live = live.copy()\n"
        "                _pr_pre_base_h = npcopy(terrain.base_heights).reshape(-1)\n"
        "                _pr_pre_ncf = npcopy(sim.contact_forces) if hasattr(sim, 'contact_forces') and sim.contact_forces is not None else None\n"
        "                _pr_reset_sub()\n"
        "                raw_exec = np.clip((target - defaults) / scales, -100, 100).astype(np.float32)\n"
        "                env.step({'actions': torch.as_tensor(raw_exec, dtype=torch.float32)})\n",
        "probe_pre_step",
    )

    rep(
        "                if not live.any():\n"
        "                    break\n",
        "                _pr_post_root = post['root']\n"
        "                _pr_post_bh = post['height']\n"
        "                _pr_post_bad = post['bad']\n"
        "                _pr_post_q = npcopy(sim.dof_pos)\n"
        "                _pr_post_dq = npcopy(sim.dof_vel)\n"
        "                _pr_a16 = []\n"
        "                for _e in range(n):\n"
        "                    _rr, _pp, _yy = _pr_rpy_fn(_pr_post_root[_e, 3:7])\n"
        "                    _yw_rel = _pr_wrap_fn(_yy - math.degrees(float(_d_yaw0[_e])))\n"
        "                    _pr_a16.append([\n"
        "                        round(float(_pr_post_root[_e, 0] - x0[_e]), 4),\n"
        "                        round(float(_pr_post_root[_e, 1] - y0[_e]), 4),\n"
        "                        round(float(_pr_post_root[_e, 2]), 4),\n"
        "                        round(float(_pr_post_bh[_e]), 4),\n"
        "                        round(float(_yw_rel), 2),\n"
        "                        int(bool(live[_e])),\n"
        "                    ])\n"
        "                _pr_all16_ticks.append({\n"
        "                    't': int(step),\n"
        "                    'root_sha': _PR_ARR_SHA(root),\n"
        "                    'q_sha': _PR_ARR_SHA(q),\n"
        "                    'target_sha': _PR_ARR_SHA(target),\n"
        "                    'envs': _pr_a16,\n"
        "                })\n"
        "                for _fe in _PR_FOCUS_ENVS:\n"
        "                    if not _pr_pre_live[_fe]:\n"
        "                        continue\n"
        "                    _rr_pre, _pp_pre, _yy_pre = _pr_rpy_fn(root[_fe, 3:7])\n"
        "                    _yw_pre = _pr_wrap_fn(_yy_pre - math.degrees(float(_d_yaw0[_fe])))\n"
        "                    _tilt_pre = math.degrees(math.acos(max(-1.0, min(1.0, -float(gravity[_fe, 2])))))\n"
        "                    _vel_b_pre = rotate(R[_fe: _fe + 1].swapaxes(-1, -2), root[_fe: _fe + 1, 7:10])[0]\n"
        "                    _d_last_sha = _PR_ARR_SHA(bank.data[_fe]['depth'][-1]) if bank.data[_fe]['depth'] else None\n"
        "                    _d_last_val = round(float(np.mean(bank.data[_fe]['depth_valid'][-1])), 4) if bank.data[_fe]['depth_valid'] else None\n"
        "                    _rg = _pr_geom_fn[_fe](float(root[_fe, 0]), float(root[_fe, 1]), float(root[_fe, 2]))\n"
        "                    _feet_rec = {}\n"
        "                    for _si, _sname in ((0, 'L'), (1, 'R')):\n"
        "                        _side = 'left' if _si == 0 else 'right'\n"
        "                        _lname = _side + '_ankle_roll_link'\n"
        "                        _lpos = kin[0][_lname][_fe]\n"
        "                        _lrot = kin[1][_lname][_fe]\n"
        "                        _ws = root[_fe, :3] + R[_fe] @ footpos[_fe, _si]\n"
        "                        _wh = root[_fe, :3] + R[_fe] @ (_lpos + _lrot @ fk.heel_toe[_side][0])\n"
        "                        _wt = root[_fe, :3] + R[_fe] @ (_lpos + _lrot @ fk.heel_toe[_side][1])\n"
        "                        _vw_s = (R[_fe] @ (footvel[_fe, _si] + np.cross(angular[_fe], footpos[_fe, _si])))[:2] + root[_fe, 7:9]\n"
        "                        _ncf = [round(float(_v), 2) for _v in _pr_pre_ncf[_fe, _pr_foot_bidx[_si]]] if _pr_pre_ncf is not None else None\n"
        "                        _feet_rec[_sname] = {\n"
        "                            'rel_pos': _pr_r4(footpos[_fe, _si]),\n"
        "                            'rel_vel': _pr_r3(footvel[_fe, _si]),\n"
        "                            'w_sole': _pr_r4(_ws),\n"
        "                            'w_heel': _pr_r4(_wh),\n"
        "                            'w_toe': _pr_r4(_wt),\n"
        "                            'w_sole_vxy': _pr_r3(_vw_s),\n"
        "                            'w_sole_speed_xy': round(float(np.linalg.norm(_vw_s)), 4),\n"
        "                            'f_heel_N': round(float(_d_force4[_fe, _si * 2]), 2),\n"
        "                            'f_toe_N': round(float(_d_force4[_fe, _si * 2 + 1]), 2),\n"
        "                            'ncf_xyz_N': _ncf,\n"
        "                            'g_sole': _pr_geom_fn[_fe](float(_ws[0]), float(_ws[1]), float(_ws[2])),\n"
        "                            'g_heel': _pr_geom_fn[_fe](float(_wh[0]), float(_wh[1]), float(_wh[2])),\n"
        "                            'g_toe': _pr_geom_fn[_fe](float(_wt[0]), float(_wt[1]), float(_wt[2])),\n"
        "                        }\n"
        "                    _inset_d = np.abs(target[_fe, :12] - _before_inset[_fe, :12])\n"
        "                    _pr_focus_ticks[str(_fe)].append({\n"
        "                        't': int(step),\n"
        "                        'root_pre': {\n"
        "                            'pos_w': _pr_r4(root[_fe, :3]),\n"
        "                            'dx': round(float(root[_fe, 0] - x0[_fe]), 4),\n"
        "                            'dy': round(float(root[_fe, 1] - y0[_fe]), 4),\n"
        "                            'base_h': round(float(_pr_pre_base_h[_fe]), 4),\n"
        "                            'ray_hit_z': round(float(root[_fe, 2] - _pr_pre_base_h[_fe]), 4),\n"
        "                            'roll_deg': round(_rr_pre, 2),\n"
        "                            'pitch_deg': round(_pp_pre, 2),\n"
        "                            'yaw_deg': round(_yw_pre, 2),\n"
        "                            'tilt_deg': round(_tilt_pre, 2),\n"
        "                            'vel_b': _pr_r3(_vel_b_pre),\n"
        "                            'vel_w': _pr_r3(root[_fe, 7:10]),\n"
        "                            'ang_b': _pr_r3(angular[_fe]),\n"
        "                            'cmd': _pr_r3(cmd_in[_fe]),\n"
        "                            'alpha': round(float(alpha), 4),\n"
        "                            'student_ready': bool(student.ready),\n"
        "                            'vel_valid': bool(velocity_valid[_fe]),\n"
        "                            'depth_sha12': _d_last_sha[:12] if _d_last_sha else None,\n"
        "                            'depth_valid_ratio': _d_last_val,\n"
        "                            'depth_n_frames': int(len(bank.data[_fe]['depth'])),\n"
        "                            'g_root': _rg,\n"
        "                        },\n"
        "                        'feet': _feet_rec,\n"
        "                        'joints': {\n"
        "                            'pre_target': _pr_r4(_pre_target[_fe, _pr_jidx]),\n"
        "                            'target': _pr_r4(target[_fe, _pr_jidx]),\n"
        "                            'last_rate': _pr_r4(_pr_sub['last_rate'][_fe, _pr_jidx]) if _pr_sub['last_rate'] is not None else None,\n"
        "                            'last_sent': _pr_r4(_pr_sub['last_sent'][_fe, _pr_jidx]) if _pr_sub['last_sent'] is not None else None,\n"
        "                            'q_pre': _pr_r4(q[_fe, _pr_jidx]),\n"
        "                            'dq_pre': _pr_r3(dq[_fe, _pr_jidx]),\n"
        "                            'q_post': _pr_r4(_pr_post_q[_fe, _pr_jidx]),\n"
        "                            'dq_post': _pr_r3(_pr_post_dq[_fe, _pr_jidx]),\n"
        "                            'leg_inset_hit': bool(_inset_d.max() > 1e-5),\n"
        "                            'leg_inset_max_diff': round(float(_inset_d.max()), 5),\n"
        "                            'slew_hits_10': int(_pr_sub['slew_hits'][_fe]),\n"
        "                            'slew_max_all': round(float(_pr_sub['slew_max_all'][_fe]), 5),\n"
        "                            'slew_max_ka': round(float(_pr_sub['slew_max_ka'][_fe]), 5),\n"
        "                            'pd_hits_10': int(_pr_sub['pd_hits'][_fe]),\n"
        "                            'pd_max_all': round(float(_pr_sub['pd_max_all'][_fe]), 5),\n"
        "                            'pd_max_ka': round(float(_pr_sub['pd_max_ka'][_fe]), 5),\n"
        "                            'tau_max_ka': round(float(_pr_sub['tau_max_ka'][_fe]), 2),\n"
        "                        },\n"
        "                        'post': {\n"
        "                            'root_z': round(float(_pr_post_root[_fe, 2]), 4),\n"
        "                            'base_h': round(float(_pr_post_bh[_fe]), 4),\n"
        "                            'ray_hit_z': round(float(_pr_post_root[_fe, 2] - _pr_post_bh[_fe]), 4),\n"
        "                            'bad': bool(_pr_post_bad[_fe]),\n"
        "                            'term_reasons': list(_d_term_reasons[_fe]) if _pr_post_bad[_fe] else [],\n"
        "                            'excess_deg': round(math.degrees(float(maximum[_fe])), 2),\n"
        "                            'g_root_post': _pr_geom_fn[_fe](float(_pr_post_root[_fe, 0]), float(_pr_post_root[_fe, 1]), float(_pr_post_root[_fe, 2])),\n"
        "                        },\n"
        "                    })\n"
        "                if step >= _PR_CAP_TICKS - 1:\n"
        "                    break\n"
        "                if not live.any():\n"
        "                    break\n",
        "probe_post_step",
    )

    # 4. Write compact probe JSON right before return out
    rep(
        "        return out\n",
        "        _pr_outcomes = [\n"
        "            {\n"
        "                'env': int(_e), 'level': int(levels[_e]), 'col': int(cols[_e]),\n"
        "                'live_at_cap': bool(live[_e]), 'counts': int(counts[_e]),\n"
        "                'term_step': int(_d_term_step[_e]), 'term_reasons': list(_d_term_reasons[_e]),\n"
        "                'min_h': round(float(min_height[_e]), 4), 'end_h': round(float(_d_end_h[_e]), 4),\n"
        "                'dx_m': round(float(distance[_e]), 3), 'dy_m': round(float(_d_end_dy[_e]), 3),\n"
        "                'yaw_end_deg': round(float(_d_yaw_end[_e]), 2),\n"
        "            }\n"
        "            for _e in range(n)\n"
        "        ]\n"
        "        _pr_payload = {\n"
        "            'init': _pr_init_snapshot,\n"
        "            'outcomes_through_360': _pr_outcomes,\n"
        "            'focus_ticks': _pr_focus_ticks,\n"
        "            'all16_ticks': _pr_all16_ticks,\n"
        "            'steps_actually_recorded': int(len(_pr_all16_ticks)),\n"
        "        }\n"
        "        _PR_OUT_JSON.write_text(json.dumps(_pr_payload) + '\\n')\n"
        "        print(f'ROOT_PROBE_WORKER_OK run={_PR_RUN_NAME} steps={len(_pr_all16_ticks)} out={_PR_OUT_JSON}', flush=True)\n"
        "        return out\n",
        "probe_write_json",
    )

    # Exact formal nominal d4 20ms argv — intentionally NO --seconds!
    sys.argv = [
        str(diag.base_ev.ORIG_EVAL),
        "--worker",
        "--checkpoint", str(args.checkpoint),
        "--output", str(worker_out),
        "--terrain", "stepping_stones_columns",
        "--num-envs", "16",
        "--seed", str(SEED),
        "--delay-substeps", "4",
        "--static", "1.0",
        "--dynamic", "0.85",
        "--foot-mu-left", "1.0",
        "--foot-mu-right", "1.0",
        "--cfg-mode", "off",
        "--cfg-scale", "1.0",
        "--noisy-depth",
        "--levels", "1,2,3,4,5,6",
    ]
    ns = {
        "__name__": "__main__",
        "__file__": str(diag.base_ev.ORIG_EVAL),
        "_r6e_flat_breakdown": diag.compute_flat_segment_breakdown,
        "_r6e_install_tm_recorder": diag.install_single_pass_termination_recorder,
        "_PR_RUN_NAME": args.run_name,
        "_PR_CAP_TICKS": CAP_TICKS,
        "_PR_FOCUS_ENVS": FOCUS_ENVS,
        "_PR_JOINT_NAMES": JOINT_NAMES,
        "_PR_ARR_SHA": _arr_sha,
        "_PR_BUILD_CORRIDOR": _build_corridor_geometry,
        "_PR_HELPERS": _install_probe_helpers,
        "_PR_OUT_JSON": probe_json_path,
    }
    exec(compile(src, f"{diag.base_ev.ORIG_EVAL} [r6e_root_probe]", "exec"), ns)


def _first_diff_all16(a: dict, b: dict) -> dict:
    out = {"first_root_sha_diff": None, "first_q_sha_diff": None, "first_target_sha_diff": None, "max_abs_dx_diff_360": 0.0, "max_abs_bh_diff_360": 0.0, "max_abs_yaw_diff_360": 0.0}
    ta = a["all16_ticks"]
    tb = b["all16_ticks"]
    mlen = min(len(ta), len(tb))
    for i in range(mlen):
        if out["first_root_sha_diff"] is None and ta[i]["root_sha"] != tb[i]["root_sha"]:
            out["first_root_sha_diff"] = int(ta[i]["t"])
        if out["first_q_sha_diff"] is None and ta[i]["q_sha"] != tb[i]["q_sha"]:
            out["first_q_sha_diff"] = int(ta[i]["t"])
        if out["first_target_sha_diff"] is None and ta[i]["target_sha"] != tb[i]["target_sha"]:
            out["first_target_sha_diff"] = int(ta[i]["t"])
        for e in range(16):
            ea, eb = ta[i]["envs"][e], tb[i]["envs"][e]
            if ea[5] and eb[5]:
                out["max_abs_dx_diff_360"] = max(out["max_abs_dx_diff_360"], abs(ea[0] - eb[0]))
                out["max_abs_bh_diff_360"] = max(out["max_abs_bh_diff_360"], abs(ea[3] - eb[3]))
                d_yw = abs((ea[4] - eb[4] + 180.0) % 360.0 - 180.0)
                out["max_abs_yaw_diff_360"] = max(out["max_abs_yaw_diff_360"], d_yw)
    out["max_abs_dx_diff_360"] = round(out["max_abs_dx_diff_360"], 4)
    out["max_abs_bh_diff_360"] = round(out["max_abs_bh_diff_360"], 4)
    out["max_abs_yaw_diff_360"] = round(out["max_abs_yaw_diff_360"], 2)
    return out


def _env_diff_summary(a: dict, b: dict, eid: int) -> dict:
    ta = {r["t"]: r for r in a["focus_ticks"][str(eid)]}
    tb = {r["t"]: r for r in b["focus_ticks"][str(eid)]}
    common = sorted(set(ta) & set(tb))
    first_depth = first_pos = first_bh = first_yaw = first_tilt = first_foot = None
    first_big = None
    for t in common:
        ra, rb = ta[t], tb[t]
        if first_depth is None and ra["root_pre"]["depth_sha12"] != rb["root_pre"]["depth_sha12"]:
            first_depth = t
        dp = math.sqrt(sum((ra["root_pre"]["pos_w"][k] - rb["root_pre"]["pos_w"][k]) ** 2 for k in range(3)))
        dbh = abs(ra["root_pre"]["base_h"] - rb["root_pre"]["base_h"])
        dyaw = abs((ra["root_pre"]["yaw_deg"] - rb["root_pre"]["yaw_deg"] + 180.0) % 360.0 - 180.0)
        dtilt = abs(ra["root_pre"]["tilt_deg"] - rb["root_pre"]["tilt_deg"])
        dl = math.sqrt(sum((ra["feet"]["L"]["w_sole"][k] - rb["feet"]["L"]["w_sole"][k]) ** 2 for k in range(2)))
        dr = math.sqrt(sum((ra["feet"]["R"]["w_sole"][k] - rb["feet"]["R"]["w_sole"][k]) ** 2 for k in range(2)))
        if first_pos is None and dp > 1e-3:
            first_pos = (t, round(dp, 4))
        if first_bh is None and dbh > 5e-3:
            first_bh = (t, round(dbh, 4))
        if first_yaw is None and dyaw > 1.0:
            first_yaw = (t, round(dyaw, 2))
        if first_tilt is None and dtilt > 1.0:
            first_tilt = (t, round(dtilt, 2))
        if first_foot is None and max(dl, dr) > 0.02:
            first_foot = (t, round(max(dl, dr), 4))
        if first_big is None and (dp > 0.05 or dyaw > 5.0 or dbh > 0.04 or dtilt > 5.0 or max(dl, dr) > 0.08):
            first_big = {
                "t": t, "dp_m": round(dp, 4), "dyaw_deg": round(dyaw, 2),
                "dbh_m": round(dbh, 4), "dtilt_deg": round(dtilt, 2), "dfoot_xy_m": round(max(dl, dr), 4),
            }
    return {
        "common_ticks": len(common),
        "first_depth_sha_diff": first_depth,
        "first_pos_gt1mm": first_pos,
        "first_bh_gt5mm": first_bh,
        "first_yaw_gt1deg": first_yaw,
        "first_tilt_gt1deg": first_tilt,
        "first_foot_gt2cm": first_foot,
        "first_big_divergence": first_big,
    }


def _env_critical_events(run: dict, eid: int) -> dict:
    ticks = run["focus_ticks"][str(eid)]
    term = next((r for r in ticks if r["post"]["bad"]), None)
    # First tick where loaded foot (f_heel+f_toe > 10N) goes off stone or near edge (<0.03m)
    first_loaded_off = {"L": None, "R": None}
    first_loaded_fast_on_stone = {"L": None, "R": None}
    first_foot_below_stone = {"L": None, "R": None}
    first_tilt_gt15 = None
    first_tilt_gt25 = None
    first_bh_lt060 = None
    first_bh_lt050 = None
    first_yaw_gt10 = None
    first_yaw_gt15 = None
    first_leg_inset = None
    first_pd_hit = None
    for r in ticks:
        t = r["t"]
        rp = r["root_pre"]
        if first_yaw_gt10 is None and abs(rp["yaw_deg"]) > 10.0:
            first_yaw_gt10 = (t, rp["yaw_deg"])
        if first_yaw_gt15 is None and abs(rp["yaw_deg"]) > 15.0:
            first_yaw_gt15 = (t, rp["yaw_deg"])
        if first_tilt_gt15 is None and rp["tilt_deg"] > 15.0:
            first_tilt_gt15 = (t, rp["tilt_deg"])
        if first_tilt_gt25 is None and rp["tilt_deg"] > 25.0:
            first_tilt_gt25 = (t, rp["tilt_deg"])
        if first_bh_lt060 is None and rp["base_h"] < 0.60:
            first_bh_lt060 = (t, rp["base_h"])
        if first_bh_lt050 is None and rp["base_h"] < 0.50:
            first_bh_lt050 = (t, rp["base_h"])
        if first_leg_inset is None and r["joints"]["leg_inset_hit"]:
            first_leg_inset = (t, r["joints"]["leg_inset_max_diff"])
        if first_pd_hit is None and r["joints"]["pd_hits_10"] > 0:
            first_pd_hit = (t, r["joints"]["pd_hits_10"], r["joints"]["pd_max_ka"])
        for sname in ("L", "R"):
            ft = r["feet"][sname]
            fload = ft["f_heel_N"] + ft["f_toe_N"]
            gs, gh, gt = ft["g_sole"], ft["g_heel"], ft["g_toe"]
            if first_loaded_off[sname] is None and fload > 10.0 and (not gs["on_stone"]):
                first_loaded_off[sname] = (t, round(fload, 1), gs["edge_dist_m"], gs["z_above_nearest_stone"])
            if first_loaded_fast_on_stone[sname] is None and fload > 30.0 and gs["on_stone"] and ft["w_sole_speed_xy"] > 0.25:
                first_loaded_fast_on_stone[sname] = (t, round(fload, 1), ft["w_sole_speed_xy"], gs["edge_dist_m"])
            if first_foot_below_stone[sname] is None and (gs["z_above_nearest_stone"] < -0.05 or gt["z_above_nearest_stone"] < -0.05 or gh["z_above_nearest_stone"] < -0.05):
                first_foot_below_stone[sname] = (t, gs["z_above_nearest_stone"], gh["z_above_nearest_stone"], gt["z_above_nearest_stone"], round(fload, 1))
    return {
        "term_event": None if term is None else {
            "t": term["t"],
            "term_reasons": term["post"]["term_reasons"],
            "post_root_z": term["post"]["root_z"],
            "post_base_h": term["post"]["base_h"],
            "post_ray_hit_z": term["post"]["ray_hit_z"],
            "post_g_root": term["post"]["g_root_post"],
            "pre_tilt_deg": term["root_pre"]["tilt_deg"],
            "pre_yaw_deg": term["root_pre"]["yaw_deg"],
        },
        "first_yaw_gt10": first_yaw_gt10,
        "first_yaw_gt15": first_yaw_gt15,
        "first_tilt_gt15": first_tilt_gt15,
        "first_tilt_gt25": first_tilt_gt25,
        "first_bh_lt060": first_bh_lt060,
        "first_bh_lt050": first_bh_lt050,
        "first_loaded_off_stone": first_loaded_off,
        "first_loaded_fast_on_stone": first_loaded_fast_on_stone,
        "first_foot_below_nearest_stone_5cm": first_foot_below_stone,
        "first_leg_inset": first_leg_inset,
        "first_pd_hit": first_pd_hit,
    }


def _fmt_timeline_rows(run: dict, eid: int, t_end: int) -> list[str]:
    ticks = {r["t"]: r for r in run["focus_ticks"][str(eid)]}
    sel = set(range(max(0, t_end - 80), t_end + 1, 5))
    sel |= set(range(max(0, t_end - 22), t_end + 1))
    sel = [t for t in sorted(sel) if t in ticks]
    lines = [
        "| t | dx | dy | root_z | base_h | hit_z | yaw | roll/pitch/tilt | L_on/ed/dz/F/v | R_on/ed/dz/F/v | slead | slew/pd/ins | bad |",
        "| ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- | --- | --- | ---: | --- | --- |",
    ]
    for t in sel:
        r = ticks[t]
        rp = r["root_pre"]
        fl = r["feet"]["L"]
        fr = r["feet"]["R"]
        jt = r["joints"]
        po = r["post"]
        f_l = fl["f_heel_N"] + fl["f_toe_N"]
        f_r = fr["f_heel_N"] + fr["f_toe_N"]
        gl = fl["g_sole"]
        gr = fr["g_sole"]
        slead = fr["rel_pos"][0] - fl["rel_pos"][0]
        lines.append(
            f"| {t} | {rp['dx']:.2f} | {rp['dy']:.2f} | {po['root_z']:.3f} | {po['base_h']:.3f} | {po['ray_hit_z']:.3f} | "
            f"{rp['yaw_deg']:+.1f} | {rp['roll_deg']:+.1f}/{rp['pitch_deg']:+.1f}/{rp['tilt_deg']:.1f} | "
            f"{int(gl['on_stone'])}/{gl['edge_dist_m']:+.2f}/{gl['z_above_nearest_stone']:+.2f}/{f_l:.0f}/{fl['w_sole_speed_xy']:.2f} | "
            f"{int(gr['on_stone'])}/{gr['edge_dist_m']:+.2f}/{gr['z_above_nearest_stone']:+.2f}/{f_r:.0f}/{fr['w_sole_speed_xy']:.2f} | "
            f"{slead:+.2f} | {jt['slew_hits_10']}/{jt['pd_hits_10']}/{int(jt['leg_inset_hit'])} | "
            f"{','.join(po['term_reasons']) if po['bad'] else ''} |"
        )
    return lines


def analyze_root_probe() -> None:
    s400_1 = json.loads((OUT_DIR / "s400_rep1_probe.json").read_text())
    s600_1 = json.loads((OUT_DIR / "s600_rep1_probe.json").read_text())
    s400_2 = json.loads((OUT_DIR / "s400_rep2_probe.json").read_text())
    runs = {"s400_rep1": s400_1, "s600_rep1": s600_1, "s400_rep2": s400_2}

    # 1. Pre-start parity across all 3 runs
    hash_keys = ["initial_root_states", "initial_dof_pos", "initial_dof_vel", "env_origins", "full_schedule", "height_field_raw"]
    parity = {k: len({r["init"]["hashes"][k] for r in runs.values()}) == 1 for k in hash_keys}
    parity["t0_depth_exact_match_s400_vs_s600"] = (s400_1["init"]["hashes"]["t0_depth_sha_by_env"] == s600_1["init"]["hashes"]["t0_depth_sha_by_env"])
    parity["t0_depth_exact_match_s400_rep1_vs_rep2"] = (s400_1["init"]["hashes"]["t0_depth_sha_by_env"] == s400_2["init"]["hashes"]["t0_depth_sha_by_env"])
    parity["levels_match"] = len({tuple(r["init"]["levels"]) for r in runs.values()}) == 1
    parity["steps_total_schedule_all_750"] = all(r["init"]["steps_total_schedule"] == 750 for r in runs.values())

    # 2. All-16 outcomes comparison
    outcomes_cmp = {}
    for e in range(16):
        o = {nm: r["outcomes_through_360"][e] for nm, r in runs.items()}
        if e in FOCUS_ENVS or any(not x["live_at_cap"] for x in o.values()):
            outcomes_cmp[str(e)] = o

    # 3. Same-arm vs cross-arm diffs
    all16_diffs = {
        "s400_rep1_vs_s400_rep2": _first_diff_all16(s400_1, s400_2),
        "s400_rep1_vs_s600_rep1": _first_diff_all16(s400_1, s600_1),
        "s400_rep2_vs_s600_rep1": _first_diff_all16(s400_2, s600_1),
    }
    focus_diffs = {}
    critical_events = {}
    for e in FOCUS_ENVS:
        focus_diffs[str(e)] = {
            "s400_rep1_vs_s400_rep2": _env_diff_summary(s400_1, s400_2, e),
            "s400_rep1_vs_s600_rep1": _env_diff_summary(s400_1, s600_1, e),
            "s400_rep2_vs_s600_rep1": _env_diff_summary(s400_2, s600_1, e),
        }
        critical_events[str(e)] = {nm: _env_critical_events(r, e) for nm, r in runs.items()}

    # 4. Exact reproduction check vs formal eval_deploy_s600_vs_s400
    repro = {
        "s600_env4_expected_t275_low_height": {
            "actual_term_step": s600_1["outcomes_through_360"][4]["term_step"],
            "actual_reasons": s600_1["outcomes_through_360"][4]["term_reasons"],
            "exact_tick_match": (s600_1["outcomes_through_360"][4]["term_step"] == 275 and "low_height" in s600_1["outcomes_through_360"][4]["term_reasons"]),
        },
        "s600_env10_expected_t343_low_height": {
            "actual_term_step": s600_1["outcomes_through_360"][10]["term_step"],
            "actual_reasons": s600_1["outcomes_through_360"][10]["term_reasons"],
            "exact_tick_match": (s600_1["outcomes_through_360"][10]["term_step"] == 343 and "low_height" in s600_1["outcomes_through_360"][10]["term_reasons"]),
        },
        "s400_rep1_env15_expected_t350_low_height": {
            "actual_term_step": s400_1["outcomes_through_360"][15]["term_step"],
            "actual_reasons": s400_1["outcomes_through_360"][15]["term_reasons"],
            "exact_tick_match": (s400_1["outcomes_through_360"][15]["term_step"] == 350 and "low_height" in s400_1["outcomes_through_360"][15]["term_reasons"]),
        },
        "s400_rep2_env15_expected_t350_low_height": {
            "actual_term_step": s400_2["outcomes_through_360"][15]["term_step"],
            "actual_reasons": s400_2["outcomes_through_360"][15]["term_reasons"],
            "exact_tick_match": (s400_2["outcomes_through_360"][15]["term_step"] == 350 and "low_height" in s400_2["outcomes_through_360"][15]["term_reasons"]),
        },
    }

    analysis = {
        "status": "ROOT_PROBE_ANALYSIS_OK",
        "parity": parity,
        "init_hashes": {nm: {k: r["init"]["hashes"][k] for k in hash_keys} for nm, r in runs.items()},
        "ckpt_sha256": {nm: r["init"]["actual_ckpt_sha256"] for nm, r in runs.items()},
        "termination_terms": s600_1["init"]["termination_terms"],
        "body_height_mode": s600_1["init"]["body_height_mode"],
        "reproduction_check": repro,
        "outcomes_focus_and_terminated": outcomes_cmp,
        "all16_diffs": all16_diffs,
        "focus_diffs": focus_diffs,
        "critical_events": critical_events,
    }
    (OUT_DIR / "root_probe_analysis.json").write_text(json.dumps(analysis, indent=2) + "\n")

    md = [
        "# Stepping Stones Columns Root-Cause Probe Report (`nom_d4_20ms`, `seed=61224107`, ticks `0..359`)",
        "",
        "- Schedule default preserved: **15.0 s / 750 ticks** (no `--seconds` passed); loop stopped cleanly after tick **359**.",
        "- Runs: `s400_rep1`, `s600_rep1`, `s400_rep2` (serial, idle GPU 2, `r6e_fix_gpu.lock`, zero `trace.npz`, zero edits to formal scripts).",
        "",
        "## 1. Pre-Start Parity & Exact `low_height` Criterion",
        "",
        f"- Parity flags: `{parity}`",
        f"- `body_height_mode`: `{s600_1['init']['body_height_mode']}`",
        f"- Termination terms: `{s600_1['init']['termination_terms']}`",
        f"- `s400` SHA: `{s400_1['init']['actual_ckpt_sha256']}`",
        f"- `s600` SHA: `{s600_1['init']['actual_ckpt_sha256']}`",
        "",
        "## 2. Reproduction Check vs Formal Eval",
        "",
        "| Run | Env (Lvl) | Expected | Actual `term_step` | Actual `reasons` | Exact Match |",
        "| --- | --- | --- | ---: | --- | --- |",
        f"| `s600_rep1` | env 4 (L6) | `t=275 low_height` | {repro['s600_env4_expected_t275_low_height']['actual_term_step']} | `{repro['s600_env4_expected_t275_low_height']['actual_reasons']}` | {repro['s600_env4_expected_t275_low_height']['exact_tick_match']} |",
        f"| `s600_rep1` | env 10 (L6) | `t=343 low_height` | {repro['s600_env10_expected_t343_low_height']['actual_term_step']} | `{repro['s600_env10_expected_t343_low_height']['actual_reasons']}` | {repro['s600_env10_expected_t343_low_height']['exact_tick_match']} |",
        f"| `s400_rep1` | env 15 (L5) | `t=350 low_height` | {repro['s400_rep1_env15_expected_t350_low_height']['actual_term_step']} | `{repro['s400_rep1_env15_expected_t350_low_height']['actual_reasons']}` | {repro['s400_rep1_env15_expected_t350_low_height']['exact_tick_match']} |",
        f"| `s400_rep2` | env 15 (L5) | `t=350 low_height` | {repro['s400_rep2_env15_expected_t350_low_height']['actual_term_step']} | `{repro['s400_rep2_env15_expected_t350_low_height']['actual_reasons']}` | {repro['s400_rep2_env15_expected_t350_low_height']['exact_tick_match']} |",
        "",
        "### All Focus & Terminated Envs Through Tick 359",
        "",
        "```json",
        json.dumps(outcomes_cmp, indent=2),
        "```",
        "",
        "## 3. Same-Arm Repeatability (`s400_rep1` vs `s400_rep2`) vs Cross-Arm Divergence",
        "",
        "```json",
        json.dumps({"all16_diffs": all16_diffs, "focus_diffs": focus_diffs}, indent=2),
        "```",
        "",
        "## 4. Critical Events per Focus Env (`env 4`, `env 10`, `env 15`)",
        "",
        "```json",
        json.dumps(critical_events, indent=2),
        "```",
        "",
    ]

    for e in FOCUS_ENVS:
        gm = s600_1["init"]["corridor_geometry"][str(e)]
        md += [
            f"## 5.{e} Env {e} (L{s600_1['init']['levels'][e]}) Corridor Geometry & Timelines",
            "",
            f"- `pit_z={gm['pit_z']}`, `stone_z_range={gm['stone_z_range']}`, `clean_pit_stone_gap={gm['clean_pit_stone_gap']}`, `hs={gm['horizontal_scale']}`, `vs={gm['vertical_scale']}`",
            f"- Stone boxes (rel spawn, first 12): `{gm['stone_boxes_rel_spawn'][:12]}`",
            "",
        ]
        for nm, run in (("s600_rep1", s600_1), ("s400_rep1", s400_1)):
            ts = run["outcomes_through_360"][e]["term_step"]
            t_end = ts if ts >= 0 else 359
            md.append(f"### `{nm}` — env {e} (`t_end={t_end}`)")
            md.extend(_fmt_timeline_rows(run, e, t_end))
            md.append("")

    (OUT_DIR / "ROOT_CAUSE_REPORT.md").write_text("\n".join(md) + "\n")
    print("ROOT_PROBE_ANALYSIS_OK", str(OUT_DIR / "ROOT_CAUSE_REPORT.md"), flush=True)


def _wait_idle_gpu2() -> None:
    out = subprocess.check_output(
        ["nvidia-smi", "--id=2", "--query-gpu=memory.used,utilization.gpu", "--format=csv,noheader,nounits"],
        text=True,
    ).strip()
    mem_s, util_s = [x.strip() for x in out.split(",")]
    mem, util = int(mem_s), int(util_s)
    if mem > 500 or util > 10:
        raise RuntimeError(f"GPU 2 not idle: mem={mem} MiB util={util}%")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--probe-worker", action="store_true")
    ap.add_argument("--analyze-only", action="store_true")
    ap.add_argument("--run-name", type=str, default="")
    ap.add_argument("--checkpoint", type=Path, default=None)
    args = ap.parse_args()

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    if args.probe_worker:
        assert args.run_name and args.checkpoint is not None
        _run_probe_worker(args)
        return
    if args.analyze_only:
        analyze_root_probe()
        return

    LOCK_PATH.parent.mkdir(parents=True, exist_ok=True)
    lock_f = LOCK_PATH.open("a")
    try:
        fcntl.flock(lock_f.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError:
        print(f"LOCK_HELD: {LOCK_PATH}", file=sys.stderr, flush=True)
        sys.exit(11)

    script_abs = str(Path(__file__).resolve())
    plan = [
        ("s400_rep1", S400_CKPT),
        ("s600_rep1", S600_CKPT),
        ("s400_rep2", S400_CKPT),
    ]
    for rname, ckpt in plan:
        _wait_idle_gpu2()
        t0 = time.time()
        print(f"[{time.strftime('%Y-%m-%d %H:%M:%S UTC', time.gmtime())}] START {rname} ckpt={ckpt}", flush=True)
        env = os.environ.copy()
        env["CUDA_VISIBLE_DEVICES"] = "2"
        cmd = [
            "bash", RUN_SH, PYTHON, script_abs,
            "--probe-worker", "--run-name", rname, "--checkpoint", ckpt,
        ]
        log_path = OUT_DIR / f"{rname}.log"
        with log_path.open("w") as lf:
            rc = subprocess.call(cmd, env=env, stdout=lf, stderr=subprocess.STDOUT)
        dt_s = round(time.time() - t0, 1)
        print(f"[{time.strftime('%Y-%m-%d %H:%M:%S UTC', time.gmtime())}] DONE {rname} rc={rc} elapsed={dt_s}s", flush=True)
        if rc != 0:
            raise RuntimeError(f"Probe worker {rname} failed rc={rc}; see {log_path}")
        pj = OUT_DIR / f"{rname}_probe.json"
        assert pj.exists(), f"Missing {pj}"
        print(f"  probe_json_bytes={pj.stat().st_size}", flush=True)

    # Confirm zero trace.npz created under OUT_DIR
    traces = list(OUT_DIR.rglob("*trace*.npz"))
    assert not traces, f"Unexpected trace.npz: {traces}"
    analyze_root_probe()
    print("ALL_ROOT_PROBES_DONE=True", flush=True)


if __name__ == "__main__":
    main()
