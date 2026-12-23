#!/usr/bin/env python3
"""Standalone frozen diagnostic worker for fusion_diag (Parts I, II, III).

Reuses eval_r6e_diag.build_diag_patched_source() read-only in memory without modifying
any formal script, runtime, dataset, or prior artifact. Never passes --seconds or --levels
so eval_multiskill_dp.py keeps exact original 16-env order, tile assignment, default 14s
(700-tick) schedule, and RNG streams.
"""

from __future__ import annotations

import argparse
from collections import deque
import gzip
import hashlib
import json
import math
from pathlib import Path
import sys
import time
from typing import Any


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _arr_sha(arr) -> str:
    import numpy as np
    a = np.ascontiguousarray(arr)
    return hashlib.sha256(a.tobytes()).hexdigest()


def _build_terrain_corridor_geometry(
    terrain_name: str, hf, hs: float, vs: float, bs: float, x0: float, y0: float
):
    """Build exact heightfield-derived edge/margin query function for stairs, gap, or slopes."""
    import numpy as np
    from scipy.ndimage import distance_transform_edt

    x_lo = x0 - 1.5
    x_hi = x0 + 8.5
    y_lo = y0 - 3.0
    y_hi = y0 + 3.0
    ix0 = max(0, int(math.floor((x_lo + bs) / hs)))
    ix1 = min(hf.shape[0], int(math.ceil((x_hi + bs) / hs)) + 1)
    iy0 = max(0, int(math.floor((y_lo + bs) / hs)))
    iy1 = min(hf.shape[1], int(math.ceil((y_hi + bs) / hs)) + 1)
    z_corr = hf[ix0:ix1, iy0:iy1].astype(np.float64) * vs
    z_spawn_ix = int(np.clip(math.floor((x0 + bs) / hs) - ix0, 0, z_corr.shape[0] - 1))
    z_spawn_iy = int(np.clip(math.floor((y0 + bs) / hs) - iy0, 0, z_corr.shape[1] - 1))
    z_spawn = float(z_corr[z_spawn_ix, z_spawn_iy])

    def _cell_idx(wx: float, wy: float):
        ix = int(np.clip(math.floor((wx + bs) / hs), 0, hf.shape[0] - 1))
        iy = int(np.clip(math.floor((wy + bs) / hs), 0, hf.shape[1] - 1))
        ci = int(np.clip(ix - ix0, 0, z_corr.shape[0] - 1))
        cj = int(np.clip(iy - iy0, 0, z_corr.shape[1] - 1))
        z_g = float(hf[ix, iy]) * vs
        return ix, iy, ci, cj, z_g

    meta: dict[str, Any] = {
        "terrain": terrain_name,
        "horizontal_scale": hs,
        "vertical_scale": vs,
        "border_size": bs,
        "z_spawn": round(z_spawn, 4),
        "z_corr_min": round(float(z_corr.min()), 4),
        "z_corr_max": round(float(z_corr.max()), 4),
    }

    if terrain_name in ("stairs_up", "stairs_down"):
        edge_mask = np.zeros_like(z_corr, dtype=bool)
        if z_corr.shape[0] > 1:
            dx_jump = np.abs(np.diff(z_corr, axis=0)) >= 0.04
            edge_mask[:-1, :] |= dx_jump
            edge_mask[1:, :] |= dx_jump
        if z_corr.shape[1] > 1:
            dy_jump = np.abs(np.diff(z_corr, axis=1)) >= 0.04
            edge_mask[:, :-1] |= dy_jump
            edge_mask[:, 1:] |= dy_jump
        if np.any(edge_mask):
            dist_any = distance_transform_edt(~edge_mask, sampling=(hs, hs))
        else:
            dist_any = np.full(z_corr.shape, 9.99, dtype=np.float64)

        # Centerline step edges along y = y0
        cy = z_spawn_iy
        edges_x = []
        for ci in range(z_corr.shape[0] - 1):
            dz = float(z_corr[ci + 1, cy] - z_corr[ci, cy])
            if abs(dz) >= 0.04:
                wx_edge = (ix0 + ci + 1) * hs - bs
                edges_x.append({
                    "dx_m": round(wx_edge - x0, 4),
                    "z_before": round(float(z_corr[ci, cy]), 4),
                    "z_after": round(float(z_corr[ci + 1, cy]), 4),
                    "dz": round(dz, 4),
                })
        meta["centerline_riser_edges"] = edges_x

        def query(wx: float, wy: float, wz: float) -> dict[str, Any]:
            _, _, ci, cj, z_g = _cell_idx(wx, wy, )
            # Scan along same row cj for nearest X riser ahead / behind
            row = z_corr[:, cj]
            d_ahead = 9.99
            dz_ahead = 0.0
            for k in range(ci, len(row) - 1):
                dz = float(row[k + 1] - row[k])
                if abs(dz) >= 0.04:
                    wx_e = (ix0 + k + 1) * hs - bs
                    d_ahead = wx_e - wx
                    dz_ahead = dz
                    break
            d_behind = 9.99
            dz_behind = 0.0
            for k in range(ci - 1, -1, -1):
                dz = float(row[k + 1] - row[k])
                if abs(dz) >= 0.04:
                    wx_e = (ix0 + k + 1) * hs - bs
                    d_behind = wx - wx_e
                    dz_behind = -dz  # step change going backwards
                    break
            return {
                "z_ground": round(z_g, 4),
                "z_above_ground": round(wz - z_g, 4),
                "z_rel_spawn": round(z_g - z_spawn, 4),
                "dist_to_any_edge_m": round(float(dist_any[ci, cj]), 4),
                "dist_to_x_riser_ahead_m": round(float(d_ahead), 4),
                "step_dz_ahead_m": round(float(dz_ahead), 4),
                "dist_to_x_riser_behind_m": round(float(d_behind), 4),
                "step_dz_behind_m": round(float(dz_behind), 4),
            }

        return query, meta

    if terrain_name == "gap":
        non_pit = z_corr[z_corr > -0.1]
        surface_z = float(np.median(non_pit)) if len(non_pit) else z_spawn
        pit_mask = z_corr < (surface_z - 0.15)
        solid_mask = ~pit_mask
        dist_in = distance_transform_edt(solid_mask, sampling=(hs, hs))
        dist_out = distance_transform_edt(pit_mask, sampling=(hs, hs))
        signed_dist = np.where(solid_mask, dist_in - 0.5 * hs, -(dist_out - 0.5 * hs))

        cy = z_spawn_iy
        pits = []
        in_pit = False
        start_dx = 0.0
        for ci in range(z_corr.shape[0]):
            is_p = bool(pit_mask[ci, cy])
            wx_c = (ix0 + ci) * hs - bs
            if is_p and not in_pit:
                in_pit = True
                start_dx = wx_c - x0
            elif not is_p and in_pit:
                in_pit = False
                pits.append([round(start_dx, 4), round(wx_c - x0, 4)])
        if in_pit:
            pits.append([round(start_dx, 4), round((ix0 + z_corr.shape[0]) * hs - bs - x0, 4)])
        meta["surface_z"] = round(surface_z, 4)
        meta["pit_z"] = round(float(z_corr[pit_mask].min()), 4) if np.any(pit_mask) else round(surface_z, 4)
        meta["centerline_pit_intervals_dx"] = pits

        def query(wx: float, wy: float, wz: float) -> dict[str, Any]:
            _, _, ci, cj, z_g = _cell_idx(wx, wy)
            return {
                "on_solid": bool(solid_mask[ci, cj]),
                "edge_dist_m": round(float(signed_dist[ci, cj]), 4),
                "z_ground": round(z_g, 4),
                "z_above_ground": round(wz - z_g, 4),
                "z_above_solid_surface": round(wz - surface_z, 4),
            }

        return query, meta

    if terrain_name == "slopes":
        gx, gy = np.gradient(z_corr, hs, hs)
        slope_x_deg = np.degrees(np.arctan(gx))
        slope_y_deg = np.degrees(np.arctan(gy))
        gxx = np.gradient(gx, hs, axis=0) if z_corr.shape[0] > 2 else np.zeros_like(gx)
        gyy = np.gradient(gy, hs, axis=1) if z_corr.shape[1] > 2 else np.zeros_like(gy)
        curv = np.hypot(gxx, gyy)
        trans_mask = curv > 1.2
        if np.any(trans_mask):
            dist_trans = distance_transform_edt(~trans_mask, sampling=(hs, hs))
        else:
            dist_trans = np.full(z_corr.shape, 9.99, dtype=np.float64)
        meta["slope_x_deg_range"] = [round(float(slope_x_deg.min()), 2), round(float(slope_x_deg.max()), 2)]
        meta["slope_y_deg_range"] = [round(float(slope_y_deg.min()), 2), round(float(slope_y_deg.max()), 2)]
        meta["transition_cell_count"] = int(trans_mask.sum())

        def query(wx: float, wy: float, wz: float) -> dict[str, Any]:
            _, _, ci, cj, z_g = _cell_idx(wx, wy)
            return {
                "z_ground": round(z_g, 4),
                "z_above_ground": round(wz - z_g, 4),
                "z_rel_spawn": round(z_g - z_spawn, 4),
                "slope_x_deg": round(float(slope_x_deg[ci, cj]), 2),
                "slope_y_deg": round(float(slope_y_deg[ci, cj]), 2),
                "dist_to_transition_m": round(float(dist_trans[ci, cj]), 4),
            }

        return query, meta

    raise ValueError(f"Unsupported diagnostic terrain: {terrain_name}")


def _install_probe_helpers():
    def _rpy_from_quat_xyzw(q):
        x, y, z, w = float(q[0]), float(q[1]), float(q[2]), float(q[3])
        sinr_cosp = 2.0 * (w * x + y * z)
        cosr_cosp = 1.0 - 2.0 * (x * x + y * y)
        roll = math.atan2(sinr_cosp, cosr_cosp)
        sinp = max(-1.0, min(1.0, 2.0 * (w * y - z * x)))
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


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--run-name", required=True)
    ap.add_argument("--out-dir", type=Path, required=True)
    ap.add_argument("--checkpoint", type=Path, required=True)
    ap.add_argument("--expected-sha256", required=True)
    ap.add_argument("--terrain", required=True, choices=["stairs_up", "slopes", "gap", "stairs_down"])
    ap.add_argument("--seed", type=int, required=True)
    ap.add_argument("--delay-substeps", type=int, required=True, choices=[4, 6])
    ap.add_argument("--static", type=float, required=True)
    ap.add_argument("--dynamic", type=float, required=True)
    ap.add_argument("--foot-mu-left", type=float, required=True)
    ap.add_argument("--foot-mu-right", type=float, required=True)
    ap.add_argument("--focus-envs", required=True, help="Comma-separated env indices")
    ap.add_argument("--save-offline-obs", action="store_true")
    ap.add_argument("--cap-ticks", type=int, default=0, help="0 = full original duration")
    args = ap.parse_args()

    ckpt = args.checkpoint.resolve()
    actual_sha = _sha256_file(ckpt)
    if actual_sha != args.expected_sha256:
        raise RuntimeError(f"Checkpoint SHA mismatch for {ckpt}: {actual_sha} != {args.expected_sha256}")

    focus_envs = sorted({int(x.strip()) for x in args.focus_envs.split(",") if x.strip()})
    if not focus_envs:
        raise ValueError("At least one focus env required")

    for _p in (
        "/data/g1_stairs_work/r6_allterrain_20261219/r6e/scripts",
        "/data/g1_stairs_work/r6_allterrain_20261219/r6d/scripts",
        "/data/g1_stairs_work/il_r2_20261215/scripts",
        "/data/g1_stairs_work/multiskill_20261206/scripts",
    ):
        if _p not in sys.path:
            sys.path.insert(0, _p)

    import eval_r6e_diag as diag

    out_dir = args.out_dir.resolve()
    worker_out = out_dir / "runs" / args.run_name
    worker_out.mkdir(parents=True, exist_ok=True)
    probe_gz_path = out_dir / f"{args.run_name}_probe.json.gz"
    offline_dir = out_dir / "offline_obs"
    if args.save_offline_obs:
        offline_dir.mkdir(parents=True, exist_ok=True)

    src = diag.build_diag_patched_source()

    def rep(old: str, new: str, label: str) -> None:
        nonlocal src
        cnt = src.count(old)
        assert cnt == 1, f"Diag worker patch {label} expected 1 match, got {cnt}"
        src = src.replace(old, new, 1)

    # 1. Capture exact add_triangle_mesh parameters + terrain_manager config (read-only hook, restored immediately)
    rep(
        "    with precreate_foot_friction_hook(IsaacGym, _mu_l, _mu_r) as _fric_hook_state:\n"
        "        env, _, _ = setup_simulation_environment(cfg, 'cpu')\n",
        "    _fd_tm_capture = {'called': False}\n"
        "    _fd_orig_create_trimesh = IsaacGym._create_trimesh\n"
        "    def _fd_wrapped_create_trimesh(this, _terrain_obj):\n"
        "        from isaacgym import gymapi as _fd_gymapi\n"
        "        _ts = this.terrain_manager.get_state('locomotion_terrain')\n"
        "        assert _ts.mesh is not None\n"
        "        _verts = _ts.mesh.vertices.astype(np.float32)\n"
        "        _tris = _ts.mesh.faces.astype(np.uint32)\n"
        "        _tmp = _fd_gymapi.TriangleMeshParams()\n"
        "        _tmp.nb_vertices = _verts.shape[0]\n"
        "        _tmp.nb_triangles = _tris.shape[0]\n"
        "        _tmp.static_friction = _ts.static_friction\n"
        "        _tmp.dynamic_friction = _ts.dynamic_friction\n"
        "        _tmp.restitution = _ts.restitution\n"
        "        _fd_tm_capture.update({\n"
        "            'called': True,\n"
        "            'terrain_manager_static': float(_ts.static_friction),\n"
        "            'terrain_manager_dynamic': float(_ts.dynamic_friction),\n"
        "            'terrain_manager_restitution': float(_ts.restitution),\n"
        "            'mesh_type': str(getattr(_ts.cfg, 'mesh_type', 'unknown')) if hasattr(_ts, 'cfg') else 'unknown',\n"
        "            'tm_params_static': float(_tmp.static_friction),\n"
        "            'tm_params_dynamic': float(_tmp.dynamic_friction),\n"
        "            'tm_params_restitution': float(_tmp.restitution),\n"
        "            'nb_vertices': int(_tmp.nb_vertices),\n"
        "            'nb_triangles': int(_tmp.nb_triangles),\n"
        "        })\n"
        "        this.gym.add_triangle_mesh(this.sim, _verts.flatten(order='C'), _tris.flatten(order='C'), _tmp)\n"
        "    IsaacGym._create_trimesh = _fd_wrapped_create_trimesh\n"
        "    try:\n"
        "        with precreate_foot_friction_hook(IsaacGym, _mu_l, _mu_r) as _fric_hook_state:\n"
        "            env, _, _ = setup_simulation_environment(cfg, 'cpu')\n"
        "    finally:\n"
        "        IsaacGym._create_trimesh = _fd_orig_create_trimesh\n"
        "    assert _fd_tm_capture['called'], 'add_triangle_mesh capture hook was not called!'\n"
        "    assert abs(_fd_tm_capture['tm_params_static'] - float(args.static)) < 1e-6\n"
        "    assert abs(_fd_tm_capture['tm_params_dynamic'] - float(args.dynamic)) < 1e-6\n",
        "fd_trimesh_capture",
    )

    # 2. Install read-only wrappers on student.sampler.denoise and student.plan (ZERO math/RNG change)
    rep(
        "    student = PointMapStudentAdapter(\n"
        "        args.checkpoint,\n"
        "        online,\n"
        "        count=n,\n"
        "        device='cuda:0',\n"
        "        cfg_mode=args.cfg_mode,\n"
        "        cfg_scale=(1.0 if args.cfg_mode == 'off' else args.cfg_scale),\n"
        "        det_z0=True,\n"
        "        default_upper_reference=ref_upper,\n"
        "        use_fusion=(not args.no_fuse),\n"
        "        seed=args.seed + 11,\n"
        "    )\n",
        "    student = PointMapStudentAdapter(\n"
        "        args.checkpoint,\n"
        "        online,\n"
        "        count=n,\n"
        "        device='cuda:0',\n"
        "        cfg_mode=args.cfg_mode,\n"
        "        cfg_scale=(1.0 if args.cfg_mode == 'off' else args.cfg_scale),\n"
        "        det_z0=True,\n"
        "        default_upper_reference=ref_upper,\n"
        "        use_fusion=(not args.no_fuse),\n"
        "        seed=args.seed + 11,\n"
        "    )\n"
        "    _fd_pipe = {'raw4': None, 'fused4': None, 'fw': None, 'pm_sha': None, 'pm_age': None, 'replan_tick': -1, 'called_this_tick': False}\n"
        "    _fd_off_sparse = {str(_e): {} for _e in _FD_FOCUS_ENVS}\n"
        "    _fd_off_recent = {str(_e): _FD_DEQUE(maxlen=40) for _e in _FD_FOCUS_ENVS}\n"
        "    _fd_orig_denoise = student.sampler.denoise\n"
        "    _fd_orig_plan = student.plan\n"
        "    def _fd_wrap_denoise(_obs, _za, _zs):\n"
        "        _a, _s = _fd_orig_denoise(_obs, _za, _zs)\n"
        "        _fd_pipe['raw4'] = _a[:, :4].detach().cpu().numpy().copy()\n"
        "        return _a, _s\n"
        "    def _fd_wrap_plan(_obs, _cmd, _ad, _diag):\n"
        "        _prev_p_t = student.previous_plan_time\n"
        "        _prev_c = None if student.previous_command is None else student.previous_command.copy()\n"
        "        _prev_p_norm = None if student.previous_plan is None else student.previous_plan.detach().cpu().numpy().copy()\n"
        "        _now_v = float(student.now)\n"
        "        _cmd_c = np.asarray(_cmd, dtype=np.float32).copy()\n"
        "        _fw = np.zeros(n, dtype=np.float32)\n"
        "        if student.use_fusion and _prev_p_t is not None and abs(_now_v - _prev_p_t - 0.02) < 1e-5:\n"
        "            _delta = np.abs(_cmd_c - _prev_c).max(axis=1)\n"
        "            _moving = np.abs(_cmd_c).max(axis=1) >= np.float32(0.01)\n"
        "            _cont = np.clip(np.float32(1.0) - _delta / np.float32(0.1), np.float32(0.0), np.float32(1.0))\n"
        "            _fw = np.where(_moving, np.float32(1.0 - 0.75), np.float32(1.0 - 0.25)) * _cont\n"
        "        _cur, _buf = _fd_orig_plan(_obs, _cmd, _ad, _diag)\n"
        "        _cur_np = _cur.detach().cpu().numpy().copy()\n"
        "        _fd_pipe['fused4'] = _cur_np\n"
        "        _fd_pipe['fw'] = _fw.astype(np.float32)\n"
        "        _fd_pipe['replan_tick'] = int(tick[0])\n"
        "        _fd_pipe['called_this_tick'] = True\n"
        "        _pm_np = _obs['pointmap'].detach().cpu().numpy()\n"
        "        _pa_np = _obs['depth_age'].detach().cpu().numpy()\n"
        "        _fd_pipe['pm_sha'] = {str(_e): _FD_ARR_SHA(_pm_np[_e])[:12] for _e in _FD_FOCUS_ENVS}\n"
        "        _fd_pipe['pm_age'] = {str(_e): [round(float(_v), 3) for _v in _pa_np[_e]] for _e in _FD_FOCUS_ENVS}\n"
        "        if _FD_SAVE_OFFLINE:\n"
        "            _st_np = _obs['state'].detach().cpu().numpy()\n"
        "            _vv_np = _obs['base_velocity_valid'].detach().cpu().numpy()\n"
        "            _cm_np = _obs['command'].detach().cpu().numpy()\n"
        "            _ur_np = _obs['upper_reference'].detach().cpu().numpy()\n"
        "            for _fe in _FD_FOCUS_ENVS:\n"
        "                if not bool(live[_fe]):\n"
        "                    continue\n"
        "                _vv_row = np.asarray(_vv_np[_fe], dtype=np.bool_).copy()\n"
        "                assert _vv_row.shape == (10,), f'Expected vel_valid (10,), got {_vv_row.shape}'\n"
        "                _ur_row = np.asarray(_ur_np[_fe], dtype=np.float32).copy()\n"
        "                assert _ur_row.shape == (10, 15), f'Expected upper_reference (10,15), got {_ur_row.shape}'\n"
        "                _snap = {\n"
        "                    't': int(tick[0]),\n"
        "                    'state': np.asarray(_st_np[_fe], dtype=np.float32).copy(),\n"
        "                    'vel_valid': _vv_row,\n"
        "                    'command_norm': np.asarray(_cm_np[_fe], dtype=np.float32).copy(),\n"
        "                    'upper_reference': _ur_row,\n"
        "                    'pointmap': np.asarray(_pm_np[_fe], dtype=np.float32).copy(),\n"
        "                    'depth_age': np.asarray(_pa_np[_fe], dtype=np.float32).copy(),\n"
        "                    'has_prev_plan': bool(_prev_p_norm is not None),\n"
        "                    'prev_plan_norm': (np.zeros((4, 29), dtype=np.float32) if _prev_p_norm is None else np.asarray(_prev_p_norm[_fe], dtype=np.float32).copy()),\n"
        "                    'prev_cmd': (np.zeros(3, dtype=np.float32) if _prev_c is None else np.asarray(_prev_c[_fe], dtype=np.float32).reshape(3).copy()),\n"
        "                    'prev_plan_time': (float('nan') if _prev_p_t is None else float(_prev_p_t)),\n"
        "                    'cmd_raw': np.asarray(_cmd_c[_fe], dtype=np.float32).reshape(3).copy(),\n"
        "                    'now': float(_now_v),\n"
        "                    'raw_plan0_norm': np.asarray(_fd_pipe['raw4'][_fe, 0], dtype=np.float32).copy(),\n"
        "                    'fused_plan0_norm': np.asarray(_cur_np[_fe, 0], dtype=np.float32).copy(),\n"
        "                }\n"
        "                if int(tick[0]) % 10 == 0:\n"
        "                    _fd_off_sparse[str(_fe)][int(tick[0])] = _snap\n"
        "                _fd_off_recent[str(_fe)].append(_snap)\n"
        "        return _cur, _buf\n"
        "    student.sampler.denoise = _fd_wrap_denoise\n"
        "    student.plan = _fd_wrap_plan\n"
        "    _fd_act_mean = np.asarray(student.stats['action']['mean'], dtype=np.float32)\n"
        "    _fd_act_std = np.asarray(student.stats['action']['std'], dtype=np.float32)\n",
        "fd_student_wrap",
    )

    # 3. Extend substep callback with torque utilization and saturation counters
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
        "    _fd_sub = {}\n"
        "    _fd_jnames = _FD_JOINT_NAMES\n"
        "    _fd_jidx = [sim.dof_names.index(_jn) for _jn in _fd_jnames]\n"
        "    _fd_ka_idx = [sim.dof_names.index(_jn) for _jn in ('left_knee_joint', 'left_ankle_pitch_joint', 'left_ankle_roll_joint', 'right_knee_joint', 'right_ankle_pitch_joint', 'right_ankle_roll_joint')]\n"
        "    _fd_foot_bidx = [sim.body_names.index('left_ankle_roll_link'), sim.body_names.index('right_ankle_roll_link')]\n"
        "    _fd_tlim = np.maximum(npcopy(env.torque_limits).reshape(-1), 1e-6).astype(np.float32)\n"
        "    if _fd_tlim.size == 29:\n"
        "        _fd_tlim29 = _fd_tlim\n"
        "    else:\n"
        "        _fd_tlim29 = np.maximum(npcopy(env.torque_limits)[0].reshape(-1), 1e-6).astype(np.float32)\n"
        "    def _fd_reset_sub():\n"
        "        _fd_sub['slew_hits'] = np.zeros(n, dtype=np.int32)\n"
        "        _fd_sub['pd_hits'] = np.zeros(n, dtype=np.int32)\n"
        "        _fd_sub['slew_max_all'] = np.zeros(n, dtype=np.float32)\n"
        "        _fd_sub['slew_max_ka'] = np.zeros(n, dtype=np.float32)\n"
        "        _fd_sub['pd_max_all'] = np.zeros(n, dtype=np.float32)\n"
        "        _fd_sub['pd_max_ka'] = np.zeros(n, dtype=np.float32)\n"
        "        _fd_sub['tau_max_ka'] = np.zeros(n, dtype=np.float32)\n"
        "        _fd_sub['tau_10_max'] = np.zeros((n, len(_fd_jidx)), dtype=np.float32)\n"
        "        _fd_sub['tau_util_all'] = np.zeros(n, dtype=np.float32)\n"
        "        _fd_sub['tau_util_ka'] = np.zeros(n, dtype=np.float32)\n"
        "        _fd_sub['tau_sat_hits_10'] = np.zeros(n, dtype=np.int32)\n"
        "        _fd_sub['last_rate'] = None\n"
        "        _fd_sub['last_sent'] = None\n"
        "    _fd_reset_sub()\n"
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
        "        _atau = np.abs(_tau)\n"
        "        _util = _atau / _fd_tlim29[None, :]\n"
        "        _fd_sub['slew_hits'] += _sc.astype(np.int32)\n"
        "        _fd_sub['pd_hits'] += _pc.astype(np.int32)\n"
        "        _fd_sub['slew_max_all'] = np.maximum(_fd_sub['slew_max_all'], _sdiff.max(1))\n"
        "        _fd_sub['slew_max_ka'] = np.maximum(_fd_sub['slew_max_ka'], _sdiff[:, _fd_ka_idx].max(1))\n"
        "        _fd_sub['pd_max_all'] = np.maximum(_fd_sub['pd_max_all'], _pdiff.max(1))\n"
        "        _fd_sub['pd_max_ka'] = np.maximum(_fd_sub['pd_max_ka'], _pdiff[:, _fd_ka_idx].max(1))\n"
        "        _fd_sub['tau_max_ka'] = np.maximum(_fd_sub['tau_max_ka'], _atau[:, _fd_ka_idx].max(1))\n"
        "        _fd_sub['tau_10_max'] = np.maximum(_fd_sub['tau_10_max'], _atau[:, _fd_jidx])\n"
        "        _fd_sub['tau_util_all'] = np.maximum(_fd_sub['tau_util_all'], _util.max(1))\n"
        "        _fd_sub['tau_util_ka'] = np.maximum(_fd_sub['tau_util_ka'], _util[:, _fd_ka_idx].max(1))\n"
        "        _fd_sub['tau_sat_hits_10'] += np.any(_util[:, _fd_jidx] >= 0.98, axis=1).astype(np.int32)\n"
        "        _fd_sub['last_rate'] = _rat\n"
        "        _fd_sub['last_sent'] = _snt\n",
        "fd_substep_cb",
    )

    # 4. Pre-step-0 parity snapshot, 4-layer friction audit, and corridor geometry
    rep(
        "    capture(0.0)\n"
        "    active[0] = True\n",
        "    capture(0.0)\n"
        "    _fd_hf = getattr(terrain.terrain, 'height_field_raw', None)\n"
        "    assert _fd_hf is not None, 'height_field_raw is None'\n"
        "    _fd_hs = float(terrain.terrain.horizontal_scale)\n"
        "    _fd_vs = float(terrain.terrain.vertical_scale)\n"
        "    _fd_bs = float(terrain.terrain.border_size)\n"
        "    _fd_geom_fn = {}\n"
        "    _fd_geom_meta = {}\n"
        "    for _fe in _FD_FOCUS_ENVS:\n"
        "        _qf, _qm = _FD_BUILD_CORRIDOR(str(args.terrain), _fd_hf, _fd_hs, _fd_vs, _fd_bs, float(x0[_fe]), float(y0[_fe]))\n"
        "        _fd_geom_fn[_fe] = _qf\n"
        "        _fd_geom_meta[str(_fe)] = _qm\n"
        "    # Read exact per-foot shape properties (rolling/torsion/restitution/compliance/thickness)\n"
        "    _fd_fi = _post_reset_fric['readback']\n"
        "    _fd_p0 = sim.gym.get_actor_rigid_shape_properties(sim.envs[0], sim.robot_handles[0])\n"
        "    _fd_l0 = _fd_p0[_fd_fi['left_shape_indices'][0]]\n"
        "    _fd_r0 = _fd_p0[_fd_fi['right_shape_indices'][0]]\n"
        "    _fd_shape_extra = {\n"
        "        'left_shape0': {\n"
        "            'friction': float(_fd_l0.friction), 'rolling_friction': float(_fd_l0.rolling_friction),\n"
        "            'torsion_friction': float(_fd_l0.torsion_friction), 'restitution': float(_fd_l0.restitution),\n"
        "            'compliance': float(_fd_l0.compliance), 'thickness': float(_fd_l0.thickness),\n"
        "        },\n"
        "        'right_shape0': {\n"
        "            'friction': float(_fd_r0.friction), 'rolling_friction': float(_fd_r0.rolling_friction),\n"
        "            'torsion_friction': float(_fd_r0.torsion_friction), 'restitution': float(_fd_r0.restitution),\n"
        "            'compliance': float(_fd_r0.compliance), 'thickness': float(_fd_r0.thickness),\n"
        "        },\n"
        "    }\n"
        "    _fd_tm = getattr(env, 'termination_manager', None)\n"
        "    _fd_term_cfg = {}\n"
        "    if _fd_tm is not None:\n"
        "        for _tn, _tc in zip(_fd_tm._term_names, _fd_tm._term_cfgs):\n"
        "            _fd_term_cfg[str(_tn)] = {'is_timeout': bool(_tc.is_timeout), 'params': {str(_k): (float(_v) if isinstance(_v, (int, float)) else str(_v)) for _k, _v in dict(_tc.params).items()}}\n"
        "    _fd_t0_depth_sha = {str(_e): _FD_ARR_SHA(bank.data[_e]['depth'][-1])[:12] for _e in range(n)}\n"
        "    _fd_t0_depth_val = {str(_e): round(float(np.mean(bank.data[_e]['depth_valid'][-1])), 4) for _e in range(n)}\n"
        "    _fd_config_sig = json.dumps({\n"
        "        'terrain': str(args.terrain), 'seed': int(args.seed), 'delay_substeps': int(args.delay_substeps),\n"
        "        'vx': float(args.vx), 'cfg_mode': str(args.cfg_mode), 'cfg_scale': float(1.0 if args.cfg_mode == 'off' else args.cfg_scale),\n"
        "        'noisy_depth': bool(args.noisy_depth), 'steps': int(steps), 'dt': float(dt),\n"
        "        'levels': [int(_lv) for _lv in levels], 'cols': [int(_c) for _c in cols],\n"
        "    }, sort_keys=True)\n"
        "    _fd_init = {\n"
        "        'run_name': _FD_RUN_NAME,\n"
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
        "        'steps_cap': int(_FD_CAP_TICKS),\n"
        "        'levels': [int(_lv) for _lv in levels],\n"
        "        'cols': [int(_c) for _c in cols],\n"
        "        'focus_envs': list(_FD_FOCUS_ENVS),\n"
        "        'body_height_mode': str(getattr(terrain, '_body_height_mode', 'unknown')),\n"
        "        'termination_terms': _fd_term_cfg,\n"
        "        'joint_names_recorded': list(_fd_jnames),\n"
        "        'joint_indices_recorded': [int(_i) for _i in _fd_jidx],\n"
        "        'torque_limits_29': [round(float(_v), 3) for _v in _fd_tlim29],\n"
        "        'p_gains_29': [round(float(_v), 3) for _v in npcopy(term.p_gains).reshape(-1)],\n"
        "        'd_gains_29': [round(float(_v), 3) for _v in npcopy(term.d_gains).reshape(-1)],\n"
        "        'friction_audit': {\n"
        "            'layer1_terrain_manager_config': {\n"
        "                'static_friction': float(_fd_tm_capture['terrain_manager_static']),\n"
        "                'dynamic_friction': float(_fd_tm_capture['terrain_manager_dynamic']),\n"
        "                'restitution': float(_fd_tm_capture['terrain_manager_restitution']),\n"
        "                'mesh_type': _fd_tm_capture['mesh_type'],\n"
        "            },\n"
        "            'layer2_add_triangle_mesh_params': {\n"
        "                'static_friction': float(_fd_tm_capture['tm_params_static']),\n"
        "                'dynamic_friction': float(_fd_tm_capture['tm_params_dynamic']),\n"
        "                'restitution': float(_fd_tm_capture['tm_params_restitution']),\n"
        "                'nb_vertices': int(_fd_tm_capture['nb_vertices']),\n"
        "                'nb_triangles': int(_fd_tm_capture['nb_triangles']),\n"
        "            },\n"
        "            'layer3_actor_rigid_shape_readback': {\n"
        "                'injection_mode': _post_reset_fric['friction_injection_mode'],\n"
        "                'left_shape_indices': list(_fd_fi['left_shape_indices']),\n"
        "                'right_shape_indices': list(_fd_fi['right_shape_indices']),\n"
        "                'total_shapes_per_actor': int(_fd_fi['total_shapes_per_actor']),\n"
        "                'precreate_left_env0': float(_post_create_fric['precreate_left'][0]),\n"
        "                'post_reset_left_env0': float(_fd_fi['left_readback'][0]),\n"
        "                'precreate_right_env0': float(_post_create_fric['precreate_right'][0]),\n"
        "                'post_reset_right_env0': float(_fd_fi['right_readback'][0]),\n"
        "                'all_envs_left_eq_precreate': bool(_fd_fi['left_readback'] == _post_create_fric['precreate_left']),\n"
        "                'all_envs_right_eq_precreate': bool(_fd_fi['right_readback'] == _post_create_fric['precreate_right']),\n"
        "                'non_foot_max_diff': float(_fd_fi['non_foot_max_diff']),\n"
        "                'shape_extra': _fd_shape_extra,\n"
        "            },\n"
        "            'layer4_effective_contact_friction_status': 'UNKNOWN_UNEXPOSED_BY_ISAACGYM_API (TriangleMeshParams, RigidShapeProperties, and PhysXParams do not expose PhysX PxCombineMode; effective pair friction is not fabricated)',\n"
        "        },\n"
        "        'hashes': {\n"
        "            'config_sha256': hashlib.sha256(_fd_config_sig.encode()).hexdigest(),\n"
        "            'initial_root_states': _FD_ARR_SHA(initial),\n"
        "            'initial_dof_pos': _FD_ARR_SHA(npcopy(sim.dof_pos)),\n"
        "            'initial_dof_vel': _FD_ARR_SHA(npcopy(sim.dof_vel)),\n"
        "            'env_origins': _FD_ARR_SHA(npcopy(terrain.env_origins)),\n"
        "            'full_schedule': _FD_ARR_SHA(schedule),\n"
        "            'height_field_raw': _FD_ARR_SHA(_fd_hf),\n"
        "            'depth_noise_scale': _FD_ARR_SHA(bank._noise_scale),\n"
        "            'depth_drop_prob': _FD_ARR_SHA(bank._drop_prob),\n"
        "            't0_depth_sha_by_env': _fd_t0_depth_sha,\n"
        "        },\n"
        "        't0_depth_valid_ratio_by_env': _fd_t0_depth_val,\n"
        "        'per_env_init': [\n"
        "            {'env': int(_e), 'level': int(levels[_e]), 'col': int(cols[_e]), 'x0': round(float(x0[_e]), 4), 'y0': round(float(y0[_e]), 4), 'z0': round(float(z0[_e]), 4)}\n"
        "            for _e in range(n)\n"
        "        ],\n"
        "        'corridor_geometry': _fd_geom_meta,\n"
        "        'cli_args': list(sys.argv),\n"
        "    }\n"
        "    _fd_focus_ticks = {str(_e): [] for _e in _FD_FOCUS_ENVS}\n"
        "    _fd_all16_hashes = []\n"
        "    _fd_rpy_fn, _fd_wrap_fn, _fd_r4, _fd_r3 = _FD_HELPERS()\n"
        "    active[0] = True\n",
        "fd_init_snapshot",
    )

    # 5. Pre-step reset of substep accumulators & per-tick plan flag
    rep(
        "                raw_exec = np.clip((target - defaults) / scales, -100, 100).astype(np.float32)\n"
        "                env.step({'actions': torch.as_tensor(raw_exec, dtype=torch.float32)})\n",
        "                _fd_pre_live = live.copy()\n"
        "                _fd_pre_base_h = npcopy(terrain.base_heights).reshape(-1)\n"
        "                _fd_pre_ncf = npcopy(sim.contact_forces) if hasattr(sim, 'contact_forces') and sim.contact_forces is not None else None\n"
        "                _fd_reset_sub()\n"
        "                raw_exec = np.clip((target - defaults) / scales, -100, 100).astype(np.float32)\n"
        "                env.step({'actions': torch.as_tensor(raw_exec, dtype=torch.float32)})\n",
        "fd_pre_step",
    )

    rep(
        "                st_raw = student.step(state114, np.zeros(n, dtype=bool), bank, when, defaults, scales, cmd_in, upper_reference=np.tile(ref_upper, (n, 1))).numpy()\n",
        "                _fd_pipe['called_this_tick'] = False\n"
        "                st_raw = student.step(state114, np.zeros(n, dtype=bool), bank, when, defaults, scales, cmd_in, upper_reference=np.tile(ref_upper, (n, 1))).numpy()\n",
        "fd_pre_student_step",
    )

    # 6. Post-step logging (compact all-16 hashes + full focus-env timelines + optional cap_ticks)
    rep(
        "                if not live.any():\n"
        "                    break\n",
        "                _fd_post_root = post['root']\n"
        "                _fd_post_bh = post['height']\n"
        "                _fd_post_bad = post['bad']\n"
        "                _fd_post_q = npcopy(sim.dof_pos)\n"
        "                _fd_post_dq = npcopy(sim.dof_vel)\n"
        "                _fd_all16_hashes.append({\n"
        "                    't': int(step),\n"
        "                    'root_sha12': _FD_ARR_SHA(root)[:12],\n"
        "                    'q_sha12': _FD_ARR_SHA(q)[:12],\n"
        "                    'target_sha12': _FD_ARR_SHA(target)[:12],\n"
        "                })\n"
        "                for _fe in _FD_FOCUS_ENVS:\n"
        "                    if not _fd_pre_live[_fe]:\n"
        "                        continue\n"
        "                    _rr_pre, _pp_pre, _yy_pre = _fd_rpy_fn(root[_fe, 3:7])\n"
        "                    _yw_pre = _fd_wrap_fn(_yy_pre - math.degrees(float(_d_yaw0[_fe])))\n"
        "                    _tilt_pre = math.degrees(math.acos(max(-1.0, min(1.0, -float(gravity[_fe, 2])))))\n"
        "                    _vel_b_pre = rotate(R[_fe: _fe + 1].swapaxes(-1, -2), root[_fe: _fe + 1, 7:10])[0]\n"
        "                    _d_last_sha = _FD_ARR_SHA(bank.data[_fe]['depth'][-1])[:12] if bank.data[_fe]['depth'] else None\n"
        "                    _d_last_val = round(float(np.mean(bank.data[_fe]['depth_valid'][-1])), 4) if bank.data[_fe]['depth_valid'] else None\n"
        "                    _rg = _fd_geom_fn[_fe](float(root[_fe, 0]), float(root[_fe, 1]), float(root[_fe, 2]))\n"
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
        "                        _ncf_v = _pr_ncf_tmp = None\n"
        "                        _t_over_n = None\n"
        "                        if _fd_pre_ncf is not None:\n"
        "                            _fxyz = _fd_pre_ncf[_fe, _fd_foot_bidx[_si]]\n"
        "                            _ncf_v = [round(float(_v), 2) for _v in _fxyz]\n"
        "                            if float(_fxyz[2]) > 10.0:\n"
        "                                _t_over_n = round(float(math.hypot(float(_fxyz[0]), float(_fxyz[1])) / max(float(_fxyz[2]), 1.0)), 3)\n"
        "                        _feet_rec[_sname] = {\n"
        "                            'rel_pos': _fd_r4(footpos[_fe, _si]),\n"
        "                            'rel_vel': _fd_r3(footvel[_fe, _si]),\n"
        "                            'w_sole': _fd_r4(_ws),\n"
        "                            'w_heel': _fd_r4(_wh),\n"
        "                            'w_toe': _fd_r4(_wt),\n"
        "                            'w_sole_vxy': _fd_r3(_vw_s),\n"
        "                            'w_sole_speed_xy': round(float(np.linalg.norm(_vw_s)), 4),\n"
        "                            'f_heel_N': round(float(_d_force4[_fe, _si * 2]), 2),\n"
        "                            'f_toe_N': round(float(_d_force4[_fe, _si * 2 + 1]), 2),\n"
        "                            'ncf_xyz_N': _ncf_v,\n"
        "                            'tangential_over_normal': _t_over_n,\n"
        "                            'g_sole': _fd_geom_fn[_fe](float(_ws[0]), float(_ws[1]), float(_ws[2])),\n"
        "                            'g_heel': _fd_geom_fn[_fe](float(_wh[0]), float(_wh[1]), float(_wh[2])),\n"
        "                            'g_toe': _fd_geom_fn[_fe](float(_wt[0]), float(_wt[1]), float(_wt[2])),\n"
        "                        }\n"
        "                    _inset_d = np.abs(target[_fe, :12] - _before_inset[_fe, :12])\n"
        "                    _raw_rad0 = None\n"
        "                    _fus_rad0 = None\n"
        "                    _rf_max29 = None\n"
        "                    _rf_ka = None\n"
        "                    _fw_fe = None\n"
        "                    if _fd_pipe['raw4'] is not None and _fd_pipe['fused4'] is not None:\n"
        "                        _r0 = _fd_pipe['raw4'][_fe, 0] * _fd_act_std + _fd_act_mean\n"
        "                        _f0 = _fd_pipe['fused4'][_fe, 0] * _fd_act_std + _fd_act_mean\n"
        "                        _raw_rad0 = _fd_r4(_r0[_fd_jidx])\n"
        "                        _fus_rad0 = _fd_r4(_f0[_fd_jidx])\n"
        "                        _rf_max29 = round(float(np.abs(_r0 - _f0).max()), 5)\n"
        "                        _rf_ka = round(float(np.abs(_r0[_fd_ka_idx] - _f0[_fd_ka_idx]).max()), 5)\n"
        "                        _fw_fe = round(float(_fd_pipe['fw'][_fe]), 4)\n"
        "                    _fd_focus_ticks[str(_fe)].append({\n"
        "                        't': int(step),\n"
        "                        'replan': bool(_fd_pipe['called_this_tick']),\n"
        "                        'root_pre': {\n"
        "                            'pos_w': _fd_r4(root[_fe, :3]),\n"
        "                            'dx': round(float(root[_fe, 0] - x0[_fe]), 4),\n"
        "                            'dy': round(float(root[_fe, 1] - y0[_fe]), 4),\n"
        "                            'base_h': round(float(_fd_pre_base_h[_fe]), 4),\n"
        "                            'ray_hit_z': round(float(root[_fe, 2] - _fd_pre_base_h[_fe]), 4),\n"
        "                            'roll_deg': round(_rr_pre, 2),\n"
        "                            'pitch_deg': round(_pp_pre, 2),\n"
        "                            'yaw_deg': round(_yw_pre, 2),\n"
        "                            'tilt_deg': round(_tilt_pre, 2),\n"
        "                            'vel_b': _fd_r3(_vel_b_pre),\n"
        "                            'vel_w': _fd_r3(root[_fe, 7:10]),\n"
        "                            'ang_b': _fd_r3(angular[_fe]),\n"
        "                            'cmd': _fd_r3(cmd_in[_fe]),\n"
        "                            'alpha': round(float(alpha), 4),\n"
        "                            'student_ready': bool(student.ready),\n"
        "                            'vel_valid': bool(velocity_valid[_fe]),\n"
        "                            'state114_sha12': _FD_ARR_SHA(state114[_fe])[:12],\n"
        "                            'depth_sha12': _d_last_sha,\n"
        "                            'depth_valid_ratio': _d_last_val,\n"
        "                            'depth_n_frames': int(len(bank.data[_fe]['depth'])),\n"
        "                            'pointmap_sha12': (None if _fd_pipe['pm_sha'] is None else _fd_pipe['pm_sha'][str(_fe)]),\n"
        "                            'pointmap_ages': (None if _fd_pipe['pm_age'] is None else _fd_pipe['pm_age'][str(_fe)]),\n"
        "                            'g_root': _rg,\n"
        "                        },\n"
        "                        'feet': _feet_rec,\n"
        "                        'joints': {\n"
        "                            'raw_plan0_10': _raw_rad0,\n"
        "                            'fused_plan0_10': _fus_rad0,\n"
        "                            'fusion_weight': _fw_fe,\n"
        "                            'raw_vs_fused_max29': _rf_max29,\n"
        "                            'raw_vs_fused_ka': _rf_ka,\n"
        "                            'pre_target': _fd_r4(_pre_target[_fe, _fd_jidx]),\n"
        "                            'target': _fd_r4(target[_fe, _fd_jidx]),\n"
        "                            'last_rate': _fd_r4(_fd_sub['last_rate'][_fe, _fd_jidx]) if _fd_sub['last_rate'] is not None else None,\n"
        "                            'last_sent': _fd_r4(_fd_sub['last_sent'][_fe, _fd_jidx]) if _fd_sub['last_sent'] is not None else None,\n"
        "                            'q_pre': _fd_r4(q[_fe, _fd_jidx]),\n"
        "                            'dq_pre': _fd_r3(dq[_fe, _fd_jidx]),\n"
        "                            'q_post': _fd_r4(_fd_post_q[_fe, _fd_jidx]),\n"
        "                            'dq_post': _fd_r3(_fd_post_dq[_fe, _fd_jidx]),\n"
        "                            'leg_inset_hit': bool(_inset_d.max() > 1e-5),\n"
        "                            'leg_inset_max_diff': round(float(_inset_d.max()), 5),\n"
        "                            'arm_clamp_hit': bool(_arm_hit[_fe]),\n"
        "                            'slew_hits_10': int(_fd_sub['slew_hits'][_fe]),\n"
        "                            'slew_max_all': round(float(_fd_sub['slew_max_all'][_fe]), 5),\n"
        "                            'slew_max_ka': round(float(_fd_sub['slew_max_ka'][_fe]), 5),\n"
        "                            'pd_hits_10': int(_fd_sub['pd_hits'][_fe]),\n"
        "                            'pd_max_all': round(float(_fd_sub['pd_max_all'][_fe]), 5),\n"
        "                            'pd_max_ka': round(float(_fd_sub['pd_max_ka'][_fe]), 5),\n"
        "                            'tau_max_ka': round(float(_fd_sub['tau_max_ka'][_fe]), 2),\n"
        "                            'tau_10_max_abs': [round(float(_v), 2) for _v in _fd_sub['tau_10_max'][_fe]],\n"
        "                            'tau_util_max_all': round(float(_fd_sub['tau_util_all'][_fe]), 4),\n"
        "                            'tau_util_max_ka': round(float(_fd_sub['tau_util_ka'][_fe]), 4),\n"
        "                            'tau_sat_hits_10': int(_fd_sub['tau_sat_hits_10'][_fe]),\n"
        "                        },\n"
        "                        'post': {\n"
        "                            'root_z': round(float(_fd_post_root[_fe, 2]), 4),\n"
        "                            'base_h': round(float(_fd_post_bh[_fe]), 4),\n"
        "                            'ray_hit_z': round(float(_fd_post_root[_fe, 2] - _fd_post_bh[_fe]), 4),\n"
        "                            'bad': bool(_fd_post_bad[_fe]),\n"
        "                            'term_reasons': list(_d_term_reasons[_fe]) if _fd_post_bad[_fe] else [],\n"
        "                            'excess_deg': round(math.degrees(float(maximum[_fe])), 2),\n"
        "                            'g_root_post': _fd_geom_fn[_fe](float(_fd_post_root[_fe, 0]), float(_fd_post_root[_fe, 1]), float(_fd_post_root[_fe, 2])),\n"
        "                        },\n"
        "                    })\n"
        "                if _FD_CAP_TICKS > 0 and step >= _FD_CAP_TICKS - 1:\n"
        "                    break\n"
        "                if not live.any():\n"
        "                    break\n",
        "fd_post_step",
    )

    # 7. Save gzip probe JSON + compact offline_obs .npz right before return out
    rep(
        "        return out\n",
        "        _fd_payload = {\n"
        "            'init': _fd_init,\n"
        "            'outcomes_all16': list(out['rows']),\n"
        "            'pass_rate': float(out['pass_rate']),\n"
        "            'passed': int(out['passed']),\n"
        "            'survived': int(out['survived']),\n"
        "            'focus_ticks': _fd_focus_ticks,\n"
        "            'all16_tick_hashes': _fd_all16_hashes,\n"
        "            'steps_actually_recorded': int(len(_fd_all16_hashes)),\n"
        "        }\n"
        "        with _FD_GZIP.open(_FD_PROBE_GZ, 'wt', encoding='utf-8', compresslevel=5) as _gf:\n"
        "            json.dump(_fd_payload, _gf)\n"
        "        _off_saved = []\n"
        "        if _FD_SAVE_OFFLINE:\n"
        "            for _fe in _FD_FOCUS_ENVS:\n"
        "                _merged = dict(_fd_off_sparse[str(_fe)])\n"
        "                for _sn in _fd_off_recent[str(_fe)]:\n"
        "                    _merged[int(_sn['t'])] = _sn\n"
        "                _ts = sorted(_merged.keys())\n"
        "                if _ts:\n"
        "                    _op = _FD_OFFLINE_DIR / f'{_FD_RUN_NAME}_env{_fe}.npz'\n"
        "                    np.savez_compressed(\n"
        "                        _op,\n"
        "                        ticks=np.asarray(_ts, dtype=np.int32),\n"
        "                        state=np.stack([_merged[k]['state'] for k in _ts], axis=0),\n"
        "                        vel_valid=np.stack([_merged[k]['vel_valid'] for k in _ts], axis=0).astype(bool),\n"
        "                        command_norm=np.stack([_merged[k]['command_norm'] for k in _ts], axis=0),\n"
        "                        upper_reference=np.stack([_merged[k]['upper_reference'] for k in _ts], axis=0),\n"
        "                        pointmap=np.stack([_merged[k]['pointmap'] for k in _ts], axis=0),\n"
        "                        depth_age=np.stack([_merged[k]['depth_age'] for k in _ts], axis=0),\n"
        "                        has_prev_plan=np.asarray([_merged[k]['has_prev_plan'] for k in _ts], dtype=bool),\n"
        "                        prev_plan_norm=np.stack([_merged[k]['prev_plan_norm'] for k in _ts], axis=0),\n"
        "                        prev_cmd=np.stack([_merged[k]['prev_cmd'] for k in _ts], axis=0),\n"
        "                        prev_plan_time=np.asarray([_merged[k]['prev_plan_time'] for k in _ts], dtype=np.float64),\n"
        "                        cmd_raw=np.stack([_merged[k]['cmd_raw'] for k in _ts], axis=0),\n"
        "                        now=np.asarray([_merged[k]['now'] for k in _ts], dtype=np.float64),\n"
        "                        raw_plan0_norm=np.stack([_merged[k]['raw_plan0_norm'] for k in _ts], axis=0),\n"
        "                        fused_plan0_norm=np.stack([_merged[k]['fused_plan0_norm'] for k in _ts], axis=0),\n"
        "                    )\n"
        "                    _off_saved.append({'env': int(_fe), 'ticks': len(_ts), 'path': str(_op), 'bytes': int(_op.stat().st_size)})\n"
        "        print(f'FUSION_DIAG_WORKER_OK run={_FD_RUN_NAME} passed={out[\"passed\"]}/16 surv={out[\"survived\"]}/16 steps={len(_fd_all16_hashes)} probe_bytes={_FD_PROBE_GZ.stat().st_size} offline={_off_saved}', flush=True)\n"
        "        return out\n",
        "fd_write_outputs",
    )

    # Exact formal eval_r6e_diag argv — intentionally NO --seconds and NO --levels!
    sys.argv = [
        str(diag.base_ev.ORIG_EVAL),
        "--worker",
        "--checkpoint", str(ckpt),
        "--output", str(worker_out),
        "--terrain", args.terrain,
        "--num-envs", "16",
        "--seed", str(args.seed),
        "--delay-substeps", str(args.delay_substeps),
        "--static", str(args.static),
        "--dynamic", str(args.dynamic),
        "--foot-mu-left", str(args.foot_mu_left),
        "--foot-mu-right", str(args.foot_mu_right),
        "--cfg-mode", "off",
        "--cfg-scale", "1.0",
        "--noisy-depth",
    ]

    ns = {
        "__name__": "__main__",
        "__file__": str(diag.base_ev.ORIG_EVAL),
        "_r6e_flat_breakdown": diag.compute_flat_segment_breakdown,
        "_r6e_install_tm_recorder": diag.install_single_pass_termination_recorder,
        "_FD_RUN_NAME": args.run_name,
        "_FD_FOCUS_ENVS": focus_envs,
        "_FD_CAP_TICKS": int(args.cap_ticks),
        "_FD_SAVE_OFFLINE": bool(args.save_offline_obs),
        "_FD_JOINT_NAMES": JOINT_NAMES,
        "_FD_ARR_SHA": _arr_sha,
        "_FD_BUILD_CORRIDOR": _build_terrain_corridor_geometry,
        "_FD_HELPERS": _install_probe_helpers,
        "_FD_PROBE_GZ": probe_gz_path,
        "_FD_OFFLINE_DIR": offline_dir,
        "_FD_GZIP": gzip,
        "hashlib": hashlib,
        "_FD_DEQUE": deque,
    }
    exec(compile(src, f"{diag.base_ev.ORIG_EVAL} [r6e_fusion_diag_worker]", "exec"), ns)


if __name__ == "__main__":
    main()
